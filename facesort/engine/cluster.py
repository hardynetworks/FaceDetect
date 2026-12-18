"""Grouping faces into people.

Strictness (0..1 slider, default 0.55) -> parameters, see `params_for()`:

    match_threshold  = 0.35 + 0.25*s   face->person centroid cosine needed to join a
                                        named/curated person (0.35 .. 0.60; 0.49 at 0.55)
    keep_threshold   = match - 0.08     an unlocked face already in a named person stays
                                        there if it is at least this similar
    member_threshold = 0.30 + 0.25*s   after HDBSCAN, a face must be this similar to the
                                        centroid of the REST of its cluster (leave-one-out;
                                        for a pair: the pair similarity) or it goes to the
                                        review queue
    merge_cosine     = 0.55 + 0.25*s   after HDBSCAN, clusters whose centroids are at least
                                        this similar are joined (HDBSCAN tends to split one
                                        person into several dense groups, e.g. by age/glasses);
                                        then HDBSCAN-noise faces join the most similar cluster
                                        if their centroid cosine >= member_threshold
    min_cluster_size = 3 if s < 0.3 else 2
    suggest_threshold= 0.25 + 0.15*s   merge_suggestions: centroid pairs at least this similar

At the default 0.55: match 0.49, keep 0.41, member 0.44, merge 0.69, min size 2.

ArcFace (w600k) same-person pairs are typically > 0.4-0.5 cosine, different people
< 0.25; similarity to a centroid (an average) is higher than pairwise similarity.

Algorithm (recluster):
 1. Anchors = named people + unnamed people that have user-locked faces. Every
    unlocked face is scored against each anchor (max of centroid similarity and
    similarity to up to 200 locked exemplar faces). It joins the best anchor if the
    score >= match_threshold (or keep_threshold for the anchor it is already in),
    never its rejected_person_id.
 2. The remaining unlocked faces are clustered with sklearn HDBSCAN (euclidean on
    unit vectors == monotone in cosine). Size strategy:
      N <= 6000      HDBSCAN on the full 512-d vectors
      N <= 40000     PCA to 64 dims first (HDBSCAN is ~O(N^2) in 512-d: 20k faces
                     take ~3 min, ~6 s after PCA)
      N  > 40000     HDBSCAN on a random sample of 40000 (with PCA), then every other
                     face joins its nearest sample-cluster centroid if >= member
                     threshold; one more PCA+HDBSCAN round on the leftovers (sampled
                     to 40000 if needed). Faces still left are review-queue items.
    Clusters are refined in the full 512-d space (member_threshold), and only one
    face per photo may be in a person (two faces in one photo are two people).
    New clusters reuse the id of the old unnamed person with the largest overlap
    (one-to-one, greedy) so the UI's groups stay stable; empty unnamed people are
    deleted. Noise -> unassigned.
 3. All centroids are recomputed.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

FULL_DIM_MAX = 6000
SAMPLE_MAX = 40000
PCA_DIM = 64
MAX_EXEMPLARS = 200


@dataclass
class ClusterParams:
    match_threshold: float
    keep_threshold: float
    member_threshold: float
    merge_cosine: float
    min_cluster_size: int
    suggest_threshold: float


def params_for(strictness: float) -> ClusterParams:
    s = float(min(1.0, max(0.0, strictness)))
    match = 0.35 + 0.25 * s
    return ClusterParams(
        match_threshold=match,
        keep_threshold=match - 0.08,
        member_threshold=0.30 + 0.25 * s,
        merge_cosine=0.55 + 0.25 * s,
        min_cluster_size=3 if s < 0.3 else 2,
        suggest_threshold=0.25 + 0.15 * s,
    )


def normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    if x.ndim == 1:
        return x / max(float(np.linalg.norm(x)), 1e-12)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _hdbscan(x: np.ndarray, p: ClusterParams, reduce: bool) -> np.ndarray:
    """Labels for unit vectors x (-1 = noise)."""
    from sklearn.cluster import HDBSCAN
    n = len(x)
    if n < p.min_cluster_size:
        return np.full(n, -1, np.int64)
    if n == 2:
        # HDBSCAN needs >2 points to be meaningful; decide by threshold
        return np.array([0, 0]) if float(x[0] @ x[1]) >= p.member_threshold else np.array([-1, -1])
    feats = x
    if reduce and x.shape[1] > PCA_DIM and n > PCA_DIM * 2:
        from sklearn.decomposition import PCA
        feats = PCA(PCA_DIM, random_state=0).fit_transform(x).astype(np.float32)
    def run(single: bool) -> np.ndarray:
        h = HDBSCAN(min_cluster_size=max(2, p.min_cluster_size), min_samples=1,
                    metric="euclidean", allow_single_cluster=single,
                    copy=True)
        return h.fit(feats).labels_.astype(np.int64)

    labels = run(False)
    if (labels < 0).all():
        # e.g. a library with only one person: let HDBSCAN return the root cluster;
        # _refine() then removes whatever does not belong
        labels = run(True)
    return labels


def _refine(x: np.ndarray, labels: np.ndarray, p: ClusterParams) -> np.ndarray:
    """Drop members that are not similar enough to the REST of their cluster
    (leave-one-out centroid, full-dim cosine; for a pair this is the pair's own
    similarity), then drop clusters smaller than min_cluster_size. Two passes."""
    labels = labels.copy()
    min_size = max(2, p.min_cluster_size)
    for _ in range(2):
        for lab in np.unique(labels):
            if lab < 0:
                continue
            idx = np.where(labels == lab)[0]
            if len(idx) >= min_size:
                tot = x[idx].sum(axis=0)
                loo = normalise(tot[None, :] - x[idx])        # centroid of the others
                sims = np.einsum("ij,ij->i", x[idx], loo)
                labels[idx[sims < p.member_threshold]] = -1
                idx = np.where(labels == lab)[0]
            if len(idx) < min_size:
                labels[idx] = -1
    return labels


def _merge_close(x: np.ndarray, labels: np.ndarray, p: ClusterParams) -> np.ndarray:
    """Union clusters whose centroids have cosine >= merge_cosine."""
    labs = np.unique(labels[labels >= 0])
    if len(labs) < 2:
        return labels
    C = normalise(np.stack([x[labels == l].mean(axis=0) for l in labs]))
    parent = list(range(len(labs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i0 in range(0, len(labs), 2048):
        S = C[i0:i0 + 2048] @ C.T
        ii, jj = np.where(S >= p.merge_cosine)
        for i, j in zip(ii + i0, jj):
            if i < j:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    remap = {int(l): int(labs[find(k)]) for k, l in enumerate(labs)}
    out = labels.copy()
    m = labels >= 0
    out[m] = [remap[int(v)] for v in labels[m]]
    return out


def _absorb(x: np.ndarray, labels: np.ndarray, p: ClusterParams) -> np.ndarray:
    """HDBSCAN is conservative: give noise points to the most similar cluster centroid
    when similar enough (member_threshold)."""
    labs = np.unique(labels[labels >= 0])
    noise = np.where(labels < 0)[0]
    if len(labs) == 0 or len(noise) == 0:
        return labels
    C = normalise(np.stack([x[labels == l].mean(axis=0) for l in labs]))
    got = _assign_to_centroids(x[noise], C, p.member_threshold)
    out = labels.copy()
    hit = got >= 0
    out[noise[hit]] = labs[got[hit]]
    return out


def _post(x: np.ndarray, labels: np.ndarray, p: ClusterParams) -> np.ndarray:
    return _refine(x, _absorb(x, _merge_close(x, labels, p), p), p)


def _assign_to_centroids(x: np.ndarray, centroids: np.ndarray, thr: float,
                         chunk: int = 8192) -> np.ndarray:
    out = np.full(len(x), -1, np.int64)
    if len(centroids) == 0:
        return out
    for i in range(0, len(x), chunk):
        s = x[i:i + chunk] @ centroids.T
        best = s.argmax(axis=1)
        ok = s[np.arange(len(best)), best] >= thr
        out[i:i + chunk][ok] = best[ok]
    return out


def _relabel(labels: np.ndarray) -> np.ndarray:
    out = np.full(len(labels), -1, np.int64)
    ok = labels >= 0
    if ok.any():
        _, inv = np.unique(labels[ok], return_inverse=True)
        out[ok] = inv
    return out


def cluster_embeddings(x: np.ndarray, p: ClusterParams, seed: int = 0) -> np.ndarray:
    """Cluster unit vectors x. Returns contiguous labels (0..K-1, -1 = noise)."""
    return _relabel(_cluster_embeddings(x, p, seed))


def _cluster_embeddings(x: np.ndarray, p: ClusterParams, seed: int = 0) -> np.ndarray:
    n = len(x)
    if n == 0:
        return np.zeros(0, np.int64)
    if n <= FULL_DIM_MAX:
        return _post(x, _hdbscan(x, p, reduce=False), p)
    if n <= SAMPLE_MAX:
        return _post(x, _hdbscan(x, p, reduce=True), p)
    rng = np.random.default_rng(seed)
    labels = np.full(n, -1, np.int64)
    next_label = 0
    remaining = np.arange(n)
    for _round in range(2):
        if len(remaining) == 0:
            break
        sample = remaining if len(remaining) <= SAMPLE_MAX else np.sort(
            rng.choice(remaining, SAMPLE_MAX, replace=False))
        sl = _relabel(_post(x[sample], _hdbscan(x[sample], p, reduce=True), p))
        k = int(sl.max()) + 1 if len(sl) and sl.max() >= 0 else 0
        if k == 0:
            break
        cents = normalise(np.stack([x[sample[sl == j]].mean(axis=0) for j in range(k)]))
        lab_rem = _assign_to_centroids(x[remaining], cents, p.member_threshold)
        # sample members keep their own HDBSCAN label (even if nearest centroid differs)
        pos = {int(v): i for i, v in enumerate(remaining)}
        for si, l in zip(sample, sl):
            lab_rem[pos[int(si)]] = l
        hit = lab_rem >= 0
        labels[remaining[hit]] = lab_rem[hit] + next_label
        next_label += k
        remaining = remaining[~hit]
    return labels


def one_face_per_photo(person_of: np.ndarray, photo_of: np.ndarray, sim: np.ndarray,
                       movable: np.ndarray) -> np.ndarray:
    """For each (person, photo) with several faces keep only the most similar one.
    Locked (non-movable) faces always win. Returns the updated person_of."""
    person_of = person_of.copy()
    idx = np.where(person_of >= 0)[0]
    if len(idx) == 0:
        return person_of
    # sort so that within a (person, photo) group the keeper comes first
    order = np.lexsort((-sim[idx], ~movable[idx], photo_of[idx], person_of[idx]))
    srt = idx[order]
    key_p, key_ph = person_of[srt], photo_of[srt]
    dup = np.zeros(len(srt), bool)
    dup[1:] = (key_p[1:] == key_p[:-1]) & (key_ph[1:] == key_ph[:-1])
    drop = srt[dup & movable[srt]]
    person_of[drop] = -1
    return person_of


def recluster(db, strictness: float = 0.55, progress=None) -> dict:
    """Run the algorithm in the module docstring on a facesort.db.Database. Commits.
    Returns a small summary dict."""
    from ..library import Progress
    t0 = time.monotonic()
    p = params_for(strictness)

    def report(msg: str, done: int = 0, total: int = 0):
        if progress:
            progress(Progress("cluster", done, total, message=msg))

    report("Loading face fingerprints")
    ids, embs = db.all_embeddings()
    n = len(ids)
    rows = db.conn.execute(
        "SELECT id, photo_id, person_id, locked, rejected_person_id FROM faces ORDER BY id").fetchall()
    people_rows = db.conn.execute("SELECT id, name FROM people").fetchall()
    named = {r[0] for r in people_rows if r[1]}
    all_people = {r[0] for r in people_rows}
    if n == 0:
        for pid in all_people - named:
            db.delete_person(pid)
        for pid in named:
            db.set_centroid(pid, None)
        db.commit()
        return {"faces": 0, "people": len(named)}

    embs = normalise(embs)
    photo_of = np.fromiter((r[1] for r in rows), np.int64, n)
    old_person = np.fromiter((r[2] if r[2] is not None else -1 for r in rows), np.int64, n)
    locked = np.fromiter((bool(r[3]) and r[2] is not None for r in rows), bool, n)
    rejected = np.fromiter((r[4] if r[4] is not None else -1 for r in rows), np.int64, n)
    movable = ~locked

    # ---- 1. anchors -------------------------------------------------------
    locked_people = set(old_person[locked].tolist())
    anchors = sorted((named | locked_people) & all_people)
    person_of = np.where(locked, old_person, -1)
    sim_to_person = np.zeros(n, np.float32)
    if anchors:
        report("Matching faces to named people", 0, n)
        a_index = {pid: i for i, pid in enumerate(anchors)}
        cents = []
        ex_vecs, ex_owner = [], []
        rng = np.random.default_rng(0)
        for pid in anchors:
            members = np.where(old_person == pid)[0]
            lk = members[locked[members]]
            base = lk if len(lk) else members
            if len(base) == 0:
                cents.append(np.zeros(embs.shape[1], np.float32))
                continue
            cents.append(normalise(embs[base].mean(axis=0)))
            if len(lk):
                ex = lk if len(lk) <= MAX_EXEMPLARS else rng.choice(lk, MAX_EXEMPLARS, replace=False)
                ex_vecs.append(embs[ex])
                ex_owner.append(np.full(len(ex), a_index[pid], np.int64))
        cents = np.stack(cents).astype(np.float32)
        ex_vecs = np.concatenate(ex_vecs) if ex_vecs else np.zeros((0, embs.shape[1]), np.float32)
        ex_owner = np.concatenate(ex_owner) if ex_owner else np.zeros(0, np.int64)
        mov_idx = np.where(movable)[0]
        rej_col = np.array([a_index.get(int(r), -1) for r in rejected[mov_idx]], np.int64)
        cur_col = np.array([a_index.get(int(o), -1) for o in old_person[mov_idx]], np.int64)
        chunk = 4096
        for s0 in range(0, len(mov_idx), chunk):
            sl = slice(s0, s0 + chunk)
            fi = mov_idx[sl]
            sc = embs[fi] @ cents.T  # [m, A]
            if len(ex_vecs):
                es = embs[fi] @ ex_vecs.T  # [m, E]
                exmax = np.full_like(sc, -1.0)
                for a in np.unique(ex_owner):
                    exmax[:, a] = es[:, ex_owner == a].max(axis=1)
                sc = np.maximum(sc, exmax - 0.05)
            r = rej_col[sl]
            has_rej = r >= 0
            sc[np.where(has_rej)[0], r[has_rej]] = -2.0
            thr = np.full_like(sc, p.match_threshold)
            c = cur_col[sl]
            has_cur = c >= 0
            thr[np.where(has_cur)[0], c[has_cur]] = p.keep_threshold
            ok = sc >= thr
            sc_ok = np.where(ok, sc, -3.0)
            best = sc_ok.argmax(axis=1)
            bval = sc_ok[np.arange(len(best)), best]
            hit = bval > -3.0
            anchors_arr = np.asarray(anchors, np.int64)
            person_of[fi[hit]] = anchors_arr[best[hit]]
            sim_to_person[fi[hit]] = bval[hit]
            report("Matching faces to named people", min(s0 + chunk, len(mov_idx)), len(mov_idx))
        person_of = one_face_per_photo(person_of, photo_of, sim_to_person, movable)

    # ---- 2. cluster the rest ---------------------------------------------
    rest = np.where(movable & (person_of < 0))[0]
    report(f"Grouping {len(rest)} faces", 0, len(rest))
    labels = cluster_embeddings(embs[rest], p) if len(rest) else np.zeros(0, np.int64)
    k = int(labels.max()) + 1 if len(labels) and labels.max() >= 0 else 0

    tmp_person = np.full(n, -1, np.int64)  # cluster index per face, -1 = none
    tmp_person[rest] = labels
    tmp_sim = np.zeros(n, np.float32)
    for j in range(k):
        m = rest[labels == j]
        c = normalise(embs[m].mean(axis=0))
        tmp_sim[m] = embs[m] @ c
    tmp_person = one_face_per_photo(tmp_person, photo_of, tmp_sim, np.ones(n, bool))
    sizes = np.bincount(tmp_person[tmp_person >= 0], minlength=k) if k else np.zeros(0, np.int64)
    small = np.where(sizes < max(2, p.min_cluster_size))[0]
    if len(small):
        tmp_person[np.isin(tmp_person, small)] = -1

    # stable ids: map cluster j -> old unnamed person with largest overlap
    unnamed_old = all_people - named
    candidates = []
    for j in range(k):
        m = np.where(tmp_person == j)[0]
        if len(m) == 0:
            continue
        olds, counts = np.unique(old_person[m], return_counts=True)
        for o, c in zip(olds, counts):
            if o >= 0 and int(o) in unnamed_old and int(o) not in locked_people:
                candidates.append((int(c), j, int(o)))
    candidates.sort(reverse=True)
    cluster_to_pid: dict[int, int] = {}
    used: set[int] = set()
    for c, j, o in candidates:
        if j in cluster_to_pid or o in used:
            continue
        cluster_to_pid[j] = o
        used.add(o)
    created = 0
    for j in range(k):
        m = np.where(tmp_person == j)[0]
        if len(m) == 0:
            continue
        if j not in cluster_to_pid:
            cluster_to_pid[j] = db.create_person(None)
            created += 1
        pid = cluster_to_pid[j]
        m_ok = m[rejected[m] != pid]
        person_of[m_ok] = pid
        sim_to_person[m_ok] = tmp_sim[m_ok]

    # ---- write assignments -------------------------------------------------
    report("Saving groups")
    changed = np.where(movable & (person_of != old_person))[0]
    db.conn.executemany("UPDATE faces SET person_id=?, locked=0 WHERE id=?",
                        [(int(person_of[i]) if person_of[i] >= 0 else None, int(ids[i])) for i in changed])
    # delete unnamed people that are now empty
    alive = set(person_of[person_of >= 0].tolist())
    for pid in all_people - named - alive:
        db.delete_person(pid)
    update_centroids(db)
    db.commit()
    summary = {"faces": n, "clusters": k, "created": created,
               "unassigned": int((person_of < 0).sum()), "seconds": round(time.monotonic() - t0, 2)}
    return summary


def update_centroids(db, person_ids: Optional[list[int]] = None) -> None:
    """Recompute centroids (normalised mean of member embeddings). Does not commit."""
    if person_ids is None:
        rows = db.conn.execute("SELECT person_id, embedding FROM faces WHERE person_id IS NOT NULL").fetchall()
        sums: dict[int, np.ndarray] = {}
        for pid, blob in rows:
            v = np.frombuffer(blob, np.float32)
            if pid in sums:
                sums[pid] += v
            else:
                sums[pid] = v.astype(np.float32).copy()
        for (pid,) in db.conn.execute("SELECT id FROM people").fetchall():
            db.set_centroid(pid, normalise(sums[pid]) if pid in sums else None)
        return
    for pid in person_ids:
        if pid is None:
            continue
        rows = db.conn.execute("SELECT embedding FROM faces WHERE person_id=?", (pid,)).fetchall()
        if rows:
            v = np.frombuffer(b"".join(r[0] for r in rows), np.float32).reshape(len(rows), -1)
            db.set_centroid(pid, normalise(v.mean(axis=0)))
        else:
            db.set_centroid(pid, None)


def merge_suggestions(db, person_id: Optional[int] = None, limit: int = 10,
                      threshold: float = 0.33) -> list[tuple[int, int, float]]:
    """(a, b, similarity) for visible people whose centroids are similar, most similar first.
    Pairs of two differently-named people are skipped (the user already decided)."""
    rows = db.conn.execute(
        "SELECT id, name, centroid FROM people WHERE centroid IS NOT NULL AND hidden=0").fetchall()
    if len(rows) < 2:
        return []
    pids = np.array([r[0] for r in rows], np.int64)
    names = [r[1] for r in rows]
    C = normalise(np.stack([np.frombuffer(r[2], np.float32) for r in rows]))
    out = []
    if person_id is not None:
        w = np.where(pids == person_id)[0]
        if len(w) == 0:
            return []
        i = int(w[0])
        s = C @ C[i]
        for j in np.argsort(-s):
            if j == i or s[j] < threshold:
                continue
            if names[i] and names[j] and names[i] != names[j]:
                continue
            out.append((int(pids[i]), int(pids[j]), float(s[j])))
            if len(out) >= limit:
                break
        return out
    S = C @ C.T
    iu = np.triu_indices(len(pids), 1)
    vals = S[iu]
    order = np.argsort(-vals)
    for o in order:
        if vals[o] < threshold:
            break
        i, j = int(iu[0][o]), int(iu[1][o])
        if names[i] and names[j] and names[i] != names[j]:
            continue
        out.append((int(pids[i]), int(pids[j]), float(vals[o])))
        if len(out) >= limit:
            break
    return out
