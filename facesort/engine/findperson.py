"""Find one person: learn a face from a few reference photos, search the library.

Flow (Library methods delegate here):
  analyze_reference_photos -> ReferencePhoto per file (detect + fingerprint, nothing
      written to the library DB; the files may be anywhere)
  reference_from_person    -> ReferencePhoto per chosen face of an existing person
  build_reference          -> ReferenceSet (embeddings, weights, strength + note)
  find_person              -> FindResult (stage "find_saved": all stored faces,
      stage "find_new": the normal scan pipeline on pending photos)
  refine_find              -> FindResult re-scored with the user's Him / Not him answers
  export_find / save_find_as_person

Scoring (all cosine similarities of L2-normalised ArcFace embeddings)
---------------------------------------------------------------------
For a face x and references r_1..r_K with weights w_i:
    top2  = weighted mean (weights w_i) of the 2 highest x.r_i   (x.r_1 when K == 1)
    mean  = x.m, m = normalise(sum w_i r_i)                       (weighted mean reference)
    raw   = 0.6 * top2 + 0.4 * mean
top2 lets one close reference (say, the only photo from the 1980s) carry a face;
the mean term damps a single lucky match. With negatives n_j (faces the user
rejected) and pos = max_i x.r_i, neg = max_j x.n_j:
    raw  -= 1.5 * max(0, neg - pos + 0.05)       and the face cannot be "sure" if neg >= pos
Confirmed faces join the references with weight CONFIRMED_WEIGHT (0.8; a good
reference photo has 0.4 + 0.6*quality, so 0.64..1.0).

Calibration: ArcFace w600k same-person pairs are typically > 0.45 (the same shot
at another size ~0.98, another photo of Obama 0.73-0.78 on the samples), different
people < 0.25 (samples: -0.12..0.21).

Strictness s (0..1, default 0.55) -> thresholds on raw:
    sure      raw >= 0.40 + 0.18*s     (0.40 .. 0.58; 0.499 at 0.55)
    possible  raw >= 0.22 + 0.14*s     (0.22 .. 0.36; 0.297 at 0.55)
Display score (FindMatch.similarity, 0..1, independent of strictness): piecewise
linear raw 0.10 -> 0, 0.30 -> 0.50, 0.50 -> 0.85, 0.85+ -> 1.0.

One match per photo: the best-scoring face that is not rejected. Faces rejected
for this search are never matches. When the reference came from a library person,
faces with rejected_person_id == that person are skipped and faces the user locked
to that person are always sure.

Speed: the stored-face pass streams the faces table in chunks of 20000 rows
(id, photo, size, embedding blob) and scores each chunk with one matmul; only
faces with raw >= POOL_FLOOR (0.18, below every possible threshold) are kept in a
candidate pool, so memory stays small. refine_find re-scores only that pool
(plus any confirmed face not in it): faces that scored below 0.18 against the
original references are not reconsidered after answers. That keeps each answer
instant on 500k faces.

New photos ("find_new"): pipeline.run_scan runs on pending photos with an on_faces
hook that scores each photo's faces right after they are written, so they are
added to the library too. The library is marked as needing regrouping (meta
clustered=0); new faces stay unassigned until the next scan/regroup. The scan uses
the model pack the library was made with (meta model_quality), because embeddings
of buffalo_l and buffalo_s cannot be compared.

Reference quality (0..1) = 0.40*size + 0.35*sharpness + 0.15*frontal + 0.10*detector:
    size      short side of the face box: 30 px -> 0, 110 px -> 1
    sharpness variance of the Laplacian of the aligned 112x112 crop: 40 -> 0, 400 -> 1
              (log scale; sample photos 90..1950, a heavy blur ~60)
    frontal   1 - |yaw|, yaw = (nose x - eye midpoint x) / half the eye distance
    detector  confidence 0.5 -> 0, 0.9 -> 1
Library faces (reference_from_person) have no pixels at hand, so sharpness is
left out and the other terms are re-weighted. angle: |yaw| < 0.3 "front", else
"left"/"right" = the nose points to the image's left/right.
A reference face is weak when its short side < 50 px or sharpness < 0.3 or quality
< 0.4; weak references get lower weight (0.4 + 0.6*quality).

Strength (build_reference):
    weak    1 usable face, or mean quality < 0.35, or a reference whose best
            similarity to all the others is < 0.25 ("may not all be the same person")
    strong  >= 4 faces, mean quality >= 0.5, two or more angles or a natural spread
            (not all near-identical, mean pairwise < 0.92)
    ok      otherwise
"""
from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..db import EMBED_DIM, blob_to_emb
from . import images

log = logging.getLogger(__name__)

CHUNK = 20000
POOL_FLOOR = 0.18
POOL_MAX = 50000
CONFIRMED_WEIGHT = 0.8
TOP_WEIGHT, MEAN_WEIGHT = 0.6, 0.4
NEG_MARGIN, NEG_PENALTY = 0.05, 1.5
MIXED_SIM = 0.25            # a reference this far from every other one: maybe a different person
SAME_SHOT_SIM = 0.92        # references this alike add no variety
REF_DET_THRESHOLD = 0.5
REF_MAX_SIDE = 1600
THUMB = 160
PICK_AREA_RATIO = 0.6       # another face at least this big (area) as the chosen one -> "pick"


# ---------------------------------------------------------------- scoring

def thresholds(strictness: float) -> tuple[float, float]:
    """(sure, possible) thresholds on the raw score for a strictness 0..1."""
    s = float(min(1.0, max(0.0, strictness)))
    return 0.40 + 0.18 * s, 0.22 + 0.14 * s


def display_score(raw) -> np.ndarray:
    """Raw combined cosine -> 0..1 for showing as a percent."""
    return np.interp(np.asarray(raw, np.float64), [0.10, 0.30, 0.50, 0.85], [0.0, 0.50, 0.85, 1.0])


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    if x.ndim == 1:
        return x / max(float(np.linalg.norm(x)), 1e-12)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def score_embeddings(x: np.ndarray, refs: np.ndarray, weights: Optional[np.ndarray] = None,
                     negatives: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """Score faces x [N,512] against the references [K,512]. Returns (raw float32[N],
    can_be_sure bool[N]); see the module docstring."""
    x = np.asarray(x, np.float32).reshape(-1, EMBED_DIM)
    refs = np.asarray(refs, np.float32).reshape(-1, EMBED_DIM)
    k = len(refs)
    if k == 0:
        raise ValueError("no reference faces")
    w = np.ones(k, np.float32) if weights is None else np.maximum(np.asarray(weights, np.float32), 1e-3)
    if len(x) == 0:
        return np.zeros(0, np.float32), np.zeros(0, bool)
    s = x @ refs.T
    if k == 1:
        top = s[:, 0]
    else:
        idx = np.argpartition(-s, 1, axis=1)[:, :2]
        vals = np.take_along_axis(s, idx, axis=1)
        ww = w[idx]
        top = (vals * ww).sum(axis=1) / ww.sum(axis=1)
    m = _normalise((w[:, None] * refs).sum(axis=0))
    raw = TOP_WEIGHT * top + MEAN_WEIGHT * (x @ m)
    can_sure = np.ones(len(x), bool)
    if negatives is not None and len(negatives):
        neg = (x @ np.asarray(negatives, np.float32).reshape(-1, EMBED_DIM).T).max(axis=1)
        pos = s.max(axis=1)
        raw = raw - NEG_PENALTY * np.maximum(0.0, neg - pos + NEG_MARGIN)
        can_sure = neg < pos
    return raw.astype(np.float32), can_sure


# ---------------------------------------------------------------- face quality

def yaw_ratio(lm) -> float:
    """Rough yaw from 5 landmarks (eyes, nose, mouth corners): 0 = frontal, +-1 ~ profile.
    Negative = nose towards the image's left."""
    lm = np.asarray(lm, np.float32).reshape(5, 2)
    eye_mid = (lm[0] + lm[1]) / 2
    half = float(np.linalg.norm(lm[1] - lm[0])) / 2
    if half < 1e-3:
        return 0.0
    return float((lm[2, 0] - eye_mid[0]) / half)


def angle_of(yaw: Optional[float]) -> str:
    if yaw is None or not math.isfinite(yaw):
        return "unknown"
    if abs(yaw) < 0.3:
        return "front"
    return "left" if yaw < 0 else "right"


def sharpness(crop_rgb: np.ndarray) -> float:
    """0..1 from the variance of the Laplacian of an aligned face crop."""
    import cv2
    g = cv2.cvtColor(np.asarray(crop_rgb, np.uint8), cv2.COLOR_RGB2GRAY)
    v = float(cv2.Laplacian(g, cv2.CV_64F).var())
    return float(np.clip((math.log10(max(v, 1e-6)) - math.log10(40)) / (math.log10(400) - math.log10(40)), 0, 1))


def _size_q(short_px: float) -> float:
    return float(np.clip((short_px - 30) / 80.0, 0, 1))


def _det_q(score: float) -> float:
    return float(np.clip((score - 0.5) / 0.4, 0, 1))


def face_quality(short_px: float, det_score: float, yaw: Optional[float],
                 sharp: Optional[float] = None) -> float:
    frontal = 1.0 - float(np.clip(abs(yaw), 0, 1)) if yaw is not None else 0.7
    parts = [(0.40, _size_q(short_px)), (0.15, frontal), (0.10, _det_q(det_score))]
    if sharp is not None:
        parts.append((0.35, sharp))
    return float(sum(w * v for w, v in parts) / sum(w for w, _ in parts))


def _is_weak(short_px: float, sharp: Optional[float], quality: float) -> bool:
    return short_px < 50 or (sharp is not None and sharp < 0.3) or quality < 0.4


def ref_weight(quality: float) -> float:
    return 0.4 + 0.6 * float(np.clip(quality, 0, 1))


def library_quality(db) -> str:
    q = db.get_meta("model_quality")
    return q if q in ("accurate", "fast") else "accurate"


# ---------------------------------------------------------------- references

def analyze_reference_photos(lib, paths: list[str], device: str = "auto",
                             quality: Optional[str] = None):
    from ..library import RefFace, ReferencePhoto
    from .embedder import align_face
    from .pipeline import Models
    models = Models.get(quality or library_quality(lib.db), device)
    out = []
    for path in paths:
        path = str(path)
        try:
            pil, fw, fh = images.open_image(path, max_side=REF_MAX_SIDE)
            img = images._to_rgb(pil)
            scale = img.shape[1] / fw if fw else 1.0
        except Exception as e:  # noqa: BLE001
            log.warning("Could not open reference %s: %s", path, e)
            out.append(ReferencePhoto(path, [], None, "error", "Could not open this photo"))
            continue
        try:
            boxes, scores, lms = models.detector.detect(img, threshold=REF_DET_THRESHOLD)
            keep = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) >= 8 if len(boxes) else []
            boxes, scores, lms = boxes[keep], scores[keep], lms[keep]
            if not len(boxes):
                out.append(ReferencePhoto(path, [], None, "no_face", "No face found in this photo"))
                continue
            crops = [align_face(img, lm) for lm in lms]
            embs = models.embedder.embed_aligned(crops)
        except Exception as e:  # noqa: BLE001
            log.warning("Face analysis failed on %s: %s", path, e)
            out.append(ReferencePhoto(path, [], None, "error", "Could not read faces in this photo"))
            continue
        inv = 1.0 / scale
        bfull = boxes * inv
        areas = (bfull[:, 2] - bfull[:, 0]) * (bfull[:, 3] - bfull[:, 1])
        order = np.argsort(-areas, kind="stable")
        faces, info = [], []
        for idx, i in enumerate(order):
            b = tuple(float(v) for v in bfull[i])
            short = min(b[2] - b[0], b[3] - b[1])
            yaw = yaw_ratio(lms[i])
            sharp = sharpness(crops[i])
            q = face_quality(short, float(scores[i]), yaw, sharp)
            try:
                thumb = images.crop_face_thumbnail(pil, b, fw, fh, THUMB)
            except Exception:  # noqa: BLE001
                thumb = b""
            faces.append(RefFace(idx, b, float(scores[i]), q, thumb, embs[i].astype(np.float32),
                                 angle=angle_of(yaw)))
            info.append((short, sharp, q, angle_of(yaw), float(areas[i])))
        good = [j for j, (sh, sp, q, _a, _ar) in enumerate(info) if not _is_weak(sh, sp, q)]
        chosen = good[0] if good else 0   # faces are sorted largest first
        c_area = info[chosen][4]
        similar = sum(1 for (_s, _p, _q, _a, ar) in info if ar >= PICK_AREA_RATIO * c_area)
        angle = info[chosen][3]
        if similar >= 2:
            status, note = "pick", f"{len(faces)} faces found: click the right one"
        elif _is_weak(info[chosen][0], info[chosen][1], info[chosen][2]):
            small, blurry = info[chosen][0] < 50, info[chosen][1] < 0.3
            status = "weak"
            note = ("Face is small and blurry" if small and blurry else
                    "Face is small: a closer photo works better" if small else
                    "Photo is blurry: a sharper one works better" if blurry else
                    "Face is hard to see: a clearer photo works better")
        else:
            status = "good"
            note = "Clear front view" if angle == "front" else "Clear side view"
        out.append(ReferencePhoto(path, faces, chosen, status, note, angle))
    return out


def reference_from_person(lib, person_id: int, max_faces: int = 12):
    from ..library import RefFace, ReferencePhoto
    rows = lib.db.conn.execute(
        "SELECT f.id, f.x1, f.y1, f.x2, f.y2, f.score, f.landmarks, f.embedding, f.locked, ph.path"
        " FROM faces f JOIN photos ph ON ph.id=f.photo_id WHERE f.person_id=? ORDER BY f.id",
        (person_id,)).fetchall()
    if not rows or max_faces <= 0:
        return []
    embs = np.stack([blob_to_emb(r[7]) for r in rows]).astype(np.float32)
    qual, yaws = [], []
    for r in rows:
        short = min(r[3] - r[1], r[4] - r[2])
        yaw = yaw_ratio(blob_to_emb(r[6])) if r[6] else None
        yaws.append(yaw)
        qual.append(face_quality(short, r[5], yaw) + 0.05 * r[8])
    qual = np.asarray(qual)
    centroid = _normalise(embs.mean(axis=0))
    # outliers (wrongly grouped faces) would be picked first by farthest-point sampling
    ok = np.where(embs @ centroid >= 0.35)[0]
    if len(ok) == 0:
        ok = np.arange(len(rows))
    ok = ok[np.argsort(-qual[ok], kind="stable")]
    n_cand = max(int(math.ceil(len(ok) / 2)), min(len(ok), max_faces))
    cand = ok[:n_cand]
    chosen = [int(cand[0])]
    mind = 1.0 - embs[cand] @ embs[cand[0]]
    while len(chosen) < min(max_faces, len(cand)):
        j = int(np.argmax(mind))
        if mind[j] <= 1e-6:
            break
        chosen.append(int(cand[j]))
        mind = np.minimum(mind, 1.0 - embs[cand] @ embs[cand[j]])
    out = []
    for i in chosen:
        r = rows[i]
        try:
            thumb = lib.face_thumbnail(int(r[0]), THUMB)
        except Exception:  # noqa: BLE001 - file moved etc.
            thumb = b""
        ang = angle_of(yaws[i])
        face = RefFace(0, (r[1], r[2], r[3], r[4]), float(r[5]), float(min(1.0, qual[i])), thumb,
                       embs[i].copy(), angle=ang, face_id=int(r[0]))
        out.append(ReferencePhoto(r[9], [face], 0, "good",
                                  "Front view" if ang == "front" else "Side view" if ang != "unknown"
                                  else "From your library", ang))
    return out


def build_reference(lib, name: str, photos, chosen: Optional[dict[int, int]] = None):
    from ..library import ReferenceSet
    chosen = chosen or {}
    embs, weights, quals, angles, face_ids, photo_no, weak = [], [], [], [], [], [], 0
    for i, ph in enumerate(photos):
        if not ph.faces:
            continue
        fi = chosen.get(i, ph.chosen)
        if fi is None:
            continue
        face = next((f for f in ph.faces if f.index == fi), None)
        if face is None and 0 <= fi < len(ph.faces):
            face = ph.faces[fi]
        if face is None or face.embedding is None:
            continue
        embs.append(_normalise(np.asarray(face.embedding, np.float32).reshape(-1)))
        weights.append(ref_weight(face.quality))
        quals.append(face.quality)
        if (fi == ph.chosen and ph.status == "weak") or face.quality < 0.4:
            weak += 1
        ang = getattr(face, "angle", "unknown")
        if ang == "unknown" and fi == ph.chosen:
            ang = ph.angle
        angles.append(ang)
        if face.face_id is not None:
            face_ids.append(int(face.face_id))
        photo_no.append(i + 1)
    if not embs:
        raise ValueError("No usable face in these photos")
    e = np.stack(embs).astype(np.float32)
    w = np.asarray(weights, np.float32)
    k = len(e)
    mean_q = float(np.mean(quals))
    views = sorted({a for a in angles if a != "unknown"}, key=["front", "left", "right"].index)
    mixed: list[int] = []
    near_same = False
    mean_pair = 1.0
    if k >= 2:
        p = e @ e.T
        np.fill_diagonal(p, -1.0)
        best_other = p.max(axis=1)
        if k == 2:
            if best_other[0] < MIXED_SIM:
                mixed = [photo_no[1]]
        else:
            mixed = [photo_no[i] for i in range(k) if best_other[i] < MIXED_SIM]
        iu = np.triu_indices(k, 1)
        mean_pair = float(p[iu].mean())
        near_same = bool(p[iu].min() >= SAME_SHOT_SIM)

    notes = []
    word = {"front": "front", "left": "left side", "right": "right side"}
    count = f"{k} usable photo{'s' if k != 1 else ''}"
    if views:
        vtxt = ", ".join(word[v] for v in views[:-1]) + (" and " if len(views) > 1 else "") + word[views[-1]]
        notes.append(f"{count}: {vtxt} view{'s' if len(views) > 1 else ''}.")
    else:
        notes.append(f"{count}.")
    if mixed:
        which = " and ".join(str(n) for n in mixed)
        notes.append(f"These photos may not all be the same person (photo {which} looks different).")
    if weak:
        notes.append(f"{weak} {'is' if weak == 1 else 'are'} small or blurry and count{'s' if weak == 1 else ''} less.")
    if k == 1:
        notes.append("Add 3 or 4 more photos of them to find more.")
    elif near_same:
        notes.append("The photos look almost the same: photos from other days or years find more.")
    elif len(views) < 2 and k < 6:
        notes.append("Add a side view to find more.")
    elif k < 4:
        notes.append("Add a photo from another year to find more old pictures.")

    if mixed or k == 1 or mean_q < 0.35:
        strength = "weak"
    elif k >= 4 and mean_q >= 0.5 and not near_same and (len(views) >= 2 or mean_pair < 0.85):
        strength = "strong"
    else:
        strength = "ok"
    person_id = None
    if face_ids and len(face_ids) == k:
        q = ",".join("?" * len(face_ids))
        pids = {r[0] for r in lib.db.conn.execute(f"SELECT person_id FROM faces WHERE id IN ({q})", face_ids)} \
            if lib is not None else set()
        if len(pids) == 1 and None not in pids:
            person_id = int(next(iter(pids)))
    return ReferenceSet(name=name, embeddings=e, weights=w, strength=strength,
                        strength_note=" ".join(notes), face_ids=face_ids, person_id=person_id)


# ---------------------------------------------------------------- search

@dataclass
class Pool:
    """Candidate faces of one search (raw >= POOL_FLOOR at search time)."""
    face_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    photo_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    emb: np.ndarray = field(default_factory=lambda: np.zeros((0, EMBED_DIM), np.float32))
    locked: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))  # locked to the ref person
    paths: dict = field(default_factory=dict)      # photo_id -> path
    mtimes: dict = field(default_factory=dict)     # photo_id -> mtime
    taken: dict = field(default_factory=dict)      # photo_id -> unix time
    _parts: list = field(default_factory=list)

    def add(self, face_ids, photo_ids, emb, locked) -> None:
        if len(face_ids):
            self._parts.append((np.asarray(face_ids, np.int64), np.asarray(photo_ids, np.int64),
                                np.asarray(emb, np.float32).reshape(-1, EMBED_DIM), np.asarray(locked, bool)))

    def flush(self) -> None:
        if self._parts:
            parts = [(self.face_ids, self.photo_ids, self.emb, self.locked)] + self._parts
            self._parts = []
            self.face_ids = np.concatenate([p[0] for p in parts])
            self.photo_ids = np.concatenate([p[1] for p in parts])
            self.emb = np.concatenate([p[2] for p in parts])
            self.locked = np.concatenate([p[3] for p in parts])

    def __len__(self) -> int:
        self.flush()
        return len(self.face_ids)


def photo_taken(path: str, mtime: Optional[float] = None) -> Optional[float]:
    """EXIF DateTimeOriginal (local time) as a unix time, else the file mtime."""
    from PIL import Image
    try:
        with Image.open(images.long_path(path)) as im:
            ex = im.getexif()
            s = None
            try:
                s = ex.get_ifd(0x8769).get(36867) or ex.get_ifd(0x8769).get(36868)
            except Exception:  # noqa: BLE001
                s = None
            s = s or ex.get(306)
            if s:
                s = str(s).strip().replace("\x00", "")
                t = time.strptime(s[:19], "%Y:%m:%d %H:%M:%S")
                if t.tm_year >= 1900:
                    return time.mktime(t)
    except Exception:  # noqa: BLE001 - unreadable/odd EXIF: fall back to mtime
        pass
    if mtime is not None:
        return float(mtime)
    try:
        return os.path.getmtime(images.long_path(path))
    except OSError:
        return None


def _rescore(pool: Pool, refs, weights, negatives) -> tuple[np.ndarray, np.ndarray]:
    pool.flush()
    if not len(pool.face_ids):
        return np.zeros(0, np.float32), np.zeros(0, bool)
    raws, sures = [], []
    for i in range(0, len(pool.face_ids), CHUNK):
        r, c = score_embeddings(pool.emb[i:i + CHUNK], refs, weights, negatives)
        raws.append(r)
        sures.append(c)
    return np.concatenate(raws), np.concatenate(sures)


def _best_per_photo(pool: Pool, raw: np.ndarray, can_sure: np.ndarray, strictness: float,
                    confirmed: set, rejected: set):
    """Returns indices into the pool (one per photo) and their sure flags."""
    sure_t, poss_t = thresholds(strictness)
    n = len(raw)
    if n == 0:
        return np.zeros(0, np.int64), np.zeros(0, bool)
    conf = np.isin(pool.face_ids, list(confirmed)) if confirmed else np.zeros(n, bool)
    rej = np.isin(pool.face_ids, list(rejected)) if rejected else np.zeros(n, bool)
    forced = (conf | pool.locked) & ~rej
    keep = ~rej & (forced | (raw >= poss_t))
    idx = np.where(keep)[0]
    if len(idx) == 0:
        return idx, np.zeros(0, bool)
    prio = raw[idx] + 10.0 * conf[idx] + 5.0 * pool.locked[idx]
    order = np.lexsort((-prio, pool.photo_ids[idx]))
    srt = idx[order]
    first = np.ones(len(srt), bool)
    first[1:] = pool.photo_ids[srt][1:] != pool.photo_ids[srt][:-1]
    best = srt[first]
    sure = forced[best] | ((raw[best] >= sure_t) & can_sure[best])
    return best, sure


def _counts(pool, refs, weights, negatives, strictness) -> tuple[int, int]:
    raw, cs = _rescore(pool, refs, weights, negatives)
    best, sure = _best_per_photo(pool, raw, cs, strictness, set(), set())
    return int(sure.sum()), int(len(best) - sure.sum())


def _make_matches(lib, pool: Pool, raw, can_sure, strictness, confirmed, rejected):
    from ..library import FindMatch
    best, sure = _best_per_photo(pool, raw, can_sure, strictness, confirmed, rejected)
    missing = [int(p) for p in pool.photo_ids[best] if int(p) not in pool.paths]
    _load_paths(lib, pool, missing)
    out = []
    for i, s in zip(best, sure):
        pid = int(pool.photo_ids[i])
        if pid not in pool.taken:
            pool.taken[pid] = photo_taken(pool.paths.get(pid, ""), pool.mtimes.get(pid))
        out.append(FindMatch(int(pool.face_ids[i]), pid, pool.paths.get(pid, ""),
                             float(display_score(raw[i])), bool(s), pool.taken[pid]))
    out.sort(key=lambda m: (-m.similarity, m.path))
    return out


def _load_paths(lib, pool: Pool, photo_ids) -> None:
    ids = list(dict.fromkeys(int(p) for p in photo_ids))
    for i in range(0, len(ids), 500):
        part = ids[i:i + 500]
        q = ",".join("?" * len(part))
        for pid, path, mtime in lib.db.conn.execute(
                f"SELECT id, path, mtime FROM photos WHERE id IN ({q})", part):
            pool.paths[pid] = path
            pool.mtimes[pid] = mtime


def _trim_pool(pool: Pool, refs, weights) -> None:
    pool.flush()
    if len(pool.face_ids) > POOL_MAX:
        raw, _ = _rescore(pool, refs, weights, None)
        keep = np.sort(np.argsort(-raw, kind="stable")[:POOL_MAX])
        pool.face_ids, pool.photo_ids = pool.face_ids[keep], pool.photo_ids[keep]
        pool.emb, pool.locked = pool.emb[keep], pool.locked[keep]


def find_person(lib, ref, options, progress=None, cancel=None, pause=None):
    from ..library import FindResult, Progress, ScanOptions
    t0 = time.monotonic()
    refs = np.asarray(ref.embeddings, np.float32).reshape(-1, EMBED_DIM)
    if not len(refs):
        raise ValueError("The reference has no faces")
    weights = np.asarray(ref.weights if ref.weights is not None else np.ones(len(refs)), np.float32)
    negatives = getattr(ref, "negatives", None)
    strictness = float(options.strictness)
    scan_opts = options.scan_options or ScanOptions()
    min_px = 0 if options.include_small_faces else scan_opts.min_face_px
    ref_person = getattr(ref, "person_id", None)
    rp = -2 if ref_person is None else int(ref_person)
    pool = Pool()
    db = lib.db
    from .pipeline import RateMeter
    meter = RateMeter()
    last = 0.0

    def report(stage, done, total, msg, force=False, rate=None, eta=None):
        nonlocal last
        now = time.monotonic()
        if progress and (force or now - last > 0.25):
            last = now
            sure, poss = _counts(pool, refs, weights, negatives, strictness)
            if rate is None:
                rate = meter.add(done)
                eta = (total - done) / rate if rate > 0 and total else 0.0
            progress(Progress(stage, done, total, faces_found=sure, people=poss, rate=rate,
                              eta_seconds=eta or 0.0, message=msg))

    def take(meta: np.ndarray, emb: np.ndarray) -> None:
        # meta columns: id, photo_id, w, h, locked, person_id, rejected_person_id
        ok = np.ones(len(meta), bool)
        if min_px:
            ok &= np.minimum(meta[:, 2], meta[:, 3]) >= min_px
        ok &= meta[:, 6] != rp
        if not ok.any():
            return
        meta, emb = meta[ok], emb[ok]
        raw, _ = score_embeddings(emb, refs, weights, negatives)
        locked = (meta[:, 4] == 1) & (meta[:, 5] == rp)
        sel = (raw >= POOL_FLOOR) | locked
        pool.add(meta[sel, 0].astype(np.int64), meta[sel, 1].astype(np.int64), emb[sel], locked[sel])

    # ---- stage 1: stored faces
    total = int(db.conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0])
    report("find_saved", 0, total, "Checking faces found before", force=True)
    cur = db.conn.cursor()
    cur.row_factory = None   # plain tuples: sqlite3.Row costs ~10% on 500k rows
    cur.execute(
        "SELECT id, photo_id, x2-x1, y2-y1, locked, IFNULL(person_id,-1), IFNULL(rejected_person_id,-1),"
        " embedding FROM faces")
    done = 0
    cancelled = False
    while True:
        if pause is not None and pause.paused:
            report("find_saved", done, total, "Paused", force=True)
            pause.wait(cancel)
        if cancel is not None and cancel.cancelled:
            cancelled = True
            break
        rows = cur.fetchmany(CHUNK)
        if not rows:
            break
        cols = list(zip(*rows))
        meta = np.array(cols[:7], np.float64).T
        emb = np.frombuffer(b"".join(cols[7]), np.float32).reshape(len(rows), EMBED_DIM)
        take(meta, emb)
        done += len(rows)
        if len(pool._parts) > 20:
            _trim_pool(pool, refs, weights)
        report("find_saved", done, total, "Checking faces found before")
    cur.close()
    _trim_pool(pool, refs, weights)
    report("find_saved", done, total, "Checked faces found before", force=True)

    # ---- stage 2: photos not scanned yet
    if options.scan_new_photos and not cancelled:
        from dataclasses import replace
        from .pipeline import run_scan
        lib_q = db.get_meta("model_quality")
        if lib_q in ("accurate", "fast") and scan_opts.quality != lib_q:
            log.info("Find: using the library's model pack %s for new photos", lib_q)
            scan_opts = replace(scan_opts, quality=lib_q)

        def on_faces(photo_id, path, face_ids, boxes, embs):
            if not len(face_ids):
                return
            b = np.asarray(boxes, np.float64).reshape(-1, 4)
            n = len(face_ids)
            meta = np.column_stack([np.asarray(face_ids, np.float64), np.full(n, photo_id, np.float64),
                                    b[:, 2] - b[:, 0], b[:, 3] - b[:, 1], np.zeros(n), np.full(n, -1.0),
                                    np.full(n, -1.0)])
            pool.paths[int(photo_id)] = path
            take(meta, np.asarray(embs, np.float32))

        def fwd(p):
            if p.stage == "discover":
                report("find_new", p.done, 0, "Looking for new photos" + (f" ({p.done} found)" if p.done else ""),
                       rate=0.0, eta=0.0)
            elif p.stage == "detect":
                report("find_new", p.done, p.total, p.message or "Checking new photos",
                       force=p.done == p.total, rate=p.rate, eta=p.eta_seconds)

        summ = run_scan(lib, scan_opts, fwd, cancel, pause, on_faces=on_faces)
        lib.last_scan_summary = summ
        if summ.get("processed", 0) or summ.get("removed", 0):
            db.set_meta("clustered", "0")
        if summ.get("cancelled"):
            cancelled = True
        # photos that vanished during discovery
        pool.flush()
        if len(pool.photo_ids) and summ.get("removed", 0):
            alive = {r[0] for r in db.conn.execute("SELECT id FROM faces")}
            keep = np.isin(pool.face_ids, list(alive))
            pool.face_ids, pool.photo_ids = pool.face_ids[keep], pool.photo_ids[keep]
            pool.emb, pool.locked = pool.emb[keep], pool.locked[keep]

    raw, cs = _rescore(pool, refs, weights, negatives)
    matches = _make_matches(lib, pool, raw, cs, strictness, set(), set())
    searched = int(db.conn.execute("SELECT COUNT(*) FROM photos WHERE status='done'").fetchone()[0])
    res = FindResult(reference=ref, matches=matches, searched_photos=searched,
                     seconds=round(time.monotonic() - t0, 3), strictness=strictness,
                     base_reference=ref, pool=pool, cancelled=cancelled)
    if progress:
        progress(Progress("done", searched, searched, faces_found=len(res.sure), people=len(res.possible),
                          message="Search stopped" if cancelled else "Search finished"))
    return res


def _answers(result, confirmed, rejected) -> tuple[set, set]:
    """Combine answers kept on the result with new ones (a new answer wins)."""
    new_c = {int(i) for i in (confirmed or [])}
    new_r = {int(i) for i in (rejected or [])}
    conf = (set(getattr(result, "confirmed_ids", ()) or ()) - new_r) | new_c
    rej = (set(getattr(result, "rejected_ids", ()) or ()) - new_c) | new_r
    return conf - rej, rej


def _face_embeddings(db, face_ids) -> dict[int, tuple[int, np.ndarray]]:
    out = {}
    ids = [int(i) for i in face_ids]
    for i in range(0, len(ids), 500):
        part = ids[i:i + 500]
        q = ",".join("?" * len(part))
        for fid, pid, blob in db.conn.execute(f"SELECT id, photo_id, embedding FROM faces WHERE id IN ({q})", part):
            out[int(fid)] = (int(pid), blob_to_emb(blob).astype(np.float32))
    return out


def refine_find(lib, result, confirmed_face_ids, rejected_face_ids, strictness=None):
    from ..library import FindResult, ReferenceSet
    t0 = time.monotonic()
    base = getattr(result, "base_reference", None) or result.reference
    strictness = float(result.strictness if strictness is None else strictness)
    conf, rej = _answers(result, confirmed_face_ids, rejected_face_ids)
    pool = getattr(result, "pool", None)
    if pool is None:
        # result without a pool (e.g. built elsewhere): rebuild it from its matches' faces
        pool = Pool()
        ids = [m.face_id for m in result.matches]
        embs = _face_embeddings(lib.db, ids)
        keep = [i for i in ids if i in embs]
        pool.add(keep, [embs[i][0] for i in keep], [embs[i][1] for i in keep], np.zeros(len(keep), bool))
        for m in result.matches:
            pool.paths[m.photo_id] = m.path
            if m.taken is not None:
                pool.taken[m.photo_id] = m.taken
    pool.flush()
    # never mutate the input's pool: refines may overlap in worker threads
    pool = Pool(pool.face_ids, pool.photo_ids, pool.emb, pool.locked,
                dict(pool.paths), dict(pool.mtimes), dict(pool.taken))
    known = set(pool.face_ids.tolist())
    need = (conf | rej) - known
    embs = _face_embeddings(lib.db, need) if need else {}
    extra_conf = [i for i in conf - known if i in embs]
    if extra_conf:   # confirmed faces outside the pool still become matches
        pool.add(extra_conf, [embs[i][0] for i in extra_conf], [embs[i][1] for i in extra_conf],
                 np.zeros(len(extra_conf), bool))
        pool.flush()    # concatenates into new arrays
    pos_of = {int(f): i for i, f in enumerate(pool.face_ids.tolist())}

    def emb_of(fid):
        if fid in pos_of:
            return pool.emb[pos_of[fid]]
        return embs[fid][1] if fid in embs else None

    base_e = np.asarray(base.embeddings, np.float32).reshape(-1, EMBED_DIM)
    base_w = np.asarray(base.weights if base.weights is not None else np.ones(len(base_e)), np.float32)
    ce = [e for e in (emb_of(f) for f in sorted(conf)) if e is not None]
    re_ = [e for e in (emb_of(f) for f in sorted(rej)) if e is not None]
    base_neg = getattr(base, "negatives", None)
    refs = np.concatenate([base_e, np.stack(ce)]) if ce else base_e
    weights = np.concatenate([base_w, np.full(len(ce), CONFIRMED_WEIGHT, np.float32)]) if ce else base_w
    negs = np.stack(re_) if re_ else None
    if base_neg is not None and len(base_neg):
        negs = np.concatenate([np.asarray(base_neg, np.float32).reshape(-1, EMBED_DIM)] + ([negs] if negs is not None else []))
    raw, cs = _rescore(pool, refs, weights, negs)
    matches = _make_matches(lib, pool, raw, cs, strictness, conf, rej)
    new_ref = ReferenceSet(name=base.name, embeddings=refs, weights=weights, strength=base.strength,
                           strength_note=base.strength_note, face_ids=list(getattr(base, "face_ids", []) or []),
                           person_id=getattr(base, "person_id", None), negatives=negs)
    return FindResult(reference=new_ref, matches=matches, searched_photos=result.searched_photos,
                      seconds=round(time.monotonic() - t0, 3), strictness=strictness,
                      confirmed_ids=sorted(conf), rejected_ids=sorted(rej), base_reference=base,
                      pool=pool, cancelled=getattr(result, "cancelled", False))


# ---------------------------------------------------------------- export / save

def export_find(lib, result, options, confirmed_face_ids=None, rejected_face_ids=None,
                removed_photo_ids=None, progress=None, cancel=None) -> dict[str, int]:
    from ..library import Progress
    from .exporter import mark_export_dir, place_unique
    if not str(options.output_dir):
        raise ValueError("FindExportOptions.output_dir is empty")
    conf, rej = _answers(result, confirmed_face_ids, rejected_face_ids)
    removed = {int(i) for i in (removed_photo_ids or [])}
    out = Path(options.output_dir)
    mark_export_dir(out)

    def year_dir(base: Path, m) -> Path:
        if not options.by_year:
            return base
        t = m.taken if m.taken is not None else photo_taken(m.path)
        return base / (str(time.localtime(t).tm_year) if t is not None else "Unknown year")

    plan: dict[Path, list[str]] = {}
    n_main = n_check = 0
    for m in result.matches:
        if m.face_id in rej or m.photo_id in removed:
            continue
        if m.sure or m.face_id in conf:
            plan.setdefault(year_dir(out, m), []).append(m.path)
            n_main += 1
        elif options.unchecked == "subfolder":
            plan.setdefault(year_dir(out / "Check", m), []).append(m.path)
            n_check += 1
    stats = {"linked": 0, "copied": 0, "skipped": 0, "fallbacks": 0, "errors": 0}
    counts = {"main": 0, "check": 0}
    total = n_main + n_check
    done = 0
    check_root = out / "Check"
    for d in sorted(plan):
        d.mkdir(parents=True, exist_ok=True)
        used: dict[str, str] = {}
        key = "check" if options.unchecked == "subfolder" and (d == check_root or check_root in d.parents) else "main"
        for src in sorted(set(plan[d])):
            if cancel is not None and cancel.cancelled:
                break
            done += 1
            if place_unique(src, d, used, options.mode, stats) is not None:
                counts[key] += 1
            if progress and (done % 25 == 0 or done == total):
                progress(Progress("export", done, total, message=d.name))
    lib._remember_export_dir(str(out))
    if progress:
        progress(Progress("done", done, total, message="Export finished"))
    return {"exported": counts["main"], "check": counts["check"], "linked": stats["linked"],
            "copied": stats["copied"], "skipped": stats["skipped"], "errors": stats["errors"],
            "fallbacks": stats["fallbacks"]}


def save_find_as_person(lib, result, name: str, confirmed_face_ids=None, rejected_face_ids=None) -> int:
    from .cluster import update_centroids
    name = (name or "").strip()
    if not name:
        raise ValueError("A name is needed")
    db = lib.db
    conf, rej = _answers(result, confirmed_face_ids, rejected_face_ids)
    r = db.conn.execute("SELECT id FROM people WHERE name=? ORDER BY id LIMIT 1", (name,)).fetchone()
    pid = int(r[0]) if r else db.create_person(name)
    ids = {m.face_id for m in result.matches if m.sure} | conf
    ids -= rej
    ids = sorted(int(i) for i in ids)
    old = set()
    for i in range(0, len(ids), 500):
        part = ids[i:i + 500]
        q = ",".join("?" * len(part))
        old |= {row[0] for row in db.conn.execute(
            f"SELECT DISTINCT person_id FROM faces WHERE id IN ({q}) AND person_id IS NOT NULL", part)}
    db.assign_faces(ids, pid, locked=True)
    db.conn.executemany("UPDATE faces SET rejected_person_id=NULL WHERE id=? AND rejected_person_id=?",
                        [(i, pid) for i in ids])
    for fid in sorted(rej):
        row = db.conn.execute("SELECT person_id FROM faces WHERE id=?", (int(fid),)).fetchone()
        if row is None:
            continue
        if row[0] == pid:
            old.add(pid)
            db.reject_face(int(fid))
        else:
            db.conn.execute("UPDATE faces SET rejected_person_id=? WHERE id=? AND rejected_person_id IS NULL",
                            (pid, int(fid)))
    old.discard(pid)
    update_centroids(db, [pid, *sorted(old)])
    for o in old:
        lib._drop_if_empty_unnamed(o)
    db.commit()
    return pid
