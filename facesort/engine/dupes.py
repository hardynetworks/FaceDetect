"""Duplicate / similar photo finder engine (facesort.duplicates is the thin API).

Pipeline
  discover   iter_image_files (IMAGE_EXTS, hidden/system and SKIP_DIRS folders,
             FaceSort export / review folders with a .facesort-export marker,
             DupOptions.skip_dirs, the app data folder), files >= min_file_bytes.
  hash       a small thread pool reads + decodes (EXIF-upright, <= 512 px) the
             files that are new or changed since the last scan, and computes:
               sha1        full-file SHA-1, only for files whose size is shared
                           with another file (only those can be byte-identical)
               phash x5    64-bit DCT pHash (32x32 grey, top-left 8x8 DCT, > median)
                           of the image and of its 90/180/270-rotated and mirrored
                           versions
               dhash x5    64-bit difference hash (9x8 grey), same 5 variants
               width/height (upright, full size), EXIF DateTimeOriginal,
               sharpness   variance of the Laplacian of the <= 512 px grey image
  embed      "similar" only: whole-image embedding (engine/imgembed.py) on the
             GPU in batches. Files that need hashes and an embedding are decoded
             once (in the hash pass).
  group      union-find over exact (equal sha1), near (pHash/dHash Hamming) and
             similar (cosine) edges; one suggested keeper per group.

Everything per file is cached in <app data>/duplicates/cache.db keyed by
(path, size, mtime); unchanged files are never read again.

Near stage (scales to 100k+ photos): multi-index hashing. The 64 pHash bits are
cut into m chunks of b bits; if two hashes differ in <= T bits, then by the
pigeonhole principle at least one chunk differs in <= floor(T/m) bits. For each
chunk we build a counting-sort table (bucket start offsets for all 2^b keys);
every query enumerates the keys within floor(T/m) bits of its own chunk and
reads the matching buckets, all vectorised with numpy over blocks of queries.
Candidates are verified with a full 64-bit popcount (pHash <= T and dHash
<= T + 4). m is picked per T by a cost model (bucket lookups vs candidates).
Exact-copies are collapsed to one representative first. Rotated / mirrored
copies: each image is also queried with its 4 rotated/mirrored pHashes against
the upright hashes of all images (the set is closed under inverse, so every
pair is found from one side), with threshold min(T, ROT_T_MAX). The
(variant, chunk) jobs run in a thread pool (numpy releases the GIL). Measured:
100k random hashes at the default sensitivity (T=8) take ~2 s on 4 cores.

Similar stage: embeddings sorted by time (EXIF time, else mtime); a blocked
matmul compares each block only with the rows inside the time window (or all
rows when the window is None). Edges >= threshold, strongest first, are merged
with union-find guarded against long chains: two groups (a single photo is a
group of one) are joined only if their medoids are >= threshold to each other,
or the edge itself is >= threshold + CHAIN_MARGIN (0.03) and the medoids are
still >= threshold - CHAIN_SLACK (0.08). As a chain grows its medoid stays in
the middle, so a slow drift (a pan, a sunset) stops growing instead of
swallowing a whole afternoon.

Sensitivity (0 strict .. 1 loose) -> thresholds
  near     pHash Hamming T = round(4 + 8 * s)   (4..12, default 0.5 -> 8)
           dHash Hamming <= T + 4; rotated/mirrored matches <= min(T, 6)
  similar  cosine >= hi - (hi - lo) * s, per model (imgembed.MODEL_SPECS):
           DINOv2-small 0.92..0.80 (default 0.86), CLIP ViT-B/32 0.95..0.87
"""
from __future__ import annotations

import csv
import hashlib
import io
import itertools
import logging
import os
import re
import shutil
import sqlite3
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Optional

import numpy as np

from ..config import app_data_dir
from . import images

log = logging.getLogger(__name__)

NEAR_T_MIN, NEAR_T_MAX = 4, 12
DHASH_EXTRA = 4
ROT_T_MAX = 6
CHAIN_MARGIN = 0.03
CHAIN_SLACK = 0.08
HASH_SIDE = 512
COMMIT_EVERY = 200
KIND_RANK = {"exact": 0, "near": 1, "similar": 2}
LEVEL_RANK = KIND_RANK
_COPY_RE = re.compile(r"(copy|kopie|copie|kopia|\(\d+\)|[-_ ]edited|[-_ ]bearbeitet|(?<=[a-z])[_-]\d{1,2})$"
                      r"|^copy of |[ _-]copy[ _-]?\d*$", re.I)
_SHA_CHUNK = 1 << 20


def dup_dir() -> Path:
    p = app_data_dir() / "duplicates"
    p.mkdir(parents=True, exist_ok=True)
    return p


def near_threshold(sensitivity: float) -> int:
    s = min(1.0, max(0.0, float(sensitivity)))
    return int(round(NEAR_T_MIN + (NEAR_T_MAX - NEAR_T_MIN) * s))


def similar_threshold(sensitivity: float, model: Optional[str]) -> float:
    from .imgembed import thresholds
    hi, lo = thresholds(model)
    s = min(1.0, max(0.0, float(sensitivity)))
    return float(hi - (hi - lo) * s)


def is_copy_name(path: str) -> bool:
    stem = os.path.splitext(os.path.basename(path))[0].strip()
    return bool(_COPY_RE.search(stem))


# ---------------------------------------------------------------- hashing

def _bits_to_u64(bits: np.ndarray) -> np.uint64:
    """bits: bool[64] -> uint64 (bit k = bits[k])."""
    return np.packbits(bits.astype(np.uint8), bitorder="little").view("<u8")[0]


def _transforms(a: np.ndarray) -> list[np.ndarray]:
    """identity, rot90, rot180, rot270 (counter-clockwise), mirror (left-right)."""
    return [a, np.rot90(a, 1), np.rot90(a, 2), np.rot90(a, 3), a[:, ::-1]]


def image_hashes(grey: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """grey uint8/float [H,W] -> (phash uint64[5], dhash uint64[5]) for the 5 variants."""
    import cv2
    g = np.asarray(grey, np.float32)
    g64 = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA)
    ph = np.zeros(5, np.uint64)
    dh = np.zeros(5, np.uint64)
    for k, t in enumerate(_transforms(g64)):
        t = np.ascontiguousarray(t)
        g32 = cv2.resize(t, (32, 32), interpolation=cv2.INTER_AREA)
        low = cv2.dct(g32)[:8, :8].ravel()
        ph[k] = _bits_to_u64(low > np.median(low[1:]))
        g98 = cv2.resize(t, (9, 8), interpolation=cv2.INTER_AREA)
        dh[k] = _bits_to_u64((g98[:, 1:] > g98[:, :-1]).ravel())
    return ph, dh


def sharpness_of(grey: np.ndarray) -> float:
    import cv2
    return float(cv2.Laplacian(np.asarray(grey, np.uint8), cv2.CV_64F).var())


def exif_taken(data: bytes) -> Optional[float]:
    """EXIF DateTimeOriginal (else DateTimeDigitized) as a unix time (local clock), or None."""
    from PIL import Image
    try:
        ex = Image.open(io.BytesIO(data)).getexif()
        ifd = ex.get_ifd(0x8769)
        s = ifd.get(0x9003) or ifd.get(0x9004)
        if not s:
            return None
        s = str(s).strip().replace("\x00", "")[:19]
        return time.mktime(time.strptime(s, "%Y:%m:%d %H:%M:%S"))
    except Exception:  # noqa: BLE001 - no / broken EXIF
        return None


def sha1_of(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def sha1_file(path: str) -> str:
    h = hashlib.sha1()
    with open(images.long_path(path), "rb") as f:
        while True:
            b = f.read(_SHA_CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@dataclass
class Analysed:
    idx: int
    sha1: Optional[str] = None
    ph: Optional[np.ndarray] = None
    dh: Optional[np.ndarray] = None
    width: int = 0
    height: int = 0
    taken: Optional[float] = None
    sharpness: float = 0.0
    blob: Optional[np.ndarray] = None     # preprocessed embedding input
    error: Optional[str] = None


def analyse(idx: int, path: str, need_sha: bool, need_hash: bool, prep=None) -> Analysed:
    """Worker-thread job: everything a file needs, from one read of its bytes."""
    out = Analysed(idx)
    try:
        if need_sha and not need_hash and prep is None:
            out.sha1 = sha1_file(path)
            return out
        data = images.read_bytes(path)
        if need_sha:
            out.sha1 = sha1_of(data)
        im, fw, fh = images.open_image(path, max_side=HASH_SIDE, data=data)
        out.width, out.height = int(fw), int(fh)
        if need_hash:
            grey = np.asarray(im.convert("L"))
            out.ph, out.dh = image_hashes(grey)
            out.sharpness = sharpness_of(grey)
            out.taken = exif_taken(data)
        if prep is not None:
            out.blob = prep(im)
    except Exception as e:  # noqa: BLE001 - any failure marks the file
        out.error = f"{type(e).__name__}: {e}"[:300]
    return out


# ---------------------------------------------------------------- cache

def _s64(u) -> int:
    return int(np.asarray(u, np.uint64).view(np.int64))


class DupCache:
    """SQLite cache of per-file results; one connection per thread (open/close per job)."""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS files(
        key TEXT PRIMARY KEY,         -- normcase(path)
        path TEXT NOT NULL,
        size INTEGER NOT NULL,
        mtime REAL NOT NULL,
        sha1 TEXT,
        phash INTEGER,                -- signed int64 view of the upright pHash
        dhash INTEGER,
        variants BLOB,                -- uint64[10]: pHash x5, dHash x5 (id, r90, r180, r270, mirror)
        width INTEGER, height INTEGER,
        taken REAL,                   -- EXIF DateTimeOriginal (unix)
        sharpness REAL,
        error TEXT,
        emb BLOB, emb_model TEXT,
        updated REAL
    );
    """

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else dup_dir() / "cache.db"
        self.conn = sqlite3.connect(str(self.path), timeout=30)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(self.SCHEMA)

    def close(self) -> None:
        try:
            self.conn.commit()
        finally:
            self.conn.close()

    def load(self, keys: list[str]) -> dict[str, tuple]:
        out = {}
        cols = "key, path, size, mtime, sha1, variants, width, height, taken, sharpness, error, emb, emb_model"
        for i in range(0, len(keys), 900):
            part = keys[i:i + 900]
            q = f"SELECT {cols} FROM files WHERE key IN ({','.join('?' * len(part))})"
            for r in self.conn.execute(q, part):
                out[r[0]] = r
        return out

    def reset(self, key: str, path: str, size: int, mtime: float) -> None:
        self.conn.execute("INSERT OR REPLACE INTO files(key, path, size, mtime, updated) VALUES(?,?,?,?,?)",
                          (key, path, size, mtime, time.time()))

    def save(self, key: str, a: Analysed, emb: Optional[np.ndarray], model: Optional[str]) -> None:
        sets, vals = [], []
        if a.sha1 is not None:
            sets.append("sha1=?"); vals.append(a.sha1)
        if a.error is not None:
            sets.append("error=?"); vals.append(a.error)
        if a.width:
            sets += ["width=?", "height=?"]; vals += [a.width, a.height]
        if a.ph is not None:
            sets += ["phash=?", "dhash=?", "variants=?", "taken=?", "sharpness=?"]
            vals += [_s64(a.ph[0]), _s64(a.dh[0]),
                     np.concatenate([a.ph, a.dh]).astype("<u8").tobytes(), a.taken, a.sharpness]
        if emb is not None:
            sets += ["emb=?", "emb_model=?"]; vals += [np.asarray(emb, "<f4").tobytes(), model]
        if not sets:
            return
        sets.append("updated=?"); vals.append(time.time())
        self.conn.execute(f"UPDATE files SET {', '.join(sets)} WHERE key=?", (*vals, key))

    def prune(self, root: str, seen: set[str]) -> int:
        """Forget files under root that were not seen and no longer exist."""
        prefix = os.path.normcase(os.path.join(os.path.abspath(root), ""))
        gone = []
        for (k, p) in self.conn.execute("SELECT key, path FROM files WHERE key >= ? AND key < ?",
                                        (prefix, prefix + "\uffff")):
            if k not in seen and not os.path.exists(images.long_path(p)):
                gone.append((k,))
        if gone:
            self.conn.executemany("DELETE FROM files WHERE key=?", gone)
        return len(gone)

    def commit(self) -> None:
        self.conn.commit()


# ---------------------------------------------------------------- per-file data kept in a result

@dataclass
class ScanData:
    """Arrays over the scanned files (index i), enough to regroup without I/O."""
    paths: list[str]
    size: np.ndarray          # int64
    mtime: np.ndarray         # float64
    sha1: list[Optional[str]]
    has_hash: np.ndarray      # bool
    ph: np.ndarray            # uint64 [N,5]
    dh: np.ndarray            # uint64 [N,5]
    width: np.ndarray         # int32
    height: np.ndarray
    taken: np.ndarray         # float64, nan = none
    sharp: np.ndarray         # float32
    emb: Optional[np.ndarray] = None   # float32 [N,D] (rows without one are 0)
    has_emb: Optional[np.ndarray] = None
    model: Optional[str] = None

    def __len__(self) -> int:
        return len(self.paths)

    def time_of(self) -> np.ndarray:
        return np.where(np.isnan(self.taken), self.mtime, self.taken)


def _empty_data() -> ScanData:
    return ScanData([], np.zeros(0, np.int64), np.zeros(0), [], np.zeros(0, bool), np.zeros((0, 5), np.uint64),
                    np.zeros((0, 5), np.uint64), np.zeros(0, np.int32), np.zeros(0, np.int32),
                    np.zeros(0), np.zeros(0, np.float32))


# ---------------------------------------------------------------- near: multi-index hashing

_MASKS: dict[tuple[int, int], np.ndarray] = {}


def _masks(bits: int, r: int) -> np.ndarray:
    key = (bits, r)
    if key not in _MASKS:
        out = [0]
        for k in range(1, r + 1):
            for c in itertools.combinations(range(bits), k):
                out.append(sum(1 << b for b in c))
        _MASKS[key] = np.array(out, np.int32)
    return _MASKS[key]


# chunks per threshold, measured on 100k random hashes (numpy, 4 cores); the cost
# model below is only used for thresholds outside this table
_MIH_M = {0: 3, 1: 3, 2: 3, 3: 3, 4: 5, 5: 3, 6: 4, 7: 4, 8: 3, 9: 5, 10: 4, 11: 4, 12: 5}


def mih_plan(T: int, n: int) -> int:
    """Number of chunks m for threshold T (bucket lookups vs candidate checks)."""
    if T in _MIH_M:
        return _MIH_M[T]
    best = None
    for m in range(2, 9):
        b = 64 // m
        if b > 22:
            continue
        r = T // m
        probes = sum(comb(b + 1, k) for k in range(r + 1))
        cost = m * probes * (1.0 + 0.25 * n / 2 ** b)
        if best is None or cost < best[0]:
            best = (cost, m)
    return best[1]


def _chunk_job(index: np.ndarray, dindex: np.ndarray, q: np.ndarray, dq: np.ndarray, T: int,
               m: int, c: int, sym: bool, block: int = 1 << 14) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    widths = [64 // m + (1 if i < 64 % m else 0) for i in range(m)]
    b = widths[c]
    sh = np.uint64(sum(widths[:c]))
    kmask = np.uint64((1 << b) - 1)
    r = T // m
    keys = ((index >> sh) & kmask).astype(np.int32)
    order = np.argsort(keys, kind="stable").astype(np.int32)
    starts = np.zeros((1 << b) + 1, np.int32)
    np.cumsum(np.bincount(keys, minlength=1 << b), out=starts[1:])
    s_index, s_dindex = index[order], dindex[order]
    ms = _masks(b, r)
    qk = ((q >> sh) & kmask).astype(np.int32)
    TD = T + DHASH_EXTRA
    oi, oj, od = [], [], []
    for b0 in range(0, len(q), block):
        pk = (qk[b0:b0 + block, None] ^ ms[None, :]).ravel()
        s = starts[pk]
        cnt = starts[pk + 1] - s
        nz = np.flatnonzero(cnt)
        if not len(nz):
            continue
        cn = cnt[nz]
        tot = int(cn.sum())
        first = np.repeat(s[nz] - (np.cumsum(cn) - cn), cn)
        pos = first + np.arange(tot, dtype=np.int32)          # positions in sorted order
        qi = np.repeat((nz // len(ms)).astype(np.int32) + b0, cn)
        d = np.bitwise_count(q[qi] ^ s_index[pos])
        ok = d <= T
        if not ok.any():
            continue
        qi, pos, d = qi[ok], pos[ok], d[ok]
        ok = np.bitwise_count(dq[qi] ^ s_dindex[pos]) <= TD
        qi, pos, d = qi[ok], pos[ok], d[ok]
        cj = order[pos]
        keep = cj > qi if sym else cj != qi
        oi.append(qi[keep]); oj.append(cj[keep]); od.append(d[keep].astype(np.int8))
    if not oi:
        e = np.zeros(0, np.int32)
        return e, e, np.zeros(0, np.int8)
    return np.concatenate(oi), np.concatenate(oj), np.concatenate(od)


def near_pairs(ph: np.ndarray, dh: np.ndarray, T: int, rot_T: Optional[int] = None,
               threads: Optional[int] = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ph, dh: uint64 [N,V] (V=1: upright only, V=5: + rotated/mirrored). Returns
    (i, j, distance) for pairs with pHash <= T and dHash <= T+4 (variants: rot_T,
    default min(T, ROT_T_MAX)). Pairs may repeat."""
    ph = np.ascontiguousarray(ph, np.uint64).reshape(len(ph), -1)
    dh = np.ascontiguousarray(dh, np.uint64).reshape(len(dh), -1)
    n = len(ph)
    if n < 2:
        e = np.zeros(0, np.int32)
        return e, e, np.zeros(0, np.int8)
    rot_T = min(T, ROT_T_MAX) if rot_T is None else rot_T
    index, dindex = np.ascontiguousarray(ph[:, 0]), np.ascontiguousarray(dh[:, 0])
    jobs = []
    for v in range(ph.shape[1]):
        t = T if v == 0 else rot_T
        m = mih_plan(t, n)
        for c in range(m):
            jobs.append((np.ascontiguousarray(ph[:, v]), np.ascontiguousarray(dh[:, v]), t, m, c, v == 0))
    threads = threads or max(1, min(8, os.cpu_count() or 2))
    with ThreadPoolExecutor(threads, thread_name_prefix="facesort-mih") as ex:
        res = list(ex.map(lambda j: _chunk_job(index, dindex, *j), jobs))
    return (np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res]),
            np.concatenate([r[2] for r in res]))


# ---------------------------------------------------------------- similar: blocked cosine

def similar_pairs(emb: np.ndarray, times: np.ndarray, thr: float, window: Optional[float],
                  block: int = 1024) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """emb: float32 [n,D] L2-normalised. Pairs (i<j in input order) with cosine >= thr
    and, if window is set, |time_i - time_j| <= window."""
    n = len(emb)
    if n < 2:
        e = np.zeros(0, np.int64)
        return e, e, np.zeros(0, np.float32)
    order = np.argsort(times, kind="stable")
    E = np.ascontiguousarray(emb[order], np.float32)
    t = np.asarray(times, np.float64)[order]
    oi, oj, oc = [], [], []
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        hi = n if window is None else int(np.searchsorted(t, t[i1 - 1] + window, side="right"))
        S = E[i0:i1] @ E[i0:hi].T
        rows = np.arange(i0, i1)[:, None]
        cols = np.arange(i0, hi)[None, :]
        mask = (cols > rows) & (S >= thr)
        if window is not None:
            mask &= (t[i0:hi][None, :] - t[i0:i1][:, None]) <= window
        a, b = np.nonzero(mask)
        if len(a):
            oi.append(order[a + i0]); oj.append(order[b + i0]); oc.append(S[a, b])
    if not oi:
        e = np.zeros(0, np.int64)
        return e, e, np.zeros(0, np.float32)
    return np.concatenate(oi), np.concatenate(oj), np.concatenate(oc)


# ---------------------------------------------------------------- grouping

class _UF:
    def __init__(self, n: int):
        self.p = list(range(n))
        self.rank = {}        # root -> loosest edge kind rank inside

    def find(self, x: int) -> int:
        p = self.p
        r = x
        while p[r] != r:
            r = p[r]
        while p[x] != r:
            p[x], x = r, p[x]
        return r

    def union(self, a: int, b: int, k: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if ra > rb:
            ra, rb = rb, ra
        self.p[rb] = ra
        self.rank[ra] = max(self.rank.get(ra, 0), self.rank.pop(rb, 0), k)
        return ra


def _ham_to(data: ScanData, k: int, i: int, T: int) -> tuple[Optional[int], bool]:
    """(min pHash distance from keeper k to file i over the variants, passes near test)."""
    if not (data.has_hash[k] and data.has_hash[i]):
        return None, False
    target_p, target_d = data.ph[i, 0], data.dh[i, 0]
    dp = np.bitwise_count(data.ph[k] ^ target_p).astype(int)
    dd = np.bitwise_count(data.dh[k] ^ target_d).astype(int)
    lim = np.array([T] + [min(T, ROT_T_MAX)] * 4)
    ok = (dp <= lim) & (dd <= T + DHASH_EXTRA)
    return int(dp.min()), bool(ok.any())


def _choose_keeper(data: ScanData, members: list[int]) -> tuple[int, dict[int, float], list[str]]:
    res = np.array([float(data.width[i]) * float(data.height[i]) for i in members])
    size = np.array([float(data.size[i]) for i in members])
    sharp = np.array([float(data.sharp[i]) for i in members])
    dated = np.array([not np.isnan(data.taken[i]) for i in members])
    copy = np.array([is_copy_name(data.paths[i]) for i in members])
    plen = np.array([len(data.paths[i]) for i in members], float)

    def rel(a):
        mx = a.max()
        return a / mx if mx > 0 else np.zeros_like(a)

    span = plen.max() - plen.min()
    score = (3.0 * rel(res) + 1.5 * rel(size) + 1.0 * rel(sharp) + 0.5 * dated - 1.0 * copy
             - 0.1 * ((plen - plen.min()) / span if span else 0.0))
    order = sorted(range(len(members)), key=lambda x: (-score[x], data.paths[members[x]]))
    kx = order[0]
    reasons = []
    others = [x for x in range(len(members)) if x != kx]
    if res[kx] > 0 and res[kx] == res.max() and (res < res[kx]).any():
        reasons.append("largest")
    if sharp[kx] == sharp.max() and (sharp < sharp[kx] / 1.05).any():
        reasons.append("sharpest")
    if size[kx] == size.max() and (size < size[kx]).any() and "largest" not in reasons:
        reasons.append("biggest file")
    if not copy[kx] and copy.any():
        reasons.append("original name")
    if dated[kx] and not dated.all():
        reasons.append("has date")
    if not reasons:
        reasons.append("shortest path" if all(plen[kx] < plen[o] for o in others) else "first found")
    return members[kx], {members[x]: float(score[x]) for x in range(len(members))}, reasons


def build_groups(data: ScanData, level: str, sensitivity: float, window: Optional[float],
                 cancel=None) -> list:
    from ..duplicates import DupGroup, DupPhoto
    n = len(data)
    if n < 2:
        return []
    lv = LEVEL_RANK[level]
    T = near_threshold(sensitivity)
    uf = _UF(n)
    # exact
    by_sha: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(data.sha1):
        if s:
            by_sha[s].append(i)
    for idx in by_sha.values():
        for j in idx[1:]:
            uf.union(idx[0], j, 0)
    # near
    if lv >= 1 and data.has_hash.any():
        reps = [i for i in np.flatnonzero(data.has_hash) if not data.sha1[i] or by_sha[data.sha1[i]][0] == i]
        reps = np.asarray(reps, np.int64)
        if len(reps) > 1:
            a, b, _d = near_pairs(data.ph[reps], data.dh[reps], T)
            for x, y in zip(reps[a].tolist(), reps[b].tolist()):
                uf.union(x, y, 1)
    # similar
    thr = None
    if lv >= 2 and data.emb is not None and data.has_emb is not None and data.has_emb.any():
        thr = similar_threshold(sensitivity, data.model)
        ids = np.flatnonzero(data.has_emb)
        E = data.emb[ids]
        a, b, c = similar_pairs(E, data.time_of()[ids], thr, window)
        if len(a):
            o = np.argsort(-c, kind="stable")
            # members of the groups made by exact/near edges (singletons are implicit)
            roots = np.array([uf.find(i) for i in range(n)])
            members: dict[int, list[int]] = defaultdict(list)
            for i in np.flatnonzero(np.bincount(roots, minlength=n)[roots] > 1).tolist():
                members[int(roots[i])].append(i)
            medoid: dict[int, int] = {}

            def med(r: int) -> int:
                if r not in medoid:
                    ms = [i for i in members.get(r, [r]) if data.has_emb[i]]
                    if len(ms) == 1:
                        medoid[r] = ms[0]
                    else:
                        M = data.emb[ms]
                        medoid[r] = ms[int(np.argmax(M @ M.mean(0)))]
                return medoid[r]

            for k in o.tolist():
                x, y, cs = int(ids[a[k]]), int(ids[b[k]]), float(c[k])
                rx, ry = uf.find(x), uf.find(y)
                if rx == ry:
                    continue
                mm = float(data.emb[med(rx)] @ data.emb[med(ry)])
                if mm < thr and not (cs >= thr + CHAIN_MARGIN and mm >= thr - CHAIN_SLACK):
                    continue          # chain guard: the two groups (or photo and group) are not alike
                merged = members.pop(rx, [rx]) + members.pop(ry, [ry])
                r = uf.union(x, y, 2)
                members[r] = merged
                medoid.pop(rx, None)
                medoid.pop(ry, None)
    # collect
    comp: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comp[uf.find(i)].append(i)
    groups = []
    for r, idx in comp.items():
        if len(idx) < 2:
            continue
        keeper, scores, reasons = _choose_keeper(data, idx)
        grank = uf.rank.get(r, 0)
        photos = []
        kinds = []
        for i in idx:
            if i == keeper:
                kind, sim = "exact", 1.0
            elif data.sha1[i] and data.sha1[i] == data.sha1[keeper]:
                kind, sim = "exact", 1.0
            else:
                d, near_ok = _ham_to(data, keeper, i, T)
                cosv = None
                if data.has_emb is not None and data.has_emb[i] and data.has_emb[keeper]:
                    cosv = float(np.clip(data.emb[i] @ data.emb[keeper], 0.0, 1.0))
                if near_ok:
                    kind, sim = "near", 1.0 - d / 64.0
                else:
                    kind = "near" if grank <= 1 else "similar"
                    sim = cosv if (kind == "similar" and cosv is not None) else (1.0 - d / 64.0 if d is not None else 0.0)
                kinds.append(kind)
            p = DupPhoto(path=data.paths[i], size=int(data.size[i]), width=int(data.width[i]),
                         height=int(data.height[i]),
                         taken=None if np.isnan(data.taken[i]) else float(data.taken[i]),
                         mtime=float(data.mtime[i]), sharpness=float(data.sharp[i]),
                         score=round(scores[i], 4), keep=i == keeper, similarity=round(float(sim), 4),
                         kind=kind, reasons=reasons if i == keeper else [])
            photos.append(p)
        gkind = max(kinds, key=lambda k: KIND_RANK[k]) if kinds else "exact"
        photos.sort(key=lambda p: (not p.keep, -p.similarity, KIND_RANK[p.kind], p.path))
        groups.append(DupGroup(id=0, kind=gkind, photos=photos,
                               reclaimable_bytes=sum(p.size for p in photos if not p.keep)))
    groups.sort(key=lambda g: (KIND_RANK[g.kind], -g.reclaimable_bytes, g.keeper.path))
    for k, g in enumerate(groups, 1):
        g.id = k
    return groups


# ---------------------------------------------------------------- scan

def discover(root: str, options, progress=None, cancel=None) -> tuple[list[tuple[str, int, float]], bool]:
    from ..library import Progress
    from .pipeline import iter_image_files
    exclude = [os.path.join(os.path.abspath(root), d) if not os.path.isabs(d) else d for d in options.skip_dirs]
    exclude.append(str(app_data_dir()))
    out = []
    last = 0.0
    for path, size, mtime in iter_image_files(root, tuple(exclude), recursive=options.include_subfolders):
        if cancel is not None and cancel.cancelled:
            return out, False
        if size < options.min_file_bytes:
            continue
        out.append((path, size, mtime))
        now = time.monotonic()
        if progress and now - last > 0.2:
            last = now
            progress(Progress("discover", len(out), 0, message=f"Found {len(out)} photos"))
    if progress:
        progress(Progress("discover", len(out), len(out), message=f"Found {len(out)} photos"))
    return out, True


def run_scan(root: str, options, progress=None, cancel=None, pause=None, cache_path=None):
    """See DuplicateFinder.scan. Returns a DupResult (with .data = ScanData, and
    .computed = how many files were read this time)."""
    from ..duplicates import DupResult
    from ..library import Progress
    from .pipeline import RateMeter
    t_start = time.monotonic()
    root = os.path.abspath(str(root))
    level = options.level
    lv = LEVEL_RANK[level]
    files, complete = discover(root, options, progress, cancel)
    cancelled = not complete
    model = None
    embedder = None
    if lv >= 2:
        from . import imgembed
        if not imgembed.model_ready():
            raise RuntimeError("The similar-photo model is not installed; download it first.")
        model = imgembed.model_name()
    cache = DupCache(cache_path)
    computed = errors = 0
    try:
        keys = [os.path.normcase(p) for p, _, _ in files]
        rows = cache.load(keys)
        size_count: dict[int, int] = defaultdict(int)
        for _, s, _ in files:
            size_count[s] += 1
        N = len(files)
        recs: list[dict] = []
        for i, ((p, s, mt), k) in enumerate(zip(files, keys)):
            r = rows.get(k)
            if r is None or r[2] != s or abs(r[3] - mt) > 1e-3:
                cache.reset(k, p, s, mt)
                r = (k, p, s, mt, None, None, None, None, None, None, None, None, None)
            elif r[1] != p:
                cache.conn.execute("UPDATE files SET path=? WHERE key=?", (p, k))
            recs.append({"sha1": r[4], "variants": r[5], "width": r[6] or 0, "height": r[7] or 0,
                         "taken": r[8], "sharp": r[9] or 0.0, "error": r[10],
                         "emb": r[11] if (model and r[12] == model) else None})
        cache.commit()
        if complete:
            cache.prune(root, set(keys))
            cache.commit()

        def needs(i):
            rec = recs[i]
            sha = size_count[files[i][1]] > 1 and rec["sha1"] is None
            hsh = lv >= 1 and rec["variants"] is None and rec["error"] is None
            emb = lv >= 2 and rec["emb"] is None and rec["error"] is None
            return sha, hsh, emb

        todo_hash, todo_emb = [], []
        if not cancelled:
            for i in range(N):
                sha, hsh, emb = needs(i)
                if sha or hsh:
                    todo_hash.append(i)
                elif emb:
                    todo_emb.append(i)
        if lv >= 2 and (todo_hash or todo_emb):
            from . import imgembed
            if progress:
                progress(Progress("embed", 0, len(todo_hash) + len(todo_emb), message="Loading the image model"))
            embedder = imgembed.get_embedder(options.device)

        n_threads = max(2, min(4, (os.cpu_count() or 4) - 1))
        window = n_threads * 4

        def process(work: list[int], stage: str) -> bool:
            """Returns False if cancelled."""
            nonlocal computed, errors
            total = len(work)
            if not total:
                return True
            meter = RateMeter()
            done = 0
            since = 0
            last = 0.0
            batch: list[tuple[int, Analysed]] = []
            dev = embedder.device.upper() if embedder is not None else "CPU"

            def flush():
                if not batch:
                    return
                blobs = [a.blob for _, a in batch if a.blob is not None]
                embs = embedder.embed(blobs) if blobs else None
                k = 0
                for i, a in batch:
                    e = None
                    if a.blob is not None:
                        e = embs[k]; k += 1
                        recs[i]["emb"] = e.astype("<f4").tobytes()
                    cache.save(keys[i], a, e, model)
                batch.clear()

            with ThreadPoolExecutor(n_threads, thread_name_prefix="facesort-dupes") as pool:
                q: deque = deque()
                it = iter(work)

                def fill():
                    while len(q) < window:
                        i = next(it, None)
                        if i is None:
                            return
                        sha, hsh, emb = needs(i)
                        prep = embedder.prepare if (emb and embedder is not None) else None
                        q.append(pool.submit(analyse, i, files[i][0], sha, hsh, prep))

                fill()
                while q:
                    if pause is not None and pause.paused:
                        flush()
                        cache.commit()
                        if progress:
                            progress(Progress(stage, done, total, message="Paused"))
                        pause.wait(cancel)
                    if cancel is not None and cancel.cancelled:
                        for f in q:
                            f.cancel()
                        flush()
                        cache.commit()
                        return False
                    a: Analysed = q.popleft().result()
                    fill()
                    i = a.idx
                    rec = recs[i]
                    done += 1
                    since += 1
                    computed += 1
                    if a.sha1 is not None:
                        rec["sha1"] = a.sha1
                    if a.width:
                        rec["width"], rec["height"] = a.width, a.height
                    if a.error is not None:
                        rec["error"] = a.error
                        errors += 1
                        log.warning("Could not read %s: %s", files[i][0], a.error)
                    if a.ph is not None:
                        rec["variants"] = np.concatenate([a.ph, a.dh]).astype("<u8").tobytes()
                        rec["taken"], rec["sharp"] = a.taken, a.sharpness
                    if a.blob is not None:
                        batch.append((i, a))
                        if len(batch) >= embedder.max_batch:
                            flush()
                    else:
                        cache.save(keys[i], a, None, model)
                    if since >= COMMIT_EVERY:
                        flush()
                        cache.commit()
                        since = 0
                    now = time.monotonic()
                    if progress and (now - last > 0.25 or done == total):
                        last = now
                        rate = meter.add(done)
                        eta = (total - done) / rate if rate > 0 else 0.0
                        msg = (f"Fingerprinting photos on {dev}" if stage == "embed" or a.blob is not None
                               else "Reading and hashing photos")
                        progress(Progress(stage, done, total, rate=rate, eta_seconds=eta, message=msg))
                flush()
                cache.commit()
            return True

        if not cancelled:
            cancelled = not process(todo_hash, "hash")
        if not cancelled:
            cancelled = not process(todo_emb, "embed")

        data = _make_data(files, recs, model)
        if progress:
            progress(Progress("group", 0, 1, message="Grouping"))
        groups = build_groups(data, level, options.sensitivity, options.time_window_s)
        # exact level never decodes: read the header of grouped files for their size in pixels
        if lv == 0 and groups:
            _fill_dims(groups, data, cache, keys, files)
            cache.commit()
    finally:
        cache.close()
    if progress:
        progress(Progress("group", 1, 1, message=f"{len(groups)} groups"))
    res = DupResult(root=root, options=options, groups=groups, scanned=len(files),
                    seconds=round(time.monotonic() - t_start, 2), cancelled=cancelled)
    res.data = data
    res.computed = computed
    res.errors = errors
    if progress:
        progress(Progress("done", 1, 1, message=f"{len(groups)} groups"))
    return res


def _fill_dims(groups, data: ScanData, cache: DupCache, keys, files) -> None:
    from PIL import Image
    idx = {p: i for i, p in enumerate(data.paths)}
    for g in groups:
        for p in g.photos:
            if p.width:
                continue
            i = idx[p.path]
            try:
                if os.path.splitext(p.path)[1].lower() in images.RAW_EXTS:
                    continue
                with open(images.long_path(p.path), "rb") as f:
                    im = Image.open(f)
                    w, h = im.size
                    try:
                        if (im.getexif().get(0x0112, 1) or 1) in (5, 6, 7, 8):
                            w, h = h, w
                    except Exception:  # noqa: BLE001
                        pass
            except Exception:  # noqa: BLE001
                continue
            p.width, p.height = int(w), int(h)
            data.width[i], data.height[i] = w, h
            cache.conn.execute("UPDATE files SET width=?, height=? WHERE key=?", (w, h, keys[i]))


def _make_data(files, recs, model) -> ScanData:
    n = len(files)
    if n == 0:
        return _empty_data()
    ph = np.zeros((n, 5), np.uint64)
    dh = np.zeros((n, 5), np.uint64)
    has = np.zeros(n, bool)
    taken = np.full(n, np.nan)
    emb = None
    has_emb = None
    for i, r in enumerate(recs):
        if r["variants"] is not None:
            v = np.frombuffer(r["variants"], "<u8")
            ph[i], dh[i] = v[:5], v[5:10]
            has[i] = True
        if r["taken"] is not None:
            taken[i] = r["taken"]
    if model is not None:
        dims = [len(r["emb"]) // 4 for r in recs if r["emb"] is not None]
        if dims:
            D = max(set(dims), key=dims.count)
            emb = np.zeros((n, D), np.float32)
            has_emb = np.zeros(n, bool)
            for i, r in enumerate(recs):
                if r["emb"] is not None and len(r["emb"]) == 4 * D:
                    emb[i] = np.frombuffer(r["emb"], "<f4")
                    has_emb[i] = True
    return ScanData(paths=[f[0] for f in files], size=np.array([f[1] for f in files], np.int64),
                    mtime=np.array([f[2] for f in files], np.float64), sha1=[r["sha1"] for r in recs],
                    has_hash=has, ph=ph, dh=dh,
                    width=np.array([r["width"] for r in recs], np.int32),
                    height=np.array([r["height"] for r in recs], np.int32),
                    taken=taken, sharp=np.array([r["sharp"] for r in recs], np.float32),
                    emb=emb, has_emb=has_emb, model=model)


# ---------------------------------------------------------------- act / undo

LOG_FIELDS = ["time", "mode", "status", "src", "dst", "bytes", "error"]


def inside(root: str, p: str) -> bool:
    """True if p is a file strictly inside root (after resolving links and '..')."""
    try:
        rr = os.path.normcase(os.path.realpath(root))
        pp = os.path.normcase(os.path.realpath(p))
        return pp != rr and os.path.commonpath([rr, pp]) == rr
    except (ValueError, OSError):
        return False


def _unique(dst: str) -> str:
    if not os.path.lexists(images.long_path(dst)):
        return dst
    stem, ext = os.path.splitext(dst)
    for k in range(2, 10000):
        cand = f"{stem} ({k}){ext}"
        if not os.path.lexists(images.long_path(cand)):
            return cand
    raise OSError(f"no free name for {dst}")


def _new_log_path(mode: str) -> Path:
    d = dup_dir() / "actions"
    d.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    p = d / f"{stamp}-{mode}.csv"
    k = 2
    while p.exists():
        p = d / f"{stamp}-{mode}-{k}.csv"
        k += 1
    return p


def run_act(root: str, action, progress=None, cancel=None) -> tuple[dict[str, int], str]:
    from ..library import Progress
    import send2trash
    root = os.path.abspath(str(root))
    mode = action.mode
    if mode not in ("recycle", "move"):
        raise ValueError(f"unknown action mode {mode!r}")
    dest_root = None
    if mode == "move":
        if not action.move_to:
            raise ValueError("move_to is required for mode 'move'")
        dest_root = os.path.abspath(action.move_to)
        if os.path.normcase(dest_root) == os.path.normcase(root):
            raise ValueError("The review folder must not be the scanned folder itself")
        from .exporter import mark_export_dir
        mark_export_dir(Path(dest_root))      # so later scans skip the review folder
    stats = {"done": 0, "errors": 0, "bytes": 0, "refused": 0}
    log_path = _new_log_path(mode)
    total = len(action.paths)
    last = 0.0
    with open(log_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, LOG_FIELDS)
        w.writeheader()
        for k, p in enumerate(action.paths, 1):
            if cancel is not None and cancel.cancelled:
                break
            row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": mode, "src": p, "dst": "",
                   "bytes": 0, "error": ""}
            src = os.path.abspath(p)
            if not inside(root, src):
                row.update(status="refused", error="outside the scanned folder")
                stats["errors"] += 1
                stats["refused"] += 1
            elif not os.path.isfile(images.long_path(src)):
                row.update(status="missing", error="file not found")
                stats["errors"] += 1
            else:
                try:
                    size = os.path.getsize(images.long_path(src))
                    if mode == "recycle":
                        send2trash.send2trash(src)
                    else:
                        rel = os.path.relpath(src, root)
                        dst = _unique(os.path.join(dest_root, rel))
                        os.makedirs(images.long_path(os.path.dirname(dst)), exist_ok=True)
                        shutil.move(images.long_path(src), images.long_path(dst))
                        row["dst"] = dst
                    row.update(status="ok", bytes=size)
                    stats["done"] += 1
                    stats["bytes"] += size
                except Exception as e:  # noqa: BLE001
                    row.update(status="error", error=f"{type(e).__name__}: {e}"[:300])
                    stats["errors"] += 1
            w.writerow(row)
            now = time.monotonic()
            if progress and (now - last > 0.2 or k == total):
                last = now
                verb = "Moving" if mode == "move" else "Sending to the Recycle Bin"
                progress(Progress("act", k, total, message=f"{verb} ({k}/{total})"))
    if progress:
        progress(Progress("done", total, total, message=f"{stats['done']} files"))
    return stats, str(log_path)


def undo(log_path: str) -> dict:
    with open(log_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    recycled = sum(1 for r in rows if r.get("mode") == "recycle" and r.get("status") == "ok")
    if recycled or (rows and all(r.get("mode") == "recycle" for r in rows)):
        return {"restored": 0, "errors": 0, "skipped": 0, "recycled": recycled,
                "note": "These files are in the Recycle Bin: restore them from there "
                        "(open the Recycle Bin, select them, Restore)."}
    out = {"restored": 0, "errors": 0, "skipped": 0}
    changed = False
    for r in rows:
        if r.get("mode") != "move" or r.get("status") != "ok":
            continue
        src, dst = r["src"], r["dst"]
        if os.path.lexists(images.long_path(src)):
            out["skipped"] += 1           # something is at the original path now: never overwrite
            continue
        if not os.path.isfile(images.long_path(dst)):
            out["errors"] += 1
            continue
        try:
            os.makedirs(images.long_path(os.path.dirname(src)), exist_ok=True)
            shutil.move(images.long_path(dst), images.long_path(src))
            r["status"] = "undone"
            out["restored"] += 1
            changed = True
        except Exception as e:  # noqa: BLE001
            r["error"] = f"undo: {type(e).__name__}: {e}"[:300]
            out["errors"] += 1
    if changed:
        tmp = log_path + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, LOG_FIELDS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in LOG_FIELDS})
        os.replace(tmp, log_path)
    return out


# ---------------------------------------------------------------- thumbnails

def thumbnail(path: str, size: int = 256) -> bytes:
    st = os.stat(images.long_path(path))
    h = hashlib.sha1(f"{os.path.normcase(os.path.abspath(path))}|{st.st_size}|{st.st_mtime}".encode()).hexdigest()
    cache = images.ThumbCache(dup_dir() / "thumbs")
    return cache.get_or_make("d", int(h[:5], 16), size, lambda: images.make_photo_thumbnail(path, size),
                             tag="_" + h[5:17])
