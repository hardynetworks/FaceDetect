"""In-memory stand-in for facesort.duplicates.DuplicateFinder, used by `--demo` and the UI tests.

Same public methods and signatures as the real finder. The "photo folder" is
made up: a few hundred scenes, each with copies (identical files in other
folders), near duplicates (resized, re-saved, rotated, edited) and similar
shots (bursts a few seconds apart). Thumbnails are drawn with Pillow so
copies really look alike.

Grouping is driven by a hidden per-photo "distance" to the scene's original,
so regroup() changes the groups when the sensitivity or time window changes.
act() and undo() only record what they were asked to do (see ACTIONS, UNDOS).
"""
from __future__ import annotations

import copy
import io
import os
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..duplicates import DupAction, DupGroup, DupOptions, DupPhoto, DupResult
from ..library import CancelToken, PauseToken, Progress, ProgressCallback

MODEL_BYTES = 92_000_000

_LOCK = threading.RLock()
_MODEL_READY = {"on": False}
_UNIVERSES: dict[str, "_Universe"] = {}
_REMOVED: set[str] = set()                 # paths acted on (recycled / moved) and not undone
_LOGS: dict[str, list[str]] = {}           # fake log path -> paths
_THUMBS: dict[tuple, bytes] = {}
ACTIONS: list[DupAction] = []              # every act() call, in order (tests)
UNDOS: list[str] = []                      # every undo() log path (tests)

_FOLDERS = ["2016/Summer at the lake", "2017/Christmas", "2018/Italy trip", "2019/Birthday Emma", "2020/Garden",
            "2021/Beach week", "2022/Hiking", "2023/School play", "2024/New house", "2019/Weekend"]
_COPY_FOLDERS = ["Phone backup/DCIM/Camera", "Old laptop/Pictures", "WhatsApp Images", "Google Photos export",
                 "USB stick/Photos", "Downloads"]
_SIZES = [(4032, 3024), (6000, 4000), (3264, 2448), (4608, 3456)]


@dataclass
class _Member:
    path: str
    kind: str                     # "orig" | "exact" | "near" | "similar"
    dist: float                   # 0 = the same picture; larger = less alike
    size: int
    width: int
    height: int
    taken: Optional[float]
    mtime: float
    sharpness: float
    variant: dict = field(default_factory=dict)


@dataclass
class _Cluster:
    seed: int
    members: list                 # [_Member], members[0] is the original


@dataclass
class _Universe:
    root: str
    clusters: list
    total_photos: int
    by_path: dict


def _key(root) -> str:
    return str(root).rstrip("/\\").lower()


def reset() -> None:
    """Forget everything (tests)."""
    with _LOCK:
        _MODEL_READY["on"] = False
        _UNIVERSES.clear()
        _REMOVED.clear()
        _LOGS.clear()
        _THUMBS.clear()
        ACTIONS.clear()
        UNDOS.clear()


def _universe(root) -> _Universe:
    with _LOCK:
        k = _key(root)
        u = _UNIVERSES.get(k)
        if u is None:
            u = _build(str(root))
            _UNIVERSES[k] = u
        return u


def _build(root: str) -> _Universe:
    rng = random.Random(11)
    clusters = []
    n = 300
    for c in range(n):
        folder = rng.choice(_FOLDERS)
        w, h = rng.choice(_SIZES)
        if rng.random() < 0.18:
            w, h = h, w
        num = 1000 + c * 7
        base = f"IMG_{num:04d}"
        taken = 1.45e9 + rng.uniform(0, 2.6e8)
        sharp = rng.uniform(140, 420)
        size = int(w * h * rng.uniform(0.18, 0.32))
        orig = _Member(os.path.join(root, *folder.split("/"), base + ".JPG"), "orig", 0.0, size, w, h, taken,
                       taken + rng.uniform(0, 5e6), sharp)
        members = [orig]
        r = rng.random()
        if r < 0.42:                                   # identical files in other folders
            for k, cf in enumerate(rng.sample(_COPY_FOLDERS, rng.choice([1, 1, 1, 2, 2, 3]))):
                name = base + (".JPG" if k % 2 == 0 else f" ({k + 1}).JPG")
                members.append(_Member(os.path.join(root, *cf.split("/"), name), "exact", 0.0, size, w, h, taken,
                                       orig.mtime + rng.uniform(1e6, 9e7), sharp))
        elif r < 0.78:                                 # the same picture, changed a bit
            kinds = rng.sample(["resized", "resaved", "rotated", "edited", "cropped", "whatsapp"],
                               rng.choice([1, 1, 2, 2, 3]))
            for v in kinds:
                f = {"resized": 0.5, "whatsapp": 0.4}.get(v, 1.0)
                vw, vh = int(w * f), int(h * f)
                if v == "rotated":
                    vw, vh = vh, vw
                if v == "cropped":
                    vw, vh = int(w * 0.82), int(h * 0.82)
                dist = {"resized": 0.06, "resaved": 0.1, "whatsapp": 0.16, "rotated": 0.2, "edited": 0.38,
                        "cropped": 0.52}[v] + rng.uniform(-0.04, 0.08)
                vsize = int(vw * vh * (rng.uniform(0.08, 0.14) if v in ("whatsapp", "resized") else
                                       rng.uniform(0.16, 0.3)))
                cf = "WhatsApp Images" if v == "whatsapp" else rng.choice(["Edited", "Exports/Web", folder,
                                                                           "Phone backup/DCIM/Camera"])
                suffix = {"resized": "_small", "resaved": "_1", "whatsapp": "-WA0003", "rotated": "_rotated",
                          "edited": "-edited", "cropped": "_crop"}[v]
                vt = taken if v not in ("whatsapp",) else None
                members.append(_Member(os.path.join(root, *cf.split("/"), base + suffix + ".jpg"), "near", dist,
                                       vsize, vw, vh, vt, orig.mtime + rng.uniform(1e5, 5e7),
                                       sharp * (f if v != "edited" else 1.1) * rng.uniform(0.85, 1.0), {"v": v}))
        else:                                          # bursts and retakes
            for k in range(rng.choice([1, 2, 2, 3, 4, 5])):
                gap = rng.choice([1.5, 3, 4, 8, 20, 45, 90, 400, 1800])
                dist = rng.uniform(0.22, 0.85)
                members.append(_Member(os.path.join(root, *folder.split("/"), f"IMG_{num + k + 1:04d}.JPG"),
                                       "similar", dist, int(size * rng.uniform(0.9, 1.1)), w, h,
                                       taken + gap * (k + 1), orig.mtime + gap * (k + 1),
                                       sharp * rng.uniform(0.35, 1.25), {"shift": rng.uniform(-0.12, 0.12) * (k + 1),
                                                                        "tone": rng.uniform(-14, 14)}))
        clusters.append(_Cluster(c, members))
    by_path = {}
    for cl in clusters:
        for m in cl.members:
            by_path[m.path] = (cl, m)
    return _Universe(root, clusters, 18_240, by_path)


# --------------------------------------------------------------------------- grouping


def _near_limit(s: float) -> float:
    return 0.2 + 0.45 * s


def _similar_limit(s: float) -> float:
    return 0.36 + 0.5 * s


def _group_clusters(u: _Universe, clusters, options: DupOptions) -> list[DupGroup]:
    s = max(0.0, min(1.0, options.sensitivity))
    tw = options.time_window_s
    groups: list[DupGroup] = []
    gid = 1
    for cl in clusters:
        orig = cl.members[0]
        chosen = [orig] if orig.path not in _REMOVED else []
        for m in cl.members[1:]:
            if m.path in _REMOVED:
                continue
            if m.kind == "exact":
                ok = True
            elif m.kind == "near":
                ok = options.level in ("near", "similar") and m.dist <= _near_limit(s)
            else:
                ok = (options.level == "similar" and m.dist <= _similar_limit(s)
                      and (tw is None or abs((m.taken or m.mtime) - (orig.taken or orig.mtime)) <= tw))
            if ok:
                chosen.append(m)
        if len(chosen) < 2:
            continue
        groups.append(_make_group(gid, chosen))
        gid += 1
    order = {"exact": 0, "near": 1, "similar": 2}
    groups.sort(key=lambda g: (order[g.kind], -g.reclaimable_bytes))
    for i, g in enumerate(groups, 1):
        g.id = i
    return groups


def _make_group(gid: int, members: list) -> DupGroup:
    similar = any(m.kind == "similar" for m in members)

    def score(m: _Member) -> float:
        if similar:
            return m.sharpness
        return m.width * m.height / 1e6 + m.sharpness / 400 + (0.4 if m.kind == "orig" else 0) + \
            (0.2 if m.taken else 0)

    keeper = max(members, key=score)
    big = max(m.width * m.height for m in members)
    sharpest = max(m.sharpness for m in members)
    photos = []
    for m in members:
        is_keep = m is keeper
        if is_keep:
            kind = "exact"
            sim = 1.0
        elif m.dist == 0 and keeper.dist == 0 and m.kind in ("exact", "orig") and keeper.kind in ("exact", "orig"):
            kind, sim = "exact", 1.0
        else:
            kind = "similar" if "similar" in (m.kind, keeper.kind) else "near"
            sim = max(0.5, 1.0 - abs(m.dist - keeper.dist) * (0.35 if kind == "near" else 0.5))
        reasons = []
        if is_keep:
            if m.width * m.height == big and sum(1 for o in members if o.width * o.height == big) == 1:
                reasons.append("largest")
            if m.sharpness == sharpest and sum(1 for o in members if o.sharpness == sharpest) == 1:
                reasons.append("sharpest")
            if m.kind == "orig":
                reasons.append("original name")
            if m.taken:
                reasons.append("has date")
        photos.append(DupPhoto(path=m.path, size=m.size, width=m.width, height=m.height, taken=m.taken,
                               mtime=m.mtime, sharpness=round(m.sharpness, 1), score=round(score(m), 3),
                               keep=is_keep, similarity=round(sim, 3), kind=kind, reasons=reasons[:3]))
    photos.sort(key=lambda p: (not p.keep, -p.similarity, p.path))
    kinds = {p.kind for p in photos if not p.keep}
    gkind = "similar" if "similar" in kinds else ("near" if "near" in kinds else "exact")
    return DupGroup(id=gid, kind=gkind, photos=photos,
                    reclaimable_bytes=sum(p.size for p in photos if not p.keep))


# --------------------------------------------------------------------------- thumbnails


def _scene(seed: int, variant: dict, w: int, h: int):
    from PIL import Image, ImageDraw, ImageEnhance
    rng = random.Random(seed * 31 + 5)
    tone = variant.get("tone", 0)
    sky_top = tuple(max(0, min(255, c + int(tone))) for c in
                    (rng.randint(40, 120), rng.randint(80, 170), rng.randint(150, 230)))
    sky_bot = (min(255, sky_top[0] + rng.randint(60, 110)), min(255, sky_top[1] + rng.randint(40, 80)),
               min(255, sky_top[2] + rng.randint(-10, 20)))
    img = Image.new("RGB", (w, h), sky_top)
    d = ImageDraw.Draw(img)
    for y in range(h):
        t = y / max(1, h - 1)
        d.line([(0, y), (w, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(sky_top, sky_bot)))
    sun_x = rng.uniform(0.15, 0.85) * w
    sun_r = rng.uniform(0.06, 0.11) * min(w, h)
    d.ellipse([sun_x - sun_r, h * 0.22 - sun_r, sun_x + sun_r, h * 0.22 + sun_r],
              fill=(255, rng.randint(200, 240), rng.randint(120, 180)))
    for layer in range(3):
        col = (rng.randint(20, 90), rng.randint(70, 150), rng.randint(30, 90))
        col = tuple(max(0, c - layer * 18) for c in col)
        base = h * (0.55 + 0.12 * layer)
        pts = [(0, h)]
        for i in range(7):
            pts.append((i * w / 6, base - rng.uniform(0, 0.16) * h))
        pts.append((w, h))
        d.polygon(pts, fill=col)
    # the subject: moves a little between burst shots
    shift = variant.get("shift", 0.0)
    sx = (rng.uniform(0.3, 0.7) + shift) * w
    sy = h * rng.uniform(0.62, 0.74)
    kind = rng.randint(0, 2)
    s = min(w, h)
    if kind == 0:                                     # a house
        bw, bh = s * 0.26, s * 0.2
        d.rectangle([sx - bw / 2, sy - bh, sx + bw / 2, sy], fill=(rng.randint(150, 230), 110, 90))
        d.polygon([(sx - bw * 0.62, sy - bh), (sx, sy - bh * 1.8), (sx + bw * 0.62, sy - bh)], fill=(90, 50, 45))
        d.rectangle([sx - bw * 0.1, sy - bh * 0.55, sx + bw * 0.1, sy], fill=(60, 40, 30))
    elif kind == 1:                                   # a tree
        d.rectangle([sx - s * 0.02, sy - s * 0.18, sx + s * 0.02, sy], fill=(80, 55, 35))
        d.ellipse([sx - s * 0.12, sy - s * 0.38, sx + s * 0.12, sy - s * 0.12], fill=(40, rng.randint(110, 160), 60))
    else:                                             # a person
        c = random.Random(seed).choice([(220, 80, 80), (80, 120, 220), (240, 200, 80), (160, 90, 200)])
        d.rounded_rectangle([sx - s * 0.06, sy - s * 0.22, sx + s * 0.06, sy], radius=s * 0.04, fill=c)
        d.ellipse([sx - s * 0.045, sy - s * 0.32, sx + s * 0.045, sy - s * 0.23], fill=(240, 200, 170))
    v = variant.get("v")
    if v == "edited":
        img = ImageEnhance.Color(ImageEnhance.Contrast(img).enhance(1.25)).enhance(1.4)
    elif v == "whatsapp":
        img = ImageEnhance.Color(img).enhance(0.85)
    return img


def _draw_thumb(seed: int, m: _Member, size: int) -> bytes:
    from PIL import Image
    ow, oh = (m.height, m.width) if m.variant.get("v") == "rotated" else (m.width, m.height)
    if m.variant.get("v") == "cropped":
        ow, oh = int(ow / 0.82), int(oh / 0.82)
    sc = size / max(ow, oh)
    w, h = max(8, int(ow * sc)), max(8, int(oh * sc))
    img = _scene(seed, m.variant, w, h)
    v = m.variant.get("v")
    if v == "rotated":
        img = _scene(seed, m.variant, h, w).transpose(Image.Transpose.ROTATE_90)
    elif v == "cropped":
        cw, ch = int(w * 0.82), int(h * 0.82)
        img = img.crop(((w - cw) // 2, (h - ch) // 2, (w - cw) // 2 + cw, (h - ch) // 2 + ch))
        img = img.resize((max(8, int(cw * size / max(cw, ch))), max(8, int(ch * size / max(cw, ch)))))
    if m.sharpness < 200:
        from PIL import ImageFilter
        img = img.filter(ImageFilter.GaussianBlur(radius=max(0.5, size / 180 * (200 - m.sharpness) / 60)))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()


# --------------------------------------------------------------------------- the finder


class FakeDuplicateFinder:
    """Same public surface as facesort.duplicates.DuplicateFinder, backed by made-up data."""

    IS_FAKE = True
    TIME_SCALE = 1.0          # tests shrink this to make simulated jobs fast

    def __init__(self, root):
        self.root = Path(root)
        self._root_str = str(root)
        self.last_log_path: Optional[str] = None

    @staticmethod
    def model_ready() -> bool:
        return _MODEL_READY["on"]

    @staticmethod
    def download_model(progress: Optional[ProgressCallback] = None,
                       cancel: Optional[CancelToken] = None) -> None:
        steps = 30
        t0 = time.time()
        for i in range(1, steps + 1):
            if cancel and cancel.cancelled:
                return
            time.sleep(0.05 * FakeDuplicateFinder.TIME_SCALE)
            done = MODEL_BYTES * i // steps
            el = max(1e-6, time.time() - t0)
            if progress:
                progress(Progress("download", done, MODEL_BYTES, rate=done / el,
                                  eta_seconds=(MODEL_BYTES - done) / max(1.0, done / el),
                                  message="Downloading the image model"))
        _MODEL_READY["on"] = True

    def scan(self, options: DupOptions, progress: Optional[ProgressCallback] = None,
             cancel: Optional[CancelToken] = None, pause: Optional[PauseToken] = None) -> DupResult:
        t_start = time.time()
        u = _universe(self._root_str)
        total = u.total_photos if options.include_subfolders else u.total_photos // 6
        opts = copy.deepcopy(options)

        def report(*a, **k):
            if progress:
                progress(Progress(*a, **k))

        def halted() -> bool:
            if pause:
                pause.wait(cancel)
            return bool(cancel and cancel.cancelled)

        def result(fraction: float, cancelled: bool, scanned: int) -> DupResult:
            n = max(0, int(len(u.clusters) * fraction))
            r = DupResult(root=self._root_str, options=opts, groups=_group_clusters(u, u.clusters[:n], opts),
                          scanned=scanned, seconds=time.time() - t_start, cancelled=cancelled)
            r._fake_clusters = n
            return r

        report("discover", 0, 0, message="Looking for photos")
        for i in range(1, 9):
            if halted():
                return result(0, True, 0)
            time.sleep(0.03 * self.TIME_SCALE)
            report("discover", total * i // 8, 0)
        stages = ["hash"] + (["embed"] if options.level == "similar" else [])
        per_stage = 30
        for si, stage in enumerate(stages):
            t0 = time.time()
            for i in range(1, per_stage + 1):
                if halted():
                    frac = (si + i / per_stage) / len(stages)
                    return result(frac, True, int(total * frac))
                time.sleep((0.05 if stage == "hash" else 0.07) * self.TIME_SCALE)
                done = total * i // per_stage
                el = max(1e-6, time.time() - t0)
                rate = done / el
                report(stage, done, total, rate=rate, eta_seconds=(total - done) / max(rate, 1e-6))
        for i in range(1, 6):
            if halted():
                return result(1.0, True, total)
            time.sleep(0.04 * self.TIME_SCALE)
            report("group", i, 5)
        res = result(1.0, False, total)
        report("done", total, total)
        return res

    def regroup(self, result: DupResult, sensitivity: float,
                time_window_s: Optional[float] = None) -> DupResult:
        time.sleep(0.05 * self.TIME_SCALE)
        u = _universe(result.root)
        opts = copy.deepcopy(result.options)
        opts.sensitivity = sensitivity
        opts.time_window_s = time_window_s
        n = getattr(result, "_fake_clusters", len(u.clusters))
        groups = _group_clusters(u, u.clusters[:n], opts)
        out = DupResult(root=result.root, options=opts, groups=groups, scanned=result.scanned,
                        seconds=result.seconds, cancelled=result.cancelled)
        out._fake_clusters = n
        return out

    def thumbnail(self, path: str, size: int = 256) -> bytes:
        key = (path, size)
        with _LOCK:
            hit = _THUMBS.get(key)
        if hit is not None:
            return hit
        u = _universe(self._root_str)
        found = u.by_path.get(path)
        if found is None:
            raise FileNotFoundError(path)
        cl, m = found
        data = _draw_thumb(cl.seed, m, size)
        with _LOCK:
            _THUMBS[key] = data
        return data

    def act(self, action: DupAction, progress: Optional[ProgressCallback] = None,
            cancel: Optional[CancelToken] = None) -> dict[str, int]:
        with _LOCK:
            ACTIONS.append(copy.deepcopy(action))
        u = _universe(self._root_str)
        done = errors = nbytes = 0
        moved: list[str] = []
        n = len(action.paths)
        for i, p in enumerate(action.paths, 1):
            if cancel and cancel.cancelled:
                break
            if i % 25 == 0 or i == n:
                time.sleep(0.02 * self.TIME_SCALE)
            found = u.by_path.get(p)
            if found is None:
                errors += 1
            else:
                done += 1
                nbytes += found[1].size
                moved.append(p)
            if progress and (i % 10 == 0 or i == n):
                progress(Progress("act", i, n, message="Moving photos"))
        log = os.path.join(str(self.root), ".facesort-duplicates",
                           f"actions-{len(_LOGS) + 1:03d}-{action.mode}.csv")
        with _LOCK:
            _REMOVED.update(moved)
            _LOGS[log] = moved
        self.last_log_path = log
        return {"done": done, "errors": errors, "bytes": nbytes}

    @staticmethod
    def undo(log_path: str) -> dict[str, int]:
        time.sleep(0.1 * FakeDuplicateFinder.TIME_SCALE)
        with _LOCK:
            UNDOS.append(log_path)
            paths = _LOGS.pop(log_path, None)
            if paths is None:
                return {"restored": 0, "errors": 1}
            for p in paths:
                _REMOVED.discard(p)
        return {"restored": len(paths), "errors": 0}

