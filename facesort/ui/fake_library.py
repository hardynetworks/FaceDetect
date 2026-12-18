"""In-memory stand-in for facesort.library.Library, used by `--demo` and the UI tests.

It implements the same public methods with the same signatures, so the UI can
be built and exercised without the face engine, a GPU or any photos. Data lives
in a module-level store keyed by root folder, so a worker thread that opens its
own FakeLibrary on the same root sees (and changes) the same data, just like
two SQLite connections on one database file.

Extra (non-contract) methods the UI uses when present: create_person,
delete_all_data. See facesort.ui.widgets.create_person_with_faces.
"""
from __future__ import annotations

import io
import math
import os
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..db import Face, Person, Photo
from ..library import (CancelToken, DeviceInfo, ExportOptions, MergeSuggestion, PauseToken,
                       Progress, ProgressCallback, ScanOptions)

DEMO_ROOT = r"C:\Users\Demo\Pictures\Family Archive" if os.name == "nt" else "/home/demo/Pictures/Family Archive"

_NAMES = ["Mom", "Dad", "Emma", "Jake", "Grandma Rose", "Uncle Tom", None, "Sarah K.", None, None,
          "Coach Rivera", None, "Aunt Lily", None, "Ben"]
_COUNTS = [341, 287, 221, 190, 98, 64, 31, 28, 20, 15, 12, 9, 8, 6, 5]
# (unnamed index, lookalike-of index, similarity): unnamed groups that are probably a named person
_LOOKALIKES = {6: (0, 0.91), 9: (2, 0.84), 13: (3, 0.78)}

_HAIR = [(52, 36, 28), (24, 22, 22), (196, 150, 90), (110, 70, 40), (200, 200, 205), (80, 60, 50),
         (150, 90, 50), (30, 26, 24), (230, 190, 120), (90, 55, 35)]
_SKIN = [(241, 205, 178), (224, 172, 135), (198, 140, 102), (160, 110, 80), (120, 82, 60), (250, 220, 196)]


@dataclass
class _P:
    id: int
    name: Optional[str]
    hidden: bool = False
    look: int = 0                   # visual identity: same look = same drawn face
    vec: tuple = ()


@dataclass
class _F:
    id: int
    photo_id: int
    person_id: Optional[int]
    score: float
    look: int
    locked: bool = False
    rejected: Optional[int] = None
    box: tuple = (0.0, 0.0, 100.0, 100.0)


@dataclass
class _Store:
    root: str
    photos: dict = field(default_factory=dict)      # id -> Photo
    faces: dict = field(default_factory=dict)       # id -> _F
    people: dict = field(default_factory=dict)      # id -> _P
    thumbs: dict = field(default_factory=dict)      # key -> bytes
    next_person: int = 1
    next_face: int = 1
    scanned: bool = False
    lock: threading.RLock = field(default_factory=threading.RLock)


_STORES: dict[str, _Store] = {}
_STORES_LOCK = threading.Lock()
_RECENTS: list[str] = [DEMO_ROOT]
_MODELS_READY: set[str] = set()


def _key(root) -> str:
    return str(root).rstrip("/\\").lower()


def _store_for(root) -> _Store:
    with _STORES_LOCK:
        k = _key(root)
        st = _STORES.get(k)
        if st is None:
            st = _Store(root=str(root))
            if k == _key(DEMO_ROOT) or os.environ.get("FACESORT_DEMO_PREFILL"):
                _populate(st, int(os.environ.get("FACESORT_DEMO_PEOPLE", "0") or 0))
            _STORES[k] = st
        return st


def reset() -> None:
    """Forget all fake data (tests)."""
    with _STORES_LOCK:
        _STORES.clear()
    _MODELS_READY.clear()
    _RECENTS[:] = [DEMO_ROOT]


def _vec(rng: random.Random, base: tuple | None = None, noise: float = 0.0) -> tuple:
    if base is None:
        v = [rng.gauss(0, 1) for _ in range(16)]
    else:
        v = [b + rng.gauss(0, noise) for b in base]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return tuple(x / n for x in v)


def _populate(st: _Store, n_people: int = 0) -> None:
    rng = random.Random(7)
    if n_people and n_people > len(_NAMES):
        names = list(_NAMES) + [None if rng.random() < 0.6 else f"Friend {i}" for i in range(n_people - len(_NAMES))]
        counts = list(_COUNTS) + [max(1, int(rng.paretovariate(1.3) * 2)) for _ in range(n_people - len(_NAMES))]
    else:
        names, counts = list(_NAMES), list(_COUNTS)
    n_photos = max(600, int(max(counts) * 2.4))
    for i in range(1, n_photos + 1):
        st.photos[i] = Photo(i, os.path.join(st.root, f"{2008 + i % 16}", f"IMG_{i:05d}.jpg"),
                             2_400_000 + i * 13, 1.6e9 + i * 3600, f"h{i}", 4000, 3000, "done", None, 0)
    for idx, (name, count) in enumerate(zip(names, counts)):
        pid = st.next_person
        st.next_person += 1
        look = idx
        vec = _vec(rng)
        if idx in _LOOKALIKES:
            other, _sim = _LOOKALIKES[idx]
            look = other
            vec = _vec(rng, st.people[other + 1].vec, 0.13 if _sim > 0.9 else 0.2)
        st.people[pid] = _P(pid, name, False, look, vec)
        for ph in rng.sample(range(1, n_photos + 1), min(count, n_photos)):
            _add_face(st, ph, pid, rng.uniform(0.62, 0.99), look)
    # unassigned faces for the review queue
    for _ in range(38):
        ph = rng.randint(1, n_photos)
        _add_face(st, ph, None, rng.uniform(0.55, 0.9), 100 + rng.randint(0, 9))
    st.scanned = True


def _add_face(st: _Store, photo_id: int, pid: Optional[int], score: float, look: int) -> int:
    fid = st.next_face
    st.next_face += 1
    st.faces[fid] = _F(fid, photo_id, pid, score, look)
    ph = st.photos[photo_id]
    ph.face_count += 1
    return fid


def _jpeg(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def _draw_face(look: int, variant: int, size: int) -> bytes:
    from PIL import Image, ImageDraw
    rng = random.Random(look * 1000 + variant)
    hue_bg = [(59, 91, 169), (138, 79, 168), (47, 133, 116), (168, 97, 58), (90, 107, 140), (153, 66, 106),
              (63, 127, 160), (122, 122, 47), (77, 95, 179), (46, 125, 79), (154, 78, 78), (94, 74, 160)]
    bg = hue_bg[look % len(hue_bg)]
    shade = rng.uniform(0.75, 1.1)
    bg = tuple(max(0, min(255, int(c * shade))) for c in bg)
    s = size
    img = Image.new("RGB", (s, s), bg)
    d = ImageDraw.Draw(img)
    skin = _SKIN[look % len(_SKIN)]
    hair = _HAIR[(look * 3) % len(_HAIR)]
    cx = s / 2 + rng.uniform(-0.04, 0.04) * s
    cy = s * 0.55 + rng.uniform(-0.03, 0.03) * s
    w, h = s * 0.25, s * 0.31
    d.ellipse([cx - w * 1.9, cy + h * 0.9, cx + w * 1.9, cy + h * 3.2], fill=tuple(int(c * 0.6) for c in bg))
    d.ellipse([cx - w * 1.08, cy - h * 1.18, cx + w * 1.08, cy + h * 0.55], fill=hair)
    d.ellipse([cx - w, cy - h, cx + w, cy + h], fill=skin)
    if look % 3 != 1:
        d.chord([cx - w * 1.05, cy - h * 1.15, cx + w * 1.05, cy - h * 0.05], 180, 360, fill=hair)
    ey = cy - h * 0.12
    for ex in (cx - w * 0.38, cx + w * 0.38):
        d.ellipse([ex - s * 0.022, ey - s * 0.022, ex + s * 0.022, ey + s * 0.022], fill=(40, 32, 30))
    d.arc([cx - w * 0.38, cy + h * 0.15, cx + w * 0.38, cy + h * 0.6], 20, 160, fill=(150, 70, 70), width=max(1, s // 60))
    return _jpeg(img)


def _draw_photo(photo_id: int, looks: list[int], size: int) -> bytes:
    from PIL import Image, ImageDraw
    rng = random.Random(photo_id)
    W, H = (size, int(size * 0.75)) if photo_id % 4 else (int(size * 0.75), size)
    top = (rng.randint(60, 140), rng.randint(90, 160), rng.randint(140, 210))
    bottom = (rng.randint(40, 110), rng.randint(70, 120), rng.randint(40, 90))
    img = Image.new("RGB", (W, H), top)
    d = ImageDraw.Draw(img)
    for y in range(H):
        t = y / max(1, H - 1)
        d.line([(0, y), (W, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, bottom)))
    n = max(1, len(looks))
    for i, look in enumerate(looks or [0]):
        fs = int(min(W / (n + 0.6), H * 0.55))
        face = Image.open(io.BytesIO(_draw_face(look, photo_id + i, fs))).convert("RGB")
        x = int((i + 0.5) * W / n - fs / 2)
        y = int(H * 0.38 - fs / 2 + rng.randint(-H // 12, H // 12))
        mask = Image.new("L", (fs, fs), 0)
        ImageDraw.Draw(mask).ellipse([fs * 0.1, fs * 0.05, fs * 0.9, fs * 0.98], fill=255)
        img.paste(face, (x, y), mask)
    return _jpeg(img)


class FakeLibrary:
    """Same public surface as facesort.library.Library, backed by memory."""

    IS_FAKE = True
    TIME_SCALE = 1.0          # tests shrink this to make simulated jobs fast

    def __init__(self, root, db=None):
        self.root = Path(root)
        self._root_str = str(root)
        self._st = _store_for(root)
        self.db = None

    # ---- lifecycle ----
    @classmethod
    def open(cls, root) -> "FakeLibrary":
        return cls(root)

    @staticmethod
    def recent_roots() -> list[str]:
        return list(_RECENTS)

    def close(self) -> None:
        pass

    def _touch_recent(self) -> None:
        r = self._root_str
        if r in _RECENTS:
            _RECENTS.remove(r)
        _RECENTS.insert(0, r)

    # ---- environment ----
    @staticmethod
    def available_devices() -> list[DeviceInfo]:
        time.sleep(0.05 * FakeLibrary.TIME_SCALE)
        return [DeviceInfo("cuda", "NVIDIA GeForce RTX 4070 (CUDA)", True),
                DeviceInfo("directml", "Any GPU via DirectML (AMD / Intel)", True),
                DeviceInfo("cpu", "CPU only (slow)", True)]

    @staticmethod
    def models_ready(quality="accurate") -> bool:
        return quality in _MODELS_READY

    @staticmethod
    def download_models(quality="accurate", progress: Optional[ProgressCallback] = None,
                        cancel: Optional[CancelToken] = None) -> None:
        total = 281_000_000 if quality == "accurate" else 159_000_000
        steps = 40
        t0 = time.time()
        for i in range(1, steps + 1):
            if cancel and cancel.cancelled:
                return
            time.sleep(0.05 * FakeLibrary.TIME_SCALE)
            done = total * i // steps
            el = max(1e-6, time.time() - t0)
            if progress:
                progress(Progress("download", done, total, rate=done / el,
                                  eta_seconds=(total - done) / max(1.0, done / el),
                                  message=f"Downloading {'buffalo_l' if quality == 'accurate' else 'buffalo_s'}.zip"))
        _MODELS_READY.add(quality)

    def count_images(self) -> int:
        with self._st.lock:
            n = len(self._st.photos)
        return n or 1240

    # ---- long jobs ----
    def scan(self, options: ScanOptions, progress=None, cancel=None, pause=None) -> None:
        st = self._st
        self._touch_recent()
        rng = random.Random(len(st.photos) + 1)
        with st.lock:
            existing = len(st.photos)
        total = 1240 if not existing else 60
        if progress:
            progress(Progress("discover", 0, 0, message="Looking for photos…"))
        time.sleep(0.2 * self.TIME_SCALE)
        faces = 0
        t0 = time.time()
        step = 20
        for done in range(step, total + step, step):
            done = min(done, total)
            if pause:
                pause.wait(cancel)
            if cancel and cancel.cancelled:
                return
            time.sleep(0.06 * self.TIME_SCALE)
            faces += int(step * rng.uniform(1.2, 2.2))
            el = max(1e-6, time.time() - t0)
            rate = done / el
            if progress:
                progress(Progress("detect", done, total, faces_found=faces, people=len(st.people),
                                  rate=rate, eta_seconds=(total - done) / max(rate, 1e-6)))
        with st.lock:
            if not st.scanned:
                _populate(st)
            else:
                base = max(st.photos) if st.photos else 0
                for i in range(1, total + 1):
                    pid = base + i
                    st.photos[pid] = Photo(pid, os.path.join(st.root, "new", f"IMG_{pid:05d}.jpg"),
                                           2_000_000, time.time(), f"n{pid}", 4000, 3000, "done", None, 0)
                    if i % 5 == 0:
                        _add_face(st, pid, None, rng.uniform(0.6, 0.95), 100 + rng.randint(0, 9))
        self.recluster(options.strictness, progress)
        if progress:
            progress(Progress("done", total, total, faces_found=faces, people=len(st.people)))

    def recluster(self, strictness: float = 0.55, progress=None) -> None:
        steps = 10
        for i in range(1, steps + 1):
            time.sleep(0.05 * self.TIME_SCALE)
            if progress:
                progress(Progress("cluster", i, steps, people=len(self._st.people), message="Grouping faces…"))

    def export(self, options: ExportOptions, progress=None, cancel=None) -> dict[str, int]:
        if not options.output_dir:
            raise ValueError("No output folder chosen")
        people = self.people(min_photos=options.min_photos)
        if not options.include_unnamed:
            people = [p for p in people if p.name]
        result: dict[str, int] = {}
        total = sum(p.photo_count for p in people)
        done = 0
        t0 = time.time()
        for p in people:
            if cancel and cancel.cancelled:
                break
            time.sleep(0.03 * self.TIME_SCALE)
            folder = p.name if p.name else f"Unnamed_{p.id:03d}"
            result[folder] = p.photo_count
            done += p.photo_count
            el = max(1e-6, time.time() - t0)
            if progress:
                progress(Progress("export", done, total, rate=done / el,
                                  eta_seconds=(total - done) / max(done / el, 1e-6), message=folder))
        if options.include_no_face:
            nf = self.stats()["no_face"]
            if nf:
                result["_No_Face"] = nf
        if progress:
            progress(Progress("done", total, total))
        return result

    # ---- reads ----
    def stats(self) -> dict[str, int]:
        st = self._st
        with st.lock:
            photos = len(st.photos)
            faces = len(st.faces)
            no_face = sum(1 for p in st.photos.values() if p.face_count == 0)
            unassigned = sum(1 for f in st.faces.values() if f.person_id is None)
            people = len(st.people)
            named = sum(1 for p in st.people.values() if p.name)
        return {"photos": photos, "done": photos, "pending": 0, "faces": faces, "people": people,
                "named": named, "no_face": no_face, "unassigned": unassigned}

    def _person(self, p: _P) -> Person:
        faces = [f for f in self._st.faces.values() if f.person_id == p.id]
        return Person(p.id, p.name, p.hidden, len(faces), len({f.photo_id for f in faces}))

    def people(self, include_hidden: bool = False, min_photos: int = 0) -> list[Person]:
        st = self._st
        with st.lock:
            counts: dict[int, list] = {}
            for f in st.faces.values():
                if f.person_id is not None:
                    c = counts.setdefault(f.person_id, [0, set()])
                    c[0] += 1
                    c[1].add(f.photo_id)
            out = []
            for p in st.people.values():
                if p.hidden and not include_hidden:
                    continue
                fc, ph = counts.get(p.id, [0, set()])
                if len(ph) >= min_photos:
                    out.append(Person(p.id, p.name, p.hidden, fc, len(ph)))
        out.sort(key=lambda p: (-p.photo_count, p.id))
        return out

    def person(self, person_id: int) -> Optional[Person]:
        with self._st.lock:
            p = self._st.people.get(person_id)
            return self._person(p) if p else None

    @staticmethod
    def _face(f: _F) -> Face:
        return Face(f.id, f.photo_id, f.box, f.score, f.person_id, f.locked)

    def person_faces(self, person_id: int, limit: int = 60) -> list[Face]:
        with self._st.lock:
            fs = [f for f in self._st.faces.values() if f.person_id == person_id]
        fs.sort(key=lambda f: (not f.locked, -f.score))
        return [self._face(f) for f in fs[:limit]]

    def person_photos(self, person_id: int) -> list[Photo]:
        st = self._st
        with st.lock:
            ids = sorted({f.photo_id for f in st.faces.values() if f.person_id == person_id})
            return [st.photos[i] for i in ids]

    def review_queue(self, limit: int = 200) -> list[Face]:
        with self._st.lock:
            fs = [f for f in self._st.faces.values() if f.person_id is None]
        fs.sort(key=lambda f: -f.score)
        return [self._face(f) for f in fs[:limit]]

    def face_thumbnail(self, face_id: int, size: int = 160) -> bytes:
        st = self._st
        with st.lock:
            f = st.faces.get(face_id)
            if f is None:
                raise KeyError(f"face {face_id} not found")
            key = ("f", face_id, size)
            b = st.thumbs.get(key)
            look = f.look
        if b is None:
            time.sleep(0.002 * self.TIME_SCALE)
            b = _draw_face(look, face_id, size)
            with st.lock:
                st.thumbs[key] = b
        return b

    def photo_thumbnail(self, photo_id: int, size: int = 256) -> bytes:
        st = self._st
        with st.lock:
            if photo_id not in st.photos:
                raise KeyError(f"photo {photo_id} not found")
            key = ("p", photo_id, size)
            b = st.thumbs.get(key)
            looks = [f.look for f in st.faces.values() if f.photo_id == photo_id]
        if b is None:
            b = _draw_photo(photo_id, looks[:4], size)
            with st.lock:
                st.thumbs[key] = b
        return b

    def person_cover_face(self, person_id: int) -> Optional[int]:
        fs = self.person_faces(person_id, limit=1)
        return fs[0].id if fs else None

    def merge_suggestions(self, person_id: Optional[int] = None, limit: int = 10) -> list[MergeSuggestion]:
        st = self._st
        with st.lock:
            ps = [p for p in st.people.values() if not p.hidden]
            out = []
            for i, a in enumerate(ps):
                for b in ps[i + 1:]:
                    if person_id is not None and person_id not in (a.id, b.id):
                        continue
                    sim = sum(x * y for x, y in zip(a.vec, b.vec))
                    if sim > 0.7:
                        out.append(MergeSuggestion(a.id, b.id, float(sim)))
        out.sort(key=lambda m: -m.similarity)
        return out[:limit]

    # ---- edits ----
    def rename_person(self, person_id: int, name: Optional[str]) -> None:
        with self._st.lock:
            p = self._st.people.get(person_id)
            if p is None:
                raise KeyError(f"person {person_id} not found")
            p.name = (name or "").strip() or None

    def merge_people(self, keep_id: int, merge_id: int) -> None:
        st = self._st
        with st.lock:
            keep, merge = st.people[keep_id], st.people[merge_id]
            for f in st.faces.values():
                if f.person_id == merge_id:
                    f.person_id, f.locked = keep_id, True
            if not keep.name and merge.name:
                keep.name = merge.name
            del st.people[merge_id]

    def remove_face(self, face_id: int) -> None:
        with self._st.lock:
            f = self._st.faces[face_id]
            f.rejected, f.person_id, f.locked = f.person_id, None, False

    def assign_face(self, face_id: int, person_id: int) -> None:
        with self._st.lock:
            if person_id not in self._st.people:
                raise KeyError(f"person {person_id} not found")
            f = self._st.faces[face_id]
            f.person_id, f.locked = person_id, True

    def split_person(self, person_id: int, face_ids: list[int]) -> int:
        st = self._st
        with st.lock:
            src = st.people[person_id]
            new_id = self.create_person(None)
            st.people[new_id].vec = src.vec
            st.people[new_id].look = src.look
            for fid in face_ids:
                f = st.faces[fid]
                if f.person_id == person_id:
                    f.person_id, f.locked = new_id, True
            return new_id

    def hide_person(self, person_id: int, hidden: bool = True) -> None:
        with self._st.lock:
            self._st.people[person_id].hidden = bool(hidden)

    # ---- extras (not in the Library contract) ----
    def photo(self, photo_id: int) -> Optional[Photo]:
        with self._st.lock:
            return self._st.photos.get(photo_id)

    def create_person(self, name: Optional[str] = None) -> int:
        st = self._st
        with st.lock:
            pid = st.next_person
            st.next_person += 1
            st.people[pid] = _P(pid, (name or "").strip() or None, False, 200 + pid, _vec(random.Random(pid)))
            return pid

    def delete_all_data(self) -> None:
        with _STORES_LOCK:
            _STORES.pop(_key(self._root_str), None)
        if self._root_str in _RECENTS:
            _RECENTS.remove(self._root_str)
