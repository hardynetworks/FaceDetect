"""The scan job: discover -> hash/dedupe -> decode (thread pool) -> detect -> embed -> DB.

Decoding JPEG/HEIC/raw is the CPU bottleneck, so a small pool of threads reads +
hashes + decodes + downscales files ahead of the main loop (bounded window,
results consumed in order). The main thread runs the detector per photo and
the recogniser once per `batch_size` photos (all their faces in one run), so the
GPU stays busy. ONNX Runtime releases the GIL, so the threads overlap.

DB writes are committed every COMMIT_EVERY photos; a photo stays 'pending'
until its faces are written, so cancel / crash / pause just resume next time.
"""
from __future__ import annotations

import collections
import hashlib
import logging
import os
import stat
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from ..config import IMAGE_EXTS
from . import images

log = logging.getLogger(__name__)

COMMIT_EVERY = 50
EXPORT_MARKER = ".facesort-export"
SKIP_DIRS = {"$recycle.bin", "system volume information", "@eadir", "#recycle", "__macosx",
             ".thumbnails", "thumbs", "$windows.~bt", "$windows.~ws", "windows", "program files",
             "program files (x86)", "programdata", "appdata"}
_HIDDEN_ATTRS = getattr(stat, "FILE_ATTRIBUTE_HIDDEN", 2) | getattr(stat, "FILE_ATTRIBUTE_SYSTEM", 4)


def _is_hidden(entry: os.DirEntry) -> bool:
    if entry.name.startswith("."):
        return True
    if sys.platform == "win32":
        try:
            return bool(entry.stat(follow_symlinks=False).st_file_attributes & _HIDDEN_ATTRS)
        except (OSError, AttributeError):
            return False
    return False


def iter_image_files(root: str | Path, exclude: tuple[str, ...] = (),
                     recursive: bool = True) -> Iterator[tuple[str, int, float]]:
    """Yield (absolute path, size, mtime) of image files under root, recursively
    (only root itself when recursive=False).
    Skips hidden/system folders, folders named in SKIP_DIRS, folders that contain
    an export marker file, and any folder in `exclude` (normalised absolute paths)."""
    root = os.path.abspath(str(root))
    excl = {os.path.normcase(os.path.abspath(e)) for e in exclude if e}
    stack = [root]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(images.long_path(d)) as it:
                entries = list(it)
        except OSError:
            continue
        if any(e.name == EXPORT_MARKER for e in entries) and d != root:
            continue
        subdirs = []
        for e in entries:
            try:
                if e.is_dir(follow_symlinks=False):
                    if _is_hidden(e) or e.name.lower() in SKIP_DIRS:
                        continue
                    full = os.path.join(d, e.name)
                    if os.path.normcase(full) in excl:
                        continue
                    subdirs.append(full)
                elif e.is_file(follow_symlinks=False):
                    if os.path.splitext(e.name)[1].lower() not in IMAGE_EXTS or e.name.startswith("._"):
                        continue
                    st = e.stat(follow_symlinks=False)
                    yield os.path.join(d, e.name), st.st_size, st.st_mtime
            except OSError:
                continue
        if recursive:
            stack.extend(sorted(subdirs, reverse=True))


def quick_hash(data: bytes) -> str:
    """sha1 of size + first and last 64 KB. Cheap duplicate detection."""
    h = hashlib.sha1(str(len(data)).encode())
    h.update(data[:65536])
    h.update(data[-65536:])
    return h.hexdigest()


def quick_hash_file(path: str) -> str:
    size = os.path.getsize(images.long_path(path))
    h = hashlib.sha1(str(size).encode())
    with open(images.long_path(path), "rb") as f:
        h.update(f.read(65536))
        if size > 65536:
            f.seek(max(0, size - 65536))
        else:
            f.seek(0)
        h.update(f.read(65536))
    return h.hexdigest()


@dataclass
class Decoded:
    photo_id: int
    path: str
    hash: Optional[str] = None
    img: Optional[np.ndarray] = None
    scale: float = 1.0
    width: int = 0
    height: int = 0
    error: Optional[str] = None


def _decode(photo_id: int, path: str, max_side: int) -> Decoded:
    out = Decoded(photo_id, path)
    try:
        data = images.read_bytes(path)
        out.hash = quick_hash(data)
        out.img, out.scale, out.width, out.height = images.load_image(path, max_side=max_side, data=data)
    except Exception as e:  # noqa: BLE001 - any failure marks the photo as error
        out.error = f"{type(e).__name__}: {e}"[:500]
    return out


class RateMeter:
    """Items/second over the last `window` seconds."""

    def __init__(self, window: float = 10.0):
        self.window = window
        self.samples: collections.deque[tuple[float, int]] = collections.deque()

    def add(self, done: int) -> float:
        now = time.monotonic()
        self.samples.append((now, done))
        while len(self.samples) > 2 and now - self.samples[0][0] > self.window:
            self.samples.popleft()
        t0, d0 = self.samples[0]
        return (done - d0) / (now - t0) if now > t0 else 0.0


class Models:
    """Detector + embedder sessions, kept alive across scans in one process."""
    _cache: dict[tuple[str, str], "Models"] = {}

    def __init__(self, quality: str, device: str):
        from . import models as mp
        from .detector import Detector
        from .embedder import Embedder
        if not mp.models_ready(quality):
            raise RuntimeError("Face models are not installed. Run: python -m facesort models download")
        from .runtime import session_device
        det_path, rec_path = str(mp.detector_path(quality)), str(mp.recogniser_path(quality))
        self.detector = Detector(det_path, device)
        self.embedder = Embedder(rec_path, device)
        self.device = session_device(self.detector.session)
        try:
            self._warmup()
        except Exception as e:  # e.g. cuDNN DLL missing: only shows up on the first run
            if self.device == "cpu":
                raise
            log.warning("GPU inference failed (%s); falling back to CPU", e)
            self.detector = Detector(det_path, "cpu")
            self.embedder = Embedder(rec_path, "cpu")
            self.device = "cpu"
            self._warmup()

    def _warmup(self) -> None:
        img = np.zeros((480, 640, 3), np.uint8)
        self.detector.detect(img, 0.5)
        self.embedder.embed_aligned(np.zeros((2, 112, 112, 3), np.uint8))

    @classmethod
    def get(cls, quality: str, device: str) -> "Models":
        key = (quality, device)
        if key not in cls._cache:
            cls._cache[key] = Models(quality, device)
        return cls._cache[key]


def discover(lib, progress=None, cancel=None, exclude: tuple[str, ...] = ()) -> tuple[int, int, bool]:
    """Walk root, upsert every image. Removes DB rows for files that vanished (only
    when the walk completed). Returns (files_seen, needing_processing, completed)."""
    from ..library import Progress
    db = lib.db
    seen: set[str] = set()
    need = 0
    last = 0.0
    for i, (path, size, mtime) in enumerate(iter_image_files(lib.root, exclude), 1):
        if cancel is not None and cancel.cancelled:
            db.commit()
            return len(seen), need, False
        seen.add(path)
        _pid, n = db.upsert_photo(path, size, mtime)
        need += bool(n)
        if i % 500 == 0:
            db.commit()
        now = time.monotonic()
        if progress and now - last > 0.2:
            last = now
            progress(Progress("discover", i, 0, message=f"Found {i} photos"))
    # forget photos whose files are gone (faces cascade)
    gone = [r for r in db.conn.execute("SELECT id, path FROM photos") if r[1] not in seen]
    if gone:
        db.conn.executemany("DELETE FROM photos WHERE id=?", [(r[0],) for r in gone])
    db.commit()
    lib._removed_photos = len(gone)
    return len(seen), need, True


def run_scan(lib, options, progress=None, cancel=None, pause=None, on_faces=None) -> dict:
    """See Library.scan. Returns a summary dict.

    on_faces(photo_id, path, face_ids, boxes, embeddings), if given, is called for each
    processed photo right after its faces are written (before the commit); used by
    Find one person to score new faces as they come."""
    from ..library import Progress
    from .embedder import align_face
    db = lib.db
    t_start = time.monotonic()
    exclude = tuple(lib.export_dirs()) if hasattr(lib, "export_dirs") else ()
    seen, _need, _complete = discover(lib, progress, cancel, exclude)
    if cancel is not None and cancel.cancelled:
        return {"cancelled": True}
    pending = db.pending_photos()
    total = len(pending)
    summary = {"photos": seen, "processed": 0, "faces": 0, "errors": 0, "duplicates": 0, "cancelled": False}
    if total:
        if progress:
            progress(Progress("detect", 0, total, message="Loading face models"))
        models = Models.get(options.quality, options.device)
        summary["device"] = models.device
        # embeddings of different model packs are not comparable; remember which one made them
        if db.get_meta("model_quality") is None:
            db.set_meta("model_quality", options.quality)
        n_threads = max(2, min(4, (os.cpu_count() or 4) - 1))
        window = n_threads * 3
        meter = RateMeter()
        batch: list[tuple[Decoded, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]] = []
        done = 0
        since_commit = 0
        faces_found = int(db.conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0])
        last_report = 0.0
        batch_photos = max(1, int(options.batch_size))

        def flush():
            nonlocal faces_found
            crops = [c for item in batch for c in item[4]]
            try:
                embs = models.embedder.embed_aligned(crops) if crops else np.zeros((0, 512), np.float32)
            except Exception as e:  # noqa: BLE001
                log.warning("Recogniser failed on a batch: %s", e)
                for dec, *_ in batch:
                    db.mark_photo(dec.photo_id, "error", error=f"recogniser: {e}"[:500])
                summary["errors"] += len(batch)
                batch.clear()
                return
            k = 0
            for dec, boxes, scores, lms, cr in batch:
                e = embs[k:k + len(cr)]
                k += len(cr)
                db.conn.execute("DELETE FROM faces WHERE photo_id=?", (dec.photo_id,))
                ids = db.add_faces(dec.photo_id, boxes, scores, lms, e)
                db.mark_photo(dec.photo_id, "done", width=dec.width, height=dec.height)
                if on_faces is not None:
                    try:
                        on_faces(dec.photo_id, dec.path, ids, boxes, e)
                    except Exception as ex:  # noqa: BLE001 - a listener must not break the scan
                        log.warning("on_faces listener failed: %s", ex)
                faces_found += len(cr)
            batch.clear()

        def report(force: bool = False):
            nonlocal last_report
            now = time.monotonic()
            if progress and (force or now - last_report > 0.25):
                last_report = now
                rate = meter.add(done)
                eta = (total - done) / rate if rate > 0 else 0.0
                progress(Progress("detect", done, total, faces_found=faces_found, rate=rate,
                                  eta_seconds=eta, message=f"Running on {models.device.upper()}"))

        with ThreadPoolExecutor(n_threads, thread_name_prefix="facesort-decode") as pool:
            queue: collections.deque = collections.deque()
            it = iter(pending)

            def fill():
                while len(queue) < window:
                    ph = next(it, None)
                    if ph is None:
                        return
                    queue.append(pool.submit(_decode, ph.id, ph.path, options.max_side))

            fill()
            while queue:
                if pause is not None and pause.paused:
                    if batch:
                        flush()
                    db.commit()
                    if progress:
                        progress(Progress("detect", done, total, faces_found=faces_found, message="Paused"))
                    pause.wait(cancel)
                if cancel is not None and cancel.cancelled:
                    summary["cancelled"] = True
                    for f in queue:
                        f.cancel()
                    break
                dec: Decoded = queue.popleft().result()
                fill()
                done += 1
                since_commit += 1
                try:
                    if dec.hash is not None:
                        dup = db.set_photo_hash(dec.photo_id, dec.hash)
                        if dup is not None and options.skip_duplicates:
                            db.mark_photo(dec.photo_id, "duplicate", width=dec.width or None,
                                          height=dec.height or None)
                            summary["duplicates"] += 1
                            continue
                    if dec.error is not None:
                        raise RuntimeError(dec.error)
                    img = dec.img
                    boxes, scores, lms = models.detector.detect(img, threshold=options.det_threshold)
                    if len(boxes):
                        inv = 1.0 / dec.scale
                        bo = boxes * inv
                        short = np.minimum(bo[:, 2] - bo[:, 0], bo[:, 3] - bo[:, 1])
                        keep = short >= options.min_face_px
                        boxes, scores, lms, bo = boxes[keep], scores[keep], lms[keep], bo[keep]
                        crops = [align_face(img, lm) for lm in lms]
                        batch.append((dec, bo, scores, lms * inv, crops))
                    else:
                        batch.append((dec, np.zeros((0, 4), np.float32), scores, None, []))
                    summary["processed"] += 1
                    dec.img = None
                    if len(batch) >= batch_photos:
                        flush()
                except Exception as e:  # noqa: BLE001
                    log.warning("Failed on %s: %s", dec.path, e)
                    db.mark_photo(dec.photo_id, "error", error=str(e)[:500])
                    summary["errors"] += 1
                finally:
                    if since_commit >= COMMIT_EVERY:
                        if batch:
                            flush()
                        db.commit()
                        since_commit = 0
                    report()
            if not summary["cancelled"] and batch:
                flush()
            # on cancel, the unflushed batch stays 'pending' and is redone next time
            batch.clear()
            db.commit()
            report(force=True)
    summary["faces"] = int(db.conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0])
    summary["removed"] = getattr(lib, "_removed_photos", 0)
    summary["seconds"] = round(time.monotonic() - t_start, 2)
    return summary
