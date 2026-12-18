"""Asynchronous thumbnail loading with an LRU cache of QPixmaps.

Keys are tuples: ("cover", person_id, size), ("face", face_id, size) or
("photo", photo_id, size). Cover and face thumbnails come back as round or
rounded-square images; photo thumbnails keep their aspect ratio.

A couple of plain Python threads each open their own Library (SQLite is per
thread), take requests newest-first (whatever was just scrolled into view
wins), fetch the JPEG bytes and decode them into a QImage. The GUI thread turns
images into QPixmaps, keeps the most recent ones in an LRU cache and emits
`loaded(key)` so views can repaint.
"""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict, deque
from typing import Optional

from PySide6.QtCore import QObject, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPainter, QPainterPath, QPixmap

log = logging.getLogger("facesort.ui")

_NONE = object()  # cached "this person has no face"/"failed" marker


def _shape(img: QImage, kind: str, size: int) -> QImage:
    if kind == "photo" or img.isNull():
        return img
    out = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    out.fill(Qt.GlobalColor.transparent)
    p = QPainter(out)
    p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
    path = QPainterPath()
    if kind == "cover":
        path.addEllipse(QRectF(0, 0, size, size))
    else:
        r = size * 0.08
        path.addRoundedRect(QRectF(0, 0, size, size), r, r)
    p.setClipPath(path)
    scaled = img.scaled(size, size, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                        Qt.TransformationMode.SmoothTransformation)
    p.drawImage((size - scaled.width()) // 2, (size - scaled.height()) // 2, scaled)
    p.end()
    return out


class ThumbLoader(QObject):
    loaded = Signal(object)            # key
    _delivered = Signal(object, object, int)  # key, QImage|None, epoch (worker -> GUI)

    def __init__(self, backend, root: str, threads: int = 2, cache_size: int = 900, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.root = root
        self.cache_size = cache_size
        self._cache: "OrderedDict[tuple, object]" = OrderedDict()
        self._stale: set = set()
        self._queue: deque = deque()
        self._pending: set = set()
        self._cv = threading.Condition()
        self._stop = False
        self._epoch = 0
        self._delivered.connect(self._on_delivered, Qt.ConnectionType.QueuedConnection)
        self._threads = [threading.Thread(target=self._loop, name=f"FaceSort-thumbs-{i}", daemon=True)
                         for i in range(threads)]
        for t in self._threads:
            t.start()
        # Coalesce many tiny 'loaded' bursts into fewer repaints.
        self._batch: list = []
        self._flush = QTimer(self)
        self._flush.setSingleShot(True)
        self._flush.setInterval(16)
        self._flush.timeout.connect(self._emit_batch)

    # ---- GUI-thread API ----
    def get(self, key: tuple) -> Optional[QPixmap]:
        """Cached pixmap, or None (and a background load is queued)."""
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            if key in self._stale:
                self._request(key)
            return None if hit is _NONE else hit
        self._request(key)
        return None

    def peek(self, key: tuple) -> Optional[QPixmap]:
        hit = self._cache.get(key)
        return None if hit is None or hit is _NONE else hit

    def is_known(self, key: tuple) -> bool:
        return key in self._cache

    def invalidate_covers(self, person_ids=None) -> None:
        """Covers may have changed (merge, split, remove). Keep showing the old
        image until the new one arrives, to avoid flicker."""
        self._epoch += 1
        for k in self._cache:
            if k[0] == "cover" and (person_ids is None or k[1] in person_ids):
                self._stale.add(k)

    def clear(self) -> None:
        self._epoch += 1
        self._cache.clear()
        self._stale.clear()

    def shutdown(self) -> None:
        with self._cv:
            self._stop = True
            self._queue.clear()
            self._cv.notify_all()
        for t in self._threads:
            t.join(timeout=2)

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """For tests: wait until nothing is queued or in flight."""
        import time
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._cv:
                if not self._pending:
                    return True
            time.sleep(0.01)
        return False

    # ---- internals ----
    def _request(self, key: tuple) -> None:
        with self._cv:
            if key in self._pending or self._stop:
                return
            self._pending.add(key)
            self._queue.append((key, self._epoch))
            while len(self._queue) > 400:            # scrolled past: forget the oldest
                old, _ = self._queue.popleft()
                self._pending.discard(old)
            self._cv.notify()

    def _loop(self) -> None:
        lib = None
        try:
            while True:
                with self._cv:
                    while not self._queue and not self._stop:
                        self._cv.wait()
                    if self._stop:
                        return
                    key, epoch = self._queue.pop()      # newest first
                if lib is None:
                    try:
                        lib = self.backend.open(self.root)
                    except Exception:
                        log.exception("thumbnail loader could not open library")
                        with self._cv:
                            self._pending.discard(key)
                        return
                img = self._load(lib, key)
                if not self._stop:
                    self._delivered.emit(key, img, epoch)
        finally:
            if lib is not None:
                try:
                    lib.close()
                except Exception:
                    pass

    @staticmethod
    def _load(lib, key) -> Optional[QImage]:
        kind, ident, size = key
        try:
            if kind == "cover":
                fid = lib.person_cover_face(ident)
                if fid is None:
                    return None
                data = lib.face_thumbnail(fid, size)
            elif kind == "face":
                data = lib.face_thumbnail(ident, size)
            else:
                data = lib.photo_thumbnail(ident, size)
            img = QImage.fromData(data)
            if img.isNull():
                return None
            return _shape(img, kind, size)
        except Exception as exc:
            log.warning("thumbnail %s failed: %s", key, exc)
            return None

    def _on_delivered(self, key, img, epoch) -> None:
        with self._cv:
            self._pending.discard(key)
        if key[0] == "cover" and epoch < self._epoch and key in self._stale:
            # an older request finished after an invalidation; ask again
            self._request(key)
        else:
            self._stale.discard(key)
        self._cache[key] = QPixmap.fromImage(img) if img is not None else _NONE
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            old, _ = self._cache.popitem(last=False)
            self._stale.discard(old)
        self._batch.append(key)
        if not self._flush.isActive():
            self._flush.start()

    def _emit_batch(self) -> None:
        batch, self._batch = self._batch, []
        for k in batch:
            self.loaded.emit(k)
