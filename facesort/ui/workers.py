"""Background jobs for the UI.

JobWorker runs one long Library job (scan, recluster, export, download_models)
on a QThread. If given a root it opens its OWN Library there (SQLite
connections are per thread) and closes it afterwards. Results and progress
come back as Qt signals, which are delivered on the GUI thread.

FuncWorker runs any small blocking callable (device detection, counting
images) off the GUI thread.
"""
from __future__ import annotations

import logging
import os
import threading
import time
import traceback
from typing import Any, Callable, Optional

from PySide6.QtCore import QObject, QThread, Signal

from ..config import IMAGE_EXTS
from ..library import CancelToken, PauseToken, Progress

log = logging.getLogger("facesort.ui")

# job(lib_or_None, report, cancel, pause) -> result
Job = Callable[[Any, Callable[[Progress], None], CancelToken, PauseToken], Any]


class JobWorker(QThread):
    progress = Signal(object)          # Progress
    succeeded = Signal(object)         # job result (also emitted after a cancel; check .cancelled)
    failed = Signal(str, str)          # friendly message, traceback text

    MIN_INTERVAL = 0.066               # at most ~15 progress signals per second

    def __init__(self, job: Job, backend=None, root: Optional[str] = None, name: str = "job", parent=None):
        super().__init__(parent)
        self.job = job
        self.backend = backend
        self.root = root
        self.name = name
        self.cancel_token = CancelToken()
        self.pause_token = PauseToken()
        self.last_progress: Optional[Progress] = None
        self.result: Any = None
        self.error: Optional[str] = None
        self._last_emit = 0.0
        self._last_stage = None
        self.setObjectName(f"FaceSort-{name}")

    # ---- control (call from the GUI thread) ----
    def pause(self) -> None:
        self.pause_token.pause()

    def resume(self) -> None:
        self.pause_token.resume()

    @property
    def paused(self) -> bool:
        return self.pause_token.paused

    def cancel(self) -> None:
        self.cancel_token.cancel()
        self.pause_token.resume()

    @property
    def cancelled(self) -> bool:
        return self.cancel_token.cancelled

    # ---- thread body ----
    def _report(self, p: Progress) -> None:
        now = time.monotonic()
        final = p.stage == "done" or (p.total and p.done >= p.total)
        if p.stage != self._last_stage or final or now - self._last_emit >= self.MIN_INTERVAL:
            self._last_stage = p.stage
            self._last_emit = now
            self.last_progress = p
            self.progress.emit(p)

    def run(self) -> None:
        lib = None
        try:
            if self.root is not None:
                lib = self.backend.open(self.root)
            self.result = self.job(lib, self._report, self.cancel_token, self.pause_token)
            self.succeeded.emit(self.result)
        except Exception as exc:  # reported to the GUI as a friendly dialog
            tb = traceback.format_exc()
            log.error("Job %s failed:\n%s", self.name, tb)
            self.error = friendly_error(exc)
            self.failed.emit(self.error, tb)
        finally:
            if lib is not None:
                try:
                    lib.close()
                except Exception:
                    log.exception("closing worker library")


class FuncWorker(QObject):
    """Runs a small blocking callable on a daemon thread (so a slow call, such as
    GPU detection, can never hold up quitting the app)."""

    succeeded = Signal(object)
    failed = Signal(str, str)

    def __init__(self, fn: Callable[[], Any], name: str = "task", parent=None):
        super().__init__(parent)
        self.fn = fn
        self.name = name
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name=f"FaceSort-{self.name}", daemon=True)
        self._thread.start()

    def isRunning(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def wait(self, timeout_ms: int = 0) -> bool:
        if self._thread is not None:
            self._thread.join(timeout_ms / 1000 if timeout_ms else None)
        return not self.isRunning()

    def _run(self) -> None:
        try:
            result = self.fn()
        except Exception as exc:
            tb = traceback.format_exc()
            log.warning("Task %s failed:\n%s", self.name, tb)
            try:
                self.failed.emit(friendly_error(exc), tb)
            except RuntimeError:      # receiver already deleted (app closing)
                pass
            return
        try:
            self.succeeded.emit(result)
        except RuntimeError:
            pass


class ImageCounter(QThread):
    """Counts image files under a folder (without creating a library there).
    Emits partial counts so a huge folder shows numbers climbing."""

    counted = Signal(int, bool)        # count, finished

    def __init__(self, folder: str, parent=None):
        super().__init__(parent)
        self.folder = folder
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        n = 0
        last = time.monotonic()
        try:
            for _dirpath, dirnames, filenames in os.walk(self.folder):
                if self._stop:
                    return
                dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "$RECYCLE.BIN"]
                for f in filenames:
                    if os.path.splitext(f)[1].lower() in IMAGE_EXTS:
                        n += 1
                if time.monotonic() - last > 0.25:
                    last = time.monotonic()
                    self.counted.emit(n, False)
        except OSError:
            log.exception("counting images in %s", self.folder)
        if not self._stop:
            self.counted.emit(n, True)


def friendly_error(exc: BaseException) -> str:
    if isinstance(exc, NotImplementedError):
        return "This part of FaceSort isn't available in this build yet."
    if isinstance(exc, PermissionError):
        return f"FaceSort wasn't allowed to read or write a file:\n{exc.filename or exc}"
    if isinstance(exc, FileNotFoundError):
        return f"A file or folder could not be found:\n{exc.filename or exc}"
    if isinstance(exc, OSError) and getattr(exc, "errno", None) == 28:
        return "The disk is full. Free up some space and try again."
    if isinstance(exc, MemoryError):
        return "The computer ran out of memory. Try the Fast model or a smaller batch."
    msg = str(exc).strip() or exc.__class__.__name__
    return msg[0].upper() + msg[1:] if msg else "Something went wrong."


def stop_thread(t: Optional[QThread], timeout_ms: int = 5000) -> None:
    """Ask a worker to stop and wait for it (used on shutdown)."""
    if t is None:
        return
    for m in ("cancel", "stop"):
        if hasattr(t, m):
            getattr(t, m)()
    if t.isRunning():
        t.wait(timeout_ms)
