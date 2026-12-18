"""Desktop app entry point: `python -m facesort` (add `--demo` for the fake library)."""
from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from typing import Optional, Sequence

from ..config import APP_NAME, app_data_dir

log = logging.getLogger("facesort.ui")


def setup_logging() -> None:
    """Log to <app data>/facesort.log (tracebacks of failed jobs end up there)."""
    root = logging.getLogger("facesort")
    path = app_data_dir() / "facesort.log"
    for h in list(root.handlers):
        if isinstance(h, RotatingFileHandler):
            if getattr(h, "baseFilename", "") == str(path):
                return
            root.removeHandler(h)
            h.close()
    try:
        h = RotatingFileHandler(path, maxBytes=2_000_000, backupCount=2, encoding="utf-8")
    except OSError:
        return
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(threadName)s %(name)s: %(message)s"))
    root.addHandler(h)
    root.setLevel(logging.INFO)


def want_demo(argv: Sequence[str]) -> bool:
    return "--demo" in argv or os.environ.get("FACESORT_DEMO", "").strip().lower() in {"1", "true", "yes", "on"}


def choose_backend(demo: bool):
    """The real Library by default; the in-memory fake for --demo / FACESORT_DEMO=1."""
    if demo:
        from .fake_library import FakeLibrary
        return FakeLibrary
    from ..library import Library
    return Library


def choose_dupes_backend(demo: bool):
    """The real DuplicateFinder by default; the made-up one for --demo / FACESORT_DEMO=1."""
    if demo:
        from .fake_duplicates import FakeDuplicateFinder
        return FakeDuplicateFinder
    from ..duplicates import DuplicateFinder
    return DuplicateFinder


def create_app(argv: Optional[Sequence[str]] = None):
    """Create (or reuse) the QApplication with FaceSort's look applied."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    from . import theme
    from .widgets import app_icon

    app = QApplication.instance()
    if app is not None:
        # Windows closed earlier (tests build many) are only deleteLater()'d; delete them now, or
        # every re-applied style sheet below has to restyle them too.
        from PySide6.QtCore import QEvent
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    if app is None:
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
        app = QApplication(list(argv) if argv is not None else sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setWindowIcon(app_icon())
    theme.apply(app)
    if sys.platform == "win32":
        try:  # own taskbar icon/grouping instead of python.exe's
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("FaceSort.Desktop")
        except Exception:
            pass
    return app


def build(argv: Optional[Sequence[str]] = None, demo: Optional[bool] = None, restore: bool = True):
    """Create the app and main window without entering the event loop (used by tests)."""
    argv = list(argv if argv is not None else sys.argv)
    setup_logging()
    app = create_app(argv)
    from .main_window import MainWindow
    from .widgets import install_excepthook
    install_excepthook()
    demo = want_demo(argv) if demo is None else demo
    backend = choose_backend(demo)
    win = MainWindow(backend, demo=demo, restore=restore, dupes_backend=choose_dupes_backend(demo))
    return app, win


def run(argv: Optional[Sequence[str]] = None) -> int:
    app, win = build(argv)
    win.show()
    log.info("FaceSort UI started (%s)", "demo" if win.demo else "real library")
    return app.exec()


if __name__ == "__main__":
    sys.exit(run())
