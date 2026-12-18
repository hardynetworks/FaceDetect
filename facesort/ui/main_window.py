"""Main window: left navigation, scan progress strip and the page stack.

Owns the GUI-thread Library (reads + small edits), the thumbnail loader and
the long-running jobs (scan, recluster, export, model download), each of
which runs in a JobWorker with its own Library.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Optional

from PySide6.QtCore import QByteArray, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QMainWindow, QMessageBox,
                               QProgressBar, QStackedWidget, QVBoxLayout, QWidget)

from ..config import APP_NAME
from ..library import ExportOptions, ScanOptions
from . import theme
from .dupes_page import DupesPage
from .export_page import ExportPage, export_options_for
from .find_page import FindPage
from .people_page import PeoplePage
from .review_page import ReviewPage
from .scan_page import ScanPage
from .settings_page import SettingsPage
from .thumbs import ThumbLoader
from .widgets import (JobDialog, NavButton, app_settings, button, delete_library_data, fmt_eta, fmt_int, label,
                      copy_lib_settings, lib_setting, safe_call, set_lib_setting, show_error, svg_pixmap)
from .workers import FuncWorker, JobWorker, friendly_error, stop_thread

log = logging.getLogger("facesort.ui")

PAGE_SCAN, PAGE_PEOPLE, PAGE_REVIEW, PAGE_EXPORT, PAGE_SETTINGS, PAGE_FIND, PAGE_DUPES = range(7)
# PAGE_FIND and PAGE_DUPES sit second and third in the navigation but keep their own indexes so
# Ctrl+1..5 stay as they were.
_SHORTCUTS = {PAGE_FIND: "Ctrl+Shift+F", PAGE_DUPES: "Ctrl+Shift+D"}


class ScanStrip(QFrame):
    """Progress strip shown at the top of every page while a scan runs."""

    pauseToggled = Signal()
    cancelClicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("strip")
        self.setAccessibleName("Scan progress")
        h = QHBoxLayout(self)
        h.setContentsMargins(16, 14, 16, 14)
        h.setSpacing(20)
        left = QVBoxLayout()
        left.setSpacing(8)
        top = QHBoxLayout()
        self.title = label("Starting scan…")
        self.title.setStyleSheet("font-weight: 600;")
        self.rate = label("", "muted")
        top.addWidget(self.title)
        top.addStretch(1)
        top.addWidget(self.rate)
        left.addLayout(top)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.setAccessibleName("Scan progress")
        left.addWidget(self.bar)
        h.addLayout(left, 1)
        self.stats = {}
        for key, text in (("faces", "faces found"), ("people", "people")):
            box = QVBoxLayout()
            box.setSpacing(0)
            num = label("0", "stat")
            box.addWidget(num)
            box.addWidget(label(text, "muted"))
            h.addLayout(box)
            self.stats[key] = num
        self.pause = button("Pause", icon="pause")
        self.pause.setToolTip("Pause the scan (your GPU is freed while paused)")
        self.pause.clicked.connect(self.pauseToggled)
        self.cancel = button("Stop", icon="stop", tip="Stop the scan. Photos done so far are kept.")
        self.cancel.setAccessibleName("Stop scan")
        self.cancel.clicked.connect(self.cancelClicked)
        h.addWidget(self.pause)
        h.addWidget(self.cancel)

    def set_paused(self, paused: bool) -> None:
        self.pause.setText("Resume" if paused else "Pause")
        self.pause.setAccessibleName("Resume scan" if paused else "Pause scan")
        from .widgets import svg_icon
        self.pause.setIcon(svg_icon("play" if paused else "pause", theme.TEXT_2, 16))

    def show_progress(self, p, paused: bool = False) -> None:
        if p.stage == "discover":
            self.title.setText(f"Looking for photos… {fmt_int(p.total or p.done)} found" if (p.total or p.done)
                               else "Looking for photos…")
            self.bar.setRange(0, 0)
            self.rate.setText("")
        elif p.stage == "cluster":
            self.title.setText("Grouping faces into people…")
            if p.total:
                self.bar.setRange(0, 1000)
                self.bar.setValue(int(1000 * p.done / max(1, p.total)))
            else:
                self.bar.setRange(0, 0)
            self.rate.setText("")
        elif p.stage == "done":
            self.title.setText("Scan complete")
            self.bar.setRange(0, 1000)
            self.bar.setValue(1000)
            self.rate.setText("")
        elif p.stage == "detect" and not p.done and p.message:
            self.title.setText(p.message + "…" if not p.message.endswith("…") else p.message)
            self.bar.setRange(0, 0)
            self.rate.setText(f"{fmt_int(p.total)} photos to scan" if p.total else "")
        else:
            verb = "Paused at" if paused else "Scanning…"
            self.title.setText(f"{verb} {fmt_int(p.done)} of {fmt_int(p.total)} photos")
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(1000 * p.done / max(1, p.total)) if p.total else 0)
            bits = []
            if p.rate and not paused:
                bits.append(f"{p.rate:,.0f} photos/s")
            eta = fmt_eta(p.eta_seconds) if not paused else ""
            if eta:
                bits.append(eta)
            self.rate.setText(" · ".join(bits))
        if p.faces_found:
            self.stats["faces"].setText(fmt_int(p.faces_found))
        if p.people:
            self.stats["people"].setText(fmt_int(p.people))

    def reset(self) -> None:
        self.title.setText("Starting scan…")
        self.rate.setText("")
        self.bar.setRange(0, 0)
        for n in self.stats.values():
            n.setText("0")
        self.set_paused(False)
        self.pause.setEnabled(True)
        self.cancel.setEnabled(True)


class MainWindow(QMainWindow):
    libraryChanged = Signal(object)
    scanFinished = Signal(bool)        # True = completed, False = cancelled/failed

    def __init__(self, backend, demo: bool = False, restore: bool = True, dupes_backend=None):
        super().__init__()
        self.backend = backend
        if dupes_backend is None:
            from .app import choose_dupes_backend
            dupes_backend = choose_dupes_backend(demo)
        self.dupes_backend = dupes_backend
        self.demo = demo
        self.lib = None
        self.root: Optional[str] = None
        self.loader: Optional[ThumbLoader] = None
        self.scan_worker: Optional[JobWorker] = None
        self.active_dialog: Optional[JobDialog] = None
        self._devices_worker = None
        self._last_people_seen = 0
        self._closing = False
        self.setWindowTitle(APP_NAME + (" (demo)" if demo else ""))
        self.setMinimumSize(980, 620)

        central = QWidget()
        central.setObjectName("page")
        self.setCentralWidget(central)
        h = QHBoxLayout(central)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        # ---- nav ----
        nav = QFrame()
        nav.setObjectName("nav")
        nav.setFixedWidth(220)
        nv = QVBoxLayout(nav)
        nv.setContentsMargins(10, 16, 10, 16)
        nv.setSpacing(4)
        brand = QHBoxLayout()
        brand.setContentsMargins(10, 0, 0, 12)
        brand.setSpacing(10)
        logo = label()
        logo.setPixmap(svg_pixmap("logo", theme.LINK, 20))
        brand.addWidget(logo)
        bt = label(APP_NAME)
        bt.setStyleSheet("font-size: 15px; font-weight: 700;")
        brand.addWidget(bt)
        brand.addStretch(1)
        nv.addLayout(brand)
        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav: dict[int, NavButton] = {}
        for page, text, icon, badge in ((PAGE_SCAN, "New scan", "scan", "plain"),
                                        (PAGE_FIND, "Find a person", "find", "plain"),
                                        (PAGE_DUPES, "Duplicates", "dupes", "plain"),
                                        (PAGE_PEOPLE, "People", "people", "plain"),
                                        (PAGE_REVIEW, "Review queue", "review", "amber"),
                                        (PAGE_EXPORT, "Export folders", "export", "plain"),
                                        (PAGE_SETTINGS, "Settings", "settings", "plain")):
            b = NavButton(text, icon, badge)
            b.setToolTip(f"{text} ({_SHORTCUTS.get(page, f'Ctrl+{page + 1}')})")
            if page in (PAGE_FIND, PAGE_DUPES):
                b.set_tag("New")
            self.nav_group.addButton(b, page)
            self.nav[page] = b
            nv.addWidget(b)
        nv.addStretch(1)
        self.gpu_box = QFrame()
        self.gpu_box.setObjectName("infoBox")
        gl = QVBoxLayout(self.gpu_box)
        gl.setContentsMargins(12, 10, 12, 10)
        gl.setSpacing(2)
        gt = label("GPU")
        gt.setStyleSheet("font-weight: 600; font-size: 12px;")
        gl.addWidget(gt)
        self.gpu_label = label("Detecting…", "faint", wrap=True)
        gl.addWidget(self.gpu_label)
        gl.addWidget(label("Runs 100% offline", "faint"))
        nv.addWidget(self.gpu_box)
        h.addWidget(nav)

        # ---- pages ----
        self.stack = QStackedWidget()
        h.addWidget(self.stack, 1)
        self.scan_page = ScanPage()
        self.people_page = PeoplePage()
        self.review_page = ReviewPage()
        self.export_page = ExportPage()
        self.settings_page = SettingsPage()
        self.find_page = FindPage()
        self.find_page.set_backend(backend)
        self.dupes_page = DupesPage()
        self.dupes_page.set_finder(dupes_backend)
        for p in (self.scan_page, self.people_page, self.review_page, self.export_page, self.settings_page,
                  self.find_page, self.dupes_page):
            self.stack.addWidget(p)
        self.strip = ScanStrip()
        self.strip.setVisible(False)
        self._strip_host = None
        self.strip.pauseToggled.connect(self.toggle_pause)
        self.strip.cancelClicked.connect(lambda: self.cancel_scan(confirm=True))

        self.nav_group.idClicked.connect(self.show_page)
        self.scan_page.set_backend(backend)
        self.scan_page.startRequested.connect(self.start_scan)
        self.scan_page.openRequested.connect(self._open_and_show)
        self.scan_page.backRequested.connect(lambda: self.show_page(PAGE_PEOPLE))
        self.people_page.countsChanged.connect(self.refresh_counts)
        self.people_page.exportRequested.connect(self.start_export)
        self.review_page.changed.connect(self._review_changed)
        self.export_page.exportRequested.connect(self.start_export)
        self.settings_page.reclusterRequested.connect(self.start_recluster)
        self.settings_page.deleteRequested.connect(self.delete_library)
        self.find_page.libraryEdited.connect(self._find_edited)
        self.find_page.busyChanged.connect(lambda _b: self._sync_state())
        self.find_page.browseRootRequested.connect(self._find_other_root)
        self.dupes_page.busyChanged.connect(lambda _b: self._sync_state())

        for i in range(5):
            QShortcut(QKeySequence(f"Ctrl+{i + 1}"), self, lambda i=i: self.show_page(i))
        QShortcut(QKeySequence.StandardKey.Find, self, self._find)
        QShortcut(QKeySequence("Ctrl+Shift+F"), self, lambda: self.show_page(PAGE_FIND))
        QShortcut(QKeySequence("Ctrl+Shift+D"), self, lambda: self.show_page(PAGE_DUPES))
        QShortcut(QKeySequence("F2"), self, self._rename)
        QShortcut(QKeySequence("Ctrl+E"), self, self.start_export)

        self._detect_devices()
        self.scan_page.set_recent(self._recent())
        self._restore(restore)

    # ------------------------------------------------------------------ setup
    def _recent(self) -> list[str]:
        return safe_call(self.backend.recent_roots, [], "recent_roots") or []

    def _detect_devices(self) -> None:
        w = FuncWorker(self.backend.available_devices, "devices", self)
        w.succeeded.connect(self._devices_ready)
        w.failed.connect(lambda msg, tb: self._devices_ready([]))
        self._devices_worker = w
        w.start()

    def _devices_ready(self, devices) -> None:
        self.scan_page.set_devices(devices)
        self.settings_page.set_devices(devices)
        best = next((d for d in devices if d.available and d.key != "cpu"), None) or next(
            (d for d in devices if d.available), None)
        self.gpu_label.setText(best.label if best else "Couldn't detect a GPU; will use the CPU")

    def _restore(self, restore: bool) -> None:
        s = app_settings()
        geo = s.value("window/geometry")
        if restore and isinstance(geo, (QByteArray, bytes)) and geo:
            self.restoreGeometry(geo)
        else:
            self.resize(1440, 900)
        last = s.value("last_library", "") if restore else ""
        if last and (self.demo or os.path.isdir(last)) and self.open_library(last, quiet=True):
            self.show_page(PAGE_PEOPLE)
        else:
            self.scan_page.load_defaults(None)
            if self.demo and not last:
                recent = self._recent()
                if recent and self.open_library(recent[0], quiet=True):
                    self.show_page(PAGE_PEOPLE)
                    return
            self.show_page(PAGE_SCAN)
        self._sync_state()

    # ------------------------------------------------------------------ library
    def open_library(self, root: str, quiet: bool = False) -> bool:
        if self.root == root and self.lib is not None:
            return True
        if self.find_page.busy:          # a search or export is using this library
            if not quiet:
                show_error(self, "A search is running", "Wait for the search or export to finish, "
                                                         "or stop it, before switching photo folders.")
            return False
        try:
            lib = self.backend.open(root)
        except Exception as exc:
            import traceback
            log.error("open library failed:\n%s", traceback.format_exc())
            if not quiet:
                show_error(self, "Couldn't open the library", friendly_error(exc), traceback.format_exc())
            return False
        self._close_library()
        canonical = str(getattr(lib, "root", root) or root)   # Library.open resolves the path
        if canonical != root:
            copy_lib_settings(root, canonical)
            root = canonical
        self.lib, self.root = lib, root
        if self.demo and not lib_setting(root, "output_dir", ""):
            set_lib_setting(root, "output_dir", os.path.join(os.path.dirname(root.rstrip("/\\")) or root, "Sorted"))
        self.loader = ThumbLoader(self.backend, root, parent=self)
        app_settings().setValue("last_library", root)
        self.setWindowTitle(f"{APP_NAME} — {root}" + (" (demo)" if self.demo else ""))
        self.people_page.set_library(lib, self.loader, root)
        self.review_page.set_library(lib, self.loader, root)
        self.export_page.set_library(lib, root)
        self.settings_page.set_library(root)
        self.find_page.set_library(lib, self.loader, root)
        self.dupes_page.set_library_root(root)
        self.scan_page.load_defaults(root)
        self.scan_page.set_recent(self._recent())
        self.refresh_counts()
        self._sync_state()
        self.libraryChanged.emit(root)
        return True

    def _close_library(self) -> None:
        if self.loader is not None:
            self.loader.shutdown()
            self.loader.deleteLater()
            self.loader = None
        if self.lib is not None:
            safe_call(self.lib.close)
        self.lib, self.root = None, None

    def _open_and_show(self, root: str) -> None:
        if self.open_library(root):
            self.show_page(PAGE_PEOPLE)

    def refresh_counts(self) -> None:
        if self.lib is None:
            self.nav[PAGE_PEOPLE].set_count(None)
            self.nav[PAGE_REVIEW].set_count(None)
            return
        st = safe_call(self.lib.stats, {}, "stats") or {}
        people = len(self.people_page.model.all) if self.people_page.lib is self.lib else st.get("people", 0)
        self.nav[PAGE_PEOPLE].set_count(people)
        self.nav[PAGE_REVIEW].set_count(int(st.get("unassigned", 0) or 0))

    def _sync_state(self) -> None:
        has = self.lib is not None
        running = self.scan_worker is not None
        finding = self.find_page.busy
        duping = self.dupes_page.busy
        for page in (PAGE_PEOPLE, PAGE_REVIEW, PAGE_EXPORT, PAGE_FIND):
            self.nav[page].setEnabled(has)
        self.scan_page.set_state(has, running or finding or duping)
        self.settings_page.set_busy(running or finding or duping)
        self.find_page.set_scan_running(running or duping)
        self.dupes_page.set_blocked("A face scan is running. Wait for it to finish or stop it first (both use "
                                    "the GPU)." if running else
                                    "A search for a person is running. Wait for it to finish first." if finding
                                    else "")

    # ------------------------------------------------------------------ navigation
    def show_page(self, page: int) -> None:
        if not self.nav[page].isEnabled():
            page = PAGE_SCAN
        if page == PAGE_REVIEW:
            self.review_page.reload()
        elif page == PAGE_EXPORT:
            self.export_page.load()
        elif page == PAGE_FIND:
            self.find_page.on_show()
        elif page == PAGE_DUPES:
            self.dupes_page.on_show()
        w = self.stack.widget(page)
        host = getattr(w, "strip_host", None)
        if host is not None and host is not self._strip_host:
            if self._strip_host is not None:
                self._strip_host.removeWidget(self.strip)
            host.insertWidget(0, self.strip)
            self._strip_host = host
        self.strip.setVisible(self.scan_worker is not None)
        self.stack.setCurrentIndex(page)
        self.nav[page].setChecked(True)

    def current_page(self) -> int:
        return self.stack.currentIndex()

    def _find(self) -> None:
        if self.lib is not None:
            self.show_page(PAGE_PEOPLE)
            self.people_page.focus_search()

    def _rename(self) -> None:
        if self.current_page() == PAGE_PEOPLE:
            self.people_page.panel.focus_name()

    def _find_edited(self) -> None:
        """A search scanned new photos into the library, or saved the person: refresh the other pages."""
        if self._closing:
            return
        if self.loader is not None:
            self.loader.invalidate_covers()
        self.people_page.reload()
        self.review_page.reload()
        self.refresh_counts()

    def _find_other_root(self, root: str) -> None:
        if self.find_page.busy or self.scan_worker is not None:
            return
        if self.open_library(root):
            self.show_page(PAGE_FIND)

    def _review_changed(self, pid) -> None:
        if self.loader is not None:
            self.loader.invalidate_covers()
        self.people_page.reload()
        self.refresh_counts()

    # ------------------------------------------------------------------ scan
    def start_scan(self, root: str, options: ScanOptions, output_dir: str = "") -> None:
        if self.scan_worker is not None or self.find_page.busy or self.dupes_page.busy:
            return
        try:
            ready = self.backend.models_ready(options.quality)
        except Exception:
            log.exception("models_ready failed")
            ready = False
        if not ready:
            self._download_models(options.quality, lambda: self.start_scan(root, options, output_dir))
            return
        if not self.open_library(root):
            return
        if output_dir:
            set_lib_setting(root, "output_dir", output_dir)

        def job(lib, report, cancel, pause):
            lib.scan(options, report, cancel, pause)

        w = JobWorker(job, self.backend, root, "scan", self)
        w.progress.connect(self._scan_progress)
        w.succeeded.connect(lambda _r: self._scan_done(w))
        w.failed.connect(lambda msg, tb: self._scan_failed(w, msg, tb))
        self.scan_worker = w
        self._last_people_seen = 0
        self.people_page.scanning = True
        self.people_page.reload()
        self.strip.reset()
        self._sync_state()
        self.show_page(PAGE_PEOPLE)
        self.strip.setVisible(True)
        w.start()

    def _download_models(self, quality: str, then) -> None:
        size = "about 280 MB" if quality == "accurate" else "about 160 MB"

        def make():
            return JobWorker(lambda _lib, report, cancel, _pause: self.backend.download_models(quality, report, cancel),
                             name="download", parent=self)

        dlg = JobDialog(
            self, "Download the face model", make,
            intro=(f"FaceSort needs its face recognition model before the first scan. It's a one-time download "
                   f"({size}) from the InsightFace project and is stored on this PC. After that, everything runs "
                   f"offline.<br><br><span style='color:{theme.FAINT}'>The InsightFace models are for "
                   "non-commercial, personal use.</span>"),
            start_text="Download", close_on_success=True)

        def finished(_r):
            ok = safe_call(lambda: self.backend.models_ready(quality), True)
            self.active_dialog = None
            if ok:
                QTimer.singleShot(0, then)
            else:
                show_error(self, "Download incomplete", "The model files still look incomplete. Please try again.")

        dlg.completed.connect(finished)
        dlg.rejected.connect(lambda: setattr(self, "active_dialog", None))
        self.active_dialog = dlg
        dlg.open()

    def _scan_progress(self, p) -> None:
        w = self.scan_worker
        if w is None or self.sender() is not w:
            return
        self.strip.show_progress(p, w.paused)
        # pick up new people while the scan runs, but not too often
        if p.people and p.people != self._last_people_seen:
            self._last_people_seen = p.people
            self.people_page.reload_if_stale(4.0)
            self.refresh_counts()

    def toggle_pause(self) -> None:
        w = self.scan_worker
        if w is None:
            return
        if w.paused:
            w.resume()
        else:
            w.pause()
        self.strip.set_paused(w.paused)
        if w.last_progress is not None:
            self.strip.show_progress(w.last_progress, w.paused)

    def cancel_scan(self, confirm: bool = True) -> None:
        w = self.scan_worker
        if w is None:
            return
        if confirm:
            r = QMessageBox.question(self, "Stop the scan?",
                                     "Stop scanning now? Photos scanned so far are kept. Start the scan again "
                                     "later and FaceSort continues where it stopped.",
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                     QMessageBox.StandardButton.No)
            if r != QMessageBox.StandardButton.Yes:
                return
        self.strip.title.setText("Stopping…")
        self.strip.pause.setEnabled(False)
        self.strip.cancel.setEnabled(False)
        w.cancel()

    def _scan_finish_common(self, w) -> None:
        w.wait(3000)
        if self.scan_worker is w:
            self.scan_worker = None
        self.people_page.scanning = False
        w.deleteLater()
        self.strip.setVisible(False)
        self._sync_state()
        if self.loader is not None:
            self.loader.invalidate_covers()
        if not self._closing:
            self.people_page.reload()
            self.review_page.reload()
            self.export_page.load()
            self.refresh_counts()

    def _scan_done(self, w) -> None:
        cancelled = w.cancelled
        self._scan_finish_common(w)
        self.scanFinished.emit(not cancelled)

    def _scan_failed(self, w, msg, tb) -> None:
        self._scan_finish_common(w)
        self.scanFinished.emit(False)
        if not self._closing:
            show_error(self, "The scan stopped", msg + "<br><br>Photos scanned so far are kept. "
                                                       "Start the scan again to continue.", tb)

    # ------------------------------------------------------------------ export / recluster
    def export_options(self) -> ExportOptions:
        return export_options_for(self.root) if self.root else ExportOptions()

    def start_export(self) -> Optional[JobDialog]:
        if self.lib is None or self.root is None:
            return None
        opts = self.export_options()
        if not opts.output_dir:
            d = QFileDialog.getExistingDirectory(self, "Choose where person folders go", self.root if os.path.isdir(self.root) else "")
            if not d:
                return None
            opts.output_dir = os.path.normpath(d)
            set_lib_setting(self.root, "output_dir", opts.output_dir)
            self.people_page.panel.refresh()
        root = self.root

        def make():
            return JobWorker(lambda lib, report, cancel, _pause: lib.export(opts, report, cancel),
                             self.backend, root, "export", self)

        def summary(result) -> str:
            result = result or {}
            folders = len(result)
            files = sum(result.values()) if result else 0
            how = {"hardlink": "hard links", "copy": "copies", "shortcut": "shortcuts"}.get(opts.mode, "files")
            return (f"Created <b>{fmt_int(folders)}</b> folders with <b>{fmt_int(files)}</b> {how} in<br>"
                    f"<span style='color:{theme.TEXT}'>{opts.output_dir}</span>")

        dlg = JobDialog(self, "Creating person folders", make, intro="Building one folder per person…",
                        summary=summary, open_target=opts.output_dir)
        dlg.finished.connect(lambda _r: setattr(self, "active_dialog", None))
        self.active_dialog = dlg
        dlg.open()
        dlg.start()
        return dlg

    def start_recluster(self, strictness: float) -> Optional[JobDialog]:
        if self.lib is None or self.scan_worker is not None:
            return None
        root = self.root
        set_lib_setting(root, "strictness", strictness)

        def make():
            return JobWorker(lambda lib, report, _c, _p: lib.recluster(strictness, report),
                             self.backend, root, "recluster", self)

        def done(_r):
            if self.loader is not None:
                self.loader.invalidate_covers()
            self.people_page.reload()
            self.review_page.reload()
            self.refresh_counts()

        dlg = JobDialog(self, "Re-grouping faces", make, intro="Grouping faces into people again. Names you "
                                                               "gave and faces you confirmed stay put.",
                        summary=lambda _r: f"Done. You now have {fmt_int(len(self.people_page.model.all))} people.",
                        cancellable=False)
        dlg.completed.connect(done)
        dlg.finished.connect(lambda _r: setattr(self, "active_dialog", None))
        self.active_dialog = dlg
        dlg.open()
        dlg.start()
        return dlg

    def delete_library(self, confirm: bool = True) -> bool:
        if self.lib is None or self.scan_worker is not None or self.find_page.busy:
            return False
        root = self.root
        if confirm:
            box = QMessageBox(QMessageBox.Icon.Warning, "Delete face data?",
                              f"Delete all faces, names and groups FaceSort stored for\n{root}?", parent=self)
            box.setInformativeText("Your photos and any person folders you already created stay untouched. "
                                   "This can't be undone.")
            delete = box.addButton("Delete face data", QMessageBox.ButtonRole.DestructiveRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.setDefaultButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() is not delete:
                return False
        lib = self.lib
        if self.loader is not None:
            self.loader.shutdown()
        try:
            delete_library_data(lib, root)
        except Exception as exc:
            import traceback
            show_error(self, "Couldn't delete the face data", friendly_error(exc), traceback.format_exc())
            return False
        finally:
            self._close_library()
        s = app_settings()
        if s.value("last_library") == root:
            s.remove("last_library")
        self.people_page.set_library(None, None, None)
        self.review_page.set_library(None, None, None)
        self.export_page.set_library(None, None)
        self.settings_page.set_library(None)
        self.find_page.set_library(None, None, None)
        self.setWindowTitle(APP_NAME + (" (demo)" if self.demo else ""))
        self.scan_page.set_recent(self._recent())
        self.scan_page.load_defaults(None)
        self.scan_page.src.setText(root)
        self.refresh_counts()
        self._sync_state()
        self.show_page(PAGE_SCAN)
        return True

    # ------------------------------------------------------------------ shutdown
    def closeEvent(self, e):
        if self.scan_worker is not None and not self._closing:
            r = QMessageBox.question(self, "A scan is running",
                                     "Stop the scan and quit? Photos scanned so far are kept, and the next "
                                     "scan continues where this one stopped.",
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                     QMessageBox.StandardButton.No)
            if r != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
        if self.dupes_page.busy and self.scan_worker is None and not self._closing:
            r = QMessageBox.question(self, "Duplicates are being checked",
                                     "Stop and quit? Nothing is lost: photos already moved stay listed in the "
                                     "action log and can be put back.",
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                     QMessageBox.StandardButton.No)
            if r != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
        self.shutdown()
        super().closeEvent(e)

    def shutdown(self) -> None:
        if self._closing:
            return
        self._closing = True
        s = app_settings()
        s.setValue("window/geometry", self.saveGeometry())
        s.sync()
        stop_thread(self.scan_worker, 15000)
        self.find_page.shutdown()
        self.dupes_page.shutdown()
        if self.active_dialog is not None and self.active_dialog.worker is not None:
            stop_thread(self.active_dialog.worker, 5000)
        self.scan_page.shutdown()
        self._close_library()
