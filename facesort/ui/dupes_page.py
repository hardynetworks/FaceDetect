"""Duplicates: find exact copies, near duplicates and similar shots in any folder.

Three views in a stack (dupes_setup.SetupView, dupes_setup.ScanView,
dupes_results.ResultsView). This page owns the jobs. Every slow
DuplicateFinder call (scan, regroup, act, undo, download_model) runs in a
JobWorker whose job builds its OWN DuplicateFinder in the worker thread;
thumbnails come from a DupThumbLoader whose threads do the same.

The finder class is the real facesort.duplicates.DuplicateFinder, or
fake_duplicates.FakeDuplicateFinder in demo mode (see app.choose_dupes_backend).
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from typing import Optional

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QFileDialog, QMessageBox, QStackedWidget, QVBoxLayout, QWidget

from ..duplicates import DupAction, DupOptions, DupResult
from . import theme, widgets
from .dupes_common import MODEL_TEXT, STYLE, DupThumbLoader, fmt_bytes, plural
from .dupes_results import ResultsView, without_paths
from .dupes_setup import ScanView, SetupView
from .widgets import JobDialog, app_settings, safe_call
from .workers import JobWorker

log = logging.getLogger("facesort.ui")

VIEW_SETUP, VIEW_SCAN, VIEW_RESULTS = range(3)


class DupesPage(QWidget):
    busyChanged = Signal(bool)          # a duplicate check / removal / download is running

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.setStyleSheet(STYLE)
        self.finder_cls = None
        self.library_root: Optional[str] = None
        self.root: Optional[str] = None           # folder of the current results
        self.loader: Optional[DupThumbLoader] = None
        self.base: Optional[DupResult] = None     # what the scan returned (regroup starts from this)
        self.gone: set[str] = set()               # photos recycled/moved since the scan
        self.scan_worker: Optional[JobWorker] = None
        self.regroup_worker: Optional[JobWorker] = None
        self.act_worker: Optional[JobWorker] = None
        self.undo_worker: Optional[JobWorker] = None
        self.active_dialog: Optional[JobDialog] = None
        self.blocked_reason = ""
        self.last_action: Optional[DupAction] = None
        self.last_log_path: Optional[str] = None
        self._undo_snapshot = None
        self._regroup_pending: Optional[tuple] = None
        self.regroups = 0                          # finished regroup calls (tests)

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.strip_host = QVBoxLayout()           # the face-scan strip appears here while a scan runs
        self.strip_host.setContentsMargins(24, 0, 24, 0)
        v.addLayout(self.strip_host)
        self.stack = QStackedWidget()
        v.addWidget(self.stack, 1)
        self.setup = SetupView()
        self.scan = ScanView()
        self.results = ResultsView()
        for w in (self.setup, self.scan, self.results):
            self.stack.addWidget(w)

        self.setup.startRequested.connect(self.start_scan)
        self.setup.back.clicked.connect(lambda: self.stack.setCurrentIndex(VIEW_RESULTS))
        self.scan.pauseToggled.connect(self.toggle_pause)
        self.scan.cancelClicked.connect(self.cancel_scan)
        self.results.newCheckRequested.connect(self.new_check)
        self.results.regroupRequested.connect(self.request_regroup)
        self.results.actRequested.connect(self.start_act)
        self.results.actCancelRequested.connect(self._cancel_act)
        self.results.moveFolderRequested.connect(self.choose_move_folder)
        self.results.toast.undoClicked.connect(self.undo_last)
        self.results.set_move_to(app_settings().value("dupes/move_to", "") or "")

    # ------------------------------------------------------------------ wiring
    def set_finder(self, finder_cls) -> None:
        self.finder_cls = finder_cls
        self.setup.set_finder(finder_cls)

    def set_library_root(self, root: Optional[str]) -> None:
        self.library_root = root
        self.setup.set_default_folder(root)

    def set_blocked(self, reason: str) -> None:
        """Another GPU job (face scan / find a person) is running."""
        self.blocked_reason = reason
        self.setup.set_blocked(reason)
        self.results.set_blocked(reason)

    def on_show(self) -> None:
        self.setup.refresh_model_state()
        if self.stack.currentIndex() == VIEW_SETUP and not self.setup.folder.text().strip():
            self.setup.set_default_folder(self.library_root)

    def view(self) -> int:
        return self.stack.currentIndex()

    @property
    def busy(self) -> bool:
        return any(w is not None for w in (self.scan_worker, self.act_worker, self.undo_worker)) or \
            self.active_dialog is not None

    def _busy_changed(self) -> None:
        self.busyChanged.emit(self.busy)

    def new_check(self) -> None:
        if self.busy:
            return
        self.setup.back.setVisible(self.base is not None)
        self.stack.setCurrentIndex(VIEW_SETUP)

    # ------------------------------------------------------------------ scan
    def _model_ready(self) -> bool:
        return bool(safe_call(self.finder_cls.model_ready, False, "dupes model_ready"))

    def start_scan(self, root: str, options: DupOptions) -> bool:
        if self.finder_cls is None or self.busy or self.blocked_reason:
            return False
        if options.level == "similar" and not self._model_ready():
            self._download_model(lambda: self.start_scan(root, options))
            return False
        options.skip_dirs = list(options.skip_dirs) + self._skip_dirs(root)
        finder_cls = self.finder_cls

        def job(_lib, report, cancel, pause):
            return finder_cls(root).scan(options, report, cancel, pause)

        w = JobWorker(job, name="dupes-scan", parent=self)
        w.progress.connect(self._scan_progress)
        w.succeeded.connect(lambda res, w=w: self._scan_done(w, res, root))
        w.failed.connect(lambda msg, tb, w=w: self._scan_failed(w, msg, tb))
        self.scan_worker = w
        self.scan.reset(root, options)
        self.stack.setCurrentIndex(VIEW_SCAN)
        w.start()
        self._busy_changed()
        return True

    def _skip_dirs(self, root: str) -> list[str]:
        """Don't count FaceSort's own person folders or the duplicates review folder as copies."""
        out = []
        cands = [self.results.move_to]
        if self.library_root:
            cands.append(widgets.lib_setting(self.library_root, "output_dir", "") or "")
        rn = os.path.normcase(os.path.abspath(root))
        for d in cands:
            if d and os.path.normcase(os.path.abspath(d)).startswith(rn + os.sep):
                out.append(d)
        return out

    def _download_model(self, then) -> None:
        finder_cls = self.finder_cls

        def make():
            return JobWorker(lambda _lib, report, cancel, _pause: finder_cls.download_model(report, cancel),
                             name="dupes-download", parent=self)

        dlg = JobDialog(
            self, "Download the image model", make,
            intro=("<b>Similar shots</b> compares what's in the pictures with a small image model that runs on "
                   f"your GPU. It's a one-time download ({MODEL_TEXT}) and is stored on this PC. After that, "
                   "everything runs offline.<br><br>"
                   f"<span style='color:{theme.FAINT}'>Exact copies and Near duplicates don't need it.</span>"),
            start_text="Download", close_on_success=True)

        def finished(_r):
            self.active_dialog = None
            self.setup.refresh_model_state()
            self._busy_changed()
            if self._model_ready():
                QTimer.singleShot(0, then)
            else:
                widgets.show_error(self, "Download incomplete",
                                   "The image model still looks incomplete. Please try again.")

        def closed(_r):
            if self.active_dialog is dlg:
                self.active_dialog = None
                self._busy_changed()

        dlg.completed.connect(finished)
        dlg.finished.connect(closed)
        self.active_dialog = dlg
        self._busy_changed()
        dlg.open()

    def _scan_progress(self, p) -> None:
        w = self.scan_worker
        if w is None or self.sender() is not w:
            return
        self.scan.show_progress(p, w.paused)

    def toggle_pause(self) -> None:
        w = self.scan_worker
        if w is None:
            return
        if w.paused:
            w.resume()
        else:
            w.pause()
        self.scan.set_paused(w.paused)
        if w.last_progress is not None:
            self.scan.show_progress(w.last_progress, w.paused)

    def cancel_scan(self) -> None:
        w = self.scan_worker
        if w is None:
            return
        self.scan.title.setText("Stopping…")
        self.scan.pause.setEnabled(False)
        self.scan.cancel.setEnabled(False)
        w.cancel()

    def _scan_end(self, w) -> None:
        w.wait(3000)
        w.deleteLater()
        if self.scan_worker is w:
            self.scan_worker = None
        self._busy_changed()

    def _scan_done(self, w, res: Optional[DupResult], root: str) -> None:
        self._scan_end(w)
        if res is None or (res.cancelled and not res.groups):
            self.stack.setCurrentIndex(VIEW_SETUP)
            return
        self.base = res
        self.gone = set()
        self.last_action = self.last_log_path = None
        self._undo_snapshot = None
        if self.root != root or self.loader is None:
            self._new_loader(root)
        self.root = root
        self.results.set_loader(self.loader)
        self.results.load(res, root)
        self.results.set_blocked(self.blocked_reason)
        self.stack.setCurrentIndex(VIEW_RESULTS)

    def _scan_failed(self, w, msg, tb) -> None:
        self._scan_end(w)
        self.stack.setCurrentIndex(VIEW_RESULTS if self.base is not None and self.results.result is not None
                                   else VIEW_SETUP)
        widgets.show_error(self, "The duplicate check stopped", msg, tb)

    def _new_loader(self, root: str) -> None:
        if self.loader is not None:
            self.results.set_loader(None)
            self.loader.shutdown()
            self.loader.deleteLater()
        self.loader = DupThumbLoader(self.finder_cls, root, parent=self)

    # ------------------------------------------------------------------ regroup
    def request_regroup(self, sensitivity: float, time_window) -> None:
        if self.base is None:
            return
        if self.regroup_worker is not None:
            self._regroup_pending = (sensitivity, time_window)
            return
        self._regroup_pending = None
        base, root, finder_cls, gone = self.base, self.root, self.finder_cls, set(self.gone)

        def job(_lib, _report, _cancel, _pause):
            return without_paths(finder_cls(root).regroup(base, sensitivity, time_window), gone)

        w = JobWorker(job, name="dupes-regroup", parent=self)
        w.succeeded.connect(lambda res, w=w: self._regrouped(w, res))
        w.failed.connect(lambda msg, tb, w=w: self._regroup_failed(w, msg, tb))
        self.regroup_worker = w
        self.results.set_regrouping(True)
        w.start()

    def _regroup_end(self, w) -> None:
        w.wait(2000)
        w.deleteLater()
        if self.regroup_worker is w:
            self.regroup_worker = None
        self.results.set_regrouping(False)

    def _regrouped(self, w, res) -> None:
        self._regroup_end(w)
        self.regroups += 1
        pending = self._regroup_pending
        if pending is not None:
            self.request_regroup(*pending)
            return
        if res is not None and self.act_worker is None:
            self.results.apply_regroup(res)

    def _regroup_failed(self, w, msg, tb) -> None:
        self._regroup_end(w)
        log.warning("regroup failed: %s\n%s", msg, tb)
        if self._regroup_pending is not None:
            self.request_regroup(*self._regroup_pending)
        else:
            self.results._refill(select_paths=set())
            widgets.show_error(self, "Couldn't update the groups", msg, tb)

    # ------------------------------------------------------------------ act / undo
    def choose_move_folder(self) -> Optional[str]:
        start = self.results.move_to or os.path.dirname((self.root or "").rstrip("/\\")) or os.path.expanduser("~")
        d = QFileDialog.getExistingDirectory(self, "Move the removed photos to which folder?", start)
        if d:
            d = os.path.normpath(d)
            app_settings().setValue("dupes/move_to", d)
        self.results.set_move_to(d or self.results.move_to)
        if not d and not self.results.move_to:
            self.results.recycle.setChecked(True)
        return d or None

    def start_act(self, action: DupAction) -> bool:
        if self.act_worker is not None or self.root is None or not action.paths or self.blocked_reason:
            return False
        root, finder_cls = self.root, self.finder_cls
        self._undo_snapshot = (self.results.result, dict(self.results.manual), set(self.gone))

        def job(_lib, report, cancel, _pause):
            f = finder_cls(root)
            res = f.act(action, report, cancel)
            return res, getattr(f, "last_log_path", None)

        w = JobWorker(job, name="dupes-act", parent=self)
        w.progress.connect(self.results.act_progress)
        w.succeeded.connect(lambda r, w=w: self._act_done(w, r, action))
        w.failed.connect(lambda msg, tb, w=w: self._act_failed(w, msg, tb))
        self.act_worker = w
        verb = "Sending photos to the Recycle Bin…" if action.mode == "recycle" else "Moving photos…"
        self.results.set_acting(True, verb)
        w.start()
        self._busy_changed()
        return True

    def _cancel_act(self) -> None:
        if self.act_worker is not None:
            self.results.act_cancel.setEnabled(False)
            self.results.act_text.setText("Stopping…")
            self.act_worker.cancel()

    def _act_end(self, w) -> None:
        w.wait(5000)
        w.deleteLater()
        if self.act_worker is w:
            self.act_worker = None
        self.results.set_acting(False)
        self._busy_changed()

    def _acted_paths(self, action: DupAction, res: dict) -> set[str]:
        if getattr(self.finder_cls, "IS_FAKE", False):
            done = int(res.get("done", 0) or 0)
            return set(action.paths[:done])
        return {p for p in action.paths if not os.path.exists(p)}

    def _act_done(self, w, r, action: DupAction) -> None:
        self._act_end(w)
        res, log_path = r if isinstance(r, tuple) else (r, None)
        res = res or {}
        gone = self._acted_paths(action, res)
        self.gone |= gone
        self.last_action = action
        self.last_log_path = log_path
        self.results.remove_paths(gone)
        n = len(gone)
        errors = int(res.get("errors", 0) or 0)
        freed = fmt_bytes(res.get("bytes", 0) or 0)
        if action.mode == "recycle":
            text = f"Moved {plural(n, 'photo')} to the Recycle Bin · {freed}"
        else:
            folder = os.path.basename(action.move_to.rstrip("/\\")) or action.move_to
            text = f"Moved {plural(n, 'photo')} to {folder}"
        if errors:
            text += f" · {plural(errors, 'photo')} couldn't be moved (see the log)"
        if w.cancelled:
            text += " · stopped early"
        self.results.toast.show_message(text, undo=n > 0)

    def _act_failed(self, w, msg, tb) -> None:
        self._act_end(w)
        widgets.show_error(self, "Removing the photos stopped", msg + "<br><br>Photos already moved are listed in "
                                                                       "the action log and can be put back.", tb)

    def undo_last(self) -> None:
        a = self.last_action
        if a is None:
            return
        if a.mode == "recycle":
            self._explain_recycle_undo()
            return
        if self.undo_worker is not None or not self.last_log_path:
            return
        log_path, finder_cls = self.last_log_path, self.finder_cls

        def job(_lib, _report, _cancel, _pause):
            return finder_cls.undo(log_path)

        w = JobWorker(job, name="dupes-undo", parent=self)
        w.succeeded.connect(lambda r, w=w: self._undo_done(w, r))
        w.failed.connect(lambda msg, tb, w=w: self._undo_failed(w, msg, tb))
        self.undo_worker = w
        self.results.toast.hide()
        self.results.set_acting(True, "Putting the photos back…")
        self.results.act_cancel.setEnabled(False)
        w.start()
        self._busy_changed()

    def _undo_end(self, w) -> None:
        w.wait(5000)
        w.deleteLater()
        if self.undo_worker is w:
            self.undo_worker = None
        self.results.set_acting(False)
        self._busy_changed()

    def _undo_done(self, w, r) -> None:
        self._undo_end(w)
        r = r or {}
        n = int(r.get("restored", 0) or 0)
        if self._undo_snapshot is not None:
            result, manual, gone = self._undo_snapshot
            self.gone = gone
            self.results.restore(result, manual)
            s, tw = self.results.regroup_settings()
            if result is not None and (abs(result.options.sensitivity - s) > 1e-6 or
                                       result.options.time_window_s != tw):
                self.request_regroup(s, tw)
        self._undo_snapshot = None
        self.last_action = None
        self.last_log_path = None
        text = f"Put {plural(n, 'photo')} back where they were"
        if r.get("errors"):
            text += f" · {plural(int(r['errors']), 'photo')} couldn't be put back"
        self.results.toast.show_message(text, undo=False, seconds=8)

    def _undo_failed(self, w, msg, tb) -> None:
        self._undo_end(w)
        widgets.show_error(self, "Undo stopped", msg, tb)

    def _explain_recycle_undo(self) -> None:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle("FaceSort – Undo")
        box.setText("<b>Restore the photos from the Recycle Bin</b>")
        box.setInformativeText("The photos are in the Windows Recycle Bin, not deleted. Open the Recycle Bin, sort "
                               "by <i>Date Deleted</i>, select the photos and choose <i>Restore the selected "
                               "items</i>. They go back to their folders.")
        open_btn = None
        if sys.platform == "win32":
            open_btn = box.addButton("Open Recycle Bin", QMessageBox.ButtonRole.AcceptRole)
            box.setDefaultButton(open_btn)
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        if open_btn is not None and box.clickedButton() is open_btn:
            self.open_recycle_bin()

    @staticmethod
    def open_recycle_bin() -> bool:
        if sys.platform != "win32":
            return False
        try:
            subprocess.Popen(["explorer", "shell:RecycleBinFolder"])
            return True
        except OSError:
            log.exception("opening the Recycle Bin")
            return False

    # ------------------------------------------------------------------ shutdown
    def shutdown(self) -> None:
        self.results._regroup_timer.stop()
        for w in (self.scan_worker, self.regroup_worker, self.act_worker, self.undo_worker):
            if w is not None:
                w.cancel()
                w.wait(10000)
        if self.active_dialog is not None and self.active_dialog.worker is not None:
            self.active_dialog.worker.cancel()
            self.active_dialog.worker.wait(5000)
        self.setup.shutdown()
        if self.loader is not None:
            self.loader.shutdown()
