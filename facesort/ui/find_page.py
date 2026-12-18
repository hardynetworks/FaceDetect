"""Find a person: give a few photos of someone, search the library, export one folder.

Three steps in a stack (find_refs, find_search, find_results). This page owns
the shared context the steps use (backend, GUI-thread Library, thumbnail
loader, root). Every slow Library call (analyze_reference_photos,
reference_from_person, find_person, refine_find, export_find +
save_find_as_person) runs in a JobWorker with its own Library;
build_reference (fast, in-memory) runs on the GUI thread, debounced.
"""
from __future__ import annotations

import logging
from typing import Optional

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QStackedWidget, QVBoxLayout, QWidget

from ..library import FindOptions, ScanOptions
from . import widgets
from .find_common import STYLE
from .find_refs import RefsStep
from .find_results import ResultsStep
from .find_search import SearchStep
from .widgets import app_settings, lib_setting, set_lib_setting

log = logging.getLogger("facesort.ui")

STEP_REFS, STEP_SEARCH, STEP_RESULTS = range(3)


class FindPage(QWidget):
    libraryEdited = Signal()             # the search scanned new photos / a person was saved: reload People
    busyChanged = Signal(bool)           # a search or export is running (the scan must wait)
    browseRootRequested = Signal(str)    # "Search in" Browse picked another photo folder

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.setStyleSheet(STYLE)
        self.backend = None
        self.lib = None
        self.loader = None
        self.root: Optional[str] = None
        self.scan_running = False
        self.last_person_id: Optional[int] = None
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        v.addWidget(self.stack)
        self.refs = RefsStep(self)
        self.search = SearchStep(self)
        self.results = ResultsStep(self)
        for w in (self.refs, self.search, self.results):
            w.setObjectName("page")
            self.stack.addWidget(w)
        self.refs.searchRequested.connect(self.start_search)
        self.refs.stepClicked.connect(self.go)
        self.refs.browseRootRequested.connect(self.browseRootRequested)
        self.search.finished.connect(self._search_finished)
        self.search.failed.connect(self._search_failed)
        self.search.busyChanged.connect(self._busy_changed)
        self.results.stepClicked.connect(self.go)
        self.results.findAnother.connect(self.find_another)
        self.results.exported.connect(self._exported)
        self.results.busyChanged.connect(self._busy_changed)
        self._sync_pills()

    # ------------------------------------------------------------------ wiring
    def set_backend(self, backend) -> None:
        self.backend = backend

    def set_library(self, lib, loader, root) -> None:
        if root != self.root:
            self.search.shutdown()
            self.results.shutdown()
            self.results.base = self.results.result = None
            self.stack.setCurrentIndex(STEP_REFS)
        self.lib, self.loader, self.root = lib, loader, root
        self.refs.library_changed()
        self._sync_pills()

    def set_scan_running(self, running: bool) -> None:
        self.scan_running = running
        self.refs._sync()

    def on_show(self) -> None:
        if self.step() == STEP_REFS and self.lib is not None:
            self.refs.refresh_counts()

    @property
    def busy(self) -> bool:
        return self.search.running or self.results.busy

    def _busy_changed(self, _b) -> None:
        self.refs._sync()
        self._sync_pills()
        self.busyChanged.emit(self.busy)

    # ------------------------------------------------------------------ steps
    def step(self) -> int:
        return self.stack.currentIndex()

    def go(self, step: int) -> None:
        if self.search.running and step != STEP_SEARCH:
            return
        if step == STEP_RESULTS and self.results.base is None:
            return
        self.stack.setCurrentIndex(step)
        self._sync_pills()

    def _sync_pills(self) -> None:
        has_result = self.results.base is not None
        busy = self.search.running or self.results.busy
        self.refs.pills.set_current(0, {2} if has_result and not busy else set())
        self.search.pills.set_current(1, set())
        self.results.pills.set_current(2, {0} if not busy else set())

    def start_search(self) -> bool:
        refs = self.refs
        if self.lib is None or self.busy or self.scan_running:
            return False
        name = refs.name()
        photos, chosen = refs.reference_inputs()
        if not name or not photos:
            return False
        try:
            ref = self.lib.build_reference(name, photos, chosen)
        except Exception as exc:
            from .workers import friendly_error
            import traceback
            widgets.show_error(self, "Can't search yet", friendly_error(exc), traceback.format_exc())
            return False
        strict = refs.strict.value() / 100
        set_lib_setting(self.root, "find_strictness", strict)
        so = ScanOptions()
        so.device = app_settings().value("default_device", "auto") or "auto"
        so.quality = lib_setting(self.root, "quality", "accurate") or "accurate"
        so.strictness = float(lib_setting(self.root, "strictness", 0.55) or 0.55)
        opts = FindOptions(strictness=strict, include_small_faces=refs.small_faces.isChecked(),
                           scan_new_photos=True, scan_options=so)
        self._search_args = dict(name=name, out_dir=refs.output_dir(), add=refs.add_people.isChecked(),
                                 strict=strict, avatar=refs.avatar_bytes())
        self.stack.setCurrentIndex(STEP_SEARCH)
        self.search.start(ref, opts, name, self._search_args["avatar"], len(photos))
        self._sync_pills()
        return True

    def _search_finished(self, result, stopped: bool) -> None:
        self.libraryEdited.emit()        # new photos were scanned into the library
        if result is None:
            self.stack.setCurrentIndex(STEP_REFS)
            self._sync_pills()
            return
        a = self._search_args
        self.results.load(result, a["name"], a["avatar"], a["out_dir"], a["add"], a["strict"], stopped)
        self.stack.setCurrentIndex(STEP_RESULTS)
        self._sync_pills()

    def _search_failed(self, msg, tb) -> None:
        self.stack.setCurrentIndex(STEP_REFS)
        self._sync_pills()
        widgets.show_error(self, "The search stopped", msg, tb)

    def _exported(self, _res, person_id) -> None:
        if person_id is not None:
            self.last_person_id = person_id
            self.libraryEdited.emit()

    def find_another(self) -> None:
        self.refs.reset()
        self.results.base = self.results.result = None
        self.stack.setCurrentIndex(STEP_REFS)
        self.refs.refresh_counts()
        self._sync_pills()

    def shutdown(self) -> None:
        self.search.shutdown()
        self.results.shutdown()
        self.refs.shutdown()
