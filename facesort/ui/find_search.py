"""Find a person, step 2: the search running (fast pass over saved faces, then new photos on the GPU).

Live grid: the Library contract's Progress carries only counts (faces_found = sure,
people = possible). If a Progress object also has a `latest_matches` attribute (a
list of FindMatch, newest first; the fake library sets it), the grid streams them.
Otherwise the counts update live and the grid fills when the search finishes.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QProgressBar, QVBoxLayout, QWidget

from . import theme
from .find_common import AMBER, GREEN, GREEN_TEXT, MatchGrid, RoundImage, StepPills, hbox
from .widgets import button, fmt_eta, fmt_int, initials, label, svg_icon
from .workers import JobWorker

log = logging.getLogger("facesort.ui")

LIVE_MAX = 48


def _bar(colour: str) -> QProgressBar:
    b = QProgressBar()
    b.setRange(0, 1000)
    b.setValue(0)
    b.setTextVisible(False)
    b.setStyleSheet(f"QProgressBar::chunk {{ background: {colour}; border-radius: 4px; }}")
    return b


def fmt_secs(s: float) -> str:
    s = max(0.0, s)
    if s < 10:
        n = max(1, round(s))
        return f"{n} second{'s' if n != 1 else ''}"
    if s < 60:
        return f"{round(s)} seconds"
    m, sec = divmod(int(round(s)), 60)
    if m < 60:
        return f"{m} min {sec} s" if sec else f"{m} min"
    h, m = divmod(m, 60)
    return f"{h} h {m} min"


class SearchStep(QWidget):
    finished = Signal(object, bool)      # FindResult (or None), stopped early
    failed = Signal(str, str)
    busyChanged = Signal(bool)

    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.worker: Optional[JobWorker] = None
        self.streaming = False
        self._saved_total = 0
        self._t_start = 0.0
        self._t_saved = None
        self._saw_new = False
        self.name = ""
        v = QVBoxLayout(self)
        v.setContentsMargins(28, 24, 28, 20)
        v.setSpacing(18)
        self.pills = StepPills(1)
        v.addWidget(self.pills)

        head = QHBoxLayout()
        head.setSpacing(16)
        self.avatar = RoundImage(64)
        head.addWidget(self.avatar)
        tv = QVBoxLayout()
        tv.setSpacing(4)
        self.title = label("Searching", "h1big")
        self.sub = label("", "sub")
        tv.addWidget(self.title)
        tv.addWidget(self.sub)
        head.addLayout(tv, 1)
        self.pause_btn = button("Pause", icon="pause", tip="Pause the search (frees the GPU)")
        self.pause_btn.setMinimumHeight(40)
        self.pause_btn.clicked.connect(self.toggle_pause)
        self.stop_btn = button("Stop and review", tip="Stop searching and review what was found so far")
        self.stop_btn.setMinimumHeight(40)
        self.stop_btn.clicked.connect(self.stop)
        head.addWidget(self.pause_btn)
        head.addWidget(self.stop_btn)
        v.addLayout(head)

        cards = QGridLayout()
        cards.setHorizontalSpacing(14)
        c1, l1 = self._card()
        self.saved_state = label("", "muted")
        l1.addLayout(hbox(self._bold("Already-scanned photos"), self.saved_state, stretch_at=1))
        self.saved_bar = _bar(GREEN)
        l1.addWidget(self.saved_bar)
        self.saved_text = label("", "faint", wrap=True)
        l1.addWidget(self.saved_text)
        c2, l2 = self._card()
        self.new_state = label("", "muted")
        l2.addLayout(hbox(self._bold("New photos on the GPU"), self.new_state, stretch_at=1))
        self.new_bar = _bar(theme.ACCENT)
        l2.addWidget(self.new_bar)
        self.new_text = label("", "faint", wrap=True)
        l2.addWidget(self.new_text)
        c3 = QFrame()
        c3.setObjectName("statCard")
        l3 = QHBoxLayout(c3)
        l3.setContentsMargins(16, 16, 16, 16)
        l3.setSpacing(22)
        self.sure_n = label("0", "bignum")
        self.sure_n.setStyleSheet(f"color: {GREEN_TEXT};")
        self.maybe_n = label("0", "bignum")
        self.maybe_n.setStyleSheet(f"color: {AMBER};")
        for num, text in ((self.sure_n, "sure matches"), (self.maybe_n, "possible, to check")):
            b = QVBoxLayout()
            b.setSpacing(0)
            b.addWidget(num)
            b.addWidget(label(text, "faint"))
            l3.addLayout(b)
        l3.addStretch(1)
        for i, c in enumerate((c1, c2, c3)):
            cards.addWidget(c, 0, i)
            cards.setColumnStretch(i, 1)
        v.addLayout(cards)

        self.live_hint = label("Updating live · newest first", "faint")
        v.addLayout(hbox(label("Latest matches", "h2b"), self.live_hint, stretch_at=1))
        self.grid = MatchGrid("live", min_cell=120, gap=10)
        self.grid.setAccessibleName("Latest matches")
        self.grid.empty_text = "Matches show up here as FaceSort finds them."
        v.addWidget(self.grid, 1)
        self.see_all = button("See all matches so far →", "link",
                              tip="Stops the search and shows everything found so far")
        self.see_all.setStyleSheet("font-size: 14px;")
        self.see_all.clicked.connect(self.stop)
        v.addLayout(hbox(self.see_all, stretch_at=0))

    @staticmethod
    def _card():
        c = QFrame()
        c.setObjectName("statCard")
        lay = QVBoxLayout(c)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(8)
        return c, lay

    @staticmethod
    def _bold(text: str):
        lb = label(text)
        lb.setStyleSheet("font-weight: 600;")
        return lb

    # ------------------------------------------------------------------ run
    @property
    def running(self) -> bool:
        return self.worker is not None

    def start(self, ref, options, name: str, avatar: Optional[bytes], n_refs: int) -> None:
        if self.worker is not None:
            return
        self.name = name
        self.title.setText(f"Searching for {name}")
        self.sub.setText(f"Learned from {n_refs} reference photo{'s' if n_refs != 1 else ''} · searching "
                         f"{self.ctx.root}")
        self.avatar.set_image(avatar, initials(name))
        self.grid.set_loader(self.ctx.loader)
        self.grid.set_matches([])
        self.grid.empty_text = "Matches show up here as FaceSort finds them."
        self.streaming = False
        self.live_hint.setText("Updating live · newest first")
        self.sure_n.setText("0")
        self.maybe_n.setText("0")
        self.saved_bar.setValue(0)
        self.saved_state.setText("Starting…")
        self.saved_text.setText("Checking saved face fingerprints")
        self.new_bar.setValue(0)
        self.new_state.setText("")
        self.new_text.setText("Waits for the fast pass · new photos are also added to People"
                              if options.scan_new_photos else "Not searching photos that aren't scanned yet")
        self._t_start = time.monotonic()
        self._t_saved = None
        self._saw_new = False
        self.pause_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.see_all.setEnabled(True)
        self._set_paused_ui(False)

        def job(lib, report, cancel, pause):
            return lib.find_person(ref, options, report, cancel, pause)

        w = JobWorker(job, self.ctx.backend, self.ctx.root, "find", self)
        w.progress.connect(self._progress)
        w.succeeded.connect(lambda r, w=w: self._done(w, r))
        w.failed.connect(lambda msg, tb, w=w: self._failed(w, msg, tb))
        self.worker = w
        w.start()
        self.busyChanged.emit(True)

    def _progress(self, p) -> None:
        w = self.worker
        if w is None or self.sender() is not w:
            return
        if p.stage == "find_saved":
            self._saved_total = p.total
            frac = p.done / p.total if p.total else 0.0
            self.saved_bar.setValue(int(1000 * frac))
            self.saved_state.setText(f"{frac:.0%}")
            self.saved_text.setText(f"Checking {fmt_int(p.done)} of {fmt_int(p.total)} photos using saved face "
                                    "fingerprints" if p.total else "Checking saved face fingerprints")
        else:
            self._finish_saved()
        if p.stage == "find_new":
            self._saw_new = True
            self.new_bar.setRange(0, 1000) if p.total else self.new_bar.setRange(0, 0)
            if p.total:
                self.new_bar.setValue(int(1000 * min(1.0, p.done / p.total)))
                self.new_state.setText(f"{fmt_int(p.done)} of {fmt_int(p.total)}")
            if w.paused:
                self.new_text.setText("Paused · these are also added to People")
            elif not p.done and p.message:
                self.new_text.setText(p.message.rstrip("…") + "…")
            else:
                bits = []
                if p.rate:
                    bits.append(f"{p.rate:,.0f} photos/s")
                eta = fmt_eta(p.eta_seconds)
                if eta:
                    bits.append(eta)
                bits.append("these are also added to People")
                self.new_text.setText(" · ".join(bits))
        if p.stage == "done":
            self._finish_saved()
            self._finish_new()
        self.sure_n.setText(fmt_int(p.faces_found))
        self.maybe_n.setText(fmt_int(p.people))
        latest = getattr(p, "latest_matches", None)
        if latest is not None:
            self.streaming = True
            self.grid.set_matches(list(latest)[:LIVE_MAX])
        elif not self.streaming:
            self.live_hint.setText("Counts update live · faces appear when the search finishes")
            self.grid.empty_text = "The matching faces show up here when the search finishes."
            self.grid.viewport().update()

    def _finish_saved(self) -> None:
        if self._t_saved is not None:
            return
        self._t_saved = time.monotonic()
        self.saved_bar.setValue(1000)
        self.saved_state.setText("Done")
        self.saved_state.setStyleSheet(f"color: {GREEN_TEXT};")
        secs = fmt_secs(self._t_saved - self._t_start)
        self.saved_text.setText(f"{fmt_int(self._saved_total)} photos checked in {secs} using saved face "
                                "fingerprints")

    def _finish_new(self) -> None:
        if not self._saw_new:
            self.new_bar.setRange(0, 1000)
            self.new_bar.setValue(1000)
            self.new_state.setText("Done")
            self.new_text.setText("No new photos: everything was already scanned")

    def toggle_pause(self) -> None:
        w = self.worker
        if w is None:
            return
        if w.paused:
            w.resume()
        else:
            w.pause()
        self._set_paused_ui(w.paused)
        if w.last_progress is not None:
            self._progress_direct(w.last_progress)

    def _progress_direct(self, p) -> None:
        if p.stage == "find_new":
            if self.worker is not None and self.worker.paused:
                self.new_text.setText("Paused · these are also added to People")

    def _set_paused_ui(self, paused: bool) -> None:
        self.pause_btn.setText("Resume" if paused else "Pause")
        self.pause_btn.setAccessibleName("Resume search" if paused else "Pause search")
        self.pause_btn.setIcon(svg_icon("play" if paused else "pause", theme.TEXT_2, 16))

    def stop(self) -> None:
        """Stop and review: the engine returns what it found so far."""
        w = self.worker
        if w is None:
            return
        self.title.setText(f"Stopping… ({self.name})")
        self.pause_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.see_all.setEnabled(False)
        w.cancel()

    def _end(self, w) -> None:
        w.wait(3000)
        w.deleteLater()
        if self.worker is w:
            self.worker = None
        self.busyChanged.emit(False)

    def _done(self, w, result) -> None:
        stopped = w.cancelled
        self._end(w)
        self._finish_saved()
        if result is not None:
            if not self.streaming:
                self.grid.set_matches(list(result.matches)[:LIVE_MAX])
            self.sure_n.setText(fmt_int(len(result.sure)))
            self.maybe_n.setText(fmt_int(len(result.possible)))
        self.finished.emit(result, stopped)

    def _failed(self, w, msg, tb) -> None:
        self._end(w)
        self.failed.emit(msg, tb)

    def shutdown(self) -> None:
        if self.worker is not None:
            self.worker.cancel()
            self.worker.wait(10000)
