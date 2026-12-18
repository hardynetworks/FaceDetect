"""Find a person, step 3: check the possible matches, then export one folder."""
from __future__ import annotations

import datetime
import logging
import os
from typing import Optional

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLineEdit,
                               QProgressBar, QRadioButton, QVBoxLayout, QWidget)

from ..library import FindExportOptions
from . import theme
from .find_common import AMBER, GREEN_TEXT, MatchGrid, RoundImage, StepPills, hbox
from . import widgets
from .widgets import button, fmt_int, initials, label, open_path, set_lib_setting
from .workers import JobWorker

log = logging.getLogger("facesort.ui")

REFINE_DELAY_MS = 600


def _fmt_duration(s: float) -> str:
    s = max(0, int(round(s)))
    if s < 60:
        return f"{s} s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m} min {s} s" if s else f"{m} min"
    h, m = divmod(m, 60)
    return f"{h} h {m} min"


class ResultsStep(QWidget):
    stepClicked = Signal(int)
    findAnother = Signal()
    exported = Signal(object, object)    # export result dict, person id (or None)
    busyChanged = Signal(bool)

    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.base = None                 # FindResult from find_person
        self.result = None               # latest (refined) FindResult
        self.name = ""
        self.add_to_people = False
        self.strictness: Optional[float] = None
        self.answers: dict[int, str] = {}        # face id -> "y" | "n"
        self.removed: set[int] = set()           # photo ids removed from the sure matches
        self.info: dict[int, object] = {}        # face id -> latest FindMatch seen
        self.possible_ids: list[int] = []        # possible grid order (answered ones stay put)
        self.sure_list: list = []
        self.refine_worker: Optional[JobWorker] = None
        self._refine_dirty = False
        self.refines = 0                          # finished refine_find calls (tests)
        self.export_worker: Optional[JobWorker] = None
        self.export_result = None

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        main = QWidget()
        main.setObjectName("content")
        mv = QVBoxLayout(main)
        mv.setContentsMargins(28, 24, 28, 20)
        mv.setSpacing(18)
        self.pills = StepPills(2)
        self.pills.stepClicked.connect(self.stepClicked)
        mv.addWidget(self.pills)
        tv = QVBoxLayout()
        tv.setSpacing(4)
        self.title = label("", "h1big")
        self.sub = label("", "sub", wrap=True)
        tv.addWidget(self.title)
        tv.addWidget(self.sub)
        mv.addLayout(tv)

        self.maybe_title = label("", "h2b")
        self.maybe_hint = label("Each answer also teaches FaceSort, so the rest get sorted better · keys: Y / N",
                                "faint")
        mv.addLayout(hbox(self.maybe_title, self.maybe_hint, stretch_at=1))
        self.maybe = MatchGrid("possible", min_cell=120, gap=10, max_rows=2)
        self.maybe.setAccessibleName("Possible matches. Y: it's them, N: not them")
        self.maybe.model_.state = lambda m: self.answers.get(m.face_id)
        self.maybe.answered.connect(self.answer)
        self.maybe.opened.connect(self._open_match)
        mv.addWidget(self.maybe)
        self.maybe_empty = label("No possible matches: FaceSort is sure about every photo it found.", "muted")
        mv.addWidget(self.maybe_empty)
        mv.addSpacing(4)
        self.sure_title = label("", "h2b")
        mv.addLayout(hbox(self.sure_title, label("Click a photo to remove it · double-click to open it", "faint"),
                          stretch_at=1))
        self.sure = MatchGrid("sure", min_cell=84, gap=8)
        self.sure.setAccessibleName("Sure matches. Space or click removes a photo, Enter opens it")
        self.sure.model_.state = lambda m: "removed" if m.photo_id in self.removed else None
        self.sure.toggled.connect(self.toggle_removed)
        self.sure.opened.connect(self._open_match)
        self.sure.empty_text = "No sure matches."
        mv.addWidget(self.sure, 1)
        outer.addWidget(main, 1)

        # ---- right panel ----
        aside = QFrame()
        aside.setObjectName("aside")
        aside.setFixedWidth(360)
        av = QVBoxLayout(aside)
        av.setContentsMargins(22, 22, 22, 22)
        av.setSpacing(16)
        self.avatar = RoundImage(60)
        nv = QVBoxLayout()
        nv.setSpacing(2)
        self.p_name = label("")
        self.p_name.setStyleSheet("font-size: 18px; font-weight: 700;")
        self.p_sub = label("", "muted")
        nv.addWidget(self.p_name)
        nv.addWidget(self.p_sub)
        top = QHBoxLayout()
        top.setSpacing(14)
        top.addWidget(self.avatar)
        top.addLayout(nv, 1)
        av.addLayout(top)

        counts = QFrame()
        counts.setObjectName("statCard")
        cg = QGridLayout(counts)
        cg.setContentsMargins(14, 14, 14, 14)
        cg.setHorizontalSpacing(8)
        cg.setVerticalSpacing(0)
        self.n_export = label("0", "midnum")
        self.n_export.setStyleSheet(f"color: {GREEN_TEXT};")
        self.n_left = label("0", "midnum")
        self.n_left.setStyleSheet(f"color: {AMBER};")
        self.n_no = label("0", "midnum")
        self.n_no.setStyleSheet(f"color: {theme.MUTED};")
        self.no_caption = label("not them", "tiny")
        for i, (num, cap) in enumerate(((self.n_export, label("will export", "tiny")),
                                        (self.n_left, label("unchecked", "tiny")), (self.n_no, self.no_caption))):
            num.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            cap.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            cg.addWidget(num, 0, i)
            cg.addWidget(cap, 1, i)
            cg.setColumnStretch(i, 1)
        av.addWidget(counts)

        fs = QVBoxLayout()
        fs.setSpacing(8)
        fs.addWidget(label("Unchecked possible matches", "label"))
        self.un_skip = QRadioButton("Leave them out")
        self.un_sub = QRadioButton('Put them in a "Check" subfolder')
        self.un_group = QButtonGroup(self)
        self.un_group.addButton(self.un_skip)
        self.un_group.addButton(self.un_sub)
        self.un_skip.setChecked(True)
        fs.addWidget(self.un_skip)
        fs.addWidget(self.un_sub)
        av.addLayout(fs)

        dv = QVBoxLayout()
        dv.setSpacing(6)
        dl = label("Export to", "label")
        dv.addWidget(dl)
        self.dest = QLineEdit()
        self.dest.setAccessibleName("Export to")
        dl.setBuddy(self.dest)
        self.browse = button("Browse")
        self.browse.clicked.connect(self._browse)
        dv.addLayout(hbox(self.dest, self.browse))
        av.addLayout(dv)

        cb = QVBoxLayout()
        cb.setSpacing(8)
        self.hardlinks = QCheckBox("Hard links (no extra disk space)")
        self.hardlinks.setChecked(True)
        self.hardlinks.setToolTip("Unchecked: real copies. Hard links fall back to copies on another drive.")
        self.by_year = QCheckBox("Sort into year subfolders")
        self.watch = QCheckBox("Keep watching for new photos of them")
        self.watch.setEnabled(False)
        self.watch.setToolTip("Coming soon")
        for w in (self.hardlinks, self.by_year, self.watch):
            w.setAccessibleName(w.text())
            cb.addWidget(w)
        av.addLayout(cb)
        av.addStretch(1)

        self.export_btn = button("Export", "primary")
        self.export_btn.setMinimumHeight(46)
        self.export_btn.setStyleSheet("font-size: 15px;")
        self.export_btn.clicked.connect(self.start_export)
        av.addWidget(self.export_btn)
        self.ex_box = QWidget()
        ev = QVBoxLayout(self.ex_box)
        ev.setContentsMargins(0, 0, 0, 0)
        ev.setSpacing(6)
        self.ex_bar = QProgressBar()
        self.ex_bar.setRange(0, 0)
        self.ex_bar.setAccessibleName("Export progress")
        self.ex_text = label("Starting…", "faint")
        self.ex_cancel = button("Cancel")
        self.ex_cancel.clicked.connect(self._cancel_export)
        ev.addWidget(self.ex_bar)
        ev.addLayout(hbox(self.ex_text, self.ex_cancel, stretch_at=1))
        self.ex_box.setVisible(False)
        av.addWidget(self.ex_box)
        self.success = QFrame()
        self.success.setObjectName("successCard")
        sv = QVBoxLayout(self.success)
        sv.setContentsMargins(14, 14, 14, 14)
        sv.setSpacing(10)
        self.success_text = label("", wrap=True)
        self.success_text.setTextFormat(Qt.TextFormat.RichText)
        sv.addWidget(self.success_text)
        self.open_btn = button("Open folder", "success", icon="open")
        self.open_btn.clicked.connect(self._open_folder)
        self.again_btn = button("Find someone else", "link")
        self.again_btn.setStyleSheet("padding: 0 12px;")
        self.again_btn.clicked.connect(self.findAnother)
        sv.addLayout(hbox(self.open_btn, self.again_btn, stretch_at=2))
        self.success.setVisible(False)
        av.addWidget(self.success)
        outer.addWidget(aside)

        self._refine_timer = QTimer(self)
        self._refine_timer.setSingleShot(True)
        self._refine_timer.setInterval(REFINE_DELAY_MS)
        self._refine_timer.timeout.connect(self.run_refine)

    # ------------------------------------------------------------------ data
    def load(self, result, name: str, avatar: Optional[bytes], out_dir: str, add_to_people: bool,
             strictness: Optional[float] = None, stopped: bool = False) -> None:
        self.base = self.result = result
        self.name = name
        self.add_to_people = add_to_people
        self.strictness = strictness
        self.answers.clear()
        self.removed.clear()
        self.info = {m.face_id: m for m in result.matches}
        self.possible_ids = [m.face_id for m in result.possible]
        self.sure_list = list(result.sure)
        self.export_result = None
        self.stopped = stopped
        self.avatar.set_image(avatar, initials(name))
        self.p_name.setText(name)
        self.dest.setText(out_dir)
        root = str(self.ctx.root or "").rstrip("/\\")
        self.watch.setText(f"Keep watching {os.path.basename(root) or root} for new photos")
        self.watch.setToolTip(f"Coming soon: watch {root} and add new photos of {name} to this folder")
        self.maybe.set_loader(self.ctx.loader)
        self.sure.set_loader(self.ctx.loader)
        self.success.setVisible(False)
        self.ex_box.setVisible(False)
        self.export_btn.setVisible(True)
        self._fill_grids()
        self._update_counts()

    def _fill_grids(self) -> None:
        self.maybe.set_matches([self.info[f] for f in self.possible_ids if f in self.info])
        self.maybe.setVisible(bool(self.possible_ids))
        self.maybe_empty.setVisible(not self.possible_ids)
        self.sure.set_matches(self.sure_list)

    def apply_result(self, new) -> None:
        """A refined result arrived: keep answered tiles where they are, move the rest."""
        self.result = new
        by_face = {m.face_id: m for m in new.matches}
        self.info.update(by_face)
        keep = [f for f in self.possible_ids
                if f in self.answers or (f in by_face and not by_face[f].sure)]
        shown = set(keep)
        keep += [m.face_id for m in new.possible if m.face_id not in shown]
        self.possible_ids = keep
        shown = set(keep)
        self.sure_list = [m for m in new.sure if m.face_id not in shown]
        self._fill_grids()
        self._update_counts()

    # ------------------------------------------------------------------ answers
    def answer(self, face_id: int, value: str) -> None:
        """Him / Not him for a possible match. Clicking the same answer again clears it."""
        if self.answers.get(face_id) == value:
            del self.answers[face_id]
        else:
            self.answers[face_id] = value
            self._advance(face_id)
        self.maybe.model_.refresh()
        self._update_counts()
        self._refine_timer.start()

    def _advance(self, face_id: int) -> None:
        ids = [m.face_id for m in self.maybe.matches()]
        if face_id not in ids:
            return
        i = ids.index(face_id)
        for j in list(range(i + 1, len(ids))) + list(range(0, i)):
            if ids[j] not in self.answers:
                self.maybe.setCurrentIndex(self.maybe.model_.index(j))
                self.maybe.scrollTo(self.maybe.model_.index(j))
                return

    def confirmed(self) -> list[int]:
        return [f for f, v in self.answers.items() if v == "y"]

    def rejected(self) -> list[int]:
        return [f for f, v in self.answers.items() if v == "n"]

    def run_refine(self) -> None:
        if self.base is None or self.ctx.lib is None:
            return
        if self.refine_worker is not None:
            self._refine_dirty = True
            return
        self._refine_dirty = False
        base, conf, rej, strict = self.base, self.confirmed(), self.rejected(), self.strictness
        snapshot = dict(self.answers)

        def job(lib, _r, _c, _p):
            return lib.refine_find(base, conf, rej, strict)

        w = JobWorker(job, self.ctx.backend, self.ctx.root, "refine", self)
        w.succeeded.connect(lambda res, w=w: self._refined(w, res, snapshot))
        w.failed.connect(lambda msg, tb, w=w: self._refine_failed(w, msg, tb))
        self.refine_worker = w
        w.start()

    def _refine_end(self, w) -> None:
        w.wait(2000)
        w.deleteLater()
        if self.refine_worker is w:
            self.refine_worker = None

    def _refined(self, w, res, snapshot) -> None:
        self._refine_end(w)
        self.refines += 1
        if res is not None and self.base is not None:
            self.apply_result(res)
        if self._refine_dirty or snapshot != self.answers:
            self._refine_dirty = False
            self._refine_timer.start()

    def _refine_failed(self, w, msg, tb) -> None:
        self._refine_end(w)
        log.warning("refine_find failed: %s\n%s", msg, tb)

    # ------------------------------------------------------------------ sure grid
    def toggle_removed(self, photo_id: int) -> None:
        if photo_id in self.removed:
            self.removed.discard(photo_id)
        else:
            self.removed.add(photo_id)
        self.sure.model_.refresh()
        self._update_counts()

    def _open_match(self, m) -> None:
        if m is not None and m.path:
            open_path(m.path)

    # ------------------------------------------------------------------ counts
    def export_matches(self) -> list:
        out = [m for m in self.sure_list if m.photo_id not in self.removed]
        out += [self.info[f] for f in self.possible_ids if self.answers.get(f) == "y" and f in self.info]
        return out

    def counts(self) -> dict[str, int]:
        exp = len(self.export_matches())
        left = sum(1 for f in self.possible_ids if f not in self.answers)
        no = sum(1 for v in self.answers.values() if v == "n")
        total = len(self.sure_list) + len(self.possible_ids) - no
        return {"export": exp, "left": left, "no": no, "total": total}

    def _update_counts(self) -> None:
        if self.base is None:
            return
        c = self.counts()
        self.title.setText(f"{self.name}: {fmt_int(c['total'])} photo{'s' if c['total'] != 1 else ''} found")
        dur = _fmt_duration(self.base.seconds)
        how = "Stopped early after searching" if getattr(self, "stopped", False) else "Searched"
        tail = ("Check the possible matches, then export." if self.possible_ids else "Export when you're ready.")
        self.sub.setText(f"{how} {fmt_int(self.base.searched_photos)} photos in {dur}. {tail}")
        self.maybe_title.setText(f"Possible matches: check these ({fmt_int(c['left'])} left)"
                                 if self.possible_ids else "Possible matches")
        self.maybe_hint.setVisible(bool(self.possible_ids))
        self.sure_title.setText(f"Sure matches ({fmt_int(len(self.sure_list))})")
        self.n_export.setText(fmt_int(c["export"]))
        self.n_left.setText(fmt_int(c["left"]))
        self.n_no.setText(fmt_int(c["no"]))
        years = sorted({datetime.datetime.fromtimestamp(m.taken).year for m in self.export_matches()
                        if m.taken})
        span = f" · {years[0]} to {years[-1]}" if len(years) > 1 else (f" · {years[0]}" if years else "")
        self.p_sub.setText(f"{fmt_int(c['export'])} photo{'s' if c['export'] != 1 else ''}{span}")
        if self.export_worker is None and self.export_result is None:
            self.export_btn.setText(f"Export {fmt_int(c['export'])} photo{'s' if c['export'] != 1 else ''}")
            self.export_btn.setEnabled(c["export"] > 0 or (c["left"] > 0 and self.un_sub.isChecked()))

    # ------------------------------------------------------------------ export
    def _browse(self) -> None:
        cur = self.dest.text().strip()
        start = cur if os.path.isdir(cur) else os.path.dirname(cur)
        d = QFileDialog.getExistingDirectory(self, f"Where should the {self.name} folder go?", start)
        if d:
            self.dest.setText(os.path.normpath(d))

    def export_options(self) -> FindExportOptions:
        return FindExportOptions(output_dir=self.dest.text().strip(),
                                 mode="hardlink" if self.hardlinks.isChecked() else "copy",
                                 by_year=self.by_year.isChecked(),
                                 unchecked="subfolder" if self.un_sub.isChecked() else "skip")

    def start_export(self) -> bool:
        if self.result is None or self.export_worker is not None:
            return False
        opts = self.export_options()
        if not opts.output_dir:
            self._browse()
            opts = self.export_options()
            if not opts.output_dir:
                return False
        result, conf, rej = self.result, self.confirmed(), self.rejected()
        removed = sorted(self.removed)
        name, save = self.name, self.add_to_people

        def job(lib, report, cancel, _pause):
            res = lib.export_find(result, opts, conf, rej, removed, report, cancel)
            pid = None
            if save and not cancel.cancelled:
                pid = lib.save_find_as_person(result, name, conf, rej)
            return res, pid

        w = JobWorker(job, self.ctx.backend, self.ctx.root, "find-export", self)
        w.progress.connect(self._export_progress)
        w.succeeded.connect(lambda r, w=w: self._export_done(w, r, opts))
        w.failed.connect(lambda msg, tb, w=w: self._export_failed(w, msg, tb))
        self.export_worker = w
        self.export_btn.setVisible(False)
        self.ex_box.setVisible(True)
        self.ex_bar.setRange(0, 0)
        self.ex_text.setText("Starting…")
        self.ex_cancel.setEnabled(True)
        for wd in (self.maybe, self.sure, self.dest, self.browse, self.hardlinks, self.by_year,
                   self.un_skip, self.un_sub):
            wd.setEnabled(False)
        w.start()
        self.busyChanged.emit(True)
        return True

    def _export_progress(self, p) -> None:
        if p.total:
            self.ex_bar.setRange(0, 1000)
            self.ex_bar.setValue(int(1000 * min(1.0, p.done / max(1, p.total))))
            self.ex_text.setText(f"{fmt_int(p.done)} of {fmt_int(p.total)} photos")
        elif p.message:
            self.ex_text.setText(p.message)

    def _cancel_export(self) -> None:
        if self.export_worker is not None:
            self.ex_cancel.setEnabled(False)
            self.ex_text.setText("Stopping…")
            self.export_worker.cancel()

    def _export_end(self, w) -> None:
        w.wait(3000)
        w.deleteLater()
        if self.export_worker is w:
            self.export_worker = None
        for wd in (self.maybe, self.sure, self.dest, self.browse, self.hardlinks, self.by_year,
                   self.un_skip, self.un_sub):
            wd.setEnabled(True)
        self.ex_box.setVisible(False)
        self.busyChanged.emit(False)

    def _export_done(self, w, r, opts) -> None:
        cancelled = w.cancelled
        self._export_end(w)
        res, pid = r if isinstance(r, tuple) else (r, None)
        res = res or {}
        if self.ctx.root:
            set_lib_setting(self.ctx.root, "find_output_parent", os.path.dirname(opts.output_dir.rstrip("/\\")))
        if cancelled:
            self.export_btn.setVisible(True)
            self._update_counts()
            return
        self.export_result = res
        self.out_dir = opts.output_dir
        n = int(res.get("exported", 0) or 0)
        folder = os.path.basename(opts.output_dir.rstrip("/\\")) or opts.output_dir
        extra = ""
        if res.get("check"):
            extra += f" {fmt_int(res['check'])} more are in Check, for you to look at."
        if res.get("errors"):
            extra += f" {fmt_int(res['errors'])} couldn't be exported (see the log)."
        self.success_text.setText(f"<b>{fmt_int(n)} photo{'s are' if n != 1 else ' is'} in the "
                                  f"{folder} folder.</b> Your originals were not moved.{extra}")
        self.success.setVisible(True)
        self.export_btn.setVisible(False)
        self.exported.emit(res, pid)

    def _export_failed(self, w, msg, tb) -> None:
        self._export_end(w)
        self.export_btn.setVisible(True)
        self._update_counts()
        widgets.show_error(self, "The export stopped", msg, tb)

    def _open_folder(self) -> None:
        d = getattr(self, "out_dir", "") or self.dest.text().strip()
        if d:
            open_path(d)

    @property
    def busy(self) -> bool:
        return self.export_worker is not None

    def shutdown(self) -> None:
        self._refine_timer.stop()
        for w in (self.refine_worker, self.export_worker):
            if w is not None:
                w.cancel()
                w.wait(5000)
