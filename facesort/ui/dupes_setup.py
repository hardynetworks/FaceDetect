"""Duplicates page, steps 1 and 2: choose what to check, then the scan progress."""
from __future__ import annotations

import os
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLineEdit,
                               QProgressBar, QRadioButton, QScrollArea, QSlider, QVBoxLayout, QWidget)

from ..duplicates import DupOptions
from . import theme
from .dupes_common import GREEN_TEXT, MODEL_TEXT, TIME_WINDOWS, sensitivity_word
from .widgets import Card, ChoiceCard, app_settings, button, field, fmt_eta, fmt_int, label, svg_pixmap
from .workers import ImageCounter

LEVELS = [
    ("exact", "<b>Exact copies</b>", "Identical files, byte for byte. The same photo saved twice, in backups, "
                                    "downloads or a second import. Fastest."),
    ("near", "<b>Near duplicates</b> · recommended", "The same photo re-saved, resized, rotated or lightly edited "
                                                    "(for example a WhatsApp or web copy). Includes exact copies."),
    ("similar", "<b>Similar shots</b>", "Bursts and retakes of the same moment: different photos that look "
                                       "alike. Uses the GPU. Includes the two levels before it."),
]


def _row(*widgets, stretch_at: Optional[int] = None, spacing: int = 8) -> QHBoxLayout:
    h = QHBoxLayout()
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(spacing)
    for i, w in enumerate(widgets):
        if w is None:
            h.addStretch(1)
        elif isinstance(w, QWidget):
            h.addWidget(w, 1 if i == stretch_at else 0)
        else:
            h.addLayout(w, 1 if i == stretch_at else 0)
    return h


def _wrap(layout) -> QWidget:
    w = QWidget()
    w.setLayout(layout)
    return w


class SetupView(QWidget):
    startRequested = Signal(str, object)      # folder, DupOptions

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.finder_cls = None
        self.blocked_reason = ""
        self._folder_edited = False
        self._counter: Optional[ImageCounter] = None
        self._count: Optional[int] = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll, 1)
        body = QWidget()
        body.setObjectName("content")
        scroll.setWidget(body)
        bv = QVBoxLayout(body)
        bv.setContentsMargins(32, 24, 32, 24)
        bv.setSpacing(20)

        head = QVBoxLayout()
        head.setSpacing(4)
        self.back = button("← Back to results", "link")
        self.back.setVisible(False)
        head.addWidget(self.back, 0, Qt.AlignmentFlag.AlignLeft)
        head.addWidget(label("Find duplicate photos", "h1big"))
        head.addWidget(label("Finds copies and look-alikes in any folder, so you can free up space. Nothing is "
                             "deleted: extras go to the Recycle Bin or a folder you choose, and you can undo it.",
                             "muted", wrap=True))
        bv.addLayout(head)

        # 1. Folder
        c1 = Card("1. Folder to check")
        self.folder = QLineEdit()
        self.folder.setPlaceholderText(r"e.g. D:\Photos")
        self.folder.setAccessibleName("Folder to check")
        self.browse = button("Browse…", tip="Choose the folder to check")
        self.browse.setAccessibleName("Browse for folder to check")
        self.browse.clicked.connect(self._browse)
        self.count_label = label("", "faint", wrap=True)
        c1.add(field("Folder to check", _wrap(_row(self.folder, self.browse, stretch_at=0)), self.count_label))
        self.subfolders = QCheckBox("Include subfolders")
        self.subfolders.setAccessibleName("Include subfolders")
        self.subfolders.setChecked(True)
        c1.add(self.subfolders)
        bv.addWidget(c1)

        # 2. Level
        c2 = Card("2. What counts as a duplicate")
        self.level_group = QButtonGroup(self)
        self.level_radios: dict[str, QRadioButton] = {}
        self.level_cards: dict[str, ChoiceCard] = {}
        cards = QHBoxLayout()
        cards.setSpacing(12)
        for key, title, desc in LEVELS:
            rb = QRadioButton()
            self.level_group.addButton(rb)
            self.level_radios[key] = rb
            card = ChoiceCard(rb, title, desc)
            self.level_cards[key] = card
            cards.addWidget(card, 1)
        self.model_label = label("", "faint", wrap=True)
        self.level_cards["similar"].layout().itemAt(1).layout().addWidget(self.model_label)
        for card in self.level_cards.values():
            card.layout().itemAt(1).layout().addStretch(1)
        self.level_radios["near"].setChecked(True)
        c2.add(cards)
        bv.addWidget(c2)

        # 3. How close
        c3 = Card("3. How close is a match")
        top = QHBoxLayout()
        sl = label("How close", "label")
        top.addWidget(sl)
        top.addStretch(1)
        self.sens_word = label("", "muted")
        self.sens_word.setStyleSheet(f"color: {theme.LINK}; font-weight: 600;")
        top.addWidget(self.sens_word)
        c3.add(top)
        self.sens = QSlider(Qt.Orientation.Horizontal)
        self.sens.setRange(0, 100)
        self.sens.setValue(50)
        self.sens.setAccessibleName("How close a match must be")
        self.sens.setAccessibleDescription("Left: only very close matches. Right: looser, more to check.")
        sl.setBuddy(self.sens)
        c3.add(self.sens)
        c3.add(_row(label("Only very close", "faint"), None, label("Looser, check more", "faint")))
        self.time_row = QWidget()
        tr = QHBoxLayout(self.time_row)
        tr.setContentsMargins(0, 6, 0, 0)
        tr.setSpacing(10)
        tl = label("Similar shots: only photos taken within")
        tl.setStyleSheet(f"color: {theme.TEXT_2};")
        self.window = QComboBox()
        self.window.setAccessibleName("Only group similar shots taken within")
        for text, secs in TIME_WINDOWS:
            self.window.addItem(text, secs)
        self.window.setCurrentIndex(1)
        self.window.setMinimumWidth(150)
        tl.setBuddy(self.window)
        tr.addWidget(tl)
        tr.addWidget(self.window)
        tr.addWidget(label("of each other (photo date, else file date)", "faint"))
        tr.addStretch(1)
        c3.add(self.time_row)
        self.close_hint = label("", "faint", wrap=True)
        c3.add(self.close_hint)
        bv.addWidget(c3)
        bv.addStretch(1)

        foot = QFrame()
        foot.setObjectName("footer")
        foot.setStyleSheet(f"#footer {{ background: {theme.BG}; border-top: 1px solid {theme.BORDER}; }}")
        fh = QHBoxLayout(foot)
        fh.setContentsMargins(32, 12, 32, 12)
        fh.setSpacing(10)
        self.footer_note = label("", "faint")
        fh.addWidget(self.footer_note, 1)
        self.start = button("Find duplicates", "primary", icon="search")
        self.start.setMinimumHeight(44)
        self.start.setMinimumWidth(170)
        self.start.setDefault(True)
        self.start.clicked.connect(self.request_start)
        fh.addWidget(self.start)
        outer.addWidget(foot)

        self._count_timer = QTimer(self)
        self._count_timer.setSingleShot(True)
        self._count_timer.setInterval(400)
        self._count_timer.timeout.connect(self._count_images)
        self.folder.textEdited.connect(lambda _t: setattr(self, "_folder_edited", True))
        self.folder.textChanged.connect(lambda _t: (self._count_timer.start(), self._sync()))
        self.folder.returnPressed.connect(self.request_start)
        self.subfolders.toggled.connect(lambda _c: self._count_timer.start())
        self.sens.valueChanged.connect(lambda _v: self._sync_words())
        for rb in self.level_radios.values():
            rb.toggled.connect(lambda _c: self._sync())
        self._load_settings()
        self._sync()

    # ---- state ----
    def set_finder(self, finder_cls) -> None:
        self.finder_cls = finder_cls
        self.refresh_model_state()

    def model_ready(self) -> bool:
        try:
            return bool(self.finder_cls is not None and self.finder_cls.model_ready())
        except Exception:
            return False

    def refresh_model_state(self) -> None:
        if self.model_ready():
            self.model_label.setText("Image model installed.")
            self.model_label.setStyleSheet(f"color: {GREEN_TEXT};")
        else:
            self.model_label.setText(f"First use downloads an image model ({MODEL_TEXT}), once.")
            self.model_label.setStyleSheet("")

    def set_default_folder(self, root: Optional[str]) -> None:
        """The current library root, unless the user typed or picked another folder."""
        if root and (not self._folder_edited or not self.folder.text().strip()):
            self.folder.setText(root)

    def set_blocked(self, reason: str) -> None:
        self.blocked_reason = reason
        self._sync()

    def level(self) -> str:
        return next((k for k, rb in self.level_radios.items() if rb.isChecked()), "near")

    def options(self) -> DupOptions:
        o = DupOptions()
        o.level = self.level()
        o.sensitivity = self.sens.value() / 100
        o.time_window_s = self.window.currentData() if o.level == "similar" else 120.0
        o.include_subfolders = self.subfolders.isChecked()
        o.device = app_settings().value("default_device", "auto") or "auto"
        return o

    def _is_demo(self) -> bool:
        return bool(getattr(self.finder_cls, "IS_FAKE", False))

    def _sync_words(self) -> None:
        v = self.sens.value() / 100
        self.sens_word.setText(sensitivity_word(v))
        lvl = self.level()
        if lvl == "exact":
            self.close_hint.setText("Exact copies are always byte-identical, so this setting doesn't change them.")
        elif v > 0.7:
            self.close_hint.setText("Looser settings find more, but check the groups: some may be different "
                                    "photos that only look alike.")
        else:
            self.close_hint.setText("You can change this after the check: the groups update without rescanning.")

    def _sync(self) -> None:
        lvl = self.level()
        self.time_row.setVisible(lvl == "similar")
        self.sens.setEnabled(lvl != "exact")
        self._sync_words()
        root = self.folder.text().strip()
        ok = bool(root) and (self._is_demo() or os.path.isdir(root)) and not self.blocked_reason
        self.start.setEnabled(ok)
        self.start.setToolTip(self.blocked_reason)
        if self.blocked_reason:
            self.footer_note.setText(self.blocked_reason)
        elif not root:
            self.footer_note.setText("Pick a folder to check.")
        elif not ok:
            self.footer_note.setText("That folder doesn't exist.")
        elif lvl == "similar" and not self.model_ready():
            self.footer_note.setText(f"The image model ({MODEL_TEXT}) is downloaded first, once.")
        else:
            self.footer_note.setText("Nothing is moved until you choose what to remove.")

    # ---- folder ----
    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose the folder to check",
                                             self.folder.text() or os.path.expanduser("~"))
        if d:
            self._folder_edited = True
            self.folder.setText(os.path.normpath(d))

    def _count_images(self) -> None:
        root = self.folder.text().strip()
        if self._counter is not None:
            self._counter.stop()
            self._counter = None
        self._count = None
        self.count_label.setProperty("role", "faint")
        theme.repolish(self.count_label)
        if not root:
            self.count_label.setText("Any folder works, also ones FaceSort hasn't scanned for faces.")
            return
        if self._is_demo():
            self.count_label.setText("18,240 images found (demo)" if self.subfolders.isChecked()
                                     else "3,040 images found (demo)")
            return
        if not os.path.isdir(root):
            self.count_label.setText("That folder doesn't exist.")
            self.count_label.setProperty("role", "danger")
            theme.repolish(self.count_label)
            return
        if not self.subfolders.isChecked():
            self.count_label.setText("Only the photos directly in this folder are checked.")
            return
        self.count_label.setText("Counting images…")
        c = ImageCounter(root, self)
        c.counted.connect(self._on_counted)
        c.finished.connect(lambda c=c: self._counter_finished(c))
        self._counter = c
        c.start()

    def _counter_finished(self, c) -> None:
        if self._counter is c:
            self._counter = None
        c.deleteLater()

    def _on_counted(self, n: int, done: bool) -> None:
        if self.sender() is not self._counter:
            return
        self._count = n
        self.count_label.setText(f"{fmt_int(n)} images found{'' if done else ' so far…'}")

    # ---- settings ----
    def _load_settings(self) -> None:
        s = app_settings()
        lvl = s.value("dupes/level", "near")
        self.level_radios.get(lvl, self.level_radios["near"]).setChecked(True)
        try:
            self.sens.setValue(int(round(float(s.value("dupes/sensitivity", 0.5)) * 100)))
        except (TypeError, ValueError):
            pass
        tw = s.value("dupes/time_window", "2 minutes")
        i = self.window.findText(str(tw))
        if i >= 0:
            self.window.setCurrentIndex(i)
        self.subfolders.setChecked(s.value("dupes/subfolders", True, bool))

    def save_settings(self) -> None:
        s = app_settings()
        s.setValue("dupes/level", self.level())
        s.setValue("dupes/sensitivity", self.sens.value() / 100)
        s.setValue("dupes/time_window", self.window.currentText())
        s.setValue("dupes/subfolders", self.subfolders.isChecked())

    def request_start(self) -> None:
        if not self.start.isEnabled():
            return
        root = self.folder.text().strip()
        if not self._is_demo():
            root = os.path.normpath(root)
        self.save_settings()
        self.startRequested.emit(root, self.options())

    def shutdown(self) -> None:
        self._count_timer.stop()
        if self._counter is not None:
            self._counter.stop()
            self._counter.wait(2000)


# --------------------------------------------------------------------------- scanning

STAGES = [("discover", "Find the photos"), ("hash", "Compare files and pictures"),
          ("embed", "Look at the pictures on the GPU"), ("group", "Group the look-alikes")]


class ScanView(QWidget):
    """Progress while a duplicate check runs."""

    pauseToggled = Signal()
    cancelClicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        v = QVBoxLayout(self)
        v.setContentsMargins(32, 24, 32, 24)
        v.setSpacing(20)
        head = QVBoxLayout()
        head.setSpacing(4)
        self.heading = label("Checking for duplicates", "h1big")
        self.where = label("", "muted", wrap=True)
        head.addWidget(self.heading)
        head.addWidget(self.where)
        v.addLayout(head)

        strip = QFrame()
        strip.setObjectName("strip")
        strip.setAccessibleName("Duplicate check progress")
        h = QHBoxLayout(strip)
        h.setContentsMargins(16, 14, 16, 14)
        h.setSpacing(20)
        left = QVBoxLayout()
        left.setSpacing(8)
        self.title = label("Starting…")
        self.title.setStyleSheet("font-weight: 600;")
        self.rate = label("", "muted")
        left.addLayout(_row(self.title, None, self.rate))
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.setAccessibleName("Duplicate check progress")
        left.addWidget(self.bar)
        h.addLayout(left, 1)
        box = QVBoxLayout()
        box.setSpacing(0)
        self.count = label("0", "stat")
        self.count_caption = label("photos checked", "muted")
        box.addWidget(self.count)
        box.addWidget(self.count_caption)
        h.addLayout(box)
        self.pause = button("Pause", icon="pause", tip="Pause the check (your GPU is freed while paused)")
        self.pause.clicked.connect(self.pauseToggled)
        self.cancel = button("Cancel", icon="stop", tip="Stop the check. Groups found so far are shown.")
        self.cancel.setAccessibleName("Cancel duplicate check")
        self.cancel.clicked.connect(self.cancelClicked)
        h.addWidget(self.pause)
        h.addWidget(self.cancel)
        v.addWidget(strip)

        steps = Card("What FaceSort is doing", spacing=10)
        self.stage_rows: dict[str, tuple] = {}
        for key, text in STAGES:
            icon = label()
            icon.setFixedSize(22, 22)
            icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
            t = label(text)
            extra = label("", "faint")
            row = QWidget()
            row.setLayout(_row(icon, t, extra, None, spacing=10))
            steps.add(row)
            self.stage_rows[key] = (row, icon, t, extra)
        steps.add(label("Results are cached: checking this folder again later only looks at new or changed "
                        "photos.", "faint", wrap=True))
        v.addWidget(steps)
        v.addStretch(1)
        self.level = "near"
        self.paused = False

    def reset(self, root: str, options: DupOptions) -> None:
        self.level = options.level
        name = {"exact": "exact copies", "near": "exact copies and near duplicates",
                "similar": "copies, near duplicates and similar shots"}[options.level]
        self.where.setText(f"Looking for {name} in {root}" + ("" if options.include_subfolders
                                                              else " (not its subfolders)"))
        self.title.setText("Starting…")
        self.rate.setText("")
        self.count.setText("0")
        self.bar.setRange(0, 0)
        self.set_paused(False)
        self.pause.setEnabled(True)
        self.cancel.setEnabled(True)
        self.stage_rows["embed"][0].setVisible(options.level == "similar")
        self._set_stage("discover")

    def set_paused(self, paused: bool) -> None:
        from .widgets import svg_icon
        self.paused = paused
        self.pause.setText("Resume" if paused else "Pause")
        self.pause.setAccessibleName("Resume duplicate check" if paused else "Pause duplicate check")
        self.pause.setIcon(svg_icon("play" if paused else "pause", theme.TEXT_2, 16))

    def _set_stage(self, stage: str, extra: str = "") -> None:
        order = [k for k, _ in STAGES if k != "embed" or self.level == "similar"]
        cur = order.index(stage) if stage in order else len(order)
        for i, key in enumerate(order):
            _row_w, icon, t, ex = self.stage_rows[key]
            if i < cur:
                icon.setPixmap(svg_pixmap("check", GREEN_TEXT, 16))
                icon.setStyleSheet("background: #1C3A2A; border-radius: 11px;")
                t.setStyleSheet(f"color: {theme.MUTED};")
                if key != "discover":
                    ex.setText("")
            elif i == cur:
                icon.setPixmap(svg_pixmap("play", "#A9CCFF", 12))
                icon.setStyleSheet(f"background: {theme.NAV_ACTIVE}; border-radius: 11px;")
                t.setStyleSheet("color: #FFFFFF; font-weight: 600;")
                ex.setText(extra)
            else:
                icon.clear()
                icon.setStyleSheet(f"border: 1px solid {theme.BORDER_STRONG}; border-radius: 11px;")
                t.setStyleSheet(f"color: {theme.FAINT};")
                ex.setText("")

    def show_progress(self, p, paused: bool = False) -> None:
        stage = p.stage
        if stage == "discover":
            n = p.total or p.done
            self.title.setText(f"Looking for photos… {fmt_int(n)} found" if n else "Looking for photos…")
            self.bar.setRange(0, 0)
            self.rate.setText("")
            self._set_stage("discover", f"{fmt_int(n)} found" if n else "")
            self.stage_rows["discover"][3].setText(f"{fmt_int(n)} found" if n else "")
            return
        if stage == "group":
            self.title.setText("Grouping look-alikes…")
            self.rate.setText("")
            if p.total:
                self.bar.setRange(0, 1000)
                self.bar.setValue(int(1000 * p.done / max(1, p.total)))
            self._set_stage("group")
            return
        if stage == "done":
            self.title.setText("Done")
            self.bar.setRange(0, 1000)
            self.bar.setValue(1000)
            self.rate.setText("")
            self._set_stage("done")
            return
        what = "Looking at the pictures on the GPU" if stage == "embed" else "Comparing photos"
        verb = "Paused at" if paused else what + "…"
        self.title.setText(f"{verb} {fmt_int(p.done)} of {fmt_int(p.total)}")
        self.bar.setRange(0, 1000)
        self.bar.setValue(int(1000 * p.done / max(1, p.total)) if p.total else 0)
        bits = []
        if p.rate and not paused:
            bits.append(f"{p.rate:,.0f} photos/s")
        eta = fmt_eta(p.eta_seconds) if not paused else ""
        if eta:
            bits.append(eta)
        self.rate.setText(" · ".join(bits))
        self.count.setText(fmt_int(p.done))
        self.count_caption.setText("photos looked at" if stage == "embed" else "photos checked")
        self._set_stage(stage if stage in ("hash", "embed") else "hash",
                        f"{fmt_int(p.done)} of {fmt_int(p.total)}" if p.total else "")
        if p.total:
            self.stage_rows["discover"][3].setText(f"{fmt_int(p.total)} found")
