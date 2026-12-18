"""Start / New scan screen."""
from __future__ import annotations

import os
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFileDialog, QGridLayout, QHBoxLayout,
                               QLineEdit, QListWidget, QListWidgetItem, QRadioButton, QScrollArea, QSlider,
                               QVBoxLayout, QWidget, QFrame)

from ..library import ScanOptions
from . import theme
from .widgets import (Card, ChoiceCard, app_settings, button, field, fmt_duration, fmt_int, label, lib_setting,
                      set_lib_setting, svg_icon)
from .workers import ImageCounter

MODES = [("hardlink", "Hard links (recommended, no extra disk space)"),
         ("copy", "Full copies"),
         ("shortcut", "Windows shortcuts")]

# Very rough photos/second, only for the "estimated time" line.
_RATE = {("cuda", "accurate"): 60, ("cuda", "fast"): 180, ("directml", "accurate"): 25,
         ("directml", "fast"): 75, ("cpu", "accurate"): 3, ("cpu", "fast"): 10}


def strictness_word(v: float) -> str:
    if v < 0.3:
        return "Loose"
    if v < 0.45:
        return "Relaxed"
    if v <= 0.65:
        return "Balanced"
    if v <= 0.8:
        return "Strict"
    return "Very strict"


class ResponsiveGrid(QWidget):
    """Lays its cards out in 1, 2 or 4 columns depending on width."""

    def __init__(self, min_col: int = 380, parent=None):
        super().__init__(parent)
        self.min_col = min_col
        self.items: list[QWidget] = []
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(16)
        self._cols = 0

    def add(self, w: QWidget) -> None:
        self.items.append(w)
        self._relayout(force=True)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._relayout()

    def _relayout(self, force: bool = False) -> None:
        w = max(1, self.width())
        cols = 4 if w >= self.min_col * 4 + 48 else (2 if w >= self.min_col * 2 + 16 else 1)
        if cols == self._cols and not force:
            return
        self._cols = cols
        for it in self.items:
            self.grid.removeWidget(it)
        for i, it in enumerate(self.items):
            self.grid.addWidget(it, i // cols, i % cols)
        for c in range(4):
            self.grid.setColumnStretch(c, 1 if c < cols else 0)


class ScanPage(QWidget):
    startRequested = Signal(str, object, str)      # root, ScanOptions, output dir
    openRequested = Signal(str)                    # reopen a recent library
    backRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.backend = None
        self.devices: list = []
        self._counter: Optional[ImageCounter] = None
        self._count: Optional[int] = None
        self.has_library = False
        self.scan_running = False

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
        self.strip_host = QVBoxLayout()
        bv.addLayout(self.strip_host)

        head = QVBoxLayout()
        head.setSpacing(4)
        self.back = button("← Back to People", "link")
        self.back.clicked.connect(self.backRequested)
        head.addWidget(self.back, 0, Qt.AlignmentFlag.AlignLeft)
        head.addSpacing(4)
        head.addWidget(label("Scan a photo folder", "h1big"))
        head.addWidget(label("Everything runs on this PC. No photos or face data leave your machine.", "muted"))
        bv.addLayout(head)

        self.cards = ResponsiveGrid(min_col=330)
        bv.addWidget(self.cards)

        # 1. Folders
        c1 = Card("1. Folders")
        self.src = QLineEdit()
        self.src.setPlaceholderText(r"e.g. D:\Photos")
        self.src_browse = button("Browse…", tip="Choose the photo folder")
        self.src_browse.setAccessibleName("Browse for photo folder")
        self.src_browse.clicked.connect(self._browse_src)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.src, 1)
        row.addWidget(self.src_browse)
        rw = QWidget()
        rw.setLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        self.count_label = label("Choose the folder with your photos. Subfolders are included.", "faint", wrap=True)
        c1.add(field("Photo folder to scan (includes subfolders)", rw, self.count_label))
        self.src.setAccessibleName("Photo folder to scan")
        self.dst = QLineEdit()
        self.dst.setPlaceholderText(r"e.g. D:\Photos\Sorted")
        self.dst.setAccessibleName("Output folder for person folders")
        self.dst_browse = button("Browse…", tip="Choose where person folders go")
        self.dst_browse.setAccessibleName("Browse for output folder")
        self.dst_browse.clicked.connect(self._browse_dst)
        row2 = QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(8)
        row2.addWidget(self.dst, 1)
        row2.addWidget(self.dst_browse)
        rw2 = QWidget()
        rw2.setLayout(row2)
        c1.add(field("Output folder for person folders", rw2))
        c1.add(label("How to fill person folders", "label"))
        self.mode_group = QButtonGroup(self)
        self.mode_radios: dict[str, QRadioButton] = {}
        for key, text in MODES:
            rb = QRadioButton(text)
            rb.setAccessibleName(text)
            self.mode_group.addButton(rb)
            self.mode_radios[key] = rb
            c1.add(rb)
        self.mode_radios["hardlink"].setChecked(True)
        c1.lay.addStretch(1)
        self.cards.add(c1)

        # 2. Model + GPU
        c2 = Card("2. AI model and GPU")
        self.device = QComboBox()
        self.device.addItem("Detecting graphics cards…", "auto")
        self.device.setAccessibleName("Run on")
        c2.add(field("Run on", self.device))
        c2.add(label("Face model", "label"))
        self.model_group = QButtonGroup(self)
        self.q_accurate = QRadioButton()
        self.q_fast = QRadioButton()
        self.model_group.addButton(self.q_accurate)
        self.model_group.addButton(self.q_fast)
        self.q_accurate.setChecked(True)
        c2.add(ChoiceCard(self.q_accurate, "<b>Accurate</b> · RetinaFace detector + ArcFace",
                          "Best for old, blurry or side-on faces. About 60 photos/s on an RTX 4070."))
        c2.add(ChoiceCard(self.q_fast, "<b>Fast</b> · lightweight detector + smaller model",
                          "Roughly 3× faster, slightly more mix-ups."))
        self.models_label = label("", "faint", wrap=True)
        c2.add(self.models_label)
        c2.lay.addStretch(1)
        self.cards.add(c2)

        # 3. Matching
        c3 = Card("3. Matching")
        top = QHBoxLayout()
        sl = label("Match strictness", "label")
        top.addWidget(sl)
        top.addStretch(1)
        self.strict_word = label("Balanced")
        top.addWidget(self.strict_word)
        c3.add(top)
        self.strict = QSlider(Qt.Orientation.Horizontal)
        self.strict.setRange(0, 100)
        self.strict.setValue(55)
        self.strict.setPageStep(10)
        self.strict.setFixedHeight(24)
        self.strict.setAccessibleName("Match strictness")
        self.strict.setAccessibleDescription("Left: fewer, bigger groups. Right: more, purer groups.")
        sl.setBuddy(self.strict)
        c3.add(self.strict)
        ends = QHBoxLayout()
        ends.addWidget(label("Fewer, bigger groups", "faint"))
        ends.addStretch(1)
        ends.addWidget(label("More, purer groups", "faint"))
        c3.add(ends)
        c3.lay.addSpacing(4)
        self.opt_group = QCheckBox("Put group photos in every matching person's folder")
        self.opt_tiny = QCheckBox("Skip tiny background faces (under 60 px)")
        self.opt_dupes = QCheckBox("Ignore duplicate photos")
        self.opt_xmp = QCheckBox("Write names into photo tags (XMP sidecars)")
        for cb in (self.opt_group, self.opt_tiny, self.opt_dupes):
            cb.setChecked(True)
        for cb in (self.opt_group, self.opt_tiny, self.opt_dupes, self.opt_xmp):
            cb.setAccessibleName(cb.text())
            c3.add(cb)
        c3.lay.addStretch(1)
        self.cards.add(c3)

        # 4. What happens next
        c4 = Card("What happens next")
        for i, text in enumerate(("Find every face in every photo on your GPU.",
                                  "Turn each face into a fingerprint and group look-alikes.",
                                  "You name the biggest groups and fix any mix-ups.",
                                  "FaceSort builds one folder per person."), 1):
            row = QHBoxLayout()
            row.setSpacing(10)
            num = label(str(i))
            num.setFixedSize(22, 22)
            num.setAlignment(Qt.AlignmentFlag.AlignCenter)
            num.setStyleSheet(f"background: {theme.NAV_ACTIVE}; color: #A9CCFF; border-radius: 11px;"
                              "font-size: 12px; font-weight: 700;")
            row.addWidget(num, 0, Qt.AlignmentFlag.AlignTop)
            t = label(text, wrap=True)
            t.setStyleSheet(f"color: {theme.TEXT_2};")
            row.addWidget(t, 1)
            c4.add(row)
        self.estimate = label("", "faint", wrap=True)
        c4.add(self.estimate)
        c4.lay.addStretch(1)
        self.cards.add(c4)

        # Recent libraries
        self.recent_card = Card("Recent photo folders", spacing=8)
        self.recent_card.add(label("Open a folder you scanned before to keep naming and fixing groups.", "muted"))
        self.recent = QListWidget()
        self.recent.setObjectName("recentList")
        self.recent.setAccessibleName("Recent photo folders")
        self.recent.itemActivated.connect(lambda it: self.openRequested.emit(it.data(Qt.ItemDataRole.UserRole)))
        self.recent_card.add(self.recent)
        rr = QHBoxLayout()
        rr.addStretch(1)
        self.open_recent = button("Open", icon="folder")
        self.open_recent.setAccessibleName("Open selected recent folder")
        self.open_recent.clicked.connect(self._open_recent)
        rr.addWidget(self.open_recent)
        self.recent_card.add(rr)
        bv.addWidget(self.recent_card)
        bv.addStretch(1)

        # footer (always visible)
        foot = QFrame()
        foot.setObjectName("footer")
        foot.setStyleSheet(f"#footer {{ background: {theme.BG}; border-top: 1px solid {theme.BORDER}; }}")
        fh = QHBoxLayout(foot)
        fh.setContentsMargins(32, 12, 32, 12)
        fh.setSpacing(10)
        self.footer_note = label("", "faint")
        fh.addWidget(self.footer_note, 1)
        self.cancel = button("Cancel")
        self.cancel.clicked.connect(self.backRequested)
        self.start = button("Start scan", "primary", icon="play")
        self.start.setMinimumHeight(44)
        self.start.setMinimumWidth(140)
        self.start.setDefault(True)
        self.start.clicked.connect(self.request_start)
        fh.addWidget(self.cancel)
        fh.addWidget(self.start)
        outer.addWidget(foot)

        self._count_timer = QTimer(self)
        self._count_timer.setSingleShot(True)
        self._count_timer.setInterval(400)
        self._count_timer.timeout.connect(self._count_images)
        self.src.textChanged.connect(lambda _t: (self._count_timer.start(), self._sync()))
        self.src.returnPressed.connect(self.request_start)
        self.strict.valueChanged.connect(lambda v: (self.strict_word.setText(strictness_word(v / 100))))
        self.device.currentIndexChanged.connect(lambda _i: self._update_estimate())
        self.q_accurate.toggled.connect(lambda _c: (self._update_estimate(), self._update_models()))
        self._sync()

    # ---- setup ----
    def set_backend(self, backend) -> None:
        self.backend = backend
        self._update_models()

    def set_devices(self, devices) -> None:
        self.devices = list(devices or [])
        want = app_settings().value("default_device", "auto")
        self.device.blockSignals(True)
        self.device.clear()
        for d in self.devices:
            self.device.addItem(d.label + ("" if d.available else " (not available)"), d.key)
            if not d.available:
                item = self.device.model().item(self.device.count() - 1)
                item.setEnabled(False)
        if not self.devices:
            self.device.addItem("Automatic (best available)", "auto")
        i = self.device.findData(want)
        self.device.setCurrentIndex(i if i >= 0 else 0)
        self.device.blockSignals(False)
        self._update_estimate()

    def set_recent(self, roots) -> None:
        self.recent.clear()
        for r in roots[:8]:
            it = QListWidgetItem(svg_icon("folder", theme.MUTED, 16), r)
            it.setData(Qt.ItemDataRole.UserRole, r)
            it.setToolTip(f"Open {r}")
            self.recent.addItem(it)
        self.recent_card.setVisible(bool(roots))
        self.recent.setFixedHeight(min(5, max(1, len(roots))) * 38 + 6)
        if roots:
            self.recent.setCurrentRow(0)

    def load_defaults(self, root: Optional[str]) -> None:
        """Fill the form for a folder (last used values per library, else global defaults)."""
        s = app_settings()
        self.strict.setValue(int(float(s.value("default_strictness", 0.55)) * 100))
        if root:
            self.src.setText(root)
            self.dst.setText(lib_setting(root, "output_dir", "") or "")
            mode = lib_setting(root, "export_mode", "hardlink") or "hardlink"
            self.mode_radios.get(mode, self.mode_radios["hardlink"]).setChecked(True)
            q = lib_setting(root, "quality", "accurate")
            (self.q_fast if q == "fast" else self.q_accurate).setChecked(True)
            self.strict.setValue(int(float(lib_setting(root, "strictness", s.value("default_strictness", 0.55))) * 100))
            for cb, key, default in ((self.opt_group, "group_photos", True), (self.opt_tiny, "skip_tiny", True),
                                     (self.opt_dupes, "skip_dupes", True), (self.opt_xmp, "write_xmp", False)):
                cb.setChecked(lib_setting(root, key, default, bool))

    def set_state(self, has_library: bool, scan_running: bool) -> None:
        self.has_library = has_library
        self.scan_running = scan_running
        self.back.setVisible(has_library)
        self.cancel.setVisible(has_library)
        self._sync()

    # ---- helpers ----
    def _browse_src(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose the photo folder", self.src.text() or os.path.expanduser("~"))
        if d:
            self.src.setText(os.path.normpath(d))
            if not self.dst.text().strip():
                self.dst.setText(os.path.join(os.path.normpath(d) + "_Sorted"))

    def _browse_dst(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose where person folders go",
                                             self.dst.text() or self.src.text() or os.path.expanduser("~"))
        if d:
            self.dst.setText(os.path.normpath(d))

    def _open_recent(self) -> None:
        it = self.recent.currentItem()
        if it is not None:
            self.openRequested.emit(it.data(Qt.ItemDataRole.UserRole))

    def _is_demo(self) -> bool:
        return bool(getattr(self.backend, "IS_FAKE", False))

    def _count_images(self) -> None:
        root = self.src.text().strip()
        if self._counter is not None:
            self._counter.stop()        # its finished signal deletes it
            self._counter = None
        self._count = None
        if not root:
            self.count_label.setText("Choose the folder with your photos. Subfolders are included.")
            self._update_estimate()
            return
        if self._is_demo():
            self._count = self.backend.open(root).count_images()
            self.count_label.setText(f"{fmt_int(self._count)} images found · JPG, PNG, HEIC, RAW previews (demo)")
            self._update_estimate()
            return
        if not os.path.isdir(root):
            self.count_label.setText("That folder doesn't exist.")
            self.count_label.setProperty("role", "danger")
            theme.repolish(self.count_label)
            self._sync()
            return
        self.count_label.setProperty("role", "faint")
        theme.repolish(self.count_label)
        self.count_label.setText("Counting images…")
        c = ImageCounter(root, self)
        c.counted.connect(self._on_counted)
        c.finished.connect(lambda c=c: self._counter_finished(c))
        self._counter = c
        c.start()

    def _counter_finished(self, c: ImageCounter) -> None:
        if self._counter is c:
            self._counter = None
        c.deleteLater()

    def _on_counted(self, n: int, done: bool) -> None:
        if self.sender() is not self._counter:
            return
        self._count = n
        suffix = "" if done else " so far…"
        self.count_label.setText(f"{fmt_int(n)} images found{suffix} · JPG, PNG, HEIC, RAW previews")
        self._update_estimate()

    def _update_estimate(self) -> None:
        n = self._count
        dev = self.device.currentData() or "auto"
        if dev == "auto":
            dev = next((d.key for d in self.devices if d.available and d.key != "auto"), "cpu")
        q = "fast" if self.q_fast.isChecked() else "accurate"
        if not n:
            self.estimate.setText("You can pause and resume any time. Re-scanning later only looks at new photos.")
            return
        rate = _RATE.get((dev, q), 20)
        self.estimate.setText(f"Estimated time for {fmt_int(n)} photos: {fmt_duration(n / rate)}. "
                              "You can pause and resume any time.")

    def _update_models(self) -> None:
        if self.backend is None:
            return
        q = "fast" if self.q_fast.isChecked() else "accurate"
        try:
            ready = self.backend.models_ready(q)
        except Exception:
            ready = False
        size = "~280 MB" if q == "accurate" else "~160 MB"
        self.models_label.setText("Model files are installed." if ready else
                                  f"The model is downloaded once ({size}) when you start the scan.")

    def _sync(self) -> None:
        root = self.src.text().strip()
        ok = bool(root) and (self._is_demo() or os.path.isdir(root)) and not self.scan_running
        self.start.setEnabled(ok)
        if self.scan_running:
            self.footer_note.setText("A scan is already running. Pause or stop it first.")
        elif not root:
            self.footer_note.setText("Pick a photo folder to start.")
        else:
            self.footer_note.setText("Your originals are never moved or changed.")

    # ---- output ----
    def options(self) -> ScanOptions:
        o = ScanOptions()
        o.device = self.device.currentData() or "auto"
        o.quality = "fast" if self.q_fast.isChecked() else "accurate"
        o.strictness = self.strict.value() / 100
        o.min_face_px = 60 if self.opt_tiny.isChecked() else 20
        o.skip_duplicates = self.opt_dupes.isChecked()
        return o

    def export_mode(self) -> str:
        for k, rb in self.mode_radios.items():
            if rb.isChecked():
                return k
        return "hardlink"

    def save_settings(self, root: str) -> None:
        set_lib_setting(root, "output_dir", self.dst.text().strip())
        set_lib_setting(root, "export_mode", self.export_mode())
        set_lib_setting(root, "quality", "fast" if self.q_fast.isChecked() else "accurate")
        set_lib_setting(root, "strictness", self.strict.value() / 100)
        set_lib_setting(root, "group_photos", self.opt_group.isChecked())
        set_lib_setting(root, "skip_tiny", self.opt_tiny.isChecked())
        set_lib_setting(root, "skip_dupes", self.opt_dupes.isChecked())
        set_lib_setting(root, "write_xmp", self.opt_xmp.isChecked())

    def request_start(self) -> None:
        if not self.start.isEnabled():
            return
        root = self.src.text().strip()
        if not self._is_demo():
            root = os.path.normpath(root)
        self.save_settings(root)
        self.startRequested.emit(root, self.options(), self.dst.text().strip())

    def shutdown(self) -> None:
        if self._counter is not None:
            self._counter.stop()
            self._counter.wait(2000)
