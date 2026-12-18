"""Settings: defaults, re-grouping, deleting face data, about/licence."""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QScrollArea, QSlider, QVBoxLayout, QWidget)

from .. import __version__
from ..config import app_data_dir
from . import theme
from .scan_page import strictness_word
from .widgets import Card, app_settings, button, field, label, open_path


class SettingsPage(QWidget):
    reclusterRequested = Signal(float)
    deleteRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.root: Optional[str] = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)
        body = QWidget()
        body.setObjectName("content")
        scroll.setWidget(body)
        wrap = QHBoxLayout(body)
        wrap.setContentsMargins(32, 24, 32, 24)
        inner = QWidget()
        inner.setMaximumWidth(900)
        col = QVBoxLayout(inner)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(16)
        wrap.addWidget(inner, 1)
        wrap.addStretch(0)
        self.strip_host = QVBoxLayout()
        col.addLayout(self.strip_host)
        col.addWidget(label("Settings", "h1"))

        # defaults
        c = Card("Defaults for new scans")
        self.device = QComboBox()
        self.device.addItem("Automatic (best available)", "auto")
        self.device.setAccessibleName("Default device")
        c.add(field("Default device", self.device))
        top = QHBoxLayout()
        sl = label("Default match strictness", "label")
        top.addWidget(sl)
        top.addStretch(1)
        self.strict_word = label("Balanced")
        top.addWidget(self.strict_word)
        c.add(top)
        self.strict = QSlider(Qt.Orientation.Horizontal)
        self.strict.setRange(0, 100)
        self.strict.setFixedHeight(24)
        self.strict.setAccessibleName("Default match strictness")
        sl.setBuddy(self.strict)
        c.add(self.strict)
        ends = QHBoxLayout()
        ends.addWidget(label("Fewer, bigger groups", "faint"))
        ends.addStretch(1)
        ends.addWidget(label("More, purer groups", "faint"))
        c.add(ends)
        col.addWidget(c)

        # regroup
        g = Card("Grouping for this library")
        self.lib_label = label("No library open.", "muted", wrap=True)
        g.add(self.lib_label)
        g.add(label("Re-group faces after changing the strictness, or if groups look mixed up. "
                    "Names you gave and faces you confirmed stay where they are.", "muted", wrap=True))
        row = QHBoxLayout()
        self.recluster_btn = button("Re-group faces", icon="refresh")
        self.recluster_btn.clicked.connect(lambda: self.reclusterRequested.emit(self.strict.value() / 100))
        row.addWidget(self.recluster_btn)
        row.addStretch(1)
        g.add(row)
        col.addWidget(g)

        # danger
        d = Card("Delete face data")
        d.add(label("Removes the face database, fingerprints and thumbnails FaceSort made for this photo folder. "
                    "Your photos and any person folders you created are not touched.", "muted", wrap=True))
        row2 = QHBoxLayout()
        self.delete_btn = button("Delete all face data for this library…", "danger", icon="trash")
        self.delete_btn.clicked.connect(self.deleteRequested)
        row2.addWidget(self.delete_btn)
        row2.addStretch(1)
        d.add(row2)
        col.addWidget(d)

        # about
        a = Card("About FaceSort")
        about = label("", wrap=True)
        about.setTextFormat(Qt.TextFormat.RichText)
        about.setText(
            f"<p style='margin:0 0 8px 0'>FaceSort {__version__} · runs fully offline on this PC.</p>"
            f"<p style='margin:0 0 8px 0; color:{theme.MUTED}'>Face detection and recognition use the "
            "InsightFace model packs (buffalo_l / buffalo_s). Those models are licensed for "
            "<b>non-commercial use only</b>, which covers personal use of FaceSort. Don't use them for "
            "commercial work.</p>"
            f"<p style='margin:0; color:{theme.MUTED}'>Built with Qt for Python (PySide6, LGPL) and ONNX Runtime (MIT).</p>")
        a.add(about)
        row3 = QHBoxLayout()
        self.log_btn = button("Open log folder", icon="folder")
        self.log_btn.clicked.connect(lambda: open_path(app_data_dir()))
        row3.addWidget(self.log_btn)
        row3.addWidget(label(str(app_data_dir() / "facesort.log"), "faint"))
        row3.addStretch(1)
        a.add(row3)
        col.addWidget(a)
        col.addStretch(1)

        s = app_settings()
        self.strict.setValue(int(float(s.value("default_strictness", 0.55)) * 100))
        self.strict_word.setText(strictness_word(self.strict.value() / 100))
        self.strict.valueChanged.connect(self._save_strict)
        self.device.currentIndexChanged.connect(self._save_device)
        self.set_library(None)

    def set_devices(self, devices) -> None:
        want = app_settings().value("default_device", "auto")
        self.device.blockSignals(True)
        self.device.clear()
        self.device.addItem("Automatic (best available)", "auto")
        for d in devices or []:
            if d.key != "auto":
                self.device.addItem(d.label, d.key)
        i = self.device.findData(want)
        self.device.setCurrentIndex(max(0, i))
        self.device.blockSignals(False)

    def set_library(self, root: Optional[str]) -> None:
        self.root = root
        self.lib_label.setText(f"Photo folder: {root}" if root else "No library open. Scan a folder first.")
        self.recluster_btn.setEnabled(bool(root))
        self.delete_btn.setEnabled(bool(root))

    def set_busy(self, busy: bool) -> None:
        self.recluster_btn.setEnabled(bool(self.root) and not busy)
        self.delete_btn.setEnabled(bool(self.root) and not busy)
        self.recluster_btn.setToolTip("Wait for the scan to finish first" if busy else "")

    def _save_strict(self, v: int) -> None:
        self.strict_word.setText(strictness_word(v / 100))
        app_settings().setValue("default_strictness", v / 100)

    def _save_device(self, _i: int) -> None:
        app_settings().setValue("default_device", self.device.currentData())
