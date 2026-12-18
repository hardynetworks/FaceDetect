"""Export folders: choose where and how person folders are built."""
from __future__ import annotations

import os
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QFileDialog, QFrame, QHBoxLayout, QLineEdit,
                               QRadioButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from ..library import ExportOptions
from .scan_page import MODES
from .widgets import Card, button, field, fmt_int, label, lib_setting, safe_call, set_lib_setting


def export_options_for(root: str) -> ExportOptions:
    o = ExportOptions()
    o.output_dir = lib_setting(root, "output_dir", "") or ""
    o.mode = lib_setting(root, "export_mode", "hardlink") or "hardlink"
    o.include_unnamed = lib_setting(root, "include_unnamed", True, bool)
    o.include_no_face = lib_setting(root, "include_no_face", True, bool)
    o.group_photos_in_each = lib_setting(root, "group_photos", True, bool)
    o.min_photos = int(lib_setting(root, "min_photos", 1) or 1)
    o.write_xmp = lib_setting(root, "write_xmp", False, bool)
    return o


class ExportPage(QWidget):
    exportRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.root: Optional[str] = None
        self.lib = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)
        body = QWidget()
        body.setObjectName("content")
        scroll.setWidget(body)
        col = QVBoxLayout(body)
        col.setContentsMargins(32, 24, 32, 24)
        col.setSpacing(16)
        self.strip_host = QVBoxLayout()
        col.addLayout(self.strip_host)
        col.addWidget(label("Export folders", "h1"))
        col.addWidget(label("FaceSort builds one folder per person. Your original photos are never moved or changed.",
                            "muted", wrap=True))

        c = Card("Where and how")
        self.dst = QLineEdit()
        self.dst.setPlaceholderText(r"e.g. D:\Photos\Sorted")
        self.dst.setAccessibleName("Output folder")
        browse = button("Browse…")
        browse.setAccessibleName("Browse for output folder")
        browse.clicked.connect(self._browse)
        r = QHBoxLayout()
        r.setContentsMargins(0, 0, 0, 0)
        r.setSpacing(8)
        r.addWidget(self.dst, 1)
        r.addWidget(browse)
        rw = QWidget()
        rw.setLayout(r)
        c.add(field("Output folder", rw))
        c.add(label("How to fill person folders", "label"))
        self.mode_group = QButtonGroup(self)
        self.modes: dict[str, QRadioButton] = {}
        for key, text in MODES:
            rb = QRadioButton(text)
            rb.setAccessibleName(text)
            self.mode_group.addButton(rb)
            self.modes[key] = rb
            c.add(rb)
        col.addWidget(c)

        c2 = Card("What to include")
        self.inc_unnamed = QCheckBox("Folders for unnamed groups (Unnamed_023 …)")
        self.inc_noface = QCheckBox("A _No_Face folder for photos without people")
        self.group_each = QCheckBox("Put group photos in every matching person's folder")
        self.xmp = QCheckBox("Write names into photo tags (XMP sidecars)")
        for cb in (self.inc_unnamed, self.inc_noface, self.group_each, self.xmp):
            cb.setAccessibleName(cb.text())
            c2.add(cb)
        mr = QHBoxLayout()
        mr.addWidget(label("Skip people with fewer than"))
        self.min_photos = QSpinBox()
        self.min_photos.setRange(1, 9999)
        self.min_photos.setSuffix(" photos")
        self.min_photos.setAccessibleName("Skip people with fewer photos than")
        self.min_photos.setMinimumWidth(120)
        mr.addWidget(self.min_photos)
        mr.addStretch(1)
        c2.add(mr)
        col.addWidget(c2)

        self.summary = label("", "muted", wrap=True)
        col.addWidget(self.summary)
        row = QHBoxLayout()
        self.go = button("Create person folders", "primary", icon="export")
        self.go.setMinimumHeight(44)
        self.go.clicked.connect(self._go)
        row.addWidget(self.go)
        row.addStretch(1)
        col.addLayout(row)
        col.addStretch(1)
        for w in (c, c2):
            w.setMaximumWidth(860)

        for cb in (self.inc_unnamed, self.inc_noface, self.group_each, self.xmp):
            cb.toggled.connect(lambda _c: self.save())
        for rb in self.modes.values():
            rb.toggled.connect(lambda _c: self.save())
        self.min_photos.valueChanged.connect(lambda v: (self.min_photos.setSuffix(" photo" if v == 1 else " photos"),
                                                        self.save()))
        self.dst.editingFinished.connect(self.save)
        self._loading = False

    def set_library(self, lib, root: Optional[str]) -> None:
        self.lib, self.root = lib, root
        self.setEnabled(bool(root))
        if root:
            self.load()

    def load(self) -> None:
        if not self.root:
            return
        self._loading = True
        o = export_options_for(self.root)
        self.dst.setText(o.output_dir)
        self.modes.get(o.mode, self.modes["hardlink"]).setChecked(True)
        self.inc_unnamed.setChecked(o.include_unnamed)
        self.inc_noface.setChecked(o.include_no_face)
        self.group_each.setChecked(o.group_photos_in_each)
        self.xmp.setChecked(o.write_xmp)
        self.min_photos.setValue(o.min_photos)
        self._loading = False
        self._update_summary()

    def save(self) -> None:
        if self._loading or not self.root:
            return
        set_lib_setting(self.root, "output_dir", self.dst.text().strip())
        set_lib_setting(self.root, "export_mode", next((k for k, rb in self.modes.items() if rb.isChecked()), "hardlink"))
        set_lib_setting(self.root, "include_unnamed", self.inc_unnamed.isChecked())
        set_lib_setting(self.root, "include_no_face", self.inc_noface.isChecked())
        set_lib_setting(self.root, "group_photos", self.group_each.isChecked())
        set_lib_setting(self.root, "write_xmp", self.xmp.isChecked())
        set_lib_setting(self.root, "min_photos", self.min_photos.value())
        self._update_summary()

    def _update_summary(self) -> None:
        if self.lib is None:
            self.summary.setText("")
            return
        people = safe_call(lambda: self.lib.people(min_photos=self.min_photos.value()), [], "people") or []
        named = sum(1 for p in people if p.name)
        n = len(people) if self.inc_unnamed.isChecked() else named
        self.summary.setText(f"This will create {fmt_int(n)} person folders ({fmt_int(named)} named)"
                             + (" plus _No_Face." if self.inc_noface.isChecked() else "."))

    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose where person folders go", self.dst.text() or os.path.expanduser("~"))
        if d:
            self.dst.setText(os.path.normpath(d))
            self.save()

    def _go(self) -> None:
        self.save()
        self.exportRequested.emit()
