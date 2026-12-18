"""Review queue: faces that weren't confidently matched to anyone."""
from __future__ import annotations

import traceback
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QDialog, QHBoxLayout, QMenu, QVBoxLayout, QWidget

from . import theme
from .person_panel import photo_path
from .widgets import (FaceGridView, PersonPickerDialog, button, create_person_with_faces, fmt_int, label,
                      open_path, safe_call, show_error)
from .workers import friendly_error

QUEUE_LIMIT = 500


class _ReviewGrid(FaceGridView):
    empty_text = "All caught up. Every face found so far belongs to someone."

    def paintEvent(self, e):
        super().paintEvent(e)
        if self.model().rowCount() == 0:
            p = QPainter(self.viewport())
            p.setPen(QColor(theme.MUTED))
            p.setFont(theme.ui_font(14))
            p.drawText(self.viewport().rect().adjusted(20, 40, -20, -20),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
                       self.empty_text)
            p.end()


class ReviewPage(QWidget):
    changed = Signal(object)          # person id that received faces (or None)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.lib = None
        self.loader = None
        self.root: Optional[str] = None
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 20, 24, 16)
        v.setSpacing(14)
        self.strip_host = QVBoxLayout()
        v.addLayout(self.strip_host)

        head = QHBoxLayout()
        head.setSpacing(10)
        head.addWidget(label("Review queue", "h1"))
        self.count = label("", "muted")
        head.addWidget(self.count, 0, Qt.AlignmentFlag.AlignBottom)
        head.addStretch(1)
        v.addLayout(head)
        v.addWidget(label("Faces FaceSort couldn't place with confidence, best quality first. "
                          "Select several (Ctrl/Shift-click or drag), then tell FaceSort who they are.",
                          "muted", wrap=True))

        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.sel_label = label("Nothing selected", "faint")
        bar.addWidget(self.sel_label)
        bar.addStretch(1)
        self.select_all = button("Select all", tip="Ctrl+A")
        self.select_all.clicked.connect(lambda: (self.grid.selectAll(), self.grid.setFocus()))
        self.assign_btn = button("Assign to person…", icon="people")
        self.assign_btn.clicked.connect(self.assign_dialog)
        self.new_btn = button("New person…", "primary", icon="plus")
        self.new_btn.clicked.connect(self.new_person_dialog)
        for b in (self.select_all, self.assign_btn, self.new_btn):
            bar.addWidget(b)
        v.addLayout(bar)

        self.grid = _ReviewGrid(columns=0, min_cell=118, gap=8)
        self.grid.setAccessibleName("Unassigned faces")
        self.grid.selectionModel().selectionChanged.connect(lambda *_: self._sync())
        self.grid.menuRequested.connect(self._menu)
        self.grid.activatedFace.connect(self._open_photo)
        v.addWidget(self.grid, 1)
        self._sync()

    def set_library(self, lib, loader, root) -> None:
        self.lib, self.loader, self.root = lib, loader, root
        self.grid.set_loader(loader)
        self.reload()

    def reload(self) -> None:
        faces = safe_call(lambda: self.lib.review_queue(limit=QUEUE_LIMIT), [], "review_queue") if self.lib else []
        self.grid.set_faces(faces)
        st = safe_call(self.lib.stats, {}, "stats") if self.lib else {}
        total = int((st or {}).get("unassigned", len(faces)) or 0)
        shown = len(faces)
        self.count.setText(f"{fmt_int(total)} faces" + (f" · showing the best {fmt_int(shown)}" if total > shown else ""))
        self._sync()

    def _sync(self) -> None:
        n = len(self.grid.selected_face_ids())
        self.sel_label.setText(f"{n} selected" if n else "Nothing selected")
        self.assign_btn.setEnabled(n > 0)
        self.new_btn.setEnabled(n > 0)
        self.select_all.setEnabled(self.grid.model().rowCount() > 0)

    # ---- actions (dialog-free versions are used by tests) ----
    def assign_selected_to(self, person_id: int) -> bool:
        ids = self.grid.selected_face_ids()
        if not ids:
            return False
        try:
            for fid in ids:
                self.lib.assign_face(fid, person_id)
        except Exception as exc:
            show_error(self, "Couldn't assign faces", friendly_error(exc), traceback.format_exc())
            return False
        self.reload()
        self.changed.emit(person_id)
        return True

    def create_person_from_selected(self, name: Optional[str]) -> Optional[int]:
        ids = self.grid.selected_face_ids()
        if not ids:
            return None
        try:
            pid = create_person_with_faces(self.lib, name, ids)
        except Exception as exc:
            show_error(self, "Couldn't create the person", friendly_error(exc), traceback.format_exc())
            return None
        self.reload()
        self.changed.emit(pid)
        return pid

    def assign_dialog(self) -> None:
        if not self.grid.selected_face_ids():
            return
        people = safe_call(lambda: self.lib.people(), [], "people") or []
        n = len(self.grid.selected_face_ids())
        dlg = PersonPickerDialog(self.window(), people, self.loader, "Who is this?", "Assign",
                                 intro=f"Assign {n} face{'s' if n != 1 else ''} to an existing person, "
                                       "or type a new name.", allow_new=True)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        if dlg.new_name is not None:
            self.create_person_from_selected(dlg.new_name)
        elif dlg.chosen_id is not None:
            self.assign_selected_to(dlg.chosen_id)

    def new_person_dialog(self) -> None:
        if not self.grid.selected_face_ids():
            return
        from PySide6.QtWidgets import QInputDialog
        name, ok = QInputDialog.getText(self, "New person", "Name for the new person (leave empty for unnamed):")
        if ok:
            self.create_person_from_selected(name.strip() or None)

    def _menu(self, ids, pos) -> None:
        m = QMenu(self)
        m.addAction("Assign to person…", self.assign_dialog)
        m.addAction("New person…", self.new_person_dialog)
        m.addSeparator()
        m.addAction("Open photo", lambda: self._open_photo(ids[0]))
        m.exec(pos)

    def _open_photo(self, face_id: int) -> None:
        f = next((x for x in self.grid.model_.faces if x.id == face_id), None)
        if f is not None:
            path = photo_path(self.lib, f.photo_id)
            if path:
                open_path(path)
