"""Right-hand panel for the selected person: name, face samples, merge, hide,
photos and the output folder preview."""
from __future__ import annotations

import os
from typing import Optional

from PySide6.QtCore import QAbstractListModel, QModelIndex, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QListView, QMenu, QMessageBox, QScrollArea, QSizePolicy, QStyle,
                               QStyledItemDelegate, QVBoxLayout, QWidget)

from . import theme
from .widgets import (Avatar, FaceGridView, PersonPickerDialog, button, elide_middle, fmt_int, folder_name, label,
                      lib_setting, open_path, safe_call, show_error, wrap_width)

SAMPLE_LIMIT = 60


def photo_path(lib, photo_id: int) -> Optional[str]:
    """Path of a photo by id. The Library API has no photo lookup, so try
    lib.photo(), then the Database."""
    getter = getattr(lib, "photo", None)
    try:
        if callable(getter):
            ph = getter(photo_id)
        else:
            ph = lib.db.get_photo(photo_id)
        return ph.path if ph else None
    except Exception:
        return None


class PersonPanel(QFrame):
    personChanged = Signal(int)           # name / hidden changed (cheap refresh)
    structureChanged = Signal(object)     # faces moved; payload = person id to select (or None)
    exportRequested = Signal()
    selectPerson = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("aside")
        self.setMinimumWidth(320)
        self.setMaximumWidth(360)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self.lib = None
        self.loader = None
        self.root: Optional[str] = None
        self.person = None
        self.people_snapshot: list = []
        self._dismissed: set = set()
        self._suggestion = None
        self._no_face = 0

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)
        body = QWidget()
        body.setObjectName("asideBody")
        body.setStyleSheet(f"#asideBody {{ background: {theme.PANEL_2}; }}")
        scroll.setWidget(body)
        v = QVBoxLayout(body)
        v.setContentsMargins(20, 20, 20, 20)
        v.setSpacing(16)
        self.body_layout = v

        # empty state
        self.empty = label("Select a person to name them and fix mistakes.", "muted", wrap=True)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(self.empty)

        self.content = QWidget()
        cv = QVBoxLayout(self.content)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(16)
        v.addWidget(self.content)
        v.addStretch(1)

        head = QHBoxLayout()
        head.setSpacing(14)
        self.avatar = Avatar(64)
        head.addWidget(self.avatar)
        hv = QVBoxLayout()
        hv.setSpacing(2)
        self.title = label("", "title")
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.sub = label("", "muted")
        hv.addStretch(1)
        hv.addWidget(self.title)
        hv.addWidget(self.sub)
        hv.addStretch(1)
        head.addLayout(hv, 1)
        cv.addLayout(head)

        name_box = QVBoxLayout()
        name_box.setSpacing(6)
        nl = label("Name this person", "label")
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Type a name and press Enter…")
        self.name_edit.setProperty("accent", "true")
        self.name_edit.setAccessibleName("Name this person")
        self.name_edit.setMinimumHeight(38)
        nl.setBuddy(self.name_edit)
        self.name_edit.editingFinished.connect(self.save_name)
        name_box.addWidget(nl)
        name_box.addWidget(self.name_edit)
        self.saved_hint = label("", "faint")
        name_box.addWidget(self.saved_hint)
        cv.addLayout(name_box)

        # face samples
        sb = QVBoxLayout()
        sb.setSpacing(8)
        self.samples_label = label("Face samples", "label", wrap=True)
        sb.addWidget(self.samples_label)
        self.faces = FaceGridView(columns=5, gap=6, max_rows=3)
        self.faces.setAccessibleName("Face samples")
        self.faces.setAccessibleDescription("Select wrong matches, then press Delete or use Not this person")
        self.faces.menuRequested.connect(self._face_menu)
        self.faces.activatedFace.connect(self._open_face_photo)
        self.faces.selectionModel().selectionChanged.connect(lambda *_: self._sync_selection())
        sb.addWidget(self.faces)
        sel_row = QHBoxLayout()
        sel_row.setSpacing(8)
        self.not_btn = button("Not this person", icon="remove",
                              tip="Remove the selected faces from this person (Delete)")
        self.not_btn.clicked.connect(self.remove_selected)
        self.split_btn = button("Split into new", icon="split",
                                tip="Move the selected faces into a new person")
        self.split_btn.setAccessibleName("Split selected faces into a new person")
        self.split_btn.clicked.connect(self.split_selected)
        sel_row.addWidget(self.not_btn, 1)
        sel_row.addWidget(self.split_btn, 1)
        sb.addLayout(sel_row)
        cv.addLayout(sb)
        QShortcut(QKeySequence.StandardKey.Delete, self.faces, self.remove_selected,
                  context=Qt.ShortcutContext.WidgetShortcut)

        # merge suggestion banner
        self.banner = QFrame()
        self.banner.setObjectName("banner")
        bl = QVBoxLayout(self.banner)
        bl.setContentsMargins(12, 12, 12, 12)
        bl.setSpacing(8)
        self.banner_text = QLabel()
        self.banner_text.setWordWrap(True)
        self.banner_text.setTextFormat(Qt.TextFormat.RichText)
        bl.addWidget(self.banner_text)
        brow = QHBoxLayout()
        brow.setSpacing(16)
        self.banner_merge = button("Merge", "amberlink")
        self.banner_merge.clicked.connect(self.merge_suggested)
        self.banner_view = button("Show them", "amberlink")
        self.banner_view.clicked.connect(lambda: self._suggestion and self.selectPerson.emit(self._suggestion[0]))
        self.banner_skip = button("Not the same", "amberlink")
        self.banner_skip.clicked.connect(self.dismiss_suggestion)
        brow.addWidget(self.banner_merge)
        brow.addWidget(self.banner_view)
        brow.addWidget(self.banner_skip)
        brow.addStretch(1)
        bl.addLayout(brow)
        cv.addWidget(self.banner)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        self.merge_btn = button("Merge with…", icon="merge", tip="Merge this person with someone else")
        self.merge_btn.clicked.connect(self.merge_with)
        self.hide_btn = button("Hide person", icon="hide",
                               tip="Hide people you don't care about (strangers, posters)")
        self.hide_btn.clicked.connect(self.toggle_hidden)
        self.photos_btn = button("Open photos", icon="photos", tip="See every photo of this person")
        self.photos_btn.clicked.connect(self.open_photos)
        for b in (self.merge_btn, self.hide_btn, self.photos_btn):
            b.setMinimumHeight(40)
        grid.addWidget(self.merge_btn, 0, 0)
        grid.addWidget(self.hide_btn, 0, 1)
        grid.addWidget(self.photos_btn, 1, 0, 1, 2)
        cv.addLayout(grid)

        # output preview
        self.preview = QFrame()
        self.preview.setObjectName("codeBox")
        pl = QVBoxLayout(self.preview)
        pl.setContentsMargins(12, 10, 12, 10)
        self.preview_text = QLabel()
        self.preview_text.setProperty("role", "code")
        self.preview_text.setFont(theme.mono_font(12))
        self.preview_text.setTextFormat(Qt.TextFormat.PlainText)
        self.preview_text.setAccessibleName("Output folder preview")
        self.preview_text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.preview_text.setMinimumWidth(0)
        pl.addWidget(self.preview_text)
        cv.addWidget(self.preview)

        self.export_btn = button("Create person folders", "primary", icon="export")
        self.export_btn.setMinimumHeight(44)
        self.export_btn.clicked.connect(self.exportRequested)
        cv.addWidget(self.export_btn)
        self.export_hint = label("", "faint", wrap=True)
        cv.addWidget(self.export_hint)
        cv.setSpacing(16)

        self.show_person(None)

    # ---- wiring ----
    def set_library(self, lib, loader, root) -> None:
        self.lib, self.loader, self.root = lib, loader, root
        self.avatar.set_loader(loader)
        self.faces.set_loader(loader)
        self._dismissed.clear()

    def set_people_snapshot(self, people) -> None:
        self.people_snapshot = list(people)
        if self.person is not None:
            self._update_preview()

    def focus_name(self) -> None:
        self.name_edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.name_edit.selectAll()

    # ---- display ----
    def show_person(self, pid: Optional[int]) -> None:
        p = safe_call(lambda: self.lib.person(pid), None, "person") if (self.lib and pid is not None) else None
        same = self.person is not None and p is not None and self.person.id == p.id
        self.person = p
        self.empty.setVisible(p is None)
        self.content.setVisible(p is not None)
        if p is None:
            self.faces.set_faces([])
            return
        self.avatar.set_person(p.id, p.name)
        self.title.setText(p.display_name)
        self.title.setProperty("role", "title")
        self.title.setStyleSheet("" if p.name else f"color: {theme.MUTED};")
        self.sub.setText(f"{fmt_int(p.photo_count)} photos · {fmt_int(p.face_count)} face samples"
                         + (" · hidden" if p.hidden else ""))
        if not same or not self.name_edit.hasFocus():
            self.name_edit.setText(p.name or "")
        if not same:
            self.saved_hint.setText("")
        self.saved_hint.setVisible(bool(self.saved_hint.text()))
        faces = safe_call(lambda: self.lib.person_faces(p.id, limit=SAMPLE_LIMIT), [], "person_faces")
        self.faces.set_faces(faces)
        more = f" · showing best {len(faces)} of {fmt_int(p.face_count)}" if p.face_count > len(faces) else ""
        self.samples_label.setText("Face samples — right-click or press Delete on a wrong match" + more)
        self.hide_btn.setText("Unhide person" if p.hidden else "Hide person")
        self.hide_btn.setAccessibleName(self.hide_btn.text())
        self.photos_btn.setText(f"Open photos ({fmt_int(p.photo_count)})")
        self._sync_selection()
        self._update_suggestion()
        self._update_preview()

    def _sync_selection(self) -> None:
        n = len(self.faces.selected_face_ids())
        self.not_btn.setEnabled(n > 0)
        self.split_btn.setEnabled(n > 0 and self.person is not None and n < self.person.face_count)
        self.not_btn.setText(f"Not this person ({n})" if n > 1 else "Not this person")

    def _name_of(self, pid: int) -> str:
        for q in self.people_snapshot:
            if q.id == pid:
                return q.display_name
        q = safe_call(lambda: self.lib.person(pid), None)
        return q.display_name if q else f"Unnamed #{pid}"

    def _update_suggestion(self) -> None:
        self._suggestion = None
        p = self.person
        sugg = safe_call(lambda: self.lib.merge_suggestions(p.id, limit=5), [], "merge_suggestions") or []
        for s in sugg:
            other = s.person_b if s.person_a == p.id else s.person_a
            if frozenset((p.id, other)) in self._dismissed:
                continue
            o = safe_call(lambda: self.lib.person(other), None)
            if o is None or o.hidden:
                continue
            self._suggestion = (other, s.similarity, o)
            break
        if self._suggestion is None:
            self.banner.setVisible(False)
            return
        other, sim, o = self._suggestion
        self.banner_text.setText(f"Looks like the same person as <b>{_esc(o.display_name)}</b> "
                                 f"({sim:.0%} match, {fmt_int(o.photo_count)} photos).")
        self.banner_merge.setAccessibleName(f"Merge with {o.display_name}")
        self.banner.setVisible(True)

    def _update_preview(self) -> None:
        p = self.person
        out = (lib_setting(self.root, "output_dir", "") or "") if self.root else ""
        mode = (lib_setting(self.root, "export_mode", "hardlink") or "hardlink") if self.root else "hardlink"
        sep = "\\" if (os.name == "nt" or "\\" in out) else "/"
        if self.lib is not None and not self._no_face:
            st = safe_call(self.lib.stats, {}, "stats") or {}
            self._no_face = int(st.get("no_face", 0) or 0)
        rows = [(folder_name(p), p.photo_count)]
        for q in self.people_snapshot:
            if len(rows) >= 3:
                break
            if q.id != p.id and not q.hidden:
                rows.append((folder_name(q), q.photo_count))
        if self._no_face:
            rows.append(("_No_Face", self._no_face))
        base = (out.rstrip("\\/") + sep) if out else f"(choose an output folder){sep}"
        self.preview_text.setToolTip(base)
        rows = [(elide_middle(n, 22), c) for n, c in rows]
        width = max(len(n) for n, _ in rows) + 2
        lines = [elide_middle(base, 36)]
        for i, (n, c) in enumerate(rows):
            branch = "└─" if i == len(rows) - 1 else "├─"
            lines.append(f"{branch} {(n + sep).ljust(width)} ({fmt_int(c)})")
        self.preview_text.setText("\n".join(lines))
        self.export_hint.setText({
            "hardlink": "Uses hard links, so no extra disk space. Your originals are never moved.",
            "copy": "Makes full copies of each photo. Your originals are never moved.",
            "shortcut": "Makes Windows shortcuts to each photo. Your originals are never moved.",
        }.get(mode, "Your originals are never moved."))

    def refresh(self) -> None:
        self._no_face = 0
        self.show_person(self.person.id if self.person else None)

    # ---- edits ----
    def save_name(self) -> None:
        p = self.person
        if p is None or self.lib is None:
            return
        new = self.name_edit.text().strip() or None
        if new == p.name:
            return
        try:
            self.lib.rename_person(p.id, new)
        except Exception as exc:
            import traceback
            show_error(self, "Couldn't rename", str(exc), traceback.format_exc())
            return
        self.saved_hint.setText(f"Saved as “{new}”." if new else "Name removed.")
        self.saved_hint.setVisible(True)
        pid = p.id
        self.show_person(pid)
        self.personChanged.emit(pid)

    def _run_edit(self, title: str, fn) -> bool:
        try:
            fn()
            return True
        except Exception as exc:
            import traceback
            from .workers import friendly_error
            show_error(self, title, friendly_error(exc), traceback.format_exc())
            return False

    def remove_selected(self) -> None:
        p = self.person
        ids = self.faces.selected_face_ids()
        if p is None or not ids:
            return
        if self._run_edit("Couldn't remove faces", lambda: [self.lib.remove_face(f) for f in ids]):
            self._no_face = 0
            self.saved_hint.setText(f"Removed {len(ids)} face{'s' if len(ids) != 1 else ''}. "
                                    "They are in the Review queue now.")
            self.structureChanged.emit(p.id)

    def split_selected(self) -> None:
        p = self.person
        ids = self.faces.selected_face_ids()
        if p is None or not ids:
            return
        out = {}
        if self._run_edit("Couldn't split", lambda: out.setdefault("id", self.lib.split_person(p.id, ids))):
            self.structureChanged.emit(out["id"])
            self.saved_hint.setText(f"Moved {len(ids)} face{'s' if len(ids) != 1 else ''} into a new person. "
                                    "Give them a name.")
            self.saved_hint.setVisible(True)
            self.focus_name()

    def merge_into(self, other_id: int) -> None:
        """Merge other_id into the shown person."""
        p = self.person
        if p is None or other_id == p.id:
            return
        if self._run_edit("Couldn't merge", lambda: self.lib.merge_people(p.id, other_id)):
            self.structureChanged.emit(p.id)
            self.saved_hint.setText("Merged.")
            self.saved_hint.setVisible(True)

    def merge_suggested(self) -> None:
        if self._suggestion:
            self.merge_into(self._suggestion[0])

    def dismiss_suggestion(self) -> None:
        if self._suggestion and self.person:
            self._dismissed.add(frozenset((self.person.id, self._suggestion[0])))
            self._update_suggestion()

    def merge_with(self) -> None:
        p = self.person
        if p is None:
            return
        people = [q for q in safe_call(lambda: self.lib.people(include_hidden=True), [], "people") if q.id != p.id]
        dlg = PersonPickerDialog(self.window(), people, self.loader, f"Merge {p.display_name} with…", "Merge",
                                 intro="All faces of the person you pick move into "
                                       f"{p.display_name}. This can't be undone.")
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.chosen_id is not None:
            self.merge_into(dlg.chosen_id)

    def toggle_hidden(self) -> None:
        p = self.person
        if p is None:
            return
        if self._run_edit("Couldn't hide", lambda: self.lib.hide_person(p.id, not p.hidden)):
            self.structureChanged.emit(None if not p.hidden else p.id)

    def _face_menu(self, ids, pos) -> None:
        m = QMenu(self)
        n = len(ids)
        m.addAction(f"Not this person" + (f" ({n} faces)" if n > 1 else ""), self.remove_selected)
        a = m.addAction("Split into new person", self.split_selected)
        a.setEnabled(self.person is not None and n < self.person.face_count)
        m.addSeparator()
        m.addAction("Open photo", lambda: self._open_face_photo(ids[0]))
        m.exec(pos)

    def _open_face_photo(self, face_id: int) -> None:
        f = next((x for x in self.faces.model_.faces if x.id == face_id), None)
        if f is None:
            return
        path = photo_path(self.lib, f.photo_id)
        if path is None:
            photos = safe_call(lambda: self.lib.person_photos(self.person.id), []) or []
            path = next((ph.path for ph in photos if ph.id == f.photo_id), None)
        if path:
            open_path(path)

    def open_photos(self) -> None:
        p = self.person
        if p is None:
            return
        photos = safe_call(lambda: self.lib.person_photos(p.id), [], "person_photos") or []
        dlg = PhotosDialog(self.window(), p.display_name, photos, self.loader)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dlg.show()
        self._photos_dialog = dlg


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# --------------------------------------------------------------------------- photos dialog


class PhotoModel(QAbstractListModel):
    def __init__(self, photos, parent=None):
        super().__init__(parent)
        self.photos = list(photos)

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.photos)

    def data(self, idx, role=Qt.ItemDataRole.DisplayRole):
        if not idx.isValid():
            return None
        ph = self.photos[idx.row()]
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.AccessibleTextRole):
            return os.path.basename(ph.path.replace("\\", "/"))
        if role == Qt.ItemDataRole.ToolTipRole:
            return ph.path
        if role == Qt.ItemDataRole.UserRole:
            return ph
        return None


class PhotoDelegate(QStyledItemDelegate):
    def __init__(self, view, parent=None):
        super().__init__(parent)
        self.view = view
        self._font = theme.ui_font(12)
        self._fm = QFontMetrics(self._font)

    def sizeHint(self, o, i):
        return self.view.gridSize()

    def paint(self, p, opt, idx):
        ph = idx.data(Qt.ItemDataRole.UserRole)
        p.save()
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        r = QRectF(opt.rect).adjusted(5, 5, -5, -5)
        img_r = QRectF(r.left(), r.top(), r.width(), r.height() - 24)
        sel = bool(opt.state & QStyle.StateFlag.State_Selected)
        hov = bool(opt.state & QStyle.StateFlag.State_MouseOver)
        p.setPen(QPen(QColor(theme.ACCENT), 2) if sel else QPen(QColor("#323845" if hov else theme.BORDER), 1))
        p.setBrush(QColor(theme.SELECTED_BG if sel else theme.PANEL))
        p.drawRoundedRect(r, 8, 8)
        loader = self.view.loader
        pm = loader.get(("photo", ph.id, 256)) if loader else None
        if pm is not None:
            dpr = pm.devicePixelRatio() or 1
            pw, phh = pm.width() / dpr, pm.height() / dpr
            box = img_r.adjusted(6, 6, -6, -2)
            s = min(box.width() / pw, box.height() / phh)
            w, h = pw * s, phh * s
            target = QRectF(box.center().x() - w / 2, box.center().y() - h / 2, w, h)
            p.drawPixmap(target.toRect(), pm)
        p.setFont(self._font)
        p.setPen(QColor(theme.MUTED))
        tr = QRectF(r.left() + 8, r.bottom() - 22, r.width() - 16, 18)
        p.drawText(tr, Qt.AlignmentFlag.AlignCenter,
                   self._fm.elidedText(idx.data(Qt.ItemDataRole.DisplayRole), Qt.TextElideMode.ElideMiddle, int(tr.width())))
        p.restore()


class PhotoGrid(QListView):
    def __init__(self, loader, parent=None):
        super().__init__(parent)
        self.loader = loader
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setMovement(QListView.Movement.Static)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setLayoutMode(QListView.LayoutMode.Batched)
        self.setUniformItemSizes(True)
        self.setWrapping(True)
        self.setMouseTracking(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.verticalScrollBar().setSingleStep(40)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setGridSize(QSize(200, 190))
        self.setItemDelegate(PhotoDelegate(self, self))
        if loader is not None:
            loader.loaded.connect(self._loaded)

    def _loaded(self, key):
        if key[0] == "photo":
            self.viewport().update()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        w = wrap_width(self)
        cols = max(1, w // 200)
        cell = max(200, w // cols)
        if self.gridSize().width() != cell:
            self.setGridSize(QSize(cell, int(cell * 0.78) + 30))


class PhotosDialog(QDialog):
    def __init__(self, parent, name: str, photos, loader):
        super().__init__(parent)
        self.setWindowTitle(f"Photos of {name}")
        self.resize(980, 680)
        v = QVBoxLayout(self)
        v.setContentsMargins(20, 18, 20, 16)
        v.setSpacing(12)
        head = QHBoxLayout()
        head.addWidget(label(f"Photos of {name}", "title"))
        head.addWidget(label(f"{fmt_int(len(photos))} photos · double-click to open", "muted"), 0,
                       Qt.AlignmentFlag.AlignBottom)
        head.addStretch(1)
        v.addLayout(head)
        self.grid = PhotoGrid(loader)
        self.grid.setAccessibleName(f"Photos of {name}")
        self.model = PhotoModel(photos, self)
        self.grid.setModel(self.model)
        self.grid.activated.connect(self._open)
        v.addWidget(self.grid, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        close = button("Close")
        close.clicked.connect(self.close)
        row.addWidget(close)
        v.addLayout(row)
        if self.model.rowCount():
            self.grid.setCurrentIndex(self.model.index(0))
        self.opened: list[str] = []

    def _open(self, idx) -> None:
        ph = idx.data(Qt.ItemDataRole.UserRole)
        if ph is not None:
            self.opened.append(ph.path)
            open_path(ph.path)
