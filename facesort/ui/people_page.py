"""People page: a fast grid of person cards plus the selected person's panel."""
from __future__ import annotations

import time
from typing import Optional

from PySide6.QtCore import QAbstractListModel, QModelIndex, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QHBoxLayout, QLineEdit, QListView, QMenu,
                               QSpinBox, QStyle, QStyledItemDelegate, QVBoxLayout, QWidget)

from . import theme
from .person_panel import PersonPanel
from .widgets import PersonIdRole, wrap_width, button, fmt_int, label, paint_avatar, safe_call, svg_icon

SORTS = [("photos", "Sort: most photos"), ("name", "Sort: name (A–Z)"), ("unnamed", "Sort: unnamed first"),
         ("newest", "Sort: newest groups")]


class PeopleModel(QAbstractListModel):
    """Holds every person once; search, sort and the photo-count filter are applied in memory."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.all: list = []
        self.rows: list = []
        self.query = ""
        self.min_photos = 0
        self.sort = "photos"
        self._index: dict[int, int] = {}

    # ---- data in ----
    def set_people(self, people) -> None:
        self.all = list(people)
        self._rebuild()

    def set_query(self, q: str) -> None:
        self.query = q.strip().lower()
        self._rebuild()

    def set_min_photos(self, n: int) -> None:
        self.min_photos = n
        self._rebuild()

    def set_sort(self, key: str) -> None:
        self.sort = key
        self._rebuild()

    def update_person(self, person) -> None:
        for i, p in enumerate(self.all):
            if p.id == person.id:
                self.all[i] = person
        row = self._index.get(person.id)
        if row is not None:
            self.rows[row] = person
            idx = self.index(row)
            self.dataChanged.emit(idx, idx)

    def _rebuild(self) -> None:
        q, mn = self.query, self.min_photos
        rows = [p for p in self.all if p.photo_count >= mn and (not q or q in p.display_name.lower())]
        if self.sort == "name":
            rows.sort(key=lambda p: (p.name is None, (p.name or "").lower(), p.id))
        elif self.sort == "unnamed":
            rows.sort(key=lambda p: (p.name is not None, -p.photo_count, p.id))
        elif self.sort == "newest":
            rows.sort(key=lambda p: -p.id)
        else:
            rows.sort(key=lambda p: (-p.photo_count, p.id))
        self.beginResetModel()
        self.rows = rows
        self._index = {p.id: i for i, p in enumerate(rows)}
        self.endResetModel()

    # ---- Qt model ----
    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def data(self, idx, role=Qt.ItemDataRole.DisplayRole):
        if not idx.isValid() or idx.row() >= len(self.rows):
            return None
        p = self.rows[idx.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return p.display_name
        if role == Qt.ItemDataRole.UserRole:
            return p
        if role == PersonIdRole:
            return p.id
        if role == Qt.ItemDataRole.AccessibleTextRole:
            hidden = ", hidden" if p.hidden else ""
            return f"{p.display_name}, {fmt_int(p.photo_count)} photos{hidden}"
        if role == Qt.ItemDataRole.ToolTipRole:
            return f"{p.display_name}\n{fmt_int(p.photo_count)} photos · {fmt_int(p.face_count)} faces"
        return None

    def row_of(self, pid: int) -> Optional[int]:
        return self._index.get(pid)


CARD_W, CARD_H, GAP = 150, 166, 12


class PersonCardDelegate(QStyledItemDelegate):
    def __init__(self, view, parent=None):
        super().__init__(parent)
        self.view = view
        self._name_font = theme.ui_font(14, QFont.Weight.DemiBold)
        self._name_font_unnamed = theme.ui_font(14, QFont.Weight.Medium)
        self._small = theme.ui_font(12)
        self._fm = QFontMetrics(self._name_font)

    def sizeHint(self, option, index):
        return self.view.gridSize()

    def paint(self, p: QPainter, opt, idx):
        person = idx.data(Qt.ItemDataRole.UserRole)
        if person is None:
            return
        p.save()
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
                         | QPainter.RenderHint.TextAntialiasing)
        r = QRectF(opt.rect).adjusted(GAP / 2, GAP / 2, -GAP / 2, -GAP / 2)
        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        hover = bool(opt.state & QStyle.StateFlag.State_MouseOver)
        if selected:
            p.setBrush(QColor(theme.SELECTED_BG))
            p.setPen(QPen(QColor(theme.ACCENT), 2))
            p.drawRoundedRect(r.adjusted(1, 1, -1, -1), 10, 10)
        else:
            p.setBrush(QColor("#1A1E25" if hover else theme.PANEL))
            p.setPen(QPen(QColor("#323845" if hover else theme.BORDER), 1))
            p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 10, 10)
        if opt.state & QStyle.StateFlag.State_HasFocus and self.view.hasFocus() and self.view.kbd_focus:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#CFE0FF"), 1, Qt.PenStyle.DashLine))
            p.drawRoundedRect(r.adjusted(-2, -2, 2, 2), 12, 12)
        av = 84
        ar = QRectF(r.center().x() - av / 2, r.top() + 16, av, av)
        p.setOpacity(0.45 if person.hidden else 1.0)
        paint_avatar(p, ar, self.view.loader, person.id, person.name)
        p.setOpacity(1.0)
        p.setFont(self._name_font if person.name else self._name_font_unnamed)
        p.setPen(QColor(theme.TEXT if person.name else theme.MUTED))
        tr = QRectF(r.left() + 8, ar.bottom() + 10, r.width() - 16, 20)
        p.drawText(tr, Qt.AlignmentFlag.AlignCenter, self._fm.elidedText(person.display_name, Qt.TextElideMode.ElideRight,
                                                                         int(tr.width())))
        p.setFont(self._small)
        p.setPen(QColor(theme.MUTED))
        sub = f"{fmt_int(person.photo_count)} photo{'s' if person.photo_count != 1 else ''}"
        if person.hidden:
            sub += " · hidden"
        p.drawText(QRectF(tr.left(), tr.bottom() + 2, tr.width(), 18), Qt.AlignmentFlag.AlignCenter, sub)
        p.restore()


class PeopleGrid(QListView):
    """QListView in icon mode: only visible cards are painted, so thousands of people stay smooth."""

    menuRequested = Signal(int, object)     # person id, global pos

    def __init__(self, parent=None):
        super().__init__(parent)
        self.loader = None
        self.kbd_focus = False
        self.empty_text = "No people yet. Run a scan to find faces."
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setMovement(QListView.Movement.Static)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setLayoutMode(QListView.LayoutMode.Batched)
        self.setBatchSize(300)
        self.setUniformItemSizes(True)
        self.setWrapping(True)
        self.setSpacing(0)
        self.setMouseTracking(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.verticalScrollBar().setSingleStep(40)
        self.setGridSize(QSize(CARD_W + GAP, CARD_H + GAP))
        self.setItemDelegate(PersonCardDelegate(self, self))
        self.setAccessibleName("People")
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self._repaint = QTimer(self)
        self._repaint.setSingleShot(True)
        self._repaint.setInterval(30)
        self._repaint.timeout.connect(self.viewport().update)

    def set_loader(self, loader) -> None:
        if self.loader is not None:
            try:
                self.loader.loaded.disconnect(self._on_loaded)
            except (RuntimeError, TypeError):
                pass
        self.loader = loader
        if loader is not None:
            loader.loaded.connect(self._on_loaded)

    def _on_loaded(self, key) -> None:
        if key[0] == "cover" and not self._repaint.isActive():
            self._repaint.start()

    def focusInEvent(self, e):
        self.kbd_focus = e.reason() in (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason,
                                        Qt.FocusReason.ShortcutFocusReason)
        super().focusInEvent(e)

    def keyPressEvent(self, e):
        self.kbd_focus = True
        super().keyPressEvent(e)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        w = wrap_width(self)
        cols = max(1, w // (CARD_W + GAP))
        cell = max(CARD_W + GAP, w // cols)
        if self.gridSize().width() != cell:
            self.setGridSize(QSize(cell, CARD_H + GAP))

    def paintEvent(self, e):
        super().paintEvent(e)
        if self.model() is not None and self.model().rowCount() == 0:
            p = QPainter(self.viewport())
            p.setPen(QColor(theme.MUTED))
            p.setFont(theme.ui_font(14))
            p.drawText(self.viewport().rect().adjusted(20, 40, -20, -20),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
                       self.empty_text)
            p.end()

    def _menu(self, pos):
        idx = self.indexAt(pos)
        if idx.isValid():
            self.setCurrentIndex(idx)
            self.menuRequested.emit(idx.data(PersonIdRole), self.viewport().mapToGlobal(pos))


class PeoplePage(QWidget):
    countsChanged = Signal()
    exportRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.lib = None
        self.loader = None
        self.root: Optional[str] = None
        self.show_hidden = False
        self.scanning = False
        self._last_reload = 0.0

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        main = QWidget()
        main.setObjectName("content")
        mv = QVBoxLayout(main)
        mv.setContentsMargins(24, 20, 12, 0)
        mv.setSpacing(16)
        self.strip_host = QVBoxLayout()
        self.strip_host.setContentsMargins(0, 0, 12, 0)
        mv.addLayout(self.strip_host)

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 12, 0)
        head.setSpacing(10)
        h1 = label("People", "h1")
        head.addWidget(h1)
        self.count_label = label("", "muted")
        head.addWidget(self.count_label, 0, Qt.AlignmentFlag.AlignBottom)
        head.addStretch(1)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search names…")
        self.search.setAccessibleName("Search people")
        self.search.setClearButtonEnabled(True)
        self.search.setFixedWidth(220)
        self.search.addAction(svg_icon("search", theme.FAINT, 16), QLineEdit.ActionPosition.LeadingPosition)
        head.addWidget(self.search)
        self.sort = QComboBox()
        self.sort.setProperty("flat", "true")
        self.sort.setAccessibleName("Sort people")
        for key, text in SORTS:
            self.sort.addItem(text, key)
        head.addWidget(self.sort)
        self.min_spin = QSpinBox()
        self.min_spin.setProperty("flat", "true")
        self.min_spin.setRange(0, 9999)
        self.min_spin.setPrefix("Hide < ")
        self.min_spin.setSuffix(" photos")
        self.min_spin.setSpecialValueText("Show all sizes")
        self.min_spin.setAccessibleName("Hide people with fewer photos than")
        self.min_spin.setToolTip("Hide small groups (people with fewer photos than this)")
        self.min_spin.setMinimumWidth(150)
        head.addWidget(self.min_spin)
        self.hidden_btn = button("", icon="hide", tip="Show hidden people", accessible="Show hidden people")
        self.hidden_btn.setCheckable(True)
        self.hidden_btn.setFixedWidth(40)
        head.addWidget(self.hidden_btn)
        mv.addLayout(head)

        self.model = PeopleModel(self)
        self.grid = PeopleGrid()
        self.grid.setModel(self.model)
        mv.addWidget(self.grid, 1)
        outer.addWidget(main, 1)

        self.panel = PersonPanel()
        outer.addWidget(self.panel)

        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(120)
        self._search_timer.timeout.connect(lambda: self._apply(lambda: self.model.set_query(self.search.text())))
        self.search.textChanged.connect(lambda _t: self._search_timer.start())
        self.search.returnPressed.connect(self._focus_grid)
        self.sort.currentIndexChanged.connect(lambda _i: self._apply(lambda: self.model.set_sort(self.sort.currentData())))
        self.min_spin.valueChanged.connect(lambda v: self._apply(lambda: self.model.set_min_photos(v)))
        self.hidden_btn.toggled.connect(self._toggle_hidden)
        self.grid.selectionModel().currentChanged.connect(self._current_changed)
        self.grid.activated.connect(lambda _i: self.panel.focus_name())
        self.grid.menuRequested.connect(self._person_menu)
        self.panel.personChanged.connect(self._person_changed)
        self.panel.structureChanged.connect(self._structure_changed)
        self.panel.exportRequested.connect(self.exportRequested)
        self.panel.selectPerson.connect(self.select_person)

    # ---- wiring ----
    def set_library(self, lib, loader, root) -> None:
        self.lib, self.loader, self.root = lib, loader, root
        self.grid.set_loader(loader)
        self.panel.set_library(lib, loader, root)
        self.reload()

    def _apply(self, change) -> None:
        pid = self.current_person_id()
        change()
        self._update_count()
        if pid is not None and self.model.row_of(pid) is not None:
            self.select_person(pid)
        elif self.model.rowCount():
            self.grid.setCurrentIndex(self.model.index(0))
        else:
            self.panel.show_person(None)

    def _toggle_hidden(self, on: bool) -> None:
        self.show_hidden = on
        self.hidden_btn.setToolTip("Hide hidden people" if on else "Show hidden people")
        self.reload()

    def reload(self, select: Optional[int] = None) -> None:
        """Re-read the people list from the library, keeping the selection if possible."""
        self._last_reload = time.monotonic()
        pid = select if select is not None else self.current_person_id()
        scroll = self.grid.verticalScrollBar().value()
        people = safe_call(lambda: self.lib.people(include_hidden=self.show_hidden), [], "people") if self.lib else []
        self.model.set_people(people)
        if self.model.all:
            self.grid.empty_text = "No one matches your search or filter."
        elif self.scanning:
            self.grid.empty_text = "People show up here once the scan has grouped the faces it found."
        else:
            self.grid.empty_text = "No people yet. Run a scan to find faces."
        self._update_count()
        self.panel.set_people_snapshot(self.model.all)
        self.grid.verticalScrollBar().setValue(scroll)
        if pid is not None and self.model.row_of(pid) is not None:
            self.select_person(pid, scroll=False)
        elif self.model.rowCount():
            self.grid.setCurrentIndex(self.model.index(0))
        else:
            self.panel.show_person(None)
        self.countsChanged.emit()

    def reload_if_stale(self, min_interval: float = 4.0) -> None:
        if time.monotonic() - self._last_reload >= min_interval:
            self.reload()

    def _update_count(self) -> None:
        total, shown = len(self.model.all), self.model.rowCount()
        named = sum(1 for p in self.model.all if p.name)
        txt = f"{fmt_int(total)} groups · {fmt_int(named)} named"
        if shown != total:
            txt = f"{fmt_int(shown)} of " + txt
        self.count_label.setText(txt if total else "")

    def current_person_id(self) -> Optional[int]:
        i = self.grid.currentIndex()
        return i.data(PersonIdRole) if i.isValid() else None

    def select_person(self, pid: int, scroll: bool = True) -> bool:
        row = self.model.row_of(pid)
        if row is None:
            return False
        idx = self.model.index(row)
        self.grid.setCurrentIndex(idx)
        self.grid.selectionModel().select(idx, self.grid.selectionModel().SelectionFlag.ClearAndSelect)
        if scroll:
            self.grid.scrollTo(idx)
        self.panel.show_person(pid)
        return True

    def _current_changed(self, cur, _prev) -> None:
        self.panel.show_person(cur.data(PersonIdRole) if cur.isValid() else None)

    def _focus_grid(self) -> None:
        self.grid.setFocus(Qt.FocusReason.ShortcutFocusReason)
        if not self.grid.currentIndex().isValid() and self.model.rowCount():
            self.grid.setCurrentIndex(self.model.index(0))

    def focus_search(self) -> None:
        self.search.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.search.selectAll()

    # ---- reactions to panel edits ----
    def _person_changed(self, pid: int) -> None:
        p = safe_call(lambda: self.lib.person(pid), None, "person")
        if p is not None:
            self.model.update_person(p)
            self.panel.set_people_snapshot(self.model.all)
        self._update_count()
        self.countsChanged.emit()

    def _structure_changed(self, select) -> None:
        if self.loader is not None:
            self.loader.invalidate_covers()
        self.reload(select=select)

    def _person_menu(self, pid: int, pos) -> None:
        self.select_person(pid, scroll=False)
        m = QMenu(self)
        m.addAction("Rename", self.panel.focus_name)
        m.addAction("Merge with…", self.panel.merge_with)
        m.addAction("Open photos", self.panel.open_photos)
        m.addSeparator()
        p = self.panel.person
        m.addAction("Unhide person" if p is not None and p.hidden else "Hide person", self.panel.toggle_hidden)
        m.exec(pos)
