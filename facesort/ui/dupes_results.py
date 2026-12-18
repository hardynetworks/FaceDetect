"""Duplicates page, step 3: the groups, side by side, and what to remove.

Selection model: every photo has a "Keep" tick. By default the suggested
keeper of each group is ticked and the extras are not (so they are selected
for removal), except in "Similar shots" groups where everything is kept until
the user unticks photos or presses an auto-select button. Ticks the user set
are remembered by path, so they survive a regroup (slider / time window).
"""
from __future__ import annotations

import dataclasses
import os
from typing import Optional

from PySide6.QtCore import QAbstractListModel, QModelIndex, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QListView, QMenu, QMessageBox, QProgressBar, QPushButton,
                               QRadioButton, QScrollArea, QSizePolicy, QSlider, QStackedWidget, QStyle,
                               QStyledItemDelegate, QVBoxLayout, QWidget)

from ..duplicates import DupAction, DupResult
from . import theme
from .dupes_common import (CARD_THUMB, GREEN_TEXT, KIND_COLORS, KIND_LABEL, LIST_THUMB, TIME_WINDOWS, draw_pill, draw_thumb,
                           fmt_bytes, fmt_date, kind_pill, plural, sensitivity_word, sharpness_hint,
                           similarity_text)
from .widgets import button, fmt_int, label, open_path, svg_pixmap

GroupRole = Qt.ItemDataRole.UserRole + 40
COMPARE_THUMB = 1024
SORTS = [("space", "Most space"), ("copies", "Most copies"), ("folder", "Folder")]


def _hbox(*items, spacing: int = 8, margins=(0, 0, 0, 0)) -> QHBoxLayout:
    h = QHBoxLayout()
    h.setContentsMargins(*margins)
    h.setSpacing(spacing)
    for it in items:
        if it is None:
            h.addStretch(1)
        elif isinstance(it, QWidget):
            h.addWidget(it)
        else:
            h.addLayout(it)
    return h


class ElideLabel(QLabel):
    """A one-line label that elides its text to fit (full text in the tooltip)."""

    def __init__(self, text: str = "", role: Optional[str] = None, mode=Qt.TextElideMode.ElideRight, parent=None):
        super().__init__(parent)
        if role:
            self.setProperty("role", role)
        self._mode = mode
        self._full = ""
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(20)
        self.set_full_text(text)

    def set_full_text(self, text: str) -> None:
        self._full = text or ""
        self.setToolTip(self._full)
        self.setAccessibleName(self._full)
        self._elide()

    def full_text(self) -> str:
        return self._full

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._elide()

    def _elide(self) -> None:
        super().setText(self.fontMetrics().elidedText(self._full, self._mode, max(10, self.width())))


# --------------------------------------------------------------------------- group list


class GroupModel(QAbstractListModel):
    def __init__(self, view, parent=None):
        super().__init__(parent)
        self.view = view               # ResultsView (keep state)
        self.groups: list = []

    def set_groups(self, groups) -> None:
        self.beginResetModel()
        self.groups = list(groups)
        self.endResetModel()

    def refresh(self) -> None:
        if self.groups:
            self.dataChanged.emit(self.index(0), self.index(len(self.groups) - 1))

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.groups)

    def data(self, idx, role=Qt.ItemDataRole.DisplayRole):
        if not idx.isValid() or idx.row() >= len(self.groups):
            return None
        g = self.groups[idx.row()]
        if role == GroupRole:
            return g
        if role in (Qt.ItemDataRole.AccessibleTextRole, Qt.ItemDataRole.ToolTipRole):
            n = self.view.marked_in(g)
            return (f"{KIND_LABEL[g.kind]}, {plural(len(g.photos), 'photo')}, {fmt_bytes(g.reclaimable_bytes)} "
                    f"can be freed, {n} selected for removal. {os.path.dirname(g.keeper.path)}")
        return None


class GroupDelegate(QStyledItemDelegate):
    ROW_H = 84
    THUMB = 58

    def __init__(self, view, results, parent=None):
        super().__init__(parent)
        self.view = view
        self.results = results

    def sizeHint(self, option, index):
        return QSize(300, self.ROW_H)

    def paint(self, p: QPainter, opt, idx):
        g = idx.data(GroupRole)
        if g is None:
            return
        p.save()
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        r = QRectF(opt.rect).adjusted(6, 3, -6, -3)
        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        if selected:
            p.setPen(QPen(QColor(theme.ACCENT), 1.2))
            p.setBrush(QColor(theme.NAV_ACTIVE))
            p.drawRoundedRect(r, 8, 8)
        elif opt.state & QStyle.StateFlag.State_MouseOver:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.PANEL_3))
            p.drawRoundedRect(r, 8, 8)
        loader = self.results.loader
        t = self.THUMB
        x = r.left() + 10
        y = r.top() + (r.height() - t) / 2
        shown = g.photos[:3]
        for i, ph in enumerate(shown):
            pm = loader.get(("dup", ph.path, LIST_THUMB)) if loader is not None else None
            tr = QRectF(x, y, t, t)
            draw_thumb(p, tr, pm, 6)
            if not self.results.keep_state(g, ph):
                p.setPen(QPen(QColor(theme.DANGER), 2))
                p.setBrush(QColor(58, 26, 28, 90))
                p.drawRoundedRect(tr.adjusted(1, 1, -1, -1), 6, 6)
            if i == 2 and len(g.photos) > 3:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(0, 0, 0, 150))
                p.drawRoundedRect(tr, 6, 6)
                p.setPen(QColor("#FFFFFF"))
                p.setFont(theme.ui_font(14, QFont.Weight.Bold))
                p.drawText(tr, Qt.AlignmentFlag.AlignCenter, f"+{len(g.photos) - 2}")
            x += t + 6
        x = r.left() + 10 + 3 * (t + 6) + 6
        right = r.right() - 10
        top = r.top() + 10
        pill = kind_pill(p, x, top, g.kind)
        f = theme.ui_font(12)
        p.setFont(f)
        p.setPen(QColor(theme.MUTED))
        p.drawText(QRectF(pill.right() + 8, top, right - pill.right() - 8, 20),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, fmt_bytes(g.reclaimable_bytes))
        p.setFont(theme.ui_font(13, QFont.Weight.DemiBold))
        p.setPen(QColor("#FFFFFF" if selected else theme.TEXT))
        fm = QFontMetrics(p.font())
        p.drawText(QRectF(x, top + 24, right - x, 20), Qt.AlignmentFlag.AlignVCenter,
                   fm.elidedText(plural(len(g.photos), "photo"), Qt.TextElideMode.ElideRight, int(right - x)))
        n = self.results.marked_in(g)
        p.setFont(f)
        fm = QFontMetrics(f)
        if n:
            p.setPen(QColor(theme.DANGER))
            text = f"{n} to remove"
        else:
            p.setPen(QColor(theme.FAINT))
            text = "Nothing selected" if g.kind == "similar" else "All kept"
        p.drawText(QRectF(x, top + 44, right - x, 18), Qt.AlignmentFlag.AlignVCenter,
                   fm.elidedText(text, Qt.TextElideMode.ElideRight, int(right - x)))
        p.restore()


class GroupList(QListView):
    def __init__(self, results, parent=None):
        super().__init__(parent)
        self.results = results
        self.model_ = GroupModel(results, self)
        self.setModel(self.model_)
        self.setItemDelegate(GroupDelegate(self, results, self))
        self.setUniformItemSizes(True)
        self.setMouseTracking(True)
        self.setLayoutMode(QListView.LayoutMode.Batched)
        self.setBatchSize(100)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.verticalScrollBar().setSingleStep(28)
        self.setAccessibleName("Duplicate groups")
        self._repaint = QTimer(self)
        self._repaint.setSingleShot(True)
        self._repaint.setInterval(30)
        self._repaint.timeout.connect(self.viewport().update)

    def on_loaded(self, key) -> None:
        if key[0] == "dup" and key[2] == LIST_THUMB and not self._repaint.isActive():
            self._repaint.start()


# --------------------------------------------------------------------------- photo cards


class ThumbBox(QWidget):
    """A photo thumbnail, letterboxed, with the Keep ribbon and a similarity pill."""

    def __init__(self, size_key: int = CARD_THUMB, parent=None):
        super().__init__(parent)
        self.size_key = size_key
        self.loader = None
        self.path = ""
        self.ribbon = ""
        self.pill = ""
        self.removing = False
        self.setMinimumSize(120, 90)

    def key(self):
        return ("dup", self.path, self.size_key)

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        r = QRectF(self.rect())
        pm = self.loader.get(self.key()) if self.loader is not None and self.path else None
        if pm is None and self.loader is not None and self.size_key != CARD_THUMB:
            pm = self.loader.peek(("dup", self.path, CARD_THUMB))      # sharper one still loading
        draw_thumb(p, r, pm, 8, fit=True, bg="#0B0D11")
        if pm is None:
            ic = svg_pixmap("photos", "#3A404C", 36)
            p.drawPixmap(int(r.center().x() - 18), int(r.center().y() - 18), ic)
        if self.removing:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(20, 8, 10, 110))
            p.drawRoundedRect(r, 8, 8)
            draw_pill(p, 10, r.bottom() - 30, "Will be removed", theme.DANGER_BG, theme.DANGER, px=12, h=22)
        if self.ribbon:
            draw_pill(p, 10, 10, self.ribbon, "#2E9E64", "#FFFFFF", px=12, h=22, max_w=r.width() - 20)
        if self.pill:
            draw_pill(p, r.right() - 10, 10, self.pill, "#D90F1115", theme.TEXT, px=11, bold=False, right=True, h=22)
        p.end()


class PhotoCard(QFrame):
    keepToggled = Signal(str, bool)
    clicked = Signal(str)
    opened = Signal(str)

    def __init__(self, big: bool = False, parent=None):
        super().__init__(parent)
        self.setObjectName("photoCard")
        self.big = big
        self.photo = None
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 8, 8, 10)
        v.setSpacing(6)
        self.thumb = ThumbBox(COMPARE_THUMB if big else CARD_THUMB)
        if big:
            self.thumb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        v.addWidget(self.thumb, 1 if big else 0)
        info = QVBoxLayout()
        info.setContentsMargins(4, 2, 4, 0)
        info.setSpacing(2)
        self.name = ElideLabel()
        self.name.setStyleSheet("font-weight: 600;")
        self.folder = ElideLabel("", "faint", Qt.TextElideMode.ElideMiddle)
        self.meta = ElideLabel("", "muted")
        self.when = ElideLabel("", "muted")
        self.sharp = ElideLabel("", "muted")
        for w in (self.name, self.folder, self.meta, self.when, self.sharp):
            info.addWidget(w)
        v.addLayout(info)
        self.keep = QCheckBox("Keep")
        self.keep.toggled.connect(self._toggled)
        self.open_btn = button("Open", "link", tip="Open in your photo viewer (or double-click the photo)")
        self.open_btn.clicked.connect(lambda: self.photo is not None and self.opened.emit(self.photo.path))
        v.addLayout(_hbox(self.keep, None, self.open_btn, margins=(4, 2, 4, 0)))

    def set_photo(self, photo, keep: bool, best_sharp: float, loader, picked: bool = False,
                  similar: bool = False) -> None:
        self.photo = photo
        self.thumb.loader = loader
        self.thumb.path = photo.path
        self.thumb.pill = similarity_text(photo) if not photo.keep else ""
        word = "Best shot" if similar else "Keep"
        self.thumb.ribbon = (f"{word} · " + ", ".join(photo.reasons)) if photo.keep and photo.reasons else (
            word if photo.keep else "")
        self.name.set_full_text(os.path.basename(photo.path))
        self.folder.set_full_text(os.path.dirname(photo.path))
        self.meta.set_full_text(f"{photo.width:,} × {photo.height:,} · {fmt_bytes(photo.size)}")
        date = fmt_date(photo.taken) or (fmt_date(photo.mtime) + " (file date)" if photo.mtime else "")
        self.when.set_full_text(date or "No date")
        sharp = sharpness_hint(photo.sharpness, best_sharp)
        self.sharp.set_full_text(f"Sharpness: {sharp.lower()}" if sharp else "")
        self.sharp.setStyleSheet(f"color: {GREEN_TEXT};" if sharp == "Sharpest" else "")
        self.keep.blockSignals(True)
        self.keep.setChecked(keep)
        self.keep.blockSignals(False)
        self.keep.setAccessibleName(f"Keep {os.path.basename(photo.path)}")
        self.setAccessibleName(f"{os.path.basename(photo.path)}, {self.meta.full_text()}, "
                               f"{'suggested keeper' if photo.keep else similarity_text(photo)}")
        self.set_picked(picked)
        self._sync()

    def set_keep(self, keep: bool) -> None:
        self.keep.blockSignals(True)
        self.keep.setChecked(keep)
        self.keep.blockSignals(False)
        self._sync()

    def set_picked(self, picked: bool) -> None:
        self.setProperty("picked", "true" if picked else "false")
        theme.repolish(self)

    def _toggled(self, on: bool) -> None:
        self._sync()
        if self.photo is not None:
            self.keepToggled.emit(self.photo.path, on)

    def _sync(self) -> None:
        removing = not self.keep.isChecked()
        self.thumb.removing = removing
        self.setProperty("state", "remove" if removing else "keep")
        theme.repolish(self)
        self.thumb.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.photo is not None:
            self.clicked.emit(self.photo.path)
        super().mousePressEvent(e)

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.photo is not None:
            self.opened.emit(self.photo.path)
        super().mouseDoubleClickEvent(e)


# --------------------------------------------------------------------------- the selected group


class DetailPanel(QWidget):
    INFO_H = 158                     # card height below the thumbnail

    def __init__(self, results, parent=None):
        super().__init__(parent)
        self.results = results
        self.group = None
        self.cards: list[PhotoCard] = []
        self.picks: list[str] = []
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 18, 24, 12)
        v.setSpacing(12)
        self.kind = label("")
        self.title = label("", "h2b")
        self.sub = ElideLabel("", "muted")
        tv = QVBoxLayout()
        tv.setSpacing(2)
        tv.addLayout(_hbox(self.kind, self.title, None, spacing=10))
        tv.addWidget(self.sub)
        self.keep_all = button("Keep all", tip="Keep every photo in this group")
        self.keep_best = button("Keep best only", tip="Keep the suggested photo, remove the others in this group")
        self.compare = button("Compare", icon="show", tip="Show two photos side by side at full size")
        self.compare.setCheckable(True)
        self.keep_all.clicked.connect(lambda: self.results.set_group_keep(self.group, "all"))
        self.keep_best.clicked.connect(lambda: self.results.set_group_keep(self.group, "best"))
        self.compare.toggled.connect(self._compare_toggled)
        top = QHBoxLayout()
        top.setSpacing(8)
        top.addLayout(tv, 1)
        for b in (self.keep_all, self.keep_best, self.compare):
            top.addWidget(b, 0, Qt.AlignmentFlag.AlignTop)
        v.addLayout(top)
        self.hint = QFrame()
        self.hint.setObjectName("hint")
        hh = QHBoxLayout(self.hint)
        hh.setContentsMargins(12, 9, 12, 9)
        self.hint_text = label("These are <b>different photos</b> taken moments apart, not copies. Nothing is "
                               "selected for removal: untick <b>Keep</b> only on the ones you don't want.", wrap=True)
        self.hint_text.setTextFormat(Qt.TextFormat.RichText)
        hh.addWidget(self.hint_text)
        v.addWidget(self.hint)
        self.tip = label("Untick Keep to remove a photo · click two photos, then Compare · double-click to open",
                         "faint")
        v.addWidget(self.tip)

        self.stack = QStackedWidget()
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.grid_host = QWidget()
        self.grid_host.setObjectName("content")
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 0, 4, 0)
        self.grid.setSpacing(14)
        self.scroll.setWidget(self.grid_host)
        self.stack.addWidget(self.scroll)

        cmp_w = QWidget()
        ch = QHBoxLayout(cmp_w)
        ch.setContentsMargins(0, 0, 0, 0)
        ch.setSpacing(14)
        self.cmp_combos: list[QComboBox] = []
        self.cmp_cards: list[PhotoCard] = []
        for side in ("Left", "Right"):
            col = QVBoxLayout()
            col.setSpacing(8)
            cb = QComboBox()
            cb.setAccessibleName(f"{side} photo to compare")
            cb.currentIndexChanged.connect(lambda _i, s=len(self.cmp_combos): self._cmp_pick(s))
            card = PhotoCard(big=True)
            card.keepToggled.connect(self.results.set_keep)
            card.opened.connect(self.results.open_photo)
            col.addWidget(cb)
            col.addWidget(card, 1)
            ch.addLayout(col, 1)
            self.cmp_combos.append(cb)
            self.cmp_cards.append(card)
        self.stack.addWidget(cmp_w)
        v.addWidget(self.stack, 1)
        self.empty = label("Pick a group on the left.", "muted")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(self.empty, 1)
        self._cols = 0
        self.set_group(None)

    # ---- data ----
    def set_group(self, group) -> None:
        same = self.group is not None and group is not None and self.group.keeper.path == group.keeper.path
        self.group = group
        has = group is not None
        for w in (self.kind, self.title, self.sub, self.keep_all, self.keep_best, self.compare, self.tip,
                  self.stack):
            w.setVisible(has)
        self.hint.setVisible(has and group.kind == "similar")
        self.empty.setVisible(not has)
        if not has:
            self._clear_cards()
            return
        paths = [p.path for p in group.photos]
        self.picks = [p for p in self.picks if p in paths] if same else []
        bg, fg = KIND_COLORS[group.kind]
        self.kind.setText(KIND_LABEL[group.kind])
        self.kind.setStyleSheet(f"background: {bg}; color: {fg}; border-radius: 10px; padding: 2px 9px;"
                                "font-size: 12px; font-weight: 600;")
        self.title.setText(plural(len(group.photos), "photo"))
        self._build_cards()
        self.refresh_counts()
        self._fill_compare()
        self.compare.setEnabled(len(group.photos) >= 2)

    def refresh_counts(self) -> None:
        g = self.group
        if g is None:
            return
        marked = [p for p in g.photos if not self.results.keep_state(g, p)]
        kept = len(g.photos) - len(marked)
        freed = sum(p.size for p in marked)
        if marked:
            self.sub.set_full_text(f"Keeping {kept} · removing {len(marked)} ({fmt_bytes(freed)}) · "
                             f"folder {os.path.dirname(g.keeper.path)}")
        else:
            self.sub.set_full_text(f"Keeping all {len(g.photos)} · up to {fmt_bytes(g.reclaimable_bytes)} can be freed · "
                             f"folder {os.path.dirname(g.keeper.path)}")
        for c in self.cards + self.cmp_cards:
            if c.photo is not None:
                c.set_keep(self.results.keep_state(g, c.photo))

    def _clear_cards(self) -> None:
        for c in self.cards:
            self.grid.removeWidget(c)
            c.hide()
            c.deleteLater()
        self.cards = []

    def _build_cards(self) -> None:
        g = self.group
        best = _best_sharp(g)
        loader = self.results.loader
        old = self.cards
        self.cards = []
        for i, ph in enumerate(g.photos):
            c = old[i] if i < len(old) else None
            if c is None:
                c = PhotoCard()
                c.keepToggled.connect(self.results.set_keep)
                c.clicked.connect(self._pick)
                c.opened.connect(self.results.open_photo)
            c.set_photo(ph, self.results.keep_state(g, ph), best, loader, ph.path in self.picks,
                        similar=g.kind == "similar")
            self.cards.append(c)
        for c in old[len(g.photos):]:
            self.grid.removeWidget(c)
            c.hide()
            c.deleteLater()
        self._cols = 0
        self._relayout()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._relayout()

    def _relayout(self) -> None:
        if not self.cards:
            return
        w = max(200, self.scroll.viewport().width() - 4)
        hgt = max(200, self.scroll.viewport().height())
        n = len(self.cards)
        info = self.INFO_H
        best = None
        for c in range(1, min(n, 5) + 1):          # biggest cards that still show the whole group
            cell = min(460, (w - (c - 1) * 14) // c)
            if cell < 170 and c > 1:
                break
            rows = -(-n // c)
            total = rows * (int(cell * 0.72) + info) + (rows - 1) * 14
            score = (total <= hgt, cell if total <= hgt else -total)
            if best is None or score > best[0]:
                best = (score, c, cell)
        _score, cols, cell = best
        th = int(cell * 0.72)
        for c in self.cards:
            c.setFixedWidth(cell)
            c.thumb.setFixedHeight(th)
        if cols == self._cols:
            return
        self._cols = cols
        while self.grid.count():
            self.grid.takeAt(0)
        for i, c in enumerate(self.cards):
            self.grid.addWidget(c, i // cols, i % cols, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        for col in range(6):
            self.grid.setColumnStretch(col, 0)
        self.grid.setColumnStretch(cols, 1)
        self.grid.setRowStretch(-(-n // cols), 1)

    def on_loaded(self, key) -> None:
        if key[0] != "dup":
            return
        for c in self.cards + self.cmp_cards:
            if c.photo is not None and c.photo.path == key[1]:
                c.thumb.update()

    # ---- compare ----
    def _pick(self, path: str) -> None:
        if path in self.picks:
            self.picks.remove(path)
        else:
            self.picks.append(path)
            self.picks = self.picks[-2:]
        for c in self.cards:
            c.set_picked(c.photo.path in self.picks)
        self._fill_compare()

    def _compare_toggled(self, on: bool) -> None:
        self.stack.setCurrentIndex(1 if on else 0)
        self.compare.setText("Back to all photos" if on else "Compare")
        if on:
            self._fill_compare()

    def compare_paths(self) -> list[str]:
        g = self.group
        if g is None:
            return []
        paths = [p.path for p in g.photos]
        picks = [p for p in self.picks if p in paths]
        for p in paths:
            if len(picks) >= 2:
                break
            if p not in picks:
                picks.append(p)
        return picks[:2]

    def _fill_compare(self) -> None:
        g = self.group
        if g is None:
            return
        picks = self.compare_paths()
        for side, (cb, path) in enumerate(zip(self.cmp_combos, picks)):
            cb.blockSignals(True)
            cb.clear()
            for ph in g.photos:
                tag = " (suggested keep)" if ph.keep else ""
                cb.addItem(f"{os.path.basename(ph.path)}{tag} · {os.path.dirname(ph.path)}", ph.path)
            cb.setCurrentIndex(max(0, cb.findData(path)))
            cb.blockSignals(False)
            self._cmp_pick(side)

    def _cmp_pick(self, side: int) -> None:
        g = self.group
        if g is None:
            return
        path = self.cmp_combos[side].currentData()
        ph = next((p for p in g.photos if p.path == path), None)
        if ph is None:
            return
        best = _best_sharp(g)
        self.cmp_cards[side].set_photo(ph, self.results.keep_state(g, ph), best, self.results.loader,
                                       similar=g.kind == "similar")


# --------------------------------------------------------------------------- toast


class Toast(QFrame):
    undoClicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("toast")
        h = QHBoxLayout(self)
        h.setContentsMargins(16, 10, 10, 10)
        h.setSpacing(14)
        ic = label()
        ic.setPixmap(svg_pixmap("check", "#8FE0B0", 18))
        h.addWidget(ic)
        self.text = label("")
        self.text.setStyleSheet("font-weight: 600;")
        h.addWidget(self.text, 1)
        self.undo = button("Undo")
        self.undo.setStyleSheet(f"QPushButton {{ background: transparent; border: 1px solid #6A9FF8; color: #CFE0FF;"
                                f" min-height: 30px; font-weight: 600; }} QPushButton:hover {{ background: #2A4470; }}")
        self.undo.clicked.connect(self.undoClicked)
        self.close_btn = button("✕", tip="Dismiss")
        self.close_btn.setAccessibleName("Dismiss")
        self.close_btn.setStyleSheet("QPushButton { background: transparent; border: none; min-height: 30px;"
                                     " padding: 0 8px; color: #CFE0FF; }")
        self.close_btn.clicked.connect(self.hide)
        h.addWidget(self.undo)
        h.addWidget(self.close_btn)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        self.hide()

    def show_message(self, text: str, undo: bool = True, seconds: int = 30) -> None:
        self.text.setText(text)
        self.undo.setVisible(undo)
        self.adjustSize()
        self.show()
        self.raise_()
        if seconds:
            self._timer.start(seconds * 1000)
        if self.parentWidget() is not None and hasattr(self.parentWidget(), "place_toast"):
            self.parentWidget().place_toast()


# --------------------------------------------------------------------------- the view


class ResultsView(QWidget):
    regroupRequested = Signal(float, object)        # sensitivity, time window (seconds or None)
    actRequested = Signal(object)                   # DupAction
    actCancelRequested = Signal()
    newCheckRequested = Signal()
    undoRequested = Signal()
    moveFolderRequested = Signal()                  # ask the page for a "Move to folder" target

    REGROUP_DELAY_MS = 450

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.result: Optional[DupResult] = None
        self.manual: dict[str, bool] = {}           # path -> keep (only ticks the user or a button set)
        self.loader = None
        self.root = ""
        self.blocked_reason = ""
        self.acting = False
        self.move_to = ""
        self.filter_kind: Optional[str] = None
        self.sort = "space"
        self.regrouping = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        head = QWidget()
        head.setObjectName("content")
        hv = QVBoxLayout(head)
        hv.setContentsMargins(28, 20, 28, 14)
        hv.setSpacing(12)
        tv = QVBoxLayout()
        tv.setSpacing(3)
        self.title = label("", "h1")
        self.summary = label("", "summary")
        self.detail = ElideLabel("", "faint", Qt.TextElideMode.ElideMiddle)
        tv.addWidget(self.title)
        tv.addWidget(self.summary)
        tv.addWidget(self.detail)
        self.new_check = button("New check", icon="refresh", tip="Change the folder or level and check again")
        self.new_check.clicked.connect(self.newCheckRequested)

        # how close / time window: change the groups without rescanning
        knobs = QGridLayout()
        knobs.setHorizontalSpacing(8)
        knobs.setVerticalSpacing(8)
        self.sens_label = label("How close", "label")
        self.sens = QSlider(Qt.Orientation.Horizontal)
        self.sens.setRange(0, 100)
        self.sens.setFixedWidth(170)
        self.sens.setAccessibleName("How close a match must be")
        self.sens.setToolTip("Left: only very close matches. Right: looser, more groups to check. "
                             "The groups update without rescanning.")
        self.sens_label.setBuddy(self.sens)
        self.sens_word = label("", "muted")
        self.sens_word.setMinimumWidth(120)
        self.sens_word.setStyleSheet(f"color: {theme.LINK}; font-weight: 600;")
        knobs.addWidget(self.sens_label, 0, 0)
        knobs.addWidget(label("Very close", "faint"), 0, 1)
        knobs.addWidget(self.sens, 0, 2)
        knobs.addWidget(label("Looser", "faint"), 0, 3)
        knobs.addWidget(self.sens_word, 0, 4)
        self.window_label = label("Taken within", "label")
        self.window = QComboBox()
        self.window.setAccessibleName("Only group similar shots taken within")
        self.window.setToolTip("Only group similar shots taken this close together in time")
        for text, secs in TIME_WINDOWS:
            self.window.addItem(text, secs)
        self.window.setMinimumWidth(140)
        self.window_label.setBuddy(self.window)
        knobs.addWidget(self.window_label, 1, 0)
        knobs.addWidget(self.window, 1, 1, 1, 3, Qt.AlignmentFlag.AlignLeft)

        top = QHBoxLayout()
        top.setSpacing(24)
        top.addLayout(tv, 1)
        top.addLayout(knobs)
        top.addWidget(self.new_check, 0, Qt.AlignmentFlag.AlignTop)
        hv.addLayout(top)

        tools = QHBoxLayout()
        tools.setSpacing(8)
        self.chip_group = QButtonGroup(self)
        self.chip_group.setExclusive(True)
        self.chips: dict[Optional[str], QPushButton] = {}
        for kind, text in ((None, "All"), ("exact", "Exact copies"), ("near", "Near duplicates"),
                           ("similar", "Similar shots")):
            b = QPushButton(text)
            b.setProperty("chip", "true")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            b.clicked.connect(lambda _c=False, k=kind: self.set_filter(k))
            self.chip_group.addButton(b)
            self.chips[kind] = b
            tools.addWidget(b)
        self.chips[None].setChecked(True)
        tools.addStretch(1)
        sl = label("Sort", "label")
        self.sort_box = QComboBox()
        self.sort_box.setAccessibleName("Sort groups by")
        self.sort_box.setMinimumWidth(150)
        for key, text in SORTS:
            self.sort_box.addItem(text, key)
        sl.setBuddy(self.sort_box)
        self.sort_box.currentIndexChanged.connect(lambda _i: self.set_sort(self.sort_box.currentData()))
        tools.addWidget(sl)
        tools.addWidget(self.sort_box)
        hv.addLayout(tools)
        outer.addWidget(head)
        line = QFrame()
        line.setObjectName("hr")
        outer.addWidget(line)

        self.body = QStackedWidget()
        split = QWidget()
        sh = QHBoxLayout(split)
        sh.setContentsMargins(0, 0, 0, 0)
        sh.setSpacing(0)
        pane = QFrame()
        pane.setObjectName("groupPane")
        pane.setFixedWidth(372)
        pv = QVBoxLayout(pane)
        pv.setContentsMargins(6, 10, 6, 6)
        pv.setSpacing(6)
        self.list_caption = label("", "faint")
        self.list_caption.setContentsMargins(10, 0, 0, 0)
        pv.addWidget(self.list_caption)
        self.groups = GroupList(self)
        self.groups.selectionModel().currentChanged.connect(lambda cur, _prev: self._current_changed(cur))
        pv.addWidget(self.groups, 1)
        self.list_empty = label("No groups of this kind.", "muted")
        self.list_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pv.addWidget(self.list_empty, 1)
        sh.addWidget(pane)
        self.panel = DetailPanel(self)
        sh.addWidget(self.panel, 1)
        self.body.addWidget(split)
        empty = QWidget()
        ev = QVBoxLayout(empty)
        ev.setContentsMargins(40, 40, 40, 40)
        ev.addStretch(1)
        et = label("No duplicates found", "h1")
        et.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_text = label("", "muted", wrap=True)
        self.empty_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ev.addWidget(et)
        ev.addWidget(self.empty_text)
        ev.addStretch(2)
        self.body.addWidget(empty)
        outer.addWidget(self.body, 1)

        # ---- bottom action bar ----
        bar = QFrame()
        bar.setObjectName("actionBar")
        bh = QHBoxLayout(bar)
        bh.setContentsMargins(28, 12, 28, 12)
        bh.setSpacing(18)
        lv = QVBoxLayout()
        lv.setSpacing(4)
        self.sel_label = label("", "h2b")
        lv.addWidget(self.sel_label)
        self.auto_all = button("Auto-select extras in all groups", "link",
                               tip="Keep the suggested photo of every group and select the rest for removal")
        self.auto_all.clicked.connect(lambda: self.select_extras(None))
        self.by_kind = button("Only one kind ▾", "link", tip="Select extras only in groups of one kind")
        menu = QMenu(self.by_kind)
        self.kind_actions = {}
        for kind in ("exact", "near", "similar"):
            a = menu.addAction(f"Only {KIND_LABEL[kind].lower()}")
            a.triggered.connect(lambda _c=False, k=kind: self.select_extras({k}, exclusive=True))
            self.kind_actions[kind] = a
        self.by_kind.setMenu(menu)
        self.by_kind.setStyleSheet("QPushButton::menu-indicator { image: none; width: 0; }")
        self.clear_sel = button("Clear selection", "link", tip="Keep everything (nothing selected for removal)")
        self.clear_sel.clicked.connect(self.clear_selection)
        dot = lambda: label("·", "faint")  # noqa: E731
        lv.addLayout(_hbox(self.auto_all, dot(), self.by_kind, dot(), self.clear_sel, None, spacing=8))
        bh.addLayout(lv, 1)
        mv = QVBoxLayout()
        mv.setSpacing(4)
        self.mode_group = QButtonGroup(self)
        self.recycle = QRadioButton("Send to Recycle Bin")
        self.move = QRadioButton("Move to folder…")
        for rb in (self.recycle, self.move):
            rb.setAccessibleName(rb.text().replace("…", ""))
            self.mode_group.addButton(rb)
            mv.addWidget(rb)
        self.recycle.setChecked(True)
        self.move_label = ElideLabel("", "faint", Qt.TextElideMode.ElideMiddle)
        self.move_label.setFixedWidth(220)
        mv.addWidget(self.move_label)
        self.move.clicked.connect(self._move_clicked)
        self.recycle.toggled.connect(lambda _c: self.update_counts())
        bh.addLayout(mv)
        self.act_btn = button("Remove", "primary", icon="trash")
        self.act_btn.setMinimumHeight(46)
        self.act_btn.setMinimumWidth(260)
        self.act_btn.setStyleSheet("font-size: 15px;")
        self.act_btn.clicked.connect(self.request_act)
        bh.addWidget(self.act_btn)
        self.act_box = QWidget()
        self.act_box.setFixedWidth(300)
        av = QVBoxLayout(self.act_box)
        av.setContentsMargins(0, 0, 0, 0)
        av.setSpacing(6)
        self.act_bar = QProgressBar()
        self.act_bar.setRange(0, 0)
        self.act_bar.setAccessibleName("Progress")
        self.act_text = label("Starting…", "faint")
        self.act_cancel = button("Cancel")
        self.act_cancel.clicked.connect(self.actCancelRequested)
        av.addWidget(self.act_bar)
        av.addLayout(_hbox(self.act_text, None, self.act_cancel))
        self.act_box.setVisible(False)
        bh.addWidget(self.act_box)
        outer.addWidget(bar)
        self.action_bar = bar

        self.toast = Toast(self)

        self._regroup_timer = QTimer(self)
        self._regroup_timer.setSingleShot(True)
        self._regroup_timer.setInterval(self.REGROUP_DELAY_MS)
        self._regroup_timer.timeout.connect(self._emit_regroup)
        self.sens.valueChanged.connect(self._sens_changed)
        self.window.currentIndexChanged.connect(lambda _i: self._regroup_timer.start())

    # ------------------------------------------------------------------ keep state
    def keep_state(self, group, photo) -> bool:
        v = self.manual.get(photo.path)
        if v is not None:
            return v
        return True if group.kind == "similar" else bool(photo.keep)

    def marked_in(self, group) -> int:
        return sum(1 for p in group.photos if not self.keep_state(group, p))

    def removal(self) -> list:
        """(group, photo) for every photo selected for removal, in all groups (not only the shown ones)."""
        if self.result is None:
            return []
        return [(g, p) for g in self.result.groups for p in g.photos if not self.keep_state(g, p)]

    def removal_paths(self) -> list[str]:
        return [p.path for _g, p in self.removal()]

    def set_keep(self, path: str, keep: bool) -> None:
        self.manual[path] = keep
        self._selection_changed()

    def set_group_keep(self, group, how: str) -> None:
        if group is None:
            return
        for p in group.photos:
            self.manual[p.path] = True if how == "all" else bool(p.keep)
        self._selection_changed()

    def select_extras(self, kinds: Optional[set] = None, exclusive: bool = False) -> None:
        """Keep the suggested photo and select the rest, in groups of these kinds (None = all groups).
        exclusive: keep everything in the groups of other kinds."""
        if self.result is None:
            return
        for g in self.result.groups:
            if kinds is None or g.kind in kinds:
                for p in g.photos:
                    self.manual[p.path] = bool(p.keep)
            elif exclusive:
                for p in g.photos:
                    self.manual[p.path] = True
        self._selection_changed()

    def clear_selection(self) -> None:
        if self.result is None:
            return
        for g in self.result.groups:
            for p in g.photos:
                self.manual[p.path] = True
        self._selection_changed()

    def _selection_changed(self) -> None:
        self.groups.model_.refresh()
        self.panel.refresh_counts()
        self.update_counts()

    # ------------------------------------------------------------------ data
    def set_loader(self, loader) -> None:
        if self.loader is loader:
            return
        if self.loader is not None:
            for slot in (self.groups.on_loaded, self.panel.on_loaded):
                try:
                    self.loader.loaded.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        self.loader = loader
        if loader is not None:
            loader.loaded.connect(self.groups.on_loaded)
            loader.loaded.connect(self.panel.on_loaded)

    def load(self, result: DupResult, root: str) -> None:
        """A fresh scan result: forget ticks, reset filters, select the first group."""
        self.result = result
        self.root = root
        self.manual.clear()
        self.toast.hide()
        self.panel.compare.setChecked(False)
        o = result.options
        self.sens.blockSignals(True)
        self.sens.setValue(int(round(o.sensitivity * 100)))
        self.sens.blockSignals(False)
        self.window.blockSignals(True)
        i = next((k for k, (_t, s) in enumerate(TIME_WINDOWS) if s == o.time_window_s), 1)
        self.window.setCurrentIndex(i)
        self.window.blockSignals(False)
        sim = o.level == "similar"
        self.window.setVisible(sim)
        self.window_label.setVisible(sim)
        self.sens.setEnabled(o.level != "exact")
        self.sens.setToolTip("" if o.level != "exact" else "Exact copies are always identical")
        self._update_sens_word()
        self.filter_kind = None
        self.chips[None].setChecked(True)
        name = os.path.basename(root.rstrip("/\\")) or root
        self.title.setText(f"Duplicates in {name}")
        level = {"exact": "Exact copies", "near": "Exact copies and near duplicates",
                 "similar": "Copies, near duplicates and similar shots"}[o.level]
        dur = _fmt_secs(result.seconds)
        stopped = " · stopped early, so some groups may be missing" if result.cancelled else ""
        errors = int(getattr(result, "errors", 0) or 0)
        if errors:
            stopped += f" · {plural(errors, 'file')} couldn't be read (see the log)"
        self.detail.set_full_text(f"Checked {fmt_int(result.scanned)} photos in {root}{' in ' + dur if dur else ''} · "
                            f"{level}{stopped}")
        self._refill(select_first=True)

    def apply_regroup(self, result: DupResult) -> None:
        """New groups from the same scan: keep the user's ticks for photos still in a group,
        and stay on the group that was selected if it still exists."""
        cur = self.current_group()
        cur_paths = {p.path for p in cur.photos} if cur is not None else set()
        self.result = result
        present = {p.path for g in result.groups for p in g.photos}
        self.manual = {k: v for k, v in self.manual.items() if k in present}
        self._refill(select_paths=cur_paths)

    def remove_paths(self, gone: set) -> None:
        """Photos were recycled/moved: take them out of the groups."""
        if self.result is None:
            return
        cur = self.current_group()
        cur_paths = {p.path for p in cur.photos} if cur is not None else set()
        self.result = without_paths(self.result, gone)
        for p in gone:
            self.manual.pop(p, None)
        self._refill(select_paths=cur_paths - set(gone), keep_row=True)

    def restore(self, result: DupResult, manual: dict) -> None:
        self.result = result
        self.manual = dict(manual)
        self._refill(select_paths=set())

    def _refill(self, select_first: bool = False, select_paths: Optional[set] = None, keep_row: bool = False) -> None:
        r = self.result
        old_row = self.groups.currentIndex().row()
        groups = list(r.groups) if r is not None else []
        counts = {k: sum(1 for g in groups if g.kind == k) for k in ("exact", "near", "similar")}
        self.chips[None].setText(f"All  {fmt_int(len(groups))}")
        for k in ("exact", "near", "similar"):
            self.chips[k].setText(f"{KIND_LABEL[k]}  {fmt_int(counts[k])}")
            self.chips[k].setVisible(counts[k] > 0 or self.filter_kind == k
                                     or (r is not None and _level_includes(r.options.level, k)))
            self.kind_actions[k].setEnabled(counts[k] > 0)
            self.kind_actions[k].setText(f"Only {KIND_LABEL[k].lower()} ({plural(counts[k], 'group')})")
        extra = sum(len(g.photos) - 1 for g in groups)
        freed = sum(g.reclaimable_bytes for g in groups)
        self.summary.setText(f"{plural(len(groups), 'group')} · {plural(extra, 'extra copy', 'extra copies')} · "
                             f"{fmt_bytes(freed)} can be freed")
        shown = [g for g in groups if self.filter_kind is None or g.kind == self.filter_kind]
        shown = sort_groups(shown, self.sort)
        self.groups.model_.set_groups(shown)
        self.body.setCurrentIndex(1 if not groups else 0)
        if not groups and r is not None:
            tips = []
            if r.options.level != "similar":
                tips.append("choose “Similar shots” to also find bursts and retakes")
            if r.options.level != "exact" and r.options.sensitivity < 0.9:
                tips.append("move “How close” towards Looser")
            self.empty_text.setText("FaceSort didn't find any copies in this folder." +
                                    (f" You could {' or '.join(tips)}." if tips else ""))
        self.list_empty.setVisible(not shown and bool(groups))
        self.groups.setVisible(bool(shown))
        self.list_caption.setText(f"{plural(len(shown), 'group')}"
                                  + (f" of {KIND_LABEL[self.filter_kind].lower()}" if self.filter_kind else "")
                                  + f" · sorted by {dict(SORTS)[self.sort].lower()}")
        row = -1
        if select_paths:
            row = next((i for i, g in enumerate(shown) if select_paths & {p.path for p in g.photos}), -1)
        if row < 0 and keep_row and shown:
            row = min(max(0, old_row), len(shown) - 1)
        if row < 0 and shown:
            row = 0
        if row >= 0:
            idx = self.groups.model_.index(row)
            self.groups.setCurrentIndex(idx)
            self.groups.scrollTo(idx)
            self.panel.set_group(shown[row])
        else:
            self.panel.set_group(None)
        self.update_counts()

    def current_group(self):
        idx = self.groups.currentIndex()
        return idx.data(GroupRole) if idx.isValid() else None

    def select_group(self, row: int) -> None:
        idx = self.groups.model_.index(row)
        if idx.isValid():
            self.groups.setCurrentIndex(idx)

    def _current_changed(self, cur) -> None:
        g = cur.data(GroupRole) if cur.isValid() else None
        if g is not self.panel.group:
            self.panel.set_group(g)

    def set_filter(self, kind: Optional[str]) -> None:
        self.filter_kind = kind
        self.chips[kind].setChecked(True)
        cur = self.current_group()
        self._refill(select_paths={p.path for p in cur.photos} if cur is not None else set())

    def set_sort(self, key: str) -> None:
        self.sort = key or "space"
        cur = self.current_group()
        self._refill(select_paths={p.path for p in cur.photos} if cur is not None else set())

    # ------------------------------------------------------------------ counts and actions
    def update_counts(self) -> None:
        sel = self.removal()
        n = len(sel)
        size = sum(p.size for _g, p in sel)
        self.sel_label.setText(f"Selected for removal: {plural(n, 'photo')} · {fmt_bytes(size)}")
        mode = "recycle" if self.recycle.isChecked() else "move"
        if mode == "recycle":
            self.act_btn.setText(f"Send {plural(n, 'photo')} to the Recycle Bin" if n else "Send to the Recycle Bin")
        else:
            self.act_btn.setText(f"Move {plural(n, 'photo')}" if n else "Move photos")
        self.move_label.set_full_text(self.move_to if mode == "move" else "Nothing is deleted permanently")
        ok = n > 0 and not self.acting and not self.blocked_reason and (mode == "recycle" or bool(self.move_to))
        self.act_btn.setEnabled(ok)
        self.act_btn.setToolTip(self.blocked_reason)
        has = self.result is not None and bool(self.result.groups) and not self.acting
        for w in (self.auto_all, self.by_kind, self.clear_sel):
            w.setEnabled(has)

    def set_blocked(self, reason: str) -> None:
        self.blocked_reason = reason
        self.update_counts()

    def _sens_changed(self, _v) -> None:
        self._update_sens_word()
        self._regroup_timer.start()

    def _update_sens_word(self) -> None:
        self.sens_word.setText(sensitivity_word(self.sens.value() / 100))

    def regroup_settings(self) -> tuple[float, Optional[float]]:
        sim = self.result is not None and self.result.options.level == "similar"
        tw = self.window.currentData() if sim else (self.result.options.time_window_s if self.result else 120.0)
        return self.sens.value() / 100, tw

    def _emit_regroup(self) -> None:
        if self.result is None:
            return
        s, tw = self.regroup_settings()
        self.regroupRequested.emit(s, tw)

    def set_regrouping(self, on: bool) -> None:
        self.regrouping = on
        if on:
            self.list_caption.setText("Updating groups…")

    def _move_clicked(self) -> None:
        if not self.move_to:
            self.moveFolderRequested.emit()
        self.update_counts()

    def set_move_to(self, folder: str) -> None:
        self.move_to = folder or ""
        if not self.move_to:
            self.recycle.setChecked(True)
        self.update_counts()

    def action(self) -> DupAction:
        mode = "recycle" if self.recycle.isChecked() else "move"
        return DupAction(mode=mode, move_to=self.move_to if mode == "move" else "", paths=self.removal_paths())

    def confirm_text(self, action: DupAction) -> tuple[str, str, str]:
        sel = self.removal()
        n = len(sel)
        size = fmt_bytes(sum(p.size for _g, p in sel))
        groups = {id(g) for g, _p in sel}
        none_kept = [g for g in self.result.groups if g.photos and all(not self.keep_state(g, p) for p in g.photos)]
        similar = sum(1 for g, _p in sel if g.kind == "similar")
        if action.mode == "recycle":
            title = f"Send {plural(n, 'photo')} to the Recycle Bin?"
            body = (f"{plural(n, 'photo')} ({size}) from {plural(len(groups), 'group')} go to the Windows Recycle "
                    "Bin. <b>Nothing is deleted permanently.</b> To undo, open the Recycle Bin, select the photos "
                    "and choose <i>Restore</i>. FaceSort also keeps a list of every file it moved.")
            ok = "Send to Recycle Bin"
        else:
            title = f"Move {plural(n, 'photo')}?"
            body = (f"{plural(n, 'photo')} ({size}) from {plural(len(groups), 'group')} are moved to<br>"
                    f"<b>{action.move_to}</b><br>keeping their subfolders. <b>Nothing is deleted.</b> You can undo "
                    "this right after (Undo puts every photo back where it was).")
            ok = "Move photos"
        warn = []
        if none_kept:
            warn.append(f"In {plural(len(none_kept), 'group')} no photo is ticked Keep, so every copy there goes.")
        if similar:
            warn.append(f"{plural(similar, 'photo is', 'photos are')} from Similar shots: those are different "
                        "photos, not copies.")
        if warn:
            body += "<br><br><span style='color:%s'>%s</span>" % (theme.AMBER_LINK, "<br>".join(warn))
        return title, body, ok

    def confirm(self, action: DupAction) -> bool:
        title, body, ok = self.confirm_text(action)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("FaceSort – " + title)
        box.setText(f"<b>{title}</b>")
        box.setInformativeText(body)
        yes = box.addButton(ok, QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(yes)
        box.exec()
        return box.clickedButton() is yes

    def request_act(self) -> bool:
        if not self.act_btn.isEnabled():
            return False
        action = self.action()
        if not action.paths or not self.confirm(action):
            return False
        self.actRequested.emit(action)
        return True

    def set_acting(self, on: bool, text: str = "Starting…") -> None:
        self.acting = on
        self.act_btn.setVisible(not on)
        self.act_box.setVisible(on)
        self.act_bar.setRange(0, 0)
        self.act_text.setText(text)
        self.act_cancel.setEnabled(True)
        for w in (self.groups, self.panel, self.sens, self.window, self.recycle, self.move, self.new_check):
            w.setEnabled(not on)
        if not on and self.result is not None:
            self.sens.setEnabled(self.result.options.level != "exact")
        self.update_counts()

    def act_progress(self, p) -> None:
        if p.total:
            self.act_bar.setRange(0, 1000)
            self.act_bar.setValue(int(1000 * min(1.0, p.done / max(1, p.total))))
            self.act_text.setText(f"{fmt_int(p.done)} of {fmt_int(p.total)} photos")

    def open_photo(self, path: str) -> None:
        if path:
            open_path(path)

    # ------------------------------------------------------------------ toast placement
    def place_toast(self) -> None:
        t = self.toast
        if not t.isVisible():
            return
        t.adjustSize()
        w = min(max(t.sizeHint().width(), 420), self.width() - 80)
        t.resize(w, t.sizeHint().height())
        y = self.action_bar.geometry().top() - t.height() - 14
        t.move((self.width() - w) // 2 + 186, max(10, y))
        t.raise_()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.place_toast()


# --------------------------------------------------------------------------- helpers


def _best_sharp(group) -> float:
    """Sharpest in the group, or 0 (no hint) when every photo is equally sharp (identical copies)."""
    vals = {round(p.sharpness, 1) for p in group.photos}
    return max(vals) if len(vals) > 1 else 0.0


def _level_includes(level: str, kind: str) -> bool:
    return {"exact": {"exact"}, "near": {"exact", "near"}, "similar": {"exact", "near", "similar"}}[level].__contains__(kind)


def _fmt_secs(s: float) -> str:
    s = int(round(s or 0))
    if s <= 0:
        return ""
    if s < 60:
        return f"{s} s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m} min {s} s" if s else f"{m} min"
    h, m = divmod(m, 60)
    return f"{h} h {m} min"


def sort_groups(groups: list, key: str) -> list:
    if key == "copies":
        return sorted(groups, key=lambda g: (-len(g.photos), -g.reclaimable_bytes))
    if key == "folder":
        return sorted(groups, key=lambda g: (os.path.dirname(g.keeper.path).lower(), g.keeper.path.lower()))
    return sorted(groups, key=lambda g: -g.reclaimable_bytes)


def without_paths(result: DupResult, gone) -> DupResult:
    """The result with these photos taken out; groups left with one photo are dropped.
    If a group's suggested keeper went, the best remaining photo becomes the keeper."""
    gone = set(gone)
    if not gone:
        return result
    groups = []
    for g in result.groups:
        photos = [p for p in g.photos if p.path not in gone]
        if len(photos) == len(g.photos):
            groups.append(g)
            continue
        if len(photos) < 2:
            continue
        if not any(p.keep for p in photos):
            best = max(photos, key=lambda p: p.score)
            photos = [dataclasses.replace(p, keep=(p is best), similarity=1.0 if p is best else p.similarity)
                      for p in photos]
            photos.sort(key=lambda p: not p.keep)
        groups.append(dataclasses.replace(g, photos=photos,
                                          reclaimable_bytes=sum(p.size for p in photos if not p.keep)))
    return dataclasses.replace(result, groups=groups)
