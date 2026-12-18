"""Shared bits for the three "Find a person" steps: colours, step pills, match grids."""
from __future__ import annotations

import os
from typing import Callable, Optional

from PySide6.QtCore import QAbstractListModel, QModelIndex, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QLabel, QListView, QSizePolicy, QStyle,
                               QStyledItemDelegate, QWidget)

from ..config import IMAGE_EXTS
from . import theme
from .widgets import label, wrap_width

GREEN = "#5FD39A"
GREEN_TEXT = "#8FE0B0"
GREEN_BG = "#1C3A2A"
GREEN_BORDER = "#2E6B4A"
OK_BG = "#16301F"
OK_TEXT = "#BFF0D2"
AMBER = theme.AMBER_LINK
NO_BORDER = "#C46A6A"
NO_BG = "#3A1F1F"
NO_TEXT = "#F2C4C4"
RED = theme.DANGER
BAR_OFF = "#2A2F38"

STYLE = f"""
QFrame#dropZone {{ background: #131A26; border: 2px dashed #3A4A66; border-radius: 12px; }}
QFrame#dropZone[hover="true"] {{ background: #172238; border-color: {theme.ACCENT}; }}
QFrame#strengthCard, QFrame#statCard {{ background: {theme.PANEL}; border: 1px solid {theme.BORDER}; border-radius: 10px; }}
QFrame#successCard {{ background: {OK_BG}; border: 1px solid {GREEN_BORDER}; border-radius: 10px; }}
QFrame#successCard QLabel {{ color: {OK_TEXT}; }}
QPushButton[variant="success"] {{ background: {GREEN_BG}; border: 1px solid {GREEN_BORDER}; color: {theme.TEXT}; min-height: 34px; }}
QPushButton[variant="success"]:hover {{ background: #24493A; }}
QPushButton[variant="big"] {{ min-height: 44px; font-size: 15px; }}
QLabel[role="bignum"] {{ font-size: 30px; font-weight: 700; }}
QLabel[role="midnum"] {{ font-size: 20px; font-weight: 700; }}
QLabel[role="tiny"] {{ color: {theme.MUTED}; font-size: 11px; }}
QLabel[role="sub"] {{ color: {theme.MUTED}; font-size: 14px; }}
QLabel[role="h2b"] {{ font-size: 16px; font-weight: 600; }}
QLabel[pill="done"] {{ background: {GREEN_BG}; color: {GREEN_TEXT}; border: 1px solid {GREEN_BORDER}; border-radius: 13px; padding: 5px 12px; }}
QLabel[pill="current"] {{ background: {theme.NAV_ACTIVE}; color: #FFFFFF; border: 1px solid {theme.ACCENT}; border-radius: 13px; padding: 5px 12px; }}
QLabel[pill="todo"] {{ background: {theme.PANEL}; color: {theme.FAINT}; border: 1px solid {theme.BORDER}; border-radius: 13px; padding: 5px 12px; }}
QLineEdit[big="true"] {{ min-height: 38px; font-size: 15px; }}
"""

STEPS = ("1. Reference photos", "2. Search", "3. Review and export")


def pronoun(_name: str) -> str:
    return "them"


def images_in(paths, limit: int = 200) -> list[str]:
    """Image files among the given paths; folders contribute the images inside them."""
    out: list[str] = []
    for p in paths:
        if not p:
            continue
        if os.path.isdir(p):
            for dirpath, dirnames, filenames in os.walk(p):
                dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
                for f in sorted(filenames):
                    if os.path.splitext(f)[1].lower() in IMAGE_EXTS:
                        out.append(os.path.join(dirpath, f))
                        if len(out) >= limit:
                            return out
        elif os.path.splitext(p)[1].lower() in IMAGE_EXTS:
            out.append(p)
        if len(out) >= limit:
            break
    return out


def bytes_pixmap(data: Optional[bytes], size: int, shape: str = "round") -> Optional[QPixmap]:
    """Decode JPEG bytes (a RefFace thumbnail) into a round or rounded-square pixmap."""
    if not data:
        return None
    img = QImage.fromData(data)
    if img.isNull():
        return None
    dpr = 2
    s = size * dpr
    out = QImage(s, s, QImage.Format.Format_ARGB32_Premultiplied)
    out.fill(Qt.GlobalColor.transparent)
    p = QPainter(out)
    p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
    path = QPainterPath()
    if shape == "round":
        path.addEllipse(QRectF(0, 0, s, s))
    else:
        path.addRoundedRect(QRectF(0, 0, s, s), s * 0.08, s * 0.08)
    p.setClipPath(path)
    sc = img.scaled(s, s, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
    p.drawImage((s - sc.width()) // 2, (s - sc.height()) // 2, sc)
    p.end()
    pm = QPixmap.fromImage(out)
    pm.setDevicePixelRatio(dpr)
    return pm


class RoundImage(QWidget):
    """Round avatar from bytes (reference face) with a tinted placeholder."""

    def __init__(self, size: int = 64, parent=None):
        super().__init__(parent)
        self._size = size
        self.setFixedSize(size, size)
        self._pm: Optional[QPixmap] = None
        self._text = "?"

    def set_image(self, data: Optional[bytes], text: str = "?") -> None:
        self._pm = bytes_pixmap(data, self._size)
        self._text = text
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        r = QRectF(0, 0, self._size, self._size)
        if self._pm is not None:
            p.drawPixmap(r.toRect(), self._pm)
        else:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#2B3A4F"))
            p.drawEllipse(r)
            p.setPen(QColor("#FFFFFF"))
            p.setFont(theme.ui_font(max(10, int(self._size * 0.31)), QFont.Weight.Bold))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, self._text)
        p.end()


class Spinner(QWidget):
    """Small rotating arc shown while a reference photo is analysed."""

    def __init__(self, size: int = 28, parent=None):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._tick)
        self.setAccessibleName("Working")

    def showEvent(self, e):
        self._timer.start()
        super().showEvent(e)

    def hideEvent(self, e):
        self._timer.stop()
        super().hideEvent(e)

    def _tick(self):
        self._angle = (self._angle + 24) % 360
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(3, 3, -3, -3)
        p.setPen(QPen(QColor(255, 255, 255, 40), 3))
        p.drawEllipse(r)
        p.setPen(QPen(QColor(theme.LINK), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(r, -self._angle * 16, 100 * 16)
        p.end()


class ClickLabel(QLabel):
    clicked = Signal()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(e)


class StepPills(QWidget):
    """1. Reference photos — 2. Search — 3. Review and export."""

    stepClicked = Signal(int)

    def __init__(self, current: int, parent=None):
        super().__init__(parent)
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)
        self.pills: list[ClickLabel] = []
        for i, text in enumerate(STEPS):
            if i:
                dash = label("—")
                dash.setStyleSheet("color: #4A505C;")
                h.addWidget(dash)
            pill = ClickLabel(text)
            pill.clicked.connect(lambda i=i: self._clicked(i))
            self.pills.append(pill)
            h.addWidget(pill)
        h.addStretch(1)
        self.enabled_steps: set[int] = set()
        self.set_current(current)

    def set_current(self, current: int, enabled=()) -> None:
        self.current = current
        self.enabled_steps = set(enabled)
        for i, pill in enumerate(self.pills):
            state = "done" if i < current else ("current" if i == current else "todo")
            pill.setProperty("pill", state)
            pill.setAccessibleName(f"Step {STEPS[i]}, {'done' if state == 'done' else state}")
            pill.setCursor(Qt.CursorShape.PointingHandCursor if i in self.enabled_steps and i != current
                           else Qt.CursorShape.ArrowCursor)
            theme.repolish(pill)

    def _clicked(self, i: int) -> None:
        if i in self.enabled_steps and i != self.current:
            self.stepClicked.emit(i)


# --------------------------------------------------------------------------- match grids

MatchRole = Qt.ItemDataRole.UserRole + 20


class MatchModel(QAbstractListModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.matches: list = []
        self.state: Callable = lambda m: None      # "y" / "n" / "removed" / None

    def set_matches(self, matches) -> None:
        self.beginResetModel()
        self.matches = list(matches)
        self.endResetModel()

    def refresh(self) -> None:
        if self.matches:
            self.dataChanged.emit(self.index(0), self.index(len(self.matches) - 1))

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.matches)

    def data(self, idx, role=Qt.ItemDataRole.DisplayRole):
        if not idx.isValid() or idx.row() >= len(self.matches):
            return None
        m = self.matches[idx.row()]
        if role == MatchRole:
            return m
        if role in (Qt.ItemDataRole.AccessibleTextRole, Qt.ItemDataRole.ToolTipRole):
            st = self.state(m)
            extra = {"y": ", marked as them", "n": ", marked as not them", "removed": ", removed"}.get(st, "")
            name = os.path.basename(m.path or "")
            return f"{name}: {m.similarity:.0%} match{extra}"
        return None


class MatchGrid(QListView):
    """Virtualised grid of face tiles for FindMatch lists. kind: live | sure | possible."""

    answered = Signal(int, str)        # face id, "y" | "n"   (possible grid)
    toggled = Signal(int)              # photo id               (sure grid)
    opened = Signal(object)            # FindMatch              (double-click / Enter)

    FOOTER = 48                        # Him / Not him button row height

    def __init__(self, kind: str, min_cell: int = 112, gap: int = 10, max_rows: int = 0, parent=None):
        super().__init__(parent)
        self.kind = kind
        self.min_cell = min_cell
        self.gap = gap
        self.max_rows = max_rows
        self.loader = None
        self.sure_threshold = 0.8
        self.empty_text = ""
        self.model_ = MatchModel(self)
        self.setModel(self.model_)
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setMovement(QListView.Movement.Static)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setLayoutMode(QListView.LayoutMode.Batched)
        self.setBatchSize(200)
        self.setWrapping(True)
        self.setUniformItemSizes(True)
        self.setSpacing(0)
        self.setMouseTracking(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection if kind != "live"
                              else QAbstractItemView.SelectionMode.NoSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.verticalScrollBar().setSingleStep(30)
        self.setItemDelegate(MatchDelegate(self, self))
        self.setGridSize(QSize(min_cell, min_cell))
        if kind == "live":
            self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.doubleClicked.connect(self._double)
        self.clicked.connect(self._click)
        self._repaint = QTimer(self)
        self._repaint.setSingleShot(True)
        self._repaint.setInterval(30)
        self._repaint.timeout.connect(self.viewport().update)

    # ---- data ----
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
        if key[0] == "face" and not self._repaint.isActive():
            self._repaint.start()

    def set_matches(self, matches) -> None:
        cur = self.currentIndex().row()
        self.model_.set_matches(matches)
        self._relayout()
        if self.kind == "possible" and self.model_.rowCount():
            self.setCurrentIndex(self.model_.index(max(0, min(cur, self.model_.rowCount() - 1))))

    def matches(self) -> list:
        return self.model_.matches

    # ---- geometry ----
    def tile_rect(self, rect) -> QRectF:
        g = self.gap
        return QRectF(rect).adjusted(g / 2, g / 2, -g / 2, -g / 2)

    def button_rects(self, rect) -> tuple[QRectF, QRectF]:
        r = self.tile_rect(rect)
        y = r.bottom() - self.FOOTER + 8
        w = (r.width() - 16 - 6) / 2
        return (QRectF(r.left() + 8, y, w, 32), QRectF(r.left() + 8 + w + 6, y, w, 32))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._relayout()

    def _relayout(self) -> None:
        w = wrap_width(self)
        if w <= 0:
            return
        cols = max(1, w // self.min_cell)
        cell = max(40, w // cols)
        h = cell + (self.FOOTER if self.kind == "possible" else 0)
        if self.gridSize() != QSize(cell, h):
            self.setGridSize(QSize(cell, h))
        if self.max_rows:
            n = self.model_.rowCount()
            rows = max(1, min(self.max_rows, -(-n // cols)))
            self.setFixedHeight(rows * h + 2 * self.frameWidth() + 2)
            more = n > cols * self.max_rows
            pol = Qt.ScrollBarPolicy.ScrollBarAlwaysOn if more else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
            if self.verticalScrollBarPolicy() != pol:
                self.setVerticalScrollBarPolicy(pol)

    # ---- interaction ----
    def mouseReleaseEvent(self, e):
        if self.kind == "possible" and e.button() == Qt.MouseButton.LeftButton:
            idx = self.indexAt(e.position().toPoint())
            if idx.isValid():
                yes, no = self.button_rects(self.visualRect(idx))
                pos = e.position()
                m = idx.data(MatchRole)
                if yes.contains(pos):
                    self.setCurrentIndex(idx)
                    self.answered.emit(m.face_id, "y")
                    return
                if no.contains(pos):
                    self.setCurrentIndex(idx)
                    self.answered.emit(m.face_id, "n")
                    return
        super().mouseReleaseEvent(e)

    def _click(self, idx) -> None:
        if self.kind == "sure" and idx.isValid():
            self.toggled.emit(idx.data(MatchRole).photo_id)

    def _double(self, idx) -> None:
        if not idx.isValid():
            return
        m = idx.data(MatchRole)
        if self.kind == "sure":
            self.toggled.emit(m.photo_id)      # undo the toggle of the first click
        self.opened.emit(m)

    def keyPressEvent(self, e):
        idx = self.currentIndex()
        if idx.isValid():
            m = idx.data(MatchRole)
            if self.kind == "possible" and e.key() in (Qt.Key.Key_Y, Qt.Key.Key_N) and not e.modifiers():
                self.answered.emit(m.face_id, "y" if e.key() == Qt.Key.Key_Y else "n")
                return
            if self.kind == "sure" and e.key() == Qt.Key.Key_Space:
                self.toggled.emit(m.photo_id)
                return
            if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.opened.emit(m)
                return
        super().keyPressEvent(e)

    def paintEvent(self, e):
        super().paintEvent(e)
        if self.model_.rowCount() == 0 and self.empty_text:
            p = QPainter(self.viewport())
            p.setPen(QColor(theme.MUTED))
            p.setFont(theme.ui_font(13))
            p.drawText(self.viewport().rect().adjusted(10, 16, -10, -10),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
                       self.empty_text)
            p.end()


class MatchDelegate(QStyledItemDelegate):
    def __init__(self, view: MatchGrid, parent=None):
        super().__init__(parent)
        self.view = view
        self._badge = theme.ui_font(11, QFont.Weight.DemiBold)
        self._btn = theme.ui_font(12)
        self._btn_b = theme.ui_font(12, QFont.Weight.DemiBold)

    def sizeHint(self, option, index):
        return self.view.gridSize()

    def paint(self, p: QPainter, opt, idx):
        m = idx.data(MatchRole)
        if m is None:
            return
        v = self.view
        p.save()
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
                         | QPainter.RenderHint.TextAntialiasing)
        r = v.tile_rect(opt.rect)
        state = v.model_.state(m)
        possible = v.kind == "possible"
        img = QRectF(r.left(), r.top(), r.width(), r.width())
        if possible:
            img = img.adjusted(1, 1, -1, -1)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.PANEL))
            p.drawRoundedRect(r, 10, 10)
        if state in ("n", "removed"):
            p.setOpacity(0.45 if state == "n" else 0.35)
        pm = v.loader.get(("face", m.face_id, 160)) if v.loader is not None else None
        rad = 8.0
        clip = QPainterPath()
        if possible:
            clip.addRoundedRect(img.adjusted(0, 0, 0, rad), rad, rad)   # square bottom edge
            clip = clip.intersected(_rect_path(img))
        else:
            clip.addRoundedRect(img, rad, rad)
        p.setClipPath(clip)
        if pm is not None:
            p.drawPixmap(img.toRect(), pm)
        else:
            p.fillRect(img, QColor(theme.PANEL_3))
        p.setClipping(False)
        # % badge
        pct = f"{m.similarity:.0%}"
        p.setFont(self._badge)
        tw = p.fontMetrics().horizontalAdvance(pct) + 12
        if v.kind == "live":
            br = QRectF(img.left() + 6, img.bottom() - 6 - 18, tw, 18)
        else:
            br = QRectF(img.left() + 6, img.top() + 6, tw, 18)
        if v.kind != "sure":
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(10, 12, 16, 218))
            p.drawRoundedRect(br, 4, 4)
            good = m.sure if v.kind == "live" else False
            p.setPen(QColor(GREEN_TEXT if good else AMBER))
            p.drawText(br, Qt.AlignmentFlag.AlignCenter, pct)
        if state == "removed":
            p.setOpacity(1.0)
            cr = QRectF(img.right() - 24, img.top() + 6, 18, 18)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.DANGER_BG))
            p.drawEllipse(cr)
            p.setPen(QPen(QColor(RED), 2))
            c = cr.center()
            p.drawLine(c.x() - 4, c.y() - 4, c.x() + 4, c.y() + 4)
            p.drawLine(c.x() + 4, c.y() - 4, c.x() - 4, c.y() + 4)
        if possible:
            p.setOpacity(0.5 if state == "n" else 1.0)
            yes, no = v.button_rects(opt.rect)
            for rect, text, on, (bd, bg, fg) in (
                    (yes, "Him", state == "y", (GREEN, GREEN_BG, OK_TEXT)),
                    (no, "Not him", state == "n", (NO_BORDER, NO_BG, NO_TEXT))):
                if on:
                    p.setPen(QPen(QColor(bd), 1))
                    p.setBrush(QColor(bg))
                else:
                    p.setPen(QPen(QColor(theme.BORDER_STRONG), 1))
                    p.setBrush(QColor(theme.BUTTON))
                p.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)
                p.setFont(self._btn_b if on else self._btn)
                p.setPen(QColor(fg if on else theme.TEXT))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
            p.setOpacity(0.5 if state == "n" else 1.0)
            p.setBrush(Qt.BrushStyle.NoBrush)
            if state == "y":
                p.setPen(QPen(QColor(GREEN), 2))
                p.drawRoundedRect(r.adjusted(1, 1, -1, -1), 10, 10)
            elif state == "n":
                p.setPen(QPen(QColor(theme.BORDER), 1))
                p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 10, 10)
            else:
                p.setPen(QPen(QColor(theme.AMBER_BORDER), 1))
                p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 10, 10)
        p.setOpacity(1.0)
        if (opt.state & QStyle.StateFlag.State_HasFocus) and v.hasFocus():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#CFE0FF"), 1, Qt.PenStyle.DashLine))
            p.drawRoundedRect(r.adjusted(-2, -2, 2, 2), 11, 11)
        elif v.kind == "sure" and opt.state & QStyle.StateFlag.State_MouseOver:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#5A6170"), 1.5))
            p.drawRoundedRect(img.adjusted(0.75, 0.75, -0.75, -0.75), rad, rad)
        p.restore()


def _rect_path(r: QRectF) -> QPainterPath:
    path = QPainterPath()
    path.addRect(r)
    return path


def hbox(*widgets, spacing: int = 8, stretch_at: Optional[int] = None) -> QHBoxLayout:
    h = QHBoxLayout()
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(spacing)
    for i, w in enumerate(widgets):
        if i == stretch_at:
            h.addStretch(1)
        if isinstance(w, QWidget):
            h.addWidget(w)
        else:
            h.addLayout(w)
    if stretch_at is not None and stretch_at >= len(widgets):
        h.addStretch(1)
    return h


def expanding(w: QWidget) -> QWidget:
    w.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    return w
