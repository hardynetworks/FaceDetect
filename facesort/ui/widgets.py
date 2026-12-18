"""Shared widgets and helpers for the FaceSort UI."""
from __future__ import annotations

import logging
import re
import shutil
import sys
import traceback
from pathlib import Path
from typing import Callable, Iterable, Optional

from PySide6.QtCore import (QAbstractListModel, QByteArray, QEvent, QModelIndex, QPoint, QRect, QRectF,
                            QSettings, QSize, QSortFilterProxyModel, Qt, QTimer, QUrl, Signal)
from PySide6.QtGui import (QColor, QDesktopServices, QFont, QFontMetrics, QIcon, QImage, QKeySequence, QPainter,
                           QPainterPath, QPen, QPixmap, QShortcut)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QAbstractButton, QAbstractItemView, QApplication, QDialog, QFrame,
                               QHBoxLayout, QLabel, QLineEdit, QListView, QMessageBox, QProgressBar,
                               QPushButton, QSizePolicy, QStyle, QStyledItemDelegate, QStyleOptionViewItem,
                               QVBoxLayout, QWidget)

from ..config import APP_NAME, app_data_dir
from . import theme

log = logging.getLogger("facesort.ui")

# --------------------------------------------------------------------------- settings


def app_settings() -> QSettings:
    """All UI settings live in an INI file in the app data dir (so FACESORT_HOME isolates tests)."""
    return QSettings(str(app_data_dir() / "settings.ini"), QSettings.Format.IniFormat)


def lib_key(root: str) -> str:
    return "library_" + re.sub(r"[^A-Za-z0-9]+", "_", str(root)).strip("_")[-80:]


def lib_setting(root: str, name: str, default=None, type_=None):
    s = app_settings()
    k = f"{lib_key(root)}/{name}"
    if type_ is not None:
        return s.value(k, default, type=type_)
    return s.value(k, default)


def set_lib_setting(root: str, name: str, value) -> None:
    s = app_settings()
    s.setValue(f"{lib_key(root)}/{name}", value)


def copy_lib_settings(src_root: str, dst_root: str) -> None:
    """Carry per-library settings over when the library resolves the root path differently."""
    s = app_settings()
    src, dst = lib_key(src_root), lib_key(dst_root)
    if src == dst:
        return
    s.beginGroup(src)
    values = {k: s.value(k) for k in s.childKeys()}
    s.endGroup()
    for k, v in values.items():
        if not s.contains(f"{dst}/{k}"):
            s.setValue(f"{dst}/{k}", v)


# --------------------------------------------------------------------------- formatting


def fmt_int(n) -> str:
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return "0"


def fmt_eta(seconds: float) -> str:
    if not seconds or seconds <= 0:
        return ""
    if seconds < 60:
        return "less than a minute left"
    m = int(round(seconds / 60))
    if m < 60:
        return f"about {m} min left"
    h, m = divmod(m, 60)
    return f"about {h} h {m} min left" if m else f"about {h} h left"


def fmt_duration(seconds: float) -> str:
    m = max(1, int(round(seconds / 60)))
    if m < 60:
        return f"about {m} minute{'s' if m != 1 else ''}"
    h, m = divmod(m, 60)
    return f"about {h} h {m} min" if m else f"about {h} hour{'s' if h != 1 else ''}"


def initials(name: Optional[str]) -> str:
    if not name:
        return "?"
    parts = [w for w in re.split(r"\s+", name.strip()) if w]
    return "".join(w[0] for w in parts[:2]).upper() or "?"


def folder_name(person) -> str:
    """What the export folder will be called (preview only): the engine's rule if available."""
    try:
        from ..engine.exporter import folder_for
        return folder_for(person.id, person.name)
    except Exception:
        if person.name:
            n = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "", person.name).strip().rstrip(". ")
            return n or f"Person_{person.id:03d}"
        return f"Unnamed_{person.id:03d}"


def elide_middle(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    keep = max_chars - 1
    return text[: keep // 2] + "…" + text[-(keep - keep // 2):]


def open_path(path: str | Path) -> bool:
    """Open a file or folder with the system default app (Explorer for folders)."""
    return QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


# --------------------------------------------------------------------------- icons

_ICON_PATHS = {
    "logo": '<rect x="3" y="3" width="18" height="18" rx="4"/><circle cx="12" cy="10" r="3"/><path d="M7 18c1.2-2.4 3-3.5 5-3.5s3.8 1.1 5 3.5"/>',
    "scan": '<path d="M3 7h5l2 2h11v10H3z"/>',
    "people": '<circle cx="9" cy="8" r="3"/><circle cx="17" cy="9" r="2.5"/><path d="M3 19c1-3 3.5-4.5 6-4.5s5 1.5 6 4.5M15 15c2.5 0 4.5 1.2 5.5 4"/>',
    "review": '<circle cx="12" cy="12" r="9"/><path d="M9.5 9.5a2.5 2.5 0 1 1 3.5 2.3c-.7.3-1 .9-1 1.7M12 17h.01"/>',
    "photos": '<rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="9" cy="11" r="2"/><path d="M21 16l-5-5-8 8"/>',
    "export": '<path d="M12 3v12M7 10l5 5 5-5M4 19h16"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M19 12a7 7 0 0 0-.1-1.2l2-1.6-2-3.4-2.4 1a7 7 0 0 0-2-1.2L14 3h-4l-.5 2.6a7 7 0 0 0-2 1.2l-2.4-1-2 3.4 2 1.6A7 7 0 0 0 5 12c0 .4 0 .8.1 1.2l-2 1.6 2 3.4 2.4-1c.6.5 1.3.9 2 1.2L10 21h4l.5-2.6c.7-.3 1.4-.7 2-1.2l2.4 1 2-3.4-2-1.6c.1-.4.1-.8.1-1.2z"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/>',
    "find": '<circle cx="10" cy="10" r="6"/><path d="M14.5 14.5L20 20"/><circle cx="10" cy="9" r="2"/><path d="M7 13.5c.8-1.2 1.8-1.7 3-1.7s2.2.5 3 1.7"/>',
    "dupes": '<rect x="8" y="8" width="13" height="13" rx="2"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/>',
    "image-add": '<rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="9" cy="11" r="2"/><path d="M21 16l-5-5-8 8"/><path d="M17 2v6M14 5h6"/>',
    "folder": '<path d="M3 6h6l2 2h10v11H3z"/>',
    "pause": '<path d="M9 5v14M15 5v14"/>',
    "play": '<path d="M7 5l12 7-12 7z"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="2"/>',
    "merge": '<path d="M6 4v5a6 6 0 0 0 6 6h0a6 6 0 0 1 6 6M18 4v5a6 6 0 0 1-3 5.2"/>',
    "split": '<path d="M12 4v6M12 10l-6 10M12 10l6 10"/>',
    "hide": '<path d="M3 3l18 18M10.6 10.6a2 2 0 0 0 2.8 2.8M9.9 5.2A9.7 9.7 0 0 1 12 5c6 0 9.5 7 9.5 7a17 17 0 0 1-3 3.8M6.6 6.6A17 17 0 0 0 2.5 12S6 19 12 19a9.6 9.6 0 0 0 5.4-1.6"/>',
    "show": '<path d="M2.5 12S6 5 12 5s9.5 7 9.5 7-3.5 7-9.5 7-9.5-7-9.5-7z"/><circle cx="12" cy="12" r="3"/>',
    "remove": '<circle cx="12" cy="12" r="9"/><path d="M8 12h8"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "open": '<path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>',
    "refresh": '<path d="M20 11a8 8 0 0 0-14.9-3.5M4 4v4h4M4 13a8 8 0 0 0 14.9 3.5M20 20v-4h-4"/>',
    "trash": '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/>',
    "chip": '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
}


def svg_pixmap(name: str, color: str = theme.TEXT_2, px: int = 18, dpr: float = 2.0, stroke: float = 2) -> QPixmap:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" '
           f'stroke="{color}" stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round">'
           f'{_ICON_PATHS[name]}</svg>')
    r = QSvgRenderer(QByteArray(svg.encode()))
    img = QImage(int(px * dpr), int(px * dpr), QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    r.render(p)
    p.end()
    pm = QPixmap.fromImage(img)
    pm.setDevicePixelRatio(dpr)
    return pm


def svg_icon(name: str, color: str = theme.TEXT_2, px: int = 18) -> QIcon:
    ic = QIcon()
    ic.addPixmap(svg_pixmap(name, color, px), QIcon.Mode.Normal)
    ic.addPixmap(svg_pixmap(name, "#5D636E", px), QIcon.Mode.Disabled)
    return ic


def app_icon() -> QIcon:
    """The app icon, drawn in code: an accent tile with a face silhouette."""
    ic = QIcon()
    for s in (16, 24, 32, 48, 64, 128, 256):
        img = QImage(s, s, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        m = s * 0.04
        r = QRectF(m, m, s - 2 * m, s - 2 * m)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.ACCENT))
        p.drawRoundedRect(r, s * 0.22, s * 0.22)
        p.setBrush(QColor("#FFFFFF"))
        cx = s / 2
        p.drawEllipse(QRectF(cx - s * 0.15, s * 0.22, s * 0.30, s * 0.30))
        path = QPainterPath()
        path.moveTo(s * 0.2, s * 0.86)
        path.cubicTo(s * 0.26, s * 0.62, s * 0.38, s * 0.57, cx, s * 0.57)
        path.cubicTo(s * 0.62, s * 0.57, s * 0.74, s * 0.62, s * 0.8, s * 0.86)
        path.closeSubpath()
        p.drawPath(path)
        p.end()
        ic.addPixmap(QPixmap.fromImage(img))
    return ic


# --------------------------------------------------------------------------- small builders


def label(text: str = "", role: Optional[str] = None, wrap: bool = False, parent=None) -> QLabel:
    lb = QLabel(text, parent)
    if role:
        lb.setProperty("role", role)
    lb.setWordWrap(wrap)
    return lb


def button(text: str, variant: Optional[str] = None, icon: Optional[str] = None, tip: str = "",
           accessible: str = "", parent=None) -> QPushButton:
    b = QPushButton(text, parent)
    if variant:
        b.setProperty("variant", variant)
    if icon:
        col = theme.ACCENT_TEXT if variant == "primary" else theme.TEXT_2
        b.setIcon(svg_icon(icon, col, 16))
        b.setIconSize(QSize(16, 16))
    if tip:
        b.setToolTip(tip)
    b.setAccessibleName(accessible or text.replace("&", "").replace("…", ""))
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


def hr() -> QFrame:
    f = QFrame()
    f.setObjectName("hr")
    f.setFrameShape(QFrame.Shape.NoFrame)
    return f


class Card(QFrame):
    def __init__(self, title: str = "", parent=None, margins: int = 20, spacing: int = 14, name: str = "card"):
        super().__init__(parent)
        self.setObjectName(name)
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(margins, margins, margins, margins)
        self.lay.setSpacing(spacing)
        if title:
            self.title = label(title, "h2")
            self.title.setAccessibleName(title)
            self.lay.addWidget(self.title)

    def add(self, w, stretch: int = 0):
        if isinstance(w, QWidget):
            self.lay.addWidget(w, stretch)
        else:
            self.lay.addLayout(w, stretch)
        return w


def field(label_text: str, widget: QWidget, hint: Optional[QWidget] = None) -> QWidget:
    w = QWidget()
    v = QVBoxLayout(w)
    v.setContentsMargins(0, 0, 0, 0)
    v.setSpacing(6)
    lb = label(label_text, "label")
    lb.setBuddy(widget if not isinstance(widget, QWidget) or widget.focusPolicy() != Qt.FocusPolicy.NoFocus else None)
    v.addWidget(lb)
    v.addWidget(widget)
    if hint is not None:
        v.addWidget(hint)
    if not widget.accessibleName():
        widget.setAccessibleName(label_text)
    return w


class ChoiceCard(QFrame):
    """A big selectable option (radio button + description) like the mockup's model choice."""

    def __init__(self, radio, title: str, desc: str, parent=None):
        super().__init__(parent)
        self.setObjectName("choiceCard")
        self.radio = radio
        self.radio.setText("")
        self.radio.setAccessibleName(title)
        self.radio.setAccessibleDescription(desc)
        h = QHBoxLayout(self)
        h.setContentsMargins(12, 12, 12, 12)
        h.setSpacing(10)
        h.addWidget(self.radio, 0, Qt.AlignmentFlag.AlignTop)
        v = QVBoxLayout()
        v.setSpacing(2)
        t = QLabel(title)
        t.setTextFormat(Qt.TextFormat.RichText)
        d = label(desc, "muted", wrap=True)
        v.addWidget(t)
        v.addWidget(d)
        h.addLayout(v, 1)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.radio.toggled.connect(self._sync)
        self._sync()

    def _sync(self, *_):
        self.setProperty("selected", "true" if self.radio.isChecked() else "false")
        theme.repolish(self)

    def mousePressEvent(self, e):
        self.radio.setChecked(True)
        self.radio.setFocus()
        super().mousePressEvent(e)


# --------------------------------------------------------------------------- navigation


class NavButton(QAbstractButton):
    """Left navigation item: icon, label and an optional count badge."""

    def __init__(self, text: str, icon: str, badge_style: str = "plain", parent=None):
        super().__init__(parent)
        self.setText(text)
        self._icon = icon
        self._count: Optional[int] = None
        self._tag: Optional[str] = None        # small pill such as "New"
        self._badge_style = badge_style
        self._hover = False
        self._kbd_focus = False
        self.setCheckable(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(40)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._pix = {s: svg_pixmap(icon, c) for s, c in
                     (("on", "#FFFFFF"), ("off", theme.TEXT_2), ("dis", "#4F5562"))}
        self._update_accessible()

    def set_count(self, n: Optional[int]) -> None:
        self._count = n
        self._update_accessible()
        self.update()

    def set_tag(self, text: Optional[str]) -> None:
        self._tag = text or None
        self._update_accessible()
        self.update()

    def _update_accessible(self):
        t = self.text()
        if getattr(self, "_tag", None):
            t += f" ({self._tag})"
        if self._count is not None:
            t += f", {self._count}"
        self.setAccessibleName(t)

    def sizeHint(self):
        return QSize(200, 40)

    def focusInEvent(self, e):
        self._kbd_focus = e.reason() in (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason,
                                         Qt.FocusReason.ShortcutFocusReason, Qt.FocusReason.OtherFocusReason)
        super().focusInEvent(e)
        self.update()

    def focusOutEvent(self, e):
        self._kbd_focus = False
        super().focusOutEvent(e)
        self.update()

    def keyPressEvent(self, e):
        # arrow keys move between nav items, like a list
        if e.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up):
            self.focusNextPrevChild(e.key() == Qt.Key.Key_Down)
            return
        super().keyPressEvent(e)

    def enterEvent(self, e):
        self._hover = True
        self.update()

    def leaveEvent(self, e):
        self._hover = False
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        on = self.isChecked()
        enabled = self.isEnabled()
        if on:
            p.setBrush(QColor(theme.NAV_ACTIVE))
        elif self._hover and enabled:
            p.setBrush(QColor(theme.PANEL_3))
        else:
            p.setBrush(Qt.BrushStyle.NoBrush)
        if self.hasFocus() and self._kbd_focus:
            p.setPen(QPen(QColor(theme.ACCENT), 1.2))
        else:
            p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(r, 6, 6)
        pm = self._pix["on" if on else ("off" if enabled else "dis")]
        p.drawPixmap(12, (self.height() - 18) // 2, pm)
        f = theme.ui_font(14, QFont.Weight.DemiBold if on else QFont.Weight.Normal)
        p.setFont(f)
        p.setPen(QColor("#FFFFFF" if on else (theme.TEXT_2 if enabled else "#5D636E")))
        right = self.width() - 10
        if self._tag:
            tf = theme.ui_font(11)
            tw = QFontMetrics(tf).horizontalAdvance(self._tag)
            bw, bh = tw + 12, 18
            br = QRectF(right - bw, (self.height() - bh) / 2, bw, bh)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#23406E"))
            p.drawRoundedRect(br, 9, 9)
            p.setFont(tf)
            p.setPen(QColor("#CFE0FF"))
            p.drawText(br, Qt.AlignmentFlag.AlignCenter, self._tag)
            right = int(br.left()) - 6
            p.setFont(f)
            p.setPen(QColor("#FFFFFF" if on else (theme.TEXT_2 if enabled else "#5D636E")))
        if self._count is not None:
            txt = fmt_int(self._count)
            bf = theme.ui_font(12, QFont.Weight.DemiBold if self._badge_style == "amber" else QFont.Weight.Normal)
            fm = QFontMetrics(bf)
            tw = fm.horizontalAdvance(txt)
            if self._badge_style == "amber" and self._count > 0:
                bw, bh = tw + 14, 20
                br = QRectF(right - bw, (self.height() - bh) / 2, bw, bh)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(theme.BADGE_BG))
                p.drawRoundedRect(br, 10, 10)
                p.setPen(QColor(theme.AMBER_LINK))
                p.setFont(bf)
                p.drawText(br, Qt.AlignmentFlag.AlignCenter, txt)
                right = int(br.left()) - 6
            else:
                p.setFont(bf)
                p.setPen(QColor("#A9CCFF" if on else theme.MUTED))
                br = QRect(right - tw - 4, 0, tw + 4, self.height())
                p.drawText(br, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, txt)
                right = br.left() - 6
            p.setFont(f)
            p.setPen(QColor("#FFFFFF" if on else (theme.TEXT_2 if enabled else "#5D636E")))
        p.drawText(QRect(40, 0, right - 40, self.height()), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   self.text())
        p.end()


# --------------------------------------------------------------------------- avatars


class Avatar(QWidget):
    """Round person avatar: the cover face when loaded, tinted initials meanwhile."""

    def __init__(self, size: int = 64, parent=None):
        super().__init__(parent)
        self._size = size
        self.setFixedSize(size, size)
        self.loader = None
        self.person_id: Optional[int] = None
        self.name: Optional[str] = None

    def set_loader(self, loader) -> None:
        if self.loader is loader:
            return
        if self.loader is not None:
            try:
                self.loader.loaded.disconnect(self._on_loaded)
            except (RuntimeError, TypeError):
                pass
        self.loader = loader
        if loader is not None:
            loader.loaded.connect(self._on_loaded)

    def set_person(self, person_id: Optional[int], name: Optional[str]) -> None:
        self.person_id, self.name = person_id, name
        self.setAccessibleName(f"Photo of {name}" if name else "Face of unnamed person")
        self.update()

    def _key(self):
        return ("cover", self.person_id, 160)

    def _on_loaded(self, key):
        if key == self._key():
            self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        paint_avatar(p, QRectF(0, 0, self._size, self._size), self.loader, self.person_id, self.name)
        p.end()


def paint_avatar(p: QPainter, r: QRectF, loader, person_id, name, request: bool = True) -> None:
    pm = None
    if loader is not None and person_id is not None:
        key = ("cover", person_id, 160)
        pm = loader.get(key) if request else loader.peek(key)
    if pm is not None:
        p.drawPixmap(r.toRect(), pm)
        return
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(theme.tint_for(person_id or 0))
    p.drawEllipse(r)
    f = theme.ui_font(max(10, int(r.height() * 0.31)), QFont.Weight.Bold)
    p.setFont(f)
    p.setPen(QColor("#FFFFFF"))
    p.drawText(r, Qt.AlignmentFlag.AlignCenter, initials(name))


# --------------------------------------------------------------------------- face grids

FaceIdRole = Qt.ItemDataRole.UserRole + 1
PhotoIdRole = Qt.ItemDataRole.UserRole + 2


class FaceListModel(QAbstractListModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.faces: list = []

    def set_faces(self, faces) -> None:
        self.beginResetModel()
        self.faces = list(faces)
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.faces)

    def data(self, idx, role=Qt.ItemDataRole.DisplayRole):
        if not idx.isValid() or idx.row() >= len(self.faces):
            return None
        f = self.faces[idx.row()]
        if role == FaceIdRole:
            return f.id
        if role == PhotoIdRole:
            return f.photo_id
        if role in (Qt.ItemDataRole.AccessibleTextRole, Qt.ItemDataRole.ToolTipRole):
            return f"Face {idx.row() + 1} of {len(self.faces)} (confidence {f.score:.0%})"
        return None


class FaceDelegate(QStyledItemDelegate):
    def __init__(self, view, loader_getter: Callable, parent=None):
        super().__init__(parent)
        self.view = view
        self.loader_getter = loader_getter

    def sizeHint(self, option, index):
        return self.view.gridSize()

    def paint(self, p: QPainter, opt: QStyleOptionViewItem, idx):
        p.save()
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        gap = self.view.cell_gap
        r = QRectF(opt.rect).adjusted(gap / 2, gap / 2, -gap / 2, -gap / 2)
        side = min(r.width(), r.height())
        r = QRectF(r.left() + (r.width() - side) / 2, r.top(), side, side)
        loader = self.loader_getter()
        fid = idx.data(FaceIdRole)
        pm = loader.get(("face", fid, 160)) if loader else None
        rad = max(4.0, side * 0.08)
        if pm is not None:
            p.drawPixmap(r.toRect(), pm)
        else:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.PANEL_3))
            p.drawRoundedRect(r, rad, rad)
        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        hover = bool(opt.state & QStyle.StateFlag.State_MouseOver)
        if selected:
            p.setBrush(QColor(76, 141, 246, 60))
            p.setPen(QPen(QColor(theme.ACCENT), 2.5))
            p.drawRoundedRect(r.adjusted(1, 1, -1, -1), rad, rad)
            cr = QRectF(r.right() - 20, r.top() + 4, 16, 16)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.ACCENT))
            p.drawEllipse(cr)
            p.drawPixmap(cr.adjusted(2, 2, -2, -2).toRect(), _check_pm())
        elif hover:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#5A6170"), 1.5))
            p.drawRoundedRect(r.adjusted(0.75, 0.75, -0.75, -0.75), rad, rad)
        if opt.state & QStyle.StateFlag.State_HasFocus and self.view.hasFocus():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#CFE0FF"), 1, Qt.PenStyle.DashLine))
            p.drawRoundedRect(r.adjusted(-1.5, -1.5, 1.5, 1.5), rad + 1, rad + 1)
        p.restore()


_CHECK = None


def _check_pm() -> QPixmap:
    global _CHECK
    if _CHECK is None:
        _CHECK = svg_pixmap("check", theme.ACCENT_TEXT, 12, stroke=3.5)
    return _CHECK


def wrap_width(view: QListView) -> int:
    """Width a wrapping QListView really lays items into: it reserves room for a
    vertical scrollbar even while the bar is hidden."""
    w = view.viewport().width()
    sb = view.verticalScrollBar()
    if view.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded and not sb.isVisible():
        w -= view.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent, None, sb) + 1
    return w - 1


class FaceGridView(QListView):
    """Grid of face thumbnails with multi-select and a context menu signal."""

    menuRequested = Signal(list, QPoint)      # face ids, global pos
    activatedFace = Signal(int)               # face id (double-click / Enter)

    def __init__(self, columns: int = 0, min_cell: int = 96, gap: int = 6, max_rows: int = 0, parent=None):
        super().__init__(parent)
        self.columns = columns
        self.max_rows = max_rows      # >0: size to fit up to this many rows, scroll beyond
        self.min_cell = min_cell
        self.cell_gap = gap
        self.loader = None
        self.model_ = FaceListModel(self)
        self.setModel(self.model_)
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setMovement(QListView.Movement.Static)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setWrapping(True)
        self.setUniformItemSizes(True)
        self.setSpacing(0)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setSelectionRectVisible(True)
        self.setMouseTracking(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.verticalScrollBar().setSingleStep(24)
        self.setItemDelegate(FaceDelegate(self, lambda: self.loader, self))
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.doubleClicked.connect(lambda i: self.activatedFace.emit(i.data(FaceIdRole)))
        self.setGridSize(QSize(min_cell, min_cell))

    def set_loader(self, loader) -> None:
        if self.loader is not None:
            try:
                self.loader.loaded.disconnect(self._on_loaded)
            except (RuntimeError, TypeError):
                pass
        self.loader = loader
        if loader is not None:
            loader.loaded.connect(self._on_loaded)

    def _on_loaded(self, key):
        if key[0] == "face":
            self.viewport().update()

    def set_faces(self, faces) -> None:
        self.model_.set_faces(faces)
        if self.max_rows:
            more = len(faces) > self.columns * self.max_rows
            self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn if more
                                            else Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._relayout()

    def selected_face_ids(self) -> list[int]:
        rows = sorted(i.row() for i in self.selectionModel().selectedIndexes())
        return [self.model_.faces[r].id for r in rows]

    def _menu(self, pos):
        idx = self.indexAt(pos)
        if idx.isValid() and not self.selectionModel().isSelected(idx):
            self.selectionModel().select(idx, self.selectionModel().SelectionFlag.ClearAndSelect)
            self.setCurrentIndex(idx)
        ids = self.selected_face_ids()
        if ids:
            self.menuRequested.emit(ids, self.viewport().mapToGlobal(pos))

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.currentIndex().isValid():
            self.activatedFace.emit(self.currentIndex().data(FaceIdRole))
            return
        if e.key() == Qt.Key.Key_Menu or (e.key() == Qt.Key.Key_F10 and e.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            r = self.visualRect(self.currentIndex())
            self._menu(r.center())
            return
        super().keyPressEvent(e)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._relayout()

    def _relayout(self):
        w = wrap_width(self)
        if w <= 0:
            return
        cols = self.columns or max(1, w // self.min_cell)
        cell = max(40, w // cols)
        if self.gridSize().width() != cell:
            self.setGridSize(QSize(cell, cell))
        if self.max_rows:
            n = self.model_.rowCount()
            rows = max(1, min(self.max_rows, -(-n // cols)))
            self.setFixedHeight(rows * cell + 2 * self.frameWidth() + 2)

    def height_for_rows(self, rows: int) -> int:
        return self.gridSize().height() * rows + 4


# --------------------------------------------------------------------------- people list (picker)

PersonIdRole = Qt.ItemDataRole.UserRole + 3


class SimplePeopleModel(QAbstractListModel):
    def __init__(self, people, parent=None):
        super().__init__(parent)
        self.people = list(people)

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.people)

    def data(self, idx, role=Qt.ItemDataRole.DisplayRole):
        if not idx.isValid():
            return None
        p = self.people[idx.row()]
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.AccessibleTextRole):
            return p.display_name if role == Qt.ItemDataRole.DisplayRole else f"{p.display_name}, {p.photo_count} photos"
        if role == PersonIdRole:
            return p.id
        if role == Qt.ItemDataRole.UserRole:
            return p
        return None


class PersonRowDelegate(QStyledItemDelegate):
    def __init__(self, loader, parent=None):
        super().__init__(parent)
        self.loader = loader

    def sizeHint(self, option, index):
        return QSize(200, 48)

    def paint(self, p, opt, idx):
        p.save()
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        r = QRectF(opt.rect).adjusted(2, 2, -2, -2)
        if opt.state & QStyle.StateFlag.State_Selected:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.NAV_ACTIVE))
            p.drawRoundedRect(r, 6, 6)
        elif opt.state & QStyle.StateFlag.State_MouseOver:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.PANEL_3))
            p.drawRoundedRect(r, 6, 6)
        person = idx.data(Qt.ItemDataRole.UserRole)
        av = QRectF(r.left() + 8, r.top() + (r.height() - 34) / 2, 34, 34)
        paint_avatar(p, av, self.loader, person.id, person.name)
        p.setFont(theme.ui_font(13, QFont.Weight.DemiBold if person.name else QFont.Weight.Normal))
        p.setPen(QColor(theme.TEXT if person.name else theme.MUTED))
        tr = QRectF(av.right() + 12, r.top(), r.width() - av.width() - 120, r.height())
        p.drawText(tr, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, person.display_name)
        p.setFont(theme.ui_font(12))
        p.setPen(QColor(theme.MUTED))
        p.drawText(r.adjusted(0, 0, -12, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                   f"{fmt_int(person.photo_count)} photos")
        p.restore()


class PersonPickerDialog(QDialog):
    """Searchable list of people. Optionally offers 'New person' with the typed name."""

    def __init__(self, parent, people, loader, title: str, action: str, intro: str = "", allow_new: bool = False):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.resize(460, 560)
        self.chosen_id: Optional[int] = None
        self.new_name: Optional[str] = None
        v = QVBoxLayout(self)
        v.setContentsMargins(20, 20, 20, 16)
        v.setSpacing(12)
        h = label(title, "title")
        v.addWidget(h)
        if intro:
            v.addWidget(label(intro, "muted", wrap=True))
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search names…" + ("  (or type a new name)" if allow_new else ""))
        self.search.setAccessibleName("Search people")
        self.search.setClearButtonEnabled(True)
        self.search.addAction(svg_icon("search", theme.FAINT, 16), QLineEdit.ActionPosition.LeadingPosition)
        v.addWidget(self.search)
        self.model = SimplePeopleModel(people, self)
        self.proxy = QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.list = QListView()
        self.list.setObjectName("pickerList")
        self.list.setModel(self.proxy)
        self.list.setItemDelegate(PersonRowDelegate(loader, self))
        self.list.setUniformItemSizes(True)
        self.list.setMouseTracking(True)
        self.list.setAccessibleName("People")
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        if loader is not None:
            loader.loaded.connect(lambda k: self.list.viewport().update())
        v.addWidget(self.list, 1)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.new_btn = None
        if allow_new:
            self.new_btn = button("New person", icon="plus")
            self.new_btn.clicked.connect(self._new)
            row.addWidget(self.new_btn)
        row.addStretch(1)
        cancel = button("Cancel")
        cancel.clicked.connect(self.reject)
        self.ok = button(action, "primary")
        self.ok.setDefault(True)
        self.ok.clicked.connect(self._accept)
        row.addWidget(cancel)
        row.addWidget(self.ok)
        v.addLayout(row)
        self.search.textChanged.connect(self._filter)
        self.list.doubleClicked.connect(lambda _i: self._accept())
        self.list.selectionModel().currentChanged.connect(lambda *_: self._sync())
        self.search.installEventFilter(self)
        if self.proxy.rowCount():
            self.list.setCurrentIndex(self.proxy.index(0, 0))
        self._sync()

    def _filter(self, text):
        self.proxy.setFilterFixedString(text.strip())
        if self.proxy.rowCount():
            self.list.setCurrentIndex(self.proxy.index(0, 0))
        self._sync()

    def _sync(self):
        self.ok.setEnabled(self.list.currentIndex().isValid())
        if self.new_btn is not None:
            t = self.search.text().strip()
            self.new_btn.setText(f"New person “{t}”" if t else "New person…")

    def eventFilter(self, obj, e):
        if obj is self.search and e.type() == QEvent.Type.KeyPress and e.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up,
                                                                                    Qt.Key.Key_PageDown, Qt.Key.Key_PageUp):
            QApplication.sendEvent(self.list, e)
            return True
        return super().eventFilter(obj, e)

    def _accept(self):
        i = self.list.currentIndex()
        if i.isValid():
            self.chosen_id = i.data(PersonIdRole)
            self.accept()

    def _new(self):
        name = self.search.text().strip()
        if not name:
            from PySide6.QtWidgets import QInputDialog
            name, ok = QInputDialog.getText(self, "New person", "Name for the new person:")
            if not ok:
                return
            name = name.strip()
        self.new_name = name or ""
        self.accept()


# --------------------------------------------------------------------------- job dialog


class JobDialog(QDialog):
    """Runs a JobWorker with a progress bar. States: intro -> running -> done.

    `summary(result) -> str` produces the done text; `open_target` (a path)
    adds an "Open folder" button when done.
    """

    completed = Signal(object)

    def __init__(self, parent, title: str, make_worker: Callable, *, intro: str = "", start_text: str = "",
                 summary: Optional[Callable] = None, open_target: Optional[str] = None,
                 cancellable: bool = True, fmt: Optional[Callable] = None, close_on_success: bool = False):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(500)
        self.make_worker = make_worker
        self.summary = summary
        self.open_target = open_target
        self.cancellable = cancellable
        self.fmt = fmt or default_progress_text
        self.close_on_success = close_on_success
        self.worker = None
        self.result_value = None
        self.state = "intro"
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 22, 24, 18)
        v.setSpacing(12)
        self.heading = label(title, "title")
        v.addWidget(self.heading)
        self.text = label(intro, "muted", wrap=True)
        self.text.setTextFormat(Qt.TextFormat.RichText)
        self.text.setOpenExternalLinks(False)
        v.addWidget(self.text)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.setAccessibleName("Progress")
        self.bar.setVisible(False)
        v.addWidget(self.bar)
        self.status = label("", "faint")
        self.status.setVisible(False)
        v.addWidget(self.status)
        v.addSpacing(6)
        row = QHBoxLayout()
        row.addStretch(1)
        self.open_btn = button("Open folder", icon="open")
        self.open_btn.setVisible(False)
        self.open_btn.clicked.connect(self._open)
        self.cancel_btn = button("Cancel")
        self.cancel_btn.clicked.connect(self._cancel)
        self.start_btn = button(start_text or "Start", "primary")
        self.start_btn.setDefault(True)
        self.start_btn.clicked.connect(self.start)
        self.start_btn.setVisible(bool(start_text))
        row.addWidget(self.open_btn)
        row.addWidget(self.cancel_btn)
        row.addWidget(self.start_btn)
        v.addLayout(row)

    def start(self) -> None:
        if self.state == "running":
            return
        self.state = "running"
        self.start_btn.setVisible(False)
        self.bar.setVisible(True)
        self.status.setVisible(True)
        self.status.setText("Starting…")
        self.cancel_btn.setEnabled(self.cancellable)
        self.worker = self.make_worker()
        self.worker.progress.connect(self._progress)
        self.worker.succeeded.connect(self._done)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _progress(self, p) -> None:
        if p.total:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(1000 * min(1.0, p.done / max(1, p.total))))
        else:
            self.bar.setRange(0, 0)
        self.status.setText(self.fmt(p))

    def _done(self, result) -> None:
        self.result_value = result
        self.state = "cancelled" if self.worker.cancelled else "done"
        self.worker.wait(2000)
        if self.state == "cancelled":
            self.reject()
            return
        self.completed.emit(result)
        if self.close_on_success:
            self.accept()
            return
        self.bar.setRange(0, 1000)
        self.bar.setValue(1000)
        self.status.setVisible(False)
        self.heading.setText("Done")
        self.text.setText(self.summary(result) if self.summary else "Finished.")
        self.cancel_btn.setText("Close")
        self.cancel_btn.setEnabled(True)
        self.cancel_btn.setProperty("variant", "" if self.open_target else "primary")
        theme.repolish(self.cancel_btn)
        if self.open_target:
            self.open_btn.setVisible(True)
            self.open_btn.setProperty("variant", "primary")
            self.open_btn.setIcon(svg_icon("open", theme.ACCENT_TEXT, 16))
            theme.repolish(self.open_btn)
            self.open_btn.setDefault(True)
            self.open_btn.setFocus()
        else:
            self.cancel_btn.setFocus()

    def _failed(self, msg, tb) -> None:
        self.state = "failed"
        if self.worker:
            self.worker.wait(2000)
        self.reject()
        show_error(self.parentWidget(), self.windowTitle(), msg, tb)

    def _open(self) -> None:
        if self.open_target:
            open_path(self.open_target)
        self.accept()

    def _cancel(self) -> None:
        if self.state == "running" and self.worker is not None:
            self.cancel_btn.setEnabled(False)
            self.status.setText("Stopping…")
            self.worker.cancel()
            return
        if self.state in ("done",):
            self.accept()
        else:
            self.reject()

    def closeEvent(self, e):
        if self.state == "running":
            if self.cancellable and self.worker:
                self.worker.cancel()
            e.ignore()
            return
        super().closeEvent(e)

    def reject(self):
        if self.state == "running":
            if self.cancellable and self.worker:
                self._cancel()
            return
        super().reject()


def default_progress_text(p) -> str:
    if p.total and p.total > 200_000:     # bytes (model download)
        mb = 1024 * 1024
        t = f"{p.done / mb:,.0f} of {p.total / mb:,.0f} MB"
        if p.rate:
            t += f" · {p.rate / mb:,.1f} MB/s"
    elif p.total:
        t = f"{fmt_int(p.done)} of {fmt_int(p.total)}"
        if p.message:
            t = f"{p.message} · {t}"
    else:
        t = p.message or "Working…"
    eta = fmt_eta(p.eta_seconds)
    return f"{t} · {eta}" if eta else t


# --------------------------------------------------------------------------- errors


def show_error(parent, title: str, message: str, details: str = "") -> None:
    if details:
        log.error("%s: %s\n%s", title, message, details)
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle(f"{APP_NAME} – {title}" if title else APP_NAME)
    box.setText(f"<b>{title or 'Something went wrong'}</b>")
    box.setInformativeText(message + f"<br><br><span style='color:{theme.FAINT}'>Details were written to "
                                     f"{(app_data_dir() / 'facesort.log')}</span>")
    if details:
        box.setDetailedText(details)
    box.setStandardButtons(QMessageBox.StandardButton.Ok)
    box.setWindowModality(Qt.WindowModality.WindowModal)
    box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    box.open()


def install_excepthook() -> None:
    """Log unexpected exceptions in slots and show a friendly dialog instead of dying silently."""
    prev = sys.excepthook
    busy = {"on": False}

    def hook(etype, value, tb):
        text = "".join(traceback.format_exception(etype, value, tb))
        log.error("Unhandled exception:\n%s", text)
        app = QApplication.instance()
        if app is None or busy["on"] or etype in (KeyboardInterrupt, SystemExit):
            prev(etype, value, tb)
            return
        busy["on"] = True
        try:
            from .workers import friendly_error
            show_error(app.activeWindow(), "Something went wrong", friendly_error(value), text)
        finally:
            busy["on"] = False

    sys.excepthook = hook


def safe_call(fn, default=None, what: str = ""):
    """Call a Library method; log and return default if the engine fails."""
    try:
        return fn()
    except Exception:
        log.exception("Library call failed%s", f" ({what})" if what else "")
        return default


# --------------------------------------------------------------------------- library helpers (gaps in the API)


def create_person_with_faces(lib, name: Optional[str], face_ids: Iterable[int]) -> int:
    """Create a person from unassigned faces. The Library API has no create_person,
    so use one if the library offers it, else fall back to its Database."""
    face_ids = list(face_ids)
    creator = getattr(lib, "create_person", None)
    if callable(creator):
        pid = creator(name or None)
    else:
        pid = lib.db.create_person(name or None)
        lib.db.commit()
    for fid in face_ids:
        lib.assign_face(fid, pid)
    return pid


def delete_library_data(lib, root: str) -> None:
    """Delete everything FaceSort stored for this photo folder (never the photos)."""
    deleter = getattr(lib, "delete_all_data", None)
    if callable(deleter):
        deleter()
        return
    from ..config import library_dir
    d = library_dir(root)
    try:
        lib.close()
    except Exception:
        pass
    shutil.rmtree(d, ignore_errors=False)
