"""Shared bits for the Duplicates page: colours, labels, formatting, the thumbnail loader."""
from __future__ import annotations

import datetime
import logging
from typing import Optional

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPainterPath, QPixmap

from . import theme
from .thumbs import ThumbLoader

log = logging.getLogger("facesort.ui")

GREEN_BG = "#1C3A2A"
GREEN_BORDER = "#2E6B4A"
GREEN_TEXT = "#8FE0B0"
GREEN = "#5FD39A"
BLUE_BG = "#23406E"
BLUE_TEXT = "#CFE0FF"

KIND_LABEL = {"exact": "Exact copies", "near": "Near duplicates", "similar": "Similar shots"}
KIND_SHORT = {"exact": "Exact", "near": "Near", "similar": "Similar"}
KIND_COLORS = {"exact": (GREEN_BG, GREEN_TEXT), "near": (BLUE_BG, BLUE_TEXT),
               "similar": (theme.BADGE_BG, theme.AMBER_LINK)}

TIME_WINDOWS = [("30 seconds", 30.0), ("2 minutes", 120.0), ("10 minutes", 600.0), ("1 hour", 3600.0),
                ("Any time", None)]

MODEL_TEXT = "about 90 MB"

LIST_THUMB = 160                 # px of the thumbnails in the group list
CARD_THUMB = 640                 # px of the big thumbnails in the side-by-side view

STYLE = f"""
QLabel[role="sub"] {{ color: {theme.MUTED}; font-size: 14px; }}
QLabel[role="h2b"] {{ font-size: 16px; font-weight: 600; }}
QLabel[role="tiny"] {{ color: {theme.MUTED}; font-size: 11px; }}
QLabel[role="summary"] {{ color: {theme.TEXT_2}; font-size: 15px; }}
QPushButton[chip="true"] {{ background: {theme.PANEL}; border: 1px solid {theme.BORDER_STRONG}; border-radius: 15px;
                           padding: 0 12px; min-height: 30px; max-height: 30px; font-size: 13px; color: {theme.TEXT_2}; }}
QPushButton[chip="true"]:hover {{ background: {theme.BUTTON_HOVER}; }}
QPushButton[chip="true"]:checked {{ background: {theme.NAV_ACTIVE}; border-color: {theme.ACCENT}; color: #FFFFFF; }}
QPushButton[variant="big"] {{ min-height: 44px; font-size: 15px; }}
QFrame#photoCard {{ background: {theme.PANEL}; border: 1px solid {theme.BORDER}; border-radius: 10px; }}
QFrame#photoCard[state="remove"] {{ background: #1C1517; border: 1px solid {theme.DANGER_BORDER}; }}
QFrame#photoCard[picked="true"] {{ border: 2px solid {theme.ACCENT}; }}
QFrame#actionBar {{ background: {theme.PANEL_2}; border: none; border-top: 1px solid {theme.BORDER}; }}
QFrame#groupPane {{ background: {theme.PANEL_2}; border: none; border-right: 1px solid {theme.BORDER}; }}
QFrame#toast {{ background: #20324F; border: 1px solid {theme.ACCENT}; border-radius: 10px; }}
QFrame#toast QLabel {{ color: #FFFFFF; }}
QFrame#hint {{ background: {theme.AMBER_BG}; border: 1px solid {theme.AMBER_BORDER}; border-radius: 8px; }}
QFrame#hint QLabel {{ color: {theme.AMBER_TEXT}; }}
QFrame#stageRow {{ background: transparent; border: none; }}
"""


def fmt_bytes(n: float) -> str:
    n = float(n or 0)
    if n >= 1e9:
        return f"{n / 1e9:,.1f} GB"
    if n >= 1e6:
        return f"{n / 1e6:,.1f} MB" if n < 1e8 else f"{n / 1e6:,.0f} MB"
    if n >= 1e3:
        return f"{n / 1e3:,.0f} KB"
    return f"{int(n)} bytes"


def fmt_date(ts: Optional[float]) -> str:
    if not ts:
        return ""
    try:
        d = datetime.datetime.fromtimestamp(ts)
    except (OverflowError, OSError, ValueError):
        return ""
    return f"{d.day} {d.strftime('%b %Y %H:%M:%S')}"


def plural(n: int, word: str, many: Optional[str] = None) -> str:
    return f"{n:,} {word if n == 1 else (many or word + 's')}"


def sensitivity_word(v: float) -> str:
    if v < 0.2:
        return "Only very close"
    if v < 0.4:
        return "Close"
    if v <= 0.6:
        return "Balanced"
    if v <= 0.8:
        return "Looser"
    return "Loosest, check more"


def sharpness_hint(s: float, best: float) -> str:
    if best <= 0:
        return ""
    r = s / best
    if r >= 0.98:
        return "Sharpest"
    if r >= 0.8:
        return "Sharp"
    if r >= 0.55:
        return "A bit softer"
    return "Blurrier"


def similarity_text(photo) -> str:
    if photo.keep:
        return "Best copy"
    if photo.kind == "exact" or photo.similarity >= 0.9995:
        return "Identical"
    return f"{photo.similarity:.0%} alike"


# --------------------------------------------------------------------------- thumbnails


class _FinderOpener:
    """ThumbLoader opens `backend.open(root)` per thread; a finder is just constructed."""

    def __init__(self, finder_cls):
        self.finder_cls = finder_cls

    def open(self, root):
        return self.finder_cls(root)


class DupThumbLoader(ThumbLoader):
    """Lazy thumbnails of duplicate photos by path. Keys: ("dup", path, size).
    Each loader thread builds its own finder (the engine caches thumbnails on disk)."""

    def __init__(self, finder_cls, root: str, parent=None):
        super().__init__(_FinderOpener(finder_cls), root, threads=2, cache_size=700, parent=parent)

    @staticmethod
    def _load(finder, key) -> Optional[QImage]:
        _kind, path, size = key
        try:
            img = QImage.fromData(finder.thumbnail(path, size))
            return None if img.isNull() else img
        except Exception as exc:
            log.warning("duplicate thumbnail %s failed: %s", path, exc)
            return None


def draw_thumb(p: QPainter, r: QRectF, pm: Optional[QPixmap], radius: float = 6.0, fit: bool = False,
               bg: str = theme.PANEL_3) -> QRectF:
    """Draw a pixmap into r: cropped to fill (fit=False) or letterboxed (fit=True).
    Returns the rect the image covers."""
    path = QPainterPath()
    path.addRoundedRect(r, radius, radius)
    p.save()
    p.setClipPath(path)
    p.fillRect(r, QColor(bg))
    out = r
    if pm is not None and not pm.isNull():
        pw, ph = pm.width() / pm.devicePixelRatio(), pm.height() / pm.devicePixelRatio()
        if fit:
            s = min(r.width() / pw, r.height() / ph)
            w, h = pw * s, ph * s
            out = QRectF(r.left() + (r.width() - w) / 2, r.top() + (r.height() - h) / 2, w, h)
            p.drawPixmap(out, pm, QRectF(0, 0, pm.width(), pm.height()))
        else:
            s = max(r.width() / pw, r.height() / ph)
            sw, sh = r.width() / s, r.height() / s
            src = QRectF((pw - sw) / 2 * pm.devicePixelRatio(), (ph - sh) / 2 * pm.devicePixelRatio(),
                         sw * pm.devicePixelRatio(), sh * pm.devicePixelRatio())
            p.drawPixmap(r, pm, src)
    p.restore()
    return out


def draw_pill(p: QPainter, x: float, y: float, text: str, bg: str, fg: str, px: int = 11,
              bold: bool = True, right: bool = False, h: float = 20, max_w: float = 0) -> QRectF:
    f = theme.ui_font(px, QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    fm = QFontMetrics(f)
    if max_w and fm.horizontalAdvance(text) + 14 > max_w:
        text = fm.elidedText(text, Qt.TextElideMode.ElideRight, int(max_w - 14))
    w = fm.horizontalAdvance(text) + 14
    r = QRectF(x - w if right else x, y, w, h)
    p.save()
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(bg))
    p.drawRoundedRect(r, h / 2, h / 2)
    p.setFont(f)
    p.setPen(QColor(fg))
    p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)
    p.restore()
    return r


def kind_pill(p: QPainter, x: float, y: float, kind: str, short: bool = True, right: bool = False) -> QRectF:
    bg, fg = KIND_COLORS.get(kind, KIND_COLORS["near"])
    return draw_pill(p, x, y, KIND_SHORT[kind] if short else KIND_LABEL[kind], bg, fg, right=right)
