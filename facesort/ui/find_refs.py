"""Find a person, step 1: reference photos, the name and the search settings."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QImageIOHandler, QImageReader, QPainter, QPen
from PySide6.QtWidgets import (QCheckBox, QDialog, QFileDialog, QFrame, QHBoxLayout, QLineEdit, QPushButton,
                               QScrollArea, QSlider, QVBoxLayout, QWidget)

from ..config import IMAGE_EXTS
from . import theme
from .find_common import (AMBER, BAR_OFF, GREEN, GREEN_TEXT, RED, Spinner, StepPills, bytes_pixmap, hbox,
                          images_in)
from .scan_page import strictness_word
from .widgets import (PersonPickerDialog, app_settings, button, elide_middle, fmt_int, label, lib_setting,
                      safe_call, svg_pixmap)
from .workers import FuncWorker, JobWorker

log = logging.getLogger("facesort.ui")

CARD_MIN, CARD_GAP, FOOTER_H = 190, 14, 58
IMAGE_MAX = 720


@dataclass
class RefEntry:
    """One reference card: a photo path, its analysis (once done) and the user's face pick."""
    path: str
    photo: object = None             # ReferencePhoto
    chosen: Optional[int] = None     # face index the user clicked (status "pick")
    pending: bool = True
    error: str = ""
    image: Optional[QImage] = None   # downscaled upright photo
    scale: float = 1.0               # image px per original px
    image_tried: bool = False
    face_pms: dict = field(default_factory=dict)

    @property
    def status(self) -> str:
        if self.pending:
            return "pending"
        if self.photo is None:
            return "error"
        return self.photo.status

    def face_index(self) -> Optional[int]:
        """The face the search will use, or None."""
        if self.pending or self.photo is None or not self.photo.faces:
            return None
        if self.photo.status in ("no_face", "error"):
            return None
        if self.chosen is not None:
            return self.chosen
        if self.photo.status == "pick":
            return None
        return self.photo.chosen

    @property
    def usable(self) -> bool:
        return self.face_index() is not None

    def face_pm(self, i: int, size: int):
        key = (i, size)
        if key not in self.face_pms:
            self.face_pms[key] = bytes_pixmap(self.photo.faces[i].thumbnail, size)
        return self.face_pms[key]

    def note(self) -> tuple[str, str]:
        """(text, colour) for the status line."""
        st = self.status
        if st == "pending":
            return "Looking for faces…", theme.LINK
        if self.photo is None:
            return self.error or "Couldn't read this photo", RED
        ph = self.photo
        if st == "pick":
            if self.chosen is None:
                return ph.note or f"{len(ph.faces)} faces found: click the right one", AMBER
            if len(ph.faces) == 2:
                side = "left" if self.chosen == 0 else "right"
                return f"Group photo: you picked the {side} face", GREEN
            return f"Group photo: you picked face {self.chosen + 1}", GREEN
        if st in ("no_face", "error"):
            return ph.note or ("No face found" if st == "no_face" else "Couldn't read this photo"), RED
        return ph.note or ("Clear face" if st == "good" else "Used, but counts less"), (GREEN if st == "good" else AMBER)


def load_image(path: str, max_side: int = IMAGE_MAX):
    """Downscaled, upright QImage plus the scale factor (image px per original px). Thread-safe."""
    r = QImageReader(path)
    r.setAutoTransform(True)
    size = r.size()
    if size.isValid() and size.width() > 0:
        f = min(1.0, max_side / max(size.width(), size.height()))
        if f < 1.0:
            r.setScaledSize(QSize(max(1, int(size.width() * f)), max(1, int(size.height() * f))))
    else:
        f = 1.0
    img = r.read()
    if img.isNull():
        return None, 1.0
    if not size.isValid():
        return img, 1.0
    return img, f


class RefCard(QWidget):
    """A reference photo with the chosen face circled, a remove button and a status line."""

    removeClicked = Signal(object)          # RefEntry
    facePicked = Signal(object, int)        # RefEntry, face index

    def __init__(self, entry: RefEntry, parent=None):
        super().__init__(parent)
        self.entry = entry
        self.setMouseTracking(True)
        self._name_font = theme.ui_font(11)
        self._note_font = theme.ui_font(12)
        self.remove = QPushButton("✕", self)
        self.remove.setFixedSize(28, 28)
        self.remove.setCursor(Qt.CursorShape.PointingHandCursor)
        self.remove.setToolTip("Remove this photo")
        self.remove.setAccessibleName(f"Remove {os.path.basename(entry.path)}")
        self.remove.setStyleSheet("QPushButton { background: rgba(10,12,16,205); border: none; border-radius: 14px;"
                                  f" color: {theme.TEXT_2}; font-size: 13px; padding: 0; min-height: 0; }}"
                                  "QPushButton:hover { background: rgba(60,20,24,230); color: #FFFFFF; }"
                                  f"QPushButton:focus {{ border: 1px solid {theme.ACCENT}; }}")
        self.remove.clicked.connect(lambda: self.removeClicked.emit(self.entry))
        self.spinner = Spinner(30, self)
        self.sync()

    def sync(self) -> None:
        e = self.entry
        self.spinner.setVisible(e.pending)
        text, _c = e.note()
        self.setAccessibleName(f"{os.path.basename(e.path)}: {text}")
        self.setToolTip(e.path)
        self.setCursor(Qt.CursorShape.PointingHandCursor if e.status == "pick" else Qt.CursorShape.ArrowCursor)
        self.update()

    def image_rect(self) -> QRectF:
        w = self.width()
        return QRectF(0, 0, w, round(w * 3 / 4))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.remove.move(self.width() - 34, 6)
        ir = self.image_rect()
        self.spinner.move(int(ir.center().x() - 15), int(ir.center().y() - 15))

    # ---- face circles for "pick" photos ----
    def pick_rects(self) -> list[QRectF]:
        e = self.entry
        n = len(e.photo.faces) if e.photo is not None else 0
        if not n:
            return []
        ir = self.image_rect()
        gap = 8
        d = min(ir.width() * 0.44, (ir.width() - 16 - gap * (n - 1)) / n, ir.height() * 0.72)
        total = n * d + (n - 1) * gap
        x0 = ir.center().x() - total / 2
        y = ir.bottom() - d - ir.height() * 0.08
        return [QRectF(x0 + i * (d + gap), y, d, d) for i in range(n)]

    def mousePressEvent(self, ev):
        if self.entry.status == "pick" and ev.button() == Qt.MouseButton.LeftButton:
            for i, r in enumerate(self.pick_rects()):
                if r.contains(ev.position()):
                    self.facePicked.emit(self.entry, i)
                    return
        super().mousePressEvent(ev)

    # ---- painting ----
    def paintEvent(self, _e):
        e = self.entry
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
                         | QPainter.RenderHint.TextAntialiasing)
        full = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        text, colour = e.note()
        warn = colour in (AMBER, RED)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.PANEL))
        p.drawRoundedRect(full, 10, 10)
        ir = self.image_rect()
        from PySide6.QtGui import QPainterPath
        clip = QPainterPath()
        clip.addRoundedRect(ir.adjusted(0.5, 0.5, -0.5, 10), 10, 10)
        top = QPainterPath()
        top.addRect(ir)
        p.setClipPath(clip.intersected(top))
        p.fillRect(ir, QColor("#2B3A4F"))
        self._paint_image(p, ir)
        p.setClipping(False)
        # file name chip
        p.setFont(self._name_font)
        fm = QFontMetrics(self._name_font)
        name = fm.elidedText(os.path.basename(e.path), Qt.TextElideMode.ElideMiddle, int(ir.width() - 60))
        cr = QRectF(8, 8, fm.horizontalAdvance(name) + 14, 20)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(10, 12, 16, 205))
        p.drawRoundedRect(cr, 4, 4)
        p.setPen(QColor(theme.TEXT_2))
        p.drawText(cr, Qt.AlignmentFlag.AlignCenter, name)
        # status line
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(colour))
        p.drawEllipse(QRectF(12, ir.bottom() + 15, 8, 8))
        p.setFont(self._note_font)
        p.setPen(QColor(colour))
        p.drawText(QRectF(28, ir.bottom() + 10, self.width() - 40, FOOTER_H - 14),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, text)
        # border
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(theme.AMBER_BORDER if warn else theme.BORDER), 1))
        p.drawRoundedRect(full, 10, 10)
        p.end()

    def _paint_photo_region(self, p: QPainter, ir: QRectF, focus: Optional[QRectF]) -> Optional[tuple]:
        """Draw the photo into ir, zoomed around `focus` (image px). Returns (sx, sy, ox, oy) mapping."""
        img = self.entry.image
        if img is None:
            return None
        iw, ih = img.width(), img.height()
        aspect = ir.width() / ir.height()
        if focus is not None:
            h = min(ih, max(focus.height() * 2.3, ih * 0.2))
            w = h * aspect
            if w > iw:
                w = iw
                h = w / aspect
            cx, cy = focus.center().x(), focus.center().y() + focus.height() * 0.15
        else:                                   # whole photo, cropped to fill
            if iw / ih > aspect:
                h, w = ih, ih * aspect
            else:
                w, h = iw, iw / aspect
            cx, cy = iw / 2, ih / 2
        x = min(max(0.0, cx - w / 2), iw - w)
        y = min(max(0.0, cy - h / 2), ih - h)
        src = QRectF(x, y, w, h)
        p.drawImage(ir, img, src)
        sx, sy = ir.width() / w, ir.height() / h
        return sx, sy, ir.left() - x * sx, ir.top() - y * sy

    def _paint_image(self, p: QPainter, ir: QRectF) -> None:
        e = self.entry
        st = e.status
        if st == "pending":
            if e.image is not None:
                p.setOpacity(0.45)
                self._paint_photo_region(p, ir, None)
                p.setOpacity(1.0)
            return
        ph = e.photo
        if st == "pick":
            if e.image is not None:
                p.setOpacity(0.35)
                self._paint_photo_region(p, ir, None)
                p.setOpacity(1.0)
            else:
                p.fillRect(ir, QColor("#3A3040"))
            for i, r in enumerate(self.pick_rects()):
                chosen = e.chosen == i
                p.setOpacity(1.0 if e.chosen is None or chosen else 0.45)
                pm = e.face_pm(i, int(r.width()))
                if pm is not None:
                    p.drawPixmap(r.toRect(), pm)
                else:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(theme.PANEL_3))
                    p.drawEllipse(r)
                p.setBrush(Qt.BrushStyle.NoBrush)
                if chosen:
                    p.setPen(QPen(QColor(GREEN), 3))
                else:
                    p.setPen(QPen(QColor(theme.FAINT), 2, Qt.PenStyle.DashLine))
                p.drawEllipse(r.adjusted(1.5, 1.5, -1.5, -1.5))
            p.setOpacity(1.0)
            return
        fi = e.face_index()
        ring = QColor(GREEN if st == "good" else AMBER)
        if fi is None:                       # no face / error: just the photo, dimmed
            p.setOpacity(0.5)
            if self._paint_photo_region(p, ir, None) is None:
                p.fillRect(ir, QColor("#2F3340"))
            p.setOpacity(1.0)
            return
        face = ph.faces[fi]
        box = QRectF(QPointF(face.box[0] * e.scale, face.box[1] * e.scale),
                     QPointF(face.box[2] * e.scale, face.box[3] * e.scale))
        m = self._paint_photo_region(p, ir, box) if e.image is not None else None
        if m is None:                        # photo not readable here: show the face crop like the mockup
            d = ir.width() * 0.58
            r = QRectF(ir.center().x() - d / 2, ir.bottom() - d * 0.98, d, d)
            pm = e.face_pm(fi, int(d))
            if pm is not None:
                p.drawPixmap(r.toRect(), pm)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(ring, 3))
            p.drawEllipse(r.adjusted(1.5, 1.5, -1.5, -1.5))
            return
        sx, sy, ox, oy = m
        c = QPointF(box.center().x() * sx + ox, box.center().y() * sy + oy)
        rad = max(box.width() * sx, box.height() * sy) * 0.62
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(0, 0, 0, 90), 5))
        p.drawEllipse(c, rad, rad)
        p.setPen(QPen(ring, 3))
        p.drawEllipse(c, rad, rad)


class AddTile(QFrame):
    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Add another photo")
        self._hover = False

    def enterEvent(self, e):
        self._hover = True
        self.update()

    def leaveEvent(self, e):
        self._hover = False
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.clicked.emit()
            return
        super().keyPressEvent(e)

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        hot = self._hover or self.hasFocus()
        p.setPen(QPen(QColor(theme.ACCENT if hot else theme.BORDER_STRONG), 1, Qt.PenStyle.DashLine))
        p.setBrush(QColor("#131A26") if hot else Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(r, 10, 10)
        col = QColor(theme.LINK if hot else theme.FAINT)
        p.setPen(col)
        p.setFont(theme.ui_font(28))
        c = r.center()
        p.drawText(QRectF(r.left(), c.y() - 34, r.width(), 34), Qt.AlignmentFlag.AlignCenter, "+")
        p.setFont(theme.ui_font(13))
        p.drawText(QRectF(r.left(), c.y() + 2, r.width(), 22), Qt.AlignmentFlag.AlignCenter, "Add another photo")
        p.end()


class CardFlow(QWidget):
    """Lays reference cards out in equal columns (min 190 px) and sizes itself to fit."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.items: list[QWidget] = []

    def set_items(self, items: list[QWidget]) -> None:
        for w in self.items:
            if w not in items:
                w.setParent(None)
                w.deleteLater()
        self.items = list(items)
        for w in self.items:
            if w.parent() is not self:
                w.setParent(self)
            w.show()
        self.relayout()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.relayout()

    def relayout(self) -> None:
        w = self.width()
        if w <= 0:
            return
        cols = max(1, (w + CARD_GAP) // (CARD_MIN + CARD_GAP))
        cw = (w - CARD_GAP * (cols - 1)) / cols
        ch = round(cw * 3 / 4) + FOOTER_H
        for i, item in enumerate(self.items):
            r, c = divmod(i, cols)
            item.setGeometry(int(c * (cw + CARD_GAP)), int(r * (ch + CARD_GAP)), int(cw), int(ch))
        rows = max(1, -(-len(self.items) // cols))
        h = int(rows * ch + (rows - 1) * CARD_GAP)
        if self.minimumHeight() != h:
            self.setMinimumHeight(h)
            self.setMaximumHeight(h)


class StrengthBars(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(6)
        self.n, self.colour = 0, GREEN

    def set_value(self, n: int, colour: str) -> None:
        self.n, self.colour = n, colour
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        gap = 4
        w = (self.width() - gap * 4) / 5
        for i in range(5):
            p.setBrush(QColor(self.colour if i < self.n else BAR_OFF))
            p.drawRoundedRect(QRectF(i * (w + gap), 0, w, 6), 3, 3)
        p.end()


class DropZone(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("dropZone")
        self.setProperty("hover", "false")

    def set_hover(self, on: bool) -> None:
        self.setProperty("hover", "true" if on else "false")
        theme.repolish(self)


class RefsStep(QWidget):
    searchRequested = Signal()
    stepClicked = Signal(int)
    browseRootRequested = Signal(str)

    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx                       # FindPage: backend, lib, loader, root, scan_running
        self.entries: list[RefEntry] = []
        self.cards: dict[int, RefCard] = {}  # id(entry) -> card
        self._queue: list[list[str]] = []
        self._worker: Optional[JobWorker] = None
        self._person_worker: Optional[JobWorker] = None
        self._image_workers: list[FuncWorker] = []
        self._count_worker: Optional[FuncWorker] = None
        self._out_edited = False
        self.reference = None                # last ReferenceSet from build_reference
        self.from_person: Optional[int] = None
        self.setAcceptDrops(True)

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        main = QWidget()
        main.setObjectName("content")
        mv = QVBoxLayout(main)
        mv.setContentsMargins(28, 24, 28, 24)
        mv.setSpacing(18)
        self.pills = StepPills(0)
        self.pills.stepClicked.connect(self.stepClicked)
        mv.addWidget(self.pills)
        head = QVBoxLayout()
        head.setSpacing(6)
        head.addWidget(label("Find one person", "h1big"))
        intro = label("Give FaceSort 4 or 5 photos of someone. It learns their face from those, searches your "
                      "whole library for them, and copies every match into one folder.", "sub", wrap=True)
        intro.setMaximumWidth(720)
        head.addWidget(intro)
        mv.addLayout(head)

        self.drop = DropZone()
        dz = QHBoxLayout(self.drop)
        dz.setContentsMargins(22, 22, 22, 22)
        dz.setSpacing(18)
        ic = label()
        ic.setPixmap(svg_pixmap("image-add", theme.LINK, 44, stroke=1.6))
        dz.addWidget(ic)
        dt = QVBoxLayout()
        dt.setSpacing(4)
        t = label("Drop photos of this person here")
        t.setStyleSheet("font-size: 15px; font-weight: 600;")
        dt.addWidget(t)
        dt.addWidget(label("Or pick a person you already named in People. Different ages, angles and lighting "
                           "work best.", "muted", wrap=True))
        dz.addLayout(dt, 1)
        self.choose_btn = button("Choose photos…")
        self.choose_btn.setMinimumHeight(40)
        self.choose_btn.clicked.connect(self.choose_photos)
        self.person_btn = button("Use a named person…")
        self.person_btn.setMinimumHeight(40)
        self.person_btn.clicked.connect(self.choose_person)
        dz.addWidget(self.choose_btn)
        dz.addWidget(self.person_btn)
        mv.addWidget(self.drop)

        rh = QHBoxLayout()
        self.refs_title = label("Reference photos (0)", "h2b")
        rh.addWidget(self.refs_title)
        rh.addStretch(1)
        self.refs_hint = label("The face FaceSort will use is circled in each photo", "faint")
        rh.addWidget(self.refs_hint)
        mv.addLayout(rh)
        self.flow = CardFlow()
        self.add_tile = AddTile()
        self.add_tile.clicked.connect(self.choose_photos)
        mv.addWidget(self.flow)
        mv.addStretch(1)
        scroll.setWidget(main)
        outer.addWidget(scroll, 1)

        # ---- right panel ----
        aside = QFrame()
        aside.setObjectName("aside")
        aside.setFixedWidth(360)
        av = QVBoxLayout(aside)
        av.setContentsMargins(22, 22, 22, 22)
        av.setSpacing(18)
        self.name_edit = QLineEdit()
        self.name_edit.setProperty("big", "true")
        self.name_edit.setProperty("accent", "true")
        self.name_edit.setPlaceholderText("Their name, e.g. Grandpa Joe")
        self.name_edit.setAccessibleName("Who is this?")
        av.addWidget(self._field("Who is this?", self.name_edit))

        sc = QFrame()
        sc.setObjectName("strengthCard")
        sv = QVBoxLayout(sc)
        sv.setContentsMargins(14, 14, 14, 14)
        sv.setSpacing(10)
        top = QHBoxLayout()
        st = label("Reference strength")
        st.setStyleSheet("font-weight: 600;")
        top.addWidget(st)
        top.addStretch(1)
        self.strength_word = label("")
        top.addWidget(self.strength_word)
        sv.addLayout(top)
        self.bars = StrengthBars()
        sv.addWidget(self.bars)
        self.strength_note = label("", "faint", wrap=True)
        self.strength_note.setStyleSheet(f"color: {theme.MUTED};")
        sv.addWidget(self.strength_note)
        av.addWidget(sc)

        self.where = QLineEdit()
        self.where.setReadOnly(True)
        self.where.setAccessibleName("Search in")
        self.where_btn = button("Browse", tip="Search a different photo folder")
        self.where_btn.clicked.connect(self._browse_root)
        self.where_info = label("", "faint", wrap=True)
        w = QWidget()
        wl = QVBoxLayout(w)
        wl.setContentsMargins(0, 0, 0, 0)
        wl.setSpacing(6)
        wl.addWidget(label("Search in", "label"))
        wl.addLayout(hbox(self.where, self.where_btn))
        wl.addWidget(self.where_info)
        av.addWidget(w)

        sw = QWidget()
        sl = QVBoxLayout(sw)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(6)
        self.strict_word = label("Balanced")
        sl.addLayout(hbox(label("Match strictness", "label"), self.strict_word, stretch_at=1))
        self.strict = QSlider(Qt.Orientation.Horizontal)
        self.strict.setRange(0, 100)
        self.strict.setValue(55)
        self.strict.setPageStep(10)
        self.strict.setFixedHeight(24)
        self.strict.setAccessibleName("Match strictness")
        self.strict.setAccessibleDescription("Left: find more, check more. Right: fewer mistakes.")
        self.strict.valueChanged.connect(lambda v: self.strict_word.setText(strictness_word(v / 100)))
        sl.addWidget(self.strict)
        sl.addLayout(hbox(label("Find more, check more", "faint"), label("Fewer mistakes", "faint"), stretch_at=1))
        av.addWidget(sw)

        self.out_edit = QLineEdit()
        self.out_edit.setAccessibleName("Put matches in")
        self.out_edit.textEdited.connect(lambda _t: setattr(self, "_out_edited", True))
        av.addWidget(self._field("Put matches in", self.out_edit))

        cb = QVBoxLayout()
        cb.setSpacing(8)
        self.add_people = QCheckBox("Also add this person to People")
        self.add_people.setChecked(True)
        self.small_faces = QCheckBox("Include photos where they are small\nin the background")
        cb.addWidget(self.add_people)
        cb.addWidget(self.small_faces)
        av.addLayout(cb)
        av.addStretch(1)
        self.search_btn = button("Search", "primary")
        self.search_btn.setProperty("variant", "primary")
        self.search_btn.setMinimumHeight(46)
        self.search_btn.setStyleSheet("font-size: 15px;")
        self.search_btn.clicked.connect(self._search_clicked)
        av.addWidget(self.search_btn)
        outer.addWidget(aside)

        self._strength_timer = QTimer(self)
        self._strength_timer.setSingleShot(True)
        self._strength_timer.setInterval(200)
        self._strength_timer.timeout.connect(self.update_strength)
        self.name_edit.textChanged.connect(self._name_changed)
        self._rebuild_cards()
        self.update_strength()

    @staticmethod
    def _field(text: str, widget: QWidget) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        lb = label(text, "label")
        lb.setBuddy(widget)
        v.addWidget(lb)
        v.addWidget(widget)
        return w

    # ------------------------------------------------------------------ library
    def library_changed(self) -> None:
        root = self.ctx.root
        self.where.setText(f"{root} (all subfolders)" if root else "")
        self.where.setToolTip(root or "")
        self.where.setCursorPosition(0)
        if root:
            self.strict.setValue(int(float(lib_setting(root, "find_strictness",
                                                       lib_setting(root, "strictness", 0.55)) or 0.55) * 100))
        self._out_edited = False
        self._update_out()
        self.refresh_counts()
        self._sync()

    def refresh_counts(self) -> None:
        lib = self.ctx.lib
        if lib is None:
            self.where_info.setText("")
            return
        st = safe_call(lib.stats, {}, "stats") or {}
        done = int(st.get("done", 0) or 0)
        self._scanned = done
        self.where_info.setText(f"{fmt_int(done)} photos already scanned. Counting the rest…")
        backend, root = self.ctx.backend, self.ctx.root

        def count():
            lb = backend.open(root)
            try:
                return lb.count_images()
            finally:
                lb.close()

        w = FuncWorker(count, "count", self)
        w.succeeded.connect(lambda n, root=root: self._counted(root, n))
        w.failed.connect(lambda *_: self._counted(root, None))
        self._count_worker = w
        w.start()

    def _counted(self, root, n) -> None:
        if root != self.ctx.root:
            return
        done = getattr(self, "_scanned", 0)
        secs = max(1, round(done / 20000))
        fast = f"so those are searched in about {secs} second{'s' if secs != 1 else ''}"
        if n is None:
            self.where_info.setText(f"{fmt_int(done)} photos already scanned, {fast}.")
        elif n <= done:
            self.where_info.setText(f"{fmt_int(n)} photos, all already scanned, so the search takes about "
                                    f"{secs} second{'s' if secs != 1 else ''}.")
        elif done:
            self.where_info.setText(f"{fmt_int(n)} photos. {fmt_int(done)} are already scanned, {fast}. "
                                    "The rest are scanned on the GPU.")
        else:
            self.where_info.setText(f"{fmt_int(n)} photos. None are scanned yet, so FaceSort scans them on the "
                                    "GPU while it searches.")

    def _browse_root(self) -> None:
        start = self.ctx.root if self.ctx.root and os.path.isdir(self.ctx.root) else ""
        d = QFileDialog.getExistingDirectory(self, "Search which photo folder?", start)
        if d:
            self.browseRootRequested.emit(os.path.normpath(d))

    # ------------------------------------------------------------------ name / output
    def name(self) -> str:
        return self.name_edit.text().strip()

    def _name_changed(self, _t=None) -> None:
        n = self.name() or "this person"
        self.add_people.setText(f"Also add {n} to People")
        self._update_out()
        self._sync()
        self._strength_timer.start()

    def default_output_dir(self, name: str) -> str:
        root = self.ctx.root or ""
        base = lib_setting(root, "find_output_parent", "") if root else ""
        if not base and root:
            base = lib_setting(root, "output_dir", "") or ""
        if not base and self.ctx.lib is not None:
            dirs = safe_call(getattr(self.ctx.lib, "export_dirs", lambda: []), [], "export_dirs") or []
            base = dirs[0] if dirs else ""
        if not base and root:
            base = os.path.join(os.path.dirname(root.rstrip("/\\")) or root, "Photos Sorted")
        from .widgets import folder_name
        safe = folder_name(type("P", (), {"id": 0, "name": name})()) if name else ""
        return os.path.join(base, safe) if safe else base

    def _update_out(self) -> None:
        if not self._out_edited:
            self.out_edit.setText(self.default_output_dir(self.name()))

    def output_dir(self) -> str:
        return self.out_edit.text().strip()

    # ------------------------------------------------------------------ adding photos
    def choose_photos(self) -> None:
        start = lib_setting(self.ctx.root, "find_ref_dir", "") if self.ctx.root else ""
        exts = " ".join(f"*{e}" for e in sorted(IMAGE_EXTS))
        files, _ = QFileDialog.getOpenFileNames(self, "Choose photos of this person", start,
                                                f"Photos ({exts});;All files (*)")
        if files:
            if self.ctx.root:
                from .widgets import set_lib_setting
                set_lib_setting(self.ctx.root, "find_ref_dir", os.path.dirname(files[0]))
            self.add_paths(files)

    def add_paths(self, paths) -> int:
        """Add image files (folders contribute the images inside). Returns how many were added."""
        have = {os.path.normcase(os.path.abspath(e.path)) for e in self.entries}
        new = []
        for p in images_in(paths):
            k = os.path.normcase(os.path.abspath(p))
            if k not in have:
                have.add(k)
                new.append(p)
        if not new:
            return 0
        for p in new:
            self.entries.append(RefEntry(p))
        self._rebuild_cards()
        self._load_images([e for e in self.entries if e.path in set(new)])
        self._queue.append(new)
        self._next_batch()
        self._sync()
        return len(new)

    def _device(self) -> str:
        return app_settings().value("default_device", "auto") or "auto"

    def _next_batch(self) -> None:
        if self._worker is not None or not self._queue or self.ctx.lib is None:
            return
        batch = self._queue.pop(0)
        device = self._device()

        def job(lib, _report, _cancel, _pause):
            return lib.analyze_reference_photos(batch, device)

        w = JobWorker(job, self.ctx.backend, self.ctx.root, "analyze-refs", self)
        w.succeeded.connect(lambda res, w=w, batch=batch: self._analyzed(w, batch, res))
        w.failed.connect(lambda msg, tb, w=w, batch=batch: self._analyze_failed(w, batch, msg))
        self._worker = w
        w.start()

    def _finish_worker(self, w) -> None:
        w.wait(2000)
        w.deleteLater()
        if self._worker is w:
            self._worker = None

    def _analyzed(self, w, batch, result) -> None:
        self._finish_worker(w)
        result = list(result or [])
        by_path = {}
        for i, path in enumerate(batch):
            rp = result[i] if i < len(result) else None
            if rp is not None and getattr(rp, "path", path) != path:
                rp = next((r for r in result if r.path == path), rp)
            by_path[path] = rp
        for e in self.entries:
            if e.pending and e.path in by_path:
                e.pending = False
                e.photo = by_path[e.path]
                if e.photo is None:
                    e.error = "Couldn't read this photo"
        self._after_change()
        self._next_batch()

    def _analyze_failed(self, w, batch, msg) -> None:
        self._finish_worker(w)
        for e in self.entries:
            if e.pending and e.path in batch:
                e.pending = False
                e.error = msg.splitlines()[0] if msg else "Couldn't analyse this photo"
        self._after_change()
        self._next_batch()

    def _load_images(self, entries) -> None:
        entries = [e for e in entries if not e.image_tried]
        if not entries:
            return
        for e in entries:
            e.image_tried = True
        paths = [e.path for e in entries]

        def load():
            return {p: load_image(p) for p in paths}

        fw = FuncWorker(load, "ref-images", self)
        fw.succeeded.connect(self._images_loaded)
        self._image_workers = [x for x in self._image_workers if x.isRunning()] + [fw]
        fw.start()

    def _images_loaded(self, images: dict) -> None:
        for e in self.entries:
            if e.path in images:
                img, scale = images[e.path]
                if img is not None:
                    e.image, e.scale = img, scale
                card = self.cards.get(id(e))
                if card is not None:
                    card.update()

    def choose_person(self) -> None:
        lib = self.ctx.lib
        if lib is None:
            return
        people = [p for p in (safe_call(lambda: lib.people(), [], "people") or []) if p.name]
        if not people:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.information(self, "No named people yet",
                                    "Name someone on the People page first, or drop a few photos of them here.")
            return
        dlg = PersonPickerDialog(self.window(), people, self.ctx.loader, "Use a named person", "Use these faces",
                                 intro="FaceSort uses the best, most varied faces it already knows for this person "
                                       "as reference photos.")
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.chosen_id is not None:
            self.add_person(dlg.chosen_id)

    def add_person(self, person_id: int) -> bool:
        """Use a named person's best faces as references (runs in a worker)."""
        lib = self.ctx.lib
        if lib is None or self._person_worker is not None:
            return False
        person = safe_call(lambda: lib.person(person_id), None, "person")
        if person is not None and person.name and not self.name():
            self.name_edit.setText(person.name)
        self.from_person = person_id
        self.refs_hint.setText(f"Getting the best faces of {person.display_name if person else 'this person'}…")
        self.person_btn.setEnabled(False)

        def job(lb, _r, _c, _p):
            return lb.reference_from_person(person_id)

        w = JobWorker(job, self.ctx.backend, self.ctx.root, "ref-person", self)
        w.succeeded.connect(lambda res, w=w: self._person_done(w, res))
        w.failed.connect(lambda msg, tb, w=w: self._person_done(w, None, msg, tb))
        self._person_worker = w
        w.start()
        return True

    def _person_done(self, w, result, msg: str = "", tb: str = "") -> None:
        w.wait(2000)
        w.deleteLater()
        self._person_worker = None
        self.person_btn.setEnabled(True)
        self.refs_hint.setText("The face FaceSort will use is circled in each photo")
        if result is None:
            from . import widgets
            widgets.show_error(self, "Couldn't use that person", msg, tb)
            return
        have = {os.path.normcase(e.path) for e in self.entries}
        added = []
        for rp in result:
            if os.path.normcase(rp.path) in have:
                continue
            e = RefEntry(rp.path, photo=rp, pending=False)
            self.entries.append(e)
            added.append(e)
        self._rebuild_cards()
        self._load_images(added)
        self._after_change()

    # ------------------------------------------------------------------ cards
    def _rebuild_cards(self) -> None:
        keep = {}
        for e in self.entries:
            card = self.cards.get(id(e))
            if card is None:
                card = RefCard(e)
                card.removeClicked.connect(self.remove_entry)
                card.facePicked.connect(lambda entry, i: self.choose_face(self.entries.index(entry), i))
            keep[id(e)] = card
        for k, card in self.cards.items():
            if k not in keep:
                card.setParent(None)
                card.deleteLater()
        self.cards = keep
        self.flow.set_items([keep[id(e)] for e in self.entries] + [self.add_tile])
        self.refs_title.setText(f"Reference photos ({len(self.entries)})")
        self.refs_hint.setVisible(bool(self.entries))

    def remove_entry(self, entry: RefEntry) -> None:
        if entry in self.entries:
            self.entries.remove(entry)
        self._rebuild_cards()
        self._after_change()

    def choose_face(self, entry_index: int, face_index: int) -> None:
        """The user clicked the right face in a group photo (stores chosen[photo] = face)."""
        e = self.entries[entry_index]
        if e.photo is None or not (0 <= face_index < len(e.photo.faces)):
            return
        e.chosen = None if e.chosen == face_index and e.photo.status == "pick" else face_index
        self._after_change()

    def _after_change(self) -> None:
        for e in self.entries:
            card = self.cards.get(id(e))
            if card is not None:
                card.sync()
        self._strength_timer.start()
        self._sync()

    # ------------------------------------------------------------------ strength / search
    def analyzing(self) -> bool:
        return any(e.pending for e in self.entries) or self._person_worker is not None

    def usable_entries(self) -> list[RefEntry]:
        return [e for e in self.entries if e.usable]

    def reference_inputs(self) -> tuple[list, dict]:
        """(photos, chosen) for Library.build_reference: analysed photos with a usable face."""
        photos, chosen = [], {}
        for e in self.usable_entries():
            if e.chosen is not None:
                chosen[len(photos)] = e.chosen
            photos.append(e.photo)
        return photos, chosen

    def update_strength(self) -> None:
        photos, chosen = self.reference_inputs()
        lib = self.ctx.lib
        self.reference = None
        if not photos or lib is None:
            self.bars.set_value(0, GREEN)
            self.strength_word.setText("")
            waiting = self.analyzing()
            self.strength_note.setText("Looking at your photos…" if waiting else
                                       "Add 4 or 5 photos of this person: different ages, angles and lighting "
                                       "work best.")
            self._sync()
            return
        try:
            ref = lib.build_reference(self.name() or "this person", photos, chosen)
        except ValueError as exc:
            self.bars.set_value(0, GREEN)
            self.strength_word.setText("")
            self.strength_note.setText(str(exc) or "None of these photos has a usable face yet.")
            self._sync()
            return
        except Exception:
            log.exception("build_reference failed")
            self.bars.set_value(0, GREEN)
            self.strength_word.setText("")
            self.strength_note.setText("Couldn't judge these photos.")
            self._sync()
            return
        self.reference = ref
        n = len(photos)
        if ref.strength == "strong":
            bars, col, txt, word = (5 if n >= 6 else 4), GREEN, GREEN_TEXT, "Strong"
        elif ref.strength == "ok":
            bars, col, txt, word = 3, theme.ACCENT, theme.LINK, "Good"
        else:
            bars, col, txt, word = (2 if n >= 2 else 1), AMBER, AMBER, "Weak"
        self.bars.set_value(bars, col)
        self.strength_word.setText(word)
        self.strength_word.setStyleSheet(f"color: {txt}; font-weight: 600;")
        self.strength_note.setText(ref.strength_note or "")
        self._sync()

    def _sync(self) -> None:
        name = self.name()
        self.search_btn.setText(f"Search for {elide_middle(name, 28)}" if name else "Search")
        ok = bool(self.usable_entries()) and bool(name) and self.ctx.lib is not None
        tip = ""
        if self.ctx.lib is None:
            tip = "Open a photo library first (New scan)"
        elif not self.usable_entries():
            tip = "Add at least one photo with a clear face of this person"
        elif not name:
            tip = "Type who this is"
        elif self.analyzing():
            tip = "Wait until FaceSort has looked at every photo"
            ok = False
        elif getattr(self.ctx, "scan_running", False):
            tip = "Wait for the scan to finish (both need the GPU)"
            ok = False
        elif getattr(self.ctx, "busy", False):
            ok = False
        self.search_btn.setEnabled(ok)
        self.search_btn.setToolTip(tip)

    def _search_clicked(self) -> None:
        self._strength_timer.stop()
        self.update_strength()
        if self.search_btn.isEnabled():
            self.searchRequested.emit()

    def avatar_bytes(self) -> Optional[bytes]:
        for e in self.usable_entries():
            return e.photo.faces[e.face_index()].thumbnail
        return None

    def reset(self) -> None:
        self.entries = []
        self.from_person = None
        self.name_edit.clear()
        self._out_edited = False
        self._rebuild_cards()
        self._update_out()
        self.update_strength()

    def shutdown(self) -> None:
        self._queue.clear()
        for w in (self._worker, self._person_worker):
            if w is not None:
                w.wait(5000)

    # ------------------------------------------------------------------ drag and drop
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()
            self.drop.set_hover(True)
        else:
            e.ignore()

    def dragMoveEvent(self, e):
        e.acceptProposedAction()

    def dragLeaveEvent(self, e):
        self.drop.set_hover(False)

    def dropEvent(self, e):
        self.drop.set_hover(False)
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if paths:
            e.acceptProposedAction()
            self.add_paths(paths)
