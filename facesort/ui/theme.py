"""Colours, palette and the Qt style sheet (dark, Windows 11 like)."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

from ..config import app_data_dir

BG = "#0F1115"
PANEL = "#171A20"
PANEL_2 = "#14171C"
PANEL_3 = "#1A1E25"
BORDER = "#262A33"
BORDER_STRONG = "#3A404C"
BUTTON = "#1F232B"
BUTTON_HOVER = "#272C36"
TEXT = "#E6E8EC"
TEXT_2 = "#C9CDD4"
MUTED = "#A3A9B4"
FAINT = "#8A909C"
ACCENT = "#4C8DF6"
ACCENT_HOVER = "#6A9FF8"
ACCENT_PRESSED = "#3F7BE0"
ACCENT_TEXT = "#0B1220"
LINK = "#7DB3FF"
SELECTED_BG = "#1C2638"
NAV_ACTIVE = "#1F2D45"
AMBER_BG = "#2A2112"
AMBER_BORDER = "#5A4217"
AMBER_TEXT = "#FFD79A"
AMBER_LINK = "#FFC979"
BADGE_BG = "#4A3315"
DANGER = "#F07B7B"
DANGER_BG = "#3A1A1C"
DANGER_BORDER = "#6B2D31"

FONT_FAMILIES = ["Inter", "Segoe UI Variable Text", "Segoe UI", "Helvetica Neue", "Arial", "sans-serif"]
MONO_FAMILIES = ["Cascadia Mono", "Consolas", "DejaVu Sans Mono", "monospace"]

# Distinct, muted tints for placeholder avatars (from the mockup).
TINTS = ["#3B5BA9", "#8A4FA8", "#2F8574", "#A8613A", "#5A6B8C", "#99426A", "#3F7FA0", "#7A7A2F",
         "#4D5FB3", "#2E7D4F", "#9A4E4E", "#5E4AA0"]


def tint_for(key: int) -> QColor:
    return QColor(TINTS[key % len(TINTS)])


def ui_font(px: int = 13, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    f = QFont()
    f.setFamilies(FONT_FAMILIES)
    f.setPixelSize(px)
    f.setWeight(weight)
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return f


def mono_font(px: int = 12) -> QFont:
    f = QFont()
    f.setFamilies(MONO_FAMILIES)
    f.setStyleHint(QFont.StyleHint.Monospace)
    f.setPixelSize(px)
    return f


def _asset_dir() -> Path:
    d = app_data_dir() / "ui-assets"
    d.mkdir(parents=True, exist_ok=True)
    assets = {
        "chevron-down.svg": f'<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="{MUTED}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M6 9l6 6 6-6"/></svg>',
        "chevron-up.svg": f'<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="{MUTED}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M6 15l6-6 6 6"/></svg>',
        "check.svg": f'<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="{ACCENT_TEXT}" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
    }
    for name, svg in assets.items():
        p = d / name
        if not p.exists() or p.read_text(encoding="utf-8") != svg:
            p.write_text(svg, encoding="utf-8")
    return d


def palette() -> QPalette:
    p = QPalette()
    c = QColor
    roles = {
        QPalette.ColorRole.Window: BG, QPalette.ColorRole.WindowText: TEXT,
        QPalette.ColorRole.Base: BG, QPalette.ColorRole.AlternateBase: PANEL,
        QPalette.ColorRole.Text: TEXT, QPalette.ColorRole.Button: BUTTON,
        QPalette.ColorRole.ButtonText: TEXT, QPalette.ColorRole.Highlight: ACCENT,
        QPalette.ColorRole.HighlightedText: ACCENT_TEXT, QPalette.ColorRole.ToolTipBase: BUTTON,
        QPalette.ColorRole.ToolTipText: TEXT, QPalette.ColorRole.PlaceholderText: FAINT,
        QPalette.ColorRole.Link: LINK, QPalette.ColorRole.BrightText: "#FFFFFF",
        QPalette.ColorRole.Light: BORDER_STRONG, QPalette.ColorRole.Mid: BORDER,
        QPalette.ColorRole.Dark: PANEL_2, QPalette.ColorRole.Shadow: "#000000",
    }
    for role, col in roles.items():
        p.setColor(role, c(col))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.WindowText, QPalette.ColorRole.ButtonText):
        p.setColor(QPalette.ColorGroup.Disabled, role, c("#5D636E"))
    return p


def stylesheet() -> str:
    a = _asset_dir().as_posix()
    return f"""
QWidget {{ color: {TEXT}; }}
QMainWindow, QWidget#page, QWidget#content {{ background: {BG}; }}
QDialog {{ background: {PANEL_2}; }}
QToolTip {{ background: {BUTTON}; color: {TEXT}; border: 1px solid {BORDER_STRONG}; padding: 5px 8px; border-radius: 4px; }}

QFrame#nav {{ background: {PANEL_2}; border: none; border-right: 1px solid {BORDER}; }}
QFrame#aside {{ background: {PANEL_2}; border: none; border-left: 1px solid {BORDER}; }}
QFrame#card, QFrame#strip {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 10px; }}
QFrame#infoBox {{ background: {PANEL_3}; border: 1px solid {BORDER}; border-radius: 8px; }}
QFrame#codeBox {{ background: {PANEL_3}; border: 1px solid {BORDER}; border-radius: 8px; }}
QFrame#banner {{ background: {AMBER_BG}; border: 1px solid {AMBER_BORDER}; border-radius: 8px; }}
QFrame#banner QLabel {{ color: {AMBER_TEXT}; }}
QFrame#dangerBox {{ background: {DANGER_BG}; border: 1px solid {DANGER_BORDER}; border-radius: 8px; }}
QFrame#choiceCard {{ background: transparent; border: 1px solid {BORDER_STRONG}; border-radius: 8px; }}
QFrame#choiceCard[selected="true"] {{ background: {SELECTED_BG}; border: 2px solid {ACCENT}; }}
QFrame#hr {{ background: {BORDER}; border: none; max-height: 1px; min-height: 1px; }}

QLabel {{ background: transparent; }}
QLabel[role="h1"] {{ font-size: 22px; font-weight: 700; }}
QLabel[role="h1big"] {{ font-size: 26px; font-weight: 700; }}
QLabel[role="h2"] {{ font-size: 15px; font-weight: 600; }}
QLabel[role="title"] {{ font-size: 18px; font-weight: 700; }}
QLabel[role="label"] {{ color: {MUTED}; font-size: 12px; }}
QLabel[role="muted"] {{ color: {MUTED}; }}
QLabel[role="faint"] {{ color: {FAINT}; font-size: 12px; }}
QLabel[role="stat"] {{ font-size: 18px; font-weight: 700; }}
QLabel[role="code"] {{ color: {TEXT_2}; font-size: 12px; }}
QLabel[role="danger"] {{ color: {DANGER}; }}
QLabel[role="badge"] {{ background: {BADGE_BG}; color: {AMBER_LINK}; border-radius: 9px; padding: 1px 7px; font-size: 12px; }}

QPushButton {{ background: {BUTTON}; color: {TEXT}; border: 1px solid {BORDER_STRONG}; border-radius: 6px;
              padding: 0 14px; min-height: 34px; font-size: 13px; }}
QPushButton:hover {{ background: {BUTTON_HOVER}; border-color: #4A5160; }}
QPushButton:pressed {{ background: {PANEL_3}; }}
QPushButton:focus {{ border-color: {ACCENT}; }}
QPushButton:checked {{ background: {NAV_ACTIVE}; border-color: {ACCENT}; }}
QPushButton:disabled {{ color: #5D636E; background: #181B21; border-color: {BORDER}; }}
QPushButton[variant="primary"] {{ background: {ACCENT}; color: {ACCENT_TEXT}; border: 1px solid {ACCENT}; font-weight: 700; font-size: 14px; }}
QPushButton[variant="primary"]:hover {{ background: {ACCENT_HOVER}; border-color: {ACCENT_HOVER}; }}
QPushButton[variant="primary"]:pressed {{ background: {ACCENT_PRESSED}; }}
QPushButton[variant="primary"]:focus {{ border: 2px solid #CFE0FF; }}
QPushButton[variant="primary"]:disabled {{ background: #26334A; color: #6F7C93; border-color: #26334A; }}
QPushButton[variant="danger"] {{ background: {DANGER_BG}; color: {DANGER}; border-color: {DANGER_BORDER}; }}
QPushButton[variant="danger"]:hover {{ background: #4A2024; }}
QPushButton[variant="link"] {{ background: transparent; border: none; color: {LINK}; padding: 0; min-height: 0; text-align: left; }}
QPushButton[variant="link"]:hover {{ color: #A9CCFF; text-decoration: underline; }}
QPushButton[variant="link"]:focus {{ text-decoration: underline; }}
QPushButton[variant="amberlink"] {{ background: transparent; border: none; color: {AMBER_LINK}; padding: 0; min-height: 0;
                                   text-decoration: underline; font-weight: 600; }}
QPushButton[variant="amberlink"]:hover {{ color: #FFE2B0; }}
QPushButton[variant="amberlink"]:focus {{ color: #FFFFFF; }}

QLineEdit, QSpinBox, QComboBox {{ background: {BG}; color: {TEXT}; border: 1px solid {BORDER_STRONG}; border-radius: 6px;
                                 padding: 0 10px; min-height: 34px; font-size: 13px;
                                 selection-background-color: {ACCENT}; selection-color: {ACCENT_TEXT}; }}
QLineEdit:hover, QSpinBox:hover, QComboBox:hover {{ border-color: #4A5160; }}
QLineEdit:focus, QSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QLineEdit[accent="true"] {{ border-color: {ACCENT}; }}
QLineEdit:disabled, QComboBox:disabled {{ color: #5D636E; border-color: {BORDER}; }}
QComboBox[flat="true"], QSpinBox[flat="true"] {{ background: {BUTTON}; }}
QComboBox::drop-down {{ border: none; width: 26px; }}
QComboBox::down-arrow {{ image: url({a}/chevron-down.svg); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{ background: {PANEL_3}; border: 1px solid {BORDER_STRONG}; border-radius: 6px; padding: 4px;
                               selection-background-color: {NAV_ACTIVE}; selection-color: {TEXT}; outline: 0; }}
QSpinBox::up-button, QSpinBox::down-button {{ width: 20px; border: none; background: transparent; }}
QSpinBox::up-arrow {{ image: url({a}/chevron-up.svg); width: 10px; height: 10px; }}
QSpinBox::down-arrow {{ image: url({a}/chevron-down.svg); width: 10px; height: 10px; }}

QCheckBox, QRadioButton {{ spacing: 9px; font-size: 13px; background: transparent; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid #4F5665; border-radius: 4px; background: {BG}; }}
QCheckBox::indicator:hover {{ border-color: {ACCENT}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url({a}/check.svg); }}
QCheckBox:focus {{ color: #FFFFFF; }}
QRadioButton::indicator {{ width: 14px; height: 14px; border: 1px solid #4F5665; border-radius: 8px; background: {BG}; }}
QRadioButton::indicator:hover {{ border-color: {ACCENT}; }}
QRadioButton::indicator:checked {{ width: 8px; height: 8px; border: 4px solid {ACCENT}; border-radius: 8px; background: #FFFFFF; }}
QRadioButton:focus {{ color: #FFFFFF; }}

QSlider::groove:horizontal {{ height: 4px; background: {BORDER_STRONG}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: #FFFFFF; border: 4px solid {ACCENT}; width: 10px; height: 10px; margin: -7px 0; border-radius: 9px; }}
QSlider::handle:horizontal:hover {{ border-width: 3px; }}
QSlider:focus::handle:horizontal {{ border-color: #8DB8FF; }}

QProgressBar {{ background: {BORDER}; border: none; border-radius: 4px; max-height: 8px; min-height: 8px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}

QScrollArea {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 12px; margin: 2px 2px 2px 2px; }}
QScrollBar::handle:vertical {{ background: #2E333D; border-radius: 4px; min-height: 32px; margin: 0 2px; }}
QScrollBar::handle:vertical:hover {{ background: #454B57; }}
QScrollBar:horizontal {{ background: transparent; height: 12px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: #2E333D; border-radius: 4px; min-width: 32px; margin: 2px 0; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; border: none; background: none; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}

QListView, QListWidget {{ background: transparent; border: none; outline: 0; }}
QListWidget#recentList::item {{ padding: 8px 10px; border-radius: 6px; color: {TEXT_2}; }}
QListWidget#recentList::item:hover {{ background: {PANEL_3}; }}
QListWidget#recentList::item:selected {{ background: {NAV_ACTIVE}; color: #FFFFFF; }}
QListWidget#pickerList::item {{ padding: 4px; border-radius: 6px; }}
QListWidget#pickerList::item:selected {{ background: {NAV_ACTIVE}; color: #FFFFFF; }}
QListWidget#pickerList::item:hover {{ background: {PANEL_3}; }}

QMenu {{ background: {PANEL_3}; border: 1px solid {BORDER_STRONG}; border-radius: 8px; padding: 4px; }}
QMenu::item {{ padding: 7px 26px 7px 12px; border-radius: 4px; font-size: 13px; }}
QMenu::item:selected {{ background: {NAV_ACTIVE}; }}
QMenu::item:disabled {{ color: #5D636E; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 8px; }}

QMessageBox {{ background: {PANEL}; }}
QMessageBox QLabel {{ font-size: 13px; }}
QTextEdit, QPlainTextEdit {{ background: {BG}; border: 1px solid {BORDER_STRONG}; border-radius: 6px; color: {TEXT_2}; }}
"""


def apply(app: QApplication) -> None:
    app.setStyle("Fusion")
    app.setPalette(palette())
    app.setFont(ui_font(13))
    app.setStyleSheet(stylesheet())


def repolish(w) -> None:
    """Re-apply the style sheet after changing a dynamic property."""
    s = w.style()
    s.unpolish(w)
    s.polish(w)
    w.update()
