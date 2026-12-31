"""
style.py - the look of the GUI: Qt's Fusion style with a dark
palette and one stylesheet, so the screens look the same on Linux and
Windows.

The widgets name what they are (``setObjectName``, or a property set with
``set_state``); the colours and sizes are only here.
"""

from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QWidget

# The colours of the theme
WINDOW = "#17181b"  # behind the cards
CARD = "#282828"  # as match_rendering.BACKGROUND: the match view has no edge
RAISED = "#33353a"  # buttons and boxes on a card
BORDER = "#3d4046"
TEXT = "#e8e9ec"
MUTED = "#9da1aa"
ACCENT = "#4c9aff"  # the selection
ON_ACCENT = "#0b1a2e"  # text on the accent colour
GOOD = "#4fc08d"  # an accepted candidate and the accept buttons
GOOD_HOVER = "#6fd3a5"
ON_GOOD = "#062416"  # text on it
# The prediction: its ID above the images and behind the ID on its card; the card
# itself is a step darker
PREDICTION = "#e0cb80"
PREDICTION_CARD = "#cdb975"
ON_PREDICTION = "#241d05"  # text on both
# Another candidate while its image is compared: the same two steps in grey
CURRENT = "#c2c6ce"
CURRENT_CARD = "#b1b5bc"
ON_CURRENT = "#16181c"  # text on both
ON_COLOR_GOOD = "#17603c"  # the accepted mark on the two colours above
REMOVE = "#ff6b63"  # the button that takes a candidate off the screen
NEW = "#b79cff"  # a new individual
UNSURE = "#e3a84a"
OTHER = "#3bb6c4"  # another candidate than the prediction accepted
NOT_REVIEWED = "#5c6068"  # a query without a decision on the query line
# The rows of the start screen (run_form.MODE_GROUPS): the edge of their
# cards, and the frame of the chosen one
GROUP_COLORS = {
    "identify": "#4c9aff",
    "prepare": "#3bb6c4",
    "database": "#e3a84a",
}
# The query's current ID: its mark on a card
CURRENT_ID = "#ff9fd8"
ON_CURRENT_ID = "#2e0b1f"  # text on it

STYLESHEET = f"""
QWidget {{ color: {TEXT}; font-size: 10pt; }}
QMainWindow, QWidget#central {{ background: {WINDOW}; }}
QToolTip {{
    background: {RAISED}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px 6px;
}}

QFrame#candidateCard {{
    background: {RAISED}; border: 1px solid {BORDER}; border-radius: 10px;
}}
QFrame#bar, QFrame#card {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px;
}}
QFrame#candidateCard[state="prediction"] {{
    background: {PREDICTION_CARD}; border-color: {PREDICTION_CARD};
}}
QFrame#candidateCard[state="current"] {{
    background: {CURRENT_CARD}; border-color: {CURRENT_CARD};
}}
QFrame#candidateCard[selected="true"] {{ border: 2px solid {ACCENT}; }}
QFrame#candidateCard[accepted="true"] {{ border: 3px solid {GOOD}; }}

QFrame#topBar {{ background: {CARD}; border-bottom: 1px solid {BORDER}; }}
QLabel#pageTitle {{ font-size: 12pt; font-weight: 600; }}
QPushButton#back {{ font-size: 14pt; font-weight: 700; padding: 0px 12px; }}

QLabel {{ background: transparent; }}
QLabel#cardTitle {{ font-size: 11pt; font-weight: 600; }}

QLabel#infoLine {{ font-size: 15pt; font-weight: 700; }}
QLabel#dependencyBanner {{
    background: {UNSURE}; color: {WINDOW}; border-radius: 6px;
    padding: 6px 12px; font-size: 11pt; font-weight: 600;
}}
QFrame#rank {{ background: {CARD}; border-radius: 7px; }}
QFrame#rank[state="prediction"] {{ background: {PREDICTION}; }}
QFrame#rank[state="current"] {{ background: {CURRENT}; }}
QLabel#rankText {{ color: {MUTED}; font-size: 9pt; font-weight: 700; }}
QLabel#candidateId {{ font-size: 15pt; font-weight: 700; }}
QLabel#rankText[state="prediction"], QLabel#candidateId[state="prediction"],
QLabel#muted[state="prediction"] {{ color: {ON_PREDICTION}; }}
QLabel#rankText[state="current"], QLabel#candidateId[state="current"],
QLabel#muted[state="current"] {{ color: {ON_CURRENT}; }}
QLabel#accepted[state="prediction"], QLabel#accepted[state="current"] {{
    color: {ON_COLOR_GOOD};
}}
QLabel#currentIdMark {{
    background: {CURRENT_ID}; color: {ON_CURRENT_ID}; border-radius: 6px;
    padding: 1px 7px; margin-bottom: 3px; font-size: 8pt; font-weight: 800;
}}
QLabel#accuracy {{ color: {TEXT}; }}
QLabel#muted, QLabel#caption {{ color: {MUTED}; }}
QLabel#caption {{ font-size: 10pt; }}
QLabel#accepted {{ color: {GOOD}; font-weight: 600; }}
QLabel#statsTotal {{ font-size: 11pt; font-weight: 700; }}
QLabel#helpIcon {{
    color: {MUTED}; border: 1px solid {BORDER}; border-radius: 13px; font-weight: 700;
}}
QLabel#helpIcon:hover {{ color: {TEXT}; border-color: {ACCENT}; }}
QFrame#helpOverlay {{
    background: rgba(23, 24, 27, 225); border: 1px solid {BORDER}; border-radius: 10px;
}}
QLabel#helpText {{ background: transparent; }}
QLabel#removedMark {{
    color: {REMOVE}; background: rgba(23, 24, 27, 200); border: 2px solid {REMOVE};
    border-radius: 8px; padding: 4px 16px; font-size: 16pt; font-weight: 800;
}}

QPushButton {{
    background: {RAISED}; border: 1px solid {BORDER}; border-radius: 7px;
    padding: 6px 14px;
}}
QPushButton:hover {{ background: #3d4046; border-color: #555962; }}
QPushButton:pressed {{ background: #2b2d31; }}
QPushButton:disabled {{ color: #666a73; background: #26272a; border-color: #303236; }}
QPushButton#accept {{
    background: {GOOD}; border: 1px solid #2f8f63; color: {ON_GOOD};
    font-weight: 600; padding: 5px 10px;
}}
QPushButton#accept:hover {{ background: {GOOD_HOVER}; }}
QPushButton#remove {{
    background: {CARD};
    color: {REMOVE}; border-color: #6b3532; font-weight: 600; padding: 5px 10px;
}}
QPushButton#remove:hover {{ background: #4a2523; border-color: {REMOVE}; }}

QCheckBox {{ spacing: 7px; }}

QLabel#modeTitle {{ font-size: 15pt; font-weight: 700; }}
QLabel#modeTitle[small="true"] {{ font-size: 11pt; }}
QLabel#modeText {{ color: {MUTED}; }}
QLabel#modeText[small="true"] {{ font-size: 9pt; }}
QLabel#groupTitle {{ font-size: 11pt; font-weight: 700; }}
QPushButton#mode {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px;
    text-align: left;
}}
QPushButton#mode:hover {{ background: {RAISED}; border-color: #555962; }}
QPushButton#mode:disabled {{ background: {CARD}; }}
QPushButton#link {{
    background: transparent; border: none; color: {ACCENT}; font-weight: 600;
    padding: 4px 0;
}}
QPushButton#link:hover {{ background: transparent; color: #7db5ff; }}
QPushButton#more {{
    background: transparent; border: none; color: {TEXT}; font-weight: 600;
    padding: 2px 0; text-align: left;
}}
QPushButton#more:hover {{ background: transparent; text-decoration: underline; }}
QPushButton#more[state="prediction"] {{ color: {ON_PREDICTION}; }}
QPushButton#more[state="current"] {{ color: {ON_CURRENT}; }}
QPlainTextEdit#log {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px;
    padding: 8px; font-size: 9pt;
}}
QLineEdit:disabled, QComboBox:disabled {{ color: #666a73; }}
QListWidget#cropList {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px; padding: 4px;
}}
QListWidget#cropList::item {{ padding: 3px 4px; border-radius: 5px; }}
QListWidget#cropList::item:selected {{ background: {ACCENT}; color: {ON_ACCENT}; }}

QSlider::groove:horizontal {{ height: 4px; border-radius: 2px; background: {BORDER}; }}
QSlider::sub-page:horizontal {{ border-radius: 2px; background: {ACCENT}; }}
QSlider::handle:horizontal {{
    width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; background: {TEXT};
}}
QSlider::groove:horizontal:disabled {{ background: #303236; }}
QSlider::sub-page:horizontal:disabled {{ background: #303236; }}
QSlider::handle:horizontal:disabled {{ background: #666a73; }}

QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none;}}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{
    background: #4a4d55; border-radius: 4px; min-height: 28px; margin: 0 1px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}

QStatusBar {{ background: {WINDOW}; color: {MUTED}; }}
QStatusBar QLabel {{ color: {MUTED}; }}
QStatusBar::item {{ border: none; }}

QDialog, QMessageBox, QInputDialog {{ background: {CARD}; }}
QComboBox, QLineEdit {{
    background: {RAISED}; border: 1px solid {BORDER}; border-radius: 7px;
    padding: 5px 8px;
}}
QComboBox QAbstractItemView {{
    background: {RAISED}; border: 1px solid {BORDER};
    selection-background-color: {ACCENT}; selection-color: {ON_ACCENT};
}}
"""


def _rgba(color: str, alpha: float) -> str:
    """``color`` (#rrggbb) with an alpha, for a stylesheet."""
    r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r}, {g}, {b}, {alpha})"


STYLESHEET += "".join(
    f"""
QPushButton#mode[group="{group}"] {{ border-left: 5px solid {color}; }}
QPushButton#mode[group="{group}"]:checked {{
    background: {_rgba(color, 0.16)}; border: 2px solid {color};
    border-left: 5px solid {color};
}}
QLabel#groupTitle[group="{group}"] {{ color: {color}; }}
"""
    for group, color in GROUP_COLORS.items()
)

# The start page has larger text than the other pages. It sets this sheet on
# itself, so that it reaches all of its widgets; it goes before STYLESHEET.
START_STYLESHEET = """
QWidget { font-size: 11pt; }
QLabel#modeTitle { font-size: 15pt; }
QLabel#modeTitle[small="true"] { font-size: 12pt; }
QLabel#modeText { font-size: 12pt; }
QLabel#modeText[small="true"] { font-size: 11pt; }
QLabel#groupTitle, QLabel#cardTitle { font-size: 12pt; }
QPlainTextEdit#log { font-size: 10pt; }
"""


def apply_theme(app: QApplication) -> None:
    """Give the application the dark theme."""
    app.setStyle("Fusion")
    palette = QPalette()
    for role, color in (
        (QPalette.ColorRole.Window, WINDOW),
        (QPalette.ColorRole.WindowText, TEXT),
        (QPalette.ColorRole.Base, RAISED),
        (QPalette.ColorRole.AlternateBase, CARD),
        (QPalette.ColorRole.Text, TEXT),
        (QPalette.ColorRole.Button, RAISED),
        (QPalette.ColorRole.ButtonText, TEXT),
        (QPalette.ColorRole.ToolTipBase, RAISED),
        (QPalette.ColorRole.ToolTipText, TEXT),
        (QPalette.ColorRole.Highlight, ACCENT),
        (QPalette.ColorRole.HighlightedText, ON_ACCENT),
        (QPalette.ColorRole.PlaceholderText, MUTED),
    ):
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)


def set_state(widget: QWidget, name: str, value: str) -> None:
    """Set a property the stylesheet selects on, and restyle the widget."""
    if widget.property(name) == value:
        return
    widget.setProperty(name, value)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
