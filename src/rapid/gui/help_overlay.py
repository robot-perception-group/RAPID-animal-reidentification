"""
help_overlay.py - the help of the review screen: a
"?" at the right of the bottom bar, and a see-through panel over the screen
with what the screen is for and every key. The panel shows while the pointer
is on the "?", and F1 shows or hides it.
"""

from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

WIDTH = 560  # of the panel, px
_MARGINS = (20, 16, 20, 16)  # of the text in the panel: left, top, right, bottom

INTRO = (
    "One query at a time: the query and a database image side by side on the "
    "left, the candidates of the query on the right, best first. Compare "
    "their images, then accept the right candidate, call it a new individual, "
    "or mark the query unsure. Every decision is written at once to "
    "decisions.csv in the run folder, and the next query without a decision "
    "opens. The line on the left has the queries of the queue in the colour of "
    "their status, with their numbers above it."
)

# (keys, what they do), in groups
KEYS = (
    (
        "Moving around",
        (
            ("Up / Down", "previous / next candidate (a removed one is skipped)"),
            ("Left / Right", "previous / next image of the candidate"),
            ("E", "show / hide the candidate's unmatched database images"),
            ("Esc", "back to the best image of the best candidate"),
            ("Q held + Up / Down", "previous / next query"),
            ("Tab", "next query without a decision"),
            ("Query line: click, wheel", "open that query, move through the queue"),
        ),
    ),
    (
        "View",
        (
            ("K", "keypoints on / off"),
            ("M", "matches (lines) on / off"),
            ("C / P / O", "colour / preprocessed / original images"),
            ("[ / ]", "fewer / more matches shown"),
            ("Wheel, drag, double click", "zoom, move, fit the image under it"),
            ("F1", "show / hide this help"),
        ),
    ),
    (
        "Decisions",
        (
            ("Enter", "accept the candidate whose image is compared"),
            ("Delete", "remove that candidate for this query"),
            ("R", "restore the removed candidates"),
            ("N", "new individual"),
            ("U", "unsure"),
            ("L / G / X", "FalseTagFinder: label correct / merge IDs / remove image"),
            ("Ctrl+Z", "undo the last change"),
        ),
    ),
)


def help_html() -> str:
    """The text of the panel: the intro, then a table of the keys."""
    rows = []
    for group, keys in KEYS:
        rows.append(
            f'<tr><td colspan="2" style="padding-top:8px"><b>{escape(group)}</b>'
            "</td></tr>"
        )
        for key, text in keys:
            rows.append(
                f'<tr><td style="padding-right:18px"><b>{escape(key)}</b></td>'
                f"<td>{escape(text)}</td></tr>"
            )
    return f"<p>{escape(INTRO)}</p><table>{''.join(rows)}</table>"


class HelpIcon(QLabel):
    """The "?" of the bottom bar: it tells when the pointer is on it."""

    hovered = Signal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__("?", parent)
        self.setObjectName("helpIcon")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedSize(26, 26)
        self.setToolTip("")  # the panel is the help
        self.setCursor(Qt.CursorShape.WhatsThisCursor)

    def enterEvent(self, event) -> None:
        self.hovered.emit(True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self.hovered.emit(False)
        super().leaveEvent(event)


class HelpOverlay(QFrame):
    """The see-through panel with the help. It lets the mouse through, so
    the screen under it works as without it."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("helpOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.text = QLabel(help_html())
        self.text.setObjectName("helpText")
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.TextFormat.RichText)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(*_MARGINS)
        layout.addWidget(self.text)
        self.hide()

    def place(self, top: int) -> None:
        """In the middle of the parent across, ``top`` px from its top; as
        high as its text at WIDTH px wide."""
        parent = self.parentWidget()
        left, top_margin, right, bottom = _MARGINS
        height = self.text.heightForWidth(WIDTH - left - right) + top_margin + bottom
        self.setGeometry(
            max(0, (parent.width() - WIDTH) // 2),
            top,
            WIDTH,
            min(height, max(0, parent.height() - top)),
        )
        self.raise_()
