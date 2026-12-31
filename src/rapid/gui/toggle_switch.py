"""
toggle_switch.py - an on/off switch.

A QCheckBox drawn as a switch: a rounded track with a knob, left off and
right on, and the text next to it. It is a check box in all else (checked,
toggled, setChecked), so the screens and their tests use it as one.
"""

from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QCheckBox, QWidget

from rapid.gui import style

TRACK_WIDTH, TRACK_HEIGHT = 34, 18  # px
KNOB_MARGIN = 3  # between the knob and the edge of the track, px
SPACING = 7  # between the track and the text, px
_DISABLED_TRACK = "#303236"
_DISABLED_TEXT = "#666a73"


class ToggleSwitch(QCheckBox):
    """A check box that looks like an on/off switch."""

    def __init__(self, text: str = "", parent: QWidget | None = None):
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self) -> QSize:
        metrics = self.fontMetrics()
        width = TRACK_WIDTH + SPACING + metrics.horizontalAdvance(self.text())
        return QSize(width + 2, max(TRACK_HEIGHT, metrics.height()) + 4)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def hitButton(self, pos) -> bool:
        # A click anywhere on the switch or its text toggles it
        return self.rect().contains(pos)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        enabled = self.isEnabled()
        on = self.isChecked()
        top = (self.height() - TRACK_HEIGHT) / 2
        track = QRectF(0, top, TRACK_WIDTH, TRACK_HEIGHT)
        painter.setPen(Qt.PenStyle.NoPen)
        if not enabled:
            painter.setBrush(QColor(_DISABLED_TRACK))
        else:
            painter.setBrush(QColor(style.ACCENT if on else style.BORDER))
        painter.drawRoundedRect(track, TRACK_HEIGHT / 2, TRACK_HEIGHT / 2)

        diameter = TRACK_HEIGHT - 2 * KNOB_MARGIN
        x = TRACK_WIDTH - KNOB_MARGIN - diameter if on else KNOB_MARGIN
        painter.setBrush(QColor(style.TEXT if enabled else _DISABLED_TEXT))
        painter.drawEllipse(QRectF(x, top + KNOB_MARGIN, diameter, diameter))

        painter.setPen(QColor(style.TEXT if enabled else _DISABLED_TEXT))
        painter.drawText(
            self.rect().adjusted(TRACK_WIDTH + SPACING, 0, 0, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self.text(),
        )
