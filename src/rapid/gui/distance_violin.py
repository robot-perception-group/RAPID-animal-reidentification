"""
distance_violin.py - the colour bar of the match lines.

A vertical bar beside the match view: the distance scale of the open query,
from its smallest keypoint match distance at the bottom to its largest at the
top, in the colours the lines have (match_rendering.distance_colors). Its
width is how many matches of the query have that distance, like a violin plot,
so the bar also shows how the distances are spread.

- Left of the bar: a few dashed levels (the widest and the narrowest part and
  some between them) with the number of keypoints in the histogram bin there,
  so the width can be read.
- Right of the bar: the largest distance at the top with a dot of its colour,
  the smallest at the bottom with a dot of its own, the M-th distance at a
  tick.
- Above the bar: the title "Keypoint distance".
- The part beyond the top M (the matches that are not drawn) is faded.

The widget keeps its place when there is nothing to show (``set_active``), so
the match view does not move when the lines are switched on and off.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from rapid.gui import style
from rapid.review.match_rendering import distance_colors

TITLE = "Keypoint distance"
NR_BINS = 24  # of the histogram the width comes from
MAX_LEVELS = 5  # dashed levels with their number of keypoints
_FADED_ALPHA = 70  # of the part beyond the top M, of 255

# Layout, px: the count labels, the bar, the distance values; the title above
_COUNTS_WIDTH = 78
_BAR_WIDTH = 64
_VALUES_WIDTH = 62
_TITLE_HEIGHT = 24
_GAP = 6
_MARGIN = 12  # above and below the bar, so the end labels fit
VIOLIN_WIDTH = _COUNTS_WIDTH + _BAR_WIDTH + _VALUES_WIDTH + 2 * _GAP
VIOLIN_MIN_HEIGHT = 260
VIOLIN_MAX_HEIGHT = 500
_DOT_RADIUS = 5


def violin_bins(distance, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    """The histogram of the distances: the number in each of NR_BINS bins
    from ``low`` to ``high``, and the centres of the bins. With ``low ==
    high`` one bin has all of them."""
    distance = np.asarray(distance, dtype=np.float64)
    if high <= low:
        return np.array([float(len(distance))]), np.array([float(low)])
    counts, edges = np.histogram(distance, bins=NR_BINS, range=(low, high))
    return counts.astype(np.float64), (edges[:-1] + edges[1:]) / 2


def violin_counts(distance, low: float, high: float, nr_rows: int) -> np.ndarray:
    """
    How many distances are around each of ``nr_rows`` rows of the violin, row
    0 being ``low`` and the last row ``high``: the count of a bin
    (``violin_bins``) at its centre, straight lines between the centres. All
    zeros without distances; with ``low == high`` every row has all of them.
    """
    if nr_rows <= 0:
        return np.zeros(0)
    if len(np.asarray(distance)) == 0:
        return np.zeros(nr_rows)
    counts, centers = violin_bins(distance, low, high)
    if high <= low:
        return np.full(nr_rows, counts[0])
    return np.interp(np.linspace(low, high, nr_rows), centers, counts)


def violin_widths(distance, low: float, high: float, nr_rows: int) -> np.ndarray:
    """The width of the violin in each row (``violin_counts``), as a share of
    its largest width (0 to 1)."""
    counts = violin_counts(distance, low, high, nr_rows)
    return counts / counts.max() if counts.size and counts.max() > 0 else counts


def levels(
    counts: np.ndarray, rows: np.ndarray, min_gap: float
) -> list[tuple[int, float]]:
    """
    The bins that get a dashed level with their number of keypoints, as
    (row, count): the widest bin, the narrowest one, then the bins at half, a
    quarter and three quarters of the bar, each at least ``min_gap`` rows from
    the ones before it; at most MAX_LEVELS of them, bottom first.

    Args:
    - counts: the count of every bin (``violin_bins``)
    - rows: the row of every bin's centre
    """
    if len(counts) == 0:
        return []
    candidates = [int(np.argmax(counts)), int(np.argmin(counts))]
    candidates += [round(share * (len(counts) - 1)) for share in (0.5, 0.25, 0.75)]
    chosen: list[tuple[int, float]] = []
    for index in candidates:
        row = int(rows[index])
        if len(chosen) < MAX_LEVELS and all(abs(row - r) >= min_gap for r, _ in chosen):
            chosen.append((row, float(counts[index])))
    return sorted(chosen)


def count_text(count: float) -> str:
    """The number of keypoints of a level."""
    number = int(round(count))
    return f"{number} keypoint" + ("" if number == 1 else "s")


def _number(value: float) -> str:
    return f"{value:.3g}" if abs(value) < 1000 else f"{value:.0f}"


class DistanceViolin(QWidget):
    """The distances of the open query as a coloured violin."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.distance = np.zeros(0)
        self.limit = 0.0
        self.low = self.high = 0.0
        self.active = False
        self.setFixedWidth(VIOLIN_WIDTH)
        self.setMinimumHeight(VIOLIN_MIN_HEIGHT)
        self.setMaximumHeight(VIOLIN_MAX_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:
        return QSize(VIOLIN_WIDTH, VIOLIN_MAX_HEIGHT)

    def set_active(self, active: bool) -> None:
        """Draw the violin, or keep its place empty (no lines are drawn)."""
        self.active = active
        self.setToolTip(
            "The distances of the query's keypoint matches: the colour of a "
            "line in the match view, from the closest match (bottom) to the "
            "farthest (top).\nThe width is how many keypoints have about that "
            "distance (a step of 1/24 of the scale); the dashed levels give "
            "the number of keypoints in their step. The faded part is beyond "
            "the top M and is not drawn; "
            "the solid tick is the M-th distance."
            if active
            else ""
        )
        self.update()

    def set_distances(self, distance: np.ndarray, limit: float) -> None:
        """
        Args:
        - distance: all match distances of the query; the scale runs from the
          smallest to the largest of them
        - limit: the largest distance among the top M
        """
        self.distance = np.asarray(distance, dtype=np.float64)
        self.limit = float(limit)
        if len(self.distance):
            self.low = float(self.distance.min())
            self.high = float(self.distance.max())
        else:
            self.low = self.high = 0.0
        self.update()

    def bar_rect(self) -> QRectF:
        """Where the violin is drawn: under the title, between the counts
        and the values."""
        return QRectF(
            _COUNTS_WIDTH + _GAP,
            _TITLE_HEIGHT + _MARGIN,
            _BAR_WIDTH,
            self.height() - _TITLE_HEIGHT - 2 * _MARGIN,
        )

    def row_of(self, distance: float) -> float:
        """The y of a distance on the widget (the bottom is ``low``)."""
        bar = self.bar_rect()
        span = self.high - self.low
        share = (distance - self.low) / span if span > 0 else 0.0
        return bar.bottom() - share * bar.height()

    def paintEvent(self, event) -> None:
        if not self.active or len(self.distance) == 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bar = self.bar_rect()
        nr_rows = max(int(bar.height()), 0)
        if nr_rows == 0:
            return
        counts = violin_counts(self.distance, self.low, self.high, nr_rows)
        widths = counts / counts.max() if counts.max() > 0 else counts
        rows = np.linspace(self.low, self.high, nr_rows)
        colors = distance_colors(rows, self.low, self.high)
        middle = bar.center().x()
        for row, (value, width, (b, g, r)) in enumerate(
            zip(rows, widths, colors.tolist(), strict=True)
        ):
            half = max(width * bar.width() / 2, 0.5)
            y = bar.bottom() - row
            color = QColor(r, g, b)
            if value > self.limit:
                color.setAlpha(_FADED_ALPHA)
            painter.setPen(QPen(color, 1.2))
            painter.drawLine(QPointF(middle - half, y), QPointF(middle + half, y))

        font = QFont(self.font())
        font.setPointSizeF(8)
        painter.setFont(font)
        line = painter.fontMetrics().height()

        # Left: dashed levels across the violin with their number of keypoints
        bin_counts, centers = violin_bins(self.distance, self.low, self.high)
        span = self.high - self.low
        bin_rows = (
            np.round((centers - self.low) / span * (nr_rows - 1))
            if span > 0
            else np.zeros(len(centers))
        )
        for row, count in levels(bin_counts, bin_rows, min_gap=1.6 * line):
            y = bar.bottom() - row
            half = widths[row] * bar.width() / 2
            painter.setPen(QPen(QColor(style.MUTED), 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(_COUNTS_WIDTH, y), QPointF(middle + half, y))
            painter.drawText(
                QRectF(0, y - line, _COUNTS_WIDTH - 4, line),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom,
                count_text(count),
            )

        # Right: the largest and the smallest distance with a dot of their
        # colour, and the M-th distance at a solid tick
        values_x = bar.right() + _GAP
        for value in (self.high, self.low):
            y = self.row_of(value)
            (b, g, r) = distance_colors([value], self.low, self.high)[0].tolist()
            painter.setPen(QPen(QColor(style.TEXT), 1))
            painter.setBrush(QColor(r, g, b))
            painter.drawEllipse(
                QPointF(values_x + _DOT_RADIUS, y), _DOT_RADIUS, _DOT_RADIUS
            )
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawText(
                QRectF(values_x + 2 * _DOT_RADIUS + 4, y - line / 2, 60, line),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                _number(value),
            )
        limit_y = self.row_of(self.limit)
        painter.setPen(QPen(QColor(style.TEXT), 1.5))
        painter.drawLine(
            QPointF(bar.left(), limit_y), QPointF(bar.right() + 4, limit_y)
        )
        if 1.5 * line < limit_y - bar.top() and 1.5 * line < bar.bottom() - limit_y:
            painter.drawText(
                QRectF(values_x, limit_y - line / 2, _VALUES_WIDTH, line),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"top M: {_number(self.limit)}",
            )

        # The title above the bar, centred on it
        font.setBold(True)
        font.setPointSizeF(9)
        painter.setFont(font)
        painter.setPen(QColor(style.TEXT))
        painter.drawText(
            QRectF(middle - self.width(), 0, 2 * self.width(), _TITLE_HEIGHT),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
            TITLE,
        )
