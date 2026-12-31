"""
query_line.py - the queries of the review queue as a vertical line beside the
screen, with their statistics above it.

QueryStats: the number of queries of the queue, and a ring like the ones of
the candidate cards with one segment per decided status, in its colour; the
open part is the queries without a decision, and the middle says how many
have one. Under it, the number of every status, and, when queries of the
queue have a current ID in the database, how many of them have it as the
prediction (top 1) and among the shown candidates (top N).

The open query is in the middle as the largest small image; its neighbours
get smaller with their distance, and beyond the third one every query is a
dot. Every query has the colour of its review status (session.QUERY_STATUSES):
the frame of a small image, the fill of a dot. At most MAX_ITEMS queries are
on the line, fewer if the column is not high enough; it slides with the open
query, so dots come and go at both ends. Near the start or the end of the
queue the line stops sliding and stays full, and the open query moves from the
middle. A click on a query opens it, and the mouse wheel moves through the
queue. Under the open query are its filename (shortened in the middle when it
is too long; the full name is in the tooltip), its place in the queue and its
decision, in the colour of its status.

In a FalseTagFinder run the queue is grouped by confused pair (session.py):
a bar on the left joins the queries of one pair, in two colours by turns, and
the pair with the open query's place in it is a third line under it. A query
whose prediction is out of date after another decision ("check next round")
has a dashed frame, or an open dot.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from rapid.gui import style
from rapid.gui.candidate_card import ShareRing
from rapid.review.session import (
    QUERY_ACCEPTED,
    QUERY_DEPENDS,
    QUERY_KEEP,
    QUERY_KEPT,
    QUERY_MERGED,
    QUERY_NEW,
    QUERY_NOT_REVIEWED,
    QUERY_OTHER,
    QUERY_RELABELLED,
    QUERY_REMOVED,
    QUERY_STATUSES,
    QUERY_UNSURE,
    QueueAccuracy,
)

MAX_ITEMS = 30  # queries on the line at most
# The small images of the open query (0) and of its neighbours (1-3), width x
# height px; further away a query is a dot
THUMB_SIZES = ((104, 78), (80, 60), (60, 45), (40, 30))
THUMB_GAP = 8  # px below a small image
DOT_SIZE = 10  # px
DOT_STEP = 16  # px from one dot to the next
LINE_WIDTH = 150  # of the widget, px
OPEN_TEXT_HEIGHT = 54  # px under the open query: its name, decision and place
GROUP_TEXT_HEIGHT = 16  # px more for its confused pair (FalseTagFinder)
GROUP_BAR_X = 6  # px from the left: the bar of a confused pair
GROUP_BAR_WIDTH = 4
GROUP_COLORS = (style.PREDICTION, style.CURRENT_ID)  # by turns down the line
_RADIUS = 5
_MARGIN = 5  # px above and below the line: room for the frame of the open query

STATUS_COLORS = {
    QUERY_ACCEPTED: style.GOOD,
    QUERY_OTHER: style.OTHER,
    QUERY_KEPT: style.CURRENT_ID,
    QUERY_NEW: style.NEW,
    QUERY_UNSURE: style.UNSURE,
    QUERY_NOT_REVIEWED: style.NOT_REVIEWED,
    # A FalseTagFinder run
    QUERY_KEEP: style.GOOD,
    QUERY_RELABELLED: style.OTHER,
    QUERY_MERGED: style.ACCENT,
    QUERY_REMOVED: style.REMOVE,
    QUERY_DEPENDS: style.MUTED,
}


@dataclass(frozen=True)
class LineItem:
    """A query on the line: its position in the queue and its place, px."""

    index: int
    top: float
    width: int
    height: int
    thumb: bool  # a small image; a dot otherwise
    # The open query: its name, decision and place are under it
    label: bool = False
    text_height: int = OPEN_TEXT_HEIGHT  # of that text, px

    @property
    def slot(self) -> int:
        """The height it takes on the line."""
        if not self.thumb:
            return DOT_STEP
        return self.height + THUMB_GAP + (self.text_height if self.label else 0)


def _size(distance: int) -> tuple[int, int, bool]:
    if distance < len(THUMB_SIZES):
        width, height = THUMB_SIZES[distance]
        return width, height, True
    return DOT_SIZE, DOT_SIZE, False


def _slot(distance: int, text_height: int = OPEN_TEXT_HEIGHT) -> int:
    width, height, thumb = _size(distance)
    return LineItem(
        0, 0.0, width, height, thumb, label=distance == 0, text_height=text_height
    ).slot


def line_items(
    nr_queries: int,
    position: int,
    height: float,
    max_items: int = MAX_ITEMS,
    text_height: int = OPEN_TEXT_HEIGHT,
) -> list[LineItem]:
    """
    The queries on a line ``height`` px high with the query at ``position``
    of ``nr_queries`` open, top to bottom.

    As many as fit, up to ``max_items``, around the open query; near an end
    of the queue the window stops there and stays full. The open query is in
    the middle of the height if the line allows it; a line with the first
    query of the queue starts at the top, one with the last query ends at the
    bottom. The line never leaves the height (only one item, the open query,
    is shown if not even two fit). ``text_height``: of the text under the
    open query.
    """
    if nr_queries <= 0 or not 0 <= position < nr_queries:
        return []
    count = min(max_items, nr_queries)
    while True:
        first = max(0, min(position - count // 2, nr_queries - count))
        indices = range(first, first + count)
        total = sum(_slot(abs(i - position), text_height) for i in indices)
        if total <= height or count == 1:
            break
        count -= 1

    # The middle of the open query in the middle of the height, kept inside;
    # the first query of the queue at the top, the last one at the bottom
    before = sum(_slot(abs(i - position), text_height) for i in range(first, position))
    middle = before + _size(0)[1] / 2
    top = min(max(height / 2 - middle, 0.0), max(height - total, 0.0))
    if first == 0:
        top = 0.0
    elif first + count == nr_queries:
        top = max(height - total, 0.0)
    items = []
    for i in indices:
        width, item_height, thumb = _size(abs(i - position))
        item = LineItem(
            i,
            top,
            width,
            item_height,
            thumb,
            label=i == position,
            text_height=text_height,
        )
        items.append(item)
        top += item.slot
    return items


class QueryLine(QWidget):
    """The line of the queries. The window gives it the queue
    (``set_queue``) and the small images (``thumb_for``)."""

    open_query = Signal(int)  # its position in the queue
    step = Signal(int)  # the wheel: -1 up, 1 down

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.statuses: list[str] = []
        self.tooltips: list[str] = []
        self.position = 0
        # Under the open query: its filename, its decision and its place, a
        # line each
        self.open_name = ""
        self.open_detail = ""
        self.open_decision = ""
        # FalseTagFinder: the confused pair of every query (a number, the
        # same for one pair; None: no groups), and the open query's pair
        self.groups: list[int] | None = None
        self.open_group = ""
        # Position in the queue -> its small image, or None while it is not
        # loaded or cannot be loaded; the window sets it
        self.thumb_for = lambda index: None
        self.setFixedWidth(LINE_WIDTH)
        self.setMinimumHeight(THUMB_SIZES[0][1] + 2 * DOT_STEP)
        self.setMouseTracking(True)

    def sizeHint(self) -> QSize:
        return QSize(LINE_WIDTH, 600)

    def set_queue(
        self,
        statuses: list[str],
        position: int,
        tooltips: list[str],
        open_name: str = "",
        open_detail: str = "",
        groups: list[int] | None = None,
        open_group: str = "",
        open_decision: str = "",
    ):
        """``statuses`` and ``tooltips``: one per query of the queue.
        ``open_name``, ``open_decision`` (in the colour of its status) and
        ``open_detail`` (its place): the three lines under the open query,
        in this order.
        ``groups``: the confused pair of every query (session.groups), None
        for no bars; ``open_group``: a fourth line under the open query, its
        pair."""
        self.statuses = list(statuses)
        self.tooltips = list(tooltips)
        self.position = position
        self.open_name = open_name
        self.open_detail = open_detail
        self.open_decision = open_decision
        self.groups = None if groups is None else list(groups)
        self.open_group = open_group
        self.update()

    @property
    def text_height(self) -> int:
        """Of the text under the open query, px."""
        return OPEN_TEXT_HEIGHT + (GROUP_TEXT_HEIGHT if self.open_group else 0)

    def text_rect(self, item: LineItem) -> QRectF:
        """Where the name, decision and place of the open query are."""
        rect = self.item_rect(item)
        return QRectF(0, rect.bottom() + 6, self.width(), item.text_height - 4)

    @property
    def items(self) -> list[LineItem]:
        return line_items(
            len(self.statuses),
            self.position,
            self.height() - 2 * _MARGIN,
            text_height=self.text_height,
        )

    def item_rect(self, item: LineItem) -> QRectF:
        return QRectF(
            (self.width() - item.width) / 2,
            item.top + _MARGIN,
            item.width,
            item.height,
        )

    def item_at(self, point: QPointF) -> LineItem | None:
        """The query under ``point``, with a few px around a dot."""
        for item in self.items:
            margin = 0 if item.thumb else (DOT_STEP - DOT_SIZE) / 2
            rect = self.item_rect(item).adjusted(-margin, -margin, margin, margin)
            if rect.contains(point):
                return item
        return None

    def paintEvent(self, event) -> None:
        items = self.items
        if not items:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        # The line behind the queries
        x = self.width() / 2
        first, last = self.item_rect(items[0]), self.item_rect(items[-1])
        painter.setPen(QPen(QColor(style.BORDER), 2))
        painter.drawLine(QPointF(x, first.center().y()), QPointF(x, last.center().y()))
        self._draw_group_bars(painter, items)
        for item in items:
            status = self.statuses[item.index]
            color = QColor(STATUS_COLORS[status])
            rect = self.item_rect(item)
            dashed = status == QUERY_DEPENDS
            if item.thumb:
                self._draw_thumb(painter, item, rect, color, dashed)
                if item.label:
                    self._draw_open_text(painter, item, color)
            elif dashed:
                # An open dot: undecided, but out of date
                painter.setPen(QPen(color, 2))
                painter.setBrush(QColor(style.WINDOW))
                painter.drawEllipse(rect.adjusted(1, 1, -1, -1))
            else:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(color)
                painter.drawEllipse(rect)

    def group_runs(self, items: list[LineItem]) -> list[tuple[int, int, int]]:
        """The confused pairs on the line: (group, first item, last item),
        as positions in ``items``; [] without groups."""
        if self.groups is None:
            return []
        runs = []
        for k, item in enumerate(items):
            group = self.groups[item.index]
            if runs and runs[-1][0] == group:
                runs[-1] = (group, runs[-1][1], k)
            else:
                runs.append((group, k, k))
        return runs

    def _draw_group_bars(self, painter, items: list[LineItem]) -> None:
        """A bar on the left from the first to the last query of each
        confused pair on the line."""
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        for group, first, last in self.group_runs(items):
            top = self.item_rect(items[first]).top()
            bottom = self.item_rect(items[last]).bottom()
            color = QColor(GROUP_COLORS[group % len(GROUP_COLORS)])
            painter.setBrush(color)
            painter.drawRoundedRect(
                QRectF(GROUP_BAR_X, top, GROUP_BAR_WIDTH, bottom - top), 2, 2
            )
        painter.restore()

    def _draw_thumb(
        self, painter, item: LineItem, rect: QRectF, color, dashed: bool = False
    ) -> None:
        shape = QPainterPath()
        shape.addRoundedRect(rect, _RADIUS, _RADIUS)
        painter.save()
        painter.setClipPath(shape)
        painter.fillRect(rect, QColor(style.RAISED))
        pixmap: QPixmap | None = self.thumb_for(item.index)
        if pixmap is not None:
            scaled = pixmap.scaled(
                rect.size().toSize(),
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            painter.drawPixmap(
                round(rect.x() + (rect.width() - scaled.width()) / 2),
                round(rect.y() + (rect.height() - scaled.height()) / 2),
                scaled,
            )
        painter.restore()
        current = item.index == self.position
        width = 4 if current else 2
        painter.setBrush(Qt.BrushStyle.NoBrush)
        pen = QPen(color, width)
        if dashed:
            pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        inner = rect.adjusted(width / 2, width / 2, -width / 2, -width / 2)
        painter.drawRoundedRect(inner, _RADIUS, _RADIUS)
        if current:
            # The open query: a second frame in the selection colour
            painter.setPen(QPen(QColor(style.ACCENT), 2))
            painter.drawRoundedRect(
                rect.adjusted(-4, -4, 4, 4), _RADIUS + 3, _RADIUS + 3
            )

    def _draw_open_text(self, painter, item: LineItem, color) -> None:
        """The open query's name, its decision and its place, over the
        line."""
        area = self.text_rect(item)
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(style.CARD))
        painter.drawRect(area)
        name_font = QFont(self.font())
        name_font.setPointSizeF(9)
        name_font.setBold(True)
        detail_font = QFont(self.font())
        detail_font.setPointSizeF(8.5)
        lines = [
            (self.open_name, name_font, QColor(style.TEXT)),
            (self.open_decision, detail_font, color),
            (self.open_detail, detail_font, QColor(style.MUTED)),
        ]
        if self.open_group:
            lines.append((self.open_group, detail_font, QColor(style.MUTED)))
        half = area.height() / len(lines)
        for row, (text, font, pen) in enumerate(lines):
            top = area.top() + row * half
            painter.setFont(font)
            painter.setPen(pen)
            shown = painter.fontMetrics().elidedText(
                text, Qt.TextElideMode.ElideMiddle, round(area.width())
            )
            painter.drawText(
                QRectF(area.left(), top, area.width(), half),
                Qt.AlignmentFlag.AlignCenter,
                shown,
            )
        painter.restore()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            item = self.item_at(event.position())
            if item is not None:
                self.open_query.emit(item.index)

    def mouseMoveEvent(self, event) -> None:
        cursor = (
            Qt.CursorShape.PointingHandCursor
            if self.item_at(event.position()) is not None
            else Qt.CursorShape.ArrowCursor
        )
        self.setCursor(cursor)

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta:
            self.step.emit(-1 if delta > 0 else 1)
        event.accept()

    def event(self, event) -> bool:
        if event.type() == event.Type.ToolTip:
            item = self.item_at(QPointF(event.pos()))
            if item is None:
                QToolTip.hideText()
            else:
                QToolTip.showText(event.globalPos(), self.tooltips[item.index], self)
            return True
        return super().event(event)


class QueryStats(QWidget):
    """The statistics of the queue above the query line."""

    def __init__(
        self, parent: QWidget | None = None, statuses: tuple[str, ...] = QUERY_STATUSES
    ):
        """``statuses``: the review statuses of the run (session.statuses)."""
        super().__init__(parent)
        self.statuses = statuses
        self.ring = ShareRing()
        self.ring.setToolTip("Queries of the queue with a decision, by their status")
        self.total_label = QLabel()
        self.total_label.setObjectName("statsTotal")
        self.decided_label = QLabel()
        self.decided_label.setObjectName("muted")
        totals = QVBoxLayout()
        totals.setSpacing(0)
        totals.addStretch(1)
        totals.addWidget(self.total_label)
        totals.addWidget(self.decided_label)
        totals.addStretch(1)
        top = QHBoxLayout()
        top.setSpacing(8)
        top.addWidget(self.ring)
        top.addLayout(totals, 1)
        # One row per status: a dot in its colour, the number and the name
        self.count_labels: dict[str, QLabel] = {}
        legend = QGridLayout()
        legend.setHorizontalSpacing(6)
        legend.setVerticalSpacing(1)
        for row, status in enumerate(statuses):
            dot = QLabel("●")
            dot.setStyleSheet(f"color: {STATUS_COLORS[status]};")
            count = QLabel("0")
            count.setAlignment(Qt.AlignmentFlag.AlignRight)
            name = QLabel(status)
            name.setObjectName("muted")
            legend.addWidget(dot, row, 0)
            legend.addWidget(count, row, 1)
            legend.addWidget(name, row, 2)
            self.count_labels[status] = count
        legend.setColumnStretch(2, 1)
        # Top 1 and top N over the queries with a current ID in the database
        self.top1_label = QLabel()
        self.top_n_label = QLabel()
        for label in (self.top1_label, self.top_n_label):
            label.setObjectName("accuracy")
        self.accuracy_title = QLabel()
        self.accuracy_title.setObjectName("muted")
        self.accuracy_title.setWordWrap(True)
        accuracy = QVBoxLayout()
        accuracy.setSpacing(1)
        accuracy.addWidget(self.accuracy_title)
        accuracy.addWidget(self.top1_label)
        accuracy.addWidget(self.top_n_label)
        self._accuracy = QWidget()
        self._accuracy.setLayout(accuracy)
        accuracy.setContentsMargins(0, 0, 0, 0)
        self._accuracy.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addLayout(top)
        layout.addLayout(legend)
        layout.addWidget(self._accuracy)

    def set_counts(self, counts: dict[str, int]) -> None:
        """``counts``: the number of queries of every status
        (session.status_counts)."""
        total = sum(counts.values())
        # "Check next round" has no decision yet either
        decided = [
            s for s in self.statuses if s not in (QUERY_NOT_REVIEWED, QUERY_DEPENDS)
        ]
        nr_decided = sum(counts[s] for s in decided)
        self.ring.show_shares(
            [counts[s] for s in decided],
            0,
            total,
            False,
            colors=[STATUS_COLORS[s] for s in decided],
        )
        self.total_label.setText(f"{total} {'query' if total == 1 else 'queries'}")
        self.decided_label.setText(f"{nr_decided} decided")
        for status, label in self.count_labels.items():
            label.setText(str(counts[status]))

    def set_accuracy(self, accuracy: QueueAccuracy) -> None:
        """Top 1 and top N of the queue (session.accuracy); hidden when no
        query of the queue has a current ID in the database."""
        n_labelled = accuracy.nr_labelled
        self._accuracy.setVisible(n_labelled > 0)
        if n_labelled == 0:
            return

        def line(name: str, count: int) -> str:
            return f"{name}: {count} / {n_labelled}  ({count / n_labelled:.0%})"

        self.accuracy_title.setText(
            f"Current ID among the candidates, {n_labelled} "
            f"{'query' if n_labelled == 1 else 'queries'}"
        )
        self.top1_label.setText(line("Top 1", accuracy.top1))
        self.top_n_label.setText(line(f"Top {accuracy.n}", accuracy.top_n))
        tooltip = (
            "Queries of the queue whose current ID (their label in the run "
            "folder) is the prediction (top 1) or among the first "
            f"{accuracy.n} candidates (top {accuracy.n}, the shown ones)"
        )
        if accuracy.nr_not_in_database:
            tooltip += (
                f"; {accuracy.nr_not_in_database} with a current ID that is not "
                "in the database are not counted"
            )
        self._accuracy.setToolTip(tooltip)
