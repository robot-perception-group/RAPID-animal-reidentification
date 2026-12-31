"""
flow_layout.py - a layout that puts its widgets in a row and wraps them into
more rows when the room is too narrow.

The review's bottom bar uses it, with each group of controls as one widget,
so that a group is never split. On a row that starts with the first widget
(the review's actions), the room left over goes right after it, so the other
groups of that row are at the right end, as on one wide row; the other rows
are at the right end too.
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtWidgets import QLayout, QLayoutItem, QWidget


class FlowLayout(QLayout):
    def __init__(self, parent: QWidget | None = None, spacing: int = 8):
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._spacing = spacing

    # QLayout
    def addItem(self, item: QLayoutItem) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int) -> QLayoutItem | None:
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._arrange(QRect(0, 0, width, 0), move=False)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._arrange(rect, move=True)

    def sizeHint(self) -> QSize:
        """All on one row."""
        items = self._shown()
        width = sum(i.sizeHint().width() for i in items)
        width += self._spacing * max(0, len(items) - 1)
        height = max((i.sizeHint().height() for i in items), default=0)
        return QSize(width, height) + self._margins()

    def minimumSize(self) -> QSize:
        """The widest widget: every one on a row of its own."""
        size = QSize()
        for item in self._shown():
            size = size.expandedTo(item.minimumSize())
        return size + self._margins()

    # The rows
    def _margins(self) -> QSize:
        m = self.contentsMargins()
        return QSize(m.left() + m.right(), m.top() + m.bottom())

    def _shown(self) -> list[QLayoutItem]:
        return [i for i in self._items if not i.isEmpty()]

    def rows(self, width: int) -> list[list[QLayoutItem]]:
        """The widgets of each row in a room ``width`` px wide (margins
        included)."""
        m = self.contentsMargins()
        room = width - m.left() - m.right()
        rows: list[list[QLayoutItem]] = []
        used = 0
        for item in self._shown():
            w = item.sizeHint().width()
            if rows and used + self._spacing + w <= room:
                rows[-1].append(item)
                used += self._spacing + w
            else:
                rows.append([item])
                used = w
        return rows

    def _arrange(self, rect: QRect, move: bool) -> int:
        """Place the widgets (``move``) in ``rect``; the height they take."""
        m = self.contentsMargins()
        left, right = rect.x() + m.left(), rect.right() - m.right()
        y = rect.y() + m.top()
        first = self._shown()[:1]
        for row in self.rows(rect.width()):
            height = max(i.sizeHint().height() for i in row)
            if move:
                widths = [min(i.sizeHint().width(), right - left + 1) for i in row]
                spare = right - left + 1 - sum(widths)
                spare -= self._spacing * (len(row) - 1)
                x = left if row[0] in first else left + spare
                for k, (item, w) in enumerate(zip(row, widths, strict=True)):
                    h = item.sizeHint().height()
                    item.setGeometry(
                        QRect(QPoint(x, y + (height - h) // 2), QSize(w, h))
                    )
                    x += w + self._spacing
                    if k == 0 and row[0] in first:
                        x += spare
            y += height + self._spacing
        return y - self._spacing - rect.y() + m.bottom() if self._shown() else 0
