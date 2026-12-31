"""
match_canvas.py - the widget that shows the match view.

The match view is one image (match_rendering.render_matches): the query and
the selected database image side by side. The canvas draws it in its middle,
shrunk to fit, with a caption right above each of the two images: a title
in large text and a line under it (``set_caption``). The
title can end with a mark in its own colour (✔ / ✘). A caption may be wider
than its image, up to the middle of the gap, and the line under the title is
shortened in the middle when it does not fit.

Each of the two images has its own zoom (a pane): the canvas is split in the
middle of the gap between them, and the mouse wheel zooms the image on that
side around the pointer, dragging with the left button moves it, and a double
click fits it again. A zoomed image stays on its own side. The lines between
the two (``MatchView.lines``) are drawn by the canvas on top of both, one
width on the screen at every zoom, so they always join the two keypoints
where they are shown. A line whose keypoint is zoomed over to the other side
is left out, so a line is never drawn across the other image.

The zoom stays when another view is set (another image, M, the switches),
until ``reset_zoom``: the review screen calls it when another query is
opened.
"""

from __future__ import annotations

import html

import numpy as np
from PySide6.QtCore import QPointF, QRect, QSize, Qt
from PySide6.QtGui import QColor, QFontMetrics, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy, QWidget

from rapid.gui import style
from rapid.review.match_rendering import MatchView, Rect

CAPTION_HEIGHT = 50  # of the two lines above the images, px
CAPTION_TITLE_PT = 14  # the title of a caption
CAPTION_LINE_PT = 10  # the line under it
ZOOM_STEP = 1.25  # per notch of the mouse wheel
# The most widget px one px of the match view can take: the zoom ends there
MAX_PIXEL_SCALE = 8.0
LINE_WIDTH = 2.0  # of a match line, widget px, at every zoom

# The two panes: the query and the selected database image
QUERY, IMAGE = 0, 1
PANES = (QUERY, IMAGE)


def to_pixmap(image: np.ndarray) -> QPixmap:
    """An OpenCV image (grayscale or BGR, uint8) as a pixmap."""
    image = np.ascontiguousarray(image)
    height, width = image.shape[:2]
    if image.ndim == 2:
        image_format, bytes_per_line = QImage.Format.Format_Grayscale8, width
    else:
        image_format, bytes_per_line = QImage.Format.Format_BGR888, 3 * width
    # copy(): the QImage must not point into an array that can go away
    qimage = QImage(image.data, width, height, bytes_per_line, image_format).copy()
    return QPixmap.fromImage(qimage)


def _place(start: float, room: float, size: float, center: float) -> int:
    """Where an image starts along one axis of its pane: with ``center`` (a
    share of its size) in the middle of the room, but a larger image leaves
    no empty edge and a smaller one does not leave the room."""
    position = start + room / 2 - center * size
    low, high = sorted((start, start + room - size))
    return int(round(min(high, max(low, position))))


class MatchCanvas(QWidget):
    """Shows a MatchView, or a message when there is none to show."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._view: MatchView | None = None
        self._pixmap: QPixmap | None = None
        self._message = ""
        # Per pane: the zoom, as a multiple of the size that fits (1: fits),
        # and the point of its image in the middle of the pane, as a share of
        # the image's width and height (None: where it is when it fits)
        self._zooms = [1.0, 1.0]
        self._centers: list[tuple[float, float] | None] = [None, None]
        # The pane being dragged and where the pointer was
        self._drag: tuple[int, QPointF] | None = None
        # What the two images are; the canvas keeps them above the images
        self.query_caption = QLabel(self)
        self.image_caption = QLabel(self)
        # Per pane: (title, mark, mark colour, the line under it)
        self._captions: list[tuple[str, str, str, str]] = [("", "", "", "")] * 2
        for caption in (self.query_caption, self.image_caption):
            caption.setObjectName("caption")
            caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
            caption.setTextFormat(Qt.TextFormat.RichText)
            caption.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            caption.hide()
        self.set_caption(QUERY, "Query")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 240)
        self.setToolTip(
            "Wheel: zoom the image  ·  drag: move it  ·  double click: fit it"
        )

    def sizeHint(self) -> QSize:
        return QSize(900, 600)

    def set_view(self, view: MatchView) -> None:
        self._view = view
        self._pixmap = to_pixmap(view.image)
        self._message = ""
        self._place_captions()
        self.update()

    def set_caption(
        self, pane: int, title: str, line: str = "", mark: str = "", color: str = ""
    ) -> None:
        """The caption of ``pane``: ``title`` in large text, ``mark`` after
        it in ``color``, and ``line`` under it. Its accessible name is the
        whole of it in one line."""
        self._captions[pane] = (title, mark, color, line)
        caption = (self.query_caption, self.image_caption)[pane]
        text = title + (f"  {mark}" if mark else "") + (f"  ·  {line}" if line else "")
        caption.setAccessibleName(text)
        self._caption_text(pane)

    def caption_text(self, pane: int) -> str:
        """The caption of ``pane`` in one line."""
        return (self.query_caption, self.image_caption)[pane].accessibleName()

    def _caption_text(self, pane: int) -> None:
        """Write the caption of ``pane`` for its width: the line under the
        title is shortened in the middle if it does not fit."""
        caption = (self.query_caption, self.image_caption)[pane]
        title, mark, color, line = self._captions[pane]
        font = caption.font()
        font.setPointSizeF(CAPTION_LINE_PT)
        shown = QFontMetrics(font).elidedText(
            line, Qt.TextElideMode.ElideMiddle, max(20, caption.width() - 8)
        )
        mark_html = (
            f'&nbsp;&nbsp;<span style="color: {color};">{html.escape(mark)}</span>'
            if mark
            else ""
        )
        caption.setText(
            f'<div style="font-size: {CAPTION_TITLE_PT}pt; font-weight: 700; '
            f'color: {style.TEXT};">'
            f"{html.escape(title)}{mark_html}</div>"
            f'<div style="font-size: {CAPTION_LINE_PT}pt;">{html.escape(shown)}</div>'
        )

    def set_message(self, message: str) -> None:
        """Show a text instead of a match view."""
        self._view = None
        self._pixmap = None
        self._message = message
        self._place_captions()
        self.update()

    @property
    def message(self) -> str:
        return self._message

    @property
    def view(self) -> MatchView | None:
        return self._view

    # ------------------------------------------------------------------
    # Where the view is drawn
    # ------------------------------------------------------------------

    @property
    def fit_scale(self) -> float:
        """Widget px per px of the match view when it fits. The view is only
        made smaller to fit: it is drawn enlarged already
        (match_rendering.DEFAULT_SCALE)."""
        if self._view is None:
            return 1.0
        height, width = self._view.image.shape[:2]
        room = max(1, self.height() - CAPTION_HEIGHT)
        return min(1.0, self.width() / width, room / height)

    @property
    def max_zoom(self) -> float:
        """The largest zoom: one px of the view takes MAX_PIXEL_SCALE widget
        px (at least 1, the fitting view)."""
        return max(1.0, MAX_PIXEL_SCALE / self.fit_scale)

    def image_rect(self) -> QRect:
        """Where the whole match view is when it fits: it and the captions
        above it are in the middle, left to right and top to bottom. Empty
        without a view."""
        if self._pixmap is None:
            return QRect()
        scale = self.fit_scale
        width = round(self._pixmap.width() * scale)
        height = round(self._pixmap.height() * scale)
        room = self.height() - CAPTION_HEIGHT
        return QRect(
            (self.width() - width) // 2,
            CAPTION_HEIGHT + (room - height) // 2,
            width,
            height,
        )

    def panes(self) -> tuple[int, ...]:
        """The panes there are: none without a view, the query alone without
        a shown database image, else both."""
        if self._view is None:
            return ()
        return PANES if self._view.db_rect is not None else (QUERY,)

    def _source(self, pane: int) -> Rect:
        """The image of a pane, in px of the match view."""
        if pane == QUERY:
            return self._view.query_rect
        return self._view.db_rect

    def pane_area(self, pane: int) -> QRect:
        """The part of the widget below the captions a pane has: split in
        the middle of the gap between the two images when they fit."""
        top, room = CAPTION_HEIGHT, self.height() - CAPTION_HEIGHT
        if len(self.panes()) < 2:
            return QRect(0, top, self.width(), room)
        query, image = self._source(QUERY), self._source(IMAGE)
        split = self.image_rect().x() + round(
            (query.x + query.width + image.x) / 2 * self.fit_scale
        )
        if pane == QUERY:
            return QRect(0, top, split, room)
        return QRect(split, top, self.width() - split, room)

    def pane_at(self, point: QPointF) -> int | None:
        """The pane on the side of ``point`` (widget px); None without a
        view."""
        panes = self.panes()
        if not panes:
            return None
        if len(panes) == 1 or point.x() < self.pane_area(IMAGE).x():
            return QUERY
        return IMAGE

    def zoom(self, pane: int) -> float:
        """The zoom of a pane, as a multiple of the fitting size (1: fits)."""
        return self._zooms[pane]

    def pane_scale(self, pane: int) -> float:
        """Widget px per px of the match view in a pane."""
        return self.fit_scale * self._zooms[pane]

    def pane_rect(self, pane: int) -> QRect:
        """Where the image of a pane is drawn on the widget; it is only
        seen inside its pane_area."""
        source = self._source(pane)
        scale = self.pane_scale(pane)
        width = round(source.width * scale)
        height = round(source.height * scale)
        center = self._centers[pane]
        if center is None:  # where it is in the fitting view
            frame = self.image_rect()
            return QRect(
                frame.x() + round(source.x * scale),
                frame.y() + round(source.y * scale),
                width,
                height,
            )
        area = self.pane_area(pane)
        return QRect(
            _place(area.x(), area.width(), width, center[0]),
            _place(area.y(), area.height(), height, center[1]),
            width,
            height,
        )

    def to_widget(self, pane: int, x: float, y: float) -> QPointF:
        """Widget px of the point (x, y) of a pane's image (px of the match
        view from the top left of that image; the centre of a px is a whole
        number, as for the keypoints)."""
        frame = self.pane_rect(pane)
        scale = self.pane_scale(pane)
        return QPointF(frame.x() + (x + 0.5) * scale, frame.y() + (y + 0.5) * scale)

    def _set_center(self, pane: int, center: tuple[float, float]) -> None:
        """Keep the centre a pane's image is drawn around, after it was kept
        off an empty edge, so that the next move starts from what is shown."""
        self._centers[pane] = center
        frame = self.pane_rect(pane)
        area = self.pane_area(pane)
        self._centers[pane] = (
            (area.x() + area.width() / 2 - frame.x()) / frame.width(),
            (area.y() + area.height() / 2 - frame.y()) / frame.height(),
        )

    # ------------------------------------------------------------------
    # Zoom and move
    # ------------------------------------------------------------------

    def reset_zoom(self, pane: int | None = None) -> None:
        """Fit a pane again; both if None."""
        for k in PANES if pane is None else (pane,):
            self._zooms[k] = 1.0
            self._centers[k] = None
        self._place_captions()
        self.update()

    def zoom_by(self, steps: float, at: QPointF, pane: int | None = None) -> None:
        """Zoom ``steps`` wheel notches in (out if negative) the image of
        ``pane`` (the one on the side of ``at`` if None), keeping its point
        under ``at`` (widget px) where it is."""
        if pane is None:
            pane = self.pane_at(at)
        if pane is None or pane not in self.panes():
            return
        frame = self.pane_rect(pane)
        # The point of the image under ``at``, as a share of its size
        u = (at.x() - frame.x()) / frame.width()
        v = (at.y() - frame.y()) / frame.height()
        zoom = min(self.max_zoom, max(1.0, self._zooms[pane] * ZOOM_STEP**steps))
        self._zooms[pane] = zoom
        if zoom == 1.0:
            self._centers[pane] = None  # back where it fits
        else:
            source = self._source(pane)
            scale = self.pane_scale(pane)
            area = self.pane_area(pane)
            # The centre that puts that point under ``at`` again
            self._set_center(
                pane,
                (
                    u + (area.x() + area.width() / 2 - at.x()) / (source.width * scale),
                    v
                    + (area.y() + area.height() / 2 - at.y()) / (source.height * scale),
                ),
            )
        self._place_captions()
        self.update()

    def move_by(self, pane: int, dx: float, dy: float) -> None:
        """Move the zoomed image of a pane by (dx, dy) widget px; a fitting
        one does not move."""
        if pane not in self.panes() or self._zooms[pane] == 1.0:
            return
        frame = self.pane_rect(pane)
        center = self._centers[pane]
        self._set_center(
            pane, (center[0] - dx / frame.width(), center[1] - dy / frame.height())
        )
        self._place_captions()
        self.update()

    def wheelEvent(self, event) -> None:
        steps = event.angleDelta().y() / 120
        if steps and self._pixmap is not None:
            self.zoom_by(steps, event.position())
            event.accept()
        else:
            super().wheelEvent(event)

    def mousePressEvent(self, event) -> None:
        pane = self.pane_at(event.position())
        if (
            event.button() == Qt.MouseButton.LeftButton
            and pane is not None
            and self._zooms[pane] > 1.0
        ):
            self._drag = (pane, event.position())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag is not None:
            pane, before = self._drag
            delta = event.position() - before
            self._drag = (pane, event.position())
            self.move_by(pane, delta.x(), delta.y())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag = None
            self.unsetCursor()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        pane = self.pane_at(event.position())
        if event.button() == Qt.MouseButton.LeftButton and pane is not None:
            self.reset_zoom(pane)
        super().mouseDoubleClickEvent(event)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def _place_captions(self) -> None:
        """Put each caption above its image, on the part of it that is in
        its pane; without a view, and for an image that is not there or not
        in its pane, it is hidden."""
        panes = self.panes()
        for pane, caption in zip(
            PANES, (self.query_caption, self.image_caption), strict=True
        ):
            if pane not in panes:
                caption.hide()
                continue
            frame = self.pane_rect(pane)
            area = self.pane_area(pane)
            # Centred on its image, as wide as its pane lets it be on both
            # sides: wider than the image, into the gap, if there is room
            middle = min(max(frame.center().x(), area.left()), area.right())
            half = max(frame.width() // 2, 0)
            half = max(half, min(middle - area.left(), area.right() - middle))
            place = QRect(
                middle - half,
                max(0, frame.y() - CAPTION_HEIGHT),
                2 * half,
                CAPTION_HEIGHT,
            ).intersected(QRect(area.x(), 0, area.width(), self.height()))
            caption.setVisible(not place.isEmpty())
            if not place.isEmpty():
                caption.setGeometry(place)
                self._caption_text(pane)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place_captions()

    def drawn_lines(self) -> list[tuple[QPointF, QPointF, QColor]]:
        """The match lines as they are drawn: (query end, database image end,
        colour) in widget px, the best one last. A line has its query end on
        the query's side of the split between the panes and its other end on
        the other side, so each part of it is over its own image; a line
        whose keypoint is zoomed over to the other side is left out. A
        keypoint zoomed out of its pane's outer edge still shows which way
        its line goes."""
        if self._view is None or IMAGE not in self.panes():
            return []
        lines = self._view.lines
        if lines is None or len(lines) == 0:
            return []
        split = self.pane_area(IMAGE).x()
        drawn = []
        for (qx, qy), (dx, dy), (blue, green, red) in zip(
            lines.query_points[::-1],
            lines.db_points[::-1],
            lines.colors[::-1].tolist(),
            strict=True,
        ):
            start, end = self.to_widget(QUERY, qx, qy), self.to_widget(IMAGE, dx, dy)
            if start.x() < split <= end.x():
                drawn.append((start, end, QColor(red, green, blue)))
        return drawn

    def _draw_lines(self, painter: QPainter) -> None:
        """The match lines on top of both images (``drawn_lines``); they
        stay below the captions."""
        drawn = self.drawn_lines()
        if not drawn:
            return
        painter.setClipRect(
            QRect(0, CAPTION_HEIGHT, self.width(), self.height() - CAPTION_HEIGHT)
        )
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen()
        pen.setWidthF(LINE_WIDTH)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        for start, end, colour in drawn:
            pen.setColor(colour)
            painter.setPen(pen)
            painter.drawLine(start, end)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        if self._pixmap is None:
            painter.drawText(
                self.rect().adjusted(12, 12, -12, -12),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._message,
            )
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        for pane in self.panes():
            source = self._source(pane)
            # A zoomed image stays in its pane, below the captions
            painter.setClipRect(self.pane_area(pane))
            painter.drawPixmap(
                self.pane_rect(pane),
                self._pixmap,
                QRect(source.x, source.y, source.width, source.height),
            )
        self._draw_lines(painter)
