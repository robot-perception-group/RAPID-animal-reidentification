"""
crop_window.py - the crop tool of the GUI.

One image of a folder at a time, fitted to the window. A drag on it draws the
crop rectangle; it can then be moved (a drag inside it) and resized (a drag
on an edge or a corner). Enter saves it and opens the next image. The arrow
keys (or a click on the list) go to another image and save the rectangle
first; leaving the page (its back arrow, or closing the window) asks
whether to save one that is not saved yet. Del removes the crop.
What a crop is, where it goes and crops.csv are in rapid.tools.crop_folder,
without the GUI toolkit.
"""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from rapid.gui import style
from rapid.gui.match_canvas import to_pixmap
from rapid.modules.img_processing import UnreadableImageError
from rapid.tools.crop_folder import MIN_SIZE, Box, CropFolder, clamp_box

# An image is shown no larger than this (px on its longer side); the crop is
# still cut from the full image
MAX_SHOWN = 2000
MARGIN = 12  # px around the image in the canvas
SHADE = QColor(0, 0, 0, 140)  # over the part of the image outside the crop
BOX_WIDTH = 2.0
HANDLE_SIZE = 7.0  # px of the squares on the corners and edges
GRIP = 8.0  # widget px: how near an edge or a corner a press takes hold of it

# What a drag holds, besides edges ("l", "r", "t", "b" and the corners "lt" ...)
GRIP_MOVE = "move"  # the whole rectangle
GRIP_NEW = "new"  # a new rectangle
CROSS = Qt.CursorShape.CrossCursor
GRIP_CURSORS = {
    GRIP_MOVE: Qt.CursorShape.SizeAllCursor,
    "l": Qt.CursorShape.SizeHorCursor,
    "r": Qt.CursorShape.SizeHorCursor,
    "t": Qt.CursorShape.SizeVerCursor,
    "b": Qt.CursorShape.SizeVerCursor,
    "lt": Qt.CursorShape.SizeFDiagCursor,
    "rb": Qt.CursorShape.SizeFDiagCursor,
    "rt": Qt.CursorShape.SizeBDiagCursor,
    "lb": Qt.CursorShape.SizeBDiagCursor,
}

Edges = tuple[float, float, float, float]  # left, top, right, bottom

MARK_CROPPED = "✔"
MARK_NOT_CROPPED = "·"
MARK_UNREADABLE = "⚠"
HINT = (
    "Drag on the image: draw the crop   ·   drag inside it: move it   ·   drag an "
    "edge or a corner: resize it\nEnter: save the crop and open the next image   ·"
    "   ← →: other image, the crop is saved   ·   Del: remove the crop"
)

# The answers to "Save the crop?" on closing the window
ANSWER_SAVE = "save"
ANSWER_DISCARD = "discard"
ANSWER_CANCEL = "cancel"


def shown_image(image: np.ndarray) -> np.ndarray:
    """The image as it is shown: at most MAX_SHOWN px on its longer side."""
    height, width = image.shape[:2]
    factor = MAX_SHOWN / max(height, width)
    if factor >= 1:
        return image
    size = (max(1, round(width * factor)), max(1, round(height * factor)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


class CropCanvas(QWidget):
    """The image, fitted to the widget, with the crop rectangle on it.

    A drag outside the rectangle draws a new one; a drag inside it moves it,
    a drag on one of its edges or corners resizes it. The rectangle is only
    shown and changed here; ``box_changed`` tells the window when a drag has
    ended, and the window saves it.
    """

    # The rectangle after a drag: (x, y, w, h) in px of the original image
    box_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        # The cursor follows the mouse without a button held: it shows what a
        # drag would do
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.pixmap: QPixmap | None = None
        self.image_size = (0, 0)  # width, height of the original image
        # x, y, w, h in px of the original image (not rounded while edited)
        self.box: tuple[float, float, float, float] | None = None
        self.message = ""
        self._grip: str | None = None  # what the drag holds: GRIP_* or edges
        self._press = (0.0, 0.0)  # where it started, px of the original image
        self._start: Edges = (0.0, 0.0, 0.0, 0.0)  # the rectangle then
        self._edges: Edges = (0.0, 0.0, 0.0, 0.0)  # the rectangle now

    def sizeHint(self) -> QSize:
        return QSize(900, 700)

    def set_image(self, pixmap: QPixmap, width: int, height: int, box) -> None:
        """Show an image of ``width`` x ``height`` px (the pixmap may be
        smaller) with a rectangle, or None."""
        self.pixmap, self.image_size = pixmap, (width, height)
        self.message = ""
        self._grip = None
        self.set_box(box)

    def set_box(self, box) -> None:
        self.box = None if box is None else tuple(float(v) for v in box)
        self.update()

    def set_message(self, message: str) -> None:
        """Show a message instead of an image."""
        self.pixmap, self.image_size, self.box = None, (0, 0), None
        self.message = message
        self._grip = None
        self.update()

    @property
    def dragging(self) -> bool:
        return self._grip is not None

    def scale(self) -> float:
        """Widget px per px of the original image."""
        width, height = self.image_size
        if not width or not height:
            return 1.0
        room_w = max(1, self.width() - 2 * MARGIN)
        room_h = max(1, self.height() - 2 * MARGIN)
        return min(room_w / width, room_h / height)

    def image_rect(self) -> QRectF:
        """Where the image is drawn: fitted and in the middle."""
        width, height = self.image_size
        scale = self.scale()
        w, h = width * scale, height * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def to_image(self, point: QPointF) -> tuple[float, float]:
        """A widget point as px of the original image, kept inside it."""
        rect, scale = self.image_rect(), self.scale()
        width, height = self.image_size
        x = (point.x() - rect.x()) / scale
        y = (point.y() - rect.y()) / scale
        return min(max(x, 0.0), width), min(max(y, 0.0), height)

    def to_widget(self, x: float, y: float) -> QPointF:
        rect, scale = self.image_rect(), self.scale()
        return QPointF(rect.x() + x * scale, rect.y() + y * scale)

    def _shown_box(self) -> QRectF | None:
        """The rectangle to draw, in widget px: the one being dragged, else
        the box."""
        if self._grip is not None:
            left, top, right, bottom = self._edges
        elif self.box is not None:
            x, y, w, h = self.box
            left, top, right, bottom = x, y, x + w, y + h
        else:
            return None
        a, b = self.to_widget(left, top), self.to_widget(right, bottom)
        return QRectF(a, b).normalized()

    def grip_at(self, point: QPointF) -> str | None:
        """
        What a press at ``point`` (widget px) would hold: the edges near it
        ("l" or "r", then "t" or "b": an edge, or two for a corner), GRIP_MOVE
        inside the rectangle, or None (outside it: a new rectangle).
        """
        if self.pixmap is None or self.box is None:
            return None
        rect = self._shown_box()
        x, y = point.x(), point.y()
        if not (
            rect.left() - GRIP <= x <= rect.right() + GRIP
            and rect.top() - GRIP <= y <= rect.bottom() + GRIP
        ):
            return None
        grip = ""
        to_left, to_right = abs(x - rect.left()), abs(x - rect.right())
        to_top, to_bottom = abs(y - rect.top()), abs(y - rect.bottom())
        # On a small rectangle both edges are near: the nearer one
        if min(to_left, to_right) <= GRIP:
            grip += "l" if to_left <= to_right else "r"
        if min(to_top, to_bottom) <= GRIP:
            grip += "t" if to_top <= to_bottom else "b"
        if grip:
            return grip
        return GRIP_MOVE if rect.contains(point) else None

    # ------------------------------------------------------------------
    # The mouse
    # ------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        if (
            event.button() != Qt.MouseButton.LeftButton
            or self.pixmap is None
            or not self.image_rect().contains(event.position())
            and self.grip_at(event.position()) is None
        ):
            super().mousePressEvent(event)
            return
        grip = self.grip_at(event.position())
        self._press = self.to_image(event.position())
        if grip is None:
            # A new rectangle: its right bottom corner follows the mouse
            x, y = self._press
            grip, self._start = GRIP_NEW, (x, y, x, y)
        else:
            x, y, w, h = self.box
            self._start = (x, y, x + w, y + h)
        self._grip, self._edges = grip, self._start
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._grip is None:
            self.setCursor(GRIP_CURSORS.get(self.grip_at(event.position()), CROSS))
            super().mouseMoveEvent(event)
            return
        x, y = self.to_image(event.position())
        left, top, right, bottom = self._start
        if self._grip == GRIP_MOVE:
            # The whole rectangle, kept inside the image
            width, height = self.image_size
            dx = min(max(x - self._press[0], -left), width - right)
            dy = min(max(y - self._press[1], -top), height - bottom)
            self._edges = (left + dx, top + dy, right + dx, bottom + dy)
        else:
            grip = "rb" if self._grip == GRIP_NEW else self._grip
            self._edges = (
                x if "l" in grip else left,
                y if "t" in grip else top,
                x if "r" in grip else right,
                y if "b" in grip else bottom,
            )
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._grip is None:
            super().mouseReleaseEvent(event)
            return
        left, right = sorted(self._edges[0::2])
        top, bottom = sorted(self._edges[1::2])
        self._grip = None
        # A click, or a rectangle squeezed too small, keeps the one before
        if right - left >= MIN_SIZE and bottom - top >= MIN_SIZE:
            self.box = (left, top, right - left, bottom - top)
        self.setCursor(GRIP_CURSORS.get(self.grip_at(event.position()), CROSS))
        self.update()
        self.box_changed.emit(self.box)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(style.CARD))
        if self.pixmap is None:
            painter.setPen(QColor(style.MUTED))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.message)
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        image_rect = self.image_rect()
        painter.drawPixmap(image_rect, self.pixmap, QRectF(self.pixmap.rect()))
        box = self._shown_box()
        if box is None:
            return
        box = box.intersected(image_rect)
        # The rest of the image is shaded: four bands around the crop
        for band in (
            QRectF(
                image_rect.left(),
                image_rect.top(),
                image_rect.width(),
                box.top() - image_rect.top(),
            ),
            QRectF(
                image_rect.left(),
                box.bottom(),
                image_rect.width(),
                image_rect.bottom() - box.bottom(),
            ),
            QRectF(
                image_rect.left(),
                box.top(),
                box.left() - image_rect.left(),
                box.height(),
            ),
            QRectF(
                box.right(),
                box.top(),
                image_rect.right() - box.right(),
                box.height(),
            ),
        ):
            if band.width() > 0 and band.height() > 0:
                painter.fillRect(band, SHADE)
        painter.setPen(QPen(QColor(style.ACCENT), BOX_WIDTH))
        painter.drawRect(box)
        # A small square on each corner and edge: they can be dragged
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(style.ACCENT))
        half = HANDLE_SIZE / 2
        for x in (box.left(), box.center().x(), box.right()):
            for y in (box.top(), box.center().y(), box.bottom()):
                if (x, y) != (box.center().x(), box.center().y()):
                    painter.drawRect(
                        QRectF(x - half, y - half, HANDLE_SIZE, HANDLE_SIZE)
                    )


class CropWindow(QMainWindow):
    """The crop tool on one folder: the list of its images on the left, the
    open image on the right."""

    def __init__(self, crops: CropFolder):
        super().__init__()
        self.crops = crops
        self.index = -1
        self.pixels: np.ndarray | None = None  # the open image, full size
        self.unreadable: set[str] = set()
        self.setWindowTitle(f"RAPID – crop {crops.folder.name}")

        self.list = QListWidget()
        self.list.setObjectName("cropList")
        # The arrow keys belong to the window, not to the list
        self.list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.list.setMinimumWidth(220)
        for image in crops.images:
            self.list.addItem(self._item_text(image))
            self.list.item(self.list.count() - 1).setToolTip(image)
        self.list.currentRowChanged.connect(self._row_chosen)

        self.canvas = CropCanvas()
        self.canvas.box_changed.connect(self._box_changed)

        self.where_label = QLabel(f"Crops are saved to {crops.out_dir}")
        self.where_label.setObjectName("muted")
        self.where_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.status_label = QLabel()
        self.count_label = QLabel()
        self.count_label.setObjectName("muted")
        self.hint_label = QLabel(HINT)
        self.hint_label.setObjectName("muted")

        right = QVBoxLayout()
        right.setSpacing(8)
        right.addWidget(self.where_label)
        right.addWidget(self.canvas, 1)
        status = QHBoxLayout()
        status.addWidget(self.status_label, 1)
        status.addWidget(self.count_label)
        right.addLayout(status)
        right.addWidget(self.hint_label)

        central = QWidget()
        central.setObjectName("central")
        layout = QHBoxLayout(central)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(12)
        layout.addWidget(self.list)
        layout.addLayout(right, 1)
        self.setCentralWidget(central)
        self.resize(1200, 820)

        self.shortcuts: dict[str, QShortcut] = {}
        for key, action in (
            ("Return", self.save_and_next),
            ("Enter", self.save_and_next),  # the one of the number pad
            ("Right", self.next_image),
            ("Left", self.previous_image),
            ("Delete", self.remove_crop),
            ("Backspace", self.remove_crop),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(action)
            self.shortcuts[key] = shortcut

        if crops.images:
            # Go on where the work stopped: the first image without a crop
            start = next(
                (
                    i
                    for i, image in enumerate(crops.images)
                    if not crops.is_cropped(image)
                ),
                0,
            )
            self.open_image(start)
        else:
            self.canvas.set_message(f"There are no images in {crops.folder}")
        self._show_status()

    # ------------------------------------------------------------------
    # Moving between the images
    # ------------------------------------------------------------------

    @property
    def image(self) -> str | None:
        """The path of the open image, relative to the folder."""
        if 0 <= self.index < len(self.crops.images):
            return self.crops.images[self.index]
        return None

    def open_image(self, index: int) -> None:
        """Show the image at ``index`` of the list, with its crop. A
        rectangle on the open image that is not saved yet is saved first; if
        that fails, the open image stays."""
        if not 0 <= index < len(self.crops.images):
            return
        if index != self.index and not self.save_unsaved():
            if 0 <= self.index < self.list.count():
                self.list.setCurrentRow(self.index)  # back to the open image
            return
        self.index = index
        if self.list.currentRow() != index:
            self.list.setCurrentRow(index)  # comes back to _row_chosen
        image = self.crops.images[index]
        try:
            self.pixels = self.crops.load(image)
        except (OSError, UnreadableImageError) as error:
            self.pixels = None
            self.unreadable.add(image)
            self._update_item(index)
            self.canvas.set_message(f"Cannot show {image}:\n{error}")
        else:
            height, width = self.pixels.shape[:2]
            pixmap = to_pixmap(shown_image(self.pixels))
            self.canvas.set_image(pixmap, width, height, self.crops.box(image))
        self._show_status()

    def _row_chosen(self, row: int) -> None:
        if row != self.index:
            self.open_image(row)

    def next_image(self) -> None:
        self.open_image(self.index + 1)

    def previous_image(self) -> None:
        self.open_image(self.index - 1)

    # ------------------------------------------------------------------
    # The crop
    # ------------------------------------------------------------------

    def current_box(self) -> Box | None:
        """The rectangle on the open image, as it would be saved: whole
        pixels, inside the image."""
        if self.pixels is None or self.canvas.box is None:
            return None
        height, width = self.pixels.shape[:2]
        return clamp_box(self.canvas.box, width, height)

    @property
    def unsaved(self) -> bool:
        """The rectangle on the open image is not its saved crop."""
        image = self.image
        box = self.current_box()
        return image is not None and box is not None and box != self.crops.box(image)

    def _save(self, box: Box) -> bool:
        """Save ``box`` as the crop of the open image. False, with a
        warning, if it could not be written."""
        image = self.image
        try:
            saved = self.crops.save(image, self.pixels, box)
        except (OSError, ValueError) as error:
            self.show_warning(f"The crop of {image} could not be saved: {error}")
            return False
        self.canvas.set_box(saved)
        self._update_item(self.index)
        return True

    def save_unsaved(self) -> bool:
        """Save the rectangle on the open image if it is not saved yet.
        False if that failed."""
        return not self.unsaved or self._save(self.current_box())

    def save_and_next(self) -> None:
        """Save the rectangle as the crop of the open image (Enter) and open
        the next image. Without a rectangle only the next image is opened."""
        image = self.image
        if image is None:
            return
        box = self.current_box()
        if box is not None and not self._save(box):
            return
        if self.index + 1 < len(self.crops.images):
            self.open_image(self.index + 1)
        else:
            self._show_status()

    def _box_changed(self, box) -> None:
        self._show_status()

    def remove_crop(self) -> None:
        """Delete the crop of the open image, and the rectangle on it."""
        image = self.image
        if image is None:
            return
        if self.crops.is_cropped(image):
            try:
                self.crops.remove(image)
            except OSError as error:
                self.show_warning(f"The crop of {image} could not be removed: {error}")
                return
        self.canvas.set_box(None)
        self._update_item(self.index)
        self._show_status()

    # ------------------------------------------------------------------
    # What the window says
    # ------------------------------------------------------------------

    def _item_text(self, image: str) -> str:
        if image in self.unreadable:
            mark = MARK_UNREADABLE
        elif self.crops.is_cropped(image):
            mark = MARK_CROPPED
        else:
            mark = MARK_NOT_CROPPED
        return f"{mark}  {image}"

    def _update_item(self, index: int) -> None:
        self.list.item(index).setText(self._item_text(self.crops.images[index]))

    def _show_status(self) -> None:
        total = len(self.crops.images)
        self.count_label.setText(f"{self.crops.nr_cropped} of {total} cropped")
        image = self.image
        if image is None:
            self.status_label.setText("")
            return
        place = f"{self.index + 1} / {total}  ·  {image}"
        saved = self.crops.box(image)
        if image in self.unreadable:
            state = "cannot be read"
        elif self.unsaved:
            _, _, w, h = self.current_box()
            state = f"{w} × {h} px, not saved yet"
        elif saved is not None:
            state = f"cropped, {saved[2]} × {saved[3]} px"
        else:
            state = "not cropped"
        self.status_label.setText(f"{place}  ·  {state}")

    def show_warning(self, message: str) -> None:
        QMessageBox.warning(self, "RAPID", message)

    def ask_save(self, image: str) -> str:
        """Ask whether to save the rectangle on ``image`` before closing:
        ANSWER_SAVE, ANSWER_DISCARD or ANSWER_CANCEL."""
        buttons = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self,
            "RAPID",
            f"The crop of {image} is not saved yet. Save it?",
            buttons.Save | buttons.Discard | buttons.Cancel,
            buttons.Save,
        )
        if answer == buttons.Save:
            return ANSWER_SAVE
        if answer == buttons.Discard:
            return ANSWER_DISCARD
        return ANSWER_CANCEL

    def closeEvent(self, event) -> None:
        """Leaving the page (or closing the window) with a rectangle that is
        not saved yet asks whether to save it; Cancel, or a save that fails,
        keeps it open."""
        if self.unsaved:
            answer = self.ask_save(self.image)
            if answer == ANSWER_CANCEL or (
                answer == ANSWER_SAVE and not self.save_unsaved()
            ):
                event.ignore()
                return
        super().closeEvent(event)
