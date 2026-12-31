"""
Unit tests for the crop tool (``rapid.gui.crop_window``):
a drag draws and saves the crop, the arrow keys and the list move between the
images (and save the crop first), closing asks about an unsaved crop, Del
removes the crop. What a crop is and crops.csv are tested without
a window in test_crop_folder.py.

They need the GUI install (``rapid[gui]``) and are skipped without it. No
window appears: Qt draws offscreen.
"""

import os

import cv2
import numpy as np
import pytest

# Before Qt is loaded: no window on the screen, and no display needed (CI)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6", reason="needs the GUI install: rapid[gui]")

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rapid.gui import style  # noqa: E402
from rapid.gui.crop_window import (  # noqa: E402
    ANSWER_CANCEL,
    ANSWER_DISCARD,
    ANSWER_SAVE,
    GRIP_CURSORS,
    GRIP_MOVE,
    MARK_CROPPED,
    MARK_NOT_CROPPED,
    MARK_UNREADABLE,
    MAX_SHOWN,
    CropWindow,
    shown_image,
)
from rapid.tools.crop_folder import CropFolder  # noqa: E402

pytestmark = pytest.mark.unit

WIDTH, HEIGHT = 400, 300  # of the test images


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def folder(tmp_path):
    """images/a.png, images/b.png and images/z1/c.png, 400 x 300 px."""
    root = tmp_path / "images"
    (root / "z1").mkdir(parents=True)
    image = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)
    for name in ("a.png", "b.png", "z1/c.png"):
        cv2.imwrite(str(root / name), image)
    return root


def _window(qapp, folder):
    window = CropWindow(CropFolder(folder))
    window.warnings = []
    window.show_warning = window.warnings.append
    # No dialog offscreen: closing asks this instead, and discards by default
    window.asked = []
    window.answer = ANSWER_DISCARD
    window.ask_save = lambda image: window.asked.append(image) or window.answer
    window.show()
    assert QTest.qWaitForWindowExposed(window)
    return window


@pytest.fixture
def window(qapp, folder):
    window = _window(qapp, folder)
    yield window
    window.close()


def _drag(canvas, start, end):
    """A drag with the left mouse button between two points of the image
    (px of the original image)."""
    a = canvas.to_widget(*start).toPoint()
    b = canvas.to_widget(*end).toPoint()
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=a)
    QTest.mouseMove(canvas, b)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=b)


def _key(window, key):
    QTest.keyClick(window.canvas, key)


def _near(box, expected, tolerance=3):
    """Mouse positions are whole widget px: a few image px either way."""
    return all(abs(a - b) <= tolerance for a, b in zip(box, expected, strict=True))


def test_window_opens_the_first_image_and_lists_them_all(window):
    assert window.image == "a.png"
    assert [window.list.item(i).text() for i in range(3)] == [
        f"{MARK_NOT_CROPPED}  a.png",
        f"{MARK_NOT_CROPPED}  b.png",
        f"{MARK_NOT_CROPPED}  z1/c.png",
    ]
    assert window.canvas.box is None
    assert "1 / 3" in window.status_label.text()
    assert "not cropped" in window.status_label.text()
    assert window.count_label.text() == "0 of 3 cropped"
    assert "images_crops" in window.where_label.text()
    assert "Enter" in window.hint_label.text()


def test_drag_draws_a_rectangle_that_is_not_saved_yet(window, folder):
    _drag(window.canvas, (100, 50), (300, 250))
    assert _near(window.current_box(), (100, 50, 200, 200))
    assert window.unsaved
    assert not window.crops.is_cropped("a.png")
    assert not (folder.parent / "images_crops").exists()
    assert "not saved yet" in window.status_label.text()
    assert window.list.item(0).text() == f"{MARK_NOT_CROPPED}  a.png"


def test_enter_saves_the_crop_and_opens_the_next_image(window, folder):
    _drag(window.canvas, (100, 50), (300, 250))
    box = window.current_box()
    _key(window, Qt.Key.Key_Return)

    assert window.crops.box("a.png") == box
    x, y, w, h = box
    crop = cv2.imread(str(folder.parent / "images_crops" / "a.png"))
    assert crop.shape == (h, w, 3)
    assert window.list.item(0).text() == f"{MARK_CROPPED}  a.png"
    assert window.count_label.text() == "1 of 3 cropped"
    assert window.image == "b.png" and window.canvas.box is None


def test_enter_of_the_number_pad_saves_too(window):
    _drag(window.canvas, (100, 50), (300, 250))
    _key(window, Qt.Key.Key_Enter)
    assert window.crops.is_cropped("a.png") and window.image == "b.png"


def test_enter_on_the_last_image_saves_and_stays(window):
    window.open_image(2)
    _drag(window.canvas, (100, 50), (300, 250))
    _key(window, Qt.Key.Key_Return)
    assert window.crops.is_cropped("z1/c.png")
    assert window.image == "z1/c.png" and not window.unsaved
    assert "cropped, " in window.status_label.text()


def test_enter_without_a_rectangle_only_opens_the_next_image(window):
    _key(window, Qt.Key.Key_Return)
    assert window.image == "b.png"
    assert window.crops.nr_cropped == 0


def test_drag_up_and_left_gives_the_same_rectangle(window):
    _drag(window.canvas, (300, 250), (100, 50))
    assert _near(window.current_box(), (100, 50, 200, 200))


def test_drag_beyond_the_image_stops_at_its_edge(window):
    canvas = window.canvas
    a = canvas.to_widget(200, 150).toPoint()
    outside = canvas.image_rect().bottomRight().toPoint() + QPoint(50, 50)
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=a)
    QTest.mouseMove(canvas, outside)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=outside)
    x, y, w, h = window.current_box()
    assert x + w == WIDTH and y + h == HEIGHT


def test_drag_inside_the_rectangle_moves_it(window):
    _drag(window.canvas, (100, 50), (200, 150))
    _drag(window.canvas, (150, 100), (200, 140))
    assert _near(window.current_box(), (150, 90, 100, 100))


def test_moved_rectangle_stays_inside_the_image(window):
    _drag(window.canvas, (100, 50), (200, 150))
    _drag(window.canvas, (150, 100), (WIDTH, HEIGHT))
    x, y, w, h = window.current_box()
    assert (x + w, y + h) == (WIDTH, HEIGHT)
    assert _near((w, h), (100, 100))


@pytest.mark.parametrize(
    "grip, to, expected",
    [
        # An edge changes one side only
        ((200, 100), (250, 100), (100, 50, 150, 100)),
        ((100, 100), (50, 100), (50, 50, 150, 100)),
        ((150, 50), (150, 20), (100, 20, 100, 130)),
        ((150, 150), (150, 200), (100, 50, 100, 150)),
        # A corner changes two
        ((200, 150), (300, 250), (100, 50, 200, 200)),
        ((100, 50), (60, 30), (60, 30, 140, 120)),
        # Dragged past the other side: the rectangle turns over
        ((200, 100), (50, 100), (50, 50, 50, 100)),
    ],
)
def test_drag_on_an_edge_or_a_corner_resizes(window, grip, to, expected):
    _drag(window.canvas, (100, 50), (200, 150))
    _drag(window.canvas, grip, to)
    assert _near(window.current_box(), expected)


def test_grip_shows_what_a_drag_would_do(window):
    canvas = window.canvas
    assert canvas.grip_at(canvas.to_widget(150, 100)) is None  # no rectangle
    _drag(canvas, (100, 50), (200, 150))
    assert canvas.grip_at(canvas.to_widget(150, 100)) == GRIP_MOVE
    assert canvas.grip_at(canvas.to_widget(200, 100)) == "r"
    assert canvas.grip_at(canvas.to_widget(150, 50)) == "t"
    assert canvas.grip_at(canvas.to_widget(100, 150)) == "lb"
    assert canvas.grip_at(canvas.to_widget(300, 250)) is None
    assert GRIP_CURSORS["lb"] == Qt.CursorShape.SizeBDiagCursor


def test_drag_outside_the_rectangle_draws_a_new_one(window):
    _drag(window.canvas, (100, 50), (200, 150))
    _drag(window.canvas, (250, 180), (350, 280))
    assert _near(window.current_box(), (250, 180, 100, 100))


def test_click_keeps_the_rectangle(window):
    _drag(window.canvas, (100, 50), (300, 250))
    before = window.current_box()
    point = window.canvas.to_widget(20, 20).toPoint()
    QTest.mouseClick(window.canvas, Qt.MouseButton.LeftButton, pos=point)
    assert window.current_box() == before


def test_arrow_keys_move_between_the_images(window):
    _key(window, Qt.Key.Key_Right)
    assert window.image == "b.png" and window.list.currentRow() == 1
    _key(window, Qt.Key.Key_Right)
    _key(window, Qt.Key.Key_Right)  # the last one: it stays
    assert window.image == "z1/c.png"
    _key(window, Qt.Key.Key_Left)
    assert window.image == "b.png"


def test_arrow_keys_save_the_crop_first(window):
    # A rectangle is kept when another image is opened
    _drag(window.canvas, (100, 50), (300, 250))
    box = window.current_box()
    _key(window, Qt.Key.Key_Right)
    assert window.image == "b.png"
    assert window.crops.box("a.png") == box
    assert window.list.item(0).text() == f"{MARK_CROPPED}  a.png"
    _key(window, Qt.Key.Key_Left)
    assert window.current_box() == box and not window.unsaved


def test_click_on_the_list_saves_the_crop_first(window):
    _drag(window.canvas, (100, 50), (300, 250))
    box = window.current_box()
    window.list.setCurrentRow(2)
    assert window.image == "z1/c.png"
    assert window.crops.box("a.png") == box


def test_crop_that_cannot_be_saved_keeps_the_image_open(window, monkeypatch):
    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(window.crops, "save", fail)
    _drag(window.canvas, (100, 50), (300, 250))
    _key(window, Qt.Key.Key_Right)
    assert window.warnings and "disk full" in window.warnings[0]
    assert window.image == "a.png" and window.unsaved
    window.list.setCurrentRow(2)
    assert window.image == "a.png"
    assert window.list.currentRow() == 0  # the list goes back to it


def test_click_on_the_list_opens_the_image(window):
    window.list.setCurrentRow(2)
    assert window.image == "z1/c.png"
    assert "3 / 3" in window.status_label.text()


def test_saved_crop_is_shown_again_and_can_be_changed(window):
    _drag(window.canvas, (100, 50), (300, 250))
    _key(window, Qt.Key.Key_Return)
    saved = window.crops.box("a.png")
    _key(window, Qt.Key.Key_Left)
    assert window.current_box() == saved and not window.unsaved
    assert "cropped, " in window.status_label.text()

    _drag(window.canvas, (300, 150), (350, 150))  # the right edge
    assert window.unsaved and window.crops.box("a.png") == saved
    _key(window, Qt.Key.Key_Return)
    assert window.crops.box("a.png")[2] > saved[2]
    assert window.crops.nr_cropped == 1


def test_delete_removes_the_crop_and_the_rectangle(window, folder):
    _drag(window.canvas, (100, 50), (300, 250))
    _key(window, Qt.Key.Key_Return)
    _key(window, Qt.Key.Key_Left)
    _key(window, Qt.Key.Key_Delete)
    assert not window.crops.is_cropped("a.png")
    assert not (folder.parent / "images_crops" / "a.png").exists()
    assert window.canvas.box is None
    assert window.list.item(0).text() == f"{MARK_NOT_CROPPED}  a.png"
    # A rectangle that is not saved goes too
    _drag(window.canvas, (100, 50), (300, 250))
    _key(window, Qt.Key.Key_Delete)
    assert window.canvas.box is None


def test_reopened_folder_starts_at_the_first_image_without_a_crop(qapp, folder):
    crops = CropFolder(folder)
    crops.save("a.png", crops.load("a.png"), (0, 0, 50, 50))
    window = _window(qapp, folder)
    assert window.image == "b.png"
    assert window.list.item(0).text() == f"{MARK_CROPPED}  a.png"
    window.close()


def test_unreadable_image_is_marked_and_cannot_be_cropped(qapp, folder):
    (folder / "0_broken.jpg").write_bytes(b"not a jpeg")
    window = _window(qapp, folder)
    assert window.image == "0_broken.jpg"
    assert "Cannot show" in window.canvas.message
    assert window.list.item(0).text() == f"{MARK_UNREADABLE}  0_broken.jpg"
    assert "cannot be read" in window.status_label.text()
    _drag(window.canvas, (0, 0), (50, 50))
    assert window.canvas.box is None
    _key(window, Qt.Key.Key_Return)
    assert not window.crops.is_cropped("0_broken.jpg")
    assert window.image == "a.png"
    window.close()


def test_empty_folder_says_so(qapp, tmp_path):
    (tmp_path / "empty").mkdir()
    window = _window(qapp, tmp_path / "empty")
    assert window.image is None
    assert "no images" in window.canvas.message
    assert window.count_label.text() == "0 of 0 cropped"
    window.close()


def test_crop_that_cannot_be_written_is_a_warning(window, monkeypatch):
    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(window.crops, "save", fail)
    _drag(window.canvas, (100, 50), (300, 250))
    _key(window, Qt.Key.Key_Return)
    assert window.warnings and "disk full" in window.warnings[0]
    assert window.image == "a.png"  # stays: the crop is not saved


def test_closing_without_an_unsaved_crop_does_not_ask(qapp, folder):
    window = _window(qapp, folder)
    _drag(window.canvas, (100, 50), (300, 250))
    _key(window, Qt.Key.Key_Return)
    assert window.close()
    assert window.asked == []


@pytest.mark.parametrize(
    "answer, closed, saved",
    [
        (ANSWER_SAVE, True, True),
        (ANSWER_DISCARD, True, False),
        (ANSWER_CANCEL, False, False),
    ],
)
def test_closing_asks_about_an_unsaved_crop(qapp, folder, answer, closed, saved):
    window = _window(qapp, folder)
    _drag(window.canvas, (100, 50), (300, 250))
    window.answer = answer
    assert window.close() == closed
    assert window.asked == ["a.png"]
    assert window.crops.is_cropped("a.png") == saved
    if not closed:
        window.answer = ANSWER_DISCARD
        window.close()


def test_closing_keeps_the_window_if_the_save_fails(qapp, folder, monkeypatch):
    window = _window(qapp, folder)

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(window.crops, "save", fail)
    _drag(window.canvas, (100, 50), (300, 250))
    window.answer = ANSWER_SAVE
    assert not window.close()
    assert window.warnings and "disk full" in window.warnings[0]
    window.answer = ANSWER_DISCARD
    assert window.close()


def test_large_image_is_shown_smaller_but_cropped_at_full_size():
    image = np.zeros((3000, 4500, 3), np.uint8)
    shown = shown_image(image)
    assert max(shown.shape[:2]) == MAX_SHOWN
    assert shown_image(np.zeros((300, 400, 3), np.uint8)).shape == (300, 400, 3)


def test_theme_styles_the_list(qapp, window):
    assert "QListWidget#cropList" in style.STYLESHEET
    assert window.list.objectName() == "cropList"
