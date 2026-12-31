"""
Unit tests for the one window of the GUI (``rapid.gui.main_window``):
pages open on top of each other, the back arrow closes the top one, a run that
follows from a page replaces it, the top bar names the page shown, and the
keys of a page work only while it is shown.

They need the GUI install (``rapid[gui]``) and are skipped without it. No
window appears: Qt draws offscreen. The pages here are plain windows; the
real ones are in the tests of the start screen, the review, the overview and
the crop tool.
"""

import os

import cv2
import numpy as np
import pytest

# Before Qt is loaded: no window on the screen, and no display needed (CI)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6", reason="needs the GUI install: rapid[gui]")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QKeySequence, QShortcut  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMainWindow  # noqa: E402

from rapid.gui import style  # noqa: E402
from rapid.gui.crop_window import ANSWER_CANCEL, ANSWER_DISCARD, CropWindow  # noqa: E402
from rapid.gui.main_window import APP_TITLE, MainWindow, main_window_of  # noqa: E402
from rapid.tools.crop_folder import CropFolder  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


class Page(QMainWindow):
    """A page with a title and the key K, which counts its presses."""

    def __init__(self, title: str):
        super().__init__()
        self.setWindowTitle(title)
        self.presses = 0
        self.closed = 0
        shortcut = QShortcut(QKeySequence("K"), self)
        shortcut.activated.connect(self._pressed)

    def _pressed(self):
        self.presses += 1

    def closeEvent(self, event):
        self.closed += 1
        super().closeEvent(event)


@pytest.fixture
def main(qapp):
    main = MainWindow(Page("Start"))
    main.show()
    assert QTest.qWaitForWindowExposed(main)
    yield main
    main.close()


def test_first_page_has_no_back_arrow_and_names_the_window(main):
    (start,) = main.pages
    assert main.page is start and start.isVisible()
    assert main.back_button.isHidden()
    assert main.title_label.text() == "Start" == main.windowTitle()
    assert main_window_of(start) is main
    assert not main.back()  # nothing before it
    assert main.pages == [start] and start.closed == 0


def test_opened_page_is_shown_on_top_and_back_closes_it(main):
    (start,) = main.pages
    review = main.open_page(Page("Review"))
    assert main.pages == [start, review]
    assert review.isVisible() and not start.isVisible()
    assert not main.back_button.isHidden()
    assert main.title_label.text() == "Review" == main.windowTitle()

    assert main.back()
    assert main.pages == [start] and start.isVisible()
    assert review.closed == 1
    assert main.back_button.isHidden()
    assert main.title_label.text() == "Start"


def test_back_arrow_is_the_back_of_the_window(main):
    main.open_page(Page("Review"))
    main.back_button.click()
    assert len(main.pages) == 1


def test_title_follows_the_page(main):
    page = main.open_page(Page("Review"))
    page.setWindowTitle("Review – round 2")
    assert main.title_label.text() == "Review – round 2" == main.windowTitle()
    page.setWindowTitle("")
    assert main.windowTitle() == APP_TITLE


def test_replaced_page_closes_with_the_pages_on_top_of_it(main):
    (start,) = main.pages
    overview = main.open_page(Page("Overview"))
    review = main.open_page(Page("Review"))
    new = Page("Overview, round 2")

    assert main.replace_page(overview, new)
    assert main.pages == [start, new] and new.isVisible()
    assert overview.closed == 1 and review.closed == 1
    assert main.title_label.text() == "Overview, round 2"
    # back goes to where the replaced page came from
    assert main.back() and main.pages == [start]


def test_page_that_is_not_open_is_not_replaced(main):
    assert not main.replace_page(Page("Gone"), Page("New"))
    assert len(main.pages) == 1


def test_keys_of_a_page_work_only_while_it_is_shown(main):
    (start,) = main.pages
    QTest.keyClick(main, Qt.Key.Key_K)
    assert start.presses == 1
    review = main.open_page(Page("Review"))
    QTest.keyClick(main, Qt.Key.Key_K)
    assert (start.presses, review.presses) == (1, 1)
    main.back()
    QTest.keyClick(main, Qt.Key.Key_K)
    assert start.presses == 2


def test_closing_the_window_closes_every_page(qapp):
    main = MainWindow(Page("Start"))
    main.open_page(Page("Review"))
    main.show()
    start, review = main.pages
    assert main.close()
    assert start.closed == 1 and review.closed == 1


def test_window_opens_with_its_last_size(qapp):
    """The size (and place) of the window is kept when it closes."""
    main = MainWindow(Page("Start"))
    main.resize(700, 500)  # smaller than the offscreen screen (800 px wide)
    main.show()
    assert QTest.qWaitForWindowExposed(main)
    main.close()

    again = MainWindow(Page("Start"))
    assert (again.width(), again.height()) == (700, 500)
    again.close()


def test_window_needs_a_main_window():
    with pytest.raises(RuntimeError, match="not a page of a MainWindow"):
        main_window_of(Page("Alone"))


# ---------------------------------------------------------------------------
# A page that refuses to close: the crop tool with an unsaved rectangle
# ---------------------------------------------------------------------------


@pytest.fixture
def crop(main, tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    cv2.imwrite(str(folder / "a.png"), np.full((300, 400, 3), 90, np.uint8))
    page = CropWindow(CropFolder(folder))
    page.asked = []
    page.answer = ANSWER_CANCEL
    page.ask_save = lambda image: page.asked.append(image) or page.answer
    main.open_page(page)
    QTest.qWait(10)
    page.canvas.set_box((10, 10, 200, 150))  # drawn, not saved
    assert page.unsaved
    return page


def test_back_from_a_page_that_refuses_keeps_it(main, crop):
    assert not main.back()
    assert crop.asked == ["a.png"]
    assert main.pages[-1] is crop and crop.isVisible()

    crop.answer = ANSWER_DISCARD
    assert main.back()
    assert len(main.pages) == 1


def test_closing_the_window_from_a_page_that_refuses_keeps_it_open(main, crop):
    assert not main.close()
    assert main.isVisible() and main.pages[-1] is crop and crop.isVisible()
    crop.answer = ANSWER_DISCARD


def test_theme_styles_the_top_bar(main):
    for name in ("QFrame#topBar", "QLabel#pageTitle", "QPushButton#back"):
        assert name in style.STYLESHEET
    assert main.back_button.objectName() == "back"
    assert main.title_label.objectName() == "pageTitle"
