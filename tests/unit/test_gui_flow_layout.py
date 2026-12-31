"""
Unit tests for the layout that wraps the review's bottom bar
(``rapid.gui.flow_layout``): one row when there is room, more rows
when not, a widget is never cut, and the first widget stays at the left while
the others go to the right end.

They need the GUI install (``rapid[gui]``) and are skipped without it. No
window appears: Qt draws offscreen.
"""

import os

import pytest

# Before Qt is loaded: no window on the screen, and no display needed (CI)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6", reason="needs the GUI install: rapid[gui]")

from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from rapid.gui.flow_layout import FlowLayout  # noqa: E402

pytestmark = pytest.mark.unit

SPACING = 10


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def bar(qapp):
    """Three widgets of 100, 60 and 80 px x 20 px, no margins."""
    bar = QWidget()
    layout = FlowLayout(bar, spacing=SPACING)
    layout.setContentsMargins(0, 0, 0, 0)
    for width in (100, 60, 80):
        widget = QWidget()
        widget.setFixedSize(width, 20)
        layout.addWidget(widget)
    yield bar, layout
    bar.close()


def _widgets(layout):
    return [layout.itemAt(k).widget() for k in range(layout.count())]


def _row_widths(layout, width):
    return [[item.widget().width() for item in row] for row in layout.rows(width)]


def test_one_row_when_there_is_room_more_when_not(bar):
    _, layout = bar
    assert _row_widths(layout, 260) == [[100, 60, 80]]
    assert _row_widths(layout, 259) == [[100, 60], [80]]
    assert _row_widths(layout, 150) == [[100], [60, 80]]
    assert _row_widths(layout, 149) == [[100], [60], [80]]
    assert layout.heightForWidth(260) == 20
    assert layout.heightForWidth(259) == 20 + SPACING + 20


def test_wide_and_narrow_sizes(bar):
    _, layout = bar
    assert layout.sizeHint().width() == 100 + 60 + 80 + 2 * SPACING
    assert layout.minimumSize().width() == 100  # the widest one


def test_first_widget_at_the_left_the_others_at_the_right_end(bar):
    widget, layout = bar
    widget.resize(400, 20)
    layout.setGeometry(widget.rect())
    first, second, third = _widgets(layout)
    assert first.x() == 0
    assert third.geometry().right() == 399
    assert second.geometry().right() == third.x() - SPACING - 1

    widget.resize(200, 50)
    layout.setGeometry(widget.rect())
    assert (first.x(), first.y()) == (0, 0)
    # the second row is at the right end too
    assert third.y() == 20 + SPACING and third.geometry().right() == 199


def test_hidden_widget_takes_no_room(bar):
    _, layout = bar
    _widgets(layout)[1].hide()
    assert _row_widths(layout, 190) == [[100, 80]]
