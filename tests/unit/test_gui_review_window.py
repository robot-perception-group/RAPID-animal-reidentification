"""
Unit tests for the review screen (``rapid.gui``):
the window shows the session and passes clicks, keys and dialogs on to it.

They need the GUI install (``rapid[gui]``) and are skipped without it. No
window appears: Qt draws offscreen. What the session itself does is tested
without a window in test_review_session.py.
"""

import csv
import math
import os
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

# Before Qt is loaded: no window on the screen, and no display needed (CI)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6", reason="needs the GUI install: rapid[gui]")

from PySide6.QtCore import (  # noqa: E402
    QEvent,  # noqa: E402
    QPoint,
    QPointF,
    QRect,
    Qt,
)
from PySide6.QtGui import QEnterEvent, QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QFrame  # noqa: E402

from rapid.gui import style  # noqa: E402
from rapid.gui.candidate_card import (  # noqa: E402
    ShareRing,
    candidate_rank,
    candidate_title,
)
from rapid.gui.distance_violin import (  # noqa: E402
    MAX_LEVELS,
    NR_BINS,
    TITLE,
    count_text,
    levels,
    violin_bins,
    violin_counts,
)
from rapid.gui.help_overlay import KEYS, help_html  # noqa: E402
from rapid.gui.match_canvas import (  # noqa: E402
    CAPTION_HEIGHT,
    IMAGE,
    QUERY,
    ZOOM_STEP,
    to_pixmap,
)
from rapid.gui.query_line import (  # noqa: E402
    MAX_ITEMS,
    STATUS_COLORS,
    THUMB_SIZES,
    line_items,
)
from rapid.gui.review_window import (  # noqa: E402
    HELP_TOP,
    ReviewWindow,
    candidate_mark,
    confidence_text,
    decision_text,
    info_text,
    m_step,
    prediction_text,
)
from rapid.modules.matches_file import KEYPOINT_FIELDS  # noqa: E402
from rapid.modules.utils import STATUS_FEW_KEYPOINTS, STATUS_IDENTIFIED  # noqa: E402
from rapid.review.decisions import (  # noqa: E402
    ACTION_ACCEPT,
    ACTION_KEEP,
    ACTION_NEW,
    ACTION_UNSURE,
    FTF_PROGRAM,
    Decision,
    read_decisions,
)
from rapid.review.match_rendering import candidate_color  # noqa: E402
from rapid.review.records import Candidate, ReviewRecord, ReviewRun  # noqa: E402
from rapid.review.session import (  # noqa: E402
    CURRENT_CANDIDATE,
    CURRENT_CORRECT,
    CURRENT_NOT_IN_DATABASE,
    CURRENT_NOT_RETRIEVED,
    IMAGE_COLOUR,
    IMAGE_ORIGINAL,
    IMAGE_PREPROCESSED,
    QUERY_ACCEPTED,
    QUERY_KEPT,
    QUERY_NEW,
    QUERY_NOT_REVIEWED,
    QUERY_OTHER,
    QUERY_UNSURE,
    CurrentId,
    ReviewSession,
)

pytestmark = pytest.mark.unit

A = Candidate(id="a", weight=0.5, images=("a1.jpg", "a2.jpg"))
B = Candidate(id="b", weight=0.3, images=("b1.jpg",))
C = Candidate(id="c", weight=0.2, images=("c1.jpg",))

MATCH_COLUMNS = ["distance", "db_id", "db_image", "db_path"] + [
    f"{side}_{name}" for side in ("query", "db") for name in KEYPOINT_FIELDS
]


def _matches(rows):
    """A matches table from [(distance, db_id, db_path)]; every keypoint is
    at (10, 10) with size 5."""
    return pd.DataFrame(
        [
            {
                "distance": distance,
                "db_id": db_id,
                "db_image": db_path,
                "db_path": db_path,
                **{f"{side}_{name}": 10 for side in ("query", "db") for name in "xy"},
                **{f"{side}_size": 5 for side in ("query", "db")},
                **{f"{side}_angle": 0 for side in ("query", "db")},
            }
            for distance, db_id, db_path in rows
        ],
        columns=MATCH_COLUMNS,
    )


# Two matches on a1.jpg, one on a2.jpg, one on b1.jpg
MATCHES = _matches(
    [(10, "a", "a1.jpg"), (40, "a", "a1.jpg"), (30, "a", "a2.jpg"), (20, "b", "b1.jpg")]
)


def _record(query_image, confidence, status=STATUS_IDENTIFIED, matches=MATCHES):
    return ReviewRecord(
        query_image=query_image,
        query_path=f"night/{query_image}",
        status=status,
        query_id="unknown",
        confidence=confidence,
        candidates=(A, B, C) if status == STATUS_IDENTIFIED else (),
        copy_of="",
        matches=matches,
    )


def _run(run_dir, records, has_matches=True):
    return ReviewRun(
        run_dir=run_dir,
        program="RAPID",
        query_folder=run_dir / "query",
        db_folder=run_dir / "db",
        has_matches=has_matches,
        records=tuple(records),
    )


def _load_image(path):
    """Stands in for ``load_color``: a grey 40 x 60 image in BGR."""
    return np.full((40, 60, 3), 128, dtype=np.uint8)


def _load_preprocessed(path):
    """Stands in for ``preproc``: a darker grey 40 x 60 image."""
    return np.full((40, 60), 90, dtype=np.uint8)


def _load_original(path):
    """Stands in for ``load_img``: a grey image 4 times the colour one."""
    return np.full((160, 240, 3), 128, dtype=np.uint8)


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def run(tmp_path):
    """The queue is q1 (0.1), q2 (0.4), q3 (0.8); one query is skipped."""
    run_dir = tmp_path / "runs" / "2026-12-08_10-00-00"
    run_dir.mkdir(parents=True)
    return _run(
        run_dir,
        [
            _record("q3.jpg", 0.8),
            _record("q1.jpg", 0.1),
            _record("few.jpg", math.nan, status=STATUS_FEW_KEYPOINTS),
            _record("q2.jpg", 0.4),
        ],
    )


def _window(qapp, run, **kwargs):
    session = ReviewSession(
        run,
        load_image=_load_image,
        load_preprocessed=_load_preprocessed,
        load_original=_load_original,
        **kwargs,
    )
    window = ReviewWindow(session)
    window.show()
    assert QTest.qWaitForWindowExposed(window)
    window.load_thumbs()
    return window


@pytest.fixture
def window(qapp, run):
    window = _window(qapp, run, m=2)
    yield window
    window.close()


def _titles(window):
    """(place, ID) on the card of every candidate on the screen."""
    return [(card.rank.text(), card.id_label.text()) for card in window.shown_cards]


def _counts(card):
    return [thumb.count_text for thumb in card.shown_thumbs]


def _selected(window):
    """(candidate, image) of every small image with the selection border."""
    return [
        (k, thumb.index)
        for k, card in enumerate(window.shown_cards)
        for thumb in card.shown_thumbs
        if thumb.selected
    ]


def _click(widget):
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton)


def _with_q(window, key):
    """``key`` while Q is held."""
    QTest.keyPress(window, Qt.Key.Key_Q)
    QTest.keyClick(window, key)
    QTest.keyRelease(window, Qt.Key.Key_Q)


# ---------------------------------------------------------------------------
# What the window shows
# ---------------------------------------------------------------------------


def _open_text(window):
    """The three lines under the open query on the query line: its name, its
    place and its decision."""
    line = window.query_line
    return line.open_name, line.open_detail, line.open_decision


def test_window_shows_the_first_query_of_the_queue(window):
    assert _open_text(window) == ("q1.jpg", "1 of 3", "not reviewed")
    assert window.info_label.accessibleName() == "Prediction: a  ·  10% confidence"
    assert window.canvas.view is not None
    assert str(window.session.run.run_dir) in window.windowTitle()


def test_match_view_has_the_query_and_the_predictions_best_image(window):
    assert window.canvas.view.db_rect is not None
    assert window.canvas.caption_text(QUERY) == "Query  ·  current ID: unknown"
    assert window.canvas.caption_text(IMAGE) == (
        "Prediction: a  ·  image 1 of 2  ·  a1.jpg"
    )
    assert _selected(window) == [(0, 0)]


def test_every_shown_candidate_has_a_card_with_its_place_and_id(window):
    assert _titles(window) == [
        ("PREDICTION", "a"),
        ("2ND CANDIDATE", "b"),
        ("3RD CANDIDATE", "c"),
    ]
    # Only the card of the prediction has the colour of the header
    assert [card.property("state") for card in window.shown_cards] == [
        "prediction",
        "other",
        "other",
    ]
    assert window.cards[0].accept.text() == "Accept ID"
    assert window.cards[0].remove_button.text() == "Remove ID"


def test_candidate_titles():
    assert candidate_title(0, "z1") == "Prediction: z1"
    assert [candidate_title(k, "x").split()[0] for k in (1, 2, 3, 4, 10, 20)] == [
        "2nd",
        "3rd",
        "4th",
        "5th",
        "11th",
        "21st",
    ]
    assert [candidate_rank(k) for k in (0, 1, 2)] == [
        "PREDICTION",
        "2ND CANDIDATE",
        "3RD CANDIDATE",
    ]


def test_the_pair_and_its_captions_are_in_the_middle_of_the_canvas(window):
    canvas = window.canvas
    frame = canvas.image_rect()
    # left to right, and top to bottom together with the line of captions
    assert abs(frame.center().x() - canvas.rect().center().x()) <= 1
    above = frame.top() - CAPTION_HEIGHT
    below = canvas.height() - frame.bottom() - 1
    assert above > 0 and abs(above - below) <= 1

    # each caption is right above its image, centred on it, and at least as
    # wide as it
    scale = canvas.fit_scale
    for caption, rect in (
        (window.query_caption, canvas.view.query_rect),
        (window.image_caption, canvas.view.db_rect),
    ):
        assert not caption.isHidden()
        assert caption.geometry().bottom() + 1 == frame.top()
        middle = frame.x() + round(rect.x * scale) + round(rect.width * scale) / 2
        assert abs(caption.x() + caption.width() / 2 - middle) <= 1
        assert caption.width() >= round(rect.width * scale) - 1


def test_another_candidates_card_has_its_own_colour(window):
    _click(window.cards[1].thumbs[0])

    assert window.canvas.caption_text(IMAGE).startswith("2nd candidate: b")
    # its whole card has that colour; the prediction keeps its own
    assert [card.property("state") for card in window.shown_cards] == [
        "prediction",
        "current",
        "other",
    ]
    # the texts on the card follow, so they stay readable on the colour
    second = window.cards[1]
    for widget in (second.heading, second.id_label, second.images_info):
        assert widget.property("state") == "current"

    _click(window.cards[0].thumbs[1])  # another image of the prediction
    assert second.property("state") == second.images_info.property("state") == "other"


def test_prediction_text_has_the_id_and_the_confidence_in_percent():
    assert prediction_text(_record("q.jpg", 0.456)) == (
        "Prediction: a  ·  46% confidence"
    )
    assert prediction_text(_record("q.jpg", math.nan)) == (
        "Prediction: a  ·  no confidence"
    )


def test_a_card_has_every_image_of_its_candidate_with_its_top_matches(window):
    first, second, third = window.shown_cards
    # The top 2 of the query are the 10 on a1.jpg and the 20 on b1.jpg
    assert _counts(first) == ["1", "0"]
    assert _counts(second) == ["1"]
    assert _counts(third) == ["0"]
    # The query got votes from four database images: a1, a2, b1 and c1
    assert first.images_info.text() == "2 of 4 retrieved images"
    assert second.images_info.text() == "1 of 4 retrieved images"
    assert first.matches_info.text() == "1 of top 2 matches"
    assert third.matches_info.text() == "0 of top 2 matches"
    assert "a1.jpg" in first.thumbs[0].toolTip()
    assert "1 of top 2 matches, 2 of all" in first.thumbs[0].toolTip()


def test_a_card_has_a_ring_for_its_share_of_the_images_and_of_the_matches(window):
    first, second, third = window.shown_cards
    # Voted images: two of a, one of b, one of c
    assert first.images_ring.shares == [2, 1, 1]
    assert [card.images_ring.own for card in window.shown_cards] == [0, 1, 2]
    assert [card.images_ring.percent for card in window.shown_cards] == [50, 25, 25]
    # The top 2 matches: one on a1.jpg, one on b1.jpg
    assert first.matches_ring.shares == [1, 1, 0]
    assert first.matches_ring.total == 2
    assert [card.matches_ring.percent for card in window.shown_cards] == [50, 50, 0]
    # dark on the coloured card of the prediction, light on the others
    assert first.images_ring.on_light and not second.images_ring.on_light

    window.m_slider.setValue(4)
    assert [card.matches_ring.percent for card in window.shown_cards] == [75, 25, 0]
    _click(second.thumbs[0])  # its card gets the colour of the current one
    assert second.matches_ring.on_light


def test_share_ring_draws_any_shares(qapp):
    ring = ShareRing()
    for shares, own, total in (([], 0, 0), ([3], 0, 3), ([0, 5, 1], 1, 10)):
        ring.show_shares(shares, own, total, on_light=False)
        assert not ring.grab().isNull()
    assert ring.percent == 50
    ring.show_shares([1, 2], 5, 3, on_light=True)  # a candidate it has not
    assert ring.percent == 0


def test_small_images_are_loaded_after_the_window_is_drawn(qapp, run):
    session = ReviewSession(run, load_image=_load_image)
    window = ReviewWindow(session)
    thumbs = [t for card in window.shown_cards for t in card.shown_thumbs]
    assert len(thumbs) == 4
    assert not any(thumb.has_image for thumb in thumbs)

    window.load_thumbs()

    assert all(thumb.has_image and not thumb.missing for thumb in thumbs)
    window.close()


def test_small_image_that_cannot_be_loaded_is_marked(qapp, tmp_path):
    def load(path):
        if path.endswith("b1.jpg"):
            raise FileNotFoundError(f"Image file not found at {path}")
        return _load_image(path)

    session = ReviewSession(_run(tmp_path, [_record("q.jpg", 0.5)]), load_image=load)
    window = ReviewWindow(session)
    window.load_thumbs()

    first, second, _ = window.shown_cards
    assert first.thumbs[0].has_image and not first.thumbs[0].missing
    assert second.thumbs[0].missing and not second.thumbs[0].has_image
    assert window.canvas.view is not None  # the selected pair is there

    _click(second.thumbs[0])
    assert "Image file not found" in window.canvas.message
    window.close()


def test_to_pixmap_takes_grayscale_and_colour_images():
    assert to_pixmap(np.zeros((4, 6), dtype=np.uint8)).width() == 6
    pixmap = to_pixmap(np.full((4, 6, 3), (255, 0, 0), dtype=np.uint8))  # BGR blue
    color = pixmap.toImage().pixelColor(0, 0)
    assert (color.red(), color.green(), color.blue()) == (0, 0, 255)


def test_totals_count_the_decided_and_the_queries_left_out(window):
    text = window.totals_label.text()
    assert "0 of 3 queries decided" in text
    assert f"not in the review: 1 {STATUS_FEW_KEYPOINTS}" in text
    assert "matches file" not in text


def test_decision_and_confidence_texts():
    def decision(action, chosen_id=""):
        return Decision("q.jpg", "a", action, chosen_id, "t")

    assert decision_text(None) == "not reviewed"
    # An accepted ID says whether it was the run's prediction (a)
    assert decision_text(decision(ACTION_ACCEPT, "a")) == "accepted a (the prediction)"
    assert (
        decision_text(decision(ACTION_ACCEPT, "b"))
        == "accepted b (not the prediction a)"
    )
    assert decision_text(decision(ACTION_ACCEPT, "b"), ftf=True) == "relabelled to b"
    assert decision_text(decision(ACTION_NEW, "zed")) == "new individual zed"
    assert decision_text(decision(ACTION_UNSURE)) == "unsure"
    assert decision_text(decision(ACTION_KEEP, "e")) == "label e kept (not retrieved)"
    assert decision_text(decision(ACTION_KEEP, "e"), ftf=True) == "label e correct"
    assert confidence_text(math.nan) == "none"
    assert confidence_text(0.456) == "0.46"


def test_theme_can_be_applied_to_the_application(qapp, window):
    before = (qapp.style().objectName(), qapp.palette(), qapp.styleSheet())
    try:
        style.apply_theme(qapp)
        assert qapp.styleSheet() == style.STYLESHEET
        assert qapp.palette().window().color().name() == style.WINDOW
        style.set_state(window.cards[0], "state", "current")
        assert window.cards[0].property("state") == "current"
    finally:
        qapp.setStyle(before[0])
        qapp.setPalette(before[1])
        qapp.setStyleSheet(before[2])


# ---------------------------------------------------------------------------
# Selecting, the lines, M, the number of candidates, moving
# ---------------------------------------------------------------------------


def test_click_on_a_small_image_compares_it_with_the_query(window):
    before = window.canvas.view.image.copy()

    _click(window.cards[0].thumbs[1])

    assert window.session.selected_image == "a2.jpg"
    assert _selected(window) == [(0, 1)]
    assert "image 2 of 2  ·  a2.jpg" in window.canvas.caption_text(IMAGE)
    assert not np.array_equal(window.canvas.view.image, before)

    _click(window.cards[1].thumbs[0])
    assert window.session.selected_image == "b1.jpg"
    assert _selected(window) == [(1, 0)]
    assert window.canvas.caption_text(IMAGE).startswith("2nd candidate: b")


def test_click_on_a_card_selects_its_candidate_with_its_last_image(window):
    _click(window.cards[0].thumbs[1])
    _click(window.cards[2].id_label)
    assert _selected(window) == [(2, 0)]

    _click(window.cards[0].images_info)
    assert _selected(window) == [(0, 1)]


def test_remove_button_marks_a_candidate_removed(window):
    assert window.restore_button.isHidden()
    assert all(card.removed_mark.isHidden() for card in window.cards)

    window.cards[0].remove_button.click()

    # the card stays, faded, with the REMOVED mark over it
    assert len(window.shown_cards) == 3
    first = window.cards[0]
    assert first.is_removed and first.dimmed
    assert not first.removed_mark.isHidden()
    assert first.geometry().contains(first.removed_mark.geometry().center())
    assert not first.accept.isEnabled() and not first.remove_button.isEnabled()
    assert not any(card.is_removed or card.dimmed for card in window.cards[1:3])
    # the best candidate left is compared with the query
    assert window.canvas.caption_text(IMAGE).startswith("2nd candidate: b")
    assert window.restore_button.text() == "Restore 1"
    assert not window.restore_button.isHidden()
    QTest.keyClick(window, Qt.Key.Key_Escape)
    assert _selected(window) == [(1, 0)]
    assert window.session.selected_image == "b1.jpg"
    # a click on the removed card or its images changes nothing
    _click(first.thumbs[1])
    _click(first.id_label)
    assert window.session.selected_image == "b1.jpg"

    window.restore_button.click()
    assert not first.is_removed and not first.dimmed
    assert first.removed_mark.isHidden()
    assert window.restore_button.isHidden()


def test_up_and_down_skip_a_removed_candidate(window):
    window.cards[1].remove_button.click()
    QTest.keyClick(window, Qt.Key.Key_Down)
    assert _selected(window) == [(2, 0)]
    QTest.keyClick(window, Qt.Key.Key_Up)
    assert _selected(window) == [(0, 0)]


def test_removed_mark_hides_with_its_card(window):
    window.cards[2].remove_button.click()
    assert not window.cards[2].removed_mark.isHidden()
    window.nr_candidates_box.setValue(2)
    assert window.cards[2].isHidden() and window.cards[2].removed_mark.isHidden()


def test_with_every_candidate_removed_the_query_stands_alone(window):
    for card in window.cards[:3]:
        card.remove_button.click()

    assert all(card.is_removed for card in window.shown_cards)
    assert window.canvas.view.db_rect is None
    assert window.canvas.caption_text(QUERY) == (
        "Query  ·  current ID: unknown  ·  every candidate is removed"
    )
    assert window.image_caption.isHidden()
    QTest.keyClick(window, Qt.Key.Key_Escape)  # nothing to go back to
    QTest.keyClick(window, Qt.Key.Key_U)  # the other actions still work
    assert read_decisions(window.session.run)["q1.jpg"].action == ACTION_UNSURE


def test_removed_candidates_are_back_on_another_query(window):
    window.cards[1].remove_button.click()
    _with_q(window, Qt.Key.Key_Down)
    assert len(window.shown_cards) == 3
    assert window.restore_button.isHidden()


def test_escape_goes_back_to_the_predictions_best_image(window):
    _click(window.cards[0].thumbs[1])
    _click(window.cards[1].thumbs[0])
    QTest.keyClick(window, Qt.Key.Key_Escape)
    assert _selected(window) == [(0, 0)]


def test_left_and_right_go_through_the_images_of_the_selected_candidate(window):
    QTest.keyClick(window, Qt.Key.Key_Right)
    assert _selected(window) == [(0, 1)]
    QTest.keyClick(window, Qt.Key.Key_Left)
    assert _selected(window) == [(0, 0)]

    _click(window.cards[1].thumbs[0])  # b has one image: it stays
    QTest.keyClick(window, Qt.Key.Key_Right)
    assert _selected(window) == [(1, 0)]


def test_up_and_down_go_through_the_candidates(window):
    QTest.keyClick(window, Qt.Key.Key_Right)  # a2.jpg
    QTest.keyClick(window, Qt.Key.Key_Down)
    assert _selected(window) == [(1, 0)]
    assert window.canvas.caption_text(IMAGE).startswith("2nd candidate: b")
    QTest.keyClick(window, Qt.Key.Key_Down)
    QTest.keyClick(window, Qt.Key.Key_Down)  # c is the last one: it stays
    assert _selected(window) == [(2, 0)]
    QTest.keyClick(window, Qt.Key.Key_Up)
    QTest.keyClick(window, Qt.Key.Key_Up)
    assert _selected(window) == [(0, 1)]  # a with the image compared last
    assert window.session.record.query_image == "q1.jpg"


def test_q_released_gives_up_and_down_back_to_the_candidates(window):
    _with_q(window, Qt.Key.Key_Down)
    assert window.session.record.query_image == "q2.jpg"
    assert not window.q_held
    QTest.keyClick(window, Qt.Key.Key_Down)
    assert window.session.record.query_image == "q2.jpg"
    assert _selected(window) == [(1, 0)]


def test_tab_opens_the_next_query_without_a_decision(window):
    _with_q(window, Qt.Key.Key_Down)
    QTest.keyClick(window, Qt.Key.Key_U)  # q2: unsure, q3 opens
    _with_q(window, Qt.Key.Key_Up)
    _with_q(window, Qt.Key.Key_Up)  # back on q1, no decision

    QTest.keyClick(window, Qt.Key.Key_Tab)
    assert window.session.record.query_image == "q3.jpg"
    QTest.keyClick(window, Qt.Key.Key_Tab)
    assert window.session.record.query_image == "q1.jpg"


def test_tab_says_so_when_no_other_query_is_undecided(window):
    QTest.keyClick(window, Qt.Key.Key_U)
    QTest.keyClick(window, Qt.Key.Key_U)  # q3 is the only one left
    QTest.keyClick(window, Qt.Key.Key_Tab)
    assert window.session.record.query_image == "q3.jpg"
    assert "Every other query" in window.statusBar().currentMessage()


def test_delete_removes_the_selected_candidate_and_r_restores(window):
    QTest.keyClick(window, Qt.Key.Key_Down)
    QTest.keyClick(window, Qt.Key.Key_Delete)
    assert window.session.removed == {1}
    assert window.session.selected == 0
    QTest.keyClick(window, Qt.Key.Key_R)
    assert window.session.removed == set()


def test_c_p_and_o_choose_the_images(window):
    QTest.keyClick(window, Qt.Key.Key_P)
    assert window.session.image_mode == IMAGE_PREPROCESSED
    assert window.images_box.currentData() == IMAGE_PREPROCESSED
    QTest.keyClick(window, Qt.Key.Key_O)
    assert window.images_box.currentData() == IMAGE_ORIGINAL
    QTest.keyClick(window, Qt.Key.Key_C)
    assert window.session.image_mode == IMAGE_COLOUR


def test_brackets_change_m_and_move_the_slider(window):
    QTest.keyClick(window, Qt.Key.Key_BracketRight)
    assert window.session.m == 4  # the query has four matches
    assert window.m_slider.value() == window.m_box.value() == 4
    QTest.keyClick(window, Qt.Key.Key_BracketLeft)
    assert window.session.m == 1


def test_m_step_goes_to_the_next_multiple_of_ten_within_the_matches():
    assert m_step(1, 1, 150) == 10
    assert m_step(10, 1, 150) == 20
    assert m_step(147, 1, 150) == 150
    assert m_step(150, -1, 150) == 140
    assert m_step(15, -1, 150) == 10
    assert m_step(10, -1, 150) == 1
    assert m_step(1, -1, 150) == 1
    assert m_step(2, 1, 4) == 4


@pytest.fixture
def unmatched_window(qapp, run):
    """The bundle has three more images of a and none more of b and c."""
    run = replace(
        run,
        id_images={
            "a": ("a1.jpg", "a2.jpg", "x.jpg", "y.jpg", "z.jpg"),
            "b": ("b1.jpg",),
        },
    )
    window = _window(qapp, run, m=2)
    yield window
    window.close()


def test_card_offers_the_unmatched_images_of_its_id(unmatched_window):
    """Only on a card whose ID has more images."""
    first, second = unmatched_window.cards[:2]
    assert first.more_button.text() == "+3 unmatched database images"
    assert not first.more_button.isHidden()
    assert second.more_button.isHidden()
    # collapsed: the voted images only, and the unmatched ones not loaded
    assert len(first.shown_thumbs) == 2 and not first.expanded
    assert "x.jpg" not in unmatched_window._thumbs


def test_click_on_the_unmatched_line_shows_them_and_compares_the_first(
    unmatched_window,
):
    window = unmatched_window
    first = window.cards[0]
    _click(first.more_button)
    window.load_thumbs()

    assert first.expanded
    assert first.more_button.text() == "−3 unmatched database images"
    assert [t.index for t in first.shown_thumbs] == [0, 1, 2, 3, 4]
    assert all(t.unmatched and t.has_image for t in first.unmatched_thumbs)
    assert _selected(window) == [(0, 2)]
    assert window.session.selected_image == "x.jpg"
    assert "unmatched image 1 of 3  ·  x.jpg" in window.canvas.caption_text(IMAGE)

    _click(first.unmatched_thumbs[2])
    assert window.session.selected_image == "z.jpg"

    _click(first.more_button)  # hides them again
    assert not first.expanded
    assert _selected(window) == [(0, 0)]


def test_right_past_the_last_voted_image_shows_the_unmatched_ones(unmatched_window):
    window = unmatched_window
    first = window.cards[0]
    QTest.keyClick(window, Qt.Key.Key_Right)
    assert not first.expanded
    QTest.keyClick(window, Qt.Key.Key_Right)
    assert first.expanded and _selected(window) == [(0, 2)]
    QTest.keyClick(window, Qt.Key.Key_Left)  # back to a voted image
    assert not first.expanded and _selected(window) == [(0, 1)]
    QTest.keyClick(window, Qt.Key.Key_Left)
    QTest.keyClick(window, Qt.Key.Key_Left)  # round to the last unmatched one
    assert first.expanded and window.session.selected_image == "z.jpg"
    QTest.keyClick(window, Qt.Key.Key_Escape)
    assert not first.expanded and _selected(window) == [(0, 0)]


def test_e_shows_and_hides_the_unmatched_images(unmatched_window):
    window = unmatched_window
    QTest.keyClick(window, Qt.Key.Key_E)
    assert window.cards[0].expanded
    assert window.session.selected_image == "x.jpg"
    QTest.keyClick(window, Qt.Key.Key_E)
    assert not window.cards[0].expanded
    QTest.keyClick(window, Qt.Key.Key_Down)
    QTest.keyClick(window, Qt.Key.Key_E)  # b has none: nothing happens
    assert window.session.selected_image == "b1.jpg"


def test_unmatched_images_hide_when_another_candidate_is_compared(unmatched_window):
    window = unmatched_window
    _click(window.cards[0].more_button)
    _click(window.cards[1].thumbs[0])
    assert not window.cards[0].expanded


def test_lines_switch_and_key_redraw_the_pair_without_lines(window):
    assert window.matches_switch.isChecked()
    with_lines = window.canvas.view.lines
    assert len(with_lines) > 0

    QTest.keyClick(window, Qt.Key.Key_M)

    assert not window.matches_switch.isChecked() and not window.session.lines
    assert window.canvas.view.lines is None

    window.matches_switch.setChecked(True)
    assert window.session.lines
    assert np.array_equal(window.canvas.view.lines.db_points, with_lines.db_points)


def test_keypoints_switch_and_key_redraw_the_pair_without_marks(window):
    assert window.keypoints_switch.isChecked()
    with_marks = window.canvas.view.image.copy()

    QTest.keyClick(window, Qt.Key.Key_K)

    assert not window.keypoints_switch.isChecked() and not window.session.keypoints
    assert not np.array_equal(window.canvas.view.image, with_marks)

    _click(window.keypoints_switch)  # a click on the switch toggles it too
    assert window.session.keypoints
    assert np.array_equal(window.canvas.view.image, with_marks)


def test_without_keypoints_and_matches_the_pair_is_plain(window):
    window.keypoints_switch.setChecked(False)
    window.matches_switch.setChecked(False)
    view = window.canvas.view
    for rect in (view.query_rect, view.db_rect):
        crop = view.image[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width]
        assert (crop == 128).all()


def test_violin_of_the_distances_is_drawn_with_the_matches_only(window):
    violin = window.violin
    assert not violin.isHidden() and violin.active
    distance, limit = window.session.distances()
    assert violin.distance.tolist() == distance.tolist() and violin.limit == limit

    QTest.keyClick(window, Qt.Key.Key_M)
    # it keeps its place, empty
    assert not violin.isHidden() and not violin.active
    QTest.keyClick(window, Qt.Key.Key_M)
    assert violin.active


def test_pair_does_not_move_when_the_matches_are_switched(window):
    window.resize(1200, 800)
    window.show()
    QApplication.processEvents()
    before = (window.canvas.geometry(), window.canvas.image_rect())
    QTest.keyClick(window, Qt.Key.Key_M)
    QApplication.processEvents()
    assert (window.canvas.geometry(), window.canvas.image_rect()) == before
    window.hide()


def test_violin_has_a_title_and_levels_in_keypoints():
    assert TITLE == "Keypoint distance"
    assert count_text(1.2) == "1 keypoint"
    assert count_text(11.6) == "12 keypoints"


def test_violin_bins_count_the_distances():
    counts, centers = violin_bins([10] * 6 + [90] * 2, 10, 90)
    assert len(counts) == len(centers) == NR_BINS
    assert counts[0] == 6 and counts[-1] == 2 and counts.sum() == 8
    assert violin_bins([3, 3], 3, 3)[0].tolist() == [2]


def test_violin_counts_are_the_bin_counts_at_their_centres():
    distance = [10] * 6 + [90] * 2
    counts = violin_counts(distance, 10, 90, 81)
    assert counts[0] == 6 and counts[80] == 2 and counts[40] == 0
    assert violin_counts([3, 3], 3, 3, 4).tolist() == [2] * 4
    assert violin_counts([], 0, 1, 3).tolist() == [0] * 3


def test_levels_are_the_widest_and_the_narrowest_bins_and_spread_ones():
    counts = np.array([5.0] * 20)
    counts[2], counts[18] = 9, 1
    rows = np.arange(20) * 10  # 10 rows between two bin centres
    chosen = levels(counts, rows, min_gap=30)
    assert (20, 9.0) in chosen and (180, 1.0) in chosen
    assert [row for row, _ in chosen] == sorted(row for row, _ in chosen)
    assert len(chosen) <= MAX_LEVELS
    assert all(b[0] - a[0] >= 30 for a, b in zip(chosen, chosen[1:], strict=False))
    # bins too close to the ones before are left out
    assert len(levels(counts, rows, min_gap=170)) == 1


def test_every_card_has_the_colour_of_its_candidate(window):
    for k, card in enumerate(window.shown_cards):
        assert card.color == candidate_color(k)
        assert candidate_color(k) in card.swatch.styleSheet()


def test_switches_have_room_for_their_text(window):
    for switch in (window.keypoints_switch, window.matches_switch):
        assert switch.width() >= switch.sizeHint().width()


def test_images_box_starts_on_colour_and_shows_the_chosen_images(window):
    box = window.images_box
    assert box.currentData() == window.session.image_mode == IMAGE_COLOUR
    assert [box.itemText(k) for k in range(box.count())] == [
        "Colour",
        "Preprocessed",
        "Original",
    ]
    colour_rect = window.canvas.view.query_rect

    box.setCurrentIndex(box.findData(IMAGE_PREPROCESSED))
    assert window.session.image_mode == IMAGE_PREPROCESSED
    view = window.canvas.view
    query = view.image[: view.query_rect.height, : view.query_rect.width]
    assert (query[query != 128] == 90).any()  # the grey of the preprocessed image
    assert view.query_rect == colour_rect

    box.setCurrentIndex(box.findData(IMAGE_ORIGINAL))
    assert window.session.image_mode == IMAGE_ORIGINAL
    view = window.canvas.view
    assert view.query_rect.height == view.db_rect.height == 160
    assert window.matches_switch.isChecked()  # the switches stay


def test_set_image_mode_moves_the_box(window):
    window.set_image_mode(IMAGE_ORIGINAL)
    assert window.images_box.currentData() == IMAGE_ORIGINAL
    assert window.session.image_mode == IMAGE_ORIGINAL


def test_image_mode_stays_on_another_query(window):
    window.set_image_mode(IMAGE_PREPROCESSED)
    _with_q(window, Qt.Key.Key_Down)
    assert window.session.image_mode == IMAGE_PREPROCESSED
    assert window.images_box.currentData() == IMAGE_PREPROCESSED


def test_images_box_does_not_take_the_keys_of_the_review(window):
    assert window.images_box.focusPolicy() == Qt.FocusPolicy.NoFocus


# ---------------------------------------------------------------------------
# Zoom: the query and the database image each on their own
# ---------------------------------------------------------------------------


def _wheel(canvas, notches, at):
    event = QWheelEvent(
        QPointF(at),
        QPointF(canvas.mapToGlobal(at)),
        QPoint(0, 0),
        QPoint(0, 120 * notches),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(canvas, event)


def _image_point(canvas, pane, at):
    """The point of a pane's image under ``at`` (widget px), in view px."""
    frame = canvas.pane_rect(pane)
    scale = canvas.pane_scale(pane)
    return ((at.x() - frame.x()) / scale, (at.y() - frame.y()) / scale)


def _zoom_beyond_its_pane(canvas, pane):
    """Zoom a pane's image in until it is larger than its pane both ways."""
    area = canvas.pane_area(pane)
    for _ in range(20):
        frame = canvas.pane_rect(pane)
        if frame.width() > area.width() and frame.height() > area.height():
            return
        _wheel(canvas, 1, area.center())
    raise AssertionError("the image did not grow beyond its pane")


def test_canvas_is_split_between_the_two_images_in_the_middle_of_the_gap(window):
    canvas = window.canvas
    assert canvas.panes() == (QUERY, IMAGE)
    query, image = canvas.pane_area(QUERY), canvas.pane_area(IMAGE)
    assert query.left() == 0 and image.right() == canvas.width() - 1
    assert query.right() + 1 == image.left()
    assert query.top() == image.top() == CAPTION_HEIGHT
    # each image fits in its own pane, where it is in the fitting pair
    assert canvas.pane_rect(QUERY).right() < image.left()
    assert canvas.pane_rect(IMAGE).left() > query.right()
    assert canvas.image_rect().contains(canvas.pane_rect(QUERY))
    assert canvas.image_rect().contains(canvas.pane_rect(IMAGE))


def test_query_alone_has_the_whole_canvas(window):
    for k in range(len(window.cards)):
        _click(window.cards[k].remove_button)
    canvas = window.canvas
    assert canvas.panes() == (QUERY,)
    assert canvas.pane_area(QUERY) == QRect(
        0, CAPTION_HEIGHT, canvas.width(), canvas.height() - CAPTION_HEIGHT
    )


@pytest.mark.parametrize("pane", [QUERY, IMAGE])
def test_wheel_zooms_only_the_image_under_the_pointer(window, pane):
    canvas = window.canvas
    other = IMAGE if pane == QUERY else QUERY
    other_before = canvas.pane_rect(other)
    fit = canvas.pane_scale(pane)

    _wheel(canvas, 2, canvas.pane_rect(pane).center())

    assert canvas.zoom(pane) == pytest.approx(ZOOM_STEP**2)
    assert canvas.pane_scale(pane) == pytest.approx(fit * ZOOM_STEP**2)
    assert canvas.zoom(other) == 1.0
    assert canvas.pane_rect(other) == other_before


@pytest.mark.parametrize("pane", [QUERY, IMAGE])
def test_zoomed_image_zooms_around_the_pointer(window, pane):
    canvas = window.canvas
    _zoom_beyond_its_pane(canvas, pane)
    zoom = canvas.zoom(pane)
    at = canvas.pane_area(pane).center() + QPoint(-20, 20)
    before = _image_point(canvas, pane, at)

    _wheel(canvas, 1, at)

    assert canvas.zoom(pane) == pytest.approx(zoom * ZOOM_STEP)
    assert _image_point(canvas, pane, at) == pytest.approx(before, abs=1.0)


def test_zoomed_image_smaller_than_its_pane_stays_inside_it(window):
    canvas = window.canvas
    # the query fits right against the middle of the gap: zoomed in a
    # little, it is pushed back into its pane
    _wheel(canvas, 1, canvas.pane_rect(QUERY).center())
    assert canvas.pane_rect(QUERY).width() < canvas.pane_area(QUERY).width()
    assert canvas.pane_area(QUERY).contains(canvas.pane_rect(QUERY))


def test_wheel_does_not_zoom_out_beyond_the_fitting_view(window):
    canvas = window.canvas
    frames = [canvas.pane_rect(pane) for pane in (QUERY, IMAGE)]
    _wheel(canvas, 2, canvas.pane_rect(QUERY).center())
    _wheel(canvas, -5, canvas.pane_rect(QUERY).center())
    assert canvas.zoom(QUERY) == 1.0
    assert [canvas.pane_rect(pane) for pane in (QUERY, IMAGE)] == frames


def test_zoom_ends_at_the_largest_pixel_scale(window):
    canvas = window.canvas
    _wheel(canvas, 100, canvas.pane_rect(IMAGE).center())
    assert canvas.zoom(IMAGE) == pytest.approx(canvas.max_zoom)


def test_zoomed_image_covers_its_pane_and_moves_by_dragging(window):
    canvas = window.canvas
    _zoom_beyond_its_pane(canvas, IMAGE)
    query = canvas.pane_rect(QUERY)
    frame, area = canvas.pane_rect(IMAGE), canvas.pane_area(IMAGE)
    # no empty edge
    assert frame.left() <= area.left() and frame.right() >= area.right()
    assert frame.top() <= area.top() and frame.bottom() >= area.bottom()

    start = area.center()
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(canvas, start + QPoint(30, 10))
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=start + QPoint(30, 10))
    moved = canvas.pane_rect(IMAGE)
    assert (moved.x() - frame.x(), moved.y() - frame.y()) == (30, 10)
    assert canvas.pane_rect(QUERY) == query  # the query does not move

    # it is not dragged off its edge
    canvas.move_by(IMAGE, 10_000, 10_000)
    assert canvas.pane_rect(IMAGE).topLeft() == area.topLeft()


def test_fitting_image_is_not_dragged(window):
    canvas = window.canvas
    frame = canvas.pane_rect(QUERY)
    canvas.move_by(QUERY, 30, 10)
    assert canvas.pane_rect(QUERY) == frame


def test_double_click_fits_only_the_image_under_the_pointer(window):
    canvas = window.canvas
    frame = canvas.pane_rect(QUERY)
    _wheel(canvas, 3, frame.center())
    _wheel(canvas, 2, canvas.pane_rect(IMAGE).center())
    QTest.mouseDClick(
        canvas, Qt.MouseButton.LeftButton, pos=canvas.pane_area(QUERY).center()
    )
    assert canvas.zoom(QUERY) == 1.0
    assert canvas.pane_rect(QUERY) == frame
    assert canvas.zoom(IMAGE) == pytest.approx(ZOOM_STEP**2)


def test_zoom_stays_for_the_same_query_and_resets_on_another(window):
    canvas = window.canvas
    _wheel(canvas, 2, canvas.pane_rect(QUERY).center())
    _wheel(canvas, 1, canvas.pane_rect(IMAGE).center())
    zoomed = canvas.pane_rect(QUERY)

    QTest.keyClick(window, Qt.Key.Key_Right)  # another image of the candidate
    window.set_m(1)
    QTest.keyClick(window, Qt.Key.Key_K)
    assert canvas.zoom(QUERY) == pytest.approx(ZOOM_STEP**2)
    assert canvas.zoom(IMAGE) == pytest.approx(ZOOM_STEP)
    assert canvas.pane_rect(QUERY) == zoomed

    _with_q(window, Qt.Key.Key_Down)
    assert canvas.zoom(QUERY) == canvas.zoom(IMAGE) == 1.0


def test_captions_stay_at_the_top_of_their_pane_over_a_zoomed_image(window):
    canvas = window.canvas
    for pane in (QUERY, IMAGE):
        _zoom_beyond_its_pane(canvas, pane)
    for pane, caption in ((QUERY, window.query_caption), (IMAGE, window.image_caption)):
        assert not caption.isHidden()
        assert caption.y() == 0
        area = canvas.pane_area(pane)
        assert area.left() <= caption.x() and caption.geometry().right() <= area.right()


def _line_colour_at_middle(canvas):
    """The best line of the view (drawn last, on top): of the px around the
    middle between its two ends on the drawn canvas, the one closest to the
    line's colour (the line is smoothed), and the line's own colour."""
    lines = canvas.view.lines
    start = canvas.to_widget(QUERY, *lines.query_points[0])
    end = canvas.to_widget(IMAGE, *lines.db_points[0])
    middle = (start + end) / 2
    shot = canvas.grab().toImage()
    ratio = shot.devicePixelRatio()
    blue, green, red = lines.colors[0].tolist()
    colour = (red, green, blue)
    around = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            pixel = shot.pixelColor(
                round(middle.x() * ratio) + dx, round(middle.y() * ratio) + dy
            )
            around.append((pixel.red(), pixel.green(), pixel.blue()))

    def apart(c):
        return sum(abs(a - b) for a, b in zip(c, colour, strict=True))

    drawn = min(around, key=apart)
    return drawn, colour


def test_canvas_draws_the_lines_between_the_keypoints_at_every_zoom(window):
    canvas = window.canvas
    assert len(canvas.view.lines) > 0
    drawn, colour = _line_colour_at_middle(canvas)
    assert drawn == pytest.approx(colour, abs=40)

    _wheel(canvas, 2, canvas.pane_rect(IMAGE).center())
    _wheel(canvas, 1, canvas.pane_rect(QUERY).center())
    drawn, colour = _line_colour_at_middle(canvas)
    assert drawn == pytest.approx(colour, abs=40)


def _line_ends(canvas):
    """Every line of the view: (query end, database image end), widget px."""
    lines = canvas.view.lines
    return [
        (canvas.to_widget(QUERY, *q), canvas.to_widget(IMAGE, *d))
        for q, d in zip(lines.query_points, lines.db_points, strict=True)
    ]


def test_fitting_view_draws_every_line(window):
    canvas = window.canvas
    assert len(canvas.drawn_lines()) == len(canvas.view.lines) > 0


def test_zoomed_line_is_not_drawn_across_the_other_image(window):
    """Zoomed in at the outer edge of the database image, its
    keypoints (all near its left edge here) go over to the query's side; their
    lines are left out, the others cross the split once. The query side is
    the same check: these keypoints cannot be zoomed over from there."""
    canvas = window.canvas
    frame = canvas.pane_rect(IMAGE)
    at = QPointF(frame.right() - 1, frame.center().y())
    for _ in range(20):
        _wheel(canvas, 1, at)
    split = canvas.pane_area(IMAGE).x()
    over = [
        (start, end)
        for start, end in _line_ends(canvas)
        if start.x() >= split or end.x() < split
    ]
    assert over, "the zoom moved no keypoint to the other side"

    drawn = canvas.drawn_lines()
    assert len(drawn) == len(canvas.view.lines) - len(over)
    assert all(start.x() < split <= end.x() for start, end, _ in drawn)

    canvas.reset_zoom()
    assert len(canvas.drawn_lines()) == len(canvas.view.lines)


def test_line_end_follows_its_image(window):
    canvas = window.canvas
    point = canvas.view.lines.db_points[0]
    before = canvas.to_widget(IMAGE, *point)
    query_end = canvas.to_widget(QUERY, *canvas.view.lines.query_points[0])
    _zoom_beyond_its_pane(canvas, IMAGE)
    canvas.move_by(IMAGE, 15, 5)
    frame, scale = canvas.pane_rect(IMAGE), canvas.pane_scale(IMAGE)
    after = canvas.to_widget(IMAGE, *point)
    assert after != before
    assert after.x() == pytest.approx(frame.x() + (point[0] + 0.5) * scale)
    assert after.y() == pytest.approx(frame.y() + (point[1] + 0.5) * scale)
    # the query end stays
    assert canvas.to_widget(QUERY, *canvas.view.lines.query_points[0]) == query_end


def test_candidates_box_sets_how_many_cards_are_shown(qapp, run):
    window = _window(qapp, run)  # the default: more than the three of a query
    assert window.nr_candidates_box.value() == 5
    assert window.nr_candidates_box.maximum() == 5
    assert len(window.shown_cards) == 3

    _click(window.cards[2].thumbs[0])
    window.nr_candidates_box.setValue(2)

    assert window.session.nr_candidates == 2
    assert _titles(window) == [("PREDICTION", "a"), ("2ND CANDIDATE", "b")]
    # the selected candidate is no longer shown: back to the prediction
    assert _selected(window) == [(0, 0)]

    window.nr_candidates_box.setValue(3)
    assert len(window.shown_cards) == 3
    window.close()


def test_m_slider_and_box_follow_each_other_and_redraw(window):
    assert window.m_slider.maximum() == window.m_box.maximum() == 4
    assert window.m_slider.value() == window.m_box.value() == 2

    window.m_slider.setValue(4)

    assert window.session.m == 4
    assert window.m_box.value() == 4
    assert _counts(window.cards[0]) == ["2", "1"]
    assert window.cards[0].matches_info.text() == "3 of top 4 matches"

    window.m_box.setValue(1)
    assert window.session.m == 1
    assert window.m_slider.value() == 1


def test_default_m_is_cut_to_the_matches_of_the_query(qapp, run):
    window = _window(qapp, run)
    assert window.session.m == 150
    assert window.m_slider.value() == window.m_box.value() == 4
    window.close()


def test_q_held_with_up_and_down_moves_through_the_queue(window):
    _with_q(window, Qt.Key.Key_Up)  # the first query: it stays
    assert window.session.record.query_image == "q1.jpg"
    _with_q(window, Qt.Key.Key_Down)
    assert _open_text(window) == ("q2.jpg", "2 of 3", "not reviewed")
    _with_q(window, Qt.Key.Key_Down)
    assert window.session.record.query_image == "q3.jpg"
    _with_q(window, Qt.Key.Key_Down)  # the last query: it stays
    assert window.session.record.query_image == "q3.jpg"
    _with_q(window, Qt.Key.Key_Up)
    assert window.session.record.query_image == "q2.jpg"


def test_another_query_starts_at_the_predictions_best_image(window):
    _click(window.cards[1].thumbs[0])
    _with_q(window, Qt.Key.Key_Down)
    window.load_thumbs()
    assert _selected(window) == [(0, 0)]
    assert all(t.has_image for card in window.shown_cards for t in card.shown_thumbs)


def test_filter_keeps_the_queries_below_the_confidence(window):
    window.filter_box.setValue(0.3)
    assert len(window.session.queue) == 3  # the box alone does nothing

    window.filter_check.setChecked(True)
    assert [r.query_image for r in window.session.queue] == ["q1.jpg"]
    assert _open_text(window)[1:] == ("1 of 1", "not reviewed")
    assert "0 of 1 queries decided" in window.totals_label.text()

    window.filter_box.setValue(0.5)
    assert len(window.session.queue) == 2

    window.filter_check.setChecked(False)
    assert len(window.session.queue) == 3


def test_filter_that_leaves_no_query_shows_a_message(window):
    window.filter_box.setValue(0.05)
    window.filter_check.setChecked(True)

    assert window.canvas.view is None
    assert "No query to review" in window.canvas.message
    assert "below this confidence" in window.canvas.message
    assert window.shown_cards == []
    assert not window.unsure_button.isEnabled()
    QTest.keyClick(window, Qt.Key.Key_U)  # no query: nothing is written
    QTest.keyClick(window, Qt.Key.Key_Escape)
    assert read_decisions(window.session.run) == {}


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


def test_enter_accepts_the_selected_candidate_and_opens_the_next_undecided(window):
    _click(window.cards[1].thumbs[0])
    QTest.keyClick(window, Qt.Key.Key_Return)

    decision = read_decisions(window.session.run)["q1.jpg"]
    assert (decision.action, decision.chosen_id) == (ACTION_ACCEPT, "b")
    assert window.session.record.query_image == "q2.jpg"
    assert "1 of 3 queries decided" in window.totals_label.text()
    assert (
        "q1.jpg: accepted b (not the prediction a)"
        in window.statusBar().currentMessage()
    )


def test_keys_of_a_review_under_another_page_do_nothing(qapp, run):
    """The review is a page of the window; while another page is on
    top of it, Enter, Tab and its shortcuts do nothing."""
    from PySide6.QtWidgets import QMainWindow

    from rapid.gui.main_window import MainWindow

    review = _window(qapp, run)
    main = MainWindow(review)
    main.show()
    assert QTest.qWaitForWindowExposed(main)
    main.open_page(QMainWindow())
    keypoints = review.session.keypoints
    for key in (Qt.Key.Key_Return, Qt.Key.Key_Tab, Qt.Key.Key_K, Qt.Key.Key_N):
        # to the window, and to the review's images, as if they still had
        # the focus
        QTest.keyClick(main, key)
        QTest.keyClick(review.canvas, key)
    assert read_decisions(review.session.run) == {}
    assert review.session.keypoints == keypoints
    assert review.session.record.query_image == "q1.jpg"

    assert main.back()
    QTest.keyClick(main, Qt.Key.Key_K)
    assert review.session.keypoints != keypoints
    main.close()


def test_view_of_the_review_is_remembered_by_the_next_one(qapp, run):
    """Images, switches and M are kept when a review closes."""
    review = _window(qapp, run)
    review.set_image_mode(IMAGE_ORIGINAL)
    review.keypoints_switch.setChecked(False)
    review.set_m(2)
    review.close()

    again = _window(qapp, run)
    assert again.session.image_mode == IMAGE_ORIGINAL
    assert again.images_box.currentData() == IMAGE_ORIGINAL
    assert not again.session.keypoints and not again.keypoints_switch.isChecked()
    assert again.session.m == 2 and again.m_box.value() == 2
    assert again.session.lines and again.matches_switch.isChecked()
    again.close()


def test_number_keys_accept_nothing(window):
    for key in (Qt.Key.Key_1, Qt.Key.Key_2):
        QTest.keyClick(window, key)
    assert read_decisions(window.session.run) == {}
    assert window.session.record.query_image == "q1.jpg"


def test_enter_in_a_number_box_only_ends_the_typing(window):
    box = window.m_box
    box.setFocus()
    assert window._typing_in_box()
    box.selectAll()
    QTest.keyClicks(box.lineEdit(), "1")
    QTest.keyClick(box, Qt.Key.Key_Return)

    assert window.session.m == 1
    assert read_decisions(window.session.run) == {}
    # the keys go back to the review once the typing is done
    QTest.qWait(10)
    assert not window._typing_in_box()
    QTest.keyClick(window, Qt.Key.Key_Return)
    assert read_decisions(window.session.run)["q1.jpg"].chosen_id == "a"


def test_enter_with_every_candidate_removed_writes_nothing(window):
    for card in window.cards[:3]:
        card.remove_button.click()
    QTest.keyClick(window, Qt.Key.Key_Return)
    assert read_decisions(window.session.run) == {}


def test_accept_button_of_a_row_accepts_its_candidate(window):
    window.cards[0].accept.click()
    assert read_decisions(window.session.run)["q1.jpg"].chosen_id == "a"


def test_unsure_key_and_button(window):
    QTest.keyClick(window, Qt.Key.Key_U)
    window.unsure_button.click()

    decisions = read_decisions(window.session.run)
    assert [d.action for d in decisions.values()] == [ACTION_UNSURE] * 2
    assert list(decisions) == ["q1.jpg", "q2.jpg"]


def test_a_decided_query_shows_its_decision_when_opened_again(window):
    QTest.keyClick(window, Qt.Key.Key_Return)
    _with_q(window, Qt.Key.Key_Up)
    # the tooltip has the decision in full
    assert window.query_line.tooltips[0].endswith("\naccepted a (the prediction)")

    assert _open_text(window)[1:] == ("1 of 3", "accepted a")
    assert not window.cards[0].accepted_mark.isHidden()
    assert window.cards[1].accepted_mark.isHidden()


def test_an_accepted_candidate_is_highlighted_and_the_others_are_faded(window):
    QTest.keyClick(window, Qt.Key.Key_Down)
    QTest.keyClick(window, Qt.Key.Key_Return)
    _with_q(window, Qt.Key.Key_Up)

    cards = window.shown_cards
    assert [card.property("accepted") for card in cards] == ["false", "true", "false"]
    assert [card.dimmed for card in cards] == [True, False, True]


def test_no_card_is_faded_without_an_accepted_candidate(window):
    assert not any(card.dimmed for card in window.shown_cards)
    QTest.keyClick(window, Qt.Key.Key_U)
    _with_q(window, Qt.Key.Key_Up)

    assert _open_text(window)[1:] == ("1 of 3", "unsure")
    assert not any(card.dimmed for card in window.shown_cards)
    assert all(card.property("accepted") == "false" for card in window.shown_cards)


def test_after_the_last_decision_the_window_stays_and_says_so(window):
    for _ in range(3):
        QTest.keyClick(window, Qt.Key.Key_U)

    assert window.session.record.query_image == "q3.jpg"
    assert "every query of the queue has a decision" in (
        window.statusBar().currentMessage()
    )
    assert _open_text(window)[1:] == ("3 of 3", "unsure")


def test_f1_shows_and_hides_the_help(window):
    overlay = window.help_overlay
    assert overlay.isHidden()
    QTest.keyClick(window, Qt.Key.Key_F1)
    assert not overlay.isHidden()
    # near the top, in the middle across, and the mouse goes through it
    assert overlay.y() == HELP_TOP
    assert (
        abs(overlay.geometry().center().x() - window.centralWidget().width() // 2) <= 1
    )
    assert overlay.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    QTest.keyClick(window, Qt.Key.Key_F1)
    assert overlay.isHidden()


def test_help_shows_while_the_pointer_is_on_the_question_mark(window):
    icon = window.help_icon
    point = QPointF(icon.rect().center())
    QApplication.sendEvent(
        icon, QEnterEvent(point, point, QPointF(icon.mapToGlobal(point)))
    )
    assert not window.help_overlay.isHidden()
    QApplication.sendEvent(icon, QEvent(QEvent.Type.Leave))
    assert window.help_overlay.isHidden()


def test_help_names_every_key_of_the_window(window):
    named = {
        key
        for _, group in KEYS
        for keys, _ in group
        for key in keys.replace("Q held + ", "").split(" / ")
    }
    names = {"Escape": "Esc", "Undo": "Ctrl+Z"}
    for name in window.shortcuts:
        assert names.get(name, name) in named, name
    # the keys that are not shortcuts
    assert {"Enter", "Tab", "Up", "Down"} <= named
    assert "Q held + Up / Down" in help_html()


def _undo(window):
    QTest.keyClick(window, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)


def test_ctrl_z_takes_a_decision_back_and_opens_its_query(window):
    QTest.keyClick(window, Qt.Key.Key_Return)  # q1: accept a, q2 opens
    _undo(window)

    assert window.session.record.query_image == "q1.jpg"
    assert read_decisions(window.session.run) == {}
    assert _open_text(window)[1:] == ("1 of 3", "not reviewed")
    assert "0 of 3 queries decided" in window.totals_label.text()
    assert "Undone: decision on q1.jpg" in window.statusBar().currentMessage()


def test_ctrl_z_takes_a_removal_back(window):
    QTest.keyClick(window, Qt.Key.Key_Delete)
    _undo(window)
    assert not window.cards[0].is_removed
    assert window.restore_button.isHidden()
    assert _selected(window) == [(0, 0)]


def test_ctrl_z_takes_the_settings_back_and_the_controls_follow(window):
    QTest.keyClick(window, Qt.Key.Key_K)
    QTest.keyClick(window, Qt.Key.Key_M)
    QTest.keyClick(window, Qt.Key.Key_O)
    window.nr_candidates_box.setValue(2)
    window.filter_check.setChecked(True)

    _undo(window)
    assert not window.filter_check.isChecked() and not window.filter_box.isEnabled()
    assert window.session.threshold is None
    _undo(window)
    assert window.nr_candidates_box.value() == window.session.nr_candidates == 5
    assert len(window.shown_cards) == 3
    _undo(window)
    assert window.images_box.currentData() == window.session.image_mode
    assert window.session.image_mode == IMAGE_COLOUR
    _undo(window)
    assert window.matches_switch.isChecked() and window.session.lines
    _undo(window)
    assert window.keypoints_switch.isChecked() and window.session.keypoints
    _undo(window)
    assert window.statusBar().currentMessage() == "Nothing to undo"


def test_ctrl_z_takes_the_m_of_the_slider_back_in_one_step(window):
    window.m_slider.setValue(3)
    window.m_slider.setValue(4)
    _undo(window)
    assert window.session.m == 2
    assert window.m_slider.value() == window.m_box.value() == 2


def test_new_individual_takes_the_name_of_the_dialog(window, monkeypatch):
    offered = []

    def ask():
        offered.append(window.session.new_names())
        return "stripes"

    monkeypatch.setattr(window, "ask_new_name", ask)

    QTest.keyClick(window, Qt.Key.Key_N)
    window.new_button.click()

    decisions = read_decisions(window.session.run)
    assert [(d.action, d.chosen_id) for d in decisions.values()] == [
        (ACTION_NEW, "stripes")
    ] * 2
    # the second dialog offers the name given in the first
    assert offered == [[], ["stripes"]]


def test_cancelled_name_dialog_writes_nothing(window, monkeypatch):
    monkeypatch.setattr(window, "ask_new_name", lambda: None)
    QTest.keyClick(window, Qt.Key.Key_N)
    assert read_decisions(window.session.run) == {}
    assert window.session.record.query_image == "q1.jpg"


def test_refused_name_is_shown_as_a_warning_and_writes_nothing(window, monkeypatch):
    warnings = []
    monkeypatch.setattr(window, "ask_new_name", lambda: "a")  # a database ID
    monkeypatch.setattr(window, "show_warning", warnings.append)

    QTest.keyClick(window, Qt.Key.Key_N)

    assert len(warnings) == 1 and "individual of the database" in warnings[0]
    assert read_decisions(window.session.run) == {}
    assert window.session.record.query_image == "q1.jpg"


def test_export_writes_the_label_table_to_the_chosen_path(
    window, monkeypatch, tmp_path
):
    out_path = tmp_path / "labels.csv"
    monkeypatch.setattr(window, "ask_export_path", lambda: str(out_path))
    QTest.keyClick(window, Qt.Key.Key_Return)  # q1: accept a
    QTest.keyClick(window, Qt.Key.Key_U)  # q2: unsure, no label

    window.export_button.click()

    with open(out_path, newline="", encoding="utf-8") as f:
        assert list(csv.reader(f)) == [
            ["image_id", "identity", "path"],
            ["q1.jpg", "a", "night/q1.jpg"],
        ]
    assert f"1 labels written to {out_path}" in window.statusBar().currentMessage()


def test_cancelled_export_writes_nothing(window, monkeypatch, tmp_path):
    monkeypatch.setattr(window, "ask_export_path", lambda: None)
    window.export_button.click()
    assert window.statusBar().currentMessage() == ""


def test_export_that_cannot_be_written_is_shown_as_a_warning(
    window, monkeypatch, tmp_path
):
    warnings = []
    monkeypatch.setattr(
        window, "ask_export_path", lambda: str(tmp_path / "missing" / "labels.csv")
    )
    monkeypatch.setattr(window, "show_warning", warnings.append)

    window.export_button.click()

    assert len(warnings) == 1 and "could not be written" in warnings[0]


def test_default_export_path_is_next_to_the_run_folder(window):
    run_dir = window.session.run.run_dir
    assert window.default_export_path() == (
        run_dir.parent / "labels_2026-12-08_10-00-00.csv"
    )


# ---------------------------------------------------------------------------
# Runs the window cannot show in full
# ---------------------------------------------------------------------------


def test_run_without_a_matches_file_shows_the_images_without_matches(qapp, tmp_path):
    run = _run(tmp_path, [_record("q.jpg", 0.5, matches=None)], has_matches=False)
    window = _window(qapp, run)

    assert window.canvas.view is not None
    assert not window.m_slider.isEnabled() and not window.m_box.isEnabled()
    assert not window.matches_switch.isEnabled()
    assert window.violin.isHidden()  # no distances: no room kept for them
    assert window.cards[0].images_info.text() == "2 of 4 retrieved images"
    assert window.cards[0].matches_info.isHidden()
    assert window.cards[0].matches_ring.isHidden()
    assert window.cards[0].images_ring.percent == 50
    assert _counts(window.cards[0]) == ["", ""]
    assert "the run has no matches file" in window.totals_label.text()
    QTest.keyClick(window, Qt.Key.Key_Return)  # the actions work as with matches
    assert read_decisions(run)["q.jpg"].chosen_id == "a"
    window.close()


def test_missing_image_is_shown_as_a_message(qapp, tmp_path):
    def missing(path):
        raise FileNotFoundError(f"Image file not found at {path}")

    session = ReviewSession(_run(tmp_path, [_record("q.jpg", 0.5)]), load_image=missing)
    window = ReviewWindow(session)

    assert window.canvas.view is None
    assert "Image file not found" in window.canvas.message
    assert '"Open a finished run"' in window.canvas.message
    window.close()


def test_run_without_an_identified_query_shows_a_message(qapp, tmp_path):
    run = _run(tmp_path, [_record("few.jpg", math.nan, status=STATUS_FEW_KEYPOINTS)])
    window = _window(qapp, run)

    assert "No query to review" in window.canvas.message
    assert not window.new_button.isEnabled()
    assert window.shown_cards == []
    assert not window.info_label.isVisible()
    assert _open_text(window) == ("", "", "")
    window.close()


# ---------------------------------------------------------------------------
# The query line
# ---------------------------------------------------------------------------


def _slots(items):
    return [(item.index, item.thumb) for item in items]


def test_line_has_the_open_query_largest_and_dots_beyond_the_third_neighbour():
    items = line_items(100, 50, 2000)
    assert len(items) == MAX_ITEMS == 30
    assert [item.index for item in items] == list(range(35, 65))
    sizes = {item.index - 50: (item.width, item.height) for item in items if item.thumb}
    assert sizes == {
        d: THUMB_SIZES[abs(d)] for d in range(-len(THUMB_SIZES) + 1, len(THUMB_SIZES))
    }
    assert all(not item.thumb for item in items if abs(item.index - 50) >= 4)
    # one after the other, without overlaps
    assert all(a.top + a.slot == b.top for a, b in zip(items, items[1:], strict=False))


def test_line_keeps_the_open_query_in_the_middle_of_the_height():
    items = line_items(100, 50, 2000)
    current = next(item for item in items if item.index == 50)
    assert current.top + current.height / 2 == pytest.approx(1000)


def test_line_stops_at_the_ends_of_the_queue_and_stays_full():
    start = line_items(100, 0, 2000)
    assert [item.index for item in start] == list(range(30))
    assert start[0].top == 0  # the open query moves up from the middle
    end = line_items(100, 99, 2000)
    assert [item.index for item in end] == list(range(70, 100))
    assert end[-1].top + end[-1].slot == 2000


def test_line_shows_fewer_queries_on_a_low_column():
    items = line_items(100, 50, 400)
    assert 0 < len(items) < MAX_ITEMS
    assert 50 in [item.index for item in items]
    assert items[0].top >= 0
    assert items[-1].top + items[-1].height <= 400
    # not even the open query fits: it is shown alone
    assert _slots(line_items(100, 50, 10)) == [(50, True)]


def test_line_of_a_short_or_empty_queue():
    assert [item.index for item in line_items(3, 1, 2000)] == [0, 1, 2]
    assert line_items(0, 0, 2000) == []


def test_query_line_shows_every_query_of_the_queue_in_the_colour_of_its_status(
    window,
):
    line = window.query_line
    assert line.statuses == [QUERY_NOT_REVIEWED] * 3
    assert line.position == 0
    QTest.keyClick(window, Qt.Key.Key_Down)
    QTest.keyClick(window, Qt.Key.Key_Return)  # q1: b, another candidate
    QTest.keyClick(window, Qt.Key.Key_U)  # q2: unsure
    assert line.statuses == [QUERY_OTHER, QUERY_UNSURE, QUERY_NOT_REVIEWED]
    assert line.position == 2
    assert "night/q2.jpg\nunsure  ·  confidence 0.40" == line.tooltips[1]
    assert STATUS_COLORS[QUERY_OTHER] != STATUS_COLORS[QUERY_ACCEPTED]


def test_click_on_the_query_line_opens_that_query(window):
    line = window.query_line
    item = next(item for item in line.items if item.index == 2)
    QTest.mouseClick(
        line, Qt.MouseButton.LeftButton, pos=line.item_rect(item).center().toPoint()
    )
    assert window.session.record.query_image == "q3.jpg"
    assert line.position == 2


def test_wheel_over_the_query_line_moves_through_the_queue(window):
    line = window.query_line
    _wheel(line, -1, line.rect().center())
    assert window.session.record.query_image == "q2.jpg"
    _wheel(line, 1, line.rect().center())
    assert window.session.record.query_image == "q1.jpg"


def test_query_line_loads_the_small_images_of_the_shown_queries(window):
    window.load_query_thumbs()
    assert set(window._query_thumbs) == {"q1.jpg", "q2.jpg", "q3.jpg"}
    assert all(pixmap is not None for pixmap in window._query_thumbs.values())


def test_query_line_runs_the_whole_height_of_the_window(window):
    column = window.query_line.parentWidget()
    pair = window.canvas.parentWidget()
    pair_top = pair.mapTo(window, pair.rect().topLeft()).y()
    footer = window.new_button.parentWidget()
    footer_bottom = footer.mapTo(window, footer.rect().bottomLeft()).y()
    top = column.mapTo(window, column.rect().topLeft()).y()
    bottom = column.mapTo(window, column.rect().bottomLeft()).y()
    assert top <= pair_top and bottom >= footer_bottom


def test_query_stats_count_the_statuses_and_ring_them(window):
    stats = window.query_stats
    assert stats.total_label.text() == "3 queries"
    assert stats.decided_label.text() == "0 decided"
    assert stats.ring.percent == 0
    QTest.keyClick(window, Qt.Key.Key_Return)  # q1: the prediction a
    QTest.keyClick(window, Qt.Key.Key_U)  # q2: unsure

    assert stats.decided_label.text() == "2 decided"
    assert {s: label.text() for s, label in stats.count_labels.items()} == {
        QUERY_ACCEPTED: "1",
        QUERY_OTHER: "0",
        QUERY_KEPT: "0",
        QUERY_NEW: "0",
        QUERY_UNSURE: "1",
        QUERY_NOT_REVIEWED: "1",
    }
    # the decided statuses as segments in their colours; the rest is open
    assert stats.ring.shares == [1, 0, 0, 0, 1]
    assert stats.ring.colors == [
        STATUS_COLORS[s]
        for s in (QUERY_ACCEPTED, QUERY_OTHER, QUERY_KEPT, QUERY_NEW, QUERY_UNSURE)
    ]
    assert stats.ring.percent == 67
    assert stats.ring.size() == window.cards[0].images_ring.size()


def test_query_stats_follow_the_filter_and_undo(window):
    QTest.keyClick(window, Qt.Key.Key_U)  # q1, 0.1
    window.filter_box.setValue(0.3)
    window.filter_check.setChecked(True)
    assert window.query_stats.total_label.text() == "1 query"
    assert window.query_line.statuses == [QUERY_UNSURE]
    QTest.keyClick(window, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClick(window, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert window.query_stats.decided_label.text() == "0 decided"
    assert window.query_line.statuses == [QUERY_NOT_REVIEWED] * 3


def test_share_ring_with_colours_shows_the_share_of_all_its_segments(qapp):
    ring = ShareRing()
    ring.show_shares([2, 1], 0, 4, False, colors=["#ff0000", "#00ff00"])
    assert ring.percent == 75
    ring.show_shares([2, 1], 0, 4, False)
    assert ring.percent == 50
    ring.grab()  # draws both ways without an error


# ---------------------------------------------------------------------------
# The query's current ID
# ---------------------------------------------------------------------------


def _labelled_window(qapp, tmp_path, query_ids, **kwargs):
    """A window of one query per current ID (labels from a table), the
    first one open; the database has a, b, c and e."""
    run_dir = tmp_path / "labelled"
    run_dir.mkdir()
    records = [
        replace(_record(f"q{i}.jpg", 0.1 * (i + 1)), query_id=query_id)
        for i, query_id in enumerate(query_ids)
    ]
    run = replace(
        _run(run_dir, records),
        database_ids=frozenset("abce"),
        id_images={
            "a": ("a1.jpg", "a2.jpg"),
            "b": ("b1.jpg",),
            "c": ("c1.jpg",),
            "e": ("e1.jpg", "e2.jpg"),
        },
        query_labels_from_table=True,
    )
    return _window(qapp, run, **kwargs)


def test_info_line_texts():
    record = _record("q.jpg", 0.456)
    assert info_text(record, None) == "Prediction: a  ·  46% confidence"
    for check, verdict in (
        (CurrentId("a", CURRENT_CORRECT, 0), "current ID a is the prediction ✔"),
        (CurrentId("c", CURRENT_CANDIDATE, 2), "current ID c is the 3rd candidate"),
        (CurrentId("e", CURRENT_NOT_RETRIEVED, None), "current ID e was not retrieved"),
        (
            CurrentId("z", CURRENT_NOT_IN_DATABASE, None),
            "current ID z is not in the database",
        ),
    ):
        expected = f"Prediction: a  ·  46% confidence  ·  {verdict}"
        assert info_text(record, check) == expected


def test_candidate_marks():
    assert candidate_mark(None, "a") == ("", "")
    check = CurrentId("b", CURRENT_CANDIDATE, 1)
    assert candidate_mark(check, "b") == ("✔", style.GOOD)
    assert candidate_mark(check, "a") == ("✘", style.REMOVE)


def test_a_query_without_a_current_id_shows_none(window):
    assert window.info_label.accessibleName() == "Prediction: a  ·  10% confidence"
    assert window.canvas.caption_text(QUERY) == "Query  ·  current ID: unknown"
    assert window.canvas.caption_text(IMAGE).startswith("Prediction: a  ·")
    assert not any(card.current_id_mark.isVisible() for card in window.shown_cards)


def test_info_line_says_when_the_current_id_is_the_prediction(qapp, tmp_path):
    window = _labelled_window(qapp, tmp_path, ["a"])
    try:
        assert window.info_label.accessibleName().endswith("is the prediction ✔")
        assert style.GOOD in window.info_label.text()
        assert window.canvas.caption_text(QUERY) == "Query  ·  current ID: a"
        assert window.canvas.caption_text(IMAGE).startswith("Prediction: a  ✔")
        marks = [card.current_id_mark.isVisible() for card in window.shown_cards]
        assert marks == [True, False, False]
    finally:
        window.close()


def test_info_line_and_captions_mark_another_candidate(qapp, tmp_path):
    window = _labelled_window(qapp, tmp_path, ["b"])
    try:
        assert window.info_label.accessibleName().endswith("is the 2nd candidate")
        assert style.REMOVE in window.info_label.text()
        # the prediction is not the current ID; the 2nd candidate is
        assert window.canvas.caption_text(IMAGE).startswith("Prediction: a  ✘")
        QTest.keyClick(window, Qt.Key.Key_Down)
        assert window.canvas.caption_text(IMAGE).startswith("2nd candidate: b  ✔")
        assert window.shown_cards[1].current_id_mark.text() == "QUERY'S CURRENT ID"
        assert window.shown_cards[1].current_id_mark.isVisible()
    finally:
        window.close()


def test_info_line_wraps_between_its_parts_on_a_narrow_window(qapp, tmp_path):
    """The line is not cut on a narrow window; it wraps, and only
    between its parts, and it does not hold the window wide."""
    window = _labelled_window(qapp, tmp_path, ["b"])
    try:
        label = window.info_label
        assert label.text().count("white-space: nowrap") == 3
        one_line = label.fontMetrics().height()
        text_width = label.fontMetrics().horizontalAdvance(label.accessibleName())
        assert label.heightForWidth(text_width + 20) < 2 * one_line
        assert label.heightForWidth(text_width // 2) > one_line
        assert label.minimumSizeHint().width() < text_width
    finally:
        window.close()


def test_bar_wraps_its_groups_and_does_not_hold_the_window_wide(window):
    """The bottom bar was one row of 1543 px, which made the review
    at least 1747 px wide."""
    bar = window.findChild(QFrame, "bar")
    layout = bar.layout()
    one_row = layout.sizeHint().width()
    assert window.minimumSizeHint().width() < one_row
    assert len(layout.rows(one_row)) == 1
    assert len(layout.rows(one_row // 2)) > 1
    # the actions are one group, so they stay together, at the left
    actions = window.bar_groups[0]
    assert window.new_button.parent() is actions
    assert window.unsure_button.parent() is actions


def test_current_id_that_was_not_retrieved_gets_a_faded_extra_card(qapp, tmp_path):
    window = _labelled_window(qapp, tmp_path, ["e"])
    try:
        assert window.info_label.accessibleName().endswith("e was not retrieved")
        assert _titles(window)[-1] == ("NOT RETRIEVED", "e")
        extra = window.shown_cards[-1]
        assert extra.current_id_mark.isVisible()
        assert extra.dimmed
        # It can keep the label
        assert extra.accept.isEnabled()
        # Its images are shown at once, without the line that opens them
        assert len(extra.shown_thumbs) == 2
        assert extra.more_button.isHidden()

        _click(extra)
        assert not extra.dimmed
        assert window.canvas.caption_text(IMAGE).startswith("Current ID: e  ✔")
    finally:
        window.close()


def test_extra_card_says_when_the_query_is_the_only_image_of_its_id(qapp, tmp_path):
    """In a FalseTagFinder run the query is itself a database image."""
    run_dir = tmp_path / "ftf"
    run_dir.mkdir()
    run = _run(run_dir, [replace(_record("q0.jpg", 0.1), query_id="e")])
    run = replace(
        run,
        program=FTF_PROGRAM,
        query_folder=run.db_folder,
        database_ids=frozenset("abce"),
        id_images={"e": (run.records[0].query_path,)},
        query_labels_from_table=True,
    )
    window = _window(qapp, run)
    try:
        extra = window.shown_cards[-1]
        assert extra.id_label.text() == "e"
        assert extra.no_images_info.isVisible()
        assert not extra.dimmed  # the text is readable
        assert extra.shown_thumbs == []
        assert not any(c.no_images_info.isVisible() for c in window.shown_cards[:-1])
        # Down stops at the last candidate, and a click does not select the card
        for _ in window.shown_cards:
            QTest.keyClick(window, Qt.Key.Key_Down)
        assert window.session.selected == window.session.extra_index - 1
        _click(extra)
        assert window.session.selected == window.session.extra_index - 1
        assert extra.accept.isEnabled()
    finally:
        window.close()


def test_extra_card_of_a_current_id_that_was_not_retrieved_keeps_it(qapp, tmp_path):
    window = _labelled_window(qapp, tmp_path, ["e", "a"])
    try:
        extra_k = window.session.extra_index
        window.shown_cards[-1].accept.click()
        decision = read_decisions(window.session.run)["q0.jpg"]
        assert (decision.action, decision.chosen_id) == (ACTION_KEEP, "e")
        assert window.session.query_status(window.session.queue[0]) == QUERY_KEPT
        assert window.query_stats.count_labels[QUERY_KEPT].text() == "1"
        # Back on the kept query: its extra card has the accepted mark
        window.previous_query()
        extra = window.cards[extra_k]
        assert not extra.accepted_mark.isHidden()
        assert not extra.dimmed
        assert all(card.dimmed for card in window.shown_cards[:-1])
    finally:
        window.close()


def test_candidate_that_is_not_shown_gets_the_extra_card(qapp, tmp_path):
    window = _labelled_window(qapp, tmp_path, ["c"], nr_candidates=2)
    try:
        assert _titles(window)[-1] == ("3RD CANDIDATE · NOT SHOWN", "c")
        assert window.shown_cards[-1].accept.isEnabled()
    finally:
        window.close()


def test_query_stats_give_top_1_and_top_n(qapp, tmp_path):
    window = _labelled_window(qapp, tmp_path, ["a", "b", "e", "z"], nr_candidates=2)
    try:
        stats = window.query_stats
        # z is not in the database: a, b and e are counted
        assert stats.top1_label.text() == "Top 1: 1 / 3  (33%)"
        assert stats.top_n_label.text() == "Top 2: 2 / 3  (67%)"
        assert "1 with a current ID that is not in the database" in (
            stats._accuracy.toolTip()
        )
        window.nr_candidates_box.setValue(1)
        assert stats.top_n_label.text() == "Top 1: 1 / 3  (33%)"
    finally:
        window.close()


def test_query_stats_hide_the_top_n_without_current_ids(window):
    assert window.query_stats._accuracy.isHidden()
