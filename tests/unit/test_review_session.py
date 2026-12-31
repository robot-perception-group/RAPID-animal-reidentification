"""
Unit tests for ``rapid.review.session`` (the state of the review
screen): the queue, what is shown of the open query, and
the decisions.

The runs are built directly and the images come from a fake loader, so no
image file and no window is needed.
"""

import csv
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from rapid.modules.matches_file import KEYPOINT_FIELDS
from rapid.modules.utils import (
    STATUS_FEW_KEYPOINTS,
    STATUS_IDENTIFIED,
    STATUS_IN_DATABASE,
)
from rapid.review.decisions import (
    ACTION_ACCEPT,
    ACTION_CLEAR,
    ACTION_KEEP,
    ACTION_NEW,
    ACTION_UNSURE,
    read_decisions,
    record_decision,
)
from rapid.review.match_rendering import DEFAULT_SCALE, candidate_color
from rapid.review.records import Candidate, ReviewRecord, ReviewRun
from rapid.review.session import (
    CURRENT_CANDIDATE,
    CURRENT_CORRECT,
    CURRENT_NOT_IN_DATABASE,
    CURRENT_NOT_RETRIEVED,
    DEFAULT_CANDIDATES,
    DEFAULT_M,
    IMAGE_COLOUR,
    IMAGE_ORIGINAL,
    IMAGE_PREPROCESSED,
    QUERY_ACCEPTED,
    QUERY_KEPT,
    QUERY_NEW,
    QUERY_NOT_REVIEWED,
    QUERY_OTHER,
    QUERY_STATUSES,
    QUERY_UNSURE,
    ReviewSession,
)

pytestmark = pytest.mark.unit

MATCH_COLUMNS = ["distance", "db_id", "db_image", "db_path"] + [
    f"{side}_{name}" for side in ("query", "db") for name in KEYPOINT_FIELDS
]

# Candidates: individual a has three database images, b and c one, d two
A = Candidate(id="a", weight=0.5, images=("a1.jpg", "a2.jpg", "a3.jpg"))
B = Candidate(id="b", weight=0.3, images=("b1.jpg",))
C = Candidate(id="c", weight=0.1, images=("c1.jpg",))
D = Candidate(id="d", weight=0.1, images=("d1.jpg", "d2.jpg"))


def _matches(rows):
    """A matches table from [(distance, db_id, db_path)], in the order of the
    query's keypoints; every keypoint is at (10, 10) with size 5."""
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


def _record(
    query_image,
    confidence=0.5,
    candidates=(A, B, C, D),
    status=STATUS_IDENTIFIED,
    matches=None,
    query_id="unknown",
):
    return ReviewRecord(
        query_image=query_image,
        query_path=f"night/{query_image}",
        status=status,
        query_id=query_id,
        confidence=confidence,
        candidates=tuple(candidates) if status == STATUS_IDENTIFIED else (),
        copy_of="",
        matches=matches,
    )


def _run(run_dir, records, has_matches=False):
    return ReviewRun(
        run_dir=run_dir,
        program="RAPID",
        query_folder=run_dir / "query",
        db_folder=run_dir / "db",
        has_matches=has_matches,
        records=tuple(records),
    )


class FakeLoader:
    """Stands in for ``load_color``: every image is a grey 40 x 60 image, and
    the loaded paths are kept."""

    def __init__(self):
        self.paths = []

    def __call__(self, path):
        self.paths.append(path)
        return np.full((40, 60), 128, dtype=np.uint8)


@pytest.fixture
def run(tmp_path):
    """Queries in the file's order: q1 (0.9), q2 (0.2), q3 (no confidence),
    q4 (0.6) and two queries that cannot get a decision."""
    return _run(
        tmp_path,
        [
            _record("q1.jpg", 0.9),
            _record("few.jpg", math.nan, status=STATUS_FEW_KEYPOINTS),
            _record("q2.jpg", 0.2),
            _record("q3.jpg", math.nan),
            _record("copy.jpg", math.nan, status=STATUS_IN_DATABASE),
            _record("q4.jpg", 0.6),
        ],
    )


def _session(run, **kwargs):
    """A session that shows three candidates per query, unless told
    otherwise."""
    kwargs.setdefault("load_image", FakeLoader())
    kwargs.setdefault("nr_candidates", 3)
    return ReviewSession(run, **kwargs)


def _queue(session):
    return [r.query_image for r in session.queue]


# ---------------------------------------------------------------------------
# The queue
# ---------------------------------------------------------------------------


def test_queue_has_the_identified_queries_lowest_confidence_first(run):
    # q3 has no confidence: it is reviewed before all the others
    assert _queue(_session(run)) == ["q3.jpg", "q2.jpg", "q4.jpg", "q1.jpg"]


def test_queries_with_the_same_confidence_stay_in_the_order_of_the_file(tmp_path):
    run = _run(tmp_path, [_record(name, 0.5) for name in ("b.jpg", "a.jpg", "c.jpg")])
    assert _queue(_session(run)) == ["b.jpg", "a.jpg", "c.jpg"]


def test_queries_that_cannot_get_a_decision_are_counted_by_status(run):
    assert _session(run).not_reviewed == {
        STATUS_FEW_KEYPOINTS: 1,
        STATUS_IN_DATABASE: 1,
    }


def test_threshold_keeps_the_queries_below_it_and_the_ones_without_confidence(run):
    session = _session(run, threshold=0.6)
    # 0.6 itself is not below 0.6
    assert _queue(session) == ["q3.jpg", "q2.jpg"]


def test_a_new_session_opens_the_first_query_of_the_queue(run):
    session = _session(run)
    assert session.record.query_image == "q3.jpg"
    assert session.position == 0


def test_a_session_resumes_at_the_first_query_without_a_decision(run):
    record_decision(run, "q3.jpg", ACTION_UNSURE)
    record_decision(run, "q2.jpg", ACTION_ACCEPT, "a")

    session = _session(run)

    assert session.record.query_image == "q4.jpg"
    assert session.nr_decided == 2


def test_a_session_with_every_query_decided_opens_the_first_one(run):
    for name in ("q1.jpg", "q2.jpg", "q3.jpg", "q4.jpg"):
        record_decision(run, name, ACTION_UNSURE)
    assert _session(run).record.query_image == "q3.jpg"


def test_next_and_previous_stop_at_the_ends_of_the_queue(run):
    session = _session(run)
    assert not session.previous()
    assert session.next() and session.record.query_image == "q2.jpg"
    assert session.go_to(3) and session.record.query_image == "q1.jpg"
    assert not session.next()
    assert session.previous() and session.record.query_image == "q4.jpg"


def test_next_undecided_skips_the_decided_queries_and_goes_round(run):
    session = _session(run)
    session.go_to(2)  # q4
    session.unsure()
    record_decision(run, "q1.jpg", ACTION_UNSURE)
    session = _session(run)  # reads q1's decision; opens q3
    session.go_to(2)

    assert session.next_undecided()
    # q1 after it is decided, so the first undecided one before it is opened
    assert session.record.query_image == "q3.jpg"


def test_next_undecided_stays_when_every_query_is_decided(tmp_path):
    run = _run(tmp_path, [_record("q1.jpg"), _record("q2.jpg")])
    session = _session(run)
    session.unsure()
    session.next()
    session.unsure()

    assert not session.next_undecided()
    assert session.record.query_image == "q2.jpg"


def test_changing_the_threshold_keeps_the_open_query_if_it_stays_in_the_queue(run):
    session = _session(run)
    session.next()  # q2
    session.select_image(0, 1)
    session.select(1)
    session.set_lines(False)

    session.set_threshold(0.5)

    assert _queue(session) == ["q3.jpg", "q2.jpg"]
    assert session.record.query_image == "q2.jpg"
    # what was shown of it is kept
    assert session.selected == 1
    assert session.image_index == (1, 0, 0)
    assert not session.lines


def test_changing_the_threshold_opens_another_query_if_the_open_one_leaves(run):
    session = _session(run)
    session.go_to(3)  # q1, confidence 0.9
    session.set_threshold(0.5)
    assert session.record.query_image == "q3.jpg"

    session.set_threshold(None)
    assert _queue(session) == ["q3.jpg", "q2.jpg", "q4.jpg", "q1.jpg"]
    assert session.record.query_image == "q3.jpg"


def test_empty_queue_has_no_open_query(tmp_path):
    run = _run(tmp_path, [_record("few.jpg", status=STATUS_FEW_KEYPOINTS)])
    session = _session(run)

    assert session.record is None
    assert session.candidates == ()
    assert session.decision is None
    assert session.max_m == 0
    assert session.selected is None and session.selected_image is None
    assert session.image_counts() is None
    assert session.image_shares() == [] and session.match_shares() is None
    assert not session.next() and not session.next_undecided()
    with pytest.raises(ValueError, match="queue is empty"):
        session.view()
    with pytest.raises(ValueError, match="queue is empty"):
        session.unsure()


# ---------------------------------------------------------------------------
# What is shown of the open query
# ---------------------------------------------------------------------------


def test_defaults_are_five_candidates_and_all_matches_of_the_default_run(run):
    session = ReviewSession(run, load_image=FakeLoader())
    assert session.nr_candidates == DEFAULT_CANDIDATES == 5
    assert session.m == DEFAULT_M == 150
    assert session.lines
    # the queries of this run have four candidates
    assert [c.id for c in session.candidates] == ["a", "b", "c", "d"]
    assert session.max_nr_candidates == 4


def test_the_first_candidates_are_shown_and_the_predictions_best_image_selected(run):
    session = _session(run)
    assert [c.id for c in session.candidates] == ["a", "b", "c"]
    assert session.selected == 0
    assert session.selected_image == "a1.jpg"
    assert session.image_index == (0, 0, 0)


def test_nr_candidates_sets_how_many_are_shown(run):
    assert [c.id for c in _session(run, nr_candidates=1).candidates] == ["a"]
    assert len(_session(run, nr_candidates=10).candidates) == 4
    with pytest.raises(ValueError, match="at least 1"):
        _session(run, nr_candidates=0)


def test_set_nr_candidates_keeps_the_selection_of_a_candidate_still_shown(run):
    session = _session(run)
    session.select_image(0, 2)
    session.select(1)

    session.set_nr_candidates(4)

    assert [c.id for c in session.candidates] == ["a", "b", "c", "d"]
    assert session.selected == 1
    assert session.image_index == (2, 0, 0, 0)

    session.set_nr_candidates(2)
    assert session.selected == 1
    assert session.image_index == (2, 0)


def test_set_nr_candidates_selects_the_prediction_if_the_selected_one_leaves(run):
    session = _session(run)
    session.select(2)

    session.set_nr_candidates(2)

    assert session.selected == 0
    assert session.selected_image == "a1.jpg"
    with pytest.raises(ValueError, match="at least 1"):
        session.set_nr_candidates(0)
    assert session.nr_candidates == 2


def test_a_candidate_without_a_database_image_is_not_shown(tmp_path):
    no_image = Candidate(id="x", weight=0.4, images=())
    run = _run(tmp_path, [_record("q.jpg", candidates=(A, no_image, B))])
    assert [c.id for c in _session(run).candidates] == ["a", "b"]


def test_a_query_without_a_shown_candidate_has_no_selection(tmp_path):
    no_image = Candidate(id="x", weight=1.0, images=())
    run = _run(tmp_path, [_record("q.jpg", candidates=(no_image,))])
    session = _session(run)

    assert session.selected is None and session.selected_image is None
    session.flip(1)  # nothing to flip
    assert session.view().db_rect is None


def test_select_image_compares_an_image_of_a_candidate(run):
    session = _session(run)
    session.select_image(0, 2)
    assert (session.selected, session.selected_image) == (0, "a3.jpg")
    session.select_image(1, 0)
    assert (session.selected, session.selected_image) == (1, "b1.jpg")
    # an image or a candidate that is not there changes nothing
    session.select_image(1, 1)
    session.select_image(3, 0)
    assert (session.selected, session.selected_image) == (1, "b1.jpg")


def test_select_takes_a_shown_candidate_with_its_last_compared_image(run):
    session = _session(run)
    session.select_image(0, 1)
    session.select(2)
    assert session.selected_image == "c1.jpg"
    session.select(0)
    assert session.selected_image == "a2.jpg"
    session.select(3)  # not shown
    assert session.selected == 0


def test_select_next_moves_down_and_up_the_candidates_and_stops_at_the_ends(run):
    session = _session(run)
    session.select_image(1, 0)
    session.select_image(0, 1)

    session.select_next(1)
    assert (session.selected, session.selected_image) == (1, "b1.jpg")
    session.select_next(1)
    session.select_next(1)  # c is the last shown one: it stays
    assert session.selected == 2
    session.select_next(-1)
    session.select_next(-1)
    # back on a with the image of it that was compared last
    assert (session.selected, session.selected_image) == (0, "a2.jpg")
    session.select_next(-1)
    assert session.selected == 0


def test_select_next_skips_the_removed_candidates(run):
    session = _session(run)
    session.remove(1)
    session.select_next(1)
    assert session.selected == 2
    session.select_next(-1)
    assert session.selected == 0
    session.remove(2)
    session.select_next(1)  # nothing below that is not removed
    assert session.selected == 0


def test_flip_goes_through_the_images_of_the_selected_candidate_and_round(run):
    session = _session(run)
    session.flip(1)
    assert session.selected_image == "a2.jpg"
    session.flip(2)  # past the last of the three images
    assert session.selected_image == "a1.jpg"
    session.flip(-1)
    assert session.selected_image == "a3.jpg"
    # the other candidates keep their image
    assert session.image_index == (2, 0, 0)

    session.select(1)  # b has one image: it stays
    session.flip(1)
    assert session.selected_image == "b1.jpg"


# The database bundle has more images of a, one more of b, none more of c
ID_IMAGES = {
    "a": ("a1.jpg", "a2.jpg", "a3.jpg", "a4.jpg", "a5.jpg"),
    "b": ("b1.jpg", "b2.jpg"),
    "c": ("c1.jpg",),
}


def test_unmatched_images_are_the_other_images_of_the_id_in_the_bundle(run):
    """The unmatched images of a candidate are the other images of its ID in
    the database bundle."""
    session = _session(replace(run, id_images=ID_IMAGES))
    assert session.unmatched_images(0) == ("a4.jpg", "a5.jpg")
    assert session.unmatched_images(1) == ("b2.jpg",)
    assert session.unmatched_images(2) == ()
    assert session.images_of(0) == ("a1.jpg", "a2.jpg", "a3.jpg", "a4.jpg", "a5.jpg")


def test_without_the_bundle_a_candidate_has_no_unmatched_images(run):
    session = _session(run)  # run.id_images is None
    assert session.unmatched_images(0) == ()
    assert session.images_of(0) == A.images


def test_the_query_is_not_an_unmatched_image_of_its_own_id(tmp_path):
    """A FalseTagFinder run: the queries are the database images."""
    run = _run(tmp_path, [_record("q.jpg")])
    run = replace(
        run,
        db_folder=run.query_folder,
        id_images={"a": ("a1.jpg", "night/q.jpg", "z.jpg")},
    )
    assert _session(run).unmatched_images(0) == ("z.jpg",)


def test_flip_goes_through_the_voted_then_the_unmatched_images_and_round(run):
    session = _session(replace(run, id_images=ID_IMAGES))
    assert not session.expanded(0)
    session.flip(3)  # past the three voted images
    assert session.selected_image == "a4.jpg"
    assert session.expanded(0)
    session.flip(1)
    assert session.selected_image == "a5.jpg"
    session.flip(1)  # round to the first voted image: collapsed again
    assert session.selected_image == "a1.jpg"
    assert not session.expanded(0)
    session.flip(-1)  # and back round the other way
    assert session.selected_image == "a5.jpg"


def test_a_candidate_is_expanded_only_while_it_is_selected(run):
    session = _session(replace(run, id_images=ID_IMAGES))
    session.select_image(1, 1)
    assert session.selected_image == "b2.jpg"
    assert session.expanded(1)
    session.select(0)
    assert not session.expanded(1) and not session.expanded(0)
    # it comes back with its last compared image
    session.select(1)
    assert session.expanded(1)


def test_opening_another_query_resets_the_selection_but_not_the_lines(run):
    session = _session(run)
    session.select_image(0, 1)
    session.select(1)
    session.set_lines(False)

    session.next()

    assert session.selected == 0
    assert session.image_index == (0, 0, 0)
    assert not session.lines


def test_remove_takes_a_candidate_off_the_screen_and_selects_the_best_left(run):
    session = _session(run)
    session.remove(0)
    assert session.removed == {0}
    assert (session.selected, session.selected_image) == (1, "b1.jpg")
    # a removed candidate cannot be selected or accepted
    session.select(0)
    session.select_image(0, 1)
    assert session.selected == 1 and session.image_index == (0, 0, 0)
    with pytest.raises(ValueError, match="Candidate 1 is removed"):
        session.accept(0)
    assert read_decisions(run) == {}

    session.remove(2)  # not the selected one: the selection stays
    session.remove(5)  # not shown: ignored
    assert session.removed == {0, 2} and session.selected == 1


def test_with_every_candidate_removed_the_query_stands_alone(run):
    session = _session(run)
    for k in range(3):
        session.remove(k)
    assert session.selected is None and session.selected_image is None
    assert session.view().db_rect is None

    session.restore()
    assert session.removed == set()
    assert (session.selected, session.selected_image) == (0, "a1.jpg")


def test_restore_keeps_the_selection(run):
    session = _session(run)
    session.remove(0)
    session.select(2)
    session.restore()
    assert session.selected == 2


def test_removed_candidates_stay_removed_when_their_query_is_opened_again(run):
    # The removals are written, so "Search again" can leave them out
    session = _session(run)
    session.remove(0)
    session.next()
    assert session.removed == set() and session.selected == 0
    session.previous()
    assert session.removed == {0} and session.selected == 1
    # also in a new session on the same run folder
    again = _session(run)
    again.go_to(session.position)
    assert again.removed == {0}


def test_set_nr_candidates_skips_the_removed_ones(run):
    session = _session(run)
    session.remove(0)
    session.select(2)
    session.set_nr_candidates(2)
    # c left, a is removed: b is the best one on the screen
    assert session.selected == 1
    session.remove(1)
    session.set_nr_candidates(1)
    assert session.removed == {0} and session.selected is None


def test_nr_retrieved_images_counts_every_candidate_of_the_query(run):
    # a has three voted images, b and c one, d two; d is not shown
    assert _session(run).nr_retrieved_images == 7
    assert _session(run, nr_candidates=1).nr_retrieved_images == 7


def test_m_is_at_least_one(run):
    session = _session(run, m=0)
    assert session.m == 1
    session.set_m(40)
    assert session.m == 40
    session.set_m(-5)
    assert session.m == 1


# Three matches on a1.jpg, one on a2.jpg, two on b1.jpg, none on c1.jpg; the
# smallest distances are on a1 (10), b1 (20) and a2 (30)
MATCHES = _matches(
    [
        (10, "a", "a1.jpg"),
        (50, "a", "a1.jpg"),
        (60, "a", "a1.jpg"),
        (30, "a", "a2.jpg"),
        (20, "b", "b1.jpg"),
        (70, "b", "b1.jpg"),
    ]
)


@pytest.fixture
def matches_run(tmp_path):
    return _run(tmp_path, [_record("q.jpg", matches=MATCHES)], has_matches=True)


def test_image_counts_are_those_of_every_image_of_the_shown_candidates(matches_run):
    session = _session(matches_run, m=3)
    assert session.max_m == 6
    # (all matches, of the top 3) on a1, a2, a3 / b1 / c1
    assert session.image_counts() == [
        [(3, 1), (1, 1), (0, 0)],
        [(2, 1)],
        [(0, 0)],
    ]

    session.set_m(1)
    assert session.image_counts()[0] == [(3, 1), (1, 0), (0, 0)]
    assert session.image_counts()[1] == [(2, 0)]

    session.set_nr_candidates(1)
    assert len(session.image_counts()) == 1


def test_shares_are_those_of_every_candidate_of_the_query(matches_run):
    session = _session(matches_run, m=3, nr_candidates=1)
    # a, b, c and d, also the ones that are not shown
    assert session.image_shares() == [3, 1, 1, 2]
    assert sum(session.image_shares()) == session.nr_retrieved_images
    # the top 3 are on a1 (10), b1 (20) and a2 (30)
    assert session.match_shares() == ([2, 1, 0, 0], 3)

    session.set_m(100)  # more than the query has: all six of them
    assert session.match_shares() == ([4, 2, 0, 0], 6)


def test_matches_on_other_individuals_are_in_the_total_only(tmp_path):
    matches = _matches([(10, "a", "a1.jpg"), (20, "x", "x1.jpg"), (30, "x", "x2.jpg")])
    run = _run(
        tmp_path, [_record("q.jpg", candidates=(A,), matches=matches)], has_matches=True
    )
    assert _session(run).match_shares() == ([1], 3)


def test_candidate_colours_are_by_place_without_the_removed_ones(run):
    session = _session(run, nr_candidates=3)
    assert session.candidate_colors() == {
        "a": candidate_color(0),
        "b": candidate_color(1),
        "c": candidate_color(2),
    }
    session.remove(1)
    # c keeps its colour; b is drawn grey now
    colors = session.candidate_colors()
    assert colors == {"a": candidate_color(0), "c": candidate_color(2)}


def test_distances_are_all_of_the_query_with_the_limit_of_the_top_m(matches_run):
    session = _session(matches_run, m=3)
    distance, limit = session.distances()
    assert sorted(distance.tolist()) == [10, 20, 30, 50, 60, 70]
    assert limit == 30
    session.set_m(100)
    assert session.distances()[1] == 70


def test_without_a_matches_file_there_are_no_distances(run):
    assert _session(run).distances() is None


def test_without_a_matches_file_there_are_no_image_counts(run):
    session = _session(run)
    assert session.image_counts() is None
    assert session.match_shares() is None
    assert session.image_shares() == [3, 1, 1, 2]
    assert session.max_m == 0


def test_view_draws_the_query_and_the_selected_image(matches_run):
    loader = FakeLoader()
    session = _session(matches_run, load_image=loader)

    view = session.view()

    assert view.db_rect is not None
    assert view.query_rect.width == 60 * DEFAULT_SCALE
    # the query from the query folder, the other from the database folder
    run_dir = matches_run.run_dir
    assert loader.paths == [
        str(run_dir / "query" / "night" / "q.jpg"),
        str(run_dir / "db" / "a1.jpg"),
    ]


def test_view_without_a_matches_file_shows_the_images(run):
    view = _session(run).view()
    assert view.db_rect is not None


def test_view_follows_the_selected_image_and_the_lines(matches_run):
    session = _session(matches_run, m=6)
    with_lines = session.view()
    assert len(with_lines.lines) > 0

    session.set_lines(False)
    assert session.view().lines is None

    session.select_image(1, 0)  # b1.jpg has other matches than a1.jpg
    session.set_lines(True)
    other = session.view()
    assert not np.array_equal(other.lines.db_points, with_lines.lines.db_points)


def test_db_image_gives_an_image_of_the_database_folder(matches_run):
    loader = FakeLoader()
    session = _session(matches_run, load_image=loader)
    assert session.db_image("b1.jpg").shape == (40, 60)
    assert loader.paths == [str(matches_run.run_dir / "db" / "b1.jpg")]


def test_images_are_loaded_once_per_query(matches_run):
    loader = FakeLoader()
    session = _session(matches_run, load_image=loader)
    session.view()
    session.set_m(2)
    session.set_lines(False)
    session.view()
    assert len(loader.paths) == 2

    # another image is new, the ones seen before are not loaded again
    session.flip(1)
    session.view()
    assert loader.paths[2:] == [str(matches_run.run_dir / "db" / "a2.jpg")]
    session.flip(-1)
    session.view()
    session.db_image("a2.jpg")
    assert len(loader.paths) == 3


def test_images_of_a_left_query_are_not_kept(run):
    loader = FakeLoader()
    session = _session(run, load_image=loader)
    session.view()
    session.next()
    session.view()
    session.previous()
    session.view()
    # every query has the same database images here: loaded again each time
    assert len(loader.paths) == 6


def test_keypoints_are_marked_unless_switched_off(matches_run):
    session = _session(matches_run, m=6)
    assert session.keypoints
    with_keypoints = session.view().image
    session.set_keypoints(False)
    assert not session.keypoints
    without_keypoints = session.view().image
    assert not np.array_equal(without_keypoints, with_keypoints)
    # the lines are given without the marks too; without both the images
    # are plain
    assert len(session.view().lines) > 0
    session.set_lines(False)
    view = session.view()
    assert view.lines is None
    for rect in (view.query_rect, view.db_rect):
        crop = view.image[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width]
        assert (crop == 128).all()


def test_switches_stay_when_another_query_is_opened(run):
    session = _session(run)
    session.set_keypoints(False)
    session.set_image_mode(IMAGE_ORIGINAL)
    session.next()
    assert not session.keypoints
    assert session.image_mode == IMAGE_ORIGINAL


def test_image_mode_takes_the_images_from_its_loader(matches_run):
    colour, preprocessed, original = FakeLoader(), FakeLoader(), FakeLoader()
    session = _session(
        matches_run,
        load_image=colour,
        load_preprocessed=preprocessed,
        load_original=original,
    )
    assert session.image_mode == IMAGE_COLOUR
    session.view()
    assert len(colour.paths) == 2 and not preprocessed.paths and not original.paths

    session.set_image_mode(IMAGE_PREPROCESSED)
    session.view()
    assert preprocessed.paths == colour.paths

    session.set_image_mode(IMAGE_ORIGINAL)
    session.view()
    assert original.paths == colour.paths

    # each kind is loaded once per query; the small images are the colour ones
    session.set_image_mode(IMAGE_COLOUR)
    session.view()
    session.db_image("a1.jpg")
    assert len(colour.paths) == len(preprocessed.paths) == len(original.paths) == 2


def test_original_images_are_shown_at_the_same_height(matches_run):
    def original(path):
        # the query 4 times the preprocessed size, the database image 2 times
        size = 4 if "query" in path else 2
        return np.full((168 * size, 224 * size, 3), 128, dtype=np.uint8)

    session = _session(matches_run, load_original=original)
    session.set_image_mode(IMAGE_ORIGINAL)
    view = session.view()
    assert view.query_rect.height == view.db_rect.height == 672
    assert view.db_rect.width == 896


def test_unknown_image_mode_raises(run):
    with pytest.raises(ValueError, match="image mode"):
        _session(run).set_image_mode("sepia")


def test_a_missing_image_raises_what_the_loader_raises(run):
    def missing(path):
        raise FileNotFoundError(f"Image file not found at {path}")

    with pytest.raises(FileNotFoundError, match="q3.jpg"):
        _session(run, load_image=missing).view()


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------


def test_accept_writes_the_shown_candidate_to_the_log(run):
    session = _session(run)

    decision = session.accept(1)

    assert (decision.action, decision.chosen_id) == (ACTION_ACCEPT, "b")
    assert session.decision == decision
    assert session.is_decided and session.nr_decided == 1
    assert read_decisions(run) == {"q3.jpg": decision}


def test_accept_of_a_candidate_that_is_not_shown_is_refused(run):
    session = _session(run)
    # d is the fourth candidate of the query, but only three are shown
    with pytest.raises(ValueError, match="Candidate 4 is not shown"):
        session.accept(3)
    assert read_decisions(run) == {}


def test_new_and_unsure_are_written_to_the_log(run):
    session = _session(run)
    session.new(" stripes ")
    session.next()
    session.unsure()

    decisions = read_decisions(run)
    assert (decisions["q3.jpg"].action, decisions["q3.jpg"].chosen_id) == (
        ACTION_NEW,
        "stripes",
    )
    assert decisions["q2.jpg"].action == ACTION_UNSURE


def test_a_refused_name_writes_nothing_and_leaves_the_query_undecided(run):
    session = _session(run)
    with pytest.raises(ValueError, match="individual of the database"):
        session.new("a")
    assert not session.is_decided
    assert read_decisions(run) == {}


def test_a_decision_can_be_replaced(run):
    session = _session(run)
    session.accept(0)
    session.unsure()
    assert session.decision.action == ACTION_UNSURE
    assert session.nr_decided == 1


def test_new_names_are_the_names_given_so_far_once_each_and_sorted(run):
    session = _session(run)
    assert session.new_names() == []
    session.new("zed")
    session.next()
    session.new("anna")
    session.next()
    session.new("zed")
    session.next()
    session.accept(0)

    assert session.new_names() == ["anna", "zed"]
    # a session opened later offers them too
    assert _session(run).new_names() == ["anna", "zed"]


def test_nr_decided_counts_only_the_queries_of_the_queue(run):
    record_decision(run, "q1.jpg", ACTION_UNSURE)  # confidence 0.9
    record_decision(run, "q2.jpg", ACTION_UNSURE)  # confidence 0.2
    assert _session(run).nr_decided == 2
    assert _session(run, threshold=0.5).nr_decided == 1


# ---------------------------------------------------------------------------
# Undo
# ---------------------------------------------------------------------------


def _log_actions(run):
    with open(run.run_dir / "decisions.csv", newline="", encoding="utf-8") as f:
        return [row[2] for row in list(csv.reader(f))[1:]]


def test_nothing_to_undo_at_the_start(run):
    session = _session(run, threshold=0.7)  # the start values are no change
    assert session.undo_steps == []
    assert session.undo() is None


def test_undo_of_a_first_decision_clears_it_and_opens_its_query(run):
    session = _session(run)
    session.accept(1)
    session.next_undecided()
    assert session.record.query_image == "q2.jpg"

    assert session.undo() == "decision on q3.jpg (not reviewed again)"

    assert session.record.query_image == "q3.jpg"
    assert session.decision is None
    assert read_decisions(run) == {}
    assert _log_actions(run) == [ACTION_ACCEPT, ACTION_CLEAR]
    assert session.undo() is None


def test_undo_of_a_changed_decision_writes_the_one_before_again(run):
    session = _session(run)
    session.new("n1")
    session.accept(0)

    assert session.undo() == "last decision on q3.jpg"

    decision = read_decisions(run)["q3.jpg"]
    assert (decision.action, decision.chosen_id) == (ACTION_NEW, "n1")
    assert session.decision == decision
    session.undo()
    assert read_decisions(run) == {}


def test_undo_takes_a_removal_and_a_restore_back(run):
    session = _session(run)
    session.remove(0)
    session.remove(2)
    session.remove(2)  # already removed: no change
    assert session.selected == 1
    session.restore()
    session.restore()  # nothing removed: no change

    assert session.undo() == "removal or restore of candidates"
    assert session.removed == {0, 2}
    session.undo()
    assert (session.removed, session.selected) == ({0}, 1)
    session.undo()
    assert (session.removed, session.selected) == (set(), 0)
    assert session.undo() is None


def test_another_query_drops_the_removals_from_undo(run):
    session = _session(run)
    session.set_lines(False)
    session.remove(1)
    session.next()
    assert session.undo() == "matches on / off"
    assert session.lines
    assert session.removed == set()


def test_undo_takes_the_settings_back(run):
    session = _session(run)
    session.set_keypoints(False)
    session.set_image_mode(IMAGE_ORIGINAL)
    session.set_nr_candidates(2)
    session.set_m(5)
    session.set_m(8)  # M in a row: one change
    session.set_threshold(0.5)
    session.set_threshold(0.7)
    session.set_lines(True)  # no change

    assert session.undo() == "confidence filter"
    assert session.threshold is None
    assert session.undo() == "matches shown (M)"
    assert session.m == DEFAULT_M
    assert session.undo() == "number of candidates"
    assert session.nr_candidates == 3
    assert session.undo() == "images shown"
    assert session.image_mode == IMAGE_COLOUR
    assert session.undo() == "keypoints on / off"
    assert session.keypoints
    assert session.undo() is None


def test_view_settings_go_to_another_review_without_an_undo_step(run):
    """The GUI keeps them for the next review."""
    session = _session(run)
    session.set_keypoints(False)
    session.set_image_mode(IMAGE_ORIGINAL)
    session.set_m(8)
    view = session.view_settings()
    assert view == {
        "image_mode": IMAGE_ORIGINAL,
        "keypoints": False,
        "lines": True,
        "m": 8,
    }

    other = _session(run)
    other.restore_view(view)
    assert other.view_settings() == view
    assert other.undo() is None


@pytest.mark.parametrize(
    "view",
    [
        {"image_mode": "sepia", "keypoints": "no", "lines": 0, "m": 0},
        {"m": True},
        {"m": "8"},
        [],
        None,
    ],
)
def test_view_settings_that_do_not_fit_are_left_out(run, view):
    session = _session(run)
    before = session.view_settings()
    session.restore_view(view)
    assert session.view_settings() == before


def test_undo_keeps_the_order_of_decisions_and_settings(run):
    session = _session(run)
    session.unsure()
    session.next_undecided()
    session.set_m(3)
    assert session.undo() == "matches shown (M)"
    assert session.undo() == "decision on q3.jpg (not reviewed again)"


# ---------------------------------------------------------------------------
# Review status of the queries
# ---------------------------------------------------------------------------


def test_every_query_starts_not_reviewed(run):
    session = _session(run)
    assert {session.query_status(r) for r in session.queue} == {QUERY_NOT_REVIEWED}
    assert session.status_counts() == {
        QUERY_ACCEPTED: 0,
        QUERY_OTHER: 0,
        QUERY_KEPT: 0,
        QUERY_NEW: 0,
        QUERY_UNSURE: 0,
        QUERY_NOT_REVIEWED: 4,
    }
    assert list(session.status_counts()) == list(QUERY_STATUSES)


def test_status_follows_the_decision_and_splits_the_accepted_ones(run):
    session = _session(run)
    queue = session.queue  # q3, q2, q4, q1
    session.accept(0)  # q3: the prediction a
    session.go_to(1)
    session.accept(1)  # q2: b, another candidate
    session.go_to(2)
    session.new("n1")
    session.go_to(3)
    session.unsure()

    assert [session.query_status(r) for r in queue] == [
        QUERY_ACCEPTED,
        QUERY_OTHER,
        QUERY_NEW,
        QUERY_UNSURE,
    ]
    session.undo()
    assert session.query_status(queue[3]) == QUERY_NOT_REVIEWED


def test_status_counts_are_of_the_queue(run):
    session = _session(run)
    session.go_to(3)  # q1, 0.9
    session.unsure()
    session.set_threshold(0.5)
    assert session.status_counts()[QUERY_UNSURE] == 0
    assert sum(session.status_counts().values()) == len(session.queue) == 2


def test_query_preview_is_loaded_from_the_query_folder_every_time(run):
    loader = FakeLoader()
    session = _session(run, load_image=loader)
    record = session.queue[1]
    session.query_preview(record)
    session.query_preview(record)
    assert loader.paths[-2:] == [str(run.query_folder / record.query_path)] * 2


# ---------------------------------------------------------------------------
# The query's current ID
# ---------------------------------------------------------------------------

# The database of the runs below: a-d are the candidates, e and f are not
DATABASE_IDS = frozenset("abcdef")
DATABASE_IMAGES = {
    "a": ("a1.jpg", "a2.jpg", "a3.jpg"),
    "b": ("b1.jpg", "b2.jpg"),
    "c": ("c1.jpg",),
    "d": ("d1.jpg", "d2.jpg"),
    "e": ("e1.jpg", "e2.jpg", "e3.jpg"),
    "f": ("f1.jpg",),
}


def _labelled_run(tmp_path, query_ids, from_table=False, database=True, **kwargs):
    """One query per current ID, in the given order, confidence going up."""
    run = _run(
        tmp_path,
        [
            _record(f"q{i}.jpg", 0.1 * (i + 1), query_id=query_id, **kwargs)
            for i, query_id in enumerate(query_ids)
        ],
    )
    return replace(
        run,
        database_ids=DATABASE_IDS if database else None,
        id_images=DATABASE_IMAGES if database else None,
        query_labels_from_table=from_table,
    )


def _check(session):
    check = session.current_id(session.record)
    return None if check is None else (check.id, check.result, check.rank)


@pytest.mark.parametrize(
    "query_id, expected",
    [
        ("a", ("a", CURRENT_CORRECT, 0)),
        ("c", ("c", CURRENT_CANDIDATE, 2)),
        ("e", ("e", CURRENT_NOT_RETRIEVED, None)),
    ],
)
def test_current_id_is_compared_with_the_candidates(tmp_path, query_id, expected):
    assert _check(_session(_labelled_run(tmp_path, [query_id]))) == expected


@pytest.mark.parametrize("query_id", ["unknown", ""])
def test_a_query_without_a_label_has_no_current_id(tmp_path, query_id):
    session = _session(_labelled_run(tmp_path, [query_id], from_table=True))
    assert _check(session) is None


def test_a_filename_label_that_is_no_database_id_is_not_trusted(tmp_path):
    # IMG_0001_x.jpg gives the "ID" IMG
    assert _check(_session(_labelled_run(tmp_path, ["IMG"]))) is None


def test_a_filename_label_is_not_trusted_without_the_database(tmp_path):
    assert _check(_session(_labelled_run(tmp_path, ["a"], database=False))) is None


def test_a_table_label_that_is_no_database_id_is_not_in_the_database(tmp_path):
    session = _session(_labelled_run(tmp_path, ["z"], from_table=True))
    assert _check(session) == ("z", CURRENT_NOT_IN_DATABASE, None)


def test_a_table_label_without_the_database_is_trusted(tmp_path):
    session = _session(_labelled_run(tmp_path, ["z"], from_table=True, database=False))
    # Not known to be missing from the database
    assert _check(session) == ("z", CURRENT_NOT_RETRIEVED, None)


def test_current_id_among_the_shown_candidates_has_no_extra_card(tmp_path):
    session = _session(_labelled_run(tmp_path, ["b"]))
    assert session.extra_index is None
    assert [c.id for c in session.candidates] == ["a", "b", "c"]


def test_a_candidate_that_is_not_shown_gets_the_extra_card(tmp_path):
    session = _session(_labelled_run(tmp_path, ["d"]))  # 3 shown, d is the 4th
    assert session.extra_index == 3
    assert session.candidates[3] == D  # with its voted images
    assert session.images_of(3) == ("d1.jpg", "d2.jpg")


def test_extra_card_of_an_id_that_was_not_retrieved_has_its_images(tmp_path):
    matches = _matches([(5, "e", "e2.jpg"), (6, "e", "e3.jpg"), (7, "e", "e3.jpg")])
    session = _session(_labelled_run(tmp_path, ["e"], matches=matches))
    extra = session.candidates[session.extra_index]
    # The images with matches, most matches first, then the others
    assert extra.id == "e"
    assert extra.images == ("e3.jpg", "e2.jpg")
    assert math.isnan(extra.weight)
    assert session.images_of(session.extra_index) == ("e3.jpg", "e2.jpg", "e1.jpg")


def test_extra_card_without_matches_shows_its_images_at_once(tmp_path):
    session = _session(_labelled_run(tmp_path, ["e"]))
    k = session.extra_index
    assert session.candidates[k].images == ()
    assert session.images_of(k) == ("e1.jpg", "e2.jpg", "e3.jpg")
    assert session.expanded(k)


def test_no_extra_card_for_an_id_that_is_not_in_the_database(tmp_path):
    session = _session(_labelled_run(tmp_path, ["z"], from_table=True))
    assert session.extra_index is None


def test_no_extra_card_for_an_id_without_an_image_to_show(tmp_path):
    session = _session(_labelled_run(tmp_path, ["e"], database=False, from_table=True))
    assert session.extra_index is None


def test_extra_card_can_be_selected(tmp_path):
    session = _session(_labelled_run(tmp_path, ["e"]))
    for _ in range(3):
        session.select_next(1)
    assert session.selected == session.extra_index
    assert session.selected_image == "e1.jpg"


def test_extra_card_of_a_candidate_that_is_not_shown_can_be_accepted(tmp_path):
    session = _session(_labelled_run(tmp_path, ["d"]))
    assert session.can_accept(session.extra_index)
    assert session.accept(session.extra_index).chosen_id == "d"
    assert session.query_status(session.queue[0]) == QUERY_OTHER


def test_extra_card_of_an_id_that_was_not_retrieved_keeps_the_label(tmp_path):
    # The label is right, the run missed it
    session = _session(_labelled_run(tmp_path, ["e"]))
    assert session.can_accept(session.extra_index)
    decision = session.accept(session.extra_index)
    assert (decision.action, decision.chosen_id) == (ACTION_KEEP, "e")
    assert read_decisions(session.run)["q0.jpg"] == decision
    assert session.query_status(session.queue[0]) == QUERY_KEPT
    counts = session.status_counts()
    assert counts[QUERY_KEPT] == 1
    assert counts[QUERY_ACCEPTED] == counts[QUERY_OTHER] == 0
    # The prediction was wrong: top 1 and top N stay as they are
    accuracy = session.accuracy()
    assert (accuracy.nr_labelled, accuracy.top1, accuracy.top_n) == (1, 0, 0)


def test_kept_label_can_be_undone(tmp_path):
    session = _session(_labelled_run(tmp_path, ["e"]))
    session.accept(session.extra_index)
    session.undo()
    assert session.decision is None
    assert session.query_status(session.queue[0]) == QUERY_NOT_REVIEWED


def test_a_removed_extra_card_cannot_keep_the_label(tmp_path):
    session = _session(_labelled_run(tmp_path, ["e"]))
    session.remove(session.extra_index)
    with pytest.raises(ValueError, match="removed"):
        session.accept(session.extra_index)
    assert session.decision is None


def test_keep_of_a_retrieved_label_is_refused_in_a_rapid_run(tmp_path):
    session = _session(_labelled_run(tmp_path, ["c"]))
    with pytest.raises(ValueError, match="accepted, not kept"):
        session.keep()
    assert session.decision is None


def test_more_shown_candidates_turn_the_extra_card_into_a_candidate(tmp_path):
    session = _session(_labelled_run(tmp_path, ["d"]))
    session.select(3)
    session.remove(3)
    session.set_nr_candidates(4)
    assert session.extra_index is None
    assert [c.id for c in session.candidates] == ["a", "b", "c", "d"]
    # A removal belongs to the ID: d stays removed on its new card
    assert session.removed == {3}


def test_extra_card_shares_add_the_id_that_was_not_retrieved(tmp_path):
    matches = _matches([(5, "a", "a1.jpg"), (6, "e", "e2.jpg"), (7, "b", "b1.jpg")])
    session = _session(_labelled_run(tmp_path, ["e"], matches=matches), m=3)
    image_shares, match_shares, own = session.card_shares(session.extra_index)
    assert image_shares == [3, 1, 1, 2, 1]
    assert own == 4
    assert match_shares == ([1, 1, 0, 0, 1], 3)


def test_extra_card_of_a_candidate_points_at_its_share(tmp_path):
    session = _session(_labelled_run(tmp_path, ["d"]))
    image_shares, _, own = session.card_shares(session.extra_index)
    assert image_shares == [3, 1, 1, 2]
    assert own == 3


def test_extra_card_is_kept_per_query(tmp_path):
    run = _labelled_run(tmp_path, ["e", "a"])
    session = _session(run)
    assert session.extra_index == 3
    session.next()
    assert session.extra_index is None
    assert len(session.candidates) == 3


def test_accuracy_counts_the_current_ids_of_the_queue(tmp_path):
    run = _labelled_run(
        tmp_path, ["a", "b", "d", "e", "IMG", "unknown"], from_table=False
    )
    accuracy = _session(run).accuracy()
    # IMG is not trusted, unknown has no label: a, b, d and e are counted
    assert accuracy.nr_labelled == 4
    assert accuracy.top1 == 1
    assert (accuracy.n, accuracy.top_n) == (3, 2)
    assert accuracy.nr_not_in_database == 0


def test_accuracy_top_n_follows_the_shown_candidates(tmp_path):
    session = _session(_labelled_run(tmp_path, ["a", "d"]))
    session.set_nr_candidates(4)
    assert (session.accuracy().n, session.accuracy().top_n) == (4, 2)
    # More than the run wrote: N stays at what it wrote
    session.set_nr_candidates(9)
    assert session.accuracy().n == 4


def test_accuracy_leaves_out_ids_that_are_not_in_the_database(tmp_path):
    session = _session(_labelled_run(tmp_path, ["a", "z"], from_table=True))
    accuracy = session.accuracy()
    assert (accuracy.nr_labelled, accuracy.top1) == (1, 1)
    assert accuracy.nr_not_in_database == 1


def test_accuracy_follows_the_queue(tmp_path):
    session = _session(_labelled_run(tmp_path, ["e", "a"]), threshold=0.15)
    assert session.accuracy().nr_labelled == 1  # q1 (a, 0.2) is filtered out
