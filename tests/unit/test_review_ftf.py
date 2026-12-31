"""
Unit tests of the review of a FalseTagFinder run and of the log of
the removed candidates with "Search again": the decisions keep,
merge and remove, the queue of mismatches, the confirmed labels, and which
queries a search again searches without which IDs.

The runs are built directly, without the files of a run, as in
test_review_decisions.py and test_review_session.py.
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from rapid.modules.utils import STATUS_IDENTIFIED
from rapid.review.decisions import (
    ACTION_ACCEPT,
    ACTION_KEEP,
    ACTION_MERGE,
    ACTION_NEW,
    ACTION_REMOVE,
    ACTION_UNSURE,
    FTF_PROGRAM,
    export_labels,
    read_decisions,
    read_rejections,
    record_decision,
    record_rejection,
    search_again_exclusions,
)
from rapid.review.records import Candidate, ReviewRecord, ReviewRun
from rapid.review.session import (
    FTF_QUERY_STATUSES,
    QUERY_DEPENDS,
    QUERY_KEEP,
    QUERY_MERGED,
    QUERY_NOT_REVIEWED,
    QUERY_RELABELLED,
    QUERY_REMOVED,
    QUERY_STATUSES,
    ReviewSession,
)

pytestmark = pytest.mark.unit


def _candidate(animal_id):
    return Candidate(id=animal_id, weight=0.5, images=(f"{animal_id}_1.jpg",))


def _record(image, label, candidate_ids, confidence=0.5):
    return ReviewRecord(
        query_image=image,
        query_path=image,
        status=STATUS_IDENTIFIED,
        query_id=label,
        confidence=confidence,
        candidates=tuple(_candidate(i) for i in candidate_ids),
        copy_of="",
    )


def _run(tmp_path, records, program=FTF_PROGRAM, **kwargs):
    return ReviewRun(
        run_dir=tmp_path,
        program=program,
        query_folder=tmp_path / "db",
        db_folder=tmp_path / "db",
        has_matches=False,
        records=tuple(records),
        database_ids=frozenset({"a", "b", "c", "d"}),
        **kwargs,
    )


@pytest.fixture
def ftf_run(tmp_path):
    """Database images: a1 found itself (not in the review), a2 looks like b,
    b1 looks like c with b second, c1 looks like a (its label c not among
    the candidates)."""
    return _run(
        tmp_path,
        [
            _record("a1.jpg", "a", ["a", "b"], 0.9),
            _record("a2.jpg", "a", ["b", "a"], 0.8),
            _record("b1.jpg", "b", ["c", "b"], 0.7),
            _record("c1.jpg", "c", ["a", "d"], 0.6),
        ],
    )


def _session(run):
    return ReviewSession(run, load_image=lambda path: np.zeros((4, 6), np.uint8))


# ---------------------------------------------------------------------------
# Decisions log
# ---------------------------------------------------------------------------


def test_keep_merge_and_remove_are_written(ftf_run):
    record_decision(ftf_run, "a2.jpg", ACTION_KEEP, "a")
    record_decision(ftf_run, "b1.jpg", ACTION_MERGE, "c")
    record_decision(ftf_run, "c1.jpg", ACTION_REMOVE)
    decisions = read_decisions(ftf_run)
    assert [(d.action, d.chosen_id) for d in decisions.values()] == [
        (ACTION_KEEP, "a"),
        (ACTION_MERGE, "c"),
        (ACTION_REMOVE, ""),
    ]


@pytest.mark.parametrize(
    "image, action, chosen_id, message",
    [
        ("a2.jpg", ACTION_KEEP, "b", "keeps the current label"),
        ("a2.jpg", ACTION_MERGE, "a", "cannot be merged"),
        ("a2.jpg", ACTION_MERGE, "d", "cannot be merged"),
        ("a2.jpg", ACTION_REMOVE, "a", "has no ID"),
    ],
)
def test_refused_ftf_decisions(ftf_run, image, action, chosen_id, message):
    with pytest.raises(ValueError, match=message):
        record_decision(ftf_run, image, action, chosen_id)
    assert read_decisions(ftf_run) == {}


@pytest.mark.parametrize(
    "action, chosen_id", [(ACTION_MERGE, "b"), (ACTION_REMOVE, "")]
)
def test_ftf_decisions_are_refused_in_a_rapid_run(tmp_path, action, chosen_id):
    run = _run(tmp_path, [_record("q.jpg", "a", ["b", "a"])], program="RAPID")
    with pytest.raises(ValueError, match="only for a FalseTagFinder run"):
        record_decision(run, "q.jpg", action, chosen_id)


def test_keep_of_a_retrieved_label_is_refused_in_a_rapid_run(tmp_path):
    # Keep in a RAPID run is only for a label the run did not retrieve;
    # a retrieved one is accepted
    run = _run(tmp_path, [_record("q.jpg", "a", ["b", "a"])], program="RAPID")
    with pytest.raises(ValueError, match="accepted, not kept"):
        record_decision(run, "q.jpg", ACTION_KEEP, "a")


def test_export_has_every_decision_that_gives_an_id(ftf_run, tmp_path):
    record_decision(ftf_run, "a2.jpg", ACTION_KEEP, "a")
    record_decision(ftf_run, "b1.jpg", ACTION_ACCEPT, "c")
    record_decision(ftf_run, "c1.jpg", ACTION_REMOVE)
    out = tmp_path / "labels.csv"
    assert export_labels(ftf_run, out) == 2
    assert out.read_text().splitlines()[1:] == ["a2.jpg,a,a2.jpg", "b1.jpg,c,b1.jpg"]


# ---------------------------------------------------------------------------
# The FalseTagFinder review
# ---------------------------------------------------------------------------


def test_queue_has_only_the_mismatches(ftf_run):
    session = _session(ftf_run)
    assert session.is_ftf and session.statuses == FTF_QUERY_STATUSES
    assert sorted(r.query_image for r in session.queue) == [
        "a2.jpg",
        "b1.jpg",
        "c1.jpg",
    ]


def test_confirmed_mismatch_is_left_out_while_its_prediction_stays(ftf_run):
    run = replace(
        ftf_run,
        confirmed={"a2.jpg": ("a", "b"), "b1.jpg": ("b", "d")},
    )
    session = _session(run)
    # a2 was confirmed with the same prediction b; b1 with another one
    assert "a2.jpg" not in [r.query_image for r in session.queue]
    assert "b1.jpg" in [r.query_image for r in session.queue]
    assert session.nr_confirmed == 1


def test_using_the_current_id_keeps_the_label(ftf_run):
    session = _session(ftf_run)
    session.go_to([r.query_image for r in session.queue].index("b1.jpg"))
    k = [c.id for c in session.candidates].index("b")
    assert session.accept(k).action == ACTION_KEEP
    assert session.query_status(session.run.records[2]) == QUERY_KEEP


def test_the_extra_card_of_the_current_label_can_keep_it(ftf_run):
    session = _session(replace(ftf_run, id_images={"c": ("c_1.jpg",)}))
    session.go_to([r.query_image for r in session.queue].index("c1.jpg"))
    extra = session.extra_index
    assert session.candidates[extra].id == "c"
    assert session.can_accept(extra)
    assert session.accept(extra).action == ACTION_KEEP


def test_extra_card_without_another_image_is_shown_but_never_selected(ftf_run):
    # The query is the only database image of its label: the card has no image
    # to compare, and Down used to go to it and raised an IndexError
    session = _session(replace(ftf_run, id_images={"c": ("c1.jpg",)}))
    session.go_to([r.query_image for r in session.queue].index("c1.jpg"))
    extra = session.extra_index
    assert [c.id for c in session.candidates] == ["a", "d", "c"]
    assert session.images_of(extra) == ()
    assert not session.can_select(extra)
    for _ in range(3):
        session.select_next(1)
    assert session.selected == 1
    session.select(extra)
    assert session.selected == 1
    # With every candidate removed nothing is compared
    session.remove(0)
    session.remove(1)
    assert session.selected is None and session.selected_image is None
    # It can still keep the label
    assert session.accept(extra).action == ACTION_KEEP


def test_fewer_shown_candidates_do_not_select_the_extra_card(ftf_run):
    # The extra card takes the place of the selected 2nd candidate d: the
    # prediction is selected, not the card without an image
    session = _session(replace(ftf_run, id_images={"c": ("c1.jpg",)}))
    session.go_to([r.query_image for r in session.queue].index("c1.jpg"))
    session.select_next(1)
    session.set_nr_candidates(1)
    assert [c.id for c in session.candidates] == ["a", "c"]
    assert session.selected == 0
    assert session.selected_image == "a_1.jpg"
    session.undo()
    assert session.selected_image == "a_1.jpg"


def test_relabel_merge_and_remove_statuses(ftf_run):
    session = _session(ftf_run)
    by_image = {r.query_image: r for r in session.run.records}
    queue = [r.query_image for r in session.queue]
    session.go_to(queue.index("a2.jpg"))
    session.accept(0)  # b
    session.go_to(queue.index("b1.jpg"))
    session.merge(0)  # c
    session.go_to(queue.index("c1.jpg"))
    session.remove_image()
    assert session.query_status(by_image["a2.jpg"]) == QUERY_RELABELLED
    assert session.query_status(by_image["b1.jpg"]) == QUERY_MERGED
    assert session.query_status(by_image["c1.jpg"]) == QUERY_REMOVED
    counts = session.status_counts()
    assert list(counts) == list(FTF_QUERY_STATUSES)
    assert counts[QUERY_NOT_REVIEWED] == 0


def test_a_rapid_run_keeps_its_statuses(tmp_path):
    run = _run(tmp_path, [_record("q.jpg", "a", ["b", "a"])], program="RAPID")
    session = _session(run)
    assert not session.is_ftf and session.statuses == QUERY_STATUSES
    assert session.accept(1).action == ACTION_ACCEPT


# ---------------------------------------------------------------------------
# Removed candidates and "Search again"
# ---------------------------------------------------------------------------


@pytest.fixture
def rapid_run(tmp_path):
    return _run(
        tmp_path,
        [
            _record("q1.jpg", "unknown", ["a", "b", "c"]),
            _record("q2.jpg", "unknown", ["b", "a"]),
            _record("q3.jpg", "unknown", ["c", "d"]),
        ],
        program="RAPID",
    )


def test_rejections_are_read_back_and_restored(rapid_run):
    record_rejection(rapid_run, "q1.jpg", "a")
    record_rejection(rapid_run, "q1.jpg", "b")
    record_rejection(rapid_run, "q1.jpg", "a", rejected=False)
    record_rejection(rapid_run, "q2.jpg", "b")
    assert read_rejections(rapid_run) == {"q1.jpg": ("b",), "q2.jpg": ("b",)}


def test_session_writes_its_removals(rapid_run):
    session = _session(rapid_run)
    session.remove(0)
    assert read_rejections(rapid_run) == {session.record.query_image: ("a",)}
    session.restore()
    assert read_rejections(rapid_run) == {}


def test_search_again_takes_the_queries_with_removals_and_no_id(rapid_run):
    record_rejection(rapid_run, "q1.jpg", "a")
    record_rejection(rapid_run, "q2.jpg", "b")
    record_rejection(rapid_run, "q3.jpg", "c")
    record_decision(rapid_run, "q2.jpg", ACTION_ACCEPT, "a")  # has an ID now
    record_decision(rapid_run, "q3.jpg", ACTION_NEW, "zz")  # has an ID now
    assert search_again_exclusions(rapid_run) == {"q1.jpg": ("a",)}


def test_search_again_keeps_the_ids_its_earlier_search_left_out(rapid_run):
    run = replace(rapid_run, excluded={"q1.jpg": ("x",), "q2.jpg": ("y",)})
    record_rejection(run, "q1.jpg", "a")
    # q2 has no removal in this run: it is not searched again
    assert search_again_exclusions(run) == {"q1.jpg": ("a", "x")}


def test_an_unsure_query_is_searched_again(rapid_run):
    record_rejection(rapid_run, "q1.jpg", "a")
    record_decision(rapid_run, "q1.jpg", ACTION_UNSURE)
    assert search_again_exclusions(rapid_run) == {"q1.jpg": ("a",)}


def test_confidence_nan_queries_are_in_the_ftf_queue(tmp_path):
    run = _run(tmp_path, [_record("x.jpg", "a", ["b", "a"], math.nan)])
    assert len(_session(run).queue) == 1


# ---------------------------------------------------------------------------
# Confused pairs and flags that depend on a decision
# ---------------------------------------------------------------------------


def _mismatch(image, label, predicted, top_image, confidence=0.5):
    """A database image predicted as ``predicted``, mostly from
    ``top_image``; its label is the second candidate."""
    return ReviewRecord(
        query_image=image,
        query_path=image,
        status=STATUS_IDENTIFIED,
        query_id=label,
        confidence=confidence,
        candidates=(
            Candidate(id=predicted, weight=0.6, images=(top_image,)),
            Candidate(id=label, weight=0.4, images=(f"{label}_x.jpg",)),
        ),
        copy_of="",
    )


@pytest.fixture
def chained_run(tmp_path):
    """As the frog test folder: w.jpg (an image of b) is labelled c, so the
    b images b1, b2 are predicted as c from w.jpg; a1 is another pair."""
    return _run(
        tmp_path,
        [
            _mismatch("a1.jpg", "a", "d", "d1.jpg", 0.1),
            _mismatch("b1.jpg", "b", "c", "w.jpg", 0.2),
            _mismatch("b2.jpg", "b", "c", "w.jpg", 0.3),
            _mismatch("w.jpg", "c", "b", "b1.jpg", 0.9),
        ],
    )


def test_queue_is_grouped_by_confused_pair_with_the_likely_cause_first(
    chained_run,
):
    session = _session(chained_run)
    assert [r.query_image for r in session.queue] == [
        "w.jpg",  # b1 and b2 were predicted from it
        "b1.jpg",
        "b2.jpg",
        "a1.jpg",
    ]
    assert session.groups() == [0, 0, 0, 1]
    assert session.pair_text(session.queue[1]) == "b ↔ c · 2 of 3"


def test_queue_has_the_highest_confidence_first(tmp_path):
    # A confident mismatch is the likelier wrong label. Within a group
    # the highest confidence first; of two groups of the same size, the one
    # with the most confident mismatch (lowest first would start with a1).
    run = _run(
        tmp_path,
        [
            _mismatch("a1.jpg", "a", "b", "b_x.jpg", 0.1),
            _mismatch("a2.jpg", "a", "b", "b_y.jpg", 0.4),
            _mismatch("c1.jpg", "c", "d", "d_x.jpg", 0.3),
            _mismatch("c2.jpg", "c", "d", "d_y.jpg", 0.9),
        ],
    )
    session = _session(run)
    assert [r.query_image for r in session.queue] == [
        "c2.jpg",
        "c1.jpg",
        "a2.jpg",
        "a1.jpg",
    ]


def test_mismatch_without_a_confidence_comes_first(tmp_path):
    run = _run(
        tmp_path,
        [
            _mismatch("a1.jpg", "a", "b", "b_x.jpg", 0.9),
            _mismatch("a2.jpg", "a", "b", "b_y.jpg", math.nan),
        ],
    )
    session = _session(run)
    assert [r.query_image for r in session.queue] == ["a2.jpg", "a1.jpg"]


def test_relabelling_the_cause_marks_the_flags_it_caused(chained_run):
    session = _session(chained_run)
    assert session.record.query_image == "w.jpg"
    assert session.nr_depending == 0
    session.accept(0)  # w.jpg is b
    b1, b2 = session.queue[1], session.queue[2]
    for record in (b1, b2):
        assert session.query_status(record) == QUERY_DEPENDS
        dependency = session.dependency(record)
        assert (dependency.image, dependency.new_id) == ("w.jpg", "b")
        assert "now relabelled to b" in dependency.text
    assert session.nr_depending == 2
    # the next undecided query skips them
    session.next_undecided()
    assert session.record.query_image == "a1.jpg"
    # undo takes the marks back
    session.undo()
    assert session.nr_depending == 0
    assert session.query_status(b1) == QUERY_NOT_REVIEWED


def test_a_decided_flag_is_not_marked(chained_run):
    session = _session(chained_run)
    session.go_to(1)
    session.keep()  # b1: label b correct
    session.go_to(0)
    session.remove_image()  # w.jpg out of the database
    assert session.dependency(session.queue[1]) is None
    assert "now removed" in session.dependency(session.queue[2]).text


def test_merging_an_id_marks_the_flags_of_both_ids(tmp_path):
    run = _run(
        tmp_path,
        [
            _mismatch("a1.jpg", "a", "b", "b1.jpg", 0.1),
            _mismatch("a2.jpg", "a", "b", "b1.jpg", 0.2),
            _mismatch("c1.jpg", "c", "a", "a3.jpg", 0.3),
            _record("a3.jpg", "a", ["a"]),
        ],
    )
    session = _session(run)
    session.go_to([r.query_image for r in session.queue].index("a1.jpg"))
    session.merge(0)  # a is b
    by_image = {r.query_image: r for r in session.queue}
    own = session.dependency(by_image["a2.jpg"])
    assert own.own_label and own.new_id == "b" and own.decided_on == "a1.jpg"
    other = session.dependency(by_image["c1.jpg"])
    assert not other.own_label and other.image == "a3.jpg"


def test_a_rapid_run_has_no_pairs_or_marks(rapid_run):
    session = _session(rapid_run)
    assert session.groups() == [0, 1, 2]
    assert session.pair_text(session.record) == ""
    assert session.dependency(session.record) is None
