"""
Unit tests for ``rapid.review.decisions`` (the decisions log).

The log only needs the run folder and the records of a loaded run, so the
runs here are built directly, without the files of a run. The export is also
tested on a real run folder in tests/integration/test_query_flow.py.
"""

import csv
import math
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from rapid.modules.utils import (
    STATUS_FEW_KEYPOINTS,
    STATUS_IDENTIFIED,
    STATUS_IN_DATABASE,
    STATUS_UNREADABLE,
)
from rapid.review.decisions import (
    ACTION_ACCEPT,
    ACTION_CLEAR,
    ACTION_KEEP,
    ACTION_NEW,
    ACTION_UNSURE,
    DECISION_COLUMNS,
    DECISIONS_FILE,
    Decision,
    export_labels,
    read_decisions,
    record_decision,
)
from rapid.review.records import Candidate, ReviewRecord, ReviewRun

pytestmark = pytest.mark.unit

NOW = datetime(2026, 12, 8, 10, 0, 0, tzinfo=timezone(timedelta(hours=1)))


def _record(query_image, candidate_ids=(), status=STATUS_IDENTIFIED):
    """A query with the given candidates, best first. Its file is in the
    subfolder night/ of the query folder."""
    return ReviewRecord(
        query_image=query_image,
        query_path=f"night/{query_image}",
        status=status,
        query_id="unknown",
        confidence=0.9 if candidate_ids else math.nan,
        candidates=tuple(Candidate(id=i, weight=0.5, images=()) for i in candidate_ids),
        copy_of="",
    )


def _run(run_dir, records):
    return ReviewRun(
        run_dir=run_dir,
        program="RAPID",
        query_folder=run_dir / "query",
        db_folder=run_dir / "db",
        has_matches=False,
        records=tuple(records),
    )


@pytest.fixture
def run(tmp_path):
    return _run(
        tmp_path,
        [
            _record("a.jpg", ["007", "z2"]),
            _record("b.jpg", ["z2"]),
            _record("c.jpg", ["z3", "007"]),
            _record("f.jpg", status=STATUS_FEW_KEYPOINTS),
            _record("g.jpg", status=STATUS_UNREADABLE),
            _record("h.jpg", status=STATUS_IN_DATABASE),
        ],
    )


def _file_rows(run):
    with open(run.run_dir / DECISIONS_FILE, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def test_accepting_the_prediction_writes_its_row(run):
    decision = record_decision(run, "a.jpg", ACTION_ACCEPT, "007", now=NOW)

    expected = Decision("a.jpg", "007", "accept", "007", "2026-12-08T10:00:00+01:00")
    assert decision == expected
    assert _file_rows(run) == [
        list(DECISION_COLUMNS),
        ["a.jpg", "007", "accept", "007", "2026-12-08T10:00:00+01:00"],
    ]


def test_columns_of_the_file():
    assert DECISION_COLUMNS == (
        "query_image",
        "predicted_id",
        "action",
        "chosen_id",
        "timestamp",
    )


def test_accepting_another_candidate_keeps_the_prediction_in_its_column(run):
    decision = record_decision(run, "a.jpg", ACTION_ACCEPT, "z2", now=NOW)

    assert (decision.predicted_id, decision.chosen_id) == ("007", "z2")


def test_new_individual_gets_the_given_name(run):
    decision = record_decision(run, "a.jpg", ACTION_NEW, " z99 ", now=NOW)

    assert (decision.action, decision.chosen_id) == ("new", "z99")


def test_two_queries_can_get_the_same_new_name(run):
    record_decision(run, "a.jpg", ACTION_NEW, "z99", now=NOW)
    record_decision(run, "b.jpg", ACTION_NEW, "z99", now=NOW)

    assert [d.chosen_id for d in read_decisions(run).values()] == ["z99", "z99"]


def test_unsure_has_no_id(run):
    decision = record_decision(run, "a.jpg", ACTION_UNSURE, now=NOW)

    assert (decision.action, decision.chosen_id) == ("unsure", "")


def test_every_action_is_appended_with_one_header(run):
    record_decision(run, "a.jpg", ACTION_ACCEPT, "007", now=NOW)
    record_decision(run, "b.jpg", ACTION_UNSURE, now=NOW)
    record_decision(run, "a.jpg", ACTION_NEW, "z99", now=NOW)

    rows = _file_rows(run)
    assert rows[0] == list(DECISION_COLUMNS)
    assert [(r[0], r[2]) for r in rows[1:]] == [
        ("a.jpg", "accept"),
        ("b.jpg", "unsure"),
        ("a.jpg", "new"),
    ]


def test_default_timestamp_is_the_current_local_time_with_its_offset(run):
    before = datetime.now().astimezone().replace(microsecond=0)
    decision = record_decision(run, "a.jpg", ACTION_UNSURE)

    written = datetime.fromisoformat(decision.timestamp)
    assert written.utcoffset() is not None
    assert before <= written <= datetime.now().astimezone()


def test_given_time_keeps_its_offset_on_any_machine(run):
    # +05:45 is not the machine's zone (CI runs on UTC, the developer on CET).
    nepal = timezone(timedelta(hours=5, minutes=45))
    now = datetime(2026, 12, 8, 10, 0, 0, tzinfo=nepal)
    decision = record_decision(run, "a.jpg", ACTION_UNSURE, now=now)

    assert decision.timestamp == "2026-12-08T10:00:00+05:45"


def test_ids_stay_text(run):
    record_decision(run, "a.jpg", ACTION_ACCEPT, "007", now=NOW)

    assert read_decisions(run)["a.jpg"].chosen_id == "007"


def test_name_with_a_comma_and_non_ascii_letters_is_read_back(run):
    record_decision(run, "a.jpg", ACTION_NEW, "Zsófi, the 2nd", now=NOW)

    assert read_decisions(run)["a.jpg"].chosen_id == "Zsófi, the 2nd"


# ---------------------------------------------------------------------------
# Refused actions: nothing is written
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query_image, action, chosen_id, message",
    [
        ("x.jpg", ACTION_UNSURE, "", "not a query of the run"),
        ("f.jpg", ACTION_UNSURE, "", "only identified"),
        ("g.jpg", ACTION_UNSURE, "", "only identified"),
        ("h.jpg", ACTION_ACCEPT, "z2", "only identified"),
        ("a.jpg", "reject", "", "Unknown action"),
        ("a.jpg", ACTION_ACCEPT, "z3", "not one of its candidates"),
        ("a.jpg", ACTION_ACCEPT, "", "not one of its candidates"),
        ("a.jpg", ACTION_NEW, "", "needs a name"),
        ("a.jpg", ACTION_NEW, "  ", "needs a name"),
        ("a.jpg", ACTION_NEW, "unknown", "needs a name"),
        ("a.jpg", ACTION_NEW, "z2", "individual of the database"),
        # z3 is a candidate of another query only
        ("a.jpg", ACTION_NEW, "z3", "individual of the database"),
        ("a.jpg", ACTION_UNSURE, "007", "has no ID"),
        ("a.jpg", ACTION_CLEAR, "007", "has no ID"),
        ("g.jpg", ACTION_CLEAR, "", "only identified"),
    ],
)
def test_refused_action_raises_and_writes_nothing(
    run, query_image, action, chosen_id, message
):
    with pytest.raises(ValueError, match=message):
        record_decision(run, query_image, action, chosen_id, now=NOW)

    assert not (run.run_dir / DECISIONS_FILE).exists()


def test_new_name_that_is_another_id_of_the_database_is_refused(run):
    """With the database bundle on this computer the run has every
    ID of the database, not only the candidates."""
    from dataclasses import replace

    run = replace(run, database_ids=frozenset({"007", "z2", "z3", "z9"}))

    with pytest.raises(ValueError, match="'z9' is an individual of the database"):
        record_decision(run, "a.jpg", ACTION_NEW, "z9", now=NOW)
    assert not (run.run_dir / DECISIONS_FILE).exists()

    assert record_decision(run, "a.jpg", ACTION_NEW, "z10", now=NOW).chosen_id == "z10"


def test_without_the_database_ids_only_the_candidates_are_refused(run):
    assert run.database_ids is None  # a run folder from another computer
    assert record_decision(run, "a.jpg", ACTION_NEW, "z9", now=NOW).chosen_id == "z9"


# ---------------------------------------------------------------------------
# Reading: the resume
# ---------------------------------------------------------------------------


def test_run_without_a_log_has_no_decisions(run):
    assert read_decisions(run) == {}


def test_decisions_are_read_back_as_they_were_written(run):
    written = [
        record_decision(run, "a.jpg", ACTION_ACCEPT, "z2", now=NOW),
        record_decision(run, "b.jpg", ACTION_UNSURE, now=NOW),
        record_decision(run, "c.jpg", ACTION_NEW, "z99", now=NOW),
    ]

    assert read_decisions(run) == {d.query_image: d for d in written}


def test_last_action_on_a_query_counts(run):
    record_decision(run, "a.jpg", ACTION_ACCEPT, "007", now=NOW)
    record_decision(run, "b.jpg", ACTION_UNSURE, now=NOW)
    last = record_decision(run, "a.jpg", ACTION_NEW, "z99", now=NOW)

    decisions = read_decisions(run)

    assert decisions["a.jpg"] == last
    assert list(decisions) == ["a.jpg", "b.jpg"]


def test_clear_takes_the_decision_of_a_query_back(run):
    """The undo of a query's only decision."""
    record_decision(run, "a.jpg", ACTION_ACCEPT, "007", now=NOW)
    record_decision(run, "b.jpg", ACTION_UNSURE, now=NOW)
    cleared = record_decision(run, "a.jpg", ACTION_CLEAR, now=NOW)

    assert (cleared.action, cleared.chosen_id) == (ACTION_CLEAR, "")
    assert list(read_decisions(run)) == ["b.jpg"]
    assert _file_rows(run)[-1] == ["a.jpg", "007", "clear", "", NOW.isoformat()]

    # a decision after the clear counts again, as the latest first action
    again = record_decision(run, "a.jpg", ACTION_UNSURE, now=NOW)
    assert read_decisions(run) == {
        "b.jpg": read_decisions(run)["b.jpg"],
        "a.jpg": again,
    }
    assert list(read_decisions(run)) == ["b.jpg", "a.jpg"]


def test_export_leaves_out_a_cleared_query(run, tmp_path):
    record_decision(run, "a.jpg", ACTION_ACCEPT, "007", now=NOW)
    record_decision(run, "a.jpg", ACTION_CLEAR, now=NOW)
    rows, count = _exported(run, tmp_path)
    assert (rows, count) == ([["image_id", "identity", "path"]], 0)


def test_log_of_another_run_raises_also_for_a_cleared_query(run, tmp_path):
    record_decision(run, "a.jpg", ACTION_ACCEPT, "007", now=NOW)
    record_decision(run, "a.jpg", ACTION_CLEAR, now=NOW)
    other = _run(tmp_path, [_record("b.jpg", ["z2"])])

    with pytest.raises(ValueError, match="not from the same run"):
        read_decisions(other)


def test_review_is_resumed_on_a_newly_loaded_run(run):
    record_decision(run, "a.jpg", ACTION_ACCEPT, "007", now=NOW)
    again = _run(run.run_dir, run.records)

    record_decision(again, "b.jpg", ACTION_UNSURE, now=NOW)

    assert list(read_decisions(again)) == ["a.jpg", "b.jpg"]
    assert len(_file_rows(again)) == 3  # one header


def test_log_of_another_run_raises(run, tmp_path):
    record_decision(run, "a.jpg", ACTION_ACCEPT, "007", now=NOW)
    other = _run(tmp_path, [_record("b.jpg", ["z2"])])

    with pytest.raises(ValueError, match="not from the same run"):
        read_decisions(other)


def test_log_without_a_column_raises(run):
    (run.run_dir / DECISIONS_FILE).write_text(
        "query_image,action\na.jpg,unsure\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="no column predicted_id, chosen_id"):
        read_decisions(run)


def test_log_with_an_unknown_action_raises(run):
    record_decision(run, "a.jpg", ACTION_UNSURE, now=NOW)
    with open(run.run_dir / DECISIONS_FILE, "a", encoding="utf-8") as f:
        f.write("b.jpg,z2,reject,,2026-12-08T10:00:00+01:00\n")

    with pytest.raises(ValueError, match="line 3: unknown action 'reject'"):
        read_decisions(run)


# ---------------------------------------------------------------------------
# Label export
# ---------------------------------------------------------------------------


def _exported(run, tmp_path):
    """The rows of the exported table, header first, and the returned count."""
    out_path = tmp_path / "labels.csv"
    count = export_labels(run, out_path)
    with open(out_path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f)), count


def test_export_has_the_accepted_and_the_new_queries(run, tmp_path):
    record_decision(run, "a.jpg", ACTION_ACCEPT, "z2", now=NOW)
    record_decision(run, "c.jpg", ACTION_NEW, "z99", now=NOW)

    rows, count = _exported(run, tmp_path)

    assert rows == [
        ["image_id", "identity", "path"],
        ["a.jpg", "z2", "night/a.jpg"],
        ["c.jpg", "z99", "night/c.jpg"],
    ]
    assert count == 2


def test_export_leaves_out_unsure_and_undecided_queries(run, tmp_path):
    record_decision(run, "a.jpg", ACTION_UNSURE, now=NOW)
    record_decision(run, "b.jpg", ACTION_ACCEPT, "z2", now=NOW)
    # c.jpg has no decision; f, g and h were skipped by the run

    rows, _ = _exported(run, tmp_path)

    assert [r[0] for r in rows[1:]] == ["b.jpg"]


def test_export_uses_the_last_decision_of_a_query(run, tmp_path):
    record_decision(run, "a.jpg", ACTION_ACCEPT, "007", now=NOW)
    record_decision(run, "b.jpg", ACTION_ACCEPT, "z2", now=NOW)
    record_decision(run, "a.jpg", ACTION_NEW, "z99", now=NOW)
    record_decision(run, "b.jpg", ACTION_UNSURE, now=NOW)

    rows, _ = _exported(run, tmp_path)

    assert rows[1:] == [["a.jpg", "z99", "night/a.jpg"]]


def test_export_is_in_the_order_of_the_predictions(run, tmp_path):
    for query_image in ("c.jpg", "a.jpg", "b.jpg"):
        record_decision(run, query_image, ACTION_NEW, "z99", now=NOW)

    rows, _ = _exported(run, tmp_path)

    assert [r[0] for r in rows[1:]] == ["a.jpg", "b.jpg", "c.jpg"]


def test_export_without_decisions_has_only_the_header(run, tmp_path):
    rows, count = _exported(run, tmp_path)

    assert rows == [["image_id", "identity", "path"]]
    assert count == 0


def test_export_overwrites_an_earlier_export(run, tmp_path):
    record_decision(run, "a.jpg", ACTION_ACCEPT, "007", now=NOW)
    record_decision(run, "b.jpg", ACTION_ACCEPT, "z2", now=NOW)
    _exported(run, tmp_path)
    record_decision(run, "b.jpg", ACTION_UNSURE, now=NOW)

    rows, _ = _exported(run, tmp_path)

    assert [r[0] for r in rows[1:]] == ["a.jpg"]


# ---------------------------------------------------------------------------
# Keep in a RAPID run: a label the run did not retrieve
# ---------------------------------------------------------------------------


def _labelled(tmp_path, query_id, database_ids=frozenset({"a", "b", "e"}), table=False):
    """A RAPID run of one query with the label ``query_id`` and the
    candidates a and b."""
    record = replace(_record("q.jpg", ["a", "b"]), query_id=query_id)
    return replace(
        _run(tmp_path, [record]),
        database_ids=database_ids,
        query_labels_from_table=table,
    )


def test_keep_of_a_label_that_was_not_retrieved_is_written(tmp_path):
    run = _labelled(tmp_path, "e")
    decision = record_decision(run, "q.jpg", ACTION_KEEP, "e", now=NOW)
    assert (decision.predicted_id, decision.action, decision.chosen_id) == (
        "a",
        "keep",
        "e",
    )
    assert read_decisions(run)["q.jpg"] == decision


def test_export_gives_a_kept_query_its_label(tmp_path):
    run = _labelled(tmp_path, "e")
    record_decision(run, "q.jpg", ACTION_KEEP, "e", now=NOW)
    rows, count = _exported(run, tmp_path)
    assert rows == [["image_id", "identity", "path"], ["q.jpg", "e", "night/q.jpg"]]
    assert count == 1


def test_keep_of_a_table_label_without_the_database_is_written(tmp_path):
    # As in the review: a table label is trusted when the database is not known
    run = _labelled(tmp_path, "z", database_ids=None, table=True)
    assert record_decision(run, "q.jpg", ACTION_KEEP, "z").chosen_id == "z"


@pytest.mark.parametrize(
    "query_id, chosen_id, database_ids, message",
    [
        ("e", "a", frozenset({"a", "b", "e"}), "keeps the current label"),
        ("b", "b", frozenset({"a", "b", "e"}), "accepted, not kept"),
        ("z", "z", frozenset({"a", "b", "e"}), "not an ID of the database"),
        # a filename label is trusted only when the database is known
        ("e", "e", None, "not an ID of the database"),
        ("unknown", "unknown", frozenset({"a", "b", "e"}), "needs a current label"),
    ],
)
def test_refused_keep_in_a_rapid_run(
    tmp_path, query_id, chosen_id, database_ids, message
):
    run = _labelled(tmp_path, query_id, database_ids=database_ids)
    with pytest.raises(ValueError, match=message):
        record_decision(run, "q.jpg", ACTION_KEEP, chosen_id)
    assert read_decisions(run) == {}
