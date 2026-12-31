"""
Unit tests of the label corrections of a FalseTagFinder review
(corrections.corrected_labels, corrected_exclusions, corrected_rows) and
of the database
overview (db_overview). Applying the corrections to a real bundle is
tested in tests/integration/test_label_check.py.
"""

import numpy as np
import pandas as pd
import pytest

from rapid.modules.corrections import (
    EXCLUDED_COLUMNS,
    EXCLUDED_FILE,
    corrected_exclusions,
    corrected_labels,
    corrected_rows,
    read_excluded,
)
from rapid.modules.db_overview import (
    KIND_CATEGORY,
    KIND_DATE,
    KIND_NUMBER,
    column_kind,
    confusion_matrix,
    confusion_pairs,
    format_overview,
    overview_facts,
    read_overview,
    write_overview,
)
from rapid.modules.index_map import IndexMap
from rapid.modules.utils import STATUS_IDENTIFIED, STATUS_IN_DATABASE
from rapid.review.decisions import (
    ACTION_ACCEPT,
    ACTION_KEEP,
    ACTION_MERGE,
    ACTION_NEW,
    ACTION_REMOVE,
    ACTION_UNSURE,
    Decision,
)
from rapid.review.records import Candidate, ReviewRecord

pytestmark = pytest.mark.unit


def _labels(pairs):
    return pd.DataFrame(
        {
            "image_id": [i for i, _ in pairs],
            "identity": [a for _, a in pairs],
            "path": [i for i, _ in pairs],
        }
    )


def _record(image, label, predicted):
    return ReviewRecord(
        query_image=image,
        query_path=image,
        status=STATUS_IDENTIFIED,
        query_id=label,
        confidence=0.5,
        candidates=(Candidate(id=predicted, weight=1.0, images=()),),
        copy_of="",
    )


def _decision(image, action, chosen=""):
    return Decision(image, "", action, chosen, "2026-12-11T10:00:00+01:00")


LABELS = _labels(
    [("a1", "a"), ("a2", "a"), ("b1", "b"), ("b2", "b"), ("c1", "c"), ("d1", "d")]
)
RECORDS = [
    _record("a1", "a", "b"),
    _record("a2", "a", "c"),
    _record("b1", "b", "c"),
    _record("b2", "b", "a"),
    _record("c1", "c", "d"),
    _record("d1", "d", "c"),
]


def _identities(labels):
    return dict(zip(labels["image_id"], labels["identity"], strict=True))


def test_relabel_new_remove_and_keep():
    decisions = {
        "a1": _decision("a1", ACTION_ACCEPT, "b"),
        "b1": _decision("b1", ACTION_NEW, "z9"),
        "c1": _decision("c1", ACTION_REMOVE),
        "d1": _decision("d1", ACTION_KEEP, "d"),
        "a2": _decision("a2", ACTION_UNSURE),
    }
    labels, changes, confirmed = corrected_labels(LABELS, RECORDS, decisions)
    assert _identities(labels) == {
        "a1": "b",
        "a2": "a",
        "b1": "z9",
        "b2": "b",
        "d1": "d",
    }
    assert [
        (c.image_id, c.old_identity, c.new_identity, c.action) for c in changes
    ] == [
        ("a1", "a", "b", ACTION_ACCEPT),
        ("b1", "b", "z9", ACTION_NEW),
        ("c1", "c", "", ACTION_REMOVE),
    ]
    assert confirmed == {"d1": ("d", "c")}


def test_merge_changes_every_image_of_the_id_but_a_decision_on_one_wins():
    decisions = {
        "b2": _decision("b2", ACTION_MERGE, "a"),  # b is the same animal as a
        "b1": _decision("b1", ACTION_ACCEPT, "c"),  # but b1 is c
    }
    labels, changes, _ = corrected_labels(LABELS, RECORDS, decisions)
    identities = _identities(labels)
    assert identities["b1"] == "c" and identities["b2"] == "a"
    merged = [c for c in changes if c.action == ACTION_MERGE]
    assert [(c.image_id, c.decided_on) for c in merged] == [("b2", "b2")]


def test_merges_follow_a_chain():
    decisions = {
        "a1": _decision("a1", ACTION_MERGE, "b"),
        "b1": _decision("b1", ACTION_MERGE, "c"),
    }
    labels, _, _ = corrected_labels(LABELS, RECORDS, decisions)
    identities = _identities(labels)
    assert {identities[i] for i in ("a1", "a2", "b1", "b2", "c1")} == {"c"}


def test_two_merges_of_one_id_into_different_ids_are_refused():
    decisions = {
        "a1": _decision("a1", ACTION_MERGE, "b"),
        "a2": _decision("a2", ACTION_MERGE, "c"),
    }
    with pytest.raises(ValueError, match="keep only one"):
        corrected_labels(LABELS, RECORDS, decisions)


def test_merges_in_a_circle_are_refused():
    decisions = {
        "a1": _decision("a1", ACTION_MERGE, "b"),
        "b2": _decision("b2", ACTION_MERGE, "a"),
    }
    with pytest.raises(ValueError, match="circle"):
        corrected_labels(LABELS, RECORDS, decisions)


def test_a_changed_image_is_no_longer_confirmed():
    decisions = {"a1": _decision("a1", ACTION_ACCEPT, "b")}
    _, _, confirmed = corrected_labels(
        LABELS, RECORDS, decisions, confirmed={"a1": ("a", "b"), "d1": ("d", "c")}
    )
    assert confirmed == {"d1": ("d", "c")}


def _exclusions(decisions, excluded=None, rejections=None):
    labels, _, _ = corrected_labels(LABELS, RECORDS, decisions)
    return corrected_exclusions(
        excluded or {}, rejections or {}, RECORDS, decisions, labels
    )


def test_removed_ids_are_kept_with_the_earlier_ones():
    decisions = {
        "a2": _decision("a2", ACTION_UNSURE),
        "d1": _decision("d1", ACTION_KEEP, "d"),
    }
    excluded = _exclusions(
        decisions,
        excluded={"a1": ("d",), "b2": ("c",)},
        rejections={"a1": ("b",), "a2": ("c",), "d1": ("c",)},
    )
    assert excluded == {
        "a1": ("b", "d"),
        "a2": ("c",),
        "b2": ("c",),
        "d1": ("c",),
    }


def test_an_image_with_another_id_or_removed_loses_its_removed_ids():
    decisions = {
        "a1": _decision("a1", ACTION_ACCEPT, "b"),
        "b1": _decision("b1", ACTION_NEW, "z9"),
        "c1": _decision("c1", ACTION_REMOVE),
    }
    rejections = {"a1": ("c",), "b1": ("c",), "c1": ("d",), "d1": ("c",)}
    assert _exclusions(decisions, rejections=rejections) == {"d1": ("c",)}


def test_a_removed_id_follows_its_merge():
    # c merged into d: "not c" becomes "not d"
    decisions = {"c1": _decision("c1", ACTION_MERGE, "d")}
    assert _exclusions(decisions, rejections={"a1": ("c",)}) == {"a1": ("d",)}


def test_an_image_never_leaves_out_its_own_id():
    # a merged into b: a1 is now b, so its removed b is dropped
    decisions = {"a2": _decision("a2", ACTION_MERGE, "b")}
    excluded = _exclusions(decisions, rejections={"a1": ("b", "c")})
    assert excluded == {"a1": ("c",)}


def test_read_excluded(tmp_path):
    assert read_excluded(tmp_path) == {}
    (tmp_path / EXCLUDED_FILE).write_text(
        ",".join(EXCLUDED_COLUMNS) + "\na1,b\na1,d\nc1,a\n", encoding="utf-8"
    )
    assert read_excluded(tmp_path) == {"a1": ("b", "d"), "c1": ("a",)}


def test_corrected_rows_keep_the_descriptors_and_take_the_new_ids():
    idx_map = IndexMap(
        [0, 0, 1, 2],
        ["a1", "c1", "b1"],
        ["a", "c", "b"],
        np.arange(16, dtype=np.float32).reshape(4, 4),
        np.array([1, 2, 3, 4], dtype=np.float32),
    )
    labels = _labels([("a1", "b"), ("b1", "b")])  # c1 removed
    new_map, kept = corrected_rows(idx_map, labels)
    assert kept.tolist() == [0, 1, 3]
    # the kept images numbered again, in the same order, with their new IDs
    assert new_map.image.tolist() == [0, 0, 1]
    assert new_map.image_ids.tolist() == ["a1", "b1"]
    assert new_map.identities.tolist() == ["b", "b"]
    assert new_map.responses.tolist() == [1, 2, 4]
    assert new_map.keypoints.tolist() == idx_map.keypoints[[0, 1, 3]].tolist()


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "values, kind",
    [
        (["1", "2.5", ""], KIND_NUMBER),
        (["2026-01-02", "2026-03-04 10:00"], KIND_DATE),
        (["left", "right"], KIND_CATEGORY),
        ([], KIND_CATEGORY),
    ],
)
def test_column_kind(values, kind):
    assert column_kind(pd.Series(values, dtype=str)) == kind


ROWS = [
    {
        "query_image": "a1",
        "status": STATUS_IDENTIFIED,
        "query_id": "a",
        "predicted_id": "a",
    },
    {
        "query_image": "a2",
        "status": STATUS_IDENTIFIED,
        "query_id": "a",
        "predicted_id": "b",
    },
    {
        "query_image": "b1",
        "status": STATUS_IDENTIFIED,
        "query_id": "b",
        "predicted_id": "a",
    },
    {
        "query_image": "b2",
        "status": STATUS_IDENTIFIED,
        "query_id": "b",
        "predicted_id": "a",
    },
    {
        "query_image": "c1",
        "status": STATUS_IN_DATABASE,
        "query_id": "c",
        "copy_of": "c2",
    },
]


def test_confusion_pairs_and_matrix():
    pairs = confusion_pairs(ROWS)
    assert pairs == [("b", "a", 2), ("a", "b", 1)]
    ids, matrix = confusion_matrix(pairs)
    assert ids == ["b", "a"]
    assert matrix.tolist() == [[0, 2], [1, 0]]


def test_overview_facts_and_files(tmp_path):
    labels = _labels([("a1", "a"), ("a2", "a"), ("b1", "b"), ("b2", "b"), ("c1", "c")])
    labels["quality"] = ["1", "2", "3", "", "5"]
    labels["viewpoint"] = ["left", "left", "right", "left", ""]
    idx_map = IndexMap(
        [0, 0, 1, 2, 3],
        ["a1", "a2", "b1", "b2"],
        ["a", "a", "b", "b"],
        np.zeros((5, 4)),
        np.zeros(5),
    )
    facts = overview_facts(labels, idx_map, ROWS, rounds=[])
    assert facts["ids"] == 3 and facts["single_image_ids"] == ["c"]
    assert facts["keypoints_per_image"] == [1, 1, 1, 2]
    assert facts["not_in_database"] == ["c1"]
    assert [(c["name"], c["kind"]) for c in facts["extra_columns"]] == [
        ("quality", KIND_NUMBER),
        ("viewpoint", KIND_CATEGORY),
    ]
    check = facts["check"]
    assert check["checked"] == 4 and check["mismatches"] == 3
    assert check["own_id"] == {"a": [2, 1], "b": [2, 0]}
    assert check["duplicates"] == [["c1", "c2"]]

    write_overview(tmp_path, facts)
    assert read_overview(tmp_path) == facts
    assert (tmp_path / "overview.png").stat().st_size > 0
    text = format_overview(facts)
    assert "3 predicted as another ID" in text and "b -> a: 2" in text
