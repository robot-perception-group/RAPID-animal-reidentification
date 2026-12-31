"""
Unit tests for ``rapid.modules.run_report`` (run.json and summary.txt).

The rows are built with the same functions RAPID uses for predictions.csv, so
the report is tested on real row layouts.
"""

import json
import math
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from rapid.modules.index_map import IndexMap
from rapid.modules.run_report import (
    format_summary,
    missing_ids,
    missing_ids_warning,
    run_facts,
    search_note,
    search_warning,
    write_run_report,
)
from rapid.modules.utils import (
    STATUS_FEW_KEYPOINTS,
    STATUS_IN_DATABASE,
    STATUS_UNREADABLE,
    store_prediction_result,
    store_skipped_query,
)

pytestmark = pytest.mark.unit


def _identified(rows, image, query_id, ranking, labelled=True, confidence=0.9):
    """An identified query whose candidates are ``ranking`` (best first)."""
    top = pd.DataFrame(
        [(animal_id, 1 / len(ranking)) for animal_id in ranking],
        columns=["n1_animal_id", "weighted_ids"],
    )
    store_prediction_result(
        rows,
        image,
        image,
        query_id,
        ranking[0],
        confidence,
        top,
        candidate_images={animal_id: [f"{animal_id}.jpg"] for animal_id in ranking},
        ratio=0.5,
        n_keypoints=150,
        labelled=labelled,
    )


@pytest.fixture
def rows():
    rows = []
    _identified(rows, "a.jpg", "z1", ["z1", "z2"])  # top-1
    _identified(rows, "b.jpg", "z1", ["z1"])  # top-1
    _identified(rows, "c.jpg", "z3", ["z2", "z4", "z3"])  # top-3 only
    _identified(rows, "d.jpg", "z9", ["z2"])  # wrong
    _identified(rows, "e.jpg", "unknown", ["z1"], labelled=False, confidence=math.nan)
    store_skipped_query(rows, "f.jpg", "f.jpg", "z1", STATUS_FEW_KEYPOINTS)
    store_skipped_query(rows, "g.jpg", "g.jpg", "z2", STATUS_UNREADABLE)
    store_skipped_query(
        rows, "h.jpg", "h.jpg", "z3", STATUS_IN_DATABASE, copy_of="z3_9.jpg (ID z3)"
    )
    return rows


# Database: z1, z2, z3 are in the index; all 2 images of z5 were skipped
IDX_MAP = IndexMap(
    [0, 0, 1, 2],
    ["1.jpg", "2.jpg", "3.jpg"],
    ["z1", "z2", "z3"],
    np.zeros((4, 4)),
    np.zeros(4),
)
DB_LABELS = pd.DataFrame(
    {
        "image_id": ["1.jpg", "2.jpg", "3.jpg", "5a.jpg", "5b.jpg", "x.jpg"],
        "identity": ["z1", "z2", "z3", "z5", "z5", "unknown"],
        "path": ["1.jpg", "2.jpg", "3.jpg", "5a.jpg", "5b.jpg", "x.jpg"],
    }
)


def _make_facts(rows, tmp_path):
    run_dir = tmp_path / "saved_RAPID" / "runs" / "2026-12-04_15-30-12"
    return run_facts(
        rows=rows,
        program="RAPID",
        versions={"rapid": "1.0.0", "git": "abc1234"},
        started=datetime(2026, 12, 4, 15, 30, 12),
        duration_s=51.66,
        config_file=tmp_path / "cfg.yaml",
        config={"seed": 42, "nr_kps": 150, "topN_ids_match": 10},
        run_dir=run_dir,
        log_file=run_dir / "logs" / "RAPID_20261204-153012.log",
        query_folder=tmp_path / "query",
        database_bundle=tmp_path / "saved_RAPID" / "database",
        database_images=tmp_path / "db",
        idx_map=IDX_MAP,
        db_labels=DB_LABELS,
    )


@pytest.fixture
def facts(rows, tmp_path):
    return _make_facts(rows, tmp_path)


def test_counts(facts):
    assert facts["database"] == {"ids": 3, "images": 3, "descriptors": 4}
    assert facts["queries"] == {
        "total": 8,
        "identified": 5,
        "unlabelled": 1,
        "skipped": {
            STATUS_FEW_KEYPOINTS: 1,
            STATUS_UNREADABLE: 1,
            STATUS_IN_DATABASE: 1,
        },
    }


def test_accuracy_counts_only_labelled_identified_queries(facts):
    # 4 labelled identified queries: 2 right at top-1, 3 within the top 5
    assert facts["accuracy"] == {"labelled_queries": 4, "top1": 0.5, "top5": 0.75}


def test_accuracy_without_labelled_queries(rows, tmp_path):
    unlabelled = [r for r in rows if r["query_image"] == "e.jpg"]
    facts = _make_facts(unlabelled, tmp_path)
    assert facts["accuracy"] == {"labelled_queries": 0, "top1": None, "top5": None}
    assert "Accuracy: n/a (no labelled queries)" in format_summary(facts)


def test_missing_ids_are_labelled_ids_without_index_rows():
    # z5 lost both its images; the unlabelled image is not an ID
    assert missing_ids(DB_LABELS, IDX_MAP) == {"z5": 2}
    assert missing_ids(DB_LABELS.iloc[:3], IDX_MAP) == {}


def test_missing_ids_are_reported_with_their_queries(rows, tmp_path):
    rows = list(rows)
    _identified(rows, "z5_q.jpg", "z5", ["z1"])  # can never be right
    facts = _make_facts(rows, tmp_path)

    assert facts["missing_ids"] == [{"id": "z5", "database_images": 2, "queries": 1}]
    warning = missing_ids_warning(facts)
    assert warning == (
        "1 ID(s) are not in the database, because all their database images were "
        "skipped (too few keypoints or unreadable): z5 (2 database images, 1 "
        "queries). Queries of these IDs are always counted wrong."
    )
    assert f"\nWARNING: {warning}\n" in format_summary(facts)


def test_no_warning_without_missing_ids(facts):
    facts = {**facts, "missing_ids": []}
    assert missing_ids_warning(facts) is None
    assert "WARNING" not in format_summary(facts)


def test_skipped_queries_and_images_per_predicted_id(facts):
    assert facts["skipped_queries"] == [
        {"query_image": "f.jpg", "status": STATUS_FEW_KEYPOINTS, "copy_of": ""},
        {"query_image": "g.jpg", "status": STATUS_UNREADABLE, "copy_of": ""},
        {
            "query_image": "h.jpg",
            "status": STATUS_IN_DATABASE,
            "copy_of": "z3_9.jpg (ID z3)",
        },
    ]
    # Most often predicted first, then by ID; skipped queries are not counted
    assert list(facts["images_per_predicted_id"].items()) == [("z1", 3), ("z2", 2)]


def test_paths(facts, tmp_path):
    paths = facts["paths"]
    assert paths["predictions"] == "predictions.csv"
    assert paths["log"] == "logs/RAPID_20261204-153012.log"
    assert paths["database_bundle"] == str(tmp_path / "saved_RAPID" / "database")
    assert paths["query_folder"] == str(tmp_path / "query")


@pytest.mark.parametrize(
    "error, blocked, line",
    [
        (None, False, "Search:   exact\n"),  # chosen in the config
        (
            "ImportError: no",
            True,
            "Search:   exact (default search annoy not available: blocked by Windows)",
        ),
        (
            "ImportError: no",
            False,
            "Search:   exact (default search annoy not available: could not be loaded)",
        ),
    ],
)
def test_summary_names_the_search(facts, error, blocked, line):
    search = {"used": "exact", "annoy_error": error, "annoy_blocked": blocked}
    text = format_summary({**facts, "search": search})
    assert line in text
    assert "ImportError" not in text


def test_search_note_and_warning_say_why():
    search = {"used": "exact", "annoy_error": "ImportError: no", "annoy_blocked": True}
    assert "because Windows blocked it." in search_warning(search)
    assert "Windows blocked RAPID's default search" in search_note(search)
    search["annoy_blocked"] = False
    assert "because it could not be loaded." in search_warning(search)
    assert "Windows" not in search_warning(search) + search_note(search)
    search["annoy_error"] = None
    assert search_warning(search) is None and search_note(search) is None


def test_summary_text(facts):
    text = format_summary(facts)
    assert text.startswith(
        "RAPID 1.0.0 (code abc1234), started 2026-12-04 15:30:12, took 52 s\n"
    )
    for expected in [
        "(3 IDs, 3 images, 4 descriptors)",
        "(8 images)",
        "identified 5 (1 unlabelled), skipped 3: 1 too few keypoints, "
        "1 unreadable, 1 copy of a database image",
        "Accuracy: top-1 50.0%, top-5 75.0% (4 labelled queries)",
        "Settings: seed 42, nr_kps 150, topN_ids_match 10",
        "  h.jpg: copy of a database image: z3_9.jpg (ID z3)",
        "  g.jpg: unreadable",
        "Query images per predicted ID:\n  z1: 3\n  z2: 2\n",
    ]:
        assert expected in text, expected


def test_write_run_report(facts, tmp_path):
    json_path, summary_path = write_run_report(tmp_path, facts)

    assert json_path == tmp_path / "run.json"
    assert summary_path.read_text(encoding="utf-8") == format_summary(facts)
    # Valid JSON (strict: NaN is not allowed) with the same facts
    loaded = json.loads(
        json_path.read_text(encoding="utf-8"),
        parse_constant=lambda c: pytest.fail(f"invalid JSON constant {c}"),
    )
    assert loaded["accuracy"] == facts["accuracy"]
    assert loaded["queries"]["skipped"] == facts["queries"]["skipped"]
