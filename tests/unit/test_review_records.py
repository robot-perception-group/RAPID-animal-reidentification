"""
Unit tests for ``rapid.review.records`` (the run-folder loader).

The run folder is written with the same functions RAPID uses for
predictions.csv, run.json and matches.npz, so the loader is tested on the real
file layout.
"""

import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from rapid.modules.index_map import IndexMap
from rapid.modules.matches_file import MATCHES_FILE, MatchesWriter, read_matches
from rapid.modules.run_report import RUN_FILE, run_facts, write_run_report
from rapid.modules.utils import (
    PREDICTIONS_FILE,
    STATUS_FEW_KEYPOINTS,
    STATUS_IDENTIFIED,
    STATUS_IN_DATABASE,
    STATUS_UNREADABLE,
    save_prediction_results_csv,
    store_prediction_result,
    store_skipped_query,
)
from rapid.review.records import BUNDLE_LABELS_FILE, Candidate, load_run

pytestmark = pytest.mark.unit

# Two database rows (keypoints): row 0 is on 1.jpg (ID 007), row 1 on 2.jpg
IDX_MAP = IndexMap(
    [0, 1],
    ["1.jpg", "2.jpg"],
    ["007", "z2"],
    np.arange(2 * 4, dtype=np.float32).reshape(2, 4),
    np.zeros(2),
)
DB_PATH_OF = {"1.jpg": "sub/1.jpg", "2.jpg": "2.jpg"}
DB_LABELS = pd.DataFrame(
    {
        "image_id": ["1.jpg", "2.jpg"],
        "identity": ["007", "z2"],
        "path": ["1.jpg", "2.jpg"],
    }
)


def _identified(rows, image, path, query_id, ranking, images, confidence=0.9, topN=5):
    """An identified query. ``ranking`` is [(ID, vote share)], best first;
    ``images`` is {ID: its database images with votes}; ``topN`` is the number
    of candidates the run writes."""
    store_prediction_result(
        rows,
        image,
        path,
        query_id,
        ranking[0][0],
        confidence,
        pd.DataFrame(ranking, columns=["n1_animal_id", "weighted_ids"]),
        candidate_images=images,
        ratio=0.5,
        n_keypoints=150,
        topN=topN,
        labelled=query_id != "unknown",
    )


def _rows():
    rows = []
    _identified(
        rows,
        "a.jpg",
        "night/a.jpg",
        "007",
        [("007", 0.75), ("z2", 0.25)],
        {"007": ["sub/1.jpg", "1b.jpg"], "z2": ["2.jpg"]},
    )
    _identified(rows, "b.jpg", "b.jpg", "unknown", [("z2", 1.0)], {"z2": ["2.jpg"]})
    _identified(
        rows, "c.jpg", "c.jpg", "z2", [("z2", 1.0)], {"z2": ["2.jpg"]}, math.nan
    )
    store_skipped_query(rows, "f.jpg", "f.jpg", "007", STATUS_FEW_KEYPOINTS)
    store_skipped_query(rows, "g.jpg", "g.jpg", "z2", STATUS_UNREADABLE)
    store_skipped_query(
        rows, "h.jpg", "h.jpg", "z2", STATUS_IN_DATABASE, copy_of="2.jpg (ID z2)"
    )
    return rows


def _write_run(tmp_path, rows, program="RAPID", topN=5):
    """A run folder with predictions.csv and run.json; returns its path."""
    run_dir = tmp_path / "saved_RAPID" / "runs" / "2026-12-08_10-00-00"
    run_dir.mkdir(parents=True)
    save_prediction_results_csv(rows, run_dir, topN=topN)
    facts = run_facts(
        rows=rows,
        program=program,
        versions={"rapid": "1.0.0", "git": "abc1234"},
        started=datetime(2026, 12, 8, 10, 0, 0),
        duration_s=1.0,
        config_file=tmp_path / "cfg.yaml",
        config={"seed": 42},
        run_dir=run_dir,
        log_file=run_dir / "logs" / "RAPID.log",
        query_folder=tmp_path / "query",
        database_bundle=tmp_path / "saved_RAPID" / "database",
        database_images=tmp_path / "db",
        idx_map=IDX_MAP,
        db_labels=DB_LABELS,
    )
    write_run_report(run_dir, facts)
    return run_dir


@pytest.fixture
def run(tmp_path):
    return load_run(_write_run(tmp_path, _rows()))


def _record(run, query_image):
    return next(r for r in run.records if r.query_image == query_image)


def test_one_record_per_query_in_the_order_of_the_file(run):
    assert [r.query_image for r in run.records] == [
        "a.jpg",
        "b.jpg",
        "c.jpg",
        "f.jpg",
        "g.jpg",
        "h.jpg",
    ]


def test_run_has_the_program_and_the_folders_of_run_json(run, tmp_path):
    assert run.program == "RAPID"
    assert run.run_dir == tmp_path / "saved_RAPID" / "runs" / "2026-12-08_10-00-00"
    assert run.query_folder == tmp_path / "query"
    assert run.db_folder == tmp_path / "db"


def test_folders_can_be_given_for_a_review_on_another_computer(tmp_path):
    run_dir = _write_run(tmp_path, _rows())
    run = load_run(run_dir, query_folder="/mnt/q", db_folder=tmp_path / "else")
    assert run.query_folder == Path("/mnt/q")
    assert run.db_folder == tmp_path / "else"


def test_one_given_folder_leaves_the_other_from_run_json(tmp_path):
    run = load_run(_write_run(tmp_path, _rows()), query_folder="/mnt/q")
    assert run.query_folder == Path("/mnt/q")
    assert run.db_folder == tmp_path / "db"


def test_identified_query(run):
    record = _record(run, "a.jpg")
    assert record.query_path == "night/a.jpg"
    assert record.status == STATUS_IDENTIFIED
    assert record.query_id == "007"
    assert record.confidence == 0.9
    assert record.copy_of == ""
    assert record.needs_decision


def test_candidates_are_best_first_with_id_weight_and_images(run):
    assert _record(run, "a.jpg").candidates == (
        Candidate(id="007", weight=0.75, images=("sub/1.jpg", "1b.jpg")),
        Candidate(id="z2", weight=0.25, images=("2.jpg",)),
    )


def test_predicted_id_is_the_first_candidate(run):
    assert _record(run, "a.jpg").predicted_id == "007"


def test_ids_stay_text(run):
    """An ID like "007" must not become the number 7."""
    record = _record(run, "a.jpg")
    assert record.query_id == "007"
    assert record.candidates[0].id == "007"


def test_fewer_candidates_than_columns(run):
    assert _record(run, "b.jpg").candidates == (
        Candidate(id="z2", weight=1.0, images=("2.jpg",)),
    )


def test_unlabelled_query_keeps_the_label_of_the_file(run):
    assert _record(run, "b.jpg").query_id == "unknown"


def test_missing_confidence_is_nan_and_still_needs_a_decision(run):
    record = _record(run, "c.jpg")
    assert math.isnan(record.confidence)
    assert record.needs_decision


@pytest.mark.parametrize(
    "query_image, status",
    [("f.jpg", STATUS_FEW_KEYPOINTS), ("g.jpg", STATUS_UNREADABLE)],
)
def test_skipped_query_is_listed_with_its_status(run, query_image, status):
    record = _record(run, query_image)
    assert record.status == status
    assert record.candidates == ()
    assert record.predicted_id == ""
    assert math.isnan(record.confidence)
    assert not record.needs_decision


def test_database_copy_names_the_copied_image(run):
    record = _record(run, "h.jpg")
    assert record.status == STATUS_IN_DATABASE
    assert record.copy_of == "2.jpg (ID z2)"
    assert record.candidates == ()
    assert not record.needs_decision


def test_number_of_candidates_comes_from_the_file(tmp_path):
    ranking = [("z1", 0.4), ("z2", 0.3), ("z3", 0.2), ("z4", 0.1)]
    images = {animal_id: [f"{animal_id}.jpg"] for animal_id, _ in ranking}

    def run_with(topN):
        rows = []
        _identified(rows, "a.jpg", "a.jpg", "z1", ranking, images, topN=topN)
        return load_run(_write_run(tmp_path / str(topN), rows, topN=topN))

    two, seven = run_with(2), run_with(7)

    assert [c.id for c in two.records[0].candidates] == ["z1", "z2"]
    assert [c.id for c in seven.records[0].candidates] == ["z1", "z2", "z3", "z4"]


def test_program_of_another_run(tmp_path):
    run = load_run(_write_run(tmp_path, _rows(), program="FalseTagFinder"))
    assert run.program == "FalseTagFinder"


def test_run_without_queries(tmp_path):
    assert load_run(_write_run(tmp_path, [])).records == ()


@pytest.mark.parametrize("missing", [PREDICTIONS_FILE, RUN_FILE])
def test_missing_file_raises(tmp_path, missing):
    run_dir = _write_run(tmp_path, _rows())
    (run_dir / missing).unlink()
    with pytest.raises(FileNotFoundError):
        load_run(run_dir)


def test_predictions_without_a_needed_column_raises(tmp_path):
    run_dir = _write_run(tmp_path, _rows())
    (run_dir / PREDICTIONS_FILE).write_text("query_image,status\na.jpg,identified\n")
    with pytest.raises(ValueError, match="query_path"):
        load_run(run_dir)


# =============================================================================
# Matches
# =============================================================================


def _write_matches(run_dir, queries):
    """Write matches.npz. ``queries`` is {query_image: the database row each
    of its keypoints matched}; keypoint i of a query is at x = i."""
    writer = MatchesWriter()
    for query_image, db_rows in queries.items():
        kps = tuple(
            cv2.KeyPoint(x=float(i), y=0.5, size=2.0, angle=0.0)
            for i in range(len(db_rows))
        )
        matches = pd.DataFrame(
            {
                "q_vec_idx": range(len(db_rows)),
                "n1_idx": db_rows,
                "n1_distance": [float(i) for i in range(len(db_rows))],
            }
        )
        writer.add(query_image, query_image, kps, matches)
    writer.write(run_dir, IDX_MAP, DB_PATH_OF)


# Every identified query and the database copy (h.jpg) have matches; the
# queries skipped before matching (f.jpg, g.jpg) have none
MATCHED = {"a.jpg": [1, 0, 0], "b.jpg": [1, 1], "c.jpg": [1], "h.jpg": [1, 1]}


@pytest.fixture
def run_dir_with_matches(tmp_path):
    run_dir = _write_run(tmp_path, _rows())
    _write_matches(run_dir, MATCHED)
    return run_dir


def _write_bundle_labels(tmp_path, text):
    """The label table of the bundle the run folder of ``_write_run`` names."""
    bundle = tmp_path / "saved_RAPID" / "database"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / BUNDLE_LABELS_FILE).write_text(text, encoding="utf-8")


def test_run_has_the_ids_of_its_database_bundle(tmp_path):
    """Every ID of the database, as text; unlabelled images have
    none."""
    _write_bundle_labels(
        tmp_path,
        "image_id,identity,path\n1.jpg,007,1.jpg\n2.jpg,z2,2.jpg\n"
        "3.jpg,z9,3.jpg\n4.jpg,z9,4.jpg\n5.jpg,unknown,5.jpg\n6.jpg,,6.jpg\n",
    )
    run = load_run(_write_run(tmp_path, _rows()))
    assert run.database_ids == frozenset({"007", "z2", "z9"})


def test_run_has_the_images_of_every_id_of_its_database_bundle(tmp_path):
    """Sorted per ID, unlabelled images left out."""
    _write_bundle_labels(
        tmp_path,
        "image_id,identity,path\nb.jpg,z9,side/b.jpg\na.jpg,z9,a.jpg\n"
        "1.jpg,007,1.jpg\n5.jpg,unknown,5.jpg\n",
    )
    run = load_run(_write_run(tmp_path, _rows()))
    assert run.id_images == {"z9": ("a.jpg", "side/b.jpg"), "007": ("1.jpg",)}


def test_bundle_label_table_without_a_path_column_gives_ids_but_no_images(
    tmp_path,
):
    _write_bundle_labels(tmp_path, "image_id,identity\n1.jpg,z1\n")
    run = load_run(_write_run(tmp_path, _rows()))
    assert run.database_ids == frozenset({"z1"})
    assert run.id_images is None


def test_run_without_its_bundle_on_this_computer_has_no_database_ids(run):
    assert run.database_ids is None
    assert run.id_images is None


def test_bundle_label_table_without_an_identity_column_gives_no_database_ids(
    tmp_path,
):
    _write_bundle_labels(tmp_path, "image_id,path\n1.jpg,1.jpg\n")
    assert load_run(_write_run(tmp_path, _rows())).database_ids is None


def test_run_json_without_a_bundle_path_gives_no_database_ids(tmp_path):
    run_dir = _write_run(tmp_path, _rows())
    facts = json.loads((run_dir / RUN_FILE).read_text(encoding="utf-8"))
    del facts["paths"]["database_bundle"]
    (run_dir / RUN_FILE).write_text(json.dumps(facts), encoding="utf-8")
    assert load_run(run_dir).database_ids is None


def test_bundle_label_table_has_the_name_the_bundle_writes():
    from rapid.modules.bundle import LABELS_FILE

    assert BUNDLE_LABELS_FILE == LABELS_FILE


def test_run_without_a_matches_file_loads_without_matches(run):
    assert not run.has_matches
    assert all(record.matches is None for record in run.records)


def test_record_has_its_matches_in_the_order_of_its_keypoints(run_dir_with_matches):
    run = load_run(run_dir_with_matches)
    matches = _record(run, "a.jpg").matches

    assert run.has_matches
    assert list(matches.index) == [0, 1, 2]
    assert matches["query_image"].tolist() == ["a.jpg"] * 3
    assert matches["query_x"].tolist() == [0.0, 1.0, 2.0]
    assert matches["db_path"].tolist() == ["2.jpg", "sub/1.jpg", "sub/1.jpg"]
    assert matches["db_id"].tolist() == ["z2", "007", "007"]


def test_matches_have_the_columns_and_values_of_the_matches_file(
    run_dir_with_matches,
):
    run = load_run(run_dir_with_matches)
    table = read_matches(run_dir_with_matches)
    for record in run.records:
        expected = table[table["query_image"] == record.query_image]
        pd.testing.assert_frame_equal(
            record.matches, expected.reset_index(drop=True), check_exact=True
        )


def test_database_copy_has_its_matches(run_dir_with_matches):
    record = _record(load_run(run_dir_with_matches), "h.jpg")
    assert record.status == STATUS_IN_DATABASE
    assert len(record.matches) == 2


@pytest.mark.parametrize("query_image", ["f.jpg", "g.jpg"])
def test_query_without_matches_in_the_file_has_no_rows(
    run_dir_with_matches, query_image
):
    matches = _record(load_run(run_dir_with_matches), query_image).matches
    assert matches.empty
    assert list(matches.columns) == list(read_matches(run_dir_with_matches).columns)


def test_records_can_be_compared(run_dir_with_matches):
    """The matches table is left out of the comparison of two records."""
    first, second = load_run(run_dir_with_matches), load_run(run_dir_with_matches)
    # The first two records; the third has a NaN confidence, and NaN != NaN
    assert first.records[:2] == second.records[:2]
    assert first.records[0] != first.records[1]


def test_matches_of_a_query_that_is_not_in_the_predictions_raise(tmp_path):
    run_dir = _write_run(tmp_path, _rows())
    _write_matches(run_dir, {"a.jpg": [0], "other_run.jpg": [1]})
    with pytest.raises(ValueError, match="other_run.jpg"):
        load_run(run_dir)


def test_matches_file_of_another_format_version_raises(run_dir_with_matches):
    path = run_dir_with_matches / MATCHES_FILE
    with np.load(path) as data:
        arrays = dict(data)
    arrays["format_version"] = np.array(999)
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="format version 999"):
        load_run(run_dir_with_matches)


# ---------------------------------------------------------------------------
# Where the queries' labels came from
# ---------------------------------------------------------------------------


def test_query_labels_from_the_filenames_without_q_labels(run):
    # config of the run has no q_labels
    assert run.query_labels_from_table is False


@pytest.mark.parametrize("q_labels, expected", [("q.csv", True), (None, False)])
def test_query_labels_from_a_table_when_the_run_had_q_labels(
    tmp_path, q_labels, expected
):
    run_dir = _write_run(tmp_path, _rows())
    facts = json.loads((run_dir / RUN_FILE).read_text(encoding="utf-8"))
    facts["config"]["q_labels"] = q_labels
    (run_dir / RUN_FILE).write_text(json.dumps(facts), encoding="utf-8")
    assert load_run(run_dir).query_labels_from_table is expected
