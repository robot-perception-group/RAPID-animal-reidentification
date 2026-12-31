"""
End-to-end (E2E) test for the FalseTagFinder program.

FalseTagFinder uses every database image as a query against the rest of the
database; an image whose prediction is not its label is a possible false
label (flagged). Every run writes a run folder
(saved_FalseTagFinder/runs/<time>) with predictions.csv, the overview and the
log; the database bundle stays in saved_FalseTagFinder. The flagged images
are the mismatch rows of predictions.csv.

Runs on the FalseTagFinder demo: a database whose label table has errors on
purpose (planted_errors.csv: images labelled as another animal, and one animal
under two IDs). Every planted error must be flagged; the other flagged images
are RAPID errors.

Runs are deterministic, so the flagged images are compared exactly with
tests/e2e/expected/falsetagfinder_flagged.csv (update: see conftest.py).
"""

import csv

import pandas as pd
import pytest

from rapid import FalseTagFinder

pytestmark = pytest.mark.e2e


@pytest.fixture(scope="module")
def ftf_run(ftf_demo_copy, write_config):
    cfg = write_config(
        ftf_demo_copy / "config_FalseTagFinder.yaml",
        "falsetagfinder",
        db_imgs=ftf_demo_copy / "database",
        db_labels=ftf_demo_copy / "database_labels_with_errors.csv",
    )
    FalseTagFinder.main(config_path=cfg)
    (run_dir,) = (ftf_demo_copy / "saved_FalseTagFinder" / "runs").iterdir()
    return run_dir


def _flagged(run_dir):
    """The images whose prediction is not their label, from predictions.csv."""
    with open(run_dir / "predictions.csv", newline="", encoding="utf-8") as f:
        return [
            r["query_image"]
            for r in csv.DictReader(f)
            if r["status"] == "identified" and r["predicted_id"] != r["query_id"]
        ]


def test_outputs_exist(ftf_run):
    save_dir = ftf_run.parent.parent
    for name in [
        "database/descriptors.npy",
        "database/rows.npz",
        "database/labels.csv",
        "database/ratios.npz",
        "database/curves.npz",
        "database/manifest.json",
        "database/confidence_score_hist_and_kde.png",
    ]:
        assert (save_dir / name).is_file(), f"missing output: {name}"
    for name in [
        "predictions.csv",
        "matches.npz",
        "run.json",
        "summary.txt",
        "overview.png",
        "overview.txt",
        "overview.json",
    ]:
        assert (ftf_run / name).is_file(), f"missing output: {name}"
    assert not (ftf_run / "potential_false_labels").exists()


def test_flagged_images_are_real_database_images(ftf_run, ftf_demo_copy):
    db_names = {p.name for p in (ftf_demo_copy / "database").iterdir()}
    flagged = _flagged(ftf_run)

    assert flagged
    for image in flagged:
        assert image in db_names, image


def test_run_log_matches_flagged_images(ftf_run):
    logs = list((ftf_run / "logs").glob("FalseTagFinder_*.log"))
    assert len(logs) == 1, logs
    text = logs[0].read_text(encoding="utf-8")
    flagged = _flagged(ftf_run)
    # The summary line and the per-image lines agree with predictions.csv.
    assert f"Finished. Mismatch: {len(flagged)} possible false label(s)" in text
    assert text.count("Possible false label #") == len(flagged)
    for image in flagged:
        assert f"{image} is labelled " in text, image


def test_flagged_images_match_expected(ftf_run, expected_rows):
    # One row per flagged image; runs are deterministic.
    rows = [{"image": image} for image in _flagged(ftf_run)]
    expected = expected_rows("falsetagfinder_flagged.csv", rows, ["image"])
    assert sorted(rows, key=lambda r: r["image"]) == expected


def test_every_planted_error_is_flagged_with_its_table_label(ftf_run, ftf_demo_copy):
    planted = pd.read_csv(ftf_demo_copy / "planted_errors.csv", dtype=str)
    with open(ftf_run / "predictions.csv", newline="", encoding="utf-8") as f:
        rows = {r["query_image"]: r for r in csv.DictReader(f)}

    for error in planted.itertuples():
        row = rows[error.image_id]
        # The label comes from the table, not from the filename
        assert row["query_id"] == error.table_identity, error.image_id
        assert row["predicted_id"] == error.true_identity, error.image_id
