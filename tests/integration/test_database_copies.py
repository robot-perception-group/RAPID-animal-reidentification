"""
Integration tests for images that are already in the database.

A query that is an exact copy of a database image only finds that copy (every
match at distance 0), so it would get ratio 0 and confidence 1 and bias the
results. RAPID, FalseTagFinder and the database analysis must skip such images
and say so. The copies are made by copying a demo file under another name, as
happens when the same photo is saved twice.
"""

import csv
import shutil
from pathlib import Path

import cv2
import pytest
import yaml

from rapid import RAPID, FalseTagFinder
from rapid.modules.database import build_db
from rapid.modules.db_analysis import database_ratios
from rapid.modules.utils import STATUS_IDENTIFIED, STATUS_IN_DATABASE

pytestmark = pytest.mark.integration

# The database image that gets copied, and its copy under another name
ORIGINAL = "z1_left_img-0000001.jpg"

CONFIG_DEFAULTS = {
    "db_bundle": None,
    "nr_kps": 150,
    "topN_ids_match": 10,
    "conf_score_limit": 500,
    "seed": 42,
    "log_level": "INFO",
}


def _write_config(path, **values):
    """Write a YAML config (paths as strings) and return its path."""
    values = {k: str(v) if isinstance(v, Path) else v for k, v in values.items()}
    cfg = {**CONFIG_DEFAULTS, **values}
    path.write_text(yaml.safe_dump(cfg))
    return path


def _read_log(save_dir, program):
    logs = list((save_dir / "logs").glob(f"{program}_*.log"))
    assert len(logs) == 1, logs
    return logs[0].read_text(encoding="utf-8")


def _mismatches(run_dir):
    """The rows of predictions.csv whose prediction is not their label: the
    possible false labels of a FalseTagFinder run."""
    with open(run_dir / "predictions.csv", newline="", encoding="utf-8") as f:
        return [
            r
            for r in csv.DictReader(f)
            if r["status"] == STATUS_IDENTIFIED and r["predicted_id"] != r["query_id"]
        ]


def test_rapid_skips_a_query_that_is_in_the_database(small_subset, tmp_path):
    # Query folder: the 4 normal queries plus a renamed copy of a database image
    db_dir = tmp_path / "db"
    q_dir = tmp_path / "query"
    shutil.copytree(small_subset.db_dir, db_dir)
    shutil.copytree(small_subset.query_dir, q_dir)
    copy_name = "z1_left_copy-0000001.jpg"
    shutil.copy2(db_dir / ORIGINAL, q_dir / copy_name)

    cfg = _write_config(
        tmp_path / "config_RAPID.yaml",
        q_imgs=q_dir,
        db_imgs=db_dir,
        viewpoint_enabled=False,
        viewpoint_mismatch_threshold=60,
    )

    RAPID.main(config_path=cfg)

    (run_dir,) = (tmp_path / "saved_RAPID" / "runs").iterdir()  # one folder per run
    with open(run_dir / "predictions.csv", newline="") as f:
        rows = {r["query_image"]: r for r in csv.DictReader(f)}

    assert len(rows) == 5  # the copy is listed too
    # Only the 4 real queries are counted in the accuracy
    assert sum(r["same_ids"] != "" for r in rows.values()) == 4
    copy_row = rows[copy_name]
    assert copy_row["status"] == STATUS_IN_DATABASE
    assert copy_row["copy_of"] == f"{ORIGINAL} (ID z1)"
    assert copy_row["predicted_id"] == copy_row["confidence"] == ""
    others = [r for name, r in rows.items() if name != copy_name]
    assert all(r["status"] == STATUS_IDENTIFIED for r in others)
    assert all(r["copy_of"] == "" for r in others)

    log = _read_log(run_dir, "RAPID")
    assert (
        f"Query: skipping {copy_name} (ID z1): identical to database image "
        f"{ORIGINAL} (ID z1)\n" in log
    )
    assert "1 already in the database" in log


def test_falsetagfinder_skips_copies_and_reports_conflicting_labels(
    small_subset, tmp_path
):
    # The same photo saved twice with different labels: a certain labelling
    # error. Both files must be skipped (each would only find the other) and
    # reported, and neither may end up as a possible false label.
    db_dir = tmp_path / "db"
    shutil.copytree(small_subset.db_dir, db_dir)
    copy_name = "z10_left_copy-0000001.jpg"
    shutil.copy2(db_dir / ORIGINAL, db_dir / copy_name)

    cfg = _write_config(tmp_path / "config_FTF.yaml", db_imgs=db_dir)
    FalseTagFinder.main(config_path=cfg)

    # A FalseTagFinder run writes its log into its run folder
    (save_dir,) = (tmp_path / "saved_FalseTagFinder" / "runs").iterdir()
    log = _read_log(save_dir, "FalseTagFinder")
    assert (
        f"FalseTagFinder: skipping {ORIGINAL} (ID z1): identical to database image "
        f"{copy_name} (ID z10), which is labelled differently" in log
    )
    assert (
        f"FalseTagFinder: skipping {copy_name} (ID z10): identical to database "
        f"image {ORIGINAL} (ID z1), which is labelled differently" in log
    )
    assert "2 database image(s) skipped (identical copy in the database" in log

    flagged = {r["query_image"] for r in _mismatches(save_dir)}
    assert not flagged & {ORIGINAL, copy_name}, flagged


def test_analysis_leaves_out_images_with_a_copy_in_the_database(
    small_subset, tmp_path, caplog
):
    # Two kinds of copies:
    # - z1: the same image twice with the same label; found by the closed search
    # - z12 kept with a single image, plus a copy of it labelled z11; for z12 only
    #   the open search runs (no closed one), and finds the z11 copy
    db_dir = tmp_path / "db"
    shutil.copytree(small_subset.db_dir, db_dir)
    shutil.copy2(db_dir / ORIGINAL, db_dir / "z1_left_copy-0000001.jpg")
    z12_imgs = sorted(db_dir.glob("z12_*"))
    for img in z12_imgs[1:]:
        img.unlink()
    shutil.copy2(z12_imgs[0], db_dir / "z11_left_copy-0000176.jpg")
    n_images = len(list(db_dir.iterdir()))  # 16 - 3 + 2 = 15
    n_copies = 4  # both z1 files, the z12 image and its z11 copy

    sift = cv2.SIFT.create(nfeatures=150)
    index, idx_map = build_db(str(db_dir), sift, 128, "euclidean")
    # Warnings come from calc_similarity, the summary from db_analysis
    with caplog.at_level("INFO"):
        ratios = database_ratios(str(db_dir), 10, idx_map, index, n=500)

    closed, closed_false = ratios["closed_correct"], ratios["closed_false"]
    open_ = ratios["open"]
    # Every remaining image has other images of its ID: one ratio of each kind
    assert len(closed) + len(closed_false) == n_images - n_copies
    assert len(open_) == n_images - n_copies
    assert f"{n_copies} database image(s) left out of the analysis" in caplog.text
    assert f"Database analysis: skipping {z12_imgs[0].name} (ID z12)" in caplog.text
    # The z12 image is skipped as a copy, not listed as a single-image ID
    assert "only image of their ID" not in caplog.text
