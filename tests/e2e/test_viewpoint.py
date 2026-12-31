"""
End-to-end smoke test for RAPID with viewpoint estimation switched on.

"Smoke test" = only checks that the feature runs and fills its output columns,
not that the angles are right. Runs on a SMALL subset (16 db + 4 query images)
because the YOLO keypoint model is slow on CPU.

Skipped automatically if the optional viewpoint dependencies (torch,
ultralytics) are not installed.
"""

import csv

import pytest

from rapid import RAPID

pytestmark = pytest.mark.e2e

# importorskip: import the module, or SKIP this whole file if it is missing.
pytest.importorskip("torch")
pytest.importorskip("ultralytics")


def test_rapid_with_viewpoint_fills_viewpoint_columns(
    small_subset, tmp_path, write_config
):
    import shutil

    # Own copy: RAPID writes saved_RAPID/ next to the db folder, and the shared
    # small_subset must stay untouched.
    db = shutil.copytree(small_subset.db_dir, tmp_path / "db")
    query = shutil.copytree(small_subset.query_dir, tmp_path / "query")
    cfg = write_config(
        tmp_path / "cfg.yaml",
        "rapid",
        q_imgs=query,
        db_imgs=db,
        viewpoint_enabled=True,
    )

    RAPID.main(config_path=cfg)

    (run_dir,) = (tmp_path / "saved_RAPID" / "runs").iterdir()
    csv_path = run_dir / "predictions.csv"
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    for r in rows:
        # Written as e.g. "87.31°"; strip the degree sign and parse.
        angle = float(r["query_viewpoint"].rstrip("°"))
        assert -360 <= angle <= 360
        assert r["viewpoint_mismatch"] in {"True", "False"}
