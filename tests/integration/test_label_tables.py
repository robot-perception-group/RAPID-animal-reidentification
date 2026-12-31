"""
Integration tests for label tables in the database analysis and FalseTagFinder:
IDs come from the table, not from the filenames.

The "renamed" database holds the small subset's database images in subfolders
under new names, so their IDs exist only in the label table. Its rows follow
the sorted original filenames, so the Annoy index (same descriptors in the same
order) and the analysis sample equal those of the filename database.
"""

import shutil

import cv2
import numpy as np
import pandas as pd
import pytest

from rapid.modules.database import build_db
from rapid.modules.db_analysis import database_ratios
from rapid.modules.labels import labels_from_filenames, validate_labels

pytestmark = pytest.mark.integration

RATIO_KEYS = ("closed_correct", "closed_false", "open")


@pytest.fixture(scope="module")
def renamed_db(small_subset, tmp_path_factory):
    """The subset's database images as <identity>/photo<i>.jpg with image_id
    img<i>; returns the folder and its label table (a DataFrame)."""
    folder = tmp_path_factory.mktemp("renamed") / "db"
    rows = []
    for i, src in enumerate(sorted(small_subset.db_dir.iterdir())):
        identity = src.name.split("_")[0]
        rel = f"{identity}/photo{i}.jpg"
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, folder / rel)
        rows.append({"image_id": f"img{i}", "identity": identity, "path": rel})
    return folder, pd.DataFrame(rows)


def _analyse(db_dir, labels=None):
    """Build a database and run the analysis on it; returns the three ratio
    arrays."""
    sift = cv2.SIFT.create(nfeatures=150)
    index, idx_map = build_db(str(db_dir), sift, 128, "euclidean", labels=labels)
    ratios = database_ratios(str(db_dir), 10, idx_map, index, n=500, labels=labels)
    return [ratios[key] for key in RATIO_KEYS]


def test_analysis_with_a_label_table_gives_the_filename_ratios(
    small_subset, renamed_db
):
    folder, table = renamed_db

    plain = _analyse(small_subset.db_dir)
    tabled = _analyse(folder, validate_labels(table, folder))

    for name, p, t in zip(RATIO_KEYS, plain, tabled, strict=True):
        np.testing.assert_array_equal(t, p, err_msg=name)


def test_analysis_leaves_unlabelled_images_out(small_subset, tmp_path):
    # An unlabelled database image is neither in the database nor analysed
    db_dir = tmp_path / "db"
    shutil.copytree(small_subset.db_dir, db_dir)
    shutil.copy(db_dir / "z1_left_img-0000001.jpg", db_dir / "DSC01234.jpg")
    plain = _analyse(small_subset.db_dir)
    with_unlabelled = _analyse(db_dir, labels_from_filenames(db_dir))

    for name, p, u in zip(RATIO_KEYS, plain, with_unlabelled, strict=True):
        np.testing.assert_array_equal(u, p, err_msg=name)


def test_falsetagfinder_reads_labels_from_the_table(renamed_db, tmp_path):
    """A z1 image labelled z10 in the table is flagged. Plots need filename
    labels, so none are drawn; the log lists the image."""
    import yaml

    from rapid import FalseTagFinder

    folder, table = renamed_db
    root = tmp_path / "run"
    shutil.copytree(folder, root / "db")
    table = table.copy()
    wrong = table.index[table["identity"] == "z1"][0]
    table.loc[wrong, "identity"] = "z10"
    labels_csv = root / "db_labels.csv"
    table.to_csv(labels_csv, index=False)

    cfg = {
        "db_imgs": str(root / "db"),
        "db_labels": str(labels_csv),
        "db_bundle": None,
        "nr_kps": 150,
        "topN_ids_match": 10,
        "conf_score_limit": 500,
        "seed": 42,
        "log_level": "WARNING",
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    FalseTagFinder.main(cfg_path)

    # A FalseTagFinder run writes its log into its run folder
    (save_dir,) = (root / "saved_FalseTagFinder" / "runs").iterdir()
    (log_path,) = (save_dir / "logs").glob("FalseTagFinder_*.log")
    log = log_path.read_text(encoding="utf-8")
    image_id = table.loc[wrong, "image_id"]
    assert f"{image_id} is labelled z10, but looks like z1" in log
    assert not (save_dir / "potential_false_labels").exists()


def test_bundle_keeps_every_rows_name_and_id_as_text(small_subset, tmp_path):
    """rows.npz keeps the name and ID once per image and a number per
    index row. After build -> save -> load, every index row must still give
    exactly the name and ID of its image, as text: leading zeros, IDs that
    look like numbers, long and non-ASCII names, an ID with one image, and an
    ID whose only image is skipped (it has no rows)."""
    from rapid.modules.bundle import BUNDLE_DIR, get_database, load_bundle
    from rapid.modules.pipeline import extract

    sources = sorted(small_subset.db_dir.iterdir())
    table = [
        ("007", "007", "a/007.jpg"),
        ("0007", "007", "a/0007.jpg"),
        ("7", "7", "7.jpg"),
        ("7.0", "7.0", "7.0.jpg"),
        ("1e3", "1e3", "1e3.jpg"),  # one image of this ID
        ("Zébra_ß_日本_" + "x" * 150, "Ä-1", "long.jpg"),
        ("broken", "only-skipped", "broken.jpg"),  # its ID gets no rows
    ]
    db_dir = tmp_path / "db"
    for (_, _, rel), src in zip(table, sources, strict=False):
        (db_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, db_dir / rel)
    (db_dir / "broken.jpg").write_bytes(b"not an image")
    labels_csv = tmp_path / "labels.csv"
    pd.DataFrame(table, columns=["image_id", "identity", "path"]).to_csv(
        labels_csv, index=False, encoding="utf-8"
    )

    sift = cv2.SIFT.create(nfeatures=150)
    get_database(
        None, str(db_dir), str(labels_csv), str(tmp_path), sift, 128,
        "euclidean", 42, 10, 500, min_ratios_for_conf=2,
    )  # fmt: skip
    idx_map = load_bundle(tmp_path / BUNDLE_DIR).idx_map

    # The expected rows: every readable image, in table order, one row per
    # keypoint, each with its own name and ID
    expected = []
    for image_id, identity, rel in table[:-1]:
        n = len(extract(db_dir / rel, sift).kps)
        expected += [(image_id, identity)] * n
    all_rows = np.arange(len(idx_map.image))
    got = list(
        zip(
            idx_map.image_ids_of(all_rows).tolist(),
            idx_map.identities_of(all_rows).tolist(),
            strict=True,
        )
    )
    assert got == expected
    assert idx_map.rows_of_image("007") != idx_map.rows_of_image("0007")
    assert idx_map.rows_of_image("broken") == []
    assert "only-skipped" not in idx_map.identities.tolist()
