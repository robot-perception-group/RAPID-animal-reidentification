"""
Integration tests for building the database (saving and loading it: test_bundle.py,
test_get_database.py).

Integration test = several modules working together (img_processing + SIFT +
utils + search index + database) on REAL images, but only a small subset (16 database
images, see conftest.SUBSET_*), so it still takes only seconds.
"""

import logging
import os
import shutil

import cv2
import numpy as np
import pandas as pd
import pytest

from rapid.modules.calc_similarity import similarity_w_idx_filtering
from rapid.modules.database import build_db
from rapid.modules.img_processing import preproc
from rapid.modules.labels import validate_labels
from rapid.modules.pipeline import extract, features_from_index
from rapid.modules.search_index import search_of

pytestmark = pytest.mark.integration

DIM = 128
METRIC = "euclidean"


# =============================================================================
# build_db - uses the shared, session-scoped `small_db` fixture (built once)
# =============================================================================


def test_build_db_index_and_map_are_aligned(small_db):
    index, idx_map = small_db["index"], small_db["idx_map"]

    # One index item per descriptor, and one map entry per index item. If these
    # differ, every prediction would be attributed to the wrong animal.
    n_items = index.get_n_items()
    assert n_items == len(idx_map.image)
    assert idx_map.keypoints.shape == (n_items, 4)
    assert idx_map.responses.shape == (n_items,)


def test_build_db_stores_the_keypoints_of_each_image(small_db, small_subset, sift):
    # The index map rows of one image hold that image's SIFT keypoints, in the
    # order of its descriptors (for the match view and geometric
    # checks, which need to know where each database descriptor lies).
    idx_map = small_db["idx_map"]
    name = sorted(p.name for p in small_subset.db_dir.iterdir())[3]
    features = extract(small_subset.db_dir / name, sift)
    rows = idx_map.rows_of_image(name)

    expected = [(kp.pt[0], kp.pt[1], kp.size, kp.angle) for kp in features.kps]
    np.testing.assert_allclose(idx_map.keypoints[rows], expected, rtol=1e-6)
    np.testing.assert_allclose(
        idx_map.responses[rows], [kp.response for kp in features.kps], rtol=1e-6
    )


def test_build_db_contains_every_image_and_animal(small_db, small_subset):
    idx_map = small_db["idx_map"]
    expected_images = {p.name for p in small_subset.db_dir.iterdir()}

    assert set(idx_map.image_ids) == expected_images
    assert set(idx_map.identities) == {"z1", "z10", "z11", "z12"}


def test_build_db_respects_keypoint_limit(small_db):
    # SIFT is created with nfeatures=150, so no image may contribute more than
    # ~150 descriptors (OpenCV can return a few extra on ties, hence the margin).
    counts = np.bincount(small_db["idx_map"].image)
    assert counts.max() <= 160


def test_db_vector_finds_its_own_image(small_db):
    # Sanity check of the whole chain: a stored descriptor, used as a query,
    # must find itself (distance 0) and therefore its own image and animal.
    index, idx_map = small_db["index"], small_db["idx_map"]
    row = 42
    query = np.array([index.get_item_vector(row)], np.float32)
    (match,) = similarity_w_idx_filtering(
        index, idx_map, "?", query, "q.jpg", (), k_for_knn=1, scenario="closed"
    ).to_dict("records")
    assert match["n1_idx"] == 42
    assert match["n1_distance"] == pytest.approx(0.0, abs=1e-4)
    assert match["n1_img_id"] == idx_map.image_ids_of(row)


def test_build_db_invalid_inputs(tmp_path, sift):
    with pytest.raises(ValueError):
        build_db(str(tmp_path), sift, DIM, metric="cosine")
    with pytest.raises(FileNotFoundError):
        build_db(str(tmp_path / "missing"), sift, DIM, METRIC)


def test_build_db_rejects_the_image_list_separator_in_paths(
    tmp_path, small_subset, sift
):
    # predictions.csv lists a candidate's database images in one cell,
    # separated by ";", so a database path with ";" would break that list.
    db_dir = tmp_path / "db"
    shutil.copytree(small_subset.db_dir, db_dir)
    first = sorted(db_dir.iterdir())[0]
    first.rename(db_dir / f"z1_left_a;b{first.suffix}")

    with pytest.raises(ValueError, match=r"1 database image paths contain ';'"):
        build_db(str(db_dir), sift, DIM, METRIC)


def test_build_db_skips_non_image_files(tmp_path, small_subset, sift):
    # Regression: a non-image file in the database folder (here a
    # .txt that happens to have 3 name parts) crashed the build.
    db_dir = tmp_path / "db"
    shutil.copytree(small_subset.db_dir, db_dir)
    (db_dir / "my_notes_file.txt").write_text("not an image")

    _, idx_map = build_db(str(db_dir), sift, DIM, METRIC)

    assert set(idx_map.image_ids) == {p.name for p in small_subset.db_dir.iterdir()}


def test_build_db_skips_unreadable_images(tmp_path, small_subset, sift):
    # Regression: a corrupt image stopped the build. It is now
    # skipped with a warning and the rest of the database is built.
    db_dir = tmp_path / "db"
    shutil.copytree(small_subset.db_dir, db_dir)
    (db_dir / "z1_left_broken.jpg").write_bytes(b"not a jpeg")

    _, idx_map = build_db(str(db_dir), sift, DIM, METRIC)

    assert set(idx_map.image_ids) == {p.name for p in small_subset.db_dir.iterdir()}


def test_build_db_skips_images_with_too_few_keypoints(
    tmp_path, small_subset, sift, caplog
):
    # Database images need at least min_kps_ratio of nr_kps keypoints (by
    # default 75 of 150), like queries. A heavily blurred copy (about 10
    # keypoints) is left out with a warning. Blur, not downscaling: preproc
    # resizes every image to one width.
    db_dir = tmp_path / "db"
    shutil.copytree(small_subset.db_dir, db_dir)
    img = cv2.imread(str(db_dir / "z1_left_img-0000001.jpg"))
    cv2.imwrite(
        str(db_dir / "z1_left_img-blurred.jpg"), cv2.GaussianBlur(img, (0, 0), 61)
    )

    with caplog.at_level(logging.WARNING, logger="rapid.modules.database"):
        _, idx_map = build_db(str(db_dir), sift, DIM, METRIC)

    assert set(idx_map.image_ids) == {p.name for p in small_subset.db_dir.iterdir()}
    assert "z1_left_img-blurred.jpg" in caplog.text
    assert "fewer than 75 keypoints" in caplog.text


def test_build_db_leaves_unlabelled_images_out(tmp_path, small_subset, sift, caplog):
    # A filename without <id>_<viewpoint>_<rest> used to crash the build
    # (ValueError). It is unlabelled now, and an image without an identity
    # cannot be a database entry.
    db_dir = tmp_path / "db"
    shutil.copytree(small_subset.db_dir, db_dir)
    shutil.copy(db_dir / "z1_left_img-0000001.jpg", db_dir / "DSC01234.jpg")

    with caplog.at_level(logging.WARNING, logger="rapid.modules.database"):
        _, idx_map = build_db(str(db_dir), sift, DIM, METRIC)

    assert set(idx_map.image_ids) == {p.name for p in small_subset.db_dir.iterdir()}
    assert "Leaving 1 unlabelled images out of the database: DSC01234.jpg" in (
        caplog.text
    )


def test_build_db_takes_ids_from_the_label_table(tmp_path, small_subset, sift):
    # With a label table, image IDs, identities and paths come from
    # the table, not from the filenames (here: subfolders and new names).
    db_dir = tmp_path / "db"
    rows = []
    for i, src in enumerate(sorted(small_subset.db_dir.iterdir())):
        identity = src.name.split("_")[0]
        dst = db_dir / identity / f"photo{i}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)
        rows.append(
            {
                "image_id": f"img{i}",
                "identity": f"animal-{identity}",
                "path": f"{identity}/photo{i}.jpg",
            }
        )
    labels = validate_labels(pd.DataFrame(rows), db_dir)

    _, idx_map = build_db(str(db_dir), sift, DIM, METRIC, labels=labels)

    assert set(idx_map.image_ids) == {r["image_id"] for r in rows}
    assert set(idx_map.identities) == {r["identity"] for r in rows}


def test_features_from_the_database_equal_a_new_extraction(
    small_db, small_subset, sift
):
    # build_db adds each image's descriptors straight to the index,
    # and the database analysis and FalseTagFinder take them back
    # (features_from_index) instead of reading the image again. That relies
    # on the stored features being exactly (bit for bit, in SIFT's order)
    # what a new extraction gives.
    def keypoints(kps):
        return np.array(
            [(k.pt[0], k.pt[1], k.size, k.angle, k.response) for k in kps],
            np.float32,
        )

    index, idx_map = small_db["index"], small_db["idx_map"]
    for name in sorted(p.name for p in small_subset.db_dir.iterdir()):
        extracted = extract(small_subset.db_dir / name, sift)
        rows = idx_map.rows_of_image(name)
        stored = features_from_index(index, idx_map, rows)
        np.testing.assert_array_equal(stored.desc, extracted.desc)
        np.testing.assert_array_equal(keypoints(stored.kps), keypoints(extracted.kps))
        assert not stored.skipped


def test_sift_is_deterministic(small_subset):
    # Precondition for reproducible results: SIFT itself gives
    # identical descriptors for the same image. Any run-to-run variation in
    # RAPID must therefore come from Annoy's random trees, not from SIFT.
    img = preproc(str(next(small_subset.db_dir.iterdir())))
    _, d1 = cv2.SIFT.create(nfeatures=150).detectAndCompute(img, None)
    _, d2 = cv2.SIFT.create(nfeatures=150).detectAndCompute(img, None)
    np.testing.assert_array_equal(d1, d2)


# =============================================================================
# Reproducibility: same images + same seed -> byte-identical database
# =============================================================================


def _build(image_dir, save_dir, seed):
    save_dir.mkdir()
    sift = cv2.SIFT.create(nfeatures=150)
    index, idx_map = build_db(str(image_dir), sift, DIM, METRIC, seed=seed)
    if search_of(index) == "exact":
        return index.vectors.tobytes(), idx_map
    index_path = save_dir / "index.ann"
    index.save(str(index_path))
    return index_path.read_bytes(), idx_map


def test_build_db_same_seed_gives_identical_database(small_subset, tmp_path):
    bytes_a, map_a = _build(small_subset.db_dir, tmp_path / "a", seed=42)
    bytes_b, map_b = _build(small_subset.db_dir, tmp_path / "b", seed=42)
    assert bytes_a == bytes_b
    np.testing.assert_array_equal(map_a.image_ids, map_b.image_ids)
    np.testing.assert_array_equal(map_a.image, map_b.image)


def test_build_db_does_not_depend_on_folder_listing_order(
    small_subset, tmp_path, monkeypatch
):
    # os.listdir order differs between file systems (e.g. Linux vs Windows).
    # build_db sorts the names, so the item order in the index - and with it the
    # whole index - must not change when the listing comes back reversed.
    bytes_a, _ = _build(small_subset.db_dir, tmp_path / "a", seed=42)

    real_listdir = os.listdir
    monkeypatch.setattr(os, "listdir", lambda p: real_listdir(p)[::-1])
    bytes_b, _ = _build(small_subset.db_dir, tmp_path / "b", seed=42)

    assert bytes_a == bytes_b
