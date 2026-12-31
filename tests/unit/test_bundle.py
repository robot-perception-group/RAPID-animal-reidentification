"""
Unit tests for ``rapid.modules.bundle`` (the database bundle).

A tiny hand-made index (dimension 4, a few rows) stands in for a real database, so
every test runs in milliseconds.
"""

import json
import logging

import numpy as np
import pandas as pd
import pytest

from rapid.modules.bundle import (
    BUNDLE_FORMAT_VERSION,
    CURVES_FILE,
    DESCRIPTORS_FILE,
    INDEX_FILE,
    MANIFEST_FILE,
    ROWS_FILE,
    check_bundle_search,
    check_bundle_settings,
    load_bundle,
    save_bundle,
)
from rapid.modules.calc_similarity import similarity_w_idx_filtering
from rapid.modules.img_processing import PREPROC_WIDTH
from rapid.modules.index_map import IndexMap
from rapid.modules.inference import CURVE_GRID, ConfidenceCurve
from rapid.modules.search_index import index_from_vectors, index_vectors, search_of

pytestmark = pytest.mark.unit

DIM = 4
METRIC = "euclidean"
SETTINGS = {
    "seed": 42,
    "metric": METRIC,
    "dim": DIM,
    "annoy_trees": 2,
    "nr_kps": 3,
    "min_kps_ratio": 0.5,
    "preproc_width": PREPROC_WIDTH,
    "min_ratios_for_conf": 2,
}
# Fitted closed_correct and open curves; closed_false not fitted (too few ratios)
CURVES = (
    ConfidenceCurve(CURVE_GRID, np.linspace(3.0, 0.0, len(CURVE_GRID))),
    None,
    ConfidenceCurve(CURVE_GRID, np.linspace(0.0, 2.0, len(CURVE_GRID))),
)


def _parts(search="auto"):
    """Index, index map, label table and ratios of a 2-image, 2-ID database
    with 3 descriptors per image."""
    vectors = np.arange(6 * DIM, dtype=float).reshape(6, DIM)
    index = index_from_vectors(vectors, search, METRIC, seed=42, n_trees=2)
    idx_map = IndexMap(
        [0] * 3 + [1] * 3,
        ["a.jpg", "b.jpg"],
        # "007" must stay text, not become the number 7
        ["007", "z10"],
        np.arange(6 * 4, dtype=np.float32).reshape(6, 4),
        np.linspace(0.01, 0.06, 6, dtype=np.float32),
    )
    labels = pd.DataFrame(
        {
            "image_id": ["a.jpg", "b.jpg"],
            "identity": ["007", "z10"],
            "path": ["a.jpg", "sub/b.jpg"],
            "viewpoint": ["left", ""],
        }
    )
    ratios = {
        "closed_correct": np.array([0.1, 0.2]),
        "closed_false": np.array([]),  # may be empty
        "open": np.array([0.8, 0.9, 0.7]),
    }
    return index, idx_map, labels, ratios


def _nearest(index, idx_map, query):
    """The row found for one query vector, with either search."""
    matches = similarity_w_idx_filtering(
        index, idx_map, "?", np.array([query], np.float32), "q.jpg", (), 1, "closed"
    )
    return matches["n1_idx"].tolist(), matches["n1_distance"].tolist()


@pytest.fixture
def saved(tmp_path, search):
    index, idx_map, labels, ratios = _parts(search)
    folder = save_bundle(
        tmp_path / "database",
        index,
        idx_map,
        labels,
        ratios,
        SETTINGS,
        CURVES,
        image_dir=tmp_path / "imgs",
    )
    return folder, index, idx_map, labels, ratios


def test_round_trip_gives_back_every_part(saved):
    folder, index, idx_map, labels, ratios = saved

    bundle = load_bundle(folder)

    assert bundle.index.get_n_items() == index.get_n_items()
    assert bundle.index.get_item_vector(4) == index.get_item_vector(4)
    for key in ("image", "image_ids", "identities", "keypoints", "responses"):
        np.testing.assert_array_equal(
            getattr(bundle.idx_map, key), getattr(idx_map, key)
        )
    assert bundle.idx_map.image_number == idx_map.image_number
    assert bundle.idx_map.identities[0] == "007"
    assert bundle.idx_map.image.dtype == np.int32
    assert bundle.idx_map.keypoints.dtype == np.float32
    assert bundle.idx_map.responses.dtype == np.float32
    pd.testing.assert_frame_equal(bundle.labels, labels)
    for key, values in ratios.items():
        np.testing.assert_array_equal(bundle.ratios[key], values)
    # the curves as saved; a curve that was not fitted stays None
    assert bundle.curves[1] is None
    for loaded, curve in ((bundle.curves[0], CURVES[0]), (bundle.curves[2], CURVES[2])):
        np.testing.assert_array_equal(loaded.x, curve.x)
        np.testing.assert_array_equal(loaded.density, curve.density)


def test_manifest_records_settings_and_counts(saved, tmp_path):
    folder = saved[0]

    manifest = load_bundle(folder).manifest

    assert manifest["format_version"] == BUNDLE_FORMAT_VERSION
    assert manifest["settings"] == SETTINGS
    assert manifest["counts"]["images"] == 2
    assert manifest["counts"]["ids"] == 2
    assert manifest["counts"]["descriptors"] == 6
    assert manifest["counts"]["ratios"] == {
        "closed_correct": 2,
        "closed_false": 0,
        "open": 3,
    }
    assert manifest["image_dir"] == str(tmp_path / "imgs")
    assert manifest["curves_fitted"] == ["closed_correct", "open"]


def test_loaded_index_finds_the_same_neighbours(saved):
    folder, index, idx_map = saved[:3]
    query = [1.0, 2.0, 3.0, 4.0]

    loaded = load_bundle(folder, search_of(index)).index

    assert search_of(loaded) == search_of(index)
    assert _nearest(loaded, idx_map, query) == _nearest(index, idx_map, query)


def test_manifest_and_files_say_which_search_made_the_bundle(saved, search):
    folder = saved[0]
    assert load_bundle(folder).manifest["search"] == search
    assert (folder / DESCRIPTORS_FILE).is_file()
    # annoy's index only in a bundle made with annoy
    assert (folder / INDEX_FILE).is_file() == (search == "annoy")


def test_exact_search_reads_every_bundle(saved, blocked_annoy):
    # Also one made with annoy, on a computer that cannot load annoy
    folder, index = saved[0], saved[1]

    loaded = load_bundle(folder).index

    assert search_of(loaded) == "exact"
    np.testing.assert_array_equal(loaded.vectors, index_vectors(index, DIM))


def test_annoy_reads_every_bundle(saved, needs_annoy):
    # A bundle made without annoy gets its annoy index when it is loaded
    folder, index = saved[0], saved[1]

    loaded = load_bundle(folder, "annoy").index

    assert search_of(loaded) == "annoy"
    np.testing.assert_array_equal(index_vectors(loaded, DIM), index_vectors(index, DIM))


def test_saving_without_annoy_removes_the_index_of_the_old_bundle(saved):
    # index.ann of an earlier database must not stay next to other descriptors
    folder, old_index, idx_map, labels, ratios = saved
    if search_of(old_index) == "annoy":
        old_index.unload()  # Windows cannot delete a mapped file
    (folder / INDEX_FILE).write_bytes(b"old")

    save_bundle(folder, _parts("exact")[0], idx_map, labels, ratios, SETTINGS, CURVES)

    assert not (folder / INDEX_FILE).exists()


@pytest.mark.parametrize(
    "vectors, stored",
    [
        ([[0, 1, 2, 255]], np.uint8),  # as SIFT gives them
        ([[0, 1, 2, 256]], np.float32),
        ([[0, 1, 2, -1]], np.float32),
        ([[0, 1, 2, 0.5]], np.float32),
    ],
)
def test_descriptors_are_saved_without_loss(tmp_path, vectors, stored):
    vectors = np.array(vectors, np.float32)
    idx_map = IndexMap([0], ["a.jpg"], ["z1"], np.zeros((1, 4)), np.zeros(1))
    _, _, labels, ratios = _parts("exact")
    index = index_from_vectors(vectors, "exact", METRIC, seed=42)

    save_bundle(tmp_path, index, idx_map, labels, ratios, SETTINGS, CURVES)

    assert np.load(tmp_path / DESCRIPTORS_FILE).dtype == stored
    loaded = load_bundle(tmp_path, "exact").index.vectors
    assert loaded.dtype == np.float32
    np.testing.assert_array_equal(loaded, vectors)


@pytest.mark.parametrize("made_with, warns", [("annoy", True), ("exact", False)])
def test_a_bundle_of_the_other_search_warns(caplog, made_with, warns):
    # Its confidence curves come from the other search
    with caplog.at_level(logging.WARNING):
        check_bundle_search({"search": made_with}, "exact")
    assert ("Confidence scores may be less accurate" in caplog.text) is warns


def test_saving_again_replaces_the_old_bundle(saved):
    # A new build saved into the folder of an old bundle, as a second run
    # without db_bundle does. Annoy keeps a saved index memory-mapped from its
    # file, and Windows cannot overwrite a mapped file, so the old index is
    # released first (in a real run it is not in memory).
    folder, old_index, _, _, ratios = saved
    if search_of(old_index) == "annoy":
        old_index.unload()
    index, idx_map, labels, _ = _parts(search_of(old_index))
    new_ratios = dict(ratios, open=np.array([0.5]))

    save_bundle(folder, index, idx_map, labels, new_ratios, SETTINGS, CURVES)

    np.testing.assert_array_equal(load_bundle(folder).ratios["open"], [0.5])


def test_save_needs_every_setting(tmp_path):
    index, idx_map, labels, ratios = _parts()
    settings = {k: v for k, v in SETTINGS.items() if k != "nr_kps"}

    with pytest.raises(ValueError, match="nr_kps"):
        save_bundle(tmp_path, index, idx_map, labels, ratios, settings, CURVES)


def test_save_refuses_an_index_map_of_another_length_than_the_index(tmp_path):
    index, idx_map, labels, ratios = _parts()
    shorter = IndexMap(
        idx_map.image[:5],
        idx_map.image_ids,
        idx_map.identities,
        idx_map.keypoints[:5],
        idx_map.responses[:5],
    )

    with pytest.raises(ValueError, match="6 index rows, 5 index map rows"):
        save_bundle(tmp_path, index, shorter, labels, ratios, SETTINGS, CURVES)


def test_load_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        load_bundle(tmp_path / "nope")


def test_load_without_manifest_says_the_bundle_is_incomplete(saved):
    folder = saved[0]
    (folder / MANIFEST_FILE).unlink()

    with pytest.raises(FileNotFoundError, match="interrupted"):
        load_bundle(folder)


def test_load_other_format_version_asks_for_a_rebuild(saved):
    folder = saved[0]
    path = folder / MANIFEST_FILE
    manifest = json.loads(path.read_text())
    manifest["format_version"] = BUNDLE_FORMAT_VERSION + 1
    path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="rebuild"):
        load_bundle(folder)


def test_load_rows_of_another_database_raise(saved):
    # rows.npz from a different (smaller) database next to this index
    folder = saved[0]
    np.savez(
        folder / ROWS_FILE,
        image=np.zeros(1, dtype=np.int32),
        image_id=np.array(["a.jpg"]),
        identity=np.array(["007"]),
        keypoints=np.zeros((1, 4), dtype=np.float32),
        response=np.zeros(1, dtype=np.float32),
    )

    with pytest.raises(ValueError, match="does not belong together"):
        load_bundle(folder)


def test_load_rows_pointing_outside_the_image_table_raise(saved):
    # Every index row points to an image of the table
    folder = saved[0]
    with np.load(folder / ROWS_FILE) as rows:
        stored = dict(rows)
    stored["image"] = stored["image"].copy()
    stored["image"][-1] = 2  # the table has images 0 and 1
    np.savez(folder / ROWS_FILE, **stored)

    with pytest.raises(ValueError, match="damaged"):
        load_bundle(folder)


def test_same_settings_pass_silently(caplog):
    with caplog.at_level(logging.WARNING):
        check_bundle_settings(
            {"settings": SETTINGS},
            nr_kps=3,
            metric=METRIC,
            seed=42,
            min_ratios_for_conf=2,
        )
    assert caplog.records == []


@pytest.mark.parametrize(
    "run", [{"nr_kps": 150, "metric": METRIC}, {"nr_kps": 3, "metric": "angular"}]
)
def test_other_nr_kps_or_metric_stops_the_run(run):
    with pytest.raises(ValueError, match="rebuild"):
        check_bundle_settings(
            {"settings": SETTINGS}, seed=42, min_ratios_for_conf=2, **run
        )


def test_other_seed_only_warns(caplog):
    with caplog.at_level(logging.WARNING):
        check_bundle_settings(
            {"settings": SETTINGS},
            nr_kps=3,
            metric=METRIC,
            seed=7,
            min_ratios_for_conf=2,
        )
    assert "seed 42" in caplog.text


def test_other_preprocessing_width_stops_the_run():
    # Keypoints and descriptors of a bundle made with another resize width are
    # not comparable with this run's queries.
    manifest = {"settings": dict(SETTINGS, preproc_width=PREPROC_WIDTH + 100)}

    with pytest.raises(ValueError, match="preproc_width"):
        check_bundle_settings(
            manifest, nr_kps=3, metric=METRIC, seed=42, min_ratios_for_conf=2
        )


def test_other_min_ratios_for_conf_only_warns(caplog):
    # The bundle's curves were fitted with its own value; the run's value only
    # applies to a new build.
    with caplog.at_level(logging.WARNING):
        check_bundle_settings(
            {"settings": SETTINGS},
            nr_kps=3,
            metric=METRIC,
            seed=42,
            min_ratios_for_conf=30,
        )
    assert "min_ratios_for_conf=2" in caplog.text


def test_other_min_kps_ratio_only_warns(caplog):
    # Same descriptors, so the run goes on: the run's ratio applies to the
    # queries, the database keeps the images its own ratio let in.
    with caplog.at_level(logging.WARNING):
        check_bundle_settings(
            {"settings": SETTINGS},
            nr_kps=3,
            metric=METRIC,
            seed=42,
            min_ratios_for_conf=2,
            min_kps_ratio=1.0,
        )
    assert "min_kps_ratio=0.5, but this run uses 1.0" in caplog.text


@pytest.mark.parametrize("run_ratio, warns", [(1.0, False), (0.5, True)])
def test_bundle_without_min_kps_ratio_counts_as_one(caplog, run_ratio, warns):
    # A bundle saved before the setting existed was built with the full nr_kps
    # as the minimum.
    old = {k: v for k, v in SETTINGS.items() if k != "min_kps_ratio"}

    with caplog.at_level(logging.WARNING):
        check_bundle_settings(
            {"settings": old},
            nr_kps=3,
            metric=METRIC,
            seed=42,
            min_ratios_for_conf=2,
            min_kps_ratio=run_ratio,
        )
    assert ("min_kps_ratio=1.0" in caplog.text) is warns


def test_save_refuses_curves_off_the_grid(tmp_path):
    index, idx_map, labels, ratios = _parts()
    coarse = ConfidenceCurve(np.linspace(0, 1, 11), np.ones(11))

    with pytest.raises(ValueError, match="CURVE_GRID"):
        save_bundle(
            tmp_path, index, idx_map, labels, ratios, SETTINGS, (coarse, None, None)
        )


def test_save_needs_all_three_curves(tmp_path):
    index, idx_map, labels, ratios = _parts()

    with pytest.raises(ValueError, match="closed_correct, closed_false, open"):
        save_bundle(tmp_path, index, idx_map, labels, ratios, SETTINGS, CURVES[:2])


def test_load_without_curves_file_raises(saved):
    folder = saved[0]
    (folder / CURVES_FILE).unlink()

    with pytest.raises(FileNotFoundError, match=CURVES_FILE):
        load_bundle(folder)


def test_load_format_version_1_asks_for_a_rebuild(saved):
    # A bundle of format version 1: no curves.npz. The
    # version is checked before the files, so the message says what to do.
    folder = saved[0]
    (folder / CURVES_FILE).unlink()
    path = folder / MANIFEST_FILE
    manifest = json.loads(path.read_text())
    manifest["format_version"] = 1
    path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="format version 1.*rebuild"):
        load_bundle(folder)


def test_load_format_version_2_asks_for_a_rebuild(saved):
    # A bundle of format version 2: rows.npz with the image name and ID on
    # every row. It is refused, not read in another way.
    folder = saved[0]
    with np.load(folder / ROWS_FILE) as rows:
        stored = dict(rows)
    n_rows = len(stored["image"])
    np.savez(
        folder / ROWS_FILE,
        image_id=np.array(["a.jpg"] * n_rows),
        identity=np.array(["007"] * n_rows),
        keypoints=stored["keypoints"],
        response=stored["response"],
    )
    path = folder / MANIFEST_FILE
    manifest = json.loads(path.read_text())
    manifest["format_version"] = 2
    path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="format version 2.*rebuild"):
        load_bundle(folder)
