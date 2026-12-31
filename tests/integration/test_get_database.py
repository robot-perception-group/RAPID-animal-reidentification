"""
Integration tests for ``bundle.get_database``: what RAPID and
FalseTagFinder call to load the database bundle given in the config, or to
build, analyse and save a new one.
"""

import json
import logging

import cv2
import numpy as np
import pandas as pd
import pytest

from rapid.modules.bundle import (
    BUNDLE_DIR,
    OLD_DATABASE_KEYS,
    get_database,
    reject_old_database_keys,
)
from rapid.modules.calc_similarity import similarity_w_idx_filtering
from rapid.modules.labels import labels_from_filenames
from rapid.modules.search_index import search_of

pytestmark = pytest.mark.integration

NR_KPS = 150


def _get(
    bundle_path,
    db_imgs,
    save_dir,
    db_labels_path=None,
    nr_kps=NR_KPS,
    min_kps_ratio=1.0,
    search="auto",
):
    return get_database(
        bundle_path=bundle_path,
        db_imgs=db_imgs,
        db_labels_path=db_labels_path,
        save_dir=str(save_dir),
        sift_extractor=cv2.SIFT.create(nfeatures=nr_kps),
        dim=128,
        metric="euclidean",
        seed=42,
        topN_ids_match=10,
        conf_score_limit=500,
        min_ratios_for_conf=2,  # the small subset gives only ~16 ratios
        min_kps_ratio=min_kps_ratio,
        search=search,
    )


@pytest.fixture(scope="module")
def built(small_subset, tmp_path_factory):
    """A database built (and saved as a bundle) by get_database, once."""
    save_dir = tmp_path_factory.mktemp("built")
    return save_dir, _get(None, small_subset.db_dir, save_dir)


def test_building_saves_a_bundle(built):
    save_dir, _ = built
    assert (save_dir / BUNDLE_DIR / "manifest.json").is_file()
    # the confidence plot belongs to the bundle
    assert (save_dir / BUNDLE_DIR / "confidence_score_hist_and_kde.png").is_file()
    # the bundle replaces the separate files
    assert not list(save_dir.glob("*.npy"))
    assert not list(save_dir.glob("*.pkl"))


def test_loading_gives_what_building_gave(built, small_subset, tmp_path):
    save_dir, (index, idx_map, labels, curves) = built

    loaded_index, loaded_map, loaded_labels, loaded_curves = _get(
        save_dir / BUNDLE_DIR, small_subset.db_dir, tmp_path
    )

    assert loaded_index.get_n_items() == index.get_n_items()
    # The same matches for a whole database image, its own rows left out
    rows = idx_map.rows_of_image(idx_map.image_ids[1])
    vectors = np.array([index.get_item_vector(row) for row in rows], np.float32)
    found, loaded_found = (
        similarity_w_idx_filtering(i, idx_map, "?", vectors, "q", rows, 10, "closed")
        for i in (index, loaded_index)
    )
    pd.testing.assert_frame_equal(loaded_found, found)
    for key in ("image", "image_ids", "identities", "keypoints", "responses"):
        np.testing.assert_array_equal(getattr(loaded_map, key), getattr(idx_map, key))
    pd.testing.assert_frame_equal(loaded_labels, labels)
    # same ratios -> same curves, so the same confidence for every query (the
    # small database has no closed-set false ratio, so that curve is None)
    ratios = np.linspace(0.05, 0.95, 19)
    for loaded_curve, curve in zip(loaded_curves, curves, strict=True):
        if curve is None:
            assert loaded_curve is None
            continue
        np.testing.assert_array_equal(
            loaded_curve.evaluate(ratios), curve.evaluate(ratios)
        )


def test_loading_reads_the_curves_without_fitting(
    built, small_subset, tmp_path, monkeypatch
):
    # The curves are stored in the bundle, so loading it fits
    # nothing (and needs no statsmodels)
    import rapid.modules.bundle as bundle_module

    def no_fit(*args, **kwargs):
        raise AssertionError("curves fitted while loading a bundle")

    monkeypatch.setattr(bundle_module, "fit_confidence_curves", no_fit)
    save_dir, _ = built

    *_, curves = _get(save_dir / BUNDLE_DIR, small_subset.db_dir, tmp_path)

    assert curves[0] is not None and curves[2] is not None
    # nor is the plot drawn again: it is in the bundle folder already
    assert not list(tmp_path.glob("confidence_score_hist_and_kde.*"))


def test_loading_ignores_db_labels_with_a_warning(
    built, small_subset, tmp_path, caplog
):
    save_dir, _ = built
    table = tmp_path / "labels.csv"
    labels_from_filenames(small_subset.db_dir).to_csv(table, index=False)

    with caplog.at_level(logging.WARNING):
        _get(save_dir / BUNDLE_DIR, small_subset.db_dir, tmp_path, table)

    assert "db_labels is ignored" in caplog.text


def test_loading_with_another_nr_kps_stops(built, small_subset, tmp_path):
    save_dir, _ = built
    with pytest.raises(ValueError, match="nr_kps"):
        _get(save_dir / BUNDLE_DIR, small_subset.db_dir, tmp_path, nr_kps=200)


def test_bundle_records_min_kps_ratio(built):
    save_dir, _ = built
    manifest = json.loads((save_dir / BUNDLE_DIR / "manifest.json").read_text())
    assert manifest["settings"]["min_kps_ratio"] == 1.0


def test_loading_with_another_min_kps_ratio_warns_and_loads(
    built, small_subset, tmp_path, caplog
):
    save_dir, (index, *_rest) = built

    with caplog.at_level(logging.WARNING):
        loaded_index, *_rest = _get(
            save_dir / BUNDLE_DIR, small_subset.db_dir, tmp_path, min_kps_ratio=0.5
        )

    assert "min_kps_ratio=1.0, but this run uses 0.5" in caplog.text
    assert loaded_index.get_n_items() == index.get_n_items()


def test_a_computer_without_annoy_uses_a_database_made_with_annoy(
    built, small_subset, tmp_path, caplog, needs_annoy, blocked_annoy
):
    save_dir, (index, *_rest) = built
    with caplog.at_level(logging.WARNING):
        loaded_index, *_rest = _get(
            save_dir / BUNDLE_DIR, small_subset.db_dir, tmp_path
        )
    assert search_of(index) == "annoy" and search_of(loaded_index) == "exact"
    assert (
        "built with the default search (annoy), but this run uses the exact search"
        in caplog.text
    )


@pytest.mark.parametrize("key", OLD_DATABASE_KEYS)
def test_old_database_settings_stop_the_run(key):
    with pytest.raises(ValueError, match="db_bundle"):
        reject_old_database_keys({key: "/some/saved/file"})


def test_empty_old_database_settings_are_harmless():
    reject_old_database_keys(dict.fromkeys(OLD_DATABASE_KEYS))
