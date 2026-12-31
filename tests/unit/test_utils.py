"""
Unit tests for ``rapid.modules.utils``.

Unit test = one function, tiny hand-made inputs, no real images, milliseconds.
Every test below follows the same three-step pattern ("Arrange - Act - Assert"):
  1. Arrange: build the input,
  2. Act:     call the function under test,
  3. Assert:  check the output with ``assert``.
"""

import csv
import os

import pandas as pd
import pytest

from rapid.modules.utils import (
    DEFAULT_MIN_KPS_RATIO,
    DEFAULT_MIN_RATIOS_FOR_CONF,
    DEFAULT_SEED,
    PREDICTIONS_FILE,
    STATUS_FEW_KEYPOINTS,
    STATUS_IDENTIFIED,
    STATUS_IN_DATABASE,
    format_top_ids,
    get_ids_from_filename,
    is_image_file,
    list_image_files,
    normalize_optional_path,
    parse_min_kps_ratio,
    parse_min_ratios_for_conf,
    parse_save_matches,
    parse_seed,
    parse_topN_ids_match,
    prediction_columns,
    required_folder,
    required_folder_or_image,
    save_prediction_results_csv,
    store_prediction_result,
    store_skipped_query,
)

# Mark EVERY test in this file as a unit test (lets you run `pytest -m unit`).
pytestmark = pytest.mark.unit


# =============================================================================
# get_ids_from_filename - parses "<animalID>_<viewpoint>_<frameID>.<ext>"
# =============================================================================


def test_get_ids_from_filename_standard_name():
    img_id, animal_id, viewpoint = get_ids_from_filename("z10_left_img-0000110.jpg")

    # img_id is the whole filename (used as a unique image key everywhere)
    assert img_id == "z10_left_img-0000110.jpg"
    assert animal_id == "z10"
    assert viewpoint == "left"


def test_get_ids_from_filename_extra_underscores_kept_in_frame_part():
    # Only the first two "_" separate fields; the rest belongs to the frame ID.
    _, animal_id, viewpoint = get_ids_from_filename("tiger18_unknownvp_frame_54.png")
    assert animal_id == "tiger18"
    assert viewpoint == "unknownvp"


# @pytest.mark.parametrize runs the same test once per value in the list.
# Each run is reported separately, so you can see exactly which input failed.
@pytest.mark.parametrize(
    "bad_name",
    [
        "noseparators.jpg",  # no "_" at all
        "z1_left.jpg",  # only 2 parts, frame ID missing
    ],
)
def test_get_ids_from_filename_rejects_bad_names(bad_name):
    # pytest.raises checks that the code inside the `with` block raises this error.
    with pytest.raises(ValueError):
        get_ids_from_filename(bad_name)


# =============================================================================
# normalize_optional_path - cleans optional config paths
# =============================================================================


@pytest.mark.parametrize(
    "raw",
    [None, "", "   ", "''", '""', ".", "'.'"],
)
def test_normalize_optional_path_empty_values_become_none(raw):
    # All "nothing given" variants a user might type in the YAML must mean None.
    assert normalize_optional_path(raw) is None


def test_normalize_optional_path_strips_quotes_and_normalizes():
    raw = "  '/some/dir/../db/index.ann'  "
    assert normalize_optional_path(raw) == os.path.normpath("/some/db/index.ann")


# =============================================================================
# is_image_file / list_image_files - only images reach the pipeline
# =============================================================================


@pytest.mark.parametrize("name", ["a.jpg", "b.JPEG", "c.png", "d.Tif", "e.bmp"])
def test_is_image_file_accepts_image_extensions_in_any_case(tmp_path, name):
    (tmp_path / name).write_bytes(b"")
    assert is_image_file(tmp_path / name)


def test_is_image_file_rejects_other_files_folders_and_missing(tmp_path):
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "folder.jpg").mkdir()
    assert not is_image_file(tmp_path / "notes.txt")
    assert not is_image_file(tmp_path / "folder.jpg")
    assert not is_image_file(tmp_path / "missing.jpg")


def test_list_image_files_returns_sorted_images_only(tmp_path):
    for name in ["z2_left_1.jpg", "z1_left_1.png", "Thumbs.db", "z1_notes_x.txt"]:
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "subfolder").mkdir()
    assert list_image_files(tmp_path) == ["z1_left_1.png", "z2_left_1.jpg"]


# =============================================================================
# required_folder - q_imgs / db_imgs must be existing folders
# =============================================================================


def test_required_folder_cleans_an_existing_folder(tmp_path):
    # Quotes (pasted Windows paths) and a trailing slash are removed, like for
    # the optional paths; without that the save folder would land inside it.
    cfg = {"db_imgs": f'"{tmp_path}/"'}
    assert required_folder(cfg, "db_imgs") == str(tmp_path)


@pytest.mark.parametrize("value", [None, "", "missing", "a_file.txt"])
def test_required_folder_names_the_key_when_not_a_folder(tmp_path, value):
    (tmp_path / "a_file.txt").write_text("x")
    if value:
        value = str(tmp_path / value)
    with pytest.raises(FileNotFoundError, match="'q_imgs'"):
        required_folder({"q_imgs": value}, "q_imgs")


def test_required_folder_or_image_takes_both(tmp_path):
    image = tmp_path / "z1_left_1.JPG"
    image.write_bytes(b"")
    cfg = {"q_imgs": f'"{image}"'}
    assert required_folder_or_image(cfg, "q_imgs") == str(image)
    cfg = {"q_imgs": f"{tmp_path}/"}
    assert required_folder_or_image(cfg, "q_imgs") == str(tmp_path)


@pytest.mark.parametrize("value", [None, "", "missing.jpg", "a_file.txt"])
def test_required_folder_or_image_names_the_key(tmp_path, value):
    (tmp_path / "a_file.txt").write_text("x")
    if value:
        value = str(tmp_path / value)
    with pytest.raises(FileNotFoundError, match="'q_imgs'.*folder or image"):
        required_folder_or_image({"q_imgs": value}, "q_imgs")


# =============================================================================
# store_prediction_result / save_prediction_results_csv - predictions.csv
# =============================================================================


def _top_ids(rows):
    """Helper: build a topN_ids DataFrame like inference_w_confidence_scores does."""
    return pd.DataFrame(rows, columns=["n1_animal_id", "weighted_ids"])


def _store(results, image_id, identity, pred, conf, top, **kwargs):
    """store_prediction_result with path = image_id and fixed detail values;
    each candidate gets one database image, <ID>.jpg."""
    images = {animal_id: [f"{animal_id}.jpg"] for animal_id in top["n1_animal_id"]}
    kwargs = {
        "candidate_images": images,
        "ratio": 0.5,
        "n_keypoints": 150,
        **kwargs,
    }
    store_prediction_result(
        results, image_id, image_id, identity, pred, conf, top, **kwargs
    )


def _read_csv(csv_path):
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def test_prediction_columns():
    assert prediction_columns(topN=3) == [
        "query_image",
        "query_path",
        "status",
        "query_id",
        "predicted_id",
        "same_ids",
        "confidence",
        "weight1",
        "nr_images1",
        "images1",
        "candidate2",
        "weight2",
        "nr_images2",
        "images2",
        "candidate3",
        "weight3",
        "nr_images3",
        "images3",
        "weight_ratio",
        "nr_keypoints",
        "copy_of",
    ]
    # Viewpoint columns only when viewpoint estimation is on, at the end
    assert prediction_columns(topN=3, viewpoint=True)[-3:] == [
        "query_viewpoint",
        "db_viewpoint",
        "viewpoint_mismatch",
    ]


def test_store_prediction_result_row_layout():
    results = []
    top = _top_ids([("z1", 0.7), ("z2", 0.2), ("z3", 0.1)])

    store_prediction_result(
        results,
        "img-1",
        "left/z1_1.jpg",
        "z1",
        "z1",
        0.9,
        top,
        candidate_images={
            "z1": ["left/z1_7.jpg", "z1_2.jpg"],
            "z2": ["z2_1.jpg"],
            "z3": [],
        },
        ratio=0.29,
        n_keypoints=150,
        topN=5,
    )

    # The prediction's weight and images, then (candidate, weight, images) for
    # the next IDs; several images in one cell, separated by ";", and their
    # number in the cell before
    expected = {
        "query_image": "img-1",
        "query_path": "left/z1_1.jpg",
        "status": STATUS_IDENTIFIED,
        "query_id": "z1",
        "predicted_id": "z1",
        "same_ids": True,
        "confidence": 0.9,
        "weight1": 0.7,
        "nr_images1": 2,
        "images1": "left/z1_7.jpg;z1_2.jpg",
        "candidate2": "z2",
        "weight2": 0.2,
        "nr_images2": 1,
        "images2": "z2_1.jpg",
        "candidate3": "z3",
        "weight3": 0.1,
        "nr_images3": 0,
        "images3": "",
        "weight_ratio": 0.29,
        "nr_keypoints": 150,
    }
    assert list(results[0].items()) == list(expected.items())  # order too


def test_store_prediction_result_with_viewpoint():
    results = []
    viewpoint = {
        "query_viewpoint": "12.00°",
        "db_viewpoint": "40.50°",
        "viewpoint_mismatch": False,
    }
    _store(
        results, "q.jpg", "z1", "z1", 0.9, _top_ids([("z1", 1)]), viewpoint=viewpoint
    )
    assert {k: results[0][k] for k in viewpoint} == viewpoint


def test_store_prediction_result_wrong_prediction_marked_false():
    results = []
    _store(results, "q.jpg", "z1", "z2", 0.4, _top_ids([("z2", 1)]))
    assert results[0]["same_ids"] is False


def test_store_prediction_result_unlabelled_query_has_empty_same_ids():
    # An unlabelled query is identified, but has no same_ids value
    results = []
    _store(
        results, "q.jpg", "unknown", "z2", 0.4, _top_ids([("z2", 1)]), labelled=False
    )
    row = results[0]
    assert (row["predicted_id"], row["confidence"], row["same_ids"]) == (
        "z2",
        0.4,
        "",
    )


def test_predictions_csv_name_columns_and_unlabelled_rows(tmp_path, caplog):
    results = []
    top = _top_ids([("z0", 1.0)])
    _store(results, "a.jpg", "z0", "z0", 0.8, top)  # correct
    _store(results, "b.jpg", "z9", "z0", 0.3, top)  # wrong
    _store(results, "c.jpg", "", "z0", 0.9, top, labelled=False)

    with caplog.at_level("INFO", logger="rapid"):
        csv_path = save_prediction_results_csv(results, tmp_path, topN=5)

    # Always the same name; the accuracy is not in the filename
    assert csv_path == str(tmp_path / PREDICTIONS_FILE)
    with open(csv_path, newline="") as f:
        header, *body = list(csv.reader(f))
    assert header == prediction_columns(topN=5)
    # Every data row has as many columns as the header, otherwise columns are
    # shifted when opened in Excel / pandas.
    assert all(len(r) == len(header) for r in body)

    rows = _read_csv(csv_path)
    assert [r["query_image"] for r in rows] == ["a.jpg", "b.jpg", "c.jpg"]
    assert [r["same_ids"] for r in rows] == ["True", "False", ""]
    first = rows[0]
    assert (first["weight1"], first["nr_images1"], first["images1"]) == (
        "1.0",
        "1",
        "z0.jpg",
    )
    # Fewer candidates than topN: their columns are empty
    assert first["candidate2"] == first["nr_images2"] == first["images2"] == ""
    # 1 of the 2 labelled queries correct; the unlabelled one is not counted
    assert "top-1 accuracy 50.0% (1 of 2 labelled queries correct)" in caplog.text


def test_skipped_queries_are_listed_but_not_counted_in_accuracy(tmp_path, caplog):
    # A query skipped because it is a copy of a database image (or
    # has too few keypoints) gets a row with its reason, but no prediction, and
    # must not change the accuracy.
    results = []
    top = _top_ids([("z0", 0.6), ("z1", 0.4)])
    _store(results, "z0_l_1.jpg", "z0", "z0", 0.8, top)  # correct
    store_skipped_query(
        results,
        "z1_l_2.jpg",
        "z1_l_2.jpg",
        "z1",
        STATUS_IN_DATABASE,
        copy_of="z1_l_9.jpg (ID z1)",
    )
    store_skipped_query(results, "z2_l_3.jpg", "z2_l_3.jpg", "z2", STATUS_FEW_KEYPOINTS)

    with caplog.at_level("INFO", logger="rapid"):
        csv_path = save_prediction_results_csv(results, tmp_path, topN=5)

    assert "1 identified, 2 skipped; top-1 accuracy 100.0% (1 of 1" in caplog.text
    rows = _read_csv(csv_path)
    assert [r["status"] for r in rows] == [
        STATUS_IDENTIFIED,
        STATUS_IN_DATABASE,
        STATUS_FEW_KEYPOINTS,
    ]
    copy_row = rows[1]
    assert copy_row["copy_of"] == "z1_l_9.jpg (ID z1)"
    assert copy_row["query_path"] == "z1_l_2.jpg" and copy_row["query_id"] == "z1"
    assert copy_row["predicted_id"] == copy_row["confidence"] == ""
    assert copy_row["weight1"] == copy_row["same_ids"] == copy_row["nr_images1"] == ""


def test_predictions_csv_is_utf8_whatever_the_system_encoding(tmp_path, monkeypatch):
    # Windows' default for open() is cp1252, which cannot write "ő"
    # or "日", and the review reads UTF-8. Here every open() of the module
    # without an encoding gets cp1252, as on Windows, on any system.
    import rapid.modules.utils as utils

    def open_as_on_windows(*args, **kwargs):
        kwargs.setdefault("encoding", "cp1252")
        return open(*args, **kwargs)

    monkeypatch.setattr(utils, "open", open_as_on_windows, raising=False)
    results = []
    top = _top_ids([("hős_日本", 1.0)])
    _store(results, "béka_ő_日本.jpg", "hős_日本", "hős_日本", 0.8, top)

    csv_path = save_prediction_results_csv(results, tmp_path, topN=5)

    with open(csv_path, newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    assert row["query_image"] == "béka_ő_日本.jpg"
    assert row["predicted_id"] == "hős_日本"


# =============================================================================
# format_top_ids (helper for the per-query log line)
# =============================================================================


def test_format_top_ids_lists_best_candidates_in_order():
    top = pd.DataFrame(
        {"n1_animal_id": ["z1", "z10", "z12"], "weighted_ids": [0.5124, 0.2, 0.09]}
    )
    assert format_top_ids(top) == "z1:0.512 z10:0.200 z12:0.090"
    assert format_top_ids(top, n=1) == "z1:0.512"


# =============================================================================
# parse_seed (the ``seed`` config value)
# =============================================================================


def test_parse_seed_missing_or_empty_uses_default():
    # An empty "seed:" line in YAML is read as None.
    assert parse_seed(None) == DEFAULT_SEED


@pytest.mark.parametrize("value", [0, 7, 2**32 - 1])
def test_parse_seed_accepts_whole_numbers_in_range(value):
    assert parse_seed(value) == value


@pytest.mark.parametrize("value", [-1, 2**32, 1.5, "42", True])
def test_parse_seed_rejects_everything_else(value):
    # "42" (quoted in YAML) and True are typos; silently converting them would
    # hide that the run is not using the seed the user meant.
    with pytest.raises(ValueError, match="seed"):
        parse_seed(value)


# -----------------------------------------------------------------------------
# parse_topN_ids_match - 2 to 15: at least 2, or the runner-up ID is always cut
# away; at most 15, or predictions.csv gets mostly empty column groups
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("value", [2, 10, 15])
def test_parse_topN_ids_match_accepts_two_to_fifteen(value):
    assert parse_topN_ids_match(value) == value


@pytest.mark.parametrize("value", [1, 0, -3, 16, 100_000, True, 2.5, "10", None])
def test_parse_topN_ids_match_rejects_invalid(value):
    # 1 would make every ratio 0 and every confidence 1.
    with pytest.raises(ValueError, match="topN_ids_match"):
        parse_topN_ids_match(value)


# -----------------------------------------------------------------------------
# parse_min_kps_ratio - share of nr_kps keypoints an image needs
# -----------------------------------------------------------------------------


def test_parse_min_kps_ratio_missing_or_empty_uses_default():
    assert parse_min_kps_ratio(None) == DEFAULT_MIN_KPS_RATIO == 0.5


@pytest.mark.parametrize("value", [0, 0.5, 1, 1.0])
def test_parse_min_kps_ratio_accepts_zero_to_one(value):
    parsed = parse_min_kps_ratio(value)
    assert parsed == value and isinstance(parsed, float)


@pytest.mark.parametrize("value", [-0.1, 1.5, 50, True, "0.5"])
def test_parse_min_kps_ratio_rejects_invalid(value):
    # 50 is a percentage typed by mistake; "0.5" is quoted in the YAML
    with pytest.raises(ValueError, match="min_kps_ratio"):
        parse_min_kps_ratio(value)


# -----------------------------------------------------------------------------
# parse_min_ratios_for_conf - fewest ratios a confidence curve is fitted on
# -----------------------------------------------------------------------------


def test_parse_min_ratios_for_conf_missing_or_empty_uses_default():
    assert parse_min_ratios_for_conf(None) == DEFAULT_MIN_RATIOS_FOR_CONF


@pytest.mark.parametrize("value", [2, 30, 500])
def test_parse_min_ratios_for_conf_accepts_two_or_more(value):
    assert parse_min_ratios_for_conf(value) == value


@pytest.mark.parametrize("value", [1, 0, -3, True, 2.5, "30"])
def test_parse_min_ratios_for_conf_rejects_invalid(value):
    # A density curve needs at least two points.
    with pytest.raises(ValueError, match="min_ratios_for_conf"):
        parse_min_ratios_for_conf(value)


# -----------------------------------------------------------------------------
# parse_save_matches - whether a run writes its matches file
# -----------------------------------------------------------------------------


def test_parse_save_matches_missing_or_empty_is_on():
    assert parse_save_matches(None) is True


@pytest.mark.parametrize("value", [True, False])
def test_parse_save_matches_accepts_true_and_false(value):
    assert parse_save_matches(value) is value


@pytest.mark.parametrize("value", [1, 0, "true", "no"])
def test_parse_save_matches_rejects_everything_else(value):
    with pytest.raises(ValueError, match="save_matches"):
        parse_save_matches(value)
