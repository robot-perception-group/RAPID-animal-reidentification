"""
Unit tests for ``rapid.modules.labels`` (the label table).

The images are empty files with an image extension: validation only checks
that the files exist, it never reads them.
"""

import pandas as pd
import pytest

from rapid.modules.labels import (
    IDENTITY,
    IMAGE_ID,
    PATH,
    UNKNOWN,
    VIEWPOINT,
    get_label_table,
    is_labelled,
    labels_from_filenames,
    load_label_table,
    only_image,
    validate_labels,
)
from rapid.modules.utils import get_ids_from_filename, list_image_files

pytestmark = pytest.mark.unit


def _touch(folder, *relative_paths):
    """Create empty files (and their subfolders) under folder."""
    for rel in relative_paths:
        path = folder / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")


def _write_csv(path, text):
    path.write_text(text, encoding="utf-8")
    return path


# =============================================================================
# is_labelled
# =============================================================================


@pytest.mark.parametrize("identity", ["z1", "007", "0", "unknown_2"])
def test_is_labelled_true_for_an_identity(identity):
    assert is_labelled(identity)


@pytest.mark.parametrize("identity", ["", "  ", UNKNOWN, " unknown "])
def test_is_labelled_false_for_empty_or_unknown(identity):
    assert not is_labelled(identity)


# =============================================================================
# load_label_table - values are read as text
# =============================================================================


def test_load_keeps_ids_as_written(tmp_path):
    # "007" would become 7 and "12" 12.0 if pandas guessed the types
    _touch(tmp_path, "a.jpg", "b.jpg", "c.jpg")
    csv_path = _write_csv(
        tmp_path / "labels.csv",
        "image_id,identity,path\n001,007,a.jpg\n002,12,b.jpg\n003,,c.jpg\n",
    )

    table = load_label_table(csv_path, tmp_path)

    assert table[IMAGE_ID].tolist() == ["001", "002", "003"]
    assert table[IDENTITY].tolist() == ["007", "12", ""]
    assert not is_labelled(table[IDENTITY].iloc[2])


def test_load_keeps_extra_columns(tmp_path):
    _touch(tmp_path, "a.jpg")
    csv_path = _write_csv(
        tmp_path / "labels.csv",
        "image_id,identity,path,viewpoint,camera\n1,z1,a.jpg,left,cam-3\n",
    )

    table = load_label_table(csv_path, tmp_path)

    assert table["viewpoint"].tolist() == ["left"]
    assert table["camera"].tolist() == ["cam-3"]


def test_load_ignores_excel_byte_order_mark(tmp_path):
    _touch(tmp_path, "a.jpg")
    csv_path = tmp_path / "labels.csv"
    csv_path.write_bytes("image_id,identity,path\n1,z1,a.jpg\n".encode("utf-8-sig"))

    table = load_label_table(csv_path, tmp_path)

    assert IMAGE_ID in table.columns


def test_load_missing_csv_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_label_table(tmp_path / "nope.csv", tmp_path)


# =============================================================================
# validate_labels - errors
# =============================================================================


def test_missing_required_column_raises(tmp_path):
    table = pd.DataFrame({IMAGE_ID: ["1"], PATH: ["a.jpg"]})

    with pytest.raises(ValueError, match="identity"):
        validate_labels(table, tmp_path)


def test_duplicate_image_id_raises(tmp_path):
    _touch(tmp_path, "a.jpg", "b.jpg")
    table = pd.DataFrame(
        {IMAGE_ID: ["1", "1"], IDENTITY: ["z1", "z2"], PATH: ["a.jpg", "b.jpg"]}
    )

    with pytest.raises(ValueError, match="duplicate image_id: 1"):
        validate_labels(table, tmp_path)


def test_empty_image_id_raises(tmp_path):
    _touch(tmp_path, "a.jpg")
    table = pd.DataFrame({IMAGE_ID: [""], IDENTITY: ["z1"], PATH: ["a.jpg"]})

    with pytest.raises(ValueError, match="no image_id"):
        validate_labels(table, tmp_path)


def test_all_problems_are_listed_at_once(tmp_path):
    _touch(tmp_path, "a.jpg")
    table = pd.DataFrame(
        {
            IMAGE_ID: ["1", "1", "2"],
            IDENTITY: ["z1", "z1", "z2"],
            PATH: ["a.jpg", "missing.jpg", ""],
        }
    )

    with pytest.raises(ValueError) as error:
        validate_labels(table, tmp_path)

    message = str(error.value)
    assert "duplicate image_id: 1" in message
    assert "missing.jpg" in message
    assert "(empty)" in message


# =============================================================================
# validate_labels - images not in the table, summary
# =============================================================================


def test_images_not_in_the_table_are_warned_about(tmp_path, caplog):
    _touch(tmp_path, "a.jpg", "extra.jpg", "sub/deep.png", "notes.txt")
    table = pd.DataFrame({IMAGE_ID: ["1"], IDENTITY: ["z1"], PATH: ["a.jpg"]})

    with caplog.at_level("WARNING", logger="rapid.modules.labels"):
        validate_labels(table, tmp_path)

    assert "2 images" in caplog.text
    assert "extra.jpg" in caplog.text
    assert "sub/deep.png" in caplog.text
    assert "notes.txt" not in caplog.text


def test_summary_counts_labelled_and_unlabelled(tmp_path, caplog):
    _touch(tmp_path, "a.jpg", "b.jpg", "c.jpg")
    table = pd.DataFrame(
        {
            IMAGE_ID: ["1", "2", "3"],
            IDENTITY: ["z1", "z1", UNKNOWN],
            PATH: ["a.jpg", "b.jpg", "c.jpg"],
        }
    )

    with caplog.at_level("INFO", logger="rapid.modules.labels"):
        validate_labels(table, tmp_path)

    assert "3 images, 2 labelled (1 identities), 1 unlabelled" in caplog.text


# =============================================================================
# validate_labels - a table with subfolders and optional columns
# =============================================================================


def test_table_with_subfolders_and_optional_columns_is_accepted(tmp_path):
    # int image_ids, subfolder paths, "unknown" identities, optional columns
    _touch(tmp_path, "Dan/1.jpg", "Dan/2.jpg", "Eve/3.jpg")
    table = pd.DataFrame(
        {
            IMAGE_ID: [0, 1, 2],
            IDENTITY: ["Dan", "Dan", UNKNOWN],
            PATH: ["Dan/1.jpg", "Dan/2.jpg", "Eve/3.jpg"],
            "viewpoint": ["left", "right", None],
            "bbox": [[0, 0, 10, 20], [1, 2, 3, 4], None],
        }
    )

    result = validate_labels(table, tmp_path)

    assert result[IMAGE_ID].tolist() == ["0", "1", "2"]
    assert [is_labelled(i) for i in result[IDENTITY]] == [True, True, False]
    assert result["bbox"].iloc[0] == [0, 0, 10, 20]
    # the caller's table is left unchanged
    assert table[IMAGE_ID].tolist() == [0, 1, 2]


def test_windows_separators_in_paths_are_accepted(tmp_path):
    _touch(tmp_path, "Dan/1.jpg")
    table = pd.DataFrame({IMAGE_ID: ["1"], IDENTITY: ["Dan"], PATH: ["Dan\\1.jpg"]})

    result = validate_labels(table, tmp_path)

    assert result[PATH].tolist() == ["Dan/1.jpg"]


def test_missing_values_become_empty_text(tmp_path):
    _touch(tmp_path, "a.jpg")
    table = pd.DataFrame({IMAGE_ID: ["1"], IDENTITY: [None], PATH: ["a.jpg"]})

    result = validate_labels(table, tmp_path)

    assert result[IDENTITY].tolist() == [""]


# =============================================================================
# labels_from_filenames - the default importer
# =============================================================================


def test_filename_importer_reads_identity_and_position(tmp_path):
    _touch(tmp_path, "z10_left_img-0000110.jpg", "z1_right_frame_54.png")

    table = labels_from_filenames(tmp_path)

    # sorted like list_image_files: "z10_..." < "z1_..." because "0" < "_"
    assert table[IMAGE_ID].tolist() == [
        "z10_left_img-0000110.jpg",
        "z1_right_frame_54.png",
    ]
    assert table[PATH].tolist() == table[IMAGE_ID].tolist()
    assert table[IDENTITY].tolist() == ["z10", "z1"]
    assert table[VIEWPOINT].tolist() == ["left", "right"]


def test_filename_without_the_pattern_is_unlabelled(tmp_path, caplog):
    _touch(tmp_path, "z1_left_a.jpg", "DSC01234.JPG", "IMG_1234.jpg")

    with caplog.at_level("WARNING", logger="rapid.modules.labels"):
        table = labels_from_filenames(tmp_path)

    by_id = table.set_index(IMAGE_ID)
    assert by_id.loc["DSC01234.JPG", IDENTITY] == UNKNOWN
    assert by_id.loc["IMG_1234.jpg", IDENTITY] == UNKNOWN
    assert by_id.loc["z1_left_a.jpg", IDENTITY] == "z1"
    assert "2 filenames" in caplog.text


def test_filename_importer_matches_get_ids_from_filename_on_demo_data(demo_paths):
    # Same IDs in the same order as the filename parsing used before 4.2, so
    # the database index, the analysis sample and the E2E results stay equal
    for folder in (demo_paths["db_dir"], demo_paths["query_dir"]):
        table = labels_from_filenames(folder)
        filenames = list_image_files(folder)

        assert table[IMAGE_ID].tolist() == filenames
        assert table[IDENTITY].tolist() == [
            get_ids_from_filename(f)[1] for f in filenames
        ]


# =============================================================================
# get_label_table - CSV when given, filenames otherwise
# =============================================================================


@pytest.mark.parametrize("table_path", [None, ""])
def test_get_label_table_defaults_to_filenames(tmp_path, table_path):
    _touch(tmp_path, "z1_left_a.jpg")

    table = get_label_table(tmp_path, table_path)

    assert table[IDENTITY].tolist() == ["z1"]


def test_get_label_table_reads_the_csv_when_given(tmp_path):
    _touch(tmp_path, "z1_left_a.jpg")
    csv_path = _write_csv(
        tmp_path / "labels.csv", "image_id,identity,path\n1,007,z1_left_a.jpg\n"
    )

    table = get_label_table(tmp_path, csv_path)

    assert table[IDENTITY].tolist() == ["007"]


# =============================================================================
# Demo label tables (data/demo/example_*_labels.csv)
# =============================================================================


@pytest.mark.parametrize("folder_key", ["db_dir", "query_dir"])
def test_demo_label_tables_match_the_demo_filenames(demo_paths, folder_key):
    # RAPID runs on the demo with these tables or with the filenames, and both
    # give the same results; this keeps the tables in sync with the images
    folder = demo_paths[folder_key]
    csv_path = folder.parent / f"{folder.name}_labels.csv"

    table = load_label_table(csv_path, folder)

    pd.testing.assert_frame_equal(table, labels_from_filenames(folder))


def test_only_image_keeps_the_row_of_one_image():
    table = pd.DataFrame(
        {
            IMAGE_ID: ["a", "b", "c"],
            IDENTITY: ["z1", "z2", "z3"],
            PATH: ["1.jpg", "2.jpg", "sub/1.jpg"],
        }
    )
    assert only_image(table, "1.jpg")[IMAGE_ID].tolist() == ["a"]
    with pytest.raises(ValueError, match="3.jpg is not in the label table"):
        only_image(table, "3.jpg")
