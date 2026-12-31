"""
Integration tests for the Rename tool (``rapid.tools.rename_imgs``): read the
metadata spreadsheet and copy images to RAPID's naming convention.

Uses the real demo files ``data/demo/example_rename/`` and
``data/demo/example_rename.xlsx`` (5 small images).
"""

import shutil

import pandas as pd
import pytest

from rapid.tools.rename_imgs import OUT_FOLDER, load_metadata, main, rename_and_copy

pytestmark = pytest.mark.integration


@pytest.fixture
def rename_setup(demo_paths, tmp_path):
    """Copy the demo rename images to a temp folder and create an output folder."""
    imgs = tmp_path / "imgs"
    shutil.copytree(demo_paths["rename_dir"], imgs)
    out = tmp_path / "renamed_images"
    out.mkdir()
    return imgs, out, demo_paths["rename_xlsx"]


def test_load_metadata_demo_xlsx(rename_setup):
    _, _, xlsx = rename_setup
    df = load_metadata(xlsx)
    assert {"filename", "img-ID", "animal-ID", "viewpoint"} <= set(df.columns)
    assert len(df) == 5


def test_rename_all_demo_images(rename_setup):
    imgs, out, xlsx = rename_setup
    df = load_metadata(xlsx)

    for _, row in df.iterrows():
        rename_and_copy(row, imgs, out)

    renamed = sorted(p.name for p in out.iterdir())
    assert len(renamed) == 5
    # Spot-check one: id18_left_img-0000318.jpg -> zeb18 / left / img-0000318
    assert "zeb18_left_img-0000318.jpg" in renamed
    # Every output name must be parseable by RAPID: exactly 3 "_"-separated parts
    # (underscores inside the fields are replaced by "-").
    assert all(len(name.split("_")) == 3 for name in renamed)
    # Originals are copied, not moved.
    assert len(list(imgs.iterdir())) == 5


def test_rename_replaces_underscores_inside_fields(rename_setup):
    imgs, out, _ = rename_setup
    row = pd.Series(
        {
            "filename": "id17_l-img-0000303.jpg",
            "img-ID": "frame_303",
            "animal-ID": "zeb_17",
            "viewpoint": "left",
        }
    )
    rename_and_copy(row, imgs, out)
    assert (out / "zeb-17_left_frame-303.jpg").is_file()


def test_rename_missing_source_image_is_skipped(rename_setup):
    imgs, out, _ = rename_setup
    row = pd.Series(
        {"filename": "ghost.jpg", "img-ID": "1", "animal-ID": "a", "viewpoint": "l"}
    )
    rename_and_copy(row, imgs, out)  # must log a warning, not crash
    assert list(out.iterdir()) == []


def test_rename_name_clash_raises_clear_error(rename_setup):
    # It called exit(), which would have closed the GUI too
    imgs, out, _ = rename_setup
    row = pd.Series(
        {
            "filename": "id17_l-img-0000303.jpg",
            "img-ID": "1",
            "animal-ID": "a",
            "viewpoint": "l",
        }
    )
    rename_and_copy(row, imgs, out)
    with pytest.raises(FileExistsError):
        rename_and_copy(row, imgs, out)  # same target name a second time


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
def test_rename_keeps_ids_as_written(rename_setup, suffix):
    # Regression: "007" became "7" and "12" became "12.0" (pandas guessed the
    # column types), so renamed images got wrong IDs
    imgs, out, _ = rename_setup
    meta = pd.DataFrame(
        {
            "filename": ["id17_l-img-0000303.jpg", "id18_left_img-0000318.jpg"],
            "img-ID": ["0303", "0318"],
            "animal-ID": ["007", "12"],
            "viewpoint": ["left", "left"],
        }
    )
    path = out.parent / f"meta{suffix}"
    if suffix == ".csv":
        meta.to_csv(path, index=False)
    else:
        # A typical spreadsheet: the 12 is a number cell, the 007 a text cell
        meta.assign(**{"animal-ID": ["007", 12]}).to_excel(path, index=False)

    for _, row in load_metadata(path).iterrows():
        rename_and_copy(row, imgs, out)

    assert sorted(p.name for p in out.iterdir()) == [
        "007_left_0303.jpg",
        "12_left_0318.jpg",
    ]


@pytest.mark.parametrize(
    "content, suffix",
    [
        ("filename,animal-ID\nx.jpg,a\n", ".csv"),  # required columns missing
        ("whatever", ".txt"),  # unsupported format
    ],
)
def test_load_metadata_rejects_bad_files(tmp_path, content, suffix):
    path = tmp_path / f"meta{suffix}"
    path.write_text(content)
    with pytest.raises(ValueError):
        load_metadata(path)


def test_main_takes_the_two_paths_and_returns_0(rename_setup):
    imgs, _, xlsx = rename_setup
    assert main(["--images", str(imgs), "--spreadsheet", str(xlsx)]) == 0
    out = imgs.parent / OUT_FOLDER
    assert len(list(out.glob("*.jpg"))) == 5


def test_main_needs_both_paths(rename_setup):
    imgs, _, _ = rename_setup
    with pytest.raises(SystemExit):
        main(["--images", str(imgs)])


def test_main_returns_1_on_a_name_clash(rename_setup):
    imgs, _, xlsx = rename_setup
    args = ["--images", str(imgs), "--spreadsheet", str(xlsx)]
    assert main(args) == 0
    assert main(args) == 1  # the copies are there already
