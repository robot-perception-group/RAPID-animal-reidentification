"""
Unit tests for the crops of an image folder (``rapid.tools.crop_folder``):
which images a folder has, where their crops go, and saving,
removing and reading them back. No GUI is needed.
"""

import cv2
import numpy as np
import pytest

from rapid.modules.img_processing import UnreadableImageError
from rapid.tools.crop_folder import (
    CROPS_FILE,
    MIN_SIZE,
    CropFolder,
    clamp_box,
    crops_dir,
    list_images,
)

pytestmark = pytest.mark.unit


def _image(width=60, height=40):
    """A BGR image whose pixel (x, y) is (x, y, 7), so a crop shows where it
    came from."""
    image = np.zeros((height, width, 3), np.uint8)
    image[..., 0] = np.arange(width)[None, :]
    image[..., 1] = np.arange(height)[:, None]
    image[..., 2] = 7
    return image


@pytest.fixture
def folder(tmp_path):
    """images/a.png, images/b.jpg, images/z1/c.png and two files that are not
    images."""
    root = tmp_path / "images"
    (root / "z1").mkdir(parents=True)
    cv2.imwrite(str(root / "a.png"), _image())
    cv2.imwrite(str(root / "b.jpg"), _image())
    cv2.imwrite(str(root / "z1" / "c.png"), _image())
    (root / "notes.txt").write_text("not an image")
    (root / "Thumbs.db").write_bytes(b"")
    return root


def test_crops_go_next_to_the_folder(tmp_path):
    assert crops_dir(tmp_path / "images") == tmp_path / "images_crops"
    # A trailing separator does not change it
    assert crops_dir(str(tmp_path / "images") + "/") == tmp_path / "images_crops"


def test_images_of_the_folder_and_its_subfolders_in_order(folder):
    assert list_images(folder) == ["a.png", "b.jpg", "z1/c.png"]


@pytest.mark.parametrize(
    "box, expected",
    [
        ((10, 5, 20, 15), (10, 5, 20, 15)),
        # Drawn up and to the left
        ((30, 20, -20, -15), (10, 5, 20, 15)),
        # Rounded to whole pixels
        ((10.4, 5.6, 19.8, 14.6), (10, 6, 20, 14)),
        # Cut to the image
        ((-5, -5, 30, 30), (0, 0, 25, 25)),
        ((50, 30, 100, 100), (50, 30, 10, 10)),
    ],
)
def test_box_becomes_a_crop_inside_the_image(box, expected):
    assert clamp_box(box, 60, 40) == expected


@pytest.mark.parametrize(
    "box",
    [
        (10, 10, 0, 0),  # a click
        (10, 10, MIN_SIZE - 1, 20),
        (10, 10, 20, MIN_SIZE - 1),
        (70, 10, 20, 20),  # outside the image
    ],
)
def test_box_too_small_or_outside_is_no_crop(box):
    assert clamp_box(box, 60, 40) is None


def test_new_folder_has_no_crops_and_no_crops_folder(folder):
    crops = CropFolder(folder)
    assert crops.images == ["a.png", "b.jpg", "z1/c.png"]
    assert crops.nr_cropped == 0
    assert not crops.is_cropped("a.png")
    assert crops.box("a.png") is None
    assert not crops.out_dir.exists()


def test_missing_folder_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="no folder"):
        CropFolder(tmp_path / "missing")


def test_save_writes_the_cut_out_part_at_full_resolution(folder):
    crops = CropFolder(folder)
    pixels = crops.load("a.png")
    assert crops.save("a.png", pixels, (10, 5, 20, 15)) == (10, 5, 20, 15)

    crop = cv2.imread(str(folder.parent / "images_crops" / "a.png"))
    assert crop.shape == (15, 20, 3)
    # Its top left pixel is pixel (10, 5) of the image: the same part
    assert tuple(crop[0, 0]) == (10, 5, 7)
    assert crops.is_cropped("a.png") and crops.nr_cropped == 1
    # The original is unchanged
    assert cv2.imread(str(folder / "a.png")).shape == (40, 60, 3)


def test_crop_keeps_the_subfolder_and_the_format(folder):
    crops = CropFolder(folder)
    crops.save("z1/c.png", crops.load("z1/c.png"), (0, 0, 10, 10))
    crops.save("b.jpg", crops.load("b.jpg"), (0, 0, 10, 10))
    out = folder.parent / "images_crops"
    assert (out / "z1" / "c.png").read_bytes()[:4] == b"\x89PNG"
    assert (out / "b.jpg").read_bytes()[:2] == b"\xff\xd8"  # JPEG


def test_too_small_box_saves_nothing(folder):
    crops = CropFolder(folder)
    assert crops.save("a.png", crops.load("a.png"), (10, 10, 1, 1)) is None
    assert not crops.is_cropped("a.png")
    assert not crops.out_dir.exists()


def test_save_again_replaces_the_crop(folder):
    crops = CropFolder(folder)
    pixels = crops.load("a.png")
    crops.save("a.png", pixels, (10, 5, 20, 15))
    crops.save("a.png", pixels, (0, 0, 8, 6))
    assert crops.box("a.png") == (0, 0, 8, 6)
    assert cv2.imread(str(crops.crop_path("a.png"))).shape == (6, 8, 3)
    assert crops.nr_cropped == 1


def test_boxes_are_read_back_when_the_folder_is_opened_again(folder):
    crops = CropFolder(folder)
    crops.save("z1/c.png", crops.load("z1/c.png"), (1, 2, 30, 20))
    crops.save("a.png", crops.load("a.png"), (10, 5, 20, 15))

    lines = (crops.out_dir / CROPS_FILE).read_text(encoding="utf-8").splitlines()
    assert lines == ["path,x,y,w,h", "a.png,10,5,20,15", "z1/c.png,1,2,30,20"]
    again = CropFolder(folder)
    assert again.boxes == {"a.png": (10, 5, 20, 15), "z1/c.png": (1, 2, 30, 20)}


def test_remove_deletes_the_crop_and_its_row(folder):
    crops = CropFolder(folder)
    crops.save("a.png", crops.load("a.png"), (10, 5, 20, 15))
    crops.remove("a.png")
    assert not crops.crop_path("a.png").exists()
    assert not crops.is_cropped("a.png")
    assert CropFolder(folder).boxes == {}
    # An image without a crop: nothing happens
    crops.remove("b.jpg")


def test_broken_rows_of_the_crops_file_are_left_out(folder):
    out = folder.parent / "images_crops"
    out.mkdir()
    (out / CROPS_FILE).write_text(
        "path,x,y,w,h\na.png,1,2,30,20\nb.jpg,x,,3,4\n", encoding="utf-8"
    )
    assert CropFolder(folder).boxes == {"a.png": (1, 2, 30, 20)}


def test_unreadable_image_raises(folder):
    (folder / "broken.jpg").write_bytes(b"not a jpeg")
    crops = CropFolder(folder)
    with pytest.raises(UnreadableImageError):
        crops.load("broken.jpg")
