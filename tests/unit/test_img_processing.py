"""
Unit tests for ``rapid.modules.img_processing`` (Module-1: PreProc).

Uses only the synthetic image from conftest.py (``synthetic_bgr_image``), or
writes it to a temporary file when a function needs a path.
"""

import cv2
import numpy as np
import pytest

from rapid.modules.img_processing import (
    UnreadableImageError,
    grayscale,
    load_color,
    load_img,
    normalize,
    preproc,
    resize_fix_ar,
)

pytestmark = pytest.mark.unit


# =============================================================================
# load_img
# =============================================================================


def test_load_img_reads_written_image(tmp_path, synthetic_bgr_image):
    path = tmp_path / "img.png"  # PNG = lossless, so pixels must match exactly
    cv2.imwrite(str(path), synthetic_bgr_image)

    loaded = load_img(str(path))

    np.testing.assert_array_equal(loaded, synthetic_bgr_image)


def test_load_img_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_img(str(tmp_path / "missing.jpg"))


def test_load_img_unreadable_file_raises_its_own_error(tmp_path):
    # A text file with an image extension: OpenCV returns None, and load_img
    # turns that into an error instead of passing None further down the pipeline.
    # It is not FileNotFoundError: the file exists, it just cannot be decoded,
    # and the pipelines skip such images.
    fake = tmp_path / "not_really.jpg"
    fake.write_text("hello")
    with pytest.raises(UnreadableImageError, match="cannot read image"):
        load_img(str(fake))


def test_load_img_empty_file_raises_its_own_error(tmp_path):
    # An empty buffer makes cv2.imdecode raise instead of returning None
    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    with pytest.raises(UnreadableImageError, match="cannot read image"):
        load_img(str(empty))


def test_load_img_reads_a_path_with_non_ascii_characters(tmp_path, synthetic_bgr_image):
    # Cv2.imread cannot open such a path on Windows. The image is
    # written by numpy for the same reason (cv2.imwrite cannot either).
    folder = tmp_path / "Zürich_ősz_日本"
    folder.mkdir()
    path = folder / "béka_é.png"
    ok, data = cv2.imencode(".png", synthetic_bgr_image)
    assert ok
    data.tofile(str(path))

    loaded = load_img(str(path))

    np.testing.assert_array_equal(loaded, synthetic_bgr_image)


def test_load_img_turns_by_the_exif_orientation_as_imread_does(tmp_path):
    # Reading the bytes and decoding them must give what cv2.imread
    # gave, the turn by the EXIF orientation included
    image_module = pytest.importorskip("PIL.Image")
    pixels = np.zeros((20, 40, 3), np.uint8)
    pixels[:, :10] = 255
    image = image_module.fromarray(pixels)
    exif = image.getexif()
    exif[0x0112] = 6  # orientation: turned by 90 degrees
    path = tmp_path / "turned.jpg"
    image.save(path, exif=exif)

    loaded = load_img(str(path))

    assert loaded.shape == (40, 20, 3)
    np.testing.assert_array_equal(loaded, cv2.imread(str(path)))


# =============================================================================
# grayscale
# =============================================================================


def test_grayscale_drops_colour_channel(synthetic_bgr_image):
    gray = grayscale(synthetic_bgr_image)
    # (H, W, 3) -> (H, W): one channel, same height and width
    assert gray.shape == synthetic_bgr_image.shape[:2]
    assert gray.dtype == np.uint8


# =============================================================================
# resize_fix_ar - resize to a fixed width, keep aspect ratio
# =============================================================================


@pytest.mark.parametrize("target_width", [224, 800])  # downscale and upscale paths
def test_resize_fix_ar_keeps_aspect_ratio(synthetic_bgr_image, target_width):
    h, w = synthetic_bgr_image.shape[:2]  # 300 x 400

    resized = resize_fix_ar(synthetic_bgr_image, target_width)

    assert resized.shape[1] == target_width
    # Height is truncated with int(), so allow up to 1 pixel rounding difference.
    assert abs(resized.shape[0] - target_width * h / w) < 1


# =============================================================================
# normalize - stretch pixel values to the full [0, 255] range
# =============================================================================


def test_normalize_stretches_to_full_range():
    # A low-contrast image with values only between 50 and 100.
    img = np.linspace(50, 100, num=100, dtype=np.float32).reshape(10, 10)
    img = img.astype(np.uint8)

    out = normalize(img)

    assert out.min() == 0
    assert out.max() == 255


def test_normalize_works_in_place():
    # Documents current behaviour: the input array itself is modified and returned.
    # Good to know when reusing an image after preprocessing.
    img = np.array([[10, 20], [30, 40]], dtype=np.uint8)
    out = normalize(img)
    assert out is img


# =============================================================================
# preproc - the full chain: load -> resize to width 224 -> grayscale -> normalize
# =============================================================================


def test_preproc_output_format(tmp_path, synthetic_bgr_image):
    path = tmp_path / "img.png"
    cv2.imwrite(str(path), synthetic_bgr_image)

    out = preproc(str(path))

    # This is the exact format SIFT receives in RAPID.
    assert out.ndim == 2  # grayscale
    assert out.shape[1] == 224  # fixed width
    assert out.shape[0] == int(224 * 300 / 400)  # aspect ratio kept
    assert out.dtype == np.uint8
    assert out.min() == 0 and out.max() == 255  # normalized


# =============================================================================
# load_color - the image the review screen shows
# =============================================================================


def test_load_color_keeps_the_colours_at_the_size_of_the_preprocessed_image(
    tmp_path, synthetic_bgr_image
):
    path = tmp_path / "img.png"
    cv2.imwrite(str(path), synthetic_bgr_image)

    out = load_color(str(path))

    # The keypoints of preproc are in the coordinates of this image
    assert out.shape == (*preproc(str(path)).shape, 3)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, resize_fix_ar(synthetic_bgr_image, 224))


def test_load_color_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_color(str(tmp_path / "missing.png"))
