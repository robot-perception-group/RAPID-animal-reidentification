"""
image_processing.py

Functions for general image processing, including loading, resizing, converting to
grayscale, and normalizing images.
"""

import os

import cv2
import numpy as np

# Width (px) every image is resized to before SIFT. Keypoint positions are in
# this frame; the database bundle records it (bundle.py).
PREPROC_WIDTH = 224


class UnreadableImageError(ValueError):
    """The file exists but OpenCV cannot decode it (corrupt or unsupported
    format). The pipelines catch this, skip the image and carry on."""


def load_img(img_path: str) -> np.ndarray:
    """
    Loads an image from the specified file path.

    The file is read by numpy and decoded by OpenCV, because ``cv2.imread``
    cannot open a path with non-ASCII characters on Windows. The result is the
    same as ``cv2.imread``'s, including the turn by the EXIF orientation.

    Args:
    - img_path (str): Path to the image file.

    Returns:
    - img (numpy.ndarray): Loaded image.
    """
    if not os.path.isfile(img_path):
        raise FileNotFoundError(f"Image file not found at {img_path}")
    data = np.fromfile(img_path, dtype=np.uint8)
    # OpenCV raises on an empty buffer instead of returning None
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise UnreadableImageError(
            f"cannot read image {img_path} (corrupt or unsupported format)"
        )
    return img


def grayscale(cv2_img: np.ndarray) -> np.ndarray:
    """
    Converts a color image to grayscale using efficient in-place conversion.

    Args:
    - cv2_img (np.ndarray): Input image in BGR format.

    Returns:
    - np.ndarray: Grayscale image.
    """
    gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
    return gray


def resize_fix_ar(cv2_img: np.ndarray, desired_width: int) -> np.ndarray:
    """
    Resizes an image while maintaining the aspect ratio, with dynamic interpolation
    method selection based on scaling direction.

    Args:
    - cv2_img (np.ndarray): Input image to be resized.
    - desired_width (int): Desired width of the output image.

    Returns:
    - np.ndarray: Resized image.
    """
    (h, w) = cv2_img.shape[:2]
    aspect_ratio = h / w
    new_height = int(desired_width * aspect_ratio)

    # Check if downscaling or upscaling
    if desired_width < w:
        # Downscaling: Use INTER_AREA (best for shrinking)
        interpolation_method = cv2.INTER_AREA
    else:
        # Upscaling: Use INTER_CUBIC (best for enlarging)
        interpolation_method = cv2.INTER_CUBIC

    resized = cv2.resize(
        cv2_img, (desired_width, new_height), interpolation=interpolation_method
    )

    return resized


def normalize(cv2_img: np.ndarray) -> np.ndarray:
    """
    Normalizes an image in-place to the given range [0, 255].

    Args:
    - cv2_img (np.ndarray): Input image to be normalized.

    Returns:
    - np.ndarray: Normalized image.
    """
    cv2.normalize(cv2_img, cv2_img, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    return cv2_img


def preproc(bobox_path: str) -> np.ndarray:
    """
    Processes an image by loading, resizing, converting to grayscale, and normalizing
    in the most efficient way possible.

    Args:
    - bobox_path (str): Path to the image file to be processed.

    Returns:
    - np.ndarray: Processed image.
    """
    raw_bobox = load_img(bobox_path)
    bobox = resize_fix_ar(raw_bobox, PREPROC_WIDTH)
    bobox = grayscale(bobox)
    bobox = normalize(bobox)
    return bobox


def load_color(img_path: str) -> np.ndarray:
    """
    An image for the screen: in colour (BGR), at the size of the preprocessed
    image, so the keypoints of ``preproc`` are in its coordinates. It is not
    normalized: the colours stay those of the file.

    Raises FileNotFoundError and UnreadableImageError as ``load_img``.
    """
    return resize_fix_ar(load_img(img_path), PREPROC_WIDTH)
