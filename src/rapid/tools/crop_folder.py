"""
crop_folder.py - the crops of an image folder, without a GUI toolkit.

The crop tool of the GUI (rapid.gui.crop_window) shows the images of a folder
one by one; the user draws one rectangle per image. This module has
everything of it that is not a widget:

- the images of the folder, its subfolders included (``list_images``)
- where the crops go: ``<folder>_crops/`` next to the folder, with the same
  subfolders and file names (``crops_dir``)
- one crop per image: saving it cuts the rectangle out of the image at its
  full resolution; removing it deletes the file
- ``crops.csv`` in the crops folder: the rectangle of every crop (path, x, y,
  w, h in pixels of the original image), so the tool shows them again when
  the folder is opened again

The original images are never changed.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import cv2
import numpy as np

from rapid.modules.img_processing import load_img
from rapid.modules.utils import is_image_file

CROPS_SUFFIX = "_crops"
CROPS_FILE = "crops.csv"
CROPS_COLUMNS = ("path", "x", "y", "w", "h")
MIN_SIZE = 4  # px of the original image: a smaller rectangle is not a crop
JPEG_QUALITY = 95

Box = tuple[int, int, int, int]  # x, y, w, h in pixels of the original image


def crops_dir(folder) -> Path:
    """The crops folder of an image folder: ``<folder>_crops`` next to it."""
    folder = Path(folder).resolve()
    return folder.parent / f"{folder.name}{CROPS_SUFFIX}"


def list_images(folder) -> list[str]:
    """Sorted paths of the images in ``folder`` and its subfolders, relative
    to it, with "/" between the parts."""
    folder = Path(folder)
    images = []
    for root, dirs, files in os.walk(folder):
        dirs.sort()
        for name in sorted(files):
            path = Path(root) / name
            if is_image_file(path):
                images.append(path.relative_to(folder).as_posix())
    return images


def clamp_box(box, width: int, height: int) -> Box | None:
    """
    A rectangle as a crop of an image of ``width`` x ``height`` px: whole
    pixels, a positive size and inside the image. None if less than MIN_SIZE
    px is left on a side (a click instead of a drag).

    ``box`` is (x, y, w, h); w and h may be negative (drawn up or left).
    """
    x, y, w, h = (float(value) for value in box)
    left, right = sorted((x, x + w))
    top, bottom = sorted((y, y + h))
    left, top = max(0, round(left)), max(0, round(top))
    right, bottom = min(width, round(right)), min(height, round(bottom))
    if right - left < MIN_SIZE or bottom - top < MIN_SIZE:
        return None
    return left, top, right - left, bottom - top


def write_image(path: Path, image: np.ndarray) -> None:
    """Write an image in the format of its extension (JPEG at quality 95).
    Encoded here and written by numpy, so a path with any characters works,
    on Windows too."""
    extension = path.suffix.lower()
    params = (
        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        if extension in (".jpg", ".jpeg")
        else []
    )
    ok, data = cv2.imencode(extension, image, params)
    if not ok:
        raise ValueError(f"cannot write an image as {extension}: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    data.tofile(str(path))


class CropFolder:
    """The images of a folder and their crops."""

    def __init__(self, folder):
        self.folder = Path(folder)
        if not self.folder.is_dir():
            raise FileNotFoundError(f"There is no folder {self.folder}")
        self.out_dir = crops_dir(self.folder)
        self.images = list_images(self.folder)
        self.boxes: dict[str, Box] = self._read_boxes()

    @property
    def crops_file(self) -> Path:
        return self.out_dir / CROPS_FILE

    def image_path(self, image: str) -> Path:
        return self.folder / image

    def crop_path(self, image: str) -> Path:
        return self.out_dir / image

    def load(self, image: str) -> np.ndarray:
        """The image as RAPID reads it (OpenCV, turned upright by its EXIF
        orientation). Raises FileNotFoundError or UnreadableImageError."""
        return load_img(str(self.image_path(image)))

    def box(self, image: str) -> Box | None:
        return self.boxes.get(image)

    def is_cropped(self, image: str) -> bool:
        return image in self.boxes

    @property
    def nr_cropped(self) -> int:
        return sum(image in self.boxes for image in self.images)

    def save(self, image: str, pixels: np.ndarray, box) -> Box | None:
        """
        Crop ``pixels`` (the loaded image) to ``box`` and save it as the crop
        of ``image``, replacing the one before. Returns the rectangle as
        saved, or None, with nothing saved, if it is too small.
        """
        height, width = pixels.shape[:2]
        box = clamp_box(box, width, height)
        if box is None:
            return None
        x, y, w, h = box
        write_image(self.crop_path(image), pixels[y : y + h, x : x + w])
        self.boxes[image] = box
        self._write_boxes()
        return box

    def remove(self, image: str) -> None:
        """Delete the crop of ``image``, if it has one."""
        if image not in self.boxes:
            return
        del self.boxes[image]
        self.crop_path(image).unlink(missing_ok=True)
        self._write_boxes()

    def _read_boxes(self) -> dict[str, Box]:
        if not self.crops_file.is_file():
            return {}
        boxes = {}
        with open(self.crops_file, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    boxes[row["path"]] = tuple(
                        int(row[key]) for key in CROPS_COLUMNS[1:]
                    )
                except (KeyError, TypeError, ValueError):
                    continue  # a row that is not a crop: left out
        return boxes

    def _write_boxes(self) -> None:
        """Write crops.csv, sorted by path. Through a temporary file, so a
        crash never leaves half a file."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.crops_file.with_suffix(".csv.tmp")
        with open(temporary, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CROPS_COLUMNS)
            for image in sorted(self.boxes):
                writer.writerow((image, *self.boxes[image]))
        os.replace(temporary, self.crops_file)
