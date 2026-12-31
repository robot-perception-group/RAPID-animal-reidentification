"""
Copies images from input folder into an automatically created "renamed_images"
directory, and renames them to RAPID filename convention using metadata from a CSV,
XLS, or XLSX file.

    python -m rapid.tools.rename_imgs --images DIR --spreadsheet FILE

The start screen of the GUI runs it so ("Rename images"); there is no
command of its own.
"""

import argparse
import logging
import shutil
import sys
from pathlib import Path

import pandas as pd

# The folder the copies go to, next to the image folder
OUT_FOLDER = "renamed_images"
LOG_FILE = "rename_images.log"


def load_metadata(meta_path: Path) -> pd.DataFrame:
    """Load the metadata from a CSV or Excel file."""
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")

    # Read every cell as text, and empty cells as "" (not "nan"), so IDs such
    # as "007" or "12" are written as given, not as "7" or "12.0"
    suffix = meta_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(meta_path, dtype=str, keep_default_na=False)
    elif suffix in {".xls", ".xlsx"}:
        df = pd.read_excel(meta_path, dtype=str, keep_default_na=False)
    else:
        raise ValueError("Unsupported file format (.csv, .xls, or .xlsx supported)")

    required_columns = ["filename", "img-ID", "animal-ID", "viewpoint"]
    if not all(col in df.columns for col in required_columns):
        raise ValueError(f"Metadata must contains: {required_columns}")

    return df


def rename_and_copy(row: pd.Series, imgs_path: Path, save_dir: Path) -> bool:
    """Rename and copy a single image based on metadata row. False if the
    image is not there (a warning is logged). Raises a FileExistsError if
    the new name is taken: two rows give the same name, or the folder holds
    the copies of an earlier rename."""
    old_filename = str(row["filename"])
    src_image = imgs_path / old_filename

    if not src_image.exists():
        logging.warning(f"Image not found: {src_image}")
        return False

    img_ID = str(row["img-ID"]).replace("_", "-")
    animal_ID = str(row["animal-ID"]).replace("_", "-")
    viewpoint = str(row["viewpoint"]).replace("_", "-")

    new_filename = f"{animal_ID}_{viewpoint}_{img_ID}{src_image.suffix}"
    dst_image = save_dir / new_filename

    if dst_image.exists():
        raise FileExistsError(
            f"Destination image already exists: {dst_image} (two rows give "
            f"the same name, or {save_dir} holds an earlier rename)"
        )

    shutil.copy2(src_image, dst_image)
    logging.info(f"Renamed {old_filename} --> {new_filename}")
    return True


def out_dir_of(imgs_path) -> Path:
    """Where the copies of the images of ``imgs_path`` go."""
    return Path(imgs_path).parent / OUT_FOLDER


def rename_images(imgs_path: Path, meta_path: Path, save_dir: Path) -> int:
    """Copy every image the spreadsheet names into ``save_dir`` under its
    new name; the number copied."""
    df_meta = load_metadata(meta_path)
    copied = sum(
        rename_and_copy(row, imgs_path, save_dir) for _, row in df_meta.iterrows()
    )
    logging.info(f"Copied {copied} of {len(df_meta)} images to {save_dir}")
    return copied


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy images under RAPID names (ID_viewpoint_image) from a "
        "spreadsheet; the copies go to renamed_images/ next to the image folder"
    )
    parser.add_argument("--images", required=True, help="the folder of the images")
    parser.add_argument(
        "--spreadsheet",
        required=True,
        help="CSV or Excel file with the columns filename, img-ID, animal-ID "
        "and viewpoint",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Main function to rename and copy images based on metadata; 0 if it
    went through, 1 (with the reason logged) if not"""
    args = _parse_args(argv)
    imgs_path, meta_data_path = Path(args.images), Path(args.spreadsheet)

    # SAVE DIR
    save_dir = out_dir_of(imgs_path)
    save_dir.mkdir(parents=True, exist_ok=True)

    # INIT LOGGING
    log_file = save_dir / LOG_FILE
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )

    logging.info(f"Images directory: {imgs_path}")
    logging.info(f"Meta data directory: {meta_data_path}")
    logging.info(f"Save directory: {save_dir}")
    logging.info("----- Starting image renaming process... -----")

    try:
        rename_images(imgs_path, meta_data_path, save_dir)
    except (OSError, ValueError) as error:
        logging.error(str(error))
        return 1

    logging.info("----- Finished image renaming process. -----")
    return 0


if __name__ == "__main__":
    sys.exit(main())
