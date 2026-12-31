"""
labels.py

The label table: which individual each image shows. Without one, the IDs
are parsed from the filenames. Its columns:

- image_id: unique per image (any text; for filename labels, the filename)
- identity: the individual; empty or "unknown" means unlabelled
- path: the image file, relative to the image folder (subfolders allowed)

Optional columns (viewpoint, bbox, date, species, ...) and any extra columns are
kept. Every value is text, so "007" stays "007" and "12" does not become "12.0".

- validate_labels(table, folder): checks a table and returns it as text
- load_label_table(csv_path, folder): reads a CSV table and validates it
- labels_from_filenames(folder): the table from <id>_<viewpoint>_<rest> filenames
- get_label_table(folder, table_path): the CSV table if given, else filenames
"""

import logging
import os
import posixpath

import pandas as pd

from rapid.modules.utils import get_ids_from_filename, is_image_file, list_image_files

logger = logging.getLogger(__name__)

IMAGE_ID = "image_id"
IDENTITY = "identity"
PATH = "path"
VIEWPOINT = "viewpoint"  # optional: the side seen, e.g. left / right
REQUIRED_COLUMNS = (IMAGE_ID, IDENTITY, PATH)

# The value for an unknown individual
UNKNOWN = "unknown"

# How many offending values an error or warning lists before "... and N more"
_PREVIEW = 10


def is_labelled(identity) -> bool:
    """False for an empty identity or ``UNKNOWN``, True otherwise."""
    value = str(identity).strip()
    return value not in ("", UNKNOWN)


def _preview(values) -> str:
    values = list(values)
    shown = ", ".join(values[:_PREVIEW])
    if len(values) > _PREVIEW:
        shown += f" ... and {len(values) - _PREVIEW} more"
    return shown


def _as_text(value) -> str:
    """Cell value as stripped text; missing values (None, NaN) become ""."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    return str(value).strip()


def _normalize_path(path: str) -> str:
    """Relative path with "/" separators, so Windows tables match on Linux."""
    return posixpath.normpath(path.replace("\\", "/")) if path else ""


def _images_in_folder(folder) -> set:
    """Relative paths ("/"-separated) of every image file in folder and below."""
    found = set()
    for root, _, files in os.walk(folder):
        for name in files:
            full = os.path.join(root, name)
            if is_image_file(full):
                rel = os.path.relpath(full, folder)
                found.add(_normalize_path(rel))
    return found


def validate_labels(table: pd.DataFrame, folder) -> pd.DataFrame:
    """
    Check a label table against its image folder and return it as text.

    Raises a ValueError listing every problem at once: a missing required
    column, an empty or duplicate image_id, or a path that is not a file in
    ``folder``. Warns about images in the folder (subfolders included) that
    are not in the table; they are ignored. Logs a one-line summary.

    The returned copy has the required columns as stripped text (missing
    values -> "") and paths with "/" separators; other columns are unchanged.
    """
    missing_columns = [c for c in REQUIRED_COLUMNS if c not in table.columns]
    if missing_columns:
        raise ValueError(
            f"The label table has no column {', '.join(missing_columns)}. "
            f"Required columns: {', '.join(REQUIRED_COLUMNS)}."
        )

    table = table.copy()
    for column in REQUIRED_COLUMNS:
        table[column] = table[column].map(_as_text)
    table[PATH] = table[PATH].map(_normalize_path)

    problems = []

    empty_ids = table.index[table[IMAGE_ID] == ""]
    if len(empty_ids):
        problems.append(
            f"{len(empty_ids)} rows have no image_id "
            f"(rows {_preview(str(i) for i in empty_ids)})"
        )

    ids = table.loc[table[IMAGE_ID] != "", IMAGE_ID]
    duplicates = sorted(ids[ids.duplicated()].unique())
    if duplicates:
        problems.append(f"duplicate image_id: {_preview(duplicates)}")

    missing_files = [
        p for p in table[PATH] if not p or not os.path.isfile(os.path.join(folder, p))
    ]
    if missing_files:
        problems.append(
            f"{len(missing_files)} paths are not files in {folder}: "
            f"{_preview(p or '(empty)' for p in missing_files)}"
        )

    if problems:
        raise ValueError("Invalid label table:\n- " + "\n- ".join(problems))

    not_in_table = sorted(_images_in_folder(folder) - set(table[PATH]))
    if not_in_table:
        logger.warning(
            "%d images in %s are not in the label table and are ignored: %s",
            len(not_in_table),
            folder,
            _preview(not_in_table),
        )

    labelled = table[IDENTITY].map(is_labelled)
    logger.info(
        "Label table for %s: %d images, %d labelled (%d identities), "
        "%d unlabelled, %d not in the table",
        folder,
        len(table),
        labelled.sum(),
        table.loc[labelled, IDENTITY].nunique(),
        (~labelled).sum(),
        len(not_in_table),
    )
    return table


def load_label_table(csv_path, folder) -> pd.DataFrame:
    """
    Read a label table from a CSV file and validate it against ``folder``.

    Every cell is read as text and empty cells stay empty (no "nan"), so IDs
    such as "007" are kept as written. A byte-order mark (CSV saved by Excel)
    is ignored.
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Label table not found: {csv_path}")
    table = pd.read_csv(
        csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig"
    )
    logger.info("Read label table %s (%d rows)", csv_path, len(table))
    return validate_labels(table, folder)


def labels_from_filenames(folder) -> pd.DataFrame:
    """
    Build the label table from ``<identity>_<viewpoint>_<rest>`` filenames.

    image_id and path are the filename, so the index map, the copy check and
    the viewpoint caches see the same IDs as before the label table. Rows
    follow ``list_image_files`` (sorted), so the database index and the
    analysis sample stay the same. Only the top level of the folder is read.

    A filename without the pattern gets identity ``UNKNOWN`` and an empty
    viewpoint; one warning gives their count and a few examples.
    """
    rows, unlabelled = [], []
    for filename in list_image_files(folder):
        try:
            _, identity, viewpoint = get_ids_from_filename(filename)
        except ValueError:
            identity, viewpoint = UNKNOWN, ""
            unlabelled.append(filename)
        rows.append(
            {
                IMAGE_ID: filename,
                IDENTITY: identity,
                PATH: filename,
                VIEWPOINT: viewpoint,
            }
        )

    if unlabelled:
        logger.warning(
            "%d filenames in %s do not follow <id>_<viewpoint>_<rest> and are "
            "treated as unlabelled: %s",
            len(unlabelled),
            folder,
            _preview(unlabelled),
        )
    table = pd.DataFrame(rows, columns=[IMAGE_ID, IDENTITY, PATH, VIEWPOINT])
    return validate_labels(table, folder)


def get_label_table(folder, table_path=None) -> pd.DataFrame:
    """
    The label table for an image folder: read from ``table_path`` (CSV) when
    one is given, otherwise built from the filenames (the default).
    """
    if table_path:
        return load_label_table(table_path, folder)
    return labels_from_filenames(folder)


def only_image(table: pd.DataFrame, filename: str) -> pd.DataFrame:
    """The row of one image of a label table: the image ``filename`` on the
    top level of the table's folder. Raises a ValueError if it is not in the
    table."""
    row = table[table[PATH] == filename]
    if row.empty:
        raise ValueError(f"The image {filename} is not in the label table")
    return row
