import csv
import logging
import os

import pandas as pd

logger = logging.getLogger(__name__)

# Seed used when the config has no (or an empty) ``seed`` key. Every random step
# (Annoy tree building, database analysis sample)
# derives from this one number, so equal seeds give identical results.
DEFAULT_SEED = 42

# Minimum number of database-analysis ratios a confidence curve is fitted on,
# when the config has no (or an empty) ``min_ratios_for_conf`` key. A
# placeholder until it is derived from data.
DEFAULT_MIN_RATIOS_FOR_CONF = 30

# Share of nr_kps keypoints an image needs (min_kps_ratio); 1 = all of them.
# Half: an image with a few keypoints cannot give a false confidence of 1.
DEFAULT_MIN_KPS_RATIO = 0.5

# The search in the database (the ``search`` config key, see search_index.py)
SEARCH_AUTO = "auto"  # annoy; the exact search if annoy cannot be loaded
SEARCH_ANNOY = "annoy"  # annoy, or the run stops
SEARCH_EXACT = "exact"  # the exact search, never annoy
SEARCH_CHOICES = (SEARCH_AUTO, SEARCH_ANNOY, SEARCH_EXACT)

# Annoy stores the seed as an unsigned 32-bit integer.
_MAX_SEED = 2**32 - 1

# Most candidate IDs kept per query (topN_ids_match). Each one is a column group
# of predictions.csv; the review shows at most this many.
MAX_TOPN_IDS_MATCH = 15

# Values of the "status" column in the results CSV
STATUS_IDENTIFIED = "identified"
STATUS_IN_DATABASE = "skipped_in_database"  # exact copy of a database image
STATUS_FEW_KEYPOINTS = "skipped_few_keypoints"  # fewer than min_kps_ratio * nr_kps
STATUS_UNREADABLE = "skipped_unreadable"  # corrupt or unsupported image file
# Every database row excluded, so nothing to vote on. Only possible in the
# database analysis (own animal excluded); never written to the results CSV.
STATUS_NO_MATCH = "skipped_no_match"

# File extensions treated as images (compared in lower case)
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def is_image_file(path) -> bool:
    """True for an existing file with an image extension (any case)."""
    return os.path.isfile(path) and str(path).lower().endswith(IMAGE_EXTENSIONS)


def list_image_files(folder) -> list:
    """Sorted names of the image files in ``folder``.

    Everything else (subfolders, notes, Thumbs.db, ...) is ignored, so it never
    reaches the filename parsing or the image reader.
    """
    image_files, ignored = [], []
    for name in sorted(os.listdir(folder)):
        (image_files if is_image_file(os.path.join(folder, name)) else ignored).append(
            name
        )
    if ignored:
        logger.info("Ignoring %d non-image entries in %s", len(ignored), folder)
        logger.debug("Ignored entries: %s", ", ".join(ignored))
    return image_files


def parse_seed(value) -> int:
    """Turn the ``seed`` config value into an int.

    ``None`` (key missing or left empty in the YAML) means ``DEFAULT_SEED``.
    Anything other than a whole number in [0, 2**32 - 1] raises a ValueError,
    because a silently changed seed would make a run impossible to reproduce.
    """
    if value is None:
        return DEFAULT_SEED
    # bool is a subclass of int in Python; "seed: true" is a typo, not a seed.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"seed must be a whole number, got {value!r}")
    if not 0 <= value <= _MAX_SEED:
        raise ValueError(f"seed must be between 0 and {_MAX_SEED}, got {value}")
    return value


def parse_topN_ids_match(value) -> int:
    """Check the ``topN_ids_match`` config value: a whole number from 2 to
    ``MAX_TOPN_IDS_MATCH``.

    It is the maximum number of candidate IDs kept per query. The confidence
    compares the top two, so with 1 the runner-up is always cut away: the ratio
    is then 0 and every query gets confidence 1, even for a near tie. (Keeping
    only one row because only one ID was matched is fine and unaffected.) Each
    kept ID is a column group of predictions.csv, mostly empty beyond the
    first few, hence the maximum.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 2 <= value <= MAX_TOPN_IDS_MATCH
    ):
        raise ValueError(
            f"topN_ids_match must be a whole number from 2 to "
            f"{MAX_TOPN_IDS_MATCH}, got {value!r}"
        )
    return value


def parse_min_kps_ratio(value) -> float:
    """Check the ``min_kps_ratio`` config value: a number from 0 to 1.

    An image needs at least this share of ``nr_kps`` keypoints, or it is
    skipped. 1 asks for the full number; 0 only asks for one keypoint.

    ``None`` (key missing or left empty in the YAML) means
    ``DEFAULT_MIN_KPS_RATIO``.
    """
    if value is None:
        return DEFAULT_MIN_KPS_RATIO
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"min_kps_ratio must be a number from 0 to 1, got {value!r}")
    if not 0 <= value <= 1:
        raise ValueError(f"min_kps_ratio must be a number from 0 to 1, got {value!r}")
    return float(value)


def parse_min_ratios_for_conf(value) -> int:
    """Check the ``min_ratios_for_conf`` config value: a whole number of at
    least 2 (a density curve needs at least two points).

    ``None`` (key missing or left empty in the YAML) means
    ``DEFAULT_MIN_RATIOS_FOR_CONF``.
    """
    if value is None:
        return DEFAULT_MIN_RATIOS_FOR_CONF
    if isinstance(value, bool) or not isinstance(value, int) or value < 2:
        raise ValueError(
            f"min_ratios_for_conf must be a whole number of at least 2, got {value!r}"
        )
    return value


def parse_search(value) -> str:
    """Check the ``search`` config value: one of ``SEARCH_CHOICES``.

    ``None`` (key missing or left empty in the YAML) means ``SEARCH_AUTO``.
    """
    if value is None:
        return SEARCH_AUTO
    if value not in SEARCH_CHOICES:
        raise ValueError(
            f"search must be one of {', '.join(SEARCH_CHOICES)}, got {value!r}"
        )
    return value


def parse_save_matches(value) -> bool:
    """Check the ``save_matches`` config value: true or false.

    ``None`` (key missing or left empty in the YAML) means true: a run writes
    its matches file unless it is switched off.
    """
    if value is None:
        return True
    if not isinstance(value, bool):
        raise ValueError(f"save_matches must be true or false, got {value!r}")
    return value


def get_ids_from_filename(filename: str) -> tuple:
    """
    Extract image and animal IDs from a filename.

    This function assumes the filename follows a specific format:
    "<animal_id>_<something>_<img_id>.jpg".
    """

    split_filename = filename.split("_")
    if len(split_filename) < 3:
        raise ValueError(f"Filename {filename} does not follow the expected format.")

    img_id = filename
    animal_id = split_filename[0]
    viewpoint = split_filename[1]

    return img_id, animal_id, viewpoint


# predictions.csv, one row per query image. "id" always means the
# individual (identity in the label table); the query's image_id is in
# query_image. Weights are vote shares, not confidences: only the prediction
# gets a confidence.
PREDICTIONS_FILE = "predictions.csv"
QUERY_COLUMNS = (
    "query_image",  # image_id of the query in the label table
    "query_path",  # relative to the query folder
    "status",
    "query_id",  # the query's label; "unknown" or empty if it has none
    "predicted_id",
    "same_ids",  # True/False; empty for unlabelled or skipped queries
    "confidence",
)
DETAIL_COLUMNS = (
    "weight_ratio",  # weight2 / weight1, input to the confidence
    "nr_keypoints",
    "copy_of",  # the copied database image, for status skipped_in_database
)
VIEWPOINT_COLUMNS = ("query_viewpoint", "db_viewpoint", "viewpoint_mismatch")
# Separates the database images in an images<i> cell; not allowed in the paths
# of database images (checked in build_db)
IMAGE_SEPARATOR = ";"


def prediction_columns(topN=5, viewpoint=False):
    """The predictions.csv header: query columns, weight1/nr_images1/images1
    (the prediction), candidate<i>/weight<i>/nr_images<i>/images<i> for
    i = 2..topN, the detail columns, and the viewpoint columns only when
    viewpoint estimation is on."""
    columns = list(QUERY_COLUMNS)
    for i in range(1, topN + 1):
        if i > 1:
            columns.append(f"candidate{i}")
        columns += [f"weight{i}", f"nr_images{i}", f"images{i}"]
    columns += DETAIL_COLUMNS
    if viewpoint:
        columns += VIEWPOINT_COLUMNS
    return columns


def store_prediction_result(
    prediction_results,
    image_id,
    path,
    identity,
    pred,
    conf_score,
    topN_ids,
    *,
    candidate_images,
    ratio,
    n_keypoints,
    topN=5,
    viewpoint=None,
    labelled=True,
):
    """
    Appends one row (a dict keyed by prediction_columns) for an identified
    query. Skipped queries are written by store_skipped_query.

    Parameters:
        prediction_results (list): List of row dicts to append to.
        image_id, path, identity: The query's row of the label table.
        pred: Predicted ID (the first row of topN_ids).
        conf_score: Confidence of the prediction.
        topN_ids (pd.DataFrame): 'n1_animal_id' and 'weighted_ids', best first.
        candidate_images (dict): ID -> paths of its database images that got
            votes, most votes first (inference.images_per_id); written as one
            IMAGE_SEPARATOR-separated cell per candidate, with their number.
        ratio: Vote share of the second ID / the first (0 with one ID).
        n_keypoints: Number of SIFT keypoints of the query.
        topN (int): Maximum number of candidates written (default 5).
        viewpoint (dict | None): The VIEWPOINT_COLUMNS values, or None when
            viewpoint estimation is off.
        labelled (bool): False for a query without a label: its
            same_ids column stays empty, so the accuracy leaves it out.
    """
    row = {
        "query_image": image_id,
        "query_path": path,
        "status": STATUS_IDENTIFIED,
        "query_id": identity,
        "predicted_id": pred,
        "same_ids": identity == pred if labelled else "",
        "confidence": conf_score,
    }

    # At most topN (ID, vote share) candidates, best first; the first one is
    # the prediction itself
    candidates = topN_ids[["n1_animal_id", "weighted_ids"]].iloc[:topN].to_numpy()
    for i, (animal_id, weight) in enumerate(candidates, start=1):
        if i > 1:
            row[f"candidate{i}"] = animal_id
        images = candidate_images[animal_id]
        row[f"weight{i}"] = weight
        row[f"nr_images{i}"] = len(images)
        row[f"images{i}"] = IMAGE_SEPARATOR.join(images)

    row["weight_ratio"] = ratio
    row["nr_keypoints"] = n_keypoints
    if viewpoint is not None:
        row.update({k: viewpoint[k] for k in VIEWPOINT_COLUMNS})

    prediction_results.append(row)


def store_skipped_query(
    prediction_results, image_id, path, identity, status, copy_of=""
):
    """
    Appends a row for a query that was not identified: prediction, confidence,
    candidates and same_ids stay empty (so the accuracy ignores the row),
    ``status`` says why it was skipped and ``copy_of`` names the copied
    database image (status skipped_in_database).
    """
    prediction_results.append(
        {
            "query_image": image_id,
            "query_path": path,
            "status": status,
            "query_id": identity,
            "copy_of": copy_of,
        }
    )


def save_prediction_results_csv(prediction_results, run_dir, topN=5, viewpoint=False):
    """
    Writes ``<run_dir>/predictions.csv`` and returns its path. Columns a row
    does not have (skipped queries, fewer than topN candidates) are written
    empty.

    Parameters:
        prediction_results (list of dicts): Rows from store_prediction_result
            and store_skipped_query.
        run_dir: Folder of this run.
        topN (int): Number of candidates (default 5).
        viewpoint (bool): Whether the viewpoint columns are written.
    """
    # Accuracy from the same_ids column: True or False for labelled identified
    # queries, empty or missing for skipped and unlabelled ones (not counted)
    correct = [
        row["same_ids"]
        for row in prediction_results
        if isinstance(row.get("same_ids"), bool)
    ]
    n_identified = sum(r["status"] == STATUS_IDENTIFIED for r in prediction_results)
    top1_acc = sum(correct) / len(correct) if correct else 0

    csv_path = os.path.join(run_dir, PREDICTIONS_FILE)
    # UTF-8 on every system, as the review reads it (not Windows' default)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=prediction_columns(topN, viewpoint), restval=""
        )
        writer.writeheader()
        writer.writerows(prediction_results)

    logger.info(
        "Predictions saved to %s: %d identified, %d skipped; top-1 accuracy "
        "%.1f%% (%d of %d labelled queries correct)",
        csv_path,
        n_identified,
        len(prediction_results) - n_identified,
        top1_acc * 100,
        sum(correct),
        len(correct),
    )
    return csv_path


def format_top_ids(topN_ids: pd.DataFrame, n: int = 5) -> str:
    """One-line summary of the best candidates for a log message.

    Example: ``"z1:0.512 z10:0.201 z12:0.090"`` (animal ID : weighted vote share).
    """
    rows = topN_ids[["n1_animal_id", "weighted_ids"]].head(n).itertuples(index=False)
    return " ".join(f"{animal_id}:{weight:.3f}" for animal_id, weight in rows)


# Optional path cleaner
def normalize_optional_path(x: str):
    if not x:
        return None

    cleaned = x.strip(" '\"")
    if cleaned in ("", "."):
        return None

    return os.path.normpath(cleaned)


def required_folder(cfg: dict, key: str) -> str:
    """The folder given by config key ``key``, cleaned like an optional path.

    Raises FileNotFoundError naming the key when the value is empty or not an
    existing folder, before anything is created next to it.
    """
    path = normalize_optional_path(cfg.get(key))
    if path is None or not os.path.isdir(path):
        raise FileNotFoundError(
            f"Config setting '{key}' must be an existing folder, got: {cfg.get(key)!r}"
        )
    return path


def required_folder_or_image(cfg: dict, key: str) -> str:
    """The folder or the single image file given by config key ``key``,
    cleaned like an optional path.

    Raises FileNotFoundError naming the key for anything else.
    """
    path = normalize_optional_path(cfg.get(key))
    if path is None or not (os.path.isdir(path) or is_image_file(path)):
        raise FileNotFoundError(
            f"Config setting '{key}' must be an existing folder or image, "
            f"got: {cfg.get(key)!r}"
        )
    return path
