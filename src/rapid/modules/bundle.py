"""
bundle.py

The database bundle: everything a run needs from a database, in one
folder that can be copied to another computer or an edge device.

- descriptors.npy  the database descriptors, one row per keypoint; the exact
                 search uses them, and annoy's index can be built from them
- index.ann      Annoy index of the descriptors; only in a bundle made with
                 annoy (manifest "search")
- rows.npz       per index row: the image's number in the image table
                 (image), the keypoint position (x, y, size, angle) in
                 preprocessed-image coordinates (width preproc_width) and the
                 keypoint response (detection strength); and the image table,
                 one entry per image in the index: its name (image_id) and ID
                 (identity), as text
- labels.csv     the label table (labels.py) the database was built from
- ratios.npz     the database-analysis ratios (closed_correct, closed_false,
                 open), kept to look at or refit the curves later
- curves.npz     the confidence curves fitted on them, as lookup tables (x and
                 one density array per fitted curve; a curve that was not
                 fitted has none), so a run needs no curve fitting
- manifest.json  format version, RAPID version, the search it was made with
                 (annoy or exact), settings and counts; written
                 last, so a bundle whose saving was interrupted has none
- confidence_score_hist_and_kde.png  the ratios' histograms with the
                 curves, drawn once when the database is built; not needed to
                 run (get_database)

No pickle: loading a bundle from someone else cannot run code.

- save_bundle(folder, ...): writes a bundle
- load_bundle(folder): reads and checks a bundle
- check_bundle_settings(manifest, ...): the run's settings against the bundle's
- reject_old_database_keys(cfg): stops a run that still uses a database path
  setting of RAPID 2.0
- get_database(...): what RAPID and FalseTagFinder call: loads the bundle given
  in the config, or builds, analyses and saves a new one
"""

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from rapid.modules.database import build_db
from rapid.modules.db_analysis import (
    CURVE_KEYS,
    database_ratios,
    fit_confidence_curves,
    plot_confidence_curves,
)
from rapid.modules.img_processing import PREPROC_WIDTH
from rapid.modules.index_map import IndexMap
from rapid.modules.inference import CURVE_GRID, ConfidenceCurve
from rapid.modules.labels import REQUIRED_COLUMNS, get_label_table
from rapid.modules.search_index import (
    ANNOY_TREES,
    ExactIndex,
    index_from_vectors,
    index_vectors,
    new_index,
    resolve_search,
    search_of,
)
from rapid.modules.utils import (
    DEFAULT_MIN_KPS_RATIO,
    DEFAULT_MIN_RATIOS_FOR_CONF,
    SEARCH_ANNOY,
    SEARCH_AUTO,
    SEARCH_EXACT,
    normalize_optional_path,
)
from rapid.version import rapid_version

logger = logging.getLogger(__name__)

# Raised whenever the files or their meaning change; an older bundle must then
# be rebuilt (it is never read in a different way silently).
# 2: curves.npz and min_ratios_for_conf
# 3: rows.npz keeps the image name and ID once per image, not per row
# 4: descriptors.npy; index.ann only in a bundle made with annoy
BUNDLE_FORMAT_VERSION = 4

DESCRIPTORS_FILE = "descriptors.npy"
INDEX_FILE = "index.ann"
ROWS_FILE = "rows.npz"
LABELS_FILE = "labels.csv"
RATIOS_FILE = "ratios.npz"
CURVES_FILE = "curves.npz"
MANIFEST_FILE = "manifest.json"
# The files of every bundle; one made with annoy has INDEX_FILE too
BUNDLE_FILES = (
    DESCRIPTORS_FILE,
    ROWS_FILE,
    LABELS_FILE,
    RATIOS_FILE,
    CURVES_FILE,
    MANIFEST_FILE,
)

# Settings every bundle records; a run checks nr_kps, metric, preproc_width,
# seed, min_ratios_for_conf and min_kps_ratio against them
# (check_bundle_settings). A bundle saved before min_kps_ratio existed has no
# such entry: it was built with the full nr_kps as the minimum, a ratio of 1.
SETTING_KEYS = (
    "seed",
    "metric",
    "dim",
    "annoy_trees",
    "nr_kps",
    "min_kps_ratio",
    "preproc_width",
    "min_ratios_for_conf",
)
RATIO_KEYS = ("closed_correct", "closed_false", "open")

# How the messages name the two searches
SEARCH_NAMES = {
    SEARCH_ANNOY: "default search (annoy)",
    SEARCH_EXACT: "exact search",
}

# Folder in the run's save folder where a newly built bundle is saved
BUNDLE_DIR = "database"

# The database path settings of RAPID 2.0, which db_bundle replaces; a config
# that still sets one is refused (reject_old_database_keys)
OLD_DATABASE_KEYS = (
    "db_annoy_index_path",
    "idx_map_path",
    "closed_correct_ratios_path",
    "closed_false_ratios_path",
    "open_ratios_path",
)


@dataclass
class Bundle:
    """A loaded database bundle.

    - index: the search index: an AnnoyIndex (memory-mapped from index.ann) or
      an ExactIndex (search_index.py)
    - idx_map: the index map the pipeline uses (index_map.IndexMap): per
      index row its image's number, keypoint and response, and the image
      table with the names and IDs
    - labels: the label table, all text
    - ratios: "closed_correct", "closed_false", "open" ratio arrays
    - curves: (closed_correct, closed_false, open) confidence curves, each a
      ConfidenceCurve or None (not fitted)
    - manifest: the parsed manifest.json
    """

    index: object
    idx_map: IndexMap
    labels: pd.DataFrame
    ratios: dict
    curves: tuple
    manifest: dict


def _save_descriptors(path, vectors) -> None:
    """Write the descriptor table. SIFT's descriptors are whole numbers from 0
    to 255: stored as bytes, a quarter of the size, without losing anything.
    Other vectors stay float32."""
    if vectors.size and vectors.min() >= 0 and vectors.max() <= 255:
        as_bytes = vectors.astype(np.uint8)
        if np.array_equal(as_bytes, vectors):
            vectors = as_bytes
    np.save(path, vectors)


def save_bundle(
    folder, index, idx_map, labels, ratios, settings, curves, image_dir=None
):
    """
    Write a database bundle to ``folder`` (created if needed; the files of an
    earlier bundle there are replaced).

    Args:
        - folder: bundle folder
        - index: built search index (search_index.py); row i belongs to row i of idx_map
        - idx_map: the index map (index_map.IndexMap)
        - labels: label table of the database images (labels.py)
        - ratios: dict with the "closed_correct", "closed_false" and "open"
          ratio arrays of the database analysis
        - settings: dict with seed, metric, dim, annoy_trees, nr_kps,
          min_kps_ratio, preproc_width and min_ratios_for_conf
        - curves: (closed_correct, closed_false, open) confidence curves fitted
          on the ratios (db_analysis.fit_confidence_curves), each a
          ConfidenceCurve on CURVE_GRID or None
        - image_dir: database image folder, recorded for information (the
          paths in labels.csv are relative to it)

    Returns:
        - the bundle folder as a Path
    """
    missing = [key for key in SETTING_KEYS if key not in settings]
    if missing:
        raise ValueError(f"Bundle settings are missing: {', '.join(missing)}")
    missing = [key for key in RATIO_KEYS if key not in ratios]
    if missing:
        raise ValueError(f"Bundle ratios are missing: {', '.join(missing)}")
    if len(curves) != len(CURVE_KEYS):
        raise ValueError(
            f"Bundle curves must be {len(CURVE_KEYS)} ({', '.join(CURVE_KEYS)}), "
            f"got {len(curves)}"
        )
    pairs = zip(CURVE_KEYS, curves, strict=True)
    fitted = {key: curve for key, curve in pairs if curve is not None}
    if any(not np.array_equal(curve.x, CURVE_GRID) for curve in fitted.values()):
        raise ValueError("Bundle curves must be tabulated on CURVE_GRID")

    n_rows = index.get_n_items()
    if len(idx_map.image) != n_rows:
        raise ValueError(
            f"Index and index map do not match: {n_rows} index rows, "
            f"{len(idx_map.image)} index map rows"
        )

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # Remove the old manifest first: until the new one is written, the folder
    # is not a complete bundle and cannot be loaded by mistake.
    (folder / MANIFEST_FILE).unlink(missing_ok=True)

    if search_of(index) == SEARCH_ANNOY:
        index.save(str(folder / INDEX_FILE))
    else:
        # The index of an earlier bundle here belongs to other descriptors
        (folder / INDEX_FILE).unlink(missing_ok=True)
    _save_descriptors(folder / DESCRIPTORS_FILE, index_vectors(index, settings["dim"]))
    np.savez(
        folder / ROWS_FILE,
        image=idx_map.image,
        keypoints=idx_map.keypoints,
        response=idx_map.responses,
        image_id=idx_map.image_ids,
        identity=idx_map.identities,
    )
    labels.to_csv(folder / LABELS_FILE, index=False)
    np.savez(
        folder / RATIOS_FILE,
        **{key: np.asarray(ratios[key], dtype=float) for key in RATIO_KEYS},
    )
    np.savez(
        folder / CURVES_FILE,
        x=CURVE_GRID,
        **{
            key: np.asarray(curve.density, dtype=float) for key, curve in fitted.items()
        },
    )

    manifest = {
        "format_version": BUNDLE_FORMAT_VERSION,
        "rapid_version": rapid_version(),
        "created": datetime.now().isoformat(timespec="seconds"),
        "search": search_of(index),
        "settings": {key: settings[key] for key in SETTING_KEYS},
        "counts": {
            "images": len(idx_map.image_ids),
            "ids": len(set(idx_map.identities.tolist())),
            "descriptors": n_rows,
            "ratios": {key: len(ratios[key]) for key in RATIO_KEYS},
        },
        "curves_fitted": list(fitted),
        "image_dir": None if image_dir is None else os.path.abspath(image_dir),
    }
    with open(folder / MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info(
        "Saved the database bundle %s: %d images of %d IDs, %d descriptors",
        folder,
        manifest["counts"]["images"],
        manifest["counts"]["ids"],
        n_rows,
    )
    return folder


def _load_index(folder, manifest, search):
    """The search index of a bundle, of the kind this run uses. annoy's index
    is built here if the bundle was made without annoy."""
    settings = manifest["settings"]
    if search == SEARCH_ANNOY and manifest["search"] == SEARCH_ANNOY:
        index = new_index(search, settings["dim"], settings["metric"])
        index.load(str(folder / INDEX_FILE))
        return index
    vectors = np.load(folder / DESCRIPTORS_FILE, allow_pickle=False)
    if search != SEARCH_ANNOY:
        return ExactIndex.from_vectors(vectors, settings["metric"])
    logger.info("The database bundle has no annoy index: building it")
    return index_from_vectors(
        vectors.astype(np.float32),
        search,
        settings["metric"],
        settings["seed"],
        settings["annoy_trees"],
    )


def load_bundle(folder, search=SEARCH_AUTO) -> Bundle:
    """
    Read a database bundle and check that its files belong together.

    search: the ``search`` setting of the run (search_index.resolve_search).
    Every bundle can be read with annoy and with the exact search, whichever it
    was made with.

    Raises FileNotFoundError for a missing folder or file, and ValueError for
    another format version or files that do not match each other.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Database bundle folder not found: {folder}")
    if not (folder / MANIFEST_FILE).is_file():
        raise FileNotFoundError(
            f"Database bundle {folder} is missing {MANIFEST_FILE} (not a database "
            "bundle, or its saving was interrupted)"
        )

    # The version first: an older bundle lacks files this RAPID needs, and
    # "rebuild" is the clearer message then
    with open(folder / MANIFEST_FILE, encoding="utf-8") as f:
        manifest = json.load(f)
    version = manifest.get("format_version")
    if version != BUNDLE_FORMAT_VERSION:
        raise ValueError(
            f"Database bundle {folder} has format version {version}, this RAPID "
            f"reads version {BUNDLE_FORMAT_VERSION}: rebuild the database."
        )
    files = BUNDLE_FILES
    if manifest["search"] == SEARCH_ANNOY:
        files = (INDEX_FILE, *files)
    missing = [name for name in files if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Database bundle {folder} is missing {', '.join(missing)}"
        )

    with np.load(folder / ROWS_FILE, allow_pickle=False) as rows:
        try:
            idx_map = IndexMap(
                rows["image"],
                rows["image_id"],
                rows["identity"],
                rows["keypoints"],
                rows["response"],
            )
        except ValueError as err:
            raise ValueError(
                f"Database bundle {folder}: {ROWS_FILE} is damaged ({err})"
            ) from err
    with np.load(folder / RATIOS_FILE, allow_pickle=False) as stored:
        ratios = {key: stored[key] for key in RATIO_KEYS}
    with np.load(folder / CURVES_FILE, allow_pickle=False) as stored:
        curves = tuple(
            ConfidenceCurve(stored["x"], stored[key]) if key in stored else None
            for key in CURVE_KEYS
        )
    labels = pd.read_csv(folder / LABELS_FILE, dtype=str, keep_default_na=False)
    missing = [col for col in REQUIRED_COLUMNS if col not in labels.columns]
    if missing:
        raise ValueError(
            f"{folder / LABELS_FILE} is missing the column(s) {', '.join(missing)}"
        )

    index = _load_index(folder, manifest, resolve_search(search))

    n_rows = index.get_n_items()
    lengths = {
        "index map rows": len(idx_map.image),
        "manifest": manifest["counts"]["descriptors"],
    }
    if any(length != n_rows for length in lengths.values()):
        raise ValueError(
            f"Database bundle {folder} does not belong together: the index has "
            f"{n_rows} rows, but "
            + ", ".join(f"{name} {length}" for name, length in lengths.items())
        )

    logger.info(
        "Loaded the database bundle %s: %d images of %d IDs, %d descriptors "
        "(built %s with RAPID %s, search: %s)",
        folder,
        manifest["counts"]["images"],
        manifest["counts"]["ids"],
        n_rows,
        manifest.get("created"),
        manifest.get("rapid_version"),
        manifest["search"],
    )
    return Bundle(index, idx_map, labels, ratios, curves, manifest)


def check_bundle_settings(
    manifest,
    nr_kps,
    metric,
    seed,
    min_ratios_for_conf,
    min_kps_ratio=DEFAULT_MIN_KPS_RATIO,
):
    """
    Compare the run's settings with the ones the bundle was built with.

    A different nr_kps, metric or preprocessing width (PREPROC_WIDTH of this
    RAPID) raises a ValueError: the queries would then be compared with
    database descriptors made in another way. A different seed only warns,
    because the run's seed then applies to what is computed now, not to the
    saved index. A different min_ratios_for_conf only warns too: the bundle's
    confidence curves were fitted with its own value. A different
    min_kps_ratio only warns as well: the descriptors are made in the same
    way, only the database images were chosen with the bundle's minimum.
    """
    settings = manifest["settings"]
    for name, run_value in (
        ("nr_kps", nr_kps),
        ("metric", metric),
        ("preproc_width", PREPROC_WIDTH),
    ):
        if settings[name] != run_value:
            raise ValueError(
                f"The database bundle was built with {name}={settings[name]!r}, "
                f"but this run uses {name}={run_value!r}. Use the same value or "
                "rebuild the database."
            )
    if settings["seed"] != seed:
        logger.warning(
            "The database bundle was built with seed %d, but this run uses seed "
            "%d. The run's seed only applies to what is computed now, not to the "
            "saved index.",
            settings["seed"],
            seed,
        )
    if settings["min_ratios_for_conf"] != min_ratios_for_conf:
        logger.warning(
            "The database bundle's confidence curves were fitted with "
            "min_ratios_for_conf=%d, but this run uses %d. The run's value only "
            "applies when a database is built; rebuild it to use it.",
            settings["min_ratios_for_conf"],
            min_ratios_for_conf,
        )
    # No entry: a bundle from before the setting, built with a ratio of 1
    bundle_ratio = settings.get("min_kps_ratio", 1.0)
    if bundle_ratio != min_kps_ratio:
        logger.warning(
            "The database bundle was built with min_kps_ratio=%s, but this run "
            "uses %s. The run's value only applies to the images read now; the "
            "database images and the confidence curves stay as they were built. "
            "Rebuild the database to use it there too.",
            bundle_ratio,
            min_kps_ratio,
        )


def check_bundle_search(manifest, search):
    """
    Warn if the bundle was made with another search than the run uses
    ("annoy" or "exact"): its confidence curves come from an analysis with
    that other search, so they fit the ratios of this run less well.
    """
    if manifest["search"] != search:
        logger.warning(
            "This database was built with the %s, but this run uses the %s. "
            "Confidence scores may be less accurate; rebuild the database to avoid "
            "this.",
            SEARCH_NAMES[manifest["search"]],
            SEARCH_NAMES[search],
        )


def reject_old_database_keys(cfg):
    """
    Stop a run whose config still sets one of the database paths of RAPID
    2.0 (OLD_DATABASE_KEYS): db_bundle replaces them, and silently ignoring
    them would build and use another database than the user expects.
    """
    used = [key for key in OLD_DATABASE_KEYS if normalize_optional_path(cfg.get(key))]
    if used:
        raise ValueError(
            f"The config setting(s) {', '.join(used)} are replaced by db_bundle: "
            "the path of a database bundle folder (saved as "
            f"saved_<tool>/{BUNDLE_DIR} by a run without db_bundle). Remove "
            "them; files saved by earlier versions cannot be loaded, so leave "
            "db_bundle empty once to rebuild the database."
        )


def get_database(
    bundle_path,
    db_imgs,
    db_labels_path,
    save_dir,
    sift_extractor,
    dim,
    metric,
    seed,
    topN_ids_match,
    conf_score_limit,
    min_ratios_for_conf=DEFAULT_MIN_RATIOS_FOR_CONF,
    min_kps_ratio=DEFAULT_MIN_KPS_RATIO,
    search=SEARCH_AUTO,
):
    """
    The database of a run: loaded from ``bundle_path`` when given, otherwise
    built from ``db_imgs``, analysed and saved as a bundle in
    ``<save_dir>/database``.

    Args:
        - bundle_path: database bundle folder from the config, or None
        - db_imgs: database image folder
        - db_labels_path: label table CSV of db_imgs, or None for the filenames;
          ignored (with a warning) when a bundle is loaded, which has its own
        - save_dir: the run's save folder; a new bundle is saved in
          <save_dir>/database, together with the confidence plot
        - sift_extractor: SIFT with nfeatures=nr_kps, as for the queries
        - dim, metric, seed: Annoy settings
        - topN_ids_match, conf_score_limit: database-analysis settings
        - min_ratios_for_conf: fewest ratios a confidence curve is fitted on
        - min_kps_ratio: share of nr_kps keypoints a database image needs when
          a database is built; a loaded bundle only warns if its own differs
        - search: "auto", "annoy" or "exact" (search_index.resolve_search)

    Returns:
        - index: the search index, an AnnoyIndex or an ExactIndex
        - idx_map: the index map (index_map.IndexMap)
        - labels: label table of the database images
        - curves: (closed_correct, closed_false, open) confidence curves, fitted
          on the database-analysis ratios when the database is built, stored in
          the bundle and read from it when it is loaded
    """
    nr_kps = sift_extractor.getNFeatures()
    if bundle_path:
        logger.info("Using the database bundle given in the config: %s", bundle_path)
        bundle = load_bundle(bundle_path, search)
        check_bundle_settings(
            bundle.manifest, nr_kps, metric, seed, min_ratios_for_conf, min_kps_ratio
        )
        check_bundle_search(bundle.manifest, resolve_search(search))
        if db_labels_path:
            logger.warning(
                "db_labels is ignored: the database bundle has its own label "
                "table (the one it was built from)"
            )
        built_from = bundle.manifest.get("image_dir")
        if built_from and os.path.abspath(db_imgs) != built_from:
            logger.info(
                "The database bundle was built from %s; this run's db_imgs is %s",
                built_from,
                db_imgs,
            )
        index, idx_map, labels, ratios, curves = (
            bundle.index,
            bundle.idx_map,
            bundle.labels,
            bundle.ratios,
            bundle.curves,
        )
    else:
        logger.info("No database bundle given in the config: building a new one")
        labels = get_label_table(db_imgs, db_labels_path)
        index, idx_map = build_db(
            image_dir=db_imgs,
            feat_extractor=sift_extractor,
            dim=dim,
            metric=metric,
            seed=seed,
            labels=labels,
            min_kps_ratio=min_kps_ratio,
            search=search,
        )
        ratios = database_ratios(
            db_imgs,
            topN_ids_match,
            idx_map,
            index,
            n=conf_score_limit,
            seed=seed,
            labels=labels,
        )
        curves = fit_confidence_curves(
            ratios["closed_correct"],
            ratios["closed_false"],
            ratios["open"],
            min_ratios_for_conf=min_ratios_for_conf,
        )
        settings = {
            "seed": seed,
            "metric": metric,
            "dim": dim,
            "annoy_trees": ANNOY_TREES,
            "nr_kps": nr_kps,
            "min_kps_ratio": min_kps_ratio,
            "preproc_width": PREPROC_WIDTH,
            "min_ratios_for_conf": min_ratios_for_conf,
        }
        bundle_dir = os.path.join(save_dir, BUNDLE_DIR)
        save_bundle(
            bundle_dir,
            index,
            idx_map,
            labels,
            ratios,
            settings,
            curves,
            image_dir=db_imgs,
        )
        # Drawn once, next to the bundle it belongs to: loading a bundle
        # draws nothing and needs no matplotlib
        plot_confidence_curves(
            ratios["closed_correct"],
            ratios["closed_false"],
            ratios["open"],
            curves,
            bundle_dir,
        )

    return index, idx_map, labels, curves
