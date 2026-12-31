"""
db_analysis.py

Database analysis for the confidence scores: every sampled database image is
identified against the rest of the database (closed set: own image excluded;
open set: own animal excluded), and KDE curves are fitted on the W2/W1 ratios
and kept as lookup tables (inference.ConfidenceCurve).
"""

import logging
import os
import random
from pathlib import Path

import numpy as np
from tqdm import tqdm

from rapid.modules.inference import CURVE_GRID, ConfidenceCurve
from rapid.modules.labels import (
    IDENTITY,
    IMAGE_ID,
    PATH,
    is_labelled,
    labels_from_filenames,
)
from rapid.modules.pipeline import SKIP_REASONS, features_from_index, identify
from rapid.modules.utils import (
    DEFAULT_MIN_RATIOS_FOR_CONF,
    DEFAULT_SEED,
    STATUS_IN_DATABASE,
    STATUS_NO_MATCH,
)
from rapid.version import stamp_figure

logger = logging.getLogger(__name__)

# Why a sampled image has no descriptors to analyse
NOT_IN_INDEX = (
    "not in the database index (left out when the database was built, see its log)"
)


def database_ratios(
    db_imgs,
    topN_ids_match,
    idx_map,
    db_annoy_index,
    n,
    seed=DEFAULT_SEED,
    labels=None,
):
    """
    Analyse up to ``n`` labelled database images (a seeded sample) and return
    their W2/W1 ratios: a dict with "closed_correct", "closed_false" and
    "open" arrays, from which KDE_curves fits the confidence curves.
    ``labels`` is the database label table (labels.py); None builds it from
    the filenames. Unlabelled images are not analysed: they have no identity
    to compare with.

    The images are not read again: their descriptors come from the
    database (pipeline.features_from_index), exactly the vectors a new
    extraction would give. So the keypoint minimum is the one the database
    was built with: a sampled image without rows in the index (left out when
    the database was built: unreadable or too few keypoints, see the build's
    log) is left out of the analysis. ``db_imgs`` is only used to name the
    images when ``labels`` is None.
    """
    # PREPARE
    closed_set_correct_ratios = []
    closed_set_false_ratios = []
    open_set_ratios = []
    copies = []  # sampled images with an identical copy in the database
    single_img_ids = []  # sampled images that are the only image of their ID
    not_in_index = []  # sampled images the database build left out

    # Own generator instead of random.seed(): same sample for the same seed,
    # without changing Python's global random state for other code.
    # Labelled rows in table order (sorted filenames for filename labels), so
    # the same seed draws the same sample as before the label table
    if labels is None:
        labels = labels_from_filenames(db_imgs)
    labelled = labels[labels[IDENTITY].map(is_labelled)]
    all_imgs = list(labelled[[IMAGE_ID, IDENTITY, PATH]].itertuples(index=False))
    selected_imgs = random.Random(seed).sample(all_imgs, min(n, len(all_imgs)))
    logger.info(
        "Analysing %d of %d database images for confidence scores "
        "(conf_score_limit=%d, sample seed %d)",
        len(selected_imgs),
        len(all_imgs),
        n,
        seed,
    )

    ################################################################################
    ################################################################################

    # ITERATE Database IMAGES
    for q_img_id, q_animal_id, _q_path in tqdm(
        selected_imgs,
        desc="Analysing your database for confidence score calculations: ",
    ):
        #############################
        # Module-1 + 2: the image's features, from the database
        #############################
        same_img_idx = idx_map.rows_of_image(q_img_id)
        if not same_img_idx:
            logger.warning("Leaving %s out of the analysis: %s", q_img_id, NOT_IN_INDEX)
            not_in_index.append(q_img_id)
            continue
        features = features_from_index(db_annoy_index, idx_map, same_img_idx)

        #############################
        # Module-3: Similarity
        #############################
        same_animal_idx = idx_map.rows_of_identities([q_animal_id])
        # every image of the index table has rows
        nr_img_per_id = int((idx_map.identities == q_animal_id).sum())

        # closed: exclude only the query image, so its animal stays in the
        # database. If this is the animal's only database image, excluding it
        # removes the animal: that search would be an open-set one, and its
        # ratio would wrongly count as closed-set false. Such an image gives
        # an open-set ratio only.
        has_closed_set = nr_img_per_id > 1
        if has_closed_set:
            closed = identify(
                features,
                db_annoy_index,
                idx_map,
                topN_ids_match,
                img_id=q_img_id,
                animal_id=q_animal_id,
                exclude_rows=same_img_idx,
                k_for_knn=10,
                stage="Database analysis",
                copied_imgs=copies,
            )
        else:
            logger.debug(
                "%s is the only database image of %s: no closed-set ratio",
                q_img_id,
                q_animal_id,
            )
            single_img_ids.append(q_img_id)

        # An identical copy of the image elsewhere in the database (any label)
        # would give a ratio-0 sample and pull the curves to 0: skip the image.
        # The closed search excludes only the image itself, so it finds every
        # such copy; without a closed search (single-image ID), a copy can only
        # have another label, and the open search finds it. identify() checks
        # for copies and logs them.
        if has_closed_set and closed.status == STATUS_IN_DATABASE:
            continue

        # open: exclude every image of the animal, so it is "new".
        # First guess for k: the own animal fills at most one slot per image, so
        # the last slot is another animal. Not guaranteed (one image can give
        # several close descriptors); find_valid_knn then searches further.
        open_ = identify(
            features,
            db_annoy_index,
            idx_map,
            topN_ids_match,
            img_id=q_img_id,
            animal_id=q_animal_id,
            exclude_rows=same_animal_idx,
            k_for_knn=nr_img_per_id + 1,
            scenario="open",
            stage="Database analysis",
            copied_imgs=copies,
        )
        if open_.status == STATUS_IN_DATABASE:
            if not has_closed_set:
                single_img_ids.remove(q_img_id)  # listed as a copy instead
            continue

        #############################
        # Module-4: Inference + EVALUATE
        #############################
        # closed: the animal has other database images, so every query vector
        # has a valid neighbour and the result is never empty
        closed_glob_pred, closed_ratio = None, None
        if has_closed_set:
            closed_glob_pred, closed_ratio = closed.prediction, closed.ratio
            if closed_glob_pred == q_animal_id:
                closed_set_correct_ratios.append(closed_ratio)
            else:
                closed_set_false_ratios.append(closed_ratio)

        # open: every match is another animal (the query's animal is excluded
        # entirely), so the open prediction is false by construction. No votes
        # only if the database holds no other animal.
        open_glob_pred, open_ratio = None, None
        if open_.status == STATUS_NO_MATCH:
            logger.warning(
                "No open-set ratio for %s: the database holds no animal other than %s",
                q_img_id,
                q_animal_id,
            )
        else:
            open_glob_pred, open_ratio = open_.prediction, open_.ratio
            open_set_ratios.append(open_ratio)

        logger.debug(
            "Analysis %s (ID %s): closed pred=%s ratio=%s, open pred=%s ratio=%s",
            q_img_id,
            q_animal_id,
            closed_glob_pred,
            "n/a" if closed_ratio is None else f"{closed_ratio:.4f}",
            open_glob_pred,
            "n/a" if open_ratio is None else f"{open_ratio:.4f}",
        )

    #########################################

    ratios = {
        "closed_correct": np.array(closed_set_correct_ratios),
        "closed_false": np.array(closed_set_false_ratios),
        "open": np.array(open_set_ratios),
    }
    logger.info(
        "Database analysis: %d closed-set correct, %d closed-set false, "
        "%d open-set ratios",
        len(ratios["closed_correct"]),
        len(ratios["closed_false"]),
        len(ratios["open"]),
    )
    if copies:
        logger.warning(
            "%d database image(s) left out of the analysis (%s): %s",
            len(copies),
            SKIP_REASONS[STATUS_IN_DATABASE],
            ", ".join(copies),
        )
    if not_in_index:
        logger.warning(
            "%d database image(s) left out of the analysis (%s): %s",
            len(not_in_index),
            NOT_IN_INDEX,
            ", ".join(not_in_index),
        )
    if single_img_ids:
        logger.info(
            "%d database image(s) are the only image of their ID, so they give an "
            "open-set ratio only (no closed-set one): %s",
            len(single_img_ids),
            ", ".join(single_img_ids),
        )

    return ratios


CURVE_KEYS = ("closed_correct", "closed_false", "open")

# The plot of the ratios and curves (plot_confidence_curves)
PLOT_FILES = ("confidence_score_hist_and_kde.png",)


def _ratio_arrays(closed_set_true_ratio, closed_set_false_ratio, open_set_ratios):
    """The three ratio groups as arrays by curve name (None gives an empty one)."""
    groups = (closed_set_true_ratio, closed_set_false_ratio, open_set_ratios)
    return {
        key: np.array([] if group is None else group, dtype=float)
        for key, group in zip(CURVE_KEYS, groups, strict=True)
    }


def _reflected_density(kde):
    """The fitted KDE on CURVE_GRID, reflected at 0 and 1 (fit_confidence_curves)."""
    return (
        kde.evaluate(CURVE_GRID)
        + kde.evaluate(-CURVE_GRID)
        + kde.evaluate(2.0 - CURVE_GRID)
    )


def fit_confidence_curves(
    closed_set_true_ratio,
    closed_set_false_ratio,
    open_set_ratios,
    min_ratios_for_conf=DEFAULT_MIN_RATIOS_FOR_CONF,
):
    """
    Fit the confidence curves on the database-analysis ratios.

    A curve is fitted only on at least ``min_ratios_for_conf`` ratios with more
    than one distinct value (equal ratios give bandwidth 0, which cannot be
    fitted); otherwise it is None, with one warning. Without the closed_correct
    or the open curve, every confidence is NaN ("always review").

    W2/W1 is always in [0, 1], but a Gaussian KDE puts part of every kernel
    below 0 and above 1, so near the ends the curve dropped to about half the
    density. The KDE is therefore reflected at both ends: f(x) = k(x) + k(-x)
    + k(2 - x) on [0, 1] (the mass a kernel loses beyond an end is added back),
    with the same bandwidth (Scott's rule).

    Each fitted curve is returned as a lookup table on CURVE_GRID
    (ConfidenceCurve), so using it needs no statsmodels.

    Returns (closed_correct, closed_false, open) curves, each a ConfidenceCurve
    or None.
    """
    ratios = _ratio_arrays(
        closed_set_true_ratio, closed_set_false_ratio, open_set_ratios
    )
    if not any(len(ratio) for ratio in ratios.values()):
        logger.warning("No ratios to fit confidence curves on: no confidence scores")
        return None, None, None

    # Imported here: only fitting needs statsmodels, not using the curves.
    # Only the KDE module: statsmodels.api also loads the time-series part,
    # whose compiled files Windows' Smart App Control blocks.
    from statsmodels.nonparametric.kde import KDEUnivariate

    curves = {}
    for key, ratio in ratios.items():
        if len(ratio) < min_ratios_for_conf:
            reason = (
                f"only {len(ratio)} ratio(s), "
                f"min_ratios_for_conf is {min_ratios_for_conf}"
            )
        elif len(np.unique(ratio)) < 2:
            reason = f"all {len(ratio)} ratios are equal ({ratio[0]:.4f})"
        else:
            kde = KDEUnivariate(ratio)
            kde.fit(bw="scott", gridsize=100, cut=0)
            curves[key] = ConfidenceCurve(CURVE_GRID, _reflected_density(kde))
            continue
        curves[key] = None
        # closed_false is only drawn in the plot; the confidence needs the
        # closed_correct and open curves
        effect = (
            "it is left out of the plot"
            if key == "closed_false"
            else "every confidence will be NaN (always review)"
        )
        logger.warning("No %s confidence curve fitted: %s; %s", key, reason, effect)

    return tuple(curves[key] for key in CURVE_KEYS)


def plot_confidence_curves(
    closed_set_true_ratio, closed_set_false_ratio, open_set_ratios, curves, save_dir
):
    """
    Save the histograms of the database-analysis ratios with the fitted
    confidence curves (closed_correct, closed_false, open; None is not drawn)
    to save_dir, as PLOT_FILES (.png). Nothing is drawn without any
    ratio; an older plot in save_dir is removed either way, so it never shows
    other ratios.
    """
    for name in PLOT_FILES:
        Path(save_dir, name).unlink(missing_ok=True)
    ratios = _ratio_arrays(
        closed_set_true_ratio, closed_set_false_ratio, open_set_ratios
    )
    valid_ratios = [ratio for ratio in ratios.values() if len(ratio) > 0]
    if not valid_ratios:
        return

    # Imported here: only drawing needs matplotlib, not a run that loads a
    # bundle (e.g. on an edge device)
    from matplotlib import pyplot as plt

    # Determine the number of bins and the x range
    bins = int(np.sqrt(max(len(ratio) for ratio in valid_ratios)))
    x_min = min(ratio.min() for ratio in valid_ratios)
    x_max = max(ratio.max() for ratio in valid_ratios)
    x_values = np.linspace(x_min, x_max, 300)

    # --- PLOT HIST ---
    n = {key: len(ratio) for key, ratio in ratios.items()}
    colors = {"closed_correct": "green", "closed_false": "red", "open": "orange"}
    labels = {
        "closed_correct": f"Closed-Set Correct Match (#{n['closed_correct']})",
        "closed_false": f"Closed-Set False Match (#{n['closed_false']})",
        "open": f"Open-Set Match (#{n['open']})",
    }

    plt.figure(figsize=(8, 6))
    for key, ratio in ratios.items():
        if len(ratio) > 0:
            plt.hist(
                ratio,
                bins=bins,
                range=(x_min, x_max),
                density=True,
                alpha=0.6,
                color=colors[key],
                label=labels[key],
                edgecolor="black",
            )

    # --- PLOT KDE CURVES ---
    for key, curve in zip(CURVE_KEYS, curves, strict=True):
        if curve is not None:
            plt.plot(x_values, curve.evaluate(x_values), lw=2, color=colors[key])

    # finalize
    plt.xlabel("W2/W1 ratios")
    plt.ylabel("density")
    plt.title("Database match analysis")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    stamp_figure(plt.gcf())

    os.makedirs(save_dir, exist_ok=True)
    png = os.path.join(save_dir, PLOT_FILES[0])
    plt.savefig(png)
    plt.close()
    logger.debug(
        "Confidence curves plotted on ratios in [%.4f, %.4f] (%d histogram bins); "
        "plot saved to %s",
        x_min,
        x_max,
        bins,
        png,
    )


def KDE_curves(
    closed_set_true_ratio,
    closed_set_false_ratio,
    open_set_ratios,
    save_dir,
    min_ratios_for_conf=DEFAULT_MIN_RATIOS_FOR_CONF,
):
    """
    Fit the confidence curves (fit_confidence_curves) and save their plot to
    save_dir (plot_confidence_curves).

    Returns (closed_correct, closed_false, open) curves, each a ConfidenceCurve
    or None.
    """
    curves = fit_confidence_curves(
        closed_set_true_ratio,
        closed_set_false_ratio,
        open_set_ratios,
        min_ratios_for_conf=min_ratios_for_conf,
    )
    plot_confidence_curves(
        closed_set_true_ratio, closed_set_false_ratio, open_set_ratios, curves, save_dir
    )
    return curves
