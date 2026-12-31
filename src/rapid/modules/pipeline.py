"""
pipeline.py

The per-image pipeline shared by build_db, RAPID, FalseTagFinder and the
database analysis, so every image goes through the same steps:

- extract(image) -> Features: read, preprocess, SIFT, keypoint minimum
- features_from_index(index, idx_map, rows) -> Features: the same features of
  a database image, taken from the database instead of the image
- identify(features, database) -> Identification: search, copy check, votes,
  top-N, ratio, confidence and the matches
- log_skip_summary(skips): the end-of-run list of skipped images
"""

import logging
import math
from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd

from rapid.modules.calc_similarity import (
    check_database_copy,
    similarity_w_idx_filtering,
)
from rapid.modules.img_processing import UnreadableImageError, preproc
from rapid.modules.inference import (
    get_conf_score,
    get_weight_ratio,
    inference_w_confidence_scores,
)
from rapid.modules.utils import (
    DEFAULT_MIN_KPS_RATIO,
    STATUS_FEW_KEYPOINTS,
    STATUS_IDENTIFIED,
    STATUS_IN_DATABASE,
    STATUS_NO_MATCH,
    STATUS_UNREADABLE,
)

logger = logging.getLogger(__name__)

# Why an image was skipped, as written in the end-of-run summary
SKIP_REASONS = {
    STATUS_FEW_KEYPOINTS: (
        "fewer than {min_kps} keypoints: nr_kps={nr_kps}, min_kps_ratio={min_kps_ratio}"
    ),
    STATUS_IN_DATABASE: "identical copy in the database",
    STATUS_UNREADABLE: "cannot read the image",
}


def min_keypoints(nr_kps: int, min_kps_ratio: float = DEFAULT_MIN_KPS_RATIO) -> int:
    """The fewest keypoints an image needs: ``min_kps_ratio`` of the number SIFT
    was asked for (nr_kps), rounded up, and at least one."""
    # round() first: e.g. 0.7 * 150 must not become 106 by a float error
    return max(math.ceil(round(nr_kps * min_kps_ratio, 6)), 1)


def has_enough_keypoints(
    nr_found: int, nr_kps: int, min_kps_ratio: float = DEFAULT_MIN_KPS_RATIO
) -> bool:
    """True if an image gave at least ``min_keypoints`` keypoints. With the
    default ratio of 0.5 that is half the number SIFT was asked for."""
    return nr_found >= min_keypoints(nr_kps, min_kps_ratio)


@dataclass(frozen=True)
class Features:
    """SIFT features of one image, or why the image was skipped.

    - kps: SIFT keypoints (cv2.KeyPoint) in preprocessed-image coordinates
    - desc: descriptors, one row per keypoint; None if the image was skipped
      before SIFT or SIFT found no keypoints
    - skip_status: None if the image can be used, else STATUS_UNREADABLE or
      STATUS_FEW_KEYPOINTS (the values of the results CSV "status" column)
    - skip_reason: why it was skipped, for the log
    """

    kps: tuple = ()
    desc: np.ndarray | None = None
    skip_status: str | None = None
    skip_reason: str = ""

    @property
    def skipped(self) -> bool:
        return self.skip_status is not None


def extract(img_path, sift_extractor, min_kps_ratio=DEFAULT_MIN_KPS_RATIO) -> Features:
    """
    Read, preprocess and describe one image with SIFT.

    SIFT returns at most the number of keypoints it was asked for (its
    nfeatures, nr_kps). The image is skipped (``skip_status`` set) if OpenCV
    cannot read it or if SIFT finds fewer than ``min_kps_ratio`` of that
    number (see min_keypoints): the same minimum for database and query
    images.

    A missing file is not a skip: it raises FileNotFoundError, as the callers
    only pass files they have just listed.
    """
    try:
        img = preproc(str(img_path))
    except UnreadableImageError as err:
        return Features(skip_status=STATUS_UNREADABLE, skip_reason=str(err))

    kps, desc = sift_extractor.detectAndCompute(img, None)
    nr_kps = sift_extractor.getNFeatures()
    if not has_enough_keypoints(len(kps), nr_kps, min_kps_ratio):
        reason = SKIP_REASONS[STATUS_FEW_KEYPOINTS].format(
            min_kps=min_keypoints(nr_kps, min_kps_ratio),
            nr_kps=nr_kps,
            min_kps_ratio=min_kps_ratio,
        )
        return Features(
            kps=kps,
            desc=desc,
            skip_status=STATUS_FEW_KEYPOINTS,
            skip_reason=f"{len(kps)} keypoints, {reason}",
        )

    return Features(kps=kps, desc=desc)


def features_from_index(db_index, idx_map, rows) -> Features:
    """
    The features of a database image from its rows in the database, so the
    image is not read again: the descriptors from the Annoy index,
    the keypoints from the index map.

    build_db adds an image's descriptors in SIFT's order, and both are stored
    as float32, as SIFT gives them, so the result equals what ``extract``
    gives for the image: the same descriptors bit for bit, and keypoints with
    the same position, size, angle and response (their octave and class_id
    are not stored and stay at OpenCV's defaults).

    Args:
    - db_index, idx_map: the database
    - rows: the image's index rows, in order (IndexMap.rows_of_image); not
      empty
    """
    desc = np.array([db_index.get_item_vector(row) for row in rows], np.float32)
    kps = tuple(
        cv2.KeyPoint(float(x), float(y), float(size), float(angle), float(response))
        for (x, y, size, angle), response in zip(
            idx_map.keypoints[rows], idx_map.responses[rows], strict=True
        )
    )
    return Features(kps=kps, desc=desc)


@dataclass(frozen=True)
class Identification:
    """Result of identifying one image against the database.

    - status: STATUS_IDENTIFIED, STATUS_IN_DATABASE (exact copy of a database
      image, not voted on) or STATUS_NO_MATCH (every database row excluded)
    - matches: one row per query keypoint with a valid neighbour: q_vec_idx
      (query keypoint), n1_idx (database row = database keypoint), n1_img_id,
      n1_animal_id, n1_distance
    - prediction, top_ids: the winning ID and the top-N table of the vote;
      None unless identified
    - ratio: W2/W1 of the top two IDs (0 if only one ID got votes)
    - confidence: from the curves; NaN without curves or if not identified
    - copy_of: the copied database image(s), if status is STATUS_IN_DATABASE
    """

    status: str
    matches: pd.DataFrame = field(repr=False)
    prediction: str | None = None
    top_ids: pd.DataFrame | None = field(default=None, repr=False)
    ratio: float = math.nan
    confidence: float = math.nan
    copy_of: str = ""


def identify(
    features,
    db_index,
    idx_map,
    top_n,
    *,
    img_id,
    animal_id="unknown",
    curves=None,
    exclude_rows=(),
    k_for_knn=1,
    scenario="closed",
    stage="Query",
    copied_imgs=None,
) -> Identification:
    """
    Identify one image: nearest database neighbour of every keypoint, exact-copy
    check, weighted vote, top-N, ratio and confidence.

    Who excludes what (k_for_knn must stay as given: Annoy's nearest neighbour
    depends on the number of neighbours asked for):
    - RAPID query: nothing, k_for_knn=1
    - FalseTagFinder and the closed-set analysis: the rows of the own image,
      k_for_knn=10
    - open-set analysis: the rows of the own animal, k_for_knn = number of its
      images + 1, scenario="open"

    Args:
    - features: Features of the image (from extract, not skipped)
    - db_index, idx_map: the database (Annoy index and its index map)
    - top_n: number of IDs in the top-N table (topN_ids_match)
    - img_id, animal_id: the image's name and label ("unknown" for a query),
      written into the matches and the log
    - curves: (closed_correct, open) KDE curves; None gives confidence NaN
    - scenario: "closed" or "open", only labels the search's log lines
    - stage, copied_imgs: name in the copy warning and the caller's summary list
      (see check_database_copy)
    """
    matches = similarity_w_idx_filtering(
        db_index,
        idx_map,
        animal_id,
        features.desc,
        img_id,
        exclude_rows,
        k_for_knn=k_for_knn,
        scenario=scenario,
    )
    if matches.empty:
        return Identification(status=STATUS_NO_MATCH, matches=matches)

    copy_of = check_database_copy(
        matches,
        img_id,
        animal_id,
        [] if copied_imgs is None else copied_imgs,
        stage=stage,
    )
    if copy_of:
        return Identification(
            status=STATUS_IN_DATABASE, matches=matches, copy_of=copy_of
        )

    prediction, top_ids = inference_w_confidence_scores(matches, n=top_n)
    ratio = get_weight_ratio(top_ids)
    confidence = math.nan
    if curves is not None and all(curve is not None for curve in curves):
        confidence = get_conf_score(curves[0], curves[1], ratio)

    return Identification(
        status=STATUS_IDENTIFIED,
        matches=matches,
        prediction=prediction,
        top_ids=top_ids,
        ratio=ratio,
        confidence=confidence,
    )


def log_skip_summary(
    skips, images, nr_kps, verb="skipped", min_kps_ratio=DEFAULT_MIN_KPS_RATIO
):
    """
    One warning per skip reason, e.g. "2 query image(s) skipped (cannot read
    the image): a.jpg, b.jpg". Shared by RAPID, FalseTagFinder and the database
    analysis.

    Args:
    - skips: {skip status: [image names]}; a status's list can be passed to
      identify() as ``copied_imgs``
    - images: what was skipped, e.g. "query image(s)"
    - nr_kps: shown in the keypoint reason
    - verb: e.g. "skipped" or "left out of the analysis"
    - min_kps_ratio: shown in the keypoint reason, with the minimum it gives
    """
    for status, reason in SKIP_REASONS.items():
        names = skips.get(status, [])
        if names:
            logger.warning(
                "%d %s %s (%s): %s",
                len(names),
                images,
                verb,
                reason.format(
                    min_kps=min_keypoints(nr_kps, min_kps_ratio),
                    nr_kps=nr_kps,
                    min_kps_ratio=min_kps_ratio,
                ),
                ", ".join(names),
            )
