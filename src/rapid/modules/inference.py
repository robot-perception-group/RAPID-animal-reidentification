import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Points the confidence curves are tabulated on: W2/W1 is always in [0, 1]
CURVE_GRID = np.linspace(0.0, 1.0, 1001)


@dataclass(eq=False)
class ConfidenceCurve:
    """A fitted confidence curve as a lookup table: the density at
    the points x (CURVE_GRID), linearly interpolated in between. Needs only
    numpy, so identifying queries (e.g. on an edge device) does not need
    statsmodels, which fits the curve (db_analysis.KDE_curves)."""

    x: np.ndarray
    density: np.ndarray

    def evaluate(self, ratio) -> np.ndarray:
        """Density at ``ratio`` (a number or an array), always as an array."""
        return np.atleast_1d(np.interp(ratio, self.x, self.density))


MIN_DISTANCE = 1.0  # to avoid division by zero in match_weights


def match_weights(distances) -> np.ndarray:
    """Vote weight per match: 1 / distance, with the distance floored at
    MIN_DISTANCE so identical descriptors give a large but finite weight."""
    distances = np.asarray(distances, dtype=float)
    return 1.0 / np.maximum(distances, MIN_DISTANCE)


def inference_w_confidence_scores(
    similarity_df: pd.DataFrame, n: int
) -> (str, pd.DataFrame):
    """
    Computes the most frequent animal ID using weighted similarity scores based on
    the inverse of distance,
    and returns the predicted label with its top weighted IDs.

    Args:
    - similarity_df (pd.DataFrame): DataFrame containing similarity data,
    must include 'n1_animal_id' and 'n1_distance'.
    - n (int): The number of top weighted animal IDs to return.

    Returns:
    - prediction (str): The predicted label for query.
    - top_n (pd.Dataframe): DataFrame with the top n weighted animal IDs.

    Raises:
    - ValueError: If `similarity_df` does not contain the required columns or if `n`
    is non-positive.
    """

    if not isinstance(similarity_df, pd.DataFrame):
        raise TypeError("The similarity_df must be a pandas DataFrame.")

    if not all(col in similarity_df.columns for col in ["n1_animal_id", "n1_distance"]):
        raise ValueError(
            "The similarity DataFrame must contain columns 'n1_animal_id' and "
            "'n1_distance'."
        )

    if not isinstance(n, int) or n <= 0:
        raise ValueError("The parameter 'n' must be a positive integer.")

    # numpy, not pandas: a query has only ~150 matches, where pandas'
    # group-by and merge overhead cost ~5 ms per query
    weights = match_weights(similarity_df["n1_distance"])
    n_floored = int((similarity_df["n1_distance"] < MIN_DISTANCE).sum())
    if n_floored:
        logger.debug(
            "%d of %d matches closer than MIN_DISTANCE=%s: distance floored",
            n_floored,
            len(similarity_df),
            MIN_DISTANCE,
        )

    # Per ID (in name order): sum of the match weights and number of matches
    ids, id_of_match = np.unique(
        similarity_df["n1_animal_id"].to_numpy(dtype=object), return_inverse=True
    )
    reciprocal_distance = np.bincount(id_of_match, weights=weights)
    freq = np.bincount(id_of_match)
    # Share of all the weight
    weighted_ids = reciprocal_distance / weights.sum()

    # Largest share first; equal shares in name order
    order = np.lexsort((np.arange(len(ids)), -weighted_ids))[:n]
    top_n = pd.DataFrame(
        {
            "n1_animal_id": ids[order],
            "reciprocal_distance": reciprocal_distance[order],
            "freq": freq[order],
            "weighted_ids": weighted_ids[order],
        },
        # the row labels pandas gave: the ID's place in name order
        index=order,
    )
    prediction = top_n["n1_animal_id"].iloc[0]

    return prediction, top_n


def images_per_id(matches: pd.DataFrame, ids) -> dict[str, list[str]]:
    """
    The database images of each ID in ``ids`` that got votes, most votes first.

    Votes are the same match weights that rank the IDs (match_weights), summed
    per database image. Ties go to the image with more matches, then to the
    smaller image ID, so the order is always the same. An ID without matches
    gets an empty list.

    Args:
    - matches: one row per match, with 'n1_animal_id', 'n1_img_id' and
      'n1_distance' (Identification.matches)
    - ids: the IDs to list, e.g. the top-N candidates

    Plain Python, not pandas: a query has only ~150 matches, where pandas'
    group-by overhead cost ~5 ms per query.
    """
    images = {animal_id: {} for animal_id in ids}  # ID -> image -> [votes, n]
    weights = match_weights(matches["n1_distance"]).tolist()
    for animal_id, img_id, weight in zip(
        matches["n1_animal_id"].tolist(),
        matches["n1_img_id"].tolist(),
        weights,
        strict=True,
    ):
        if animal_id in images:
            vote = images[animal_id].setdefault(str(img_id), [0.0, 0])
            vote[0] += weight
            vote[1] += 1
    return {
        animal_id: sorted(votes, key=lambda img: (-votes[img][0], -votes[img][1], img))
        for animal_id, votes in images.items()
    }


def get_weight_ratio(top_ids_df: pd.DataFrame) -> float:
    """
    Computes the ratio between the first two weighted IDs in the top n DataFrame.
    If there is only one value, it returns a ratio of 0.

    Args:
    - top_ids_df (pd.DataFrame): A DataFrame containing 'weighted_ids' column for top
    IDs.

    Returns:
    - float: The ratio between the first and second weighted ID. Returns 0 if only
    one value is available.

    Raises:
    - ValueError: If 'weighted_ids' column is not found in the DataFrame.
    """

    if not isinstance(top_ids_df, pd.DataFrame):
        raise TypeError("The top_ids_df must be a pandas DataFrame.")

    if "weighted_ids" not in top_ids_df.columns:
        raise ValueError("The DataFrame must contain a 'weighted_ids' column.")

    weighted_id_values = top_ids_df["weighted_ids"].head(2).values

    if len(weighted_id_values) > 1:
        weighted_ids_pred1 = weighted_id_values[0]  # First value
        weighted_ids_pred2 = weighted_id_values[1]  # Second value
        ratio = weighted_ids_pred2 / weighted_ids_pred1
    else:
        ratio = 0

    return ratio


def get_conf_score(curve_correct_match, curve_open_match, ratio):
    """Confidence that the predicted ID is correct, from the W2/W1 ratio.
    A ratio of 0 means every match voted for one single ID.

    NaN ("always review") when a curve is missing (not fitted, see KDE_curves)
    or when both curves are 0 at this ratio (far outside the analysed ratios).
    """
    if curve_correct_match is None or curve_open_match is None:
        return math.nan
    if ratio == 0:
        logger.debug("Ratio is 0 (all matches vote for one ID): confidence set to 1")
        return 1

    true = curve_correct_match.evaluate(ratio)[0]
    false = curve_open_match.evaluate(ratio)[0]
    if not true + false > 0:
        logger.debug("Both curves are 0 at ratio %.4f: confidence NaN", ratio)
        return math.nan
    return true / (false + true)
