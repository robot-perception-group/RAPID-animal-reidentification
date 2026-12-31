"""
Unit tests for ``rapid.modules.inference`` (Module-4 Inference, Module-5 Evaluate).

The core idea of RAPID's vote: every query keypoint votes for the animal of its
nearest database keypoint, with weight 1 / distance (distance floored at
MIN_DISTANCE). Weights are summed per
animal and normalized to sum to 1. Here we feed hand-made similarity tables
whose winner is obvious.
"""

import math

import numpy as np
import pandas as pd
import pytest

from rapid.modules.db_analysis import KDE_curves
from rapid.modules.inference import (
    CURVE_GRID,
    MIN_DISTANCE,
    ConfidenceCurve,
    get_conf_score,
    get_weight_ratio,
    images_per_id,
    inference_w_confidence_scores,
    match_weights,
)

pytestmark = pytest.mark.unit


def make_similarity_df(matches):
    """Helper: build the minimal similarity table from (animal_id, distance) pairs,
    i.e. one row per query keypoint, as produced by calc_similarity.similarity."""
    return pd.DataFrame(matches, columns=["n1_animal_id", "n1_distance"])


class FakeCurve:
    """Stand-in for a fitted confidence curve (inference.ConfidenceCurve).

    get_conf_score only calls ``curve.evaluate(ratio)[0]``. A fake with a fixed
    answer lets us test the formula without fitting any real distribution.
    This technique is called a "test double" (or "stub").
    """

    def __init__(self, value):
        self.value = value

    def evaluate(self, ratio):
        return [self.value]


# =============================================================================
# inference_w_confidence_scores - the weighted vote
# =============================================================================


def test_inference_majority_and_closeness_wins():
    # A: 3 votes at distance 1   -> weight 3 * 1/1   = 3.0
    # B: 2 votes at distance 4   -> weight 2 * 1/4   = 0.5
    df = make_similarity_df([("A", 1), ("A", 1), ("A", 1), ("B", 4), ("B", 4)])

    pred, top = inference_w_confidence_scores(df, n=10)

    assert pred == "A"
    assert list(top["n1_animal_id"]) == ["A", "B"]  # sorted, best first
    assert top["weighted_ids"].iloc[0] == pytest.approx(3.0 / 3.5)
    assert top["weighted_ids"].sum() == pytest.approx(1.0)  # normalized
    assert list(top["freq"]) == [3, 2]  # raw vote counts


def test_inference_close_votes_beat_many_far_votes():
    # 1 very close vote (1/1 = 1) beats 5 far votes (5 * 1/20 = 0.25).
    df = make_similarity_df([("A", 1)] + [("B", 20)] * 5)
    pred, _ = inference_w_confidence_scores(df, n=10)
    assert pred == "A"


def test_inference_top_n_limits_rows():
    df = make_similarity_df([(f"id{i}", i + 1) for i in range(20)])
    _, top = inference_w_confidence_scores(df, n=5)
    assert len(top) == 5


@pytest.mark.parametrize("bad_n", [0, -1, 2.5])
def test_inference_rejects_bad_n(bad_n):
    with pytest.raises(ValueError):
        inference_w_confidence_scores(make_similarity_df([("A", 1)]), n=bad_n)


def test_inference_rejects_missing_columns():
    with pytest.raises(ValueError):
        inference_w_confidence_scores(pd.DataFrame({"x": [1]}), n=5)


def test_inference_leaves_input_unchanged():
    df = make_similarity_df([("A", 1.0), ("B", 2.0)])
    before = df.copy()
    inference_w_confidence_scores(df, n=10)
    pd.testing.assert_frame_equal(df, before)


def _pandas_vote(df, n):
    """The vote written in pandas, as the reference for the numpy vote."""
    df = df.assign(reciprocal_distance=match_weights(df["n1_distance"]))
    weighted = df.groupby("n1_animal_id")["reciprocal_distance"].sum().reset_index()
    freq = df["n1_animal_id"].value_counts().reset_index()
    freq.columns = ["n1_animal_id", "freq"]
    weighted = weighted.merge(freq, on="n1_animal_id", how="left")
    weighted["weighted_ids"] = (
        weighted["reciprocal_distance"] / df["reciprocal_distance"].sum()
    )
    return weighted.sort_values("weighted_ids", ascending=False).head(n)


@pytest.mark.parametrize("n", [1, 5, 10, 50])
def test_inference_gives_the_table_of_the_pandas_vote(n):
    # The vote moved from pandas to numpy; the top-N table must stay
    # the same: columns, row labels, IDs (text, e.g. "007" and "z10"), match
    # counts, and the weights up to the order of the float additions.
    rng = np.random.default_rng(0)
    ids = ["007", "7", "z1", "z10", "z2", "Ä", "a"] + [f"id{i}" for i in range(20)]
    df = make_similarity_df(
        list(
            zip(
                rng.choice(ids, 150).tolist(),
                rng.uniform(0, 400, 150).round(1).tolist(),
                strict=True,
            )
        )
    )
    prediction, top_n = inference_w_confidence_scores(df, n=n)
    expected = _pandas_vote(df, n)
    pd.testing.assert_frame_equal(top_n, expected, rtol=1e-12, atol=0)
    assert prediction == expected["n1_animal_id"].iloc[0]


def test_inference_equal_shares_in_name_order():
    # Equal weights: the IDs keep their name order (as the stable sort of
    # pandas did for a short table), so the result never depends on chance
    df = make_similarity_df([("B", 2.0), ("C", 1.0), ("A", 2.0), ("D", 4.0)])
    _, top_n = inference_w_confidence_scores(df, n=10)
    assert top_n["n1_animal_id"].tolist() == ["C", "A", "B", "D"]


# Regression tests for zero-distance weights: a distance of exactly
# 0 (identical descriptors, e.g. the query image is also in the database) used to
# give weight 1/0 = inf, and the normalization inf/inf produced NaN weights, an
# arbitrary prediction and a NaN ratio. Distances are now floored at MIN_DISTANCE.


def test_inference_zero_distance_gives_finite_weights():
    df = make_similarity_df([("A", 0.0), ("A", 1.0), ("B", 2.0)])
    _, top = inference_w_confidence_scores(df, n=10)
    assert np.isfinite(top["weighted_ids"]).all()
    assert top["weighted_ids"].sum() == pytest.approx(1.0)


def test_inference_zero_distance_is_weighted_as_min_distance():
    # A: 1/MIN_DISTANCE + 1/1 = 2, B: 1/2 = 0.5 -> A wins with 2 / 2.5
    df = make_similarity_df([("A", 0.0), ("A", 1.0), ("B", 2.0)])
    pred, top = inference_w_confidence_scores(df, n=10)
    assert pred == "A"
    assert top["weighted_ids"].iloc[0] == pytest.approx(2.0 / 2.5)
    assert get_weight_ratio(top) == pytest.approx(0.25)


def test_inference_all_zero_distances():
    # Every match identical: plain vote count, no NaN anywhere
    df = make_similarity_df([("A", 0.0)] * 3 + [("B", 0.0)])
    pred, top = inference_w_confidence_scores(df, n=10)
    assert pred == "A"
    assert list(top["weighted_ids"]) == pytest.approx([0.75, 0.25])
    assert get_weight_ratio(top) == pytest.approx(1 / 3)


def test_match_weights_floor():
    weights = match_weights([0.0, 0.5, MIN_DISTANCE, 4.0, 250.0])
    assert np.isfinite(weights).all()
    # At or below the floor: 1 / MIN_DISTANCE
    assert weights[:3] == pytest.approx([1 / MIN_DISTANCE] * 3)
    # Above the floor: unchanged 1 / distance
    assert weights[3:] == pytest.approx([1 / 4.0, 1 / 250.0])


# =============================================================================
# get_weight_ratio - W2 / W1 (runner-up weight / winner weight)
# 0 = clear winner, 1 = tie between the top two IDs
# =============================================================================


def test_ratio_of_top_two():
    top = pd.DataFrame({"weighted_ids": [0.6, 0.3, 0.1]})
    assert get_weight_ratio(top) == pytest.approx(0.5)


def test_ratio_single_candidate_is_zero():
    assert get_weight_ratio(pd.DataFrame({"weighted_ids": [1.0]})) == 0


def test_get_weight_ratio_input_validation():
    with pytest.raises(TypeError):
        get_weight_ratio([0.6, 0.4])
    with pytest.raises(ValueError):
        get_weight_ratio(pd.DataFrame({"other": [1.0]}))


# =============================================================================
# images_per_id - the database images behind each candidate, most votes first
# =============================================================================


def _matches(rows):
    """Helper: (animal_id, img_id, distance) per match, like Identification.matches."""
    return pd.DataFrame(rows, columns=["n1_animal_id", "n1_img_id", "n1_distance"])


def test_images_per_id_most_votes_first():
    matches = _matches(
        [
            ("z1", "a.jpg", 100.0),  # a: 1 vote of 0.01
            ("z1", "b.jpg", 10.0),  # b: 1 vote of 0.1 -> first
            ("z1", "c.jpg", 50.0),  # c: 2 votes of 0.02 = 0.04 -> second
            ("z1", "c.jpg", 50.0),
            ("z2", "d.jpg", 20.0),
        ]
    )
    assert images_per_id(matches, ["z1", "z2"]) == {
        "z1": ["b.jpg", "c.jpg", "a.jpg"],
        "z2": ["d.jpg"],
    }


def test_images_per_id_ties_more_matches_then_image_id():
    matches = _matches(
        [
            ("z1", "y.jpg", 20.0),  # y: 0.05, 1 match
            ("z1", "x.jpg", 40.0),  # x: 0.05, 2 matches -> before y
            ("z1", "x.jpg", 40.0),
            ("z1", "w.jpg", 20.0),  # w: same as y -> w before y by name
        ]
    )
    assert images_per_id(matches, ["z1"]) == {"z1": ["x.jpg", "w.jpg", "y.jpg"]}


def test_images_per_id_only_the_asked_ids_and_empty_without_matches():
    matches = _matches([("z1", "a.jpg", 10.0), ("z2", "b.jpg", 10.0)])
    assert images_per_id(matches, ["z2", "z9"]) == {"z2": ["b.jpg"], "z9": []}


# =============================================================================
# get_conf_score - P(correct) = f_correct(r) / (f_correct(r) + f_open(r))
# =============================================================================


def test_conf_score_formula():
    # f_correct = 3, f_open = 1  ->  3 / (3 + 1) = 0.75
    score = get_conf_score(FakeCurve(3.0), FakeCurve(1.0), ratio=0.4)
    assert score == pytest.approx(0.75)


def test_conf_score_all_votes_for_one_id_is_one():
    # A full set of keypoints (150) all voting for one ID: only one candidate,
    # ratio 0, and full confidence. Images with fewer keypoints never get here
    # (has_enough_keypoints).
    pred, top = inference_w_confidence_scores(
        make_similarity_df([("A", 50.0 + i) for i in range(150)]), 10
    )
    assert pred == "A" and len(top) == 1
    ratio = get_weight_ratio(top)
    assert ratio == 0
    assert get_conf_score(FakeCurve(0.0), FakeCurve(0.0), ratio) == 1


# =============================================================================
# ConfidenceCurve - the fitted curve as a lookup table
# =============================================================================


def test_confidence_curve_interpolates_linearly_between_grid_points():
    curve = ConfidenceCurve(np.array([0.0, 0.5, 1.0]), np.array([2.0, 4.0, 0.0]))
    np.testing.assert_allclose(curve.evaluate([0.0, 0.25, 0.5, 0.75]), [2, 3, 4, 2])


def test_confidence_curve_returns_an_array_for_a_number():
    # get_conf_score reads curve.evaluate(ratio)[0]
    curve = ConfidenceCurve(CURVE_GRID, np.ones_like(CURVE_GRID))
    assert curve.evaluate(0.3).shape == (1,)


def test_curve_grid_covers_every_possible_ratio():
    # W2/W1 is always in [0, 1]: no ratio falls outside the table
    assert CURVE_GRID[0] == 0 and CURVE_GRID[-1] == 1


def test_conf_score_with_too_few_analysis_samples_is_nan(tmp_path):
    # Regression test: one sample per group is too few to fit a
    # density curve. KDE_curves returns None for it, and get_conf_score used to
    # crash with "'NoneType' object has no attribute 'evaluate'".
    curve_correct, _, curve_open = KDE_curves([0.2], [0.8], [0.9], str(tmp_path))
    assert curve_correct is None and curve_open is None
    assert math.isnan(get_conf_score(curve_correct, curve_open, ratio=0.5))


@pytest.mark.parametrize(
    "curves", [(None, FakeCurve(1.0)), (FakeCurve(1.0), None), (None, None)]
)
@pytest.mark.parametrize("ratio", [0, 0.5])
def test_conf_score_without_a_curve_is_nan_even_for_ratio_zero(curves, ratio):
    # Without calibration every query is "always review", also a unanimous one.
    assert math.isnan(get_conf_score(*curves, ratio))


def test_conf_score_where_both_curves_are_zero_is_nan(recwarn):
    # Far outside the analysed ratios both densities can be 0: 0 / 0 is NaN,
    # returned directly instead of numpy's division warning.
    score = get_conf_score(FakeCurve(np.float64(0)), FakeCurve(np.float64(0)), 0.5)
    assert math.isnan(score)
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]
