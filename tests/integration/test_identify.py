"""
Integration tests for ``pipeline.identify`` on the small real-image
subset: it must give exactly what its steps give when called one by one
(search -> copy check -> vote -> ratio -> confidence).
"""

import math

import cv2
import numpy as np
import pandas as pd
import pytest

from rapid.modules.calc_similarity import similarity_w_idx_filtering
from rapid.modules.inference import (
    get_conf_score,
    get_weight_ratio,
    inference_w_confidence_scores,
)
from rapid.modules.pipeline import extract, identify
from rapid.modules.utils import (
    STATUS_IDENTIFIED,
    STATUS_IN_DATABASE,
    STATUS_NO_MATCH,
)

pytestmark = pytest.mark.integration

TOP_N = 10


class FakeCurve:
    """Stands in for a fitted KDE: evaluate() returns a constant density."""

    def __init__(self, density):
        self.density = density

    def evaluate(self, x):
        return np.array([self.density])


CURVES = (FakeCurve(3.0), FakeCurve(1.0))


def _identify(path, db, **kwargs):
    return identify(
        extract(path, _sift()),
        db["index"],
        db["idx_map"],
        TOP_N,
        img_id=path.name,
        **kwargs,
    )


def _sift():
    return cv2.SIFT.create(nfeatures=150)


def test_identify_equals_rapid_query_chain(small_db, small_subset):
    for query in sorted(small_subset.query_dir.iterdir()):
        features = extract(query, _sift())
        # The search of a RAPID query: no label, nothing excluded, k = 1
        expected_matches = similarity_w_idx_filtering(
            small_db["index"],
            small_db["idx_map"],
            "unknown",
            features.desc,
            query.name,
            idx_to_filter=[],
            k_for_knn=1,
            scenario="closed",
        )
        expected_pred, expected_top = inference_w_confidence_scores(
            expected_matches, n=TOP_N
        )
        expected_ratio = get_weight_ratio(expected_top)

        result = _identify(query, small_db, curves=CURVES)

        assert result.status == STATUS_IDENTIFIED
        pd.testing.assert_frame_equal(result.matches, expected_matches)
        assert result.prediction == expected_pred
        pd.testing.assert_frame_equal(result.top_ids, expected_top)
        assert result.ratio == expected_ratio
        assert result.confidence == get_conf_score(*CURVES, expected_ratio)


def test_identify_without_curves_gives_nan_confidence(small_db, small_subset):
    query = small_subset.query_dir / "z11_left_img-0000141.jpg"

    for curves in (None, (None, FakeCurve(1.0)), (FakeCurve(1.0), None)):
        result = _identify(query, small_db, curves=curves)

        assert result.status == STATUS_IDENTIFIED
        assert result.prediction == "z11"
        assert math.isnan(result.confidence)


def test_identify_database_copy_is_not_voted_on(small_db, small_subset):
    duplicate = small_subset.db_dir / "z10_left_img-0000110.jpg"
    copied = []

    result = _identify(duplicate, small_db, copied_imgs=copied, curves=CURVES)

    assert result.status == STATUS_IN_DATABASE
    assert result.copy_of == f"{duplicate.name} (ID z10)"
    assert result.prediction is None and result.top_ids is None
    assert math.isnan(result.confidence)
    assert len(copied) == 1  # the caller's summary list is filled


def test_identify_excluded_rows_are_never_matched(small_db, small_subset):
    # FalseTagFinder / closed-set analysis: the own image is excluded, so the
    # image is identified from the other images of the database.
    image = small_subset.db_dir / "z10_left_img-0000110.jpg"
    own_rows = small_db["idx_map"].rows_of_image(image.name)

    result = _identify(
        image, small_db, animal_id="z10", exclude_rows=own_rows, k_for_knn=10
    )

    assert result.status == STATUS_IDENTIFIED
    assert result.prediction == "z10"
    assert not set(result.matches["n1_idx"]) & set(own_rows)


def test_identify_with_every_row_excluded_has_no_match(small_db, small_subset):
    query = small_subset.query_dir / "z1_left_img-0000003.jpg"
    all_rows = range(small_db["index"].get_n_items())

    result = _identify(query, small_db, exclude_rows=all_rows)

    assert result.status == STATUS_NO_MATCH
    assert result.matches.empty and result.prediction is None
