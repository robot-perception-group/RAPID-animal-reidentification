"""
Unit tests for ``rapid.modules.pipeline`` (the shared per-image
pipeline). Synthetic images only.
"""

import cv2
import numpy as np
import pytest

from rapid.modules.img_processing import preproc
from rapid.modules.pipeline import (
    extract,
    has_enough_keypoints,
    log_skip_summary,
    min_keypoints,
)
from rapid.modules.utils import (
    STATUS_FEW_KEYPOINTS,
    STATUS_IN_DATABASE,
    STATUS_UNREADABLE,
)

pytestmark = pytest.mark.unit


# -----------------------------------------------------------------------------
# has_enough_keypoints - images with fewer than nr_kps keypoints are skipped
#
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "nr_found, nr_kps, expected",
    [
        (150, 150, True),  # exactly the cap
        (152, 150, True),  # OpenCV keeps ties at the cap: a few more is fine
        (149, 150, False),  # one short: too little detail
        (1, 150, False),  # one keypoint: one vote, which gave confidence 1
        (0, 150, False),
        (1, 0, True),  # nr_kps 0 = no cap in OpenCV: one keypoint is enough
        (0, 0, False),
    ],
)
def test_has_enough_keypoints(nr_found, nr_kps, expected):
    # min_kps_ratio 1: every keypoint asked for (the default 0.5: see below)
    assert has_enough_keypoints(nr_found, nr_kps, 1.0) is expected


# min_kps_ratio lowers the minimum to a share of nr_kps (1 asks for all of
# them, as above; the default is 0.5)
@pytest.mark.parametrize(
    "nr_kps, min_kps_ratio, expected",
    [
        (150, 1.0, 150),
        (150, 0.5, 75),
        (151, 0.5, 76),  # rounded up
        (150, 0.7, 105),  # not 106 by a float error
        (150, 0.0, 1),  # at least one keypoint
        (0, 0.5, 1),  # nr_kps 0 = no cap in OpenCV
    ],
)
def test_min_keypoints(nr_kps, min_kps_ratio, expected):
    assert min_keypoints(nr_kps, min_kps_ratio) == expected


@pytest.mark.parametrize(
    "nr_found, min_kps_ratio, expected",
    [
        (75, 0.5, True),  # exactly the minimum
        (74, 0.5, False),
        (149, 0.5, True),
        (149, 1.0, False),
        (1, 0.0, True),
        (0, 0.0, False),
    ],
)
def test_has_enough_keypoints_with_min_kps_ratio(nr_found, min_kps_ratio, expected):
    assert has_enough_keypoints(nr_found, 150, min_kps_ratio) is expected


# -----------------------------------------------------------------------------
# extract
# -----------------------------------------------------------------------------


@pytest.fixture
def image_path(tmp_path, synthetic_bgr_image):
    path = tmp_path / "z1_left_img.png"
    cv2.imwrite(str(path), synthetic_bgr_image)
    return path


def test_extract_gives_the_same_features_as_preproc_and_sift(image_path):
    sift = cv2.SIFT.create(nfeatures=20)

    features = extract(image_path, sift)

    expected_kps, expected_desc = sift.detectAndCompute(preproc(str(image_path)), None)
    assert not features.skipped
    assert features.skip_status is None
    assert len(features.kps) == len(expected_kps) >= 20
    np.testing.assert_array_equal(features.desc, expected_desc)
    assert [kp.pt for kp in features.kps] == [kp.pt for kp in expected_kps]


def test_extract_skips_image_with_too_few_keypoints(tmp_path):
    path = tmp_path / "flat.png"
    cv2.imwrite(str(path), np.full((300, 400, 3), 128, dtype=np.uint8))

    features = extract(path, cv2.SIFT.create(nfeatures=20))

    assert features.skipped
    assert features.skip_status == STATUS_FEW_KEYPOINTS
    assert "fewer than 10 keypoints" in features.skip_reason


def test_extract_min_kps_ratio_keeps_image_below_nr_kps(image_path):
    # Ask SIFT for more keypoints than the image has, but less than twice as
    # many: skipped at a ratio of 1, kept at the default 0.5
    img = preproc(str(image_path))
    nr_found = len(cv2.SIFT.create(nfeatures=0).detect(img, None))
    assert nr_found >= 2
    sift = cv2.SIFT.create(nfeatures=nr_found + nr_found // 2)

    strict = extract(image_path, sift, min_kps_ratio=1.0)
    lenient = extract(image_path, sift)

    assert strict.skip_status == STATUS_FEW_KEYPOINTS
    assert "min_kps_ratio=1.0" in strict.skip_reason
    assert not lenient.skipped
    assert len(lenient.kps) == len(lenient.desc) == nr_found


def test_extract_skips_unreadable_image(tmp_path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not an image")

    features = extract(path, cv2.SIFT.create(nfeatures=20))

    assert features.skipped
    assert features.skip_status == STATUS_UNREADABLE
    assert features.desc is None
    assert features.skip_reason


def test_extract_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract(tmp_path / "missing.jpg", cv2.SIFT.create(nfeatures=20))


# -----------------------------------------------------------------------------
# log_skip_summary
# -----------------------------------------------------------------------------


def test_log_skip_summary_one_warning_per_reason(caplog):
    skips = {
        STATUS_UNREADABLE: ["a.jpg", "b.jpg"],
        STATUS_FEW_KEYPOINTS: ["c.jpg"],
        STATUS_IN_DATABASE: [],
    }

    with caplog.at_level("WARNING"):
        log_skip_summary(skips, "query image(s)", nr_kps=150)

    assert [r.getMessage() for r in caplog.records] == [
        "1 query image(s) skipped (fewer than 75 keypoints: nr_kps=150, "
        "min_kps_ratio=0.5): c.jpg",
        "2 query image(s) skipped (cannot read the image): a.jpg, b.jpg",
    ]


def test_log_skip_summary_shows_the_minimum_of_min_kps_ratio(caplog):
    with caplog.at_level("WARNING"):
        log_skip_summary(
            {STATUS_FEW_KEYPOINTS: ["c.jpg"]},
            "query image(s)",
            nr_kps=150,
            min_kps_ratio=0.7,
        )

    assert [r.getMessage() for r in caplog.records] == [
        "1 query image(s) skipped (fewer than 105 keypoints: nr_kps=150, "
        "min_kps_ratio=0.7): c.jpg",
    ]


def test_log_skip_summary_nothing_skipped_logs_nothing(caplog):
    with caplog.at_level("WARNING"):
        log_skip_summary({}, "query image(s)", nr_kps=150, verb="left out")

    assert caplog.records == []
