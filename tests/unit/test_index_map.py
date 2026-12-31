"""
Unit tests for ``rapid.modules.index_map``: building the index map from one
entry per index row, its rules, and the selection of rows by image and ID.
"""

import dataclasses

import cv2
import numpy as np
import pytest

from rapid.modules.index_map import IndexMap

pytestmark = pytest.mark.unit


# =============================================================================
# IndexMap.from_rows - builds the index map (row i of the Annoy index <-> IDs)
# =============================================================================


def test_from_rows_builds_aligned_arrays():
    kps = [
        cv2.KeyPoint(x=1.5, y=2.0, size=3.0, angle=90.0, response=0.01),
        cv2.KeyPoint(x=4.0, y=5.0, size=6.0, angle=180.0, response=0.02),
        cv2.KeyPoint(x=7.0, y=8.5, size=9.0, angle=270.0, response=0.03),
    ]
    idx_map = IndexMap.from_rows(
        identities=["z1", "z1", "z2"],
        image_ids=["a.jpg", "a.jpg", "b.jpg"],
        keypoints=kps,
    )

    # Per index row: the image number, keypoint and response; the name and
    # ID once per image; no copy of the descriptors.
    assert idx_map.image.tolist() == [0, 0, 1]
    assert idx_map.image.dtype == np.int32
    assert idx_map.image_ids.tolist() == ["a.jpg", "b.jpg"]
    assert idx_map.identities.tolist() == ["z1", "z2"]
    np.testing.assert_allclose(idx_map.keypoints[2], [7.0, 8.5, 9.0, 270.0])
    np.testing.assert_allclose(idx_map.responses, [0.01, 0.02, 0.03])
    assert idx_map.keypoints.dtype == idx_map.responses.dtype == np.float32


def test_from_rows_of_an_empty_database():
    idx_map = IndexMap.from_rows([], [], [])

    assert idx_map.keypoints.shape == (0, 4)
    assert idx_map.responses.shape == (0,)


@pytest.mark.parametrize("lengths", [(2, 2, 3), (3, 2, 2), (2, 3, 2)])
def test_from_rows_rejects_mismatched_lengths(lengths):
    # Regression: the check was the chained comparison
    # `a != b != c`, i.e. `a != b and b != c`, so (2, 2, 3) passed silently
    # and gave a misaligned index map. Each list may be the odd one out.
    n_animals, n_imgs, n_kps = lengths
    with pytest.raises(ValueError):
        IndexMap.from_rows(
            identities=["z1"] * n_animals,
            image_ids=["a.jpg"] * n_imgs,
            keypoints=[cv2.KeyPoint(x=0.0, y=0.0, size=1.0)] * n_kps,
        )


# =============================================================================
# The image table of the index map and exact selection
# =============================================================================


def _map(img_ids, animal_ids):
    kps = [cv2.KeyPoint(x=float(i), y=0.0, size=1.0) for i in range(len(img_ids))]
    return IndexMap.from_rows(animal_ids, img_ids, kps)


def test_rows_of_identities_is_not_a_prefix_match():
    # Regression: a substring test made z1 select z10 and z11 too.
    idx_map = _map(["a", "b", "c", "d", "e"], ["z1", "z10", "z1", "z11", "1"])

    assert idx_map.rows_of_identities(["z1"]) == [0, 2]
    assert idx_map.rows_of_identities(["z10"]) == [1]
    assert idx_map.rows_of_identities(["1"]) == [4]
    assert idx_map.rows_of_identities({"z10", "1"}) == [1, 4]


def test_rows_of_image_is_not_a_suffix_match():
    # Regression: with image IDs being filenames, "1_L_3.jpg" is a substring
    # of "z1_L_3.jpg", so a substring test excludes both images.
    idx_map = _map(["z1_L_3.jpg", "1_L_3.jpg", "z1_L_3.jpg"], ["z1", "z1", "z1"])

    assert idx_map.rows_of_image("z1_L_3.jpg") == [0, 2]
    assert idx_map.rows_of_image("1_L_3.jpg") == [1]


def test_rows_of_a_missing_image_or_id_are_empty():
    idx_map = _map(["a", "b"], ["z1", "z2"])
    assert idx_map.rows_of_image("c") == []
    assert idx_map.rows_of_identities(["z3"]) == []


@pytest.mark.parametrize(
    "name, identity",
    [
        ("007.jpg", "007"),  # leading zeros stay
        ("7.jpg", "7"),  # an ID that looks like a number stays text
        ("1e3.jpg", "1e3"),
        ("Zébra_ß_日本.jpg", "Ä-1"),  # non-ASCII
        ("x" * 300 + ".jpg", "y" * 200),  # long
    ],
)
def test_names_and_ids_stay_text_exactly_as_given(name, identity):
    idx_map = _map([name, name, "7.0.jpg"], [identity, identity, "7.0"])
    assert idx_map.image_ids_of([0, 1, 2]).tolist() == [name, name, "7.0.jpg"]
    assert idx_map.identities_of([0, 1, 2]).tolist() == [identity, identity, "7.0"]
    assert idx_map.rows_of_image(name) == [0, 1]
    assert idx_map.rows_of_identities([identity]) == [0, 1]


def test_an_image_with_two_ids_is_rejected():
    with pytest.raises(ValueError, match="two IDs"):
        _map(["a.jpg", "a.jpg"], ["z1", "z2"])


@pytest.mark.parametrize(
    "image, image_ids, identities, message",
    [
        ([0, 2], ["a", "b"], ["z1", "z2"], "not in the image table"),
        ([0, -1], ["a", "b"], ["z1", "z2"], "not in the image table"),
        ([0, 0], ["a", "b"], ["z1", "z2"], "has no rows"),
        ([0, 1], ["a", "a"], ["z1", "z2"], "twice"),
        ([0, 1], ["a", "b"], ["z1"], "does not fit"),
    ],
)
def test_index_map_rejects_tables_that_do_not_fit(
    image, image_ids, identities, message
):
    with pytest.raises(ValueError, match=message):
        IndexMap(image, image_ids, identities, np.zeros((2, 4)), np.zeros(2))


@pytest.mark.parametrize("short", ["image", "keypoints", "responses"])
def test_index_map_rejects_rows_of_different_lengths(short):
    rows = {"image": [0, 0], "keypoints": np.zeros((2, 4)), "responses": np.zeros(2)}
    rows[short] = rows[short][:1]
    with pytest.raises(ValueError, match="rows do not fit together"):
        IndexMap(rows["image"], ["a"], ["z1"], rows["keypoints"], rows["responses"])


def test_fields_of_an_index_map_cannot_be_replaced():
    idx_map = _map(["a", "b"], ["z1", "z2"])
    with pytest.raises(dataclasses.FrozenInstanceError):
        idx_map.image = np.array([0, 0], dtype=np.int32)
