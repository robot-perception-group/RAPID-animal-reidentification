"""
Unit tests for ``rapid.modules.calc_similarity`` (Module-3: Similarity).

Instead of real SIFT descriptors we build a TINY index by hand, with
vectors whose nearest neighbours are obvious. That way the expected answer is
known exactly and the test is fast and deterministic. The tests that search run
with annoy and with the exact search.
"""

import numpy as np
import pandas as pd
import pytest

from rapid.modules.calc_similarity import (
    check_database_copy,
    find_database_copy,
    find_valid_knn,
    format_database_copies,
    similarity_w_idx_filtering,
)
from rapid.modules.index_map import IndexMap
from rapid.modules.search_index import new_index

pytestmark = pytest.mark.unit

DIM = 4


@pytest.fixture
def tiny_annoy_db(needs_annoy):
    """tiny_db with annoy only, for find_valid_knn: the exact search leaves the
    excluded rows out itself."""
    return _tiny_db("annoy")


@pytest.fixture
def tiny_db(search):
    """The small database, once with each search."""
    return _tiny_db(search)


def _tiny_db(search):
    """A 4-vector database: two vectors of animal A, two of animal B.

    Row i of the index belongs to the image i of the index map's image
    table (one row per image here), as in RAPID's real index map.

        idx  vector         animal  image
        0    [0, 0, 0, 0]   A       a1.jpg
        1    [1, 0, 0, 0]   A       a2.jpg
        2    [10, 10, 0, 0] B       b1.jpg
        3    [11, 10, 0, 0] B       b2.jpg
    """
    vectors = np.array(
        [[0, 0, 0, 0], [1, 0, 0, 0], [10, 10, 0, 0], [11, 10, 0, 0]],
        dtype=np.float32,
    )
    index = new_index(search, DIM, "euclidean")
    for i, v in enumerate(vectors):
        index.add_item(i, v)
    # Many trees on 4 items = effectively exact search, so results are stable.
    index.build(10)

    idx_map = IndexMap(
        [0, 1, 2, 3],
        ["a1.jpg", "a2.jpg", "b1.jpg", "b2.jpg"],
        ["A", "A", "B", "B"],
        np.zeros((4, 4)),
        np.zeros(4),
    )
    return index, idx_map, vectors


def _search(vectors, idx_map, index):
    """The nearest database row of every vector, with nothing excluded: the
    search of a RAPID query (image q.jpg, no label)."""
    return similarity_w_idx_filtering(
        index,
        idx_map,
        "unknown",
        vectors,
        "q.jpg",
        idx_to_filter=[],
        k_for_knn=1,
        scenario="closed",
    )


# =============================================================================
# find_valid_knn - nearest neighbour while EXCLUDING some rows
# (used by the database analysis and FalseTagFinder so an image does not
#  match itself, or, in the open set, its own animal)
# =============================================================================


def test_find_valid_knn_skips_excluded(tiny_annoy_db):
    index, _, vectors = tiny_annoy_db
    # Exact match is row 0, but it is excluded -> next closest is row 1.
    idx, dist, k_used = find_valid_knn(index, vectors[0], {0}, k_for_knn=4)
    assert idx == 1
    assert dist == pytest.approx(1.0)
    assert k_used == 4


def test_find_valid_knn_searches_beyond_k_when_all_excluded(tiny_annoy_db):
    """Regression test for the open-set search beyond the own animal.

    The open-set analysis asked for (number of images of the animal + 1)
    neighbours and, if all of them belonged to the excluded animal, returned the
    last one anyway: a vote for the animal that is supposed to be "new". Now the
    search asks for more neighbours until one outside the exclusion appears.
    """
    index, _, vectors = tiny_annoy_db
    # Rows 0 and 1 (animal A) are excluded and are the 2 nearest to vector 0.
    idx, dist, k_used = find_valid_knn(index, vectors[0], {0, 1}, k_for_knn=2)
    assert idx == 2  # nearest row of animal B
    assert dist == pytest.approx(np.hypot(10, 10))
    assert k_used == 4  # first search k=2, second k=4


def test_find_valid_knn_all_rows_excluded_returns_none(tiny_annoy_db):
    index, _, vectors = tiny_annoy_db
    idx, dist, k_used = find_valid_knn(index, vectors[0], {0, 1, 2, 3}, k_for_knn=1)
    assert (idx, dist) == (None, None)
    assert k_used == 4  # searched the whole index


@pytest.mark.parametrize("k", [0, -1, 1.5])
def test_find_valid_knn_rejects_bad_k(tiny_annoy_db, k):
    index, _, vectors = tiny_annoy_db
    with pytest.raises(ValueError):
        find_valid_knn(index, vectors[0], set(), k_for_knn=k)


@pytest.mark.parametrize("scenario", ["closed", "open"])
def test_similarity_w_idx_filtering_never_returns_excluded_rows(tiny_db, scenario):
    index, idx_map, vectors = tiny_db
    # Open-set case: query animal A, all rows of A excluded, k=1 -> every match
    # must be animal B (a search that stops at the excluded animal returns A
    # for vectors 0 and 1).
    df = similarity_w_idx_filtering(
        index,
        idx_map,
        q_animal_id="A",
        q_desc_vecs=vectors[:2],
        q_img_id="q.jpg",
        idx_to_filter=[0, 1],  # a list, as positions_of returns
        k_for_knn=1,
        scenario=scenario,
    )
    assert list(df["q_vec_idx"]) == [0, 1]
    assert set(df["n1_animal_id"]) == {"B"}
    assert not df["n1_is_correct"].any()


def test_similarity_w_idx_filtering_drops_vectors_without_valid_rows(tiny_db):
    index, idx_map, vectors = tiny_db
    # Every row excluded: no vector has a valid neighbour -> empty result.
    df = similarity_w_idx_filtering(
        index,
        idx_map,
        q_animal_id="A",
        q_desc_vecs=vectors[:2],
        q_img_id="q.jpg",
        idx_to_filter={0, 1, 2, 3},
        k_for_knn=1,
        scenario="open",
    )
    assert df.empty


def test_similarity_w_idx_filtering_rejects_unknown_scenario(tiny_db):
    index, idx_map, vectors = tiny_db
    with pytest.raises(ValueError):
        similarity_w_idx_filtering(
            index,
            idx_map,
            q_animal_id="A",
            q_desc_vecs=vectors[:1],
            q_img_id="q.jpg",
            idx_to_filter=set(),
            k_for_knn=1,
            scenario="opne",
        )


# =============================================================================
# find_database_copy - is the query an exact copy of a database image?
# =============================================================================


def test_find_database_copy_all_zero_distances_is_a_copy(tiny_db):
    # The query vectors ARE the vectors of a1.jpg and a2.jpg -> every distance 0.
    # a1 (row 0) is queried twice, so it has the most matches and comes first.
    index, idx_map, vectors = tiny_db
    df = _search(vectors[[0, 0, 1]], idx_map, index)

    assert find_database_copy(df) == [("a1.jpg", "A"), ("a2.jpg", "A")]


def test_find_database_copy_one_nonzero_distance_is_not_a_copy(tiny_db):
    # Two identical descriptors and one new one: a similar image, not a copy.
    index, idx_map, vectors = tiny_db
    query = np.vstack([vectors[:2], [[0, 5, 0, 0]]]).astype(np.float32)
    df = _search(query, idx_map, index)

    assert (df["n1_distance"] == 0).sum() == 2
    assert find_database_copy(df) == []


def test_find_database_copy_empty_result_is_not_a_copy():
    df = pd.DataFrame(columns=["n1_distance", "n1_img_id", "n1_animal_id"])
    assert find_database_copy(df) == []


def test_find_database_copy_after_excluding_the_image_itself(tiny_db):
    # FalseTagFinder / database analysis: the query's own rows are excluded, so
    # a copy is only found if ANOTHER database row holds the same vectors.
    index, idx_map, vectors = tiny_db
    df = similarity_w_idx_filtering(
        index,
        idx_map,
        q_animal_id="A",
        q_desc_vecs=vectors[:1],
        q_img_id="a1.jpg",
        idx_to_filter={0},
        k_for_knn=2,
        scenario="closed",
    )
    assert find_database_copy(df) == []


def test_format_database_copies():
    assert format_database_copies([("a.jpg", "z1"), ("b.jpg", "z2")]) == (
        "a.jpg (ID z1); b.jpg (ID z2)"
    )


def test_check_database_copy_warns_and_lists_the_copy(tiny_db, caplog):
    index, idx_map, vectors = tiny_db
    df = _search(vectors[:1], idx_map, index)
    copied = []

    with caplog.at_level("WARNING"):
        copy = check_database_copy(df, "q.jpg", "A", copied, stage="Query")

    assert copy == "a1.jpg (ID A)"
    assert copied == ["q.jpg (ID A) = a1.jpg (ID A)"]
    assert "Query: skipping q.jpg (ID A): identical to database image a1.jpg" in (
        caplog.text
    )
    assert "labelled differently" not in caplog.text


def test_check_database_copy_reports_a_different_label(tiny_db, caplog):
    # The same image labelled B in the query and A in the database
    index, idx_map, vectors = tiny_db
    df = _search(vectors[:1], idx_map, index)

    with caplog.at_level("WARNING"):
        check_database_copy(df, "q.jpg", "B", [], stage="FalseTagFinder")

    assert "labelled differently: one of the labels is wrong" in caplog.text


@pytest.mark.parametrize("label", ["unknown", ""])
def test_check_database_copy_unlabelled_image_has_no_label_conflict(
    tiny_db, caplog, label
):
    # An unlabelled query has no label that could be wrong
    index, idx_map, vectors = tiny_db
    df = _search(vectors[:1], idx_map, index)

    with caplog.at_level("WARNING"):
        assert check_database_copy(df, "q.jpg", label, [], stage="Query")

    assert "labelled differently" not in caplog.text


def test_check_database_copy_not_a_copy_returns_none(tiny_db, caplog):
    index, idx_map, _ = tiny_db
    query = np.array([[0, 5, 0, 0]], dtype=np.float32)
    df = _search(query, idx_map, index)
    copied = []

    with caplog.at_level("WARNING"):
        assert check_database_copy(df, "q.jpg", "A", copied, stage="Query") is None

    assert copied == []
    assert caplog.text == ""
