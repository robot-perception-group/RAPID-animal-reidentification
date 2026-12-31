"""
Unit tests for ``rapid.modules.search_index``: the exact search, and which search
a run uses when annoy cannot be loaded.
"""

import ctypes
import logging
import os

import numpy as np
import pytest

from rapid.modules import search_index
from rapid.modules.run_report import search_warning
from rapid.modules.search_index import (
    ExactIndex,
    index_from_vectors,
    index_vectors,
    log_search,
    new_index,
    resolve_search,
    search_facts,
    search_of,
)

pytestmark = pytest.mark.unit

DIM = 128


def _descriptors(n, seed=0):
    """Whole numbers from 0 to 255, as SIFT gives them."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (n, DIM)).astype(np.float32)


def _by_hand(queries, vectors, excluded=()):
    """The nearest rows from the plain distance table, in float64."""
    difference = queries[:, None, :].astype(float) - vectors[None].astype(float)
    distances = np.sqrt((difference**2).sum(axis=2))
    distances[:, list(excluded)] = np.inf
    rows = distances.argmin(axis=1)
    return rows, distances[np.arange(len(queries)), rows]


# =============================================================================
# ExactIndex.nearest
# =============================================================================


@pytest.mark.parametrize("chunk", [7, 100, 300, 65536])
@pytest.mark.parametrize("excluded", [(), range(40, 260)])
def test_nearest_is_the_true_nearest_row(monkeypatch, chunk, excluded):
    # Whatever the chunk size, also when whole chunks are excluded
    monkeypatch.setattr(search_index, "CHUNK_ROWS", chunk)
    vectors, queries = _descriptors(300), _descriptors(20, seed=1)

    rows, distances = ExactIndex.from_vectors(vectors, "euclidean").nearest(
        queries, excluded
    )

    expected_rows, expected_distances = _by_hand(queries, vectors, excluded)
    np.testing.assert_array_equal(rows, expected_rows)
    np.testing.assert_allclose(distances, expected_distances, rtol=1e-6)


def test_an_identical_vector_is_at_distance_zero():
    # The check for copies of database images needs exactly 0, also for vectors
    # that are not whole numbers
    for vectors in (
        _descriptors(50),
        np.random.default_rng(0).random((50, DIM), np.float32) * 1000,
    ):
        rows, distances = ExactIndex.from_vectors(vectors, "euclidean").nearest(vectors)
        np.testing.assert_array_equal(rows, np.arange(50))
        assert (distances == 0).all()


def test_the_first_of_several_equal_rows_is_taken(monkeypatch):
    monkeypatch.setattr(search_index, "CHUNK_ROWS", 2)
    vectors = np.repeat(_descriptors(1), 5, axis=0)
    index = ExactIndex.from_vectors(vectors, "euclidean")
    assert index.nearest(vectors[:1])[0] == [0]
    assert index.nearest(vectors[:1], exclude_rows={0, 1, 2})[0] == [3]


def test_every_row_excluded_gives_no_distance():
    vectors = _descriptors(3)
    _, distances = ExactIndex.from_vectors(vectors, "euclidean").nearest(
        vectors, range(3)
    )
    assert np.isinf(distances).all()


def test_exact_index_built_row_by_row_equals_the_one_from_a_table():
    vectors = _descriptors(10)
    index = ExactIndex(DIM, "euclidean")
    for row, vector in enumerate(vectors):
        index.add_item(row, vector)
    index.build(10)
    assert index.get_n_items() == 10
    assert index.get_item_vector(3) == vectors[3].tolist()
    np.testing.assert_array_equal(index.vectors, vectors)
    with pytest.raises(ValueError, match="Expected row 0"):
        index.add_item(5, vectors[0])


def test_exact_index_refuses_another_metric():
    with pytest.raises(ValueError, match="euclidean"):
        ExactIndex(DIM, "angular")


def test_index_and_vectors_there_and_back(search):
    vectors = _descriptors(200)
    index = index_from_vectors(vectors, search, "euclidean", seed=42)
    assert search_of(index) == search
    np.testing.assert_array_equal(index_vectors(index, DIM), vectors)


# =============================================================================
# Which search a run uses
# =============================================================================


def test_auto_takes_annoy_when_it_loads(needs_annoy, caplog):
    assert resolve_search("auto") == resolve_search(None) == "annoy"
    with caplog.at_level(logging.INFO):
        log_search(search_facts("auto"))
    assert [r.levelname for r in caplog.records] == ["INFO"]
    assert search_warning(search_facts("auto")) is None


def test_auto_falls_back_with_one_warning(blocked_annoy, caplog):
    facts = search_facts("auto")
    assert facts == {
        "setting": "auto",
        "used": "exact",
        "annoy_error": blocked_annoy,
        "annoy_blocked": True,
    }
    assert search_of(new_index("auto", DIM, "euclidean")) == "exact"

    with caplog.at_level(logging.INFO):
        log_search(facts)

    (record,) = caplog.records
    assert record.levelname == "WARNING"
    assert record.message == (
        "RAPID's default search (annoy) cannot be used because Windows blocked it. "
        "The exact search is used instead: results may differ slightly, and large "
        "databases take longer."
    )


def test_the_technical_error_goes_to_the_log_file_only(blocked_annoy, caplog):
    with caplog.at_level(logging.DEBUG):
        log_search(search_facts("auto"))
    _, record = caplog.records
    assert record.levelname == "DEBUG" and blocked_annoy in record.message


def test_exact_by_the_config_does_not_warn(blocked_annoy, caplog):
    with caplog.at_level(logging.DEBUG):
        log_search(search_facts("exact"))
    assert [(r.levelname, r.message) for r in caplog.records] == [
        ("INFO", "Search: exact")
    ]


@pytest.mark.skipif(os.name != "nt", reason="Windows' own error texts")
def test_a_block_is_recognised_by_the_text_of_windows():
    # In the language of the system, as in the import error
    text = ctypes.FormatError(4551)
    blocked = ImportError(f"DLL load failed while importing annoylib: {text}")
    assert search_index._blocked_by_windows(blocked)
    assert not search_index._blocked_by_windows(ImportError("No module named 'annoy'"))


def test_annoy_by_the_config_stops_without_annoy(blocked_annoy):
    with pytest.raises(
        RuntimeError, match='Windows blocked it. Set "search" to "auto"'
    ):
        resolve_search("annoy")


@pytest.mark.parametrize("value", ["Annoy", "", True, 1])
def test_unknown_search_is_refused(value):
    with pytest.raises(ValueError, match="search must be one of"):
        resolve_search(value)
