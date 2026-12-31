"""
Unit tests for ``rapid.modules.search_index.build_index`` with annoy.

Synthetic vectors only (no images), so these run in milliseconds. The real
database build on images is covered in tests/integration/test_database.py.
"""

import numpy as np
import pytest

from rapid.modules.search_index import build_index, new_index

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("needs_annoy")]

DIM = 128
# Enough items that the trees really split (Annoy keeps small sets in one leaf,
# and then every seed gives the same index).
N_ITEMS = 5000


def _index_bytes(tmp_path, seed, name):
    """Build an index over fixed random vectors and return the saved file."""
    vectors = np.random.default_rng(0).random((N_ITEMS, DIM), dtype=np.float32)
    index = new_index("annoy", DIM, "euclidean")
    for i, vec in enumerate(vectors):
        index.add_item(i, vec)
    build_index(index, seed)
    path = tmp_path / name
    index.save(str(path))
    return path.read_bytes()


def test_same_seed_gives_identical_index(tmp_path):
    # Byte-identical files: same trees, so every query gives the same neighbours.
    assert _index_bytes(tmp_path, 42, "a.ann") == _index_bytes(tmp_path, 42, "b.ann")


def test_different_seed_gives_different_index(tmp_path):
    # Shows the seed is really used (otherwise the test above proves nothing).
    assert _index_bytes(tmp_path, 42, "a.ann") != _index_bytes(tmp_path, 43, "b.ann")
