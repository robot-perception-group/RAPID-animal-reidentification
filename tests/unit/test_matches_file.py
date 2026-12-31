"""
Unit tests for ``rapid.modules.matches_file`` (the matches file).

A hand-made index map (2 database images, 3 rows each) and hand-made matches
stand in for a real run, so every test runs in milliseconds.
"""

import cv2
import numpy as np
import pandas as pd
import pytest

from rapid.modules.index_map import IndexMap
from rapid.modules.inference import match_weights
from rapid.modules.matches_file import (
    MATCHES_FILE,
    MATCHES_FORMAT_VERSION,
    MatchesWriter,
    read_matches,
)
from rapid.version import rapid_version

pytestmark = pytest.mark.unit

IDX_MAP = IndexMap(
    [0] * 3 + [1] * 3,
    ["a.jpg", "b.jpg"],
    # "007" must stay text, not become the number 7
    ["007", "z10"],
    np.arange(6 * 4, dtype=np.float32).reshape(6, 4),
    np.zeros(6, dtype=np.float32),
)
DB_PATH_OF = {"a.jpg": "a.jpg", "b.jpg": "sub/b.jpg"}


def _kps(n, offset=0.0):
    """n keypoints; keypoint i is at (offset + i, offset + i + 0.5)."""
    return tuple(
        cv2.KeyPoint(x=offset + i, y=offset + i + 0.5, size=2.0 + i, angle=10.0 * i)
        for i in range(n)
    )


def _matches(q_vec_idx, n1_idx, n1_distance):
    """Matches as identify() returns them (only the columns the writer uses)."""
    return pd.DataFrame(
        {"q_vec_idx": q_vec_idx, "n1_idx": n1_idx, "n1_distance": n1_distance}
    )


def _written(tmp_path):
    """A run folder with the matches of two queries: q1 matches both database
    images, q2 only b.jpg; keypoint 1 of q2 has no match."""
    writer = MatchesWriter()
    writer.add("q1.jpg", "q1.jpg", _kps(3), _matches([0, 1, 2], [4, 0, 5], [0.0, 2, 4]))
    writer.add(
        "q2.jpg", "night/q2.jpg", _kps(3, offset=100), _matches([0, 2], [3, 3], [8, 5])
    )
    writer.write(tmp_path, IDX_MAP, DB_PATH_OF)
    return tmp_path


def test_write_returns_the_path_of_the_file_in_the_run_folder(tmp_path):
    path = MatchesWriter().write(tmp_path, IDX_MAP, DB_PATH_OF)
    assert path == tmp_path / MATCHES_FILE
    assert path.is_file()


def test_one_row_per_match_in_the_order_they_were_added(tmp_path):
    table = read_matches(_written(tmp_path))
    assert table["query_image"].tolist() == ["q1.jpg"] * 3 + ["q2.jpg"] * 2
    assert table["query_path"].tolist() == ["q1.jpg"] * 3 + ["night/q2.jpg"] * 2
    assert table["db_row"].tolist() == [4, 0, 5, 3, 3]
    assert table["distance"].tolist() == [0.0, 2.0, 4.0, 8.0, 5.0]


def test_database_side_comes_from_the_index_map(tmp_path):
    table = read_matches(_written(tmp_path))
    assert table["db_image"].tolist() == ["b.jpg", "a.jpg", "b.jpg", "b.jpg", "b.jpg"]
    assert table["db_path"].tolist() == ["sub/b.jpg", "a.jpg"] + ["sub/b.jpg"] * 3
    assert table["db_id"].tolist() == ["z10", "007", "z10", "z10", "z10"]
    db_keypoints = table[["db_x", "db_y", "db_size", "db_angle"]].to_numpy()
    assert np.array_equal(db_keypoints, IDX_MAP.keypoints[[4, 0, 5, 3, 3]])


def test_query_keypoints_are_those_of_the_matched_keypoints(tmp_path):
    table = read_matches(_written(tmp_path))
    # q2: keypoints 0 and 2 have a match, keypoint 1 has none
    q2 = table[table["query_image"] == "q2.jpg"]
    assert q2["query_x"].tolist() == [100.0, 102.0]
    assert q2["query_y"].tolist() == [100.5, 102.5]
    assert q2["query_size"].tolist() == [2.0, 4.0]
    assert q2["query_angle"].tolist() == [0.0, 20.0]


def test_weights_are_the_vote_weights_of_the_run(tmp_path):
    table = read_matches(_written(tmp_path))
    # Distance 0 is floored, as in the vote
    expected = match_weights([0.0, 2.0, 4.0, 8.0, 5.0])
    assert np.array_equal(table["weight"].to_numpy(), expected)


def test_names_are_stored_once_not_per_match(tmp_path):
    with np.load(_written(tmp_path) / MATCHES_FILE) as data:
        assert data["query_image"].tolist() == ["q1.jpg", "q2.jpg"]
        assert data["db_image"].tolist() == ["a.jpg", "b.jpg"]
        assert data["db_id"].tolist() == ["007", "z10"]
        assert data["match_query"].tolist() == [0, 0, 0, 1, 1]
        assert data["match_db_image"].tolist() == [1, 0, 1, 1, 1]
        assert int(data["format_version"]) == MATCHES_FORMAT_VERSION


def test_file_names_the_rapid_version_that_wrote_it(tmp_path):
    with np.load(_written(tmp_path) / MATCHES_FILE) as data:
        assert str(data["rapid_version"]) == rapid_version()


def test_file_is_read_without_pickle(tmp_path):
    # np.load refuses pickled arrays by default; every array must load
    with np.load(_written(tmp_path) / MATCHES_FILE, allow_pickle=False) as data:
        for name in data.files:
            assert data[name].dtype != object


def test_query_without_matches_adds_nothing(tmp_path):
    writer = MatchesWriter()
    writer.add("q1.jpg", "q1.jpg", _kps(3), _matches([], [], []))
    writer.add("q2.jpg", "q2.jpg", _kps(1), _matches([0], [2], [3.0]))
    writer.write(tmp_path, IDX_MAP, DB_PATH_OF)
    assert read_matches(tmp_path)["query_image"].tolist() == ["q2.jpg"]


def test_run_without_matches_writes_an_empty_table(tmp_path):
    MatchesWriter().write(tmp_path, IDX_MAP, DB_PATH_OF)
    table = read_matches(tmp_path)
    assert table.empty
    assert "weight" in table.columns


def test_read_stops_on_another_format_version(tmp_path):
    path = _written(tmp_path) / MATCHES_FILE
    with np.load(path) as data:
        arrays = {name: data[name] for name in data.files}
    arrays["format_version"] = np.array(MATCHES_FORMAT_VERSION + 1)
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="format version"):
        read_matches(tmp_path)


def test_read_without_a_matches_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_matches(tmp_path)
