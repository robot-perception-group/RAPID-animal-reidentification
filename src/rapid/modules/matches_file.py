"""
matches_file.py

The matches file of a run folder: every keypoint match a run used,
so the review shows exactly the runtime values and needs no SIFT, no Annoy
index and no database bundle.

``matches.npz`` holds one row per match (a query keypoint and its nearest
database keypoint). Image names and IDs are stored once, as tables; a match
row points into them with an integer:

- format_version
- rapid_version               the RAPID version that wrote the file (not read;
                              files from before 3.0.0 have none)
- query_image, query_path     one entry per query with matches: its image_id
                              and its path relative to the query folder (as in
                              predictions.csv)
- db_image, db_path, db_id    one entry per matched database image: its
                              image_id, its path relative to the database
                              folder and its individual
- match_query, match_db_image per match: position in the two tables above
- query_keypoint, db_keypoint per match: x, y, size, angle in
                              preprocessed-image coordinates (n x 4 float32)
- db_row                      per match: the database row (Annoy item)
- distance, weight            per match: the descriptor distance and the vote
                              weight (inference.match_weights)

The matches of a query are in the order of its keypoints. No pickle: reading
a file from someone else cannot run code.

- MatchesWriter: collects the matches during a run and writes the file once,
  at the end
- read_matches(run_dir): the file as one table
"""

from pathlib import Path

import numpy as np
import pandas as pd

from rapid.modules.index_map import IndexMap
from rapid.modules.inference import match_weights
from rapid.version import rapid_version

MATCHES_FILE = "matches.npz"

# Raised whenever the arrays or their meaning change; a file of another
# version is never read in a different way silently.
MATCHES_FORMAT_VERSION = 1

KEYPOINT_FIELDS = ("x", "y", "size", "angle")


class MatchesWriter:
    """Collects the matches of a run and writes ``matches.npz``.

    The matches are held in memory until ``write``: 24 bytes per match (the
    query keypoint, the database row and the distance). Everything else is
    looked up in the index map when the file is written. A run with very many
    queries (e.g. a video stream) should not collect them.
    """

    def __init__(self):
        self._query_images = []
        self._query_paths = []
        self._keypoints = []  # per query: m x 4 float32
        self._db_rows = []  # per query: m int32
        self._distances = []  # per query: m float32

    def add(self, query_image, query_path, kps, matches: pd.DataFrame) -> None:
        """
        Remember the matches of one query. A query without matches adds nothing.

        Args:
        - query_image, query_path: the query's image_id and its path relative
          to the query folder
        - kps: the query's SIFT keypoints (Features.kps)
        - matches: Identification.matches (needs 'q_vec_idx', 'n1_idx' and
          'n1_distance')
        """
        if matches.empty:
            return
        keypoints = np.array(
            [
                (kps[i].pt[0], kps[i].pt[1], kps[i].size, kps[i].angle)
                for i in matches["q_vec_idx"].tolist()
            ],
            dtype=np.float32,
        )
        self._query_images.append(str(query_image))
        self._query_paths.append(str(query_path))
        self._keypoints.append(keypoints)
        self._db_rows.append(matches["n1_idx"].to_numpy(dtype=np.int32))
        # float32 loses nothing: Annoy computes its distances in float32
        self._distances.append(matches["n1_distance"].to_numpy(dtype=np.float32))

    def write(self, run_dir, idx_map: IndexMap, db_path_of: dict) -> Path:
        """
        Write ``<run_dir>/matches.npz`` and return its path.

        Args:
        - idx_map: the index map of the database the queries were matched to
          (index_map.IndexMap)
        - db_path_of: {image_id: path relative to the database folder} of the
          database images
        """
        lengths = [len(rows) for rows in self._db_rows]
        if lengths:
            query_keypoint = np.concatenate(self._keypoints)
            db_row = np.concatenate(self._db_rows)
            distance = np.concatenate(self._distances)
        else:
            query_keypoint = np.empty((0, 4), dtype=np.float32)
            db_row = np.empty(0, dtype=np.int32)
            distance = np.empty(0, dtype=np.float32)
        match_query = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)

        # The matched database images, each named once. Going through the
        # distinct rows first keeps the text comparisons few.
        rows, row_of_match = np.unique(db_row, return_inverse=True)
        db_image, first, image_of_row = np.unique(
            idx_map.image_ids_of(rows),
            return_index=True,
            return_inverse=True,
        )
        db_id = idx_map.identities_of(rows)[first]
        db_path = np.array([db_path_of[img_id] for img_id in db_image], dtype=str)

        path = Path(run_dir) / MATCHES_FILE
        np.savez(
            path,
            format_version=MATCHES_FORMAT_VERSION,
            rapid_version=np.array(rapid_version()),
            query_image=np.array(self._query_images, dtype=str),
            query_path=np.array(self._query_paths, dtype=str),
            db_image=db_image,
            db_path=db_path,
            db_id=db_id,
            match_query=match_query,
            match_db_image=image_of_row[row_of_match].astype(np.int32),
            query_keypoint=query_keypoint,
            db_keypoint=np.asarray(idx_map.keypoints, dtype=np.float32)[db_row],
            db_row=db_row,
            distance=distance,
            weight=match_weights(distance),
        )
        return path


def read_matches(run_dir) -> pd.DataFrame:
    """
    The matches file of a run folder as one table, one row per match:
    query_image, query_path, query_x, query_y, query_size, query_angle,
    db_image, db_path, db_id, db_row, db_x, db_y, db_size, db_angle, distance
    and weight.

    Raises FileNotFoundError if the run wrote no matches file, and ValueError
    if the file has another format version.
    """
    path = Path(run_dir) / MATCHES_FILE
    with np.load(path) as data:
        version = int(data["format_version"])
        if version != MATCHES_FORMAT_VERSION:
            raise ValueError(
                f"{path} has matches format version {version}, this RAPID reads "
                f"version {MATCHES_FORMAT_VERSION}"
            )
        match_query = data["match_query"]
        match_db_image = data["match_db_image"]
        columns = {
            "query_image": data["query_image"][match_query],
            "query_path": data["query_path"][match_query],
        }
        for i, name in enumerate(KEYPOINT_FIELDS):
            columns[f"query_{name}"] = data["query_keypoint"][:, i]
        columns["db_image"] = data["db_image"][match_db_image]
        columns["db_path"] = data["db_path"][match_db_image]
        columns["db_id"] = data["db_id"][match_db_image]
        columns["db_row"] = data["db_row"]
        for i, name in enumerate(KEYPOINT_FIELDS):
            columns[f"db_{name}"] = data["db_keypoint"][:, i]
        columns["distance"] = data["distance"]
        columns["weight"] = data["weight"]
    return pd.DataFrame(columns)
