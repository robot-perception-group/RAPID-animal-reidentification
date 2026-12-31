"""
records.py - a finished run folder as review records.

The review is a post-processing tool: it only reads a run folder (written by
the GUI, the command line or an edge device) and never runs the engine.
``load_run`` is the only input of the review screen.

- ``predictions.csv`` gives one ReviewRecord per query, in the file's order.
  The values are the file's own: every ID and path stays text exactly as it
  was written (an ID like "007" does not become 7); only the weights and the
  confidence become numbers.
- ``run.json`` gives the program that wrote the folder and the two image
  folders. Its folders are absolute paths on the computer of the run, so a
  review on another computer passes its own.
- ``matches.npz`` gives every record its keypoint matches. A run can be
  written without it (save_matches: false): the records then have no matches.
- The database bundle named in ``run.json`` gives the IDs of the database, if
  it is on this computer: the name of a new individual is checked
  against them. It also gives every database image of every ID, so the screen
  can show the images of a candidate that got no votes.
  A run folder from another computer has neither.
- ``run.json`` also says whether the queries' labels came from a label table
  (``q_labels``) or from the filenames: the review trusts a filename label
  only if it is an ID of the database.
- A run of "Search again" names in ``run.json`` the IDs every query
  was searched without (``excluded_ids``); a search again from it leaves
  them out too.
- The bundle of a FalseTagFinder run can have the images whose label a
  reviewer confirmed in an earlier round (``confirmed.csv``): their
  mismatch is not shown again while the prediction stays the same.

The image paths in the records stay relative (queries: to the query folder,
database images: to the database image folder), as in the file.
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from rapid.modules.labels import IDENTITY, PATH, is_labelled
from rapid.modules.matches_file import MATCHES_FILE, read_matches
from rapid.modules.run_report import RUN_FILE
from rapid.modules.utils import (
    IMAGE_SEPARATOR,
    PREDICTIONS_FILE,
    QUERY_COLUMNS,
    STATUS_IDENTIFIED,
)

# The label table of a database bundle (bundle.LABELS_FILE, which is not
# imported: the review needs nothing else of the database code)
BUNDLE_LABELS_FILE = "labels.csv"
# The confirmed labels of a database bundle (corrections.CONFIRMED_FILE)
BUNDLE_CONFIRMED_FILE = "confirmed.csv"


@dataclass(frozen=True)
class Candidate:
    """One candidate individual of a query."""

    id: str
    weight: float  # its share of the votes, not a confidence
    # Its database images that got votes from the query, most votes first;
    # relative to the database image folder
    images: tuple[str, ...]


@dataclass(frozen=True)
class ReviewRecord:
    """One query of a run: one row of predictions.csv."""

    query_image: str  # the query's image_id
    query_path: str  # relative to the query folder
    status: str  # a STATUS_* value of rapid.modules.utils
    # The query's label as the run saw it; "unknown" or empty if it has none.
    # In a FalseTagFinder run this is the current label under review.
    query_id: str
    # Confidence of the prediction. NaN when the run could not compute one
    # (review it always) and for a query that was not identified.
    confidence: float
    # Best first; the first one is the prediction. Empty unless identified.
    candidates: tuple[Candidate, ...]
    copy_of: str  # the copied database image (status skipped_in_database)
    # The query's keypoint matches: its rows of the matches file, in the order
    # of its keypoints, with the columns of matches_file.read_matches. Without
    # rows for a query that has none in the file (unreadable, too few
    # keypoints); a database copy has its matches. None when the run has no
    # matches file. Not compared: a table has no single True / False.
    matches: pd.DataFrame | None = field(default=None, compare=False, repr=False)

    @property
    def predicted_id(self) -> str:
        """The ID of the first candidate, or "" for a query without one."""
        return self.candidates[0].id if self.candidates else ""

    @property
    def needs_decision(self) -> bool:
        """False for skipped queries and database copies: they are listed
        with their status only."""
        return self.status == STATUS_IDENTIFIED


@dataclass(frozen=True)
class ReviewRun:
    """A run folder, loaded for the review."""

    run_dir: Path
    program: str  # e.g. "RAPID"
    query_folder: Path
    db_folder: Path  # the database image folder
    has_matches: bool  # False: the run wrote no matches file
    records: tuple[ReviewRecord, ...]
    # Every ID of the database of the run, from its bundle; None if the
    # bundle is not on this computer (only the candidates are known then)
    database_ids: frozenset[str] | None = None
    # Every database image of every ID of the database, from its bundle, by
    # ID; relative to the database image folder, sorted. None if the bundle
    # is not on this computer or its table has no path column.
    id_images: dict[str, tuple[str, ...]] | None = field(
        default=None, compare=False, repr=False
    )
    # The queries' labels came from a label table (q_labels of the run), not
    # from the filenames
    query_labels_from_table: bool = False
    # The IDs every query was searched without, by query (a run of "Search
    # again"); empty for another run
    excluded: dict[str, tuple[str, ...]] = field(
        default_factory=dict, compare=False, repr=False
    )
    # The database images whose label a reviewer confirmed in an earlier
    # FalseTagFinder round: {image_id: (label, prediction then)}; empty
    # without the bundle or the file
    confirmed: dict[str, tuple[str, str]] = field(
        default_factory=dict, compare=False, repr=False
    )
    # The database bundle of the run, as run.json names it; None if it does
    # not name one
    bundle_folder: Path | None = None


def _number(cell: str) -> float:
    """A number cell of predictions.csv; an empty cell is NaN."""
    return float(cell) if cell else math.nan


def _candidates(row: dict, nr_candidates: int) -> tuple[Candidate, ...]:
    """The candidates of one row, best first. The first one has no candidate
    column of its own: it is the prediction."""
    candidates = []
    for i in range(1, nr_candidates + 1):
        animal_id = row["predicted_id"] if i == 1 else row[f"candidate{i}"]
        if not row[f"weight{i}"]:
            break  # this query has fewer candidates than the file has columns
        images = row[f"images{i}"]
        candidates.append(
            Candidate(
                id=animal_id,
                weight=float(row[f"weight{i}"]),
                images=tuple(images.split(IMAGE_SEPARATOR)) if images else (),
            )
        )
    return tuple(candidates)


def _matches_per_query(run_dir: Path, query_images: list[str]) -> dict | None:
    """{query_image: its rows of the matches file} for every given query, or
    None if the run folder has no matches file."""
    if not (run_dir / MATCHES_FILE).is_file():
        return None
    table = read_matches(run_dir)
    # sort=False: the queries stay in the file's order, and so do the rows of
    # each query (the order of its keypoints)
    per_query = {
        query_image: rows.reset_index(drop=True)
        for query_image, rows in table.groupby("query_image", sort=False)
    }
    unknown = per_query.keys() - set(query_images)
    if unknown:
        raise ValueError(
            f"{run_dir / MATCHES_FILE} has matches of {len(unknown)} queries "
            f"that are not in {PREDICTIONS_FILE} (e.g. {sorted(unknown)[0]}): "
            "the two files are not from the same run"
        )
    no_rows = table.iloc[:0]
    return {q: per_query.get(q, no_rows) for q in query_images}


def _read_predictions(path: Path, run_dir: Path) -> tuple[ReviewRecord, ...]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, restval="")
        columns = reader.fieldnames or []
        missing = [c for c in (*QUERY_COLUMNS, "copy_of") if c not in columns]
        if missing:
            raise ValueError(f"{path} has no column {', '.join(missing)}")
        # The number of candidates is the file's own (RAPID writes 5 today)
        nr_candidates = sum(re.fullmatch(r"weight\d+", c) is not None for c in columns)
        rows = list(reader)
    matches = _matches_per_query(run_dir, [row["query_image"] for row in rows])
    return tuple(
        ReviewRecord(
            query_image=row["query_image"],
            query_path=row["query_path"],
            status=row["status"],
            query_id=row["query_id"],
            confidence=_number(row["confidence"]),
            candidates=_candidates(row, nr_candidates),
            copy_of=row["copy_of"],
            matches=None if matches is None else matches[row["query_image"]],
        )
        for row in rows
    )


def _bundle_labels(
    bundle_folder,
) -> tuple[frozenset[str] | None, dict[str, tuple[str, ...]] | None]:
    """The IDs in the label table of a database bundle, and the image paths
    of every ID, sorted. (None, None) if there is no bundle folder given, or
    its table is not there, cannot be read or has no identity column; the
    paths are None for a table without a path column."""
    if not bundle_folder:
        return None, None
    try:
        with open(
            Path(bundle_folder) / BUNDLE_LABELS_FILE, newline="", encoding="utf-8"
        ) as f:
            reader = csv.DictReader(f)
            columns = reader.fieldnames or []
            if IDENTITY not in columns:
                return None, None
            rows = [row for row in reader if is_labelled(row[IDENTITY])]
    except (OSError, UnicodeDecodeError, csv.Error):
        return None, None
    ids = frozenset(row[IDENTITY] for row in rows)
    if PATH not in columns:
        return ids, None
    images: dict[str, list[str]] = {}
    for row in rows:
        if row[PATH]:
            images.setdefault(row[IDENTITY], []).append(row[PATH])
    return ids, {animal_id: tuple(sorted(paths)) for animal_id, paths in images.items()}


def _bundle_confirmed(bundle_folder) -> dict[str, tuple[str, str]]:
    """The confirmed labels of a database bundle: {image_id: (identity,
    predicted_id)}; empty if there is no bundle folder or no such file."""
    if not bundle_folder:
        return {}
    path = Path(bundle_folder) / BUNDLE_CONFIRMED_FILE
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return {
                row["image_id"]: (row["identity"], row["predicted_id"])
                for row in csv.DictReader(f)
            }
    except (OSError, UnicodeDecodeError, csv.Error, KeyError):
        return {}


def load_run(run_dir, query_folder=None, db_folder=None) -> ReviewRun:
    """
    Load a finished run folder for the review.

    Args:
    - run_dir: the run folder (with predictions.csv and run.json; matches.npz
      is optional)
    - query_folder, db_folder: where the query images and the database images
      are on this computer. Default: the folders of the run, from run.json.
      The images themselves are not looked for here.

    The IDs of the database and the images of every ID are read from the
    bundle ``run.json`` names, if it is on this computer
    (``ReviewRun.database_ids``, ``ReviewRun.id_images``).

    Raises FileNotFoundError if predictions.csv or run.json is missing, and
    ValueError if predictions.csv lacks a column the records need, if the
    matches file has another format version, or if it has queries that are not
    in predictions.csv.
    """
    run_dir = Path(run_dir)
    facts = json.loads((run_dir / RUN_FILE).read_text(encoding="utf-8"))
    records = _read_predictions(run_dir / PREDICTIONS_FILE, run_dir)
    paths = facts["paths"]
    database_ids, id_images = _bundle_labels(paths.get("database_bundle"))
    return ReviewRun(
        run_dir=run_dir,
        program=facts["program"],
        query_folder=Path(query_folder or paths["query_folder"]),
        db_folder=Path(db_folder or paths["database_images"]),
        has_matches=(run_dir / MATCHES_FILE).is_file(),
        records=records,
        database_ids=database_ids,
        id_images=id_images,
        query_labels_from_table=bool(facts.get("config", {}).get("q_labels")),
        excluded={
            query: tuple(ids) for query, ids in facts.get("excluded_ids", {}).items()
        },
        confirmed=_bundle_confirmed(paths.get("database_bundle")),
        bundle_folder=(
            Path(paths["database_bundle"]) if paths.get("database_bundle") else None
        ),
    )
