"""
decisions.py - the decisions log of a review and its label export.

Every action of the reviewer is appended as one row to ``decisions.csv`` in
the run folder, so a review can be stopped and resumed. It is the only file
the review writes there; the run's own files are never changed.

- ``record_decision`` checks an action against the run and appends its row.
  The file is closed after every row, so a crash loses nothing.
- ``read_decisions`` gives the current decision of every reviewed query: the
  last row of a query counts. A decision is changed by a new action, and the
  file keeps the earlier ones. A query whose last row is "clear" has no
  decision.
- ``export_labels`` writes the decided queries as a label table,
  the input of the next database build.

Three decisions, and one action that takes a decision back:

- accept: the query shows one of its candidates; ``chosen_id`` is its ID. In
  a FalseTagFinder run this relabels the database image to that candidate.
- new: the query shows an individual that is not in the database;
  ``chosen_id`` is the name the reviewer gave it. Two queries of the same new
  individual get the same name.
- unsure: no label; ``chosen_id`` is empty
- clear: the query is back to "not reviewed", as the reviewer undid its only
  decision; ``chosen_id`` is empty. Undoing a decision
  that replaced an earlier one writes the earlier one again instead.

Three more decisions for a FalseTagFinder run, whose queries are the
database images with their current label:

- keep: the label is right, the prediction is wrong; ``chosen_id`` is the
  current label
- merge: the current ID and a candidate are the same individual; every image
  of the current ID gets the candidate's ID (``chosen_id``)
- remove: the image is left out of the database (bad image, no animal);
  ``chosen_id`` is empty

A RAPID run takes keep too, for one case: the query's label is
right, but the run did not retrieve it, as it is a database ID that is not
among the query's candidates. ``chosen_id`` is the label. The prediction was
wrong, so it is not an accept.

Only identified queries get a decision (``ReviewRecord.needs_decision``).
Every ID stays text exactly as it was given.

The candidates the reviewer removed from the screen ("not this one") are kept
in a log of their own, ``rejected.csv`` (``record_rejection``,
``read_rejections``): a query can have several of them besides its decision.
"Search again" searches those queries again without them.
"""

from __future__ import annotations

import csv
from dataclasses import astuple, dataclass, fields
from datetime import datetime
from pathlib import Path

from rapid.modules.labels import IDENTITY, IMAGE_ID, PATH, is_labelled
from rapid.modules.utils import PREDICTIONS_FILE
from rapid.review.records import ReviewRun

DECISIONS_FILE = "decisions.csv"

ACTION_ACCEPT = "accept"
ACTION_NEW = "new"
ACTION_UNSURE = "unsure"
ACTION_CLEAR = "clear"
# Only in a FalseTagFinder run (keep also in a RAPID run, for a label the
# run did not retrieve)
ACTION_KEEP = "keep"
ACTION_MERGE = "merge"
ACTION_REMOVE = "remove"
FTF_ACTIONS = (ACTION_KEEP, ACTION_MERGE, ACTION_REMOVE)
ACTIONS = (ACTION_ACCEPT, ACTION_NEW, ACTION_UNSURE, ACTION_CLEAR, *FTF_ACTIONS)
# The decisions that give a query an ID
LABEL_ACTIONS = (ACTION_ACCEPT, ACTION_NEW, ACTION_KEEP, ACTION_MERGE)

# The program name in run.json of a FalseTagFinder run
FTF_PROGRAM = "FalseTagFinder"

REJECTIONS_FILE = "rejected.csv"
REJECT = "reject"
RESTORE = "restore"


@dataclass(frozen=True)
class Decision:
    """One action of the reviewer: one row of decisions.csv."""

    query_image: str  # the query's image_id, as in predictions.csv
    predicted_id: str  # the run's prediction, to compare with chosen_id
    action: str  # an ACTION_* value
    chosen_id: str  # the ID the query gets; empty for unsure and clear
    timestamp: str  # local time with its UTC offset, e.g. 2026-12-08T10:00:00+01:00


DECISION_COLUMNS = tuple(f.name for f in fields(Decision))


def _timestamp(now: datetime | None) -> str:
    """``now`` (default: the current time) with its UTC offset, to the second.

    A ``now`` that has an offset keeps it; the current time and a ``now``
    without one get the machine's local offset."""
    if now is None or now.tzinfo is None:
        now = (now or datetime.now()).astimezone()
    return now.isoformat(timespec="seconds")


def _check_chosen_id(run: ReviewRun, record, action: str, chosen_id: str) -> None:
    """Raise a ValueError if ``chosen_id`` does not fit the action."""
    query = record.query_image
    if action in FTF_ACTIONS and action != ACTION_KEEP and run.program != FTF_PROGRAM:
        raise ValueError(
            f"{query}: {action!r} is only for a FalseTagFinder run, this one "
            f"is from {run.program}"
        )
    if action in (ACTION_UNSURE, ACTION_CLEAR, ACTION_REMOVE):
        if chosen_id:
            raise ValueError(f"{query}: {action!r} has no ID, got {chosen_id!r}")
    elif action == ACTION_KEEP:
        if chosen_id != record.query_id:
            raise ValueError(
                f"{query}: 'keep' keeps the current label {record.query_id!r}, "
                f"got {chosen_id!r}"
            )
        if run.program != FTF_PROGRAM:
            _check_not_retrieved(run, record)
    elif action == ACTION_MERGE:
        candidates = [c.id for c in record.candidates]
        if chosen_id not in candidates or chosen_id == record.query_id:
            raise ValueError(
                f"{query}: {chosen_id!r} is not a candidate other than the "
                f"current ID {record.query_id!r}, so it cannot be merged with it"
            )
    elif action == ACTION_ACCEPT:
        candidates = [c.id for c in record.candidates]
        if chosen_id not in candidates:
            raise ValueError(
                f"{query}: {chosen_id!r} is not one of its candidates "
                f"({', '.join(candidates)})"
            )
    else:
        if not is_labelled(chosen_id):
            raise ValueError(
                f"{query}: a new individual needs a name, got {chosen_id!r}"
            )
        # The run folder does not have the list of the database's IDs, only
        # the ones that came up as a candidate of some query; the full list
        # is there when the database bundle of the run is on this computer
        if any(chosen_id == c.id for r in run.records for c in r.candidates) or (
            run.database_ids is not None and chosen_id in run.database_ids
        ):
            raise ValueError(
                f"{query}: {chosen_id!r} is an individual of the database, "
                "so it cannot be the name of a new one"
            )


def _check_not_retrieved(run: ReviewRun, record) -> None:
    """Raise a ValueError unless the query's label in a RAPID run is a
    database ID the run did not retrieve: the only case 'keep' is for there.
    A label from a label table counts as a database ID when the database is
    not known; a label from the filename only when it is."""
    query = record.query_image
    label = record.query_id
    if not is_labelled(label):
        raise ValueError(f"{query}: 'keep' needs a current label, the query has none")
    if any(c.id == label for c in record.candidates):
        raise ValueError(
            f"{query}: its label {label!r} is a candidate of the run, so it is "
            "accepted, not kept"
        )
    if run.database_ids is not None:
        in_database = label in run.database_ids
    else:
        in_database = run.query_labels_from_table
    if not in_database:
        raise ValueError(
            f"{query}: its label {label!r} is not an ID of the database, so it "
            "cannot be kept"
        )


def record_decision(
    run: ReviewRun,
    query_image: str,
    action: str,
    chosen_id: str = "",
    now: datetime | None = None,
) -> Decision:
    """
    Append one action of the reviewer to the decisions log of the run.

    Args:
    - run: the loaded run folder; the log is written into ``run.run_dir``
    - query_image: the query's image_id
    - action: ACTION_ACCEPT, ACTION_NEW, ACTION_UNSURE or ACTION_CLEAR; in
      a FalseTagFinder run also ACTION_KEEP, ACTION_MERGE or ACTION_REMOVE;
      in a RAPID run ACTION_KEEP for a label the run did not retrieve
    - chosen_id: the accepted candidate's ID, the name of the new
      individual (surrounding spaces are removed), the current label (keep)
      or the candidate merged with (merge); empty for unsure, clear and
      remove
    - now: the time of the action (default: the current time)

    Returns the written Decision. Raises a ValueError, and writes nothing, if
    the query is not an identified query of the run, the action is unknown,
    an accepted ID is not a candidate of the query, or the name of a new
    individual is empty, "unknown", the ID of a candidate of the run or, if
    the database bundle of the run is on this computer, any ID of the database
    (``run.database_ids``).
    """
    if action not in ACTIONS:
        raise ValueError(f"Unknown action {action!r}; use one of {', '.join(ACTIONS)}")
    record = next((r for r in run.records if r.query_image == query_image), None)
    if record is None:
        raise ValueError(f"{query_image} is not a query of the run {run.run_dir}")
    if not record.needs_decision:
        raise ValueError(
            f"{query_image} has the status {record.status}: only identified "
            "queries get a decision"
        )
    chosen_id = chosen_id.strip()
    _check_chosen_id(run, record, action, chosen_id)

    decision = Decision(
        query_image=query_image,
        predicted_id=record.predicted_id,
        action=action,
        chosen_id=chosen_id,
        timestamp=_timestamp(now),
    )
    path = Path(run.run_dir) / DECISIONS_FILE
    is_new_file = not path.is_file() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new_file:
            writer.writerow(DECISION_COLUMNS)
        writer.writerow(astuple(decision))
    return decision


def read_decisions(run: ReviewRun) -> dict[str, Decision]:
    """
    The current decision of every reviewed query of the run:
    {query_image: Decision}, in the order of the first action on each query
    (after a clear, the next action counts as a first one). The last row of a
    query counts; a query whose last row is a clear has no decision. Empty if
    the run has no decisions log yet.

    Raises a ValueError if the log lacks a column, has an unknown action, or
    has queries that are not in predictions.csv.
    """
    path = Path(run.run_dir) / DECISIONS_FILE
    if not path.is_file():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        missing = [c for c in DECISION_COLUMNS if c not in columns]
        if missing:
            raise ValueError(f"{path} has no column {', '.join(missing)}")
        rows = list(reader)

    decisions = {}
    for line, row in enumerate(rows, start=2):
        if row["action"] not in ACTIONS:
            raise ValueError(f"{path}, line {line}: unknown action {row['action']!r}")
        if row["action"] == ACTION_CLEAR:
            decisions.pop(row["query_image"], None)
            continue
        # Assigning to an existing key keeps its place: the order of the
        # first actions
        decisions[row["query_image"]] = Decision(
            **{column: row[column] for column in DECISION_COLUMNS}
        )
    unknown = {row["query_image"] for row in rows} - {
        r.query_image for r in run.records
    }
    if unknown:
        raise ValueError(
            f"{path} has decisions on {len(unknown)} queries that are not in "
            f"{PREDICTIONS_FILE} (e.g. {sorted(unknown)[0]}): the two files "
            "are not from the same run"
        )
    return decisions


def export_labels(run: ReviewRun, out_path) -> int:
    """
    Write the labels the review decided as a label table: a CSV
    with the columns image_id, identity and path, one row per query with an
    accept, new, keep or merge decision, in the order of predictions.csv.

    - image_id is the query's, identity the chosen ID, and path the query's
      path relative to the query folder, so the table works as ``q_labels``
      of that folder as it is.
    - Unsure queries, queries without a decision and skipped queries get no
      row: every row is a label the reviewer confirmed.

    An existing file at ``out_path`` is overwritten. Returns the number of
    labels written (0: the table has only its header).
    """
    decisions = read_decisions(run)
    rows = [
        (record.query_image, decisions[record.query_image].chosen_id, record.query_path)
        for record in run.records
        if record.query_image in decisions
        and decisions[record.query_image].action in LABEL_ACTIONS
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow((IMAGE_ID, IDENTITY, PATH))
        writer.writerows(rows)
    return len(rows)


def _rejection_rows(run: ReviewRun) -> list[dict]:
    path = Path(run.run_dir) / REJECTIONS_FILE
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [
            c
            for c in ("query_image", "candidate_id", "action", "timestamp")
            if c not in (reader.fieldnames or [])
        ]
        if missing:
            raise ValueError(f"{path} has no column {', '.join(missing)}")
        return list(reader)


def record_rejection(
    run: ReviewRun,
    query_image: str,
    candidate_id: str,
    rejected: bool = True,
    now: datetime | None = None,
) -> None:
    """
    Append one row to the log of the removed candidates (``rejected.csv``):
    the reviewer removed the candidate ``candidate_id`` of ``query_image``
    from the screen ("not this one"), or, with ``rejected`` False, put it
    back. The last row of a pair counts.
    """
    path = Path(run.run_dir) / REJECTIONS_FILE
    is_new_file = not path.is_file() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new_file:
            writer.writerow(("query_image", "candidate_id", "action", "timestamp"))
        writer.writerow(
            (
                query_image,
                candidate_id,
                REJECT if rejected else RESTORE,
                _timestamp(now),
            )
        )


def read_rejections(run: ReviewRun) -> dict[str, tuple[str, ...]]:
    """The removed candidates of every query: {query_image: candidate IDs},
    in the order they were removed; a query without one is left out."""
    rejected: dict[str, list[str]] = {}
    for line, row in enumerate(_rejection_rows(run), start=2):
        ids = rejected.setdefault(row["query_image"], [])
        if row["action"] == REJECT:
            if row["candidate_id"] not in ids:
                ids.append(row["candidate_id"])
        elif row["action"] == RESTORE:
            if row["candidate_id"] in ids:
                ids.remove(row["candidate_id"])
        else:
            raise ValueError(
                f"{Path(run.run_dir) / REJECTIONS_FILE}, line {line}: unknown "
                f"action {row['action']!r}"
            )
    return {q: tuple(ids) for q, ids in rejected.items() if ids}


def search_again_exclusions(run: ReviewRun) -> dict[str, tuple[str, ...]]:
    """
    What "Search again" searches: {query_image: the IDs to leave out
    for it}, for every identified query with removed candidates and without
    an ID yet (no accept or new decision). Every query leaves out only its
    own IDs: the ones removed in this run, and the ones its own earlier
    searches left out (``ReviewRun.excluded``). Sorted by query, IDs sorted.
    """
    decisions = read_decisions(run)
    rejected = read_rejections(run)
    exclusions = {}
    for record in run.records:
        query = record.query_image
        if not record.needs_decision or query not in rejected:
            continue
        decision = decisions.get(query)
        if decision is not None and decision.action in LABEL_ACTIONS:
            continue
        ids = set(rejected[query]) | set(run.excluded.get(query, ()))
        exclusions[query] = tuple(sorted(ids))
    return dict(sorted(exclusions.items()))
