"""
corrections.py - the label corrections of a FalseTagFinder review, applied to
a new database bundle.

A FalseTagFinder run checks every database image against the rest of the
database; its review decides per mismatch (review/decisions.py):

- accept: the image gets the candidate's ID (relabel)
- new: the image gets a new ID
- merge: every image of the image's current ID gets the candidate's ID
- remove: the image is left out of the database
- keep: the label is right; the image is "confirmed", so the next rounds do
  not show the same mismatch again
- unsure, and images without a decision: nothing changes

``apply_corrections`` writes a new bundle next to the run's own one
(``database_round<N>``). No image is read again: the rows of the index
keep their descriptors and get the new IDs; only when images are removed is
the search index built again from the stored vectors. The confidence curves
are fitted again on the corrected labels, with the database analysis, which
takes its descriptors from the index too.

Besides the bundle files, a corrected bundle has:

- corrections.csv: every change, with the run folder and the decision behind
  it, so a label can be traced back
- confirmed.csv: the images whose label a reviewer kept, with the prediction
  they had then (read by the review, records.BUNDLE_CONFIRMED_FILE)
- rounds.csv: the FalseTagFinder rounds that led to it (one row per run), so
  the overview can show how the number of mismatches goes down
- excluded.csv: the candidate IDs a reviewer removed for an image ("Remove
  ID"), of this review and the earlier ones; the next rounds search the
  image without them (``corrected_exclusions``, ``read_excluded``)
"""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import astuple, dataclass, fields
from pathlib import Path

import numpy as np

from rapid.modules.bundle import load_bundle, save_bundle
from rapid.modules.db_analysis import (
    database_ratios,
    fit_confidence_curves,
    plot_confidence_curves,
)
from rapid.modules.index_map import IndexMap
from rapid.modules.labels import IDENTITY, IMAGE_ID
from rapid.modules.run_report import RUN_FILE
from rapid.modules.search_index import build_index, new_index, search_of
from rapid.modules.utils import parse_topN_ids_match
from rapid.review.decisions import (
    ACTION_ACCEPT,
    ACTION_KEEP,
    ACTION_MERGE,
    ACTION_NEW,
    ACTION_REMOVE,
    FTF_PROGRAM,
    read_decisions,
    read_rejections,
)
from rapid.review.records import BUNDLE_CONFIRMED_FILE, load_run

logger = logging.getLogger(__name__)

CORRECTIONS_FILE = "corrections.csv"
CONFIRMED_FILE = BUNDLE_CONFIRMED_FILE
ROUNDS_FILE = "rounds.csv"
EXCLUDED_FILE = "excluded.csv"
EXCLUDED_COLUMNS = ("image_id", "excluded_id")
CONFIRMED_COLUMNS = ("image_id", "identity", "predicted_id")
ROUND_COLUMNS = (
    "round",
    "run_folder",
    "checked",
    "mismatches",
    "confirmed",
    "to_review",
)
ROUND_FOLDER = "database_round"


@dataclass(frozen=True)
class Change:
    """One changed database image: one row of corrections.csv."""

    image_id: str
    old_identity: str
    new_identity: str  # empty: the image was removed from the database
    action: str  # the decision behind it (decisions.ACTION_*)
    decided_on: str  # the image the decision was made on (merge: another one)
    run_folder: str


CHANGE_COLUMNS = tuple(f.name for f in fields(Change))


def _merge_map(merges: dict[str, str]) -> dict[str, str]:
    """{old ID: final ID} from the merges {current ID: candidate}: a chain
    A -> B -> C gives A -> C. A cycle (A -> B and B -> A) raises."""
    final = {}
    for start in merges:
        seen = [start]
        target = merges[start]
        while target in merges:
            if target in seen:
                raise ValueError(
                    "The merges go round in a circle: "
                    + " -> ".join([*seen, target])
                    + ". Change one of them to keep, unsure or another candidate."
                )
            seen.append(target)
            target = merges[target]
        final[start] = target
    return final


def _merges(by_image, decisions) -> tuple[dict[str, str], dict[str, str]]:
    """The merges of a review: ({old ID: final ID}, {current ID: the image
    its merge was decided on}). Raises ValueError for two merges of one ID
    into different IDs, or merges that go round in a circle."""
    merges: dict[str, str] = {}
    merged_on: dict[str, str] = {}
    for image_id, d in decisions.items():
        if d.action != ACTION_MERGE:
            continue
        current = by_image[image_id].query_id
        if merges.get(current, d.chosen_id) != d.chosen_id:
            raise ValueError(
                f"{current} is merged with {merges[current]} (on "
                f"{merged_on[current]}) and with {d.chosen_id} (on {image_id}); "
                "keep only one of the two merges."
            )
        merges[current] = d.chosen_id
        merged_on[current] = image_id
    return _merge_map(merges), merged_on


def corrected_labels(labels, records, decisions, confirmed=None, run_folder=""):
    """
    The label table after the decisions of a FalseTagFinder review.

    Args:
    - labels: the label table of the reviewed database (all text)
    - records: the records of the run (review.records.ReviewRecord), for the
      label and the prediction of every decided image
    - decisions: {image_id: Decision} (review.decisions.read_decisions)
    - confirmed: {image_id: (identity, predicted_id)} of earlier rounds
    - run_folder: written into every Change

    Returns (new labels, [Change], {image_id: (identity, predicted_id)} of the
    confirmed images). Merges are applied first; a decision on one image
    (relabel, new) wins over a merge of its ID. Raises ValueError for two
    merges of one ID into different IDs, or merges that go round in a circle.
    """
    by_image = {r.query_image: r for r in records}
    merge_map, merged_on = _merges(by_image, decisions)

    labels = labels.copy()
    old = dict(zip(labels[IMAGE_ID], labels[IDENTITY], strict=True))
    new = {
        image_id: merge_map.get(identity, identity)
        for image_id, identity in old.items()
    }
    action_of = {
        image_id: (ACTION_MERGE, merged_on[old[image_id]])
        for image_id in old
        if old[image_id] in merge_map
    }
    removed = set()
    confirmed = dict(confirmed or {})
    for image_id, d in decisions.items():
        if image_id not in old:
            raise ValueError(
                f"{image_id} has a decision but is not in the label table of "
                "the database: the run and the bundle do not belong together"
            )
        if d.action in (ACTION_ACCEPT, ACTION_NEW):
            new[image_id] = d.chosen_id
            action_of[image_id] = (d.action, image_id)
        elif d.action == ACTION_REMOVE:
            removed.add(image_id)
            action_of[image_id] = (d.action, image_id)
        elif d.action == ACTION_KEEP:
            confirmed[image_id] = (old[image_id], by_image[image_id].predicted_id)

    changes = []
    for image_id in labels[IMAGE_ID]:
        new_identity = "" if image_id in removed else new[image_id]
        if new_identity == old[image_id]:
            continue
        action, decided_on = action_of[image_id]
        changes.append(
            Change(
                image_id=image_id,
                old_identity=old[image_id],
                new_identity=new_identity,
                action=action,
                decided_on=decided_on,
                run_folder=str(run_folder),
            )
        )
        # A changed image is no longer confirmed with its old label
        confirmed.pop(image_id, None)

    labels[IDENTITY] = labels[IMAGE_ID].map(new)
    labels = labels[~labels[IMAGE_ID].isin(removed)].reset_index(drop=True)
    return labels, changes, confirmed


def corrected_exclusions(excluded, rejections, records, decisions, labels):
    """
    The removed candidate IDs of every image after the review, which the
    next rounds leave out of the image's search.

    Args:
    - excluded: {image_id: IDs} of the earlier rounds (read_excluded)
    - rejections: {image_id: IDs} removed in this review
      (review.decisions.read_rejections)
    - records, decisions: as for corrected_labels
    - labels: the corrected label table (corrected_labels)

    Returns {image_id: sorted IDs}. An image that gets another ID (relabel,
    new) or leaves the database loses its removed IDs: they were ruled out
    for its old label. A merged ID is replaced by the ID it was merged into;
    an image's own ID is never left out.
    """
    by_image = {r.query_image: r for r in records}
    merge_map, _ = _merges(by_image, decisions)
    identity_of = dict(zip(labels[IMAGE_ID], labels[IDENTITY], strict=True))
    relabelled = {
        image_id
        for image_id, d in decisions.items()
        if d.action in (ACTION_ACCEPT, ACTION_NEW, ACTION_REMOVE)
    }
    result = {}
    for image_id in sorted(set(excluded) | set(rejections)):
        if image_id in relabelled or image_id not in identity_of:
            continue
        ids = {
            merge_map.get(i, i)
            for i in (*excluded.get(image_id, ()), *rejections.get(image_id, ()))
        }
        ids.discard(identity_of[image_id])
        if ids:
            result[image_id] = tuple(sorted(ids))
    return result


def corrected_rows(idx_map, labels):
    """The index map after the corrections: the rows of images that are still
    in ``labels``, with their new IDs. Returns (new idx_map, the kept old row
    numbers)."""
    identity_of = dict(zip(labels[IMAGE_ID], labels[IDENTITY], strict=True))
    image_ids = idx_map.image_ids
    kept_image = np.array([img in identity_of for img in image_ids.tolist()], bool)
    # The kept images, numbered again in the same order
    new_number = np.cumsum(kept_image) - 1
    keep = kept_image[idx_map.image]
    kept_rows = np.flatnonzero(keep)
    new_map = IndexMap(
        new_number[idx_map.image[keep]],
        image_ids[kept_image],
        [identity_of[img] for img in image_ids[kept_image].tolist()],
        idx_map.keypoints[keep],
        idx_map.responses[keep],
    )
    return new_map, kept_rows


def _rebuilt_index(index, kept_rows, settings):
    """A new index of the kept rows, from their stored vectors, of the same
    kind (annoy or exact)."""
    rebuilt = new_index(search_of(index), settings["dim"], settings["metric"])
    for new_row, old_row in enumerate(kept_rows):
        rebuilt.add_item(new_row, index.get_item_vector(int(old_row)))
    build_index(rebuilt, settings["seed"], settings["annoy_trees"])
    return rebuilt


def read_confirmed(bundle_folder) -> dict[str, tuple[str, str]]:
    """confirmed.csv of a bundle: {image_id: (identity, predicted_id)}; empty
    if the bundle has none."""
    path = Path(bundle_folder) / CONFIRMED_FILE
    if not path.is_file():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {
            row["image_id"]: (row["identity"], row["predicted_id"])
            for row in csv.DictReader(f)
        }


def read_excluded(bundle_folder) -> dict[str, tuple[str, ...]]:
    """excluded.csv of a bundle: {image_id: the IDs its search leaves out};
    empty if the bundle has none."""
    path = Path(bundle_folder) / EXCLUDED_FILE
    if not path.is_file():
        return {}
    excluded: dict[str, list[str]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            excluded.setdefault(row["image_id"], []).append(row["excluded_id"])
    return {image_id: tuple(ids) for image_id, ids in excluded.items()}


def read_rounds(bundle_folder) -> list[dict]:
    """rounds.csv of a bundle: the FalseTagFinder rounds before it, as dicts
    with ROUND_COLUMNS (numbers as int); empty if the bundle has none."""
    path = Path(bundle_folder) / ROUNDS_FILE
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [
            {
                key: (row[key] if key == "run_folder" else int(row[key]))
                for key in ROUND_COLUMNS
            }
            for row in csv.DictReader(f)
        ]


def _write_csv(path, columns, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


def _new_bundle_folder(save_dir, round_nr) -> Path:
    folder = Path(save_dir) / f"{ROUND_FOLDER}{round_nr}"
    n = 1
    while folder.exists():
        n += 1
        folder = Path(save_dir) / f"{ROUND_FOLDER}{round_nr}-{n}"
    return folder


def apply_corrections(run_dir, rounds=None) -> Path:
    """
    Write a new database bundle with the corrections of the review of a
    FalseTagFinder run, and return its folder.

    Args:
    - run_dir: the FalseTagFinder run folder (with its decisions.csv)
    - rounds: the rounds up to and with this run (run.json "rounds"); written
      as the new bundle's rounds.csv

    The new bundle goes to ``database_round<N>`` in the save folder of the run
    (saved_FalseTagFinder), N being the next round. Raises ValueError if the
    folder is not a FalseTagFinder run, its bundle is not on this computer,
    or the decisions do not fit together (corrected_labels).
    """
    run_dir = Path(run_dir)
    run = load_run(run_dir)
    if run.program != FTF_PROGRAM:
        raise ValueError(
            f"{run_dir} is a run of {run.program}: corrections come only from "
            "a FalseTagFinder run"
        )
    if run.bundle_folder is None or not Path(run.bundle_folder).is_dir():
        raise ValueError(
            f"The database bundle of {run_dir} ({run.bundle_folder}) is not on "
            "this computer"
        )
    decisions = read_decisions(run)
    # The settings of the reviewed run, for the search and the analysis below
    config = json.loads((run_dir / RUN_FILE).read_text(encoding="utf-8"))["config"]
    bundle = load_bundle(run.bundle_folder, config.get("search"))
    labels, changes, confirmed = corrected_labels(
        bundle.labels, run.records, decisions, run.confirmed, run_dir
    )
    excluded = corrected_exclusions(
        read_excluded(run.bundle_folder),
        read_rejections(run),
        run.records,
        decisions,
        labels,
    )
    logger.info(
        "Applying the review of %s: %d decisions, %d images changed (%d "
        "removed), %d confirmed labels, %d images with removed candidates",
        run_dir,
        len(decisions),
        len(changes),
        sum(not c.new_identity for c in changes),
        len(confirmed),
        len(excluded),
    )

    settings = bundle.manifest["settings"]
    idx_map, kept_rows = corrected_rows(bundle.idx_map, labels)
    if len(kept_rows) == len(bundle.idx_map.image):
        index = bundle.index  # the same rows: the index stays as it is
    else:
        logger.info("Building the index again without the removed images")
        index = _rebuilt_index(bundle.index, kept_rows, settings)

    # The analysis with the run's own settings, as when the bundle was built
    ratios = database_ratios(
        run.db_folder,
        parse_topN_ids_match(config["topN_ids_match"]),
        idx_map,
        index,
        n=config["conf_score_limit"],
        seed=settings["seed"],
        labels=labels,
    )
    curves = fit_confidence_curves(
        ratios["closed_correct"],
        ratios["closed_false"],
        ratios["open"],
        min_ratios_for_conf=settings["min_ratios_for_conf"],
    )

    rounds = list(rounds or [])
    folder = _new_bundle_folder(run_dir.parent.parent, len(rounds) + 1)
    save_bundle(
        folder,
        index,
        idx_map,
        labels,
        ratios,
        settings,
        curves,
        image_dir=run.db_folder,
    )
    plot_confidence_curves(
        ratios["closed_correct"], ratios["closed_false"], ratios["open"], curves, folder
    )
    _write_csv(folder / CORRECTIONS_FILE, CHANGE_COLUMNS, [astuple(c) for c in changes])
    _write_csv(
        folder / CONFIRMED_FILE,
        CONFIRMED_COLUMNS,
        [(image_id, *pair) for image_id, pair in sorted(confirmed.items())],
    )
    _write_csv(
        folder / EXCLUDED_FILE,
        EXCLUDED_COLUMNS,
        [(image_id, i) for image_id, ids in excluded.items() for i in ids],
    )
    _write_csv(
        folder / ROUNDS_FILE,
        ROUND_COLUMNS,
        [[r[key] for key in ROUND_COLUMNS] for r in rounds],
    )
    logger.info("Corrected database bundle saved to %s", folder)
    return folder
