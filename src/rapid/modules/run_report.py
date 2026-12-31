"""
run_report.py - what happened in one run, for people and for programs.

Every RAPID run writes two files next to its predictions.csv:

- ``run.json``: the facts as data (versions, config, paths, counts, accuracy,
  skipped queries, images per predicted ID), e.g. for the review screen, which
  finds the database bundle and the query folder here.
- ``summary.txt``: the same facts as a short report for people.

``run_facts`` collects the facts from the rows of predictions.csv and what the
caller knows about the run; ``format_summary`` turns them into text;
``write_run_report`` writes both files. The first two are pure functions.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

from rapid.modules.index_map import IndexMap
from rapid.modules.labels import IDENTITY, is_labelled
from rapid.modules.utils import (
    PREDICTIONS_FILE,
    STATUS_FEW_KEYPOINTS,
    STATUS_IDENTIFIED,
    STATUS_IN_DATABASE,
    STATUS_UNREADABLE,
)

RUN_FILE = "run.json"
SUMMARY_FILE = "summary.txt"

# Short reasons for the summary, in the order they are listed
SKIP_LABELS = {
    STATUS_FEW_KEYPOINTS: "too few keypoints",
    STATUS_UNREADABLE: "unreadable",
    STATUS_IN_DATABASE: "copy of a database image",
}

# Number of candidates searched for the top-5 accuracy
TOP_K = 5


def _accuracy(rows: list[dict]) -> dict:
    """Top-1 and top-5 accuracy over the labelled identified queries (the
    rows whose same_ids is True or False); None without such queries."""
    labelled = [r for r in rows if isinstance(r.get("same_ids"), bool)]
    if not labelled:
        return {"labelled_queries": 0, "top1": None, "top5": None}
    top1 = sum(r["same_ids"] for r in labelled)
    top5 = sum(
        r["query_id"]
        in [r["predicted_id"]] + [r.get(f"candidate{i}") for i in range(2, TOP_K + 1)]
        for r in labelled
    )
    return {
        "labelled_queries": len(labelled),
        "top1": top1 / len(labelled),
        "top5": top5 / len(labelled),
    }


def missing_ids(db_labels, idx_map: IndexMap) -> dict:
    """
    IDs of the database label table that have no image in the database index,
    because every one of their images was skipped (too few keypoints,
    unreadable). Their queries can never be identified correctly.

    Returns {ID: number of its labelled database images}, sorted by ID.
    """
    in_index = set(idx_map.identities.tolist())
    labelled = db_labels[IDENTITY][db_labels[IDENTITY].map(is_labelled)]
    counts = labelled[~labelled.isin(in_index)].value_counts()
    return {animal_id: int(counts[animal_id]) for animal_id in sorted(counts.index)}


def missing_ids_warning(facts: dict) -> str | None:
    """One warning sentence about facts["missing_ids"], or None if there are
    none; shared by summary.txt and the log."""
    missing = facts["missing_ids"]
    if not missing:
        return None
    details = ", ".join(
        f"{m['id']} ({m['database_images']} database images, {m['queries']} queries)"
        for m in missing
    )
    return (
        f"{len(missing)} ID(s) are not in the database, because all their "
        f"database images were skipped (too few keypoints or unreadable): "
        f"{details}. Queries of these IDs are always counted wrong."
    )


def _annoy_blocked(search: dict) -> bool:
    """Whether Windows blocked annoy, and not something else went wrong."""
    return bool(search.get("annoy_blocked"))


def search_warning(search: dict) -> str | None:
    """The warning of a run that had to use the exact search because annoy
    could not be loaded (search: search_index.search_facts); None for a run
    with annoy, or with the exact search chosen in the config."""
    if not search["annoy_error"]:
        return None
    reason = (
        "Windows blocked it" if _annoy_blocked(search) else "it could not be loaded"
    )
    return (
        f"RAPID's default search (annoy) cannot be used because {reason}. The "
        "exact search is used instead: results may differ slightly, and large "
        "databases take longer."
    )


def search_note(search: dict) -> str | None:
    """search_warning in short, for the window of a finished run."""
    if not search["annoy_error"]:
        return None
    reason = (
        "Windows blocked RAPID's default search"
        if _annoy_blocked(search)
        else "RAPID's default search could not be loaded"
    )
    return f"Note: {reason}, so the exact search was used. Results may differ slightly."


def _search_line(search: dict) -> str:
    """The search in summary.txt."""
    if not search["annoy_error"]:
        return f"Search:   {search['used']}"
    reason = "blocked by Windows" if _annoy_blocked(search) else "could not be loaded"
    return f"Search:   {search['used']} (default search annoy not available: {reason})"


def run_facts(
    *,
    rows: list[dict],
    program: str,
    versions: dict,
    started: datetime,
    duration_s: float,
    config_file,
    config: dict,
    run_dir,
    log_file,
    query_folder,
    database_bundle,
    database_images,
    idx_map: IndexMap,
    db_labels,
    search: dict | None = None,
    extra: dict | None = None,
) -> dict:
    """
    The facts of one run, as a JSON-ready dict.

    Args:
    - rows: the rows of predictions.csv (store_prediction_result and
      store_skipped_query), in query order
    - program: e.g. "RAPID"
    - versions: e.g. run_logging.code_versions()
    - started, duration_s: start time and run time in seconds
    - config_file, config: the config file and its values
    - run_dir, log_file: this run's folder and log file
    - query_folder, database_bundle, database_images: the folders used
    - idx_map: the database index map (index_map.IndexMap)
    - db_labels: the database label table (for IDs missing from the index)
    - search: which search the run used (search_index.search_facts)
    - extra: more facts of the program, added at the end (e.g. the IDs a
      search again left out, the rounds of FalseTagFinder)
    """
    identified = [r for r in rows if r["status"] == STATUS_IDENTIFIED]
    skipped = [r for r in rows if r["status"] != STATUS_IDENTIFIED]
    predicted = Counter(r["predicted_id"] for r in identified)
    queries_per_id = Counter(r["query_id"] for r in rows)
    facts = {
        "program": program,
        "versions": versions,
        "started": started.isoformat(timespec="seconds"),
        "duration_s": round(duration_s, 1),
        "config_file": os.path.abspath(config_file),
        "config": config,
        "paths": {
            "run_folder": os.path.abspath(run_dir),
            "predictions": PREDICTIONS_FILE,
            # relative to the run folder, with "/" on every OS (like the image
            # paths in predictions.csv), so run.json reads the same everywhere
            "log": Path(os.path.relpath(log_file, run_dir)).as_posix(),
            "query_folder": os.path.abspath(query_folder),
            "database_bundle": os.path.abspath(database_bundle),
            "database_images": os.path.abspath(database_images),
        },
        "database": {
            "ids": len(set(idx_map.identities.tolist())),
            "images": len(idx_map.image_ids),
            "descriptors": len(idx_map.image),
        },
        "search": search,
        "missing_ids": [
            {
                "id": animal_id,
                "database_images": n_images,
                "queries": queries_per_id[animal_id],
            }
            for animal_id, n_images in missing_ids(db_labels, idx_map).items()
        ],
        "queries": {
            "total": len(rows),
            "identified": len(identified),
            "unlabelled": sum(not isinstance(r["same_ids"], bool) for r in identified),
            "skipped": {
                status: sum(r["status"] == status for r in skipped)
                for status in SKIP_LABELS
            },
        },
        "accuracy": _accuracy(rows),
        "skipped_queries": [
            {
                "query_image": r["query_image"],
                "status": r["status"],
                "copy_of": r.get("copy_of", ""),
            }
            for r in skipped
        ],
        # Most often predicted first, then by ID
        "images_per_predicted_id": dict(
            sorted(predicted.items(), key=lambda item: (-item[1], str(item[0])))
        ),
    }
    facts.update(extra or {})
    return facts


def _percent(value) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def format_summary(facts: dict) -> str:
    """The run facts as a short text report for people."""
    paths, db, q, acc = (
        facts["paths"],
        facts["database"],
        facts["queries"],
        facts["accuracy"],
    )
    config = facts["config"]
    skipped_counts = [
        f"{n} {SKIP_LABELS[status]}" for status, n in q["skipped"].items() if n
    ]
    n_skipped = sum(q["skipped"].values())

    search = facts.get("search")
    lines = [
        f"{facts['program']} {facts['versions'].get('rapid', '?')} "
        f"(code {facts['versions'].get('git', '?')}), started "
        f"{facts['started'].replace('T', ' ')}, took {facts['duration_s']:.0f} s",
        f"Results:  {os.path.join(paths['run_folder'], paths['predictions'])}",
        f"Database: {paths['database_bundle']} ({db['ids']} IDs, {db['images']} "
        f"images, {db['descriptors']} descriptors)",
        f"          database images: {paths['database_images']}",
        f"Queries:  {paths['query_folder']} ({q['total']} images)",
        f"          identified {q['identified']} ({q['unlabelled']} unlabelled), "
        f"skipped {n_skipped}"
        + (": " + ", ".join(skipped_counts) if n_skipped else ""),
    ]
    if acc["labelled_queries"]:
        lines.append(
            f"Accuracy: top-1 {_percent(acc['top1'])}, top-{TOP_K} "
            f"{_percent(acc['top5'])} ({acc['labelled_queries']} labelled queries)"
        )
    else:
        lines.append("Accuracy: n/a (no labelled queries)")
    lines.append(
        f"Settings: seed {config.get('seed')}, nr_kps {config.get('nr_kps')}, "
        f"topN_ids_match {config.get('topN_ids_match')} (full config in "
        f"{RUN_FILE} and the log)"
    )

    if search:
        lines.append(_search_line(search))

    warning = missing_ids_warning(facts)
    if warning:
        lines += ["", f"WARNING: {warning}"]

    if facts["skipped_queries"]:
        lines += ["", "Skipped queries:"]
        for s in facts["skipped_queries"]:
            reason = SKIP_LABELS.get(s["status"], s["status"])
            if s["copy_of"]:
                reason += f": {s['copy_of']}"
            lines.append(f"  {s['query_image']}: {reason}")

    if facts["images_per_predicted_id"]:
        lines += ["", "Query images per predicted ID:"]
        lines += [
            f"  {animal_id}: {n}"
            for animal_id, n in facts["images_per_predicted_id"].items()
        ]
    return "\n".join(lines) + "\n"


def _json_safe(value):
    """NaN and infinity are not valid JSON: written as null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    return value


def write_run_report(run_dir, facts: dict) -> tuple[Path, Path]:
    """Write run.json and summary.txt into run_dir; return their paths."""
    run_dir = Path(run_dir)
    json_path, summary_path = run_dir / RUN_FILE, run_dir / SUMMARY_FILE
    json_path.write_text(
        json.dumps(_json_safe(facts), indent=2, default=str) + "\n", encoding="utf-8"
    )
    summary_path.write_text(format_summary(facts), encoding="utf-8")
    return json_path, summary_path
