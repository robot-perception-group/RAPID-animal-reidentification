"""
db_overview.py - an overview of a database and of the check of its labels.

FalseTagFinder writes it into its run folder at the end of every run; the
overview window of the GUI shows it, with the button to review the
mismatches.

- ``overview_facts``: the numbers, from the label table, the index map of
  the database and the rows of the FalseTagFinder run (predictions.csv):
  IDs, images per ID, IDs with one image, keypoints per image, images left
  out of the database, duplicates, how often each ID's images find their own
  ID, the most-confused pairs, the rounds, and one entry per extra column of
  the label table.
- ``plot_overview``: one PNG with a panel per part. An extra column of the
  label table (e.g. viewpoint, quality, date) gets a panel by its kind:
  numbers a histogram, dates a timeline, anything else a bar chart
  (``column_kind``). A new column needs nothing new here.
- ``format_overview``: the same as text.
- ``write_overview``: overview.json (the facts, for the GUI), overview.png
  and overview.txt.

The confusion matrix has only the IDs that are confused at least once
(``confusion_matrix``), in an order that puts the confused pairs next to each
other; the PNG draws it only up to MAX_MATRIX_IDS IDs, the GUI at any size.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from rapid.modules.labels import IDENTITY, IMAGE_ID, REQUIRED_COLUMNS, is_labelled
from rapid.modules.utils import STATUS_IDENTIFIED, STATUS_IN_DATABASE

OVERVIEW_JSON = "overview.json"
OVERVIEW_PNG = "overview.png"
OVERVIEW_TXT = "overview.txt"

KIND_NUMBER = "number"
KIND_DATE = "date"
KIND_CATEGORY = "category"

MAX_MATRIX_IDS = 50  # of the confusion matrix in the PNG
TOP_PAIRS = 15  # most-confused pairs in the PNG and the text
WORST_IDS = 20  # IDs with the lowest share of own-ID predictions in the PNG
MAX_CATEGORIES = 30  # bars of a category column; the rest is "other"


def column_kind(values: pd.Series) -> str:
    """The kind of an extra column of the label table, from its non-empty
    values: KIND_NUMBER if every one is a number, KIND_DATE if every one is
    a date, otherwise KIND_CATEGORY."""
    values = values[values.astype(str).str.strip() != ""]
    if values.empty:
        return KIND_CATEGORY
    if pd.to_numeric(values, errors="coerce").notna().all():
        return KIND_NUMBER
    dates = pd.to_datetime(values, errors="coerce", format="mixed")
    if dates.notna().all():
        return KIND_DATE
    return KIND_CATEGORY


def _extra_column(name: str, values: pd.Series) -> dict:
    values = values[values.astype(str).str.strip() != ""]
    kind = column_kind(values)
    entry = {"name": name, "kind": kind, "filled": int(len(values))}
    if kind == KIND_NUMBER:
        entry["values"] = [float(v) for v in pd.to_numeric(values)]
    elif kind == KIND_DATE:
        dates = pd.to_datetime(values, format="mixed")
        entry["values"] = [d.isoformat() for d in dates.sort_values()]
    else:
        counts = Counter(values.astype(str))
        entry["counts"] = dict(counts.most_common())
    return entry


def confusion_pairs(rows) -> list[tuple[str, str, int]]:
    """The mismatches of a FalseTagFinder run as (label, prediction, number
    of images), most images first, then by the IDs."""
    pairs = Counter(
        (r["query_id"], r["predicted_id"])
        for r in rows
        if r["status"] == STATUS_IDENTIFIED and r["predicted_id"] != r["query_id"]
    )
    return sorted(
        ((a, b, n) for (a, b), n in pairs.items()), key=lambda p: (-p[2], p[0], p[1])
    )


def confusion_matrix(pairs) -> tuple[list[str], np.ndarray]:
    """
    The IDs that are confused at least once, and their matrix: row = the
    label, column = the prediction, the number of images; the diagonal stays
    0 (the images that found their own ID are not confusions). The IDs are
    placed by going through the pairs, most images first, so a confused pair
    is next to each other.
    """
    ids: list[str] = []
    for a, b, _ in pairs:
        for animal_id in (a, b):
            if animal_id not in ids:
                ids.append(animal_id)
    place = {animal_id: i for i, animal_id in enumerate(ids)}
    matrix = np.zeros((len(ids), len(ids)), dtype=int)
    for a, b, n in pairs:
        matrix[place[a], place[b]] += n
    return ids, matrix


def overview_facts(labels, idx_map=None, rows=None, rounds=None) -> dict:
    """
    The overview of a database, as a JSON-ready dict.

    Args:
    - labels: the label table of the database (all text)
    - idx_map: its index map (index_map.IndexMap), for the keypoints per
      image and the images left out of the database; None to leave them out
    - rows: the rows of a FalseTagFinder run (predictions.csv as dicts), for
      the check of the labels; None to leave it out
    - rounds: the FalseTagFinder rounds so far (run.json "rounds")
    """
    labelled = labels[labels[IDENTITY].map(is_labelled)]
    per_id = Counter(labelled[IDENTITY])
    facts: dict = {
        "images": int(len(labels)),
        "labelled_images": int(len(labelled)),
        "ids": len(per_id),
        "images_per_id": dict(sorted(per_id.items())),
        "single_image_ids": sorted(i for i, n in per_id.items() if n == 1),
        "extra_columns": [
            _extra_column(name, labels[name].astype(str))
            for name in labels.columns
            if name not in REQUIRED_COLUMNS
        ],
        "rounds": list(rounds or []),
    }
    if idx_map is not None:
        # keypoints (index rows) per image of the index
        kps = dict(
            zip(
                idx_map.image_ids.tolist(),
                np.bincount(idx_map.image, minlength=len(idx_map.image_ids)).tolist(),
                strict=True,
            )
        )
        facts["keypoints_per_image"] = sorted(kps.values())
        facts["not_in_database"] = sorted(set(labels[IMAGE_ID]) - set(kps))
    if rows is not None:
        identified = [r for r in rows if r["status"] == STATUS_IDENTIFIED]
        own = Counter()
        checked = Counter()
        for r in identified:
            checked[r["query_id"]] += 1
            own[r["query_id"]] += r["predicted_id"] == r["query_id"]
        facts["check"] = {
            "checked": len(identified),
            "mismatches": sum(r["predicted_id"] != r["query_id"] for r in identified),
            # {ID: [images checked, of them predicted as their own ID]}
            "own_id": {i: [checked[i], own[i]] for i in sorted(checked)},
            "pairs": [list(p) for p in confusion_pairs(rows)],
            "duplicates": [
                [r["query_image"], r.get("copy_of", "")]
                for r in rows
                if r["status"] == STATUS_IN_DATABASE
            ],
        }
    return facts


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def format_overview(facts: dict) -> str:
    """The overview as a short text report."""
    per_id = list(facts["images_per_id"].values())
    lines = [
        f"Database: {_plural(facts['ids'], 'ID')}, {facts['images']} images "
        f"({facts['labelled_images']} labelled)",
    ]
    if per_id:
        lines.append(
            f"Images per ID: median {float(np.median(per_id)):g}, min "
            f"{min(per_id)}, max {max(per_id)}"
        )
    single = facts["single_image_ids"]
    if single:
        lines.append(
            f"{_plural(len(single), 'ID')} with one image only (never found "
            f"from another image of their own): {', '.join(single[:20])}"
            + (" ..." if len(single) > 20 else "")
        )
    if facts.get("not_in_database"):
        missing = facts["not_in_database"]
        lines.append(
            f"{_plural(len(missing), 'image')} not in the database (too few "
            f"keypoints or unreadable): {', '.join(missing[:20])}"
            + (" ..." if len(missing) > 20 else "")
        )
    for column in facts["extra_columns"]:
        lines.append(
            f"Column {column['name']} ({column['kind']}): "
            f"{column['filled']} of {facts['images']} filled"
        )
    check = facts.get("check")
    if check:
        lines += [
            "",
            f"Label check: {check['checked']} images, {check['mismatches']} "
            "predicted as another ID than their label",
        ]
        if check["duplicates"]:
            lines.append(
                f"{_plural(len(check['duplicates']), 'image')} is a copy of "
                "another database image: "
                + ", ".join(f"{a} = {b}" for a, b in check["duplicates"][:10])
            )
        if check["pairs"]:
            lines.append("Most-confused pairs (label -> prediction: images):")
            lines += [f"  {a} -> {b}: {n}" for a, b, n in check["pairs"][:TOP_PAIRS]]
    if facts["rounds"]:
        lines += ["", "Rounds (mismatches -> to review):"]
        lines += [
            f"  round {r['round']}: {r['mismatches']} -> {r['to_review']} "
            f"({r['confirmed']} confirmed earlier)"
            for r in facts["rounds"]
        ]
    return "\n".join(lines) + "\n"


def _panels(facts: dict) -> list[str]:
    """The panels the PNG draws, in their order."""
    panels = ["images_per_id"]
    if facts.get("keypoints_per_image"):
        panels.append("keypoints")
    check = facts.get("check")
    if check and check["own_id"]:
        panels.append("own_id")
    if check and check["pairs"]:
        panels.append("pairs")
        ids, _ = confusion_matrix(check["pairs"])
        if len(ids) <= MAX_MATRIX_IDS:
            panels.append("matrix")
    if len(facts["rounds"]) > 1:
        panels.append("rounds")
    panels += [f"column:{i}" for i in range(len(facts["extra_columns"]))]
    return panels


def plot_overview(facts: dict, path) -> Path:
    """Draw the overview as one PNG at ``path``; return the path."""
    # Imported here: only drawing needs matplotlib. A Figure without pyplot,
    # so it works in the GUI process too.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    from rapid.version import stamp_figure

    panels = _panels(facts)
    n_cols = 2
    n_rows = math.ceil(len(panels) / n_cols)
    figure = Figure(figsize=(14, 4.2 * n_rows))
    FigureCanvasAgg(figure)
    check = facts.get("check") or {}
    for i, panel in enumerate(panels):
        ax = figure.add_subplot(n_rows, n_cols, i + 1)
        if panel == "images_per_id":
            counts = Counter(facts["images_per_id"].values())
            xs = sorted(counts)
            ax.bar(xs, [counts[x] for x in xs], color="#4c9aff")
            ax.set_xlabel("images of the ID")
            ax.set_ylabel("IDs")
            ax.set_title(
                f"Images per ID ({facts['ids']} IDs, "
                f"{len(facts['single_image_ids'])} with one image)"
            )
        elif panel == "keypoints":
            ax.hist(facts["keypoints_per_image"], bins=30, color="#4fc08d")
            ax.set_xlabel("keypoints of the image in the database")
            ax.set_ylabel("images")
            ax.set_title("Keypoints per image")
        elif panel == "own_id":
            shares = sorted(
                (own / n, animal_id, n)
                for animal_id, (n, own) in check["own_id"].items()
                if n
            )[:WORST_IDS]
            ax.barh(
                [f"{a} ({n})" for _, a, n in shares],
                [100 * s for s, _, _ in shares],
                color="#e3a84a",
            )
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.set_xlabel("% of its images predicted as the ID itself")
            ax.set_title(f"Lowest own-ID share (of {len(check['own_id'])} IDs)")
        elif panel == "pairs":
            pairs = check["pairs"][:TOP_PAIRS]
            ax.barh([f"{a} → {b}" for a, b, _ in pairs], [n for *_, n in pairs])
            ax.invert_yaxis()
            ax.set_xlabel("images")
            ax.set_title(
                f"Most-confused pairs ({check['mismatches']} mismatches of "
                f"{check['checked']} images)"
            )
        elif panel == "matrix":
            ids, matrix = confusion_matrix(check["pairs"])
            shown = np.where(matrix > 0, matrix, np.nan)
            image = ax.imshow(shown, cmap="viridis", interpolation="nearest")
            ax.set_xticks(range(len(ids)), ids, rotation=90, fontsize=7)
            ax.set_yticks(range(len(ids)), ids, fontsize=7)
            ax.set_xlabel("predicted ID")
            ax.set_ylabel("label")
            ax.set_title(f"Confusions ({len(ids)} IDs involved)")
            figure.colorbar(image, ax=ax, shrink=0.8)
        elif panel == "rounds":
            rounds = facts["rounds"]
            xs = [r["round"] for r in rounds]
            ax.plot(xs, [r["mismatches"] for r in rounds], "o-", label="mismatches")
            ax.plot(xs, [r["to_review"] for r in rounds], "o-", label="to review")
            ax.set_xticks(xs)
            ax.set_xlabel("round")
            ax.set_ylabel("images")
            ax.legend()
            ax.set_title("Mismatches per round")
        else:
            column = facts["extra_columns"][int(panel.split(":")[1])]
            _draw_column(ax, column)
        # Counts are whole numbers: no ticks between them
        if panel in ("images_per_id", "keypoints", "pairs", "rounds"):
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if panel in ("images_per_id", "rounds"):
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
    figure.tight_layout()
    stamp_figure(figure)
    path = Path(path)
    figure.savefig(path, dpi=100)
    return path


def _draw_column(ax, column: dict) -> None:
    """One extra column of the label table, by its kind."""
    title = f"Column {column['name']} ({column['filled']} filled)"
    if column["kind"] == KIND_NUMBER:
        ax.hist(column["values"], bins=30, color="#b79cff")
        ax.set_ylabel("images")
    elif column["kind"] == KIND_DATE:
        dates = pd.to_datetime(pd.Series(column["values"]))
        per_day = dates.dt.floor("D").value_counts().sort_index()
        ax.bar(per_day.index, per_day.to_numpy(), color="#b79cff")
        ax.set_ylabel("images per day")
        figure = ax.get_figure()
        figure.autofmt_xdate()
    else:
        counts = list(column["counts"].items())
        if len(counts) > MAX_CATEGORIES:
            rest = sum(n for _, n in counts[MAX_CATEGORIES - 1 :])
            counts = counts[: MAX_CATEGORIES - 1] + [("other", rest)]
        ax.barh([str(k) for k, _ in counts], [n for _, n in counts], color="#b79cff")
        ax.invert_yaxis()
        ax.set_xlabel("images")
    ax.set_title(title)


def write_overview(folder, facts: dict) -> tuple[Path, Path, Path]:
    """Write overview.json, overview.png and overview.txt into ``folder``;
    return their paths."""
    folder = Path(folder)
    json_path = folder / OVERVIEW_JSON
    json_path.write_text(json.dumps(facts, indent=1) + "\n", encoding="utf-8")
    png_path = plot_overview(facts, folder / OVERVIEW_PNG)
    txt_path = folder / OVERVIEW_TXT
    txt_path.write_text(format_overview(facts), encoding="utf-8")
    return json_path, png_path, txt_path


def read_overview(folder) -> dict | None:
    """The facts of overview.json in ``folder``; None if there is none."""
    path = Path(folder) / OVERVIEW_JSON
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
