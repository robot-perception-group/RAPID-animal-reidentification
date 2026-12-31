"""
End-to-end (E2E) tests for the RAPID program.

E2E test = run the whole program like a user would (config file in, files out)
and check only the OUTPUTS, not the internals. Uses the RAPID demo
(data/demo/rapid_demo: 72 database images, 26 queries; one query shows an
animal that is not in the database and is unlabelled, one is a copy of a
database image and is skipped).

These tests are SKIPPED by a plain `pytest` run. Run them with:
    pytest -m e2e

Runs are deterministic (fixed seed, sorted file order), so the predictions are
compared exactly with tests/e2e/expected/rapid_predictions.csv. To update that
file after an intended change, see the comment at the top of conftest.py.
"""

import csv
import json
from pathlib import Path

import pytest

from rapid import RAPID
from rapid.modules.search_index import resolve_search

pytestmark = pytest.mark.e2e

# Columns compared with the expected file. The predicted ID must match exactly;
# the confidence within half a percentage point, which absorbs the float
# differences of another machine (seen up to 5e-5), not a real change.
COMPARED_FIELDS = ["query_image", "predicted_id", "confidence"]
CONFIDENCE_TOLERANCE = 0.005

# Candidates written per query: topN_ids_match of the run (RAPID_DEFAULTS)
NR_CANDIDATES = 10

EXPECTED_OUTPUTS = [
    "database/descriptors.npy",
    "database/rows.npz",
    "database/labels.csv",
    "database/ratios.npz",
    "database/curves.npz",
    "database/manifest.json",
    "database/confidence_score_hist_and_kde.png",
]


def identified(rows):
    """The rows of the identified queries (not skipped)."""
    return [r for r in rows if r["status"] == "identified"]


def labelled(rows):
    """The identified rows with a label: the ones the accuracy counts."""
    return [r for r in identified(rows) if r["query_id"] != "unknown"]


def read_results(run_dir: Path):
    """The run's predictions.csv; return (path, rows)."""
    csv_path = run_dir / "predictions.csv"
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    return csv_path, rows


@pytest.fixture(scope="module")
def first_run(full_demo_copy, write_config):
    """Run RAPID once on the full demo, building everything from scratch.

    scope="module": the (slow) run happens once and all tests in this file
    inspect its outputs.
    """
    cfg = write_config(
        full_demo_copy / "config_RAPID.yaml",
        "rapid",
        q_imgs=full_demo_copy / "query",
        db_imgs=full_demo_copy / "database",
    )
    RAPID.main(config_path=cfg)

    save_dir = full_demo_copy / "saved_RAPID"
    # One folder per run; the cached second run below adds its own.
    (run_dir,) = (save_dir / "runs").iterdir()
    csv_path, rows = read_results(run_dir)
    logs = list((run_dir / "logs").glob("RAPID_*.log"))
    assert len(logs) == 1, logs
    return {
        "save_dir": save_dir,
        "run_dir": run_dir,
        "csv_path": csv_path,
        "rows": rows,
        "log": logs[0],
    }


# =============================================================================
# Output files and CSV format
# =============================================================================


def test_all_output_files_exist(first_run):
    for name in EXPECTED_OUTPUTS:
        assert (first_run["save_dir"] / name).is_file(), f"missing output: {name}"


def test_matches_file_has_the_matches_of_every_query_with_matches(first_run):
    """One row per keypoint for every identified query and every
    database copy; skipped queries without matches have none."""
    from rapid.modules.matches_file import read_matches

    matches = read_matches(first_run["run_dir"])
    with_matches = {
        r["query_image"]
        for r in first_run["rows"]
        if r["status"] in ("identified", "skipped_in_database")
    }
    assert set(matches["query_image"]) == with_matches
    # One match per keypoint (SIFT can give a few more than nr_kps)
    per_query = matches.groupby("query_image").size()
    for row in first_run["rows"]:
        if row["status"] == "identified":
            assert per_query[row["query_image"]] == int(row["nr_keypoints"])


def test_run_folder_loads_as_review_records(first_run, full_demo_copy):
    """The review loader reads the run folder RAPID wrote: one
    record per query, the counts of run.json, and the matches of every query
    that has them."""
    from rapid.review.records import load_run

    run = load_run(first_run["run_dir"])
    facts = json.loads((first_run["run_dir"] / "run.json").read_text())

    assert run.program == "RAPID"
    assert run.query_folder == full_demo_copy / "query"
    assert run.db_folder == full_demo_copy / "database"
    assert run.has_matches
    assert [r.query_image for r in run.records] == [
        row["query_image"] for row in first_run["rows"]
    ]
    assert sum(r.needs_decision for r in run.records) == facts["queries"]["identified"]
    for status, count in facts["queries"]["skipped"].items():
        assert sum(r.status == status for r in run.records) == count

    for record, row in zip(run.records, first_run["rows"], strict=True):
        assert record.predicted_id == row["predicted_id"]
        if record.needs_decision:
            assert len(record.matches) == int(row["nr_keypoints"])
            # Every image a candidate lists is a file of the database folder
            for candidate in record.candidates:
                assert candidate.images
                for image in candidate.images:
                    assert (run.db_folder / image).is_file()
        else:
            assert record.candidates == ()
        assert (run.query_folder / record.query_path).is_file()


def test_outputs_do_not_pollute_input_folders(full_demo_copy):
    # Results go to saved_RAPID/, never into the image folders themselves.
    for folder in ["database", "query"]:
        suffixes = {p.suffix.lower() for p in (full_demo_copy / folder).iterdir()}
        assert suffixes == {".jpg"}, folder


def test_one_csv_row_per_query_image(first_run, full_demo_copy):
    n_queries = len(list((full_demo_copy / "query").iterdir()))
    assert len(first_run["rows"]) == n_queries
    assert {r["query_image"] for r in first_run["rows"]} == {
        p.name for p in (full_demo_copy / "query").iterdir()
    }


def test_unlabelled_query_and_database_copy(first_run):
    rows = {r["query_image"]: r for r in first_run["rows"]}
    # An animal not in the database, without a label: identified, no accuracy
    unknown = rows["unknown_left_img1.jpg"]
    assert unknown["status"] == "identified"
    assert unknown["query_id"] == "unknown" and unknown["same_ids"] == ""
    # A copy of a database image: skipped, with the image it copies
    copy = rows["zebra12_left_img1.jpg"]
    assert copy["status"] == "skipped_in_database"
    assert copy["predicted_id"] == "" and copy["confidence"] == ""
    assert copy["copy_of"] == "zebra12_left_img1.jpg (ID zebra12)"


def test_csv_columns_and_values(first_run, full_demo_copy):
    db_dir = full_demo_copy / "database"
    # One column group per candidate, as many as topN_ids_match
    columns = first_run["rows"][0].keys()
    assert f"candidate{NR_CANDIDATES}" in columns
    assert f"candidate{NR_CANDIDATES + 1}" not in columns
    for r in identified(first_run["rows"]):
        # With filename labels, query_image and query_path are the filename,
        # and query_id is its animal part.
        assert r["query_path"] == r["query_image"]
        assert r["query_id"] == r["query_image"].split("_")[0]
        # Confidence must be a real number in [0, 1] (catches NaN too, because
        # every comparison with NaN is False).
        conf = float(r["confidence"])
        assert 0.0 <= conf <= 1.0, r["query_image"]
        # same_ids must agree with the two ID columns; empty without a label.
        if r["query_id"] == "unknown":
            assert r["same_ids"] == ""
        else:
            assert r["same_ids"] == str(r["query_id"] == r["predicted_id"])
        # Weights are vote shares, best first.
        weights = [
            float(r[f"weight{i}"])
            for i in range(1, NR_CANDIDATES + 1)
            if r[f"weight{i}"]
        ]
        assert weights == sorted(weights, reverse=True)
        assert 0 < sum(weights) <= 1 + 1e-9
        others = [r[f"candidate{i}"] for i in range(2, NR_CANDIDATES + 1)]
        assert r["predicted_id"] not in others
        assert 0.0 <= float(r["weight_ratio"]) <= 1.0
        # at least nr_kps (fewer are skipped); SIFT can return a few more on ties
        assert int(r["nr_keypoints"]) >= 150
        # Each candidate's cell lists its database images that got votes (at
        # least one, since it got votes): existing files of that ID, no repeats
        candidates = [r["predicted_id"]] + others
        for i, candidate in enumerate(candidates, start=1):
            images = r[f"images{i}"].split(";") if r[f"images{i}"] else []
            assert bool(images) == bool(candidate), (r["query_image"], i)
            assert len(images) == len(set(images))
            # nr_images is the number of images in the next cell
            assert r[f"nr_images{i}"] == (str(len(images)) if candidate else "")
            for image in images:
                assert (db_dir / image).is_file(), image
                assert image.split("_")[0] == candidate, (r["query_image"], image)
        # No viewpoint columns when viewpoint estimation is off
        assert "query_viewpoint" not in r


def test_log_reports_accuracy_with_one_decimal(first_run):
    rows = labelled(first_run["rows"])
    n_correct = sum(r["same_ids"] == "True" for r in rows)
    acc = 100 * n_correct / len(rows)
    text = first_run["log"].read_text(encoding="utf-8")
    assert f"top-1 accuracy {acc:.1f}% ({n_correct} of {len(rows)} labelled" in text


def test_run_json_and_summary_agree_with_the_predictions(first_run, full_demo_copy):
    # run.json for programs, summary.txt for people, next to the CSV
    run_dir, all_rows = first_run["run_dir"], first_run["rows"]
    rows = labelled(all_rows)
    facts = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))

    n_correct = sum(r["same_ids"] == "True" for r in rows)
    in_top5 = sum(
        r["query_id"] in [r["predicted_id"]] + [r[f"candidate{i}"] for i in range(2, 6)]
        for r in rows
    )
    assert facts["accuracy"]["labelled_queries"] == len(rows)
    assert facts["accuracy"]["top1"] == pytest.approx(n_correct / len(rows))
    assert facts["accuracy"]["top5"] == pytest.approx(in_top5 / len(rows))
    assert facts["queries"]["total"] == len(all_rows)
    assert facts["queries"]["identified"] == len(identified(all_rows))
    assert facts["queries"]["unlabelled"] == len(identified(all_rows)) - len(rows)
    assert facts["queries"]["skipped"]["skipped_in_database"] == 1
    assert sum(facts["images_per_predicted_id"].values()) == len(identified(all_rows))
    # The paths a review on another computer needs
    paths = facts["paths"]
    assert Path(paths["query_folder"]) == full_demo_copy / "query"
    assert Path(paths["database_bundle"]) == first_run["save_dir"] / "database"
    assert (run_dir / paths["predictions"]).is_file()
    assert run_dir / paths["log"] == first_run["log"]
    assert facts["config"]["seed"] == 42 and facts["versions"]["rapid"]

    summary = (run_dir / "summary.txt").read_text(encoding="utf-8")
    assert f"Accuracy: top-1 {100 * n_correct / len(rows):.1f}%" in summary
    assert f"({len(rows)} labelled queries)" in summary
    assert f"({len(all_rows)} images)" in summary


def test_run_log_traces_every_query(first_run):
    # The log must allow tracing each CSV row back: one "Query <file>:" line per
    # query, with the same prediction as in the CSV.
    text = first_run["log"].read_text(encoding="utf-8")
    assert "Config file:" in text and "config nr_kps = 150" in text
    for r in identified(first_run["rows"]):
        line = next(
            (ln for ln in text.splitlines() if f"| Query {r['query_image']}:" in ln),
            None,
        )
        assert line is not None, f"no log line for {r['query_image']}"
        assert f"predicted_ID={r['predicted_id']} " in line
    assert "Run failed" not in text


def test_the_run_says_which_search_it_used(first_run):
    # In the log, summary.txt and run.json; one warning if annoy did not load
    run_dir = first_run["run_dir"]
    log = first_run["log"].read_text(encoding="utf-8")
    summary = (run_dir / "summary.txt").read_text(encoding="utf-8")
    facts = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    manifest = json.loads(
        (first_run["save_dir"] / "database" / "manifest.json").read_text("utf-8")
    )

    used = resolve_search()
    assert facts["search"]["used"] == manifest["search"] == used
    if used == "annoy":
        assert "default search" not in log + summary
        assert facts["search"]["annoy_error"] is None
    else:
        assert log.count("RAPID's default search (annoy) cannot be used") == 1
        assert "Search:   exact (default search annoy not available: " in summary
        # The technical error is for the log file and run.json only
        assert facts["search"]["annoy_error"] in log
        assert facts["search"]["annoy_error"] not in summary


# =============================================================================
# Exact results (regression guard)
# =============================================================================


def test_predictions_match_expected(first_run, expected_rows):
    rows = identified(first_run["rows"])
    expected = expected_rows("rapid_predictions.csv", rows, COMPARED_FIELDS)

    got = {r["query_image"]: r for r in rows}
    assert set(got) == {e["query_image"] for e in expected}
    # Collect every difference first, so one failure lists all changed queries.
    changed = []
    for e in expected:
        g = got[e["query_image"]]
        g_conf, e_conf = float(g["confidence"]), float(e["confidence"])
        if (
            g["predicted_id"] != e["predicted_id"]
            or abs(g_conf - e_conf) > CONFIDENCE_TOLERANCE
        ):
            changed.append(
                f"{e['query_image']}: expected {e['predicted_id']} ({e_conf:.4f}), "
                f"got {g['predicted_id']} ({g_conf:.4f})"
            )
    assert not changed, f"{len(changed)} prediction(s) changed:\n" + "\n".join(changed)


def test_run_log_records_the_seed(first_run):
    text = first_run["log"].read_text(encoding="utf-8")
    assert "Random seed: 42" in text
    assert "seed=42" in text  # the index build line


def test_correct_predictions_are_more_confident(first_run):
    # Confidence should mean something: on average, correct predictions must
    # score higher than wrong ones (skipped if there are no wrong ones).
    rows = labelled(first_run["rows"])
    right = [float(r["confidence"]) for r in rows if r["same_ids"] == "True"]
    wrong = [float(r["confidence"]) for r in rows if r["same_ids"] != "True"]
    if not wrong:
        pytest.skip("no wrong predictions to compare against")
    assert sum(right) / len(right) > sum(wrong) / len(wrong)


# =============================================================================
# Second run re-using the saved database bundle (db_bundle)
# =============================================================================


def test_cached_second_run_gives_same_predictions(
    first_run, full_demo_copy, write_config
):
    save_dir = first_run["save_dir"]
    index_file = save_dir / "database" / "descriptors.npy"
    mtime_before = index_file.stat().st_mtime_ns
    plot_file = save_dir / "database" / "confidence_score_hist_and_kde.png"
    plot_mtime_before = plot_file.stat().st_mtime_ns

    cfg = write_config(
        full_demo_copy / "config_RAPID_cached.yaml",
        "rapid",
        q_imgs=full_demo_copy / "query",
        db_imgs=full_demo_copy / "database",
        db_bundle=save_dir / "database",
    )
    RAPID.main(config_path=cfg)

    # The second run gets its own folder; the first run's results stay as they are
    (second_dir,) = set((save_dir / "runs").iterdir()) - {first_run["run_dir"]}
    assert first_run["csv_path"].is_file()
    _, rows = read_results(second_dir)
    # Same index file, same curves -> identical results, query by query.
    first = {r["query_image"]: r for r in first_run["rows"]}
    for r in rows:
        assert r["predicted_id"] == first[r["query_image"]]["predicted_id"]
        assert r["confidence"] == first[r["query_image"]]["confidence"]
    # The database was loaded, not rebuilt (file not rewritten), and its plot
    # was not drawn again
    assert index_file.stat().st_mtime_ns == mtime_before
    assert plot_file.stat().st_mtime_ns == plot_mtime_before
    assert not list(save_dir.glob("confidence_score_hist_and_kde.*"))
    # run.json names the bundle that was loaded
    facts = json.loads((second_dir / "run.json").read_text(encoding="utf-8"))
    assert Path(facts["paths"]["database_bundle"]) == save_dir / "database"
