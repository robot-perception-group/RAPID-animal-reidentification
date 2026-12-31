"""
Integration tests of the label check and its rounds and of "Search
again", on the small real-image subset with its database bundle:

- FalseTagFinder writes a run folder like RAPID's, with the overview
- the review's decisions are applied to a new bundle (the next round): the
  labels change, a removed image leaves the index, a kept label is confirmed
- a candidate ID removed in the review is left out of the image's search in
  the next round
- RAPID searches a query again without its removed candidate
"""

import csv
import json
import shutil

import pytest
import yaml

from rapid import RAPID, FalseTagFinder
from rapid.modules.bundle import load_bundle
from rapid.modules.corrections import CORRECTIONS_FILE, read_excluded
from rapid.review.decisions import (
    ACTION_ACCEPT,
    ACTION_KEEP,
    ACTION_REMOVE,
    record_decision,
    record_rejection,
)
from rapid.review.records import load_run
from rapid.review.session import ReviewSession

pytestmark = pytest.mark.integration


def _rows(run_dir):
    with open(run_dir / "predictions.csv", newline="") as f:
        return {r["query_image"]: r for r in csv.DictReader(f)}


@pytest.fixture
def db_copy(small_subset, tmp_path):
    """A copy of the database images: the programs write next to them."""
    folder = tmp_path / "db"
    shutil.copytree(small_subset.db_dir, folder)
    return folder


def _ftf(db_copy, small_bundle, tmp_path):
    cfg = {
        "db_imgs": str(db_copy),
        "db_bundle": str(small_bundle),
        "nr_kps": 150,
        "topN_ids_match": 10,
        "conf_score_limit": 500,
        "min_ratios_for_conf": 2,
        "seed": 42,
        "log_level": "WARNING",
    }
    path = tmp_path / "ftf.yaml"
    path.write_text(yaml.safe_dump(cfg))
    FalseTagFinder.main(path)
    (run_dir,) = (tmp_path / "saved_FalseTagFinder" / "runs").iterdir()
    return run_dir


def test_falsetagfinder_writes_a_run_folder_with_the_overview(
    db_copy, small_bundle, tmp_path
):
    run_dir = _ftf(db_copy, small_bundle, tmp_path)
    for name in (
        "predictions.csv",
        "matches.npz",
        "run.json",
        "summary.txt",
        "overview.png",
        "overview.txt",
        "overview.json",
    ):
        assert (run_dir / name).is_file(), name
    rows = _rows(run_dir)
    assert len(rows) == 16  # every database image, with its label as query_id
    facts = json.loads((run_dir / "run.json").read_text())
    assert facts["program"] == "FalseTagFinder"
    assert facts["rounds"][0]["round"] == 1
    mismatches = [r for r in rows.values() if r["predicted_id"] != r["query_id"]]
    assert facts["rounds"][0]["mismatches"] == len(mismatches)
    # the review opens it and shows the mismatches only
    session = ReviewSession(load_run(run_dir))
    assert {r.query_image for r in session.queue} == {
        r["query_image"] for r in mismatches
    }


def test_falsetagfinder_reads_only_the_images_missing_from_the_database(
    db_copy, tmp_path, monkeypatch
):
    """The database images' features come from the database; only an
    image the build left out is read again, so its row gives the real reason
    (here a blurred image with too few keypoints)."""
    import cv2

    img = cv2.imread(str(db_copy / "z1_left_img-0000001.jpg"))
    blurred = "z1_left_img-blurred.jpg"
    cv2.imwrite(str(db_copy / blurred), cv2.GaussianBlur(img, (0, 0), 61))
    read = []
    real_extract = FalseTagFinder.extract

    def spy(path, *args, **kwargs):
        read.append(str(path).replace("\\", "/").rsplit("/", 1)[-1])
        return real_extract(path, *args, **kwargs)

    # Only FalseTagFinder's own reads: build_db has its own name for extract
    monkeypatch.setattr(FalseTagFinder, "extract", spy)
    cfg = {
        "db_imgs": str(db_copy),
        "nr_kps": 150,
        "topN_ids_match": 10,
        "conf_score_limit": 500,
        "min_ratios_for_conf": 2,
        "seed": 42,
        "log_level": "WARNING",
    }
    path = tmp_path / "ftf.yaml"
    path.write_text(yaml.safe_dump(cfg))
    FalseTagFinder.main(path)
    (run_dir,) = (tmp_path / "saved_FalseTagFinder" / "runs").iterdir()

    assert read == [blurred]
    rows = _rows(run_dir)
    assert len(rows) == 17
    assert rows[blurred]["status"] == "skipped_few_keypoints"
    assert all(r["status"] == "identified" for n, r in rows.items() if n != blurred)


def test_next_round_applies_the_review(db_copy, small_bundle, tmp_path):
    run_dir = _ftf(db_copy, small_bundle, tmp_path)
    run = load_run(run_dir)
    records = [r for r in run.records if r.candidates]
    relabelled, kept, removed = records[0], records[1], records[2]
    other = next(c.id for c in relabelled.candidates if c.id != relabelled.query_id)
    record_decision(run, relabelled.query_image, ACTION_ACCEPT, other)
    # keep is a decision of the review screen on a mismatch; here on any image
    record_decision(run, kept.query_image, ACTION_KEEP, kept.query_id)
    record_decision(run, removed.query_image, ACTION_REMOVE)

    FalseTagFinder.main(corrections_from=run_dir)

    bundle_dir = tmp_path / "saved_FalseTagFinder" / "database_round2"
    bundle = load_bundle(bundle_dir)
    identity = dict(
        zip(bundle.labels["image_id"], bundle.labels["identity"], strict=True)
    )
    assert identity[relabelled.query_image] == other
    assert removed.query_image not in identity
    assert removed.query_image not in set(bundle.idx_map.image_ids)
    assert len(bundle.labels) == 15
    changes = (bundle_dir / CORRECTIONS_FILE).read_text().splitlines()
    assert len(changes) == 3  # header, relabel, remove
    confirmed = (bundle_dir / "confirmed.csv").read_text()
    assert kept.query_image in confirmed

    runs = sorted((tmp_path / "saved_FalseTagFinder" / "runs").iterdir())
    second = json.loads((runs[-1] / "run.json").read_text())
    assert [r["round"] for r in second["rounds"]] == [1, 2]
    assert second["paths"]["database_bundle"] == str(bundle_dir)
    assert len(_rows(runs[-1])) == 15


def test_next_round_leaves_out_the_removed_candidate(db_copy, small_bundle, tmp_path):
    run_dir = _ftf(db_copy, small_bundle, tmp_path)
    run = load_run(run_dir)
    record = next(r for r in run.records if r.candidates)
    removed = next(c.id for c in record.candidates if c.id != record.query_id)
    record_rejection(run, record.query_image, removed)

    FalseTagFinder.main(corrections_from=run_dir)

    bundle_dir = tmp_path / "saved_FalseTagFinder" / "database_round2"
    assert read_excluded(bundle_dir) == {record.query_image: (removed,)}
    runs = sorted((tmp_path / "saved_FalseTagFinder" / "runs").iterdir())
    second = json.loads((runs[-1] / "run.json").read_text())
    assert second["excluded_ids"] == {record.query_image: [removed]}
    row = _rows(runs[-1])[record.query_image]
    candidates = [row["predicted_id"]] + [
        v for k, v in row.items() if k.startswith("candidate")
    ]
    assert removed not in candidates
    # the other images are searched as before
    assert len(_rows(runs[-1])) == 16


@pytest.mark.parametrize("single_image", [False, True])
def test_search_again_leaves_out_the_removed_candidate(
    small_subset, small_bundle, tmp_path, single_image
):
    root = tmp_path / "data"
    shutil.copytree(small_subset.db_dir, root / "db")
    shutil.copytree(small_subset.query_dir, root / "query")
    query_images = root / "query"
    if single_image:
        query_images = sorted(query_images.iterdir())[0]
    cfg = {
        "q_imgs": str(query_images),
        "db_imgs": str(root / "db"),
        "db_bundle": str(small_bundle),
        "nr_kps": 150,
        "topN_ids_match": 10,
        "conf_score_limit": 500,
        "min_ratios_for_conf": 2,
        "viewpoint_enabled": False,
        "viewpoint_mismatch_threshold": 60,
        "seed": 42,
        "log_level": "WARNING",
    }
    path = tmp_path / "rapid.yaml"
    path.write_text(yaml.safe_dump(cfg))
    RAPID.main(path)
    (first,) = (root / "saved_RAPID" / "runs").iterdir()
    rows = _rows(first)
    query = sorted(rows)[0]
    predicted = rows[query]["predicted_id"]
    record_rejection(load_run(first), query, predicted)

    RAPID.main(search_again_from=first)

    second = next(d for d in (root / "saved_RAPID" / "runs").iterdir() if d != first)
    again = _rows(second)
    assert list(again) == [query]
    assert again[query]["predicted_id"] != predicted
    candidates = [again[query][f"candidate{i}"] for i in range(2, 6)]
    assert predicted not in candidates
    facts = json.loads((second / "run.json").read_text())
    assert facts["excluded_ids"] == {query: [predicted]}
    assert facts["search_again_of"] == str(first)
    # searching again from the new run keeps the earlier exclusion
    assert load_run(second).excluded == {query: (predicted,)}
