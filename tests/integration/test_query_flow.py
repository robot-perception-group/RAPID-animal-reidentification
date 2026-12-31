"""
Integration test of identifying ONE query image, step by step, exactly as the
loop in ``RAPID.main`` does it:

    Module-1 preproc -> Module-2 SIFT -> Module-3 similarity
    -> Module-4 inference (vote) -> Module-5 ratio + confidence

``pipeline.identify`` does these steps in one call; it is tested
against them in test_identify.py.
"""

import cv2
import numpy as np
import pytest

from rapid.modules.calc_similarity import (
    find_database_copy,
    similarity_w_idx_filtering,
)
from rapid.modules.img_processing import preproc
from rapid.modules.inference import (
    get_conf_score,
    get_weight_ratio,
    inference_w_confidence_scores,
)
from rapid.modules.utils import get_ids_from_filename

pytestmark = pytest.mark.integration


def _run_rapid(root, small_bundle, tmp_path, **extra_cfg):
    """Run RAPID.main on root/query against root/db, reusing the small
    database bundle. ``extra_cfg`` adds or overrides config keys (None: an
    empty setting, e.g. db_bundle=None builds the database). Returns the
    result rows by query name, the CSV path and the save folder."""
    import csv

    import yaml

    from rapid import RAPID

    cfg = {
        "q_imgs": str(root / "query"),
        "db_imgs": str(root / "db"),
        "db_bundle": str(small_bundle),
        "nr_kps": 150,
        "topN_ids_match": 10,
        "conf_score_limit": 500,
        "min_ratios_for_conf": 2,  # the small subset gives only ~16 ratios
        "viewpoint_enabled": False,
        "viewpoint_mismatch_threshold": 60,
        "seed": 42,
        "log_level": "WARNING",
        **{
            k: v if v is None or isinstance(v, bool) else str(v)
            for k, v in extra_cfg.items()
        },
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    RAPID.main(cfg_path)

    (run_dir,) = (root / "saved_RAPID" / "runs").iterdir()  # one folder per run
    csv_path = run_dir / "predictions.csv"
    with open(csv_path, newline="") as f:
        rows = {r["query_image"]: r for r in csv.DictReader(f)}
    return rows, csv_path, run_dir


def _search(img_name, desc, db):
    """The search of a RAPID query: the nearest database row of every
    descriptor, with no label and nothing excluded."""
    return similarity_w_idx_filtering(
        db["index"],
        db["idx_map"],
        "unknown",
        desc,
        img_name,
        idx_to_filter=[],
        k_for_knn=1,
        scenario="closed",
    )


def identify(img_path, db, sift, curves=None, top_n=10):
    """Test helper: the steps of the RAPID per-query pipeline, one by one.

    Returns (prediction, topN table, ratio, confidence or None).
    """
    img = preproc(str(img_path))
    kps, desc = sift.detectAndCompute(img, None)
    sim_df = _search(img_path.name, desc, db)
    pred, top = inference_w_confidence_scores(sim_df, n=top_n)
    ratio = get_weight_ratio(top)
    conf = None
    if curves is not None:
        conf = get_conf_score(curves[0], curves[2], ratio)
    return pred, top, ratio, conf


# `ids=` gives each parametrized run a readable name in the report.
@pytest.mark.parametrize(
    "query_name",
    [
        "z1_left_img-0000003.jpg",
        "z10_left_img-0000112.jpg",
        "z11_left_img-0000141.jpg",
        "z12_left_img-0000176.jpg",
    ],
    ids=["z1", "z10", "z11", "z12"],
)
def test_query_is_identified_correctly(query_name, small_db, small_subset, sift):
    # The query images are different frames of animals in the database, so
    # RAPID should name the right animal for each of them.
    _, true_id, _ = get_ids_from_filename(query_name)

    pred, top, ratio, _ = identify(small_subset.query_dir / query_name, small_db, sift)

    assert pred == true_id
    assert top["n1_animal_id"].iloc[0] == true_id
    assert 0 <= ratio < 1  # winner strictly ahead of the runner-up


def test_query_output_structure(small_db, small_subset, sift):
    _, top, _, _ = identify(
        small_subset.query_dir / "z11_left_img-0000141.jpg", small_db, sift
    )

    # At most 4 candidates exist in the subset; weights sorted and normalized.
    assert len(top) <= 4
    weights = top["weighted_ids"].to_numpy()
    assert np.all(np.diff(weights) <= 0)  # descending
    assert weights.sum() == pytest.approx(1.0)


def test_confidence_with_real_curves(small_db, small_subset, sift, tmp_path):
    # Build the confidence curves from the subset, then score a real query.
    from rapid.modules.db_analysis import KDE_curves, database_ratios

    ratios = database_ratios(
        str(small_subset.db_dir), 10, small_db["idx_map"], small_db["index"], n=500
    )
    # The small subset gives only ~16 ratios per curve, fewer than the
    # default min_ratios_for_conf: fit on what there is.
    curves = KDE_curves(
        ratios["closed_correct"],
        ratios["closed_false"],
        ratios["open"],
        tmp_path,
        min_ratios_for_conf=2,
    )

    *_, conf = identify(
        small_subset.query_dir / "z12_left_img-0000176.jpg", small_db, sift, curves
    )

    assert conf is not None and 0 <= conf <= 1


def test_query_that_is_also_in_database(small_db, small_subset, sift):
    # A query image that is also in the database matches its own keypoints at
    # distance 0. Regression test: those used to give weight
    # 1/0 = inf and NaN weights. RAPID now skips such a query before the vote;
    # the copy check must find it.
    duplicate = small_subset.db_dir / "z10_left_img-0000110.jpg"

    pred, top, _, _ = identify(duplicate, small_db, sift)

    assert pred == "z10"
    assert np.isfinite(top["weighted_ids"]).all()

    kps, desc = sift.detectAndCompute(preproc(str(duplicate)), None)
    sim_df = _search(duplicate.name, desc, small_db)
    assert find_database_copy(sim_df) == [(duplicate.name, "z10")]


def test_rapid_skips_query_with_too_few_keypoints(small_bundle, small_subset, tmp_path):
    """Regression test (confidence 1 from a single keypoint).

    A query with very few keypoints has very few votes; with one vote there is
    one candidate ID, ratio 0 and confidence 1. RAPID now skips every query with
    fewer than min_kps_ratio of nr_kps keypoints (by default 75 of 150), so such
    a query gets no prediction at all. The
    test query is a heavily blurred copy (about 10 keypoints): too little detail.
    Downscaling would not do, as preproc resizes every image to the same width.
    """
    import shutil

    root = tmp_path / "run"
    shutil.copytree(small_subset.db_dir, root / "db")
    shutil.copytree(small_subset.query_dir, root / "query")
    img = cv2.imread(str(root / "query" / "z1_left_img-0000003.jpg"))
    blurred = root / "query" / "z1_left_img-blurred.jpg"
    cv2.imwrite(str(blurred), cv2.GaussianBlur(img, (0, 0), 61))
    assert len(cv2.SIFT.create(nfeatures=150).detect(preproc(str(blurred)))) < 75

    rows, csv_path, run_dir = _run_rapid(root, small_bundle, tmp_path)

    # The skipped query is listed with its reason, but not identified
    identified = [name for name, r in rows.items() if r["status"] == "identified"]
    assert sorted(identified) == sorted(
        p.name for p in small_subset.query_dir.iterdir()
    )
    assert rows["z1_left_img-blurred.jpg"]["status"] == "skipped_few_keypoints"
    assert rows["z1_left_img-blurred.jpg"]["predicted_id"] == ""
    assert sum(r["same_ids"] != "" for r in rows.values()) == 4  # in the accuracy
    (log_path,) = (run_dir / "logs").glob("RAPID_*.log")
    log = log_path.read_text(encoding="utf-8")
    assert "Skipping query z1_left_img-blurred.jpg" in log
    assert "fewer than 75 keypoints" in log


def test_rapid_ignores_non_image_entries(small_bundle, small_subset, tmp_path):
    """Regression test (non-image files).

    Notes, system files and subfolders in the query folder used to crash the
    run, in the filename parsing or in the image reader. They are now ignored:
    no row in the results, every real query still identified.
    """
    import shutil

    root = tmp_path / "run"
    shutil.copytree(small_subset.db_dir, root / "db")
    shutil.copytree(small_subset.query_dir, root / "query")
    (root / "query" / "z1_my_notes.txt").write_text("not an image")
    (root / "query" / "Thumbs.db").write_bytes(b"\x00")
    (root / "query" / "z1_left_subfolder.jpg").mkdir()

    rows, _, _ = _run_rapid(root, small_bundle, tmp_path)

    assert sorted(rows) == sorted(p.name for p in small_subset.query_dir.iterdir())
    assert all(r["status"] == "identified" for r in rows.values())


def test_rapid_skips_unreadable_query(small_bundle, small_subset, tmp_path):
    """Regression test (unreadable images).

    A corrupt query used to stop the whole run. It is now listed in the results
    with status skipped_unreadable, not counted in the accuracy, and every other
    query is still identified.
    """
    import shutil

    root = tmp_path / "run"
    shutil.copytree(small_subset.db_dir, root / "db")
    shutil.copytree(small_subset.query_dir, root / "query")
    (root / "query" / "z1_left_broken.jpg").write_bytes(b"not a jpeg")

    rows, csv_path, _ = _run_rapid(root, small_bundle, tmp_path)

    assert rows["z1_left_broken.jpg"]["status"] == "skipped_unreadable"
    assert rows["z1_left_broken.jpg"]["predicted_id"] == ""
    identified = [name for name, r in rows.items() if r["status"] == "identified"]
    assert sorted(identified) == sorted(
        p.name for p in small_subset.query_dir.iterdir()
    )
    # the skipped query is not in the accuracy
    assert sum(r["same_ids"] != "" for r in rows.values()) == len(identified)


def test_rapid_identifies_unlabelled_queries_without_counting_them(
    small_bundle, small_subset, tmp_path
):
    """A query filename without <id>_<viewpoint>_<rest> used to stop the
    whole run (ValueError). It is identified now (prediction and confidence),
    but left out of the accuracy and the query count."""
    import shutil

    root = tmp_path / "run"
    shutil.copytree(small_subset.db_dir, root / "db")
    shutil.copytree(small_subset.query_dir, root / "query")
    labelled = sorted(p.name for p in small_subset.query_dir.iterdir())
    shutil.copy(root / "query" / labelled[0], root / "query" / "query0001.jpg")

    rows, csv_path, run_dir = _run_rapid(root, small_bundle, tmp_path)

    unlabelled = rows["query0001.jpg"]
    assert unlabelled["status"] == "identified"
    assert unlabelled["query_id"] == "unknown"
    assert unlabelled["predicted_id"] == rows[labelled[0]]["predicted_id"]
    assert unlabelled["confidence"] != ""
    assert unlabelled["same_ids"] == ""
    # same accuracy and count as the labelled queries alone (all 4 correct)
    (log_path,) = (run_dir / "logs").glob("RAPID_*.log")
    log = log_path.read_text(encoding="utf-8")
    assert f"top-1 accuracy 100.0% ({len(labelled)} of {len(labelled)} labelled" in log
    assert "1 unlabelled, left out of the accuracy" in log


def test_rapid_with_label_tables_gives_the_filename_results(
    small_bundle, small_subset, tmp_path
):
    """With label tables, RAPID reads IDs from them, not from the
    filenames. The queries are moved to subfolders under new names (their IDs
    are only in the table); the predictions must equal the filename run."""
    import shutil

    import pandas as pd

    from rapid.modules.labels import labels_from_filenames

    plain = tmp_path / "plain"
    shutil.copytree(small_subset.db_dir, plain / "db")
    shutil.copytree(small_subset.query_dir, plain / "query")
    plain_rows, _, _ = _run_rapid(plain, small_bundle, tmp_path)

    tabled = tmp_path / "tabled"
    shutil.copytree(small_subset.db_dir, tabled / "db")
    db_csv = tabled / "db_labels.csv"
    labels_from_filenames(tabled / "db").to_csv(db_csv, index=False)

    q_rows, new_id_of = [], {}
    for i, src in enumerate(sorted(small_subset.query_dir.iterdir())):
        identity = src.name.split("_")[0]
        rel = f"cam{i % 2}/photo{i}.jpg"
        (tabled / "query" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, tabled / "query" / rel)
        q_rows.append({"image_id": f"q{i}", "identity": identity, "path": rel})
        new_id_of[src.name] = f"q{i}"
    q_csv = tabled / "q_labels.csv"
    pd.DataFrame(q_rows).to_csv(q_csv, index=False)

    # db_bundle=None: the database is built from the table, not loaded
    tabled_rows, _, _ = _run_rapid(
        tabled, small_bundle, tmp_path, db_labels=db_csv, q_labels=q_csv, db_bundle=None
    )

    assert sorted(tabled_rows) == sorted(new_id_of.values())
    for name, plain_row in plain_rows.items():
        tabled_row = tabled_rows[new_id_of[name]]
        for column in (
            "query_id",
            "predicted_id",
            "confidence",
            "candidate2",
            "nr_images1",
            "images1",
            "images2",
        ):
            assert tabled_row[column] == plain_row[column], (name, column)
        # path is the one from the table, relative to the query folder
        assert tabled_row["query_path"] == next(
            r["path"] for r in q_rows if r["image_id"] == new_id_of[name]
        )


@pytest.mark.parametrize("with_table", [False, True])
def test_rapid_identifies_a_single_image_as_in_its_folder(
    small_bundle, small_subset, tmp_path, with_table
):
    """q_imgs can be one image: only it is identified, with the result of a
    run on its folder, and run.json names the folder, where the review and a
    search again look for the image."""
    import json
    import shutil

    from rapid.modules.labels import labels_from_filenames
    from rapid.review.records import load_run

    roots = tmp_path / "folder", tmp_path / "single"
    for root in roots:
        shutil.copytree(small_subset.db_dir, root / "db")
        shutil.copytree(small_subset.query_dir, root / "query")
    folder_rows, _, _ = _run_rapid(roots[0], small_bundle, tmp_path)
    name = next(n for n, r in folder_rows.items() if r["status"] == "identified")
    query = roots[1] / "query"
    table = None
    if with_table:
        table = tmp_path / "q_labels.csv"
        labels_from_filenames(query).to_csv(table, index=False)

    extra = {"q_labels": table} if with_table else {}
    rows, _, run_dir = _run_rapid(
        roots[1], small_bundle, tmp_path, q_imgs=query / name, **extra
    )

    assert rows == {name: folder_rows[name]}
    facts = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert facts["paths"]["query_folder"] == str(query)
    run = load_run(run_dir)
    assert (run.query_folder / run.records[0].query_path).is_file()


@pytest.mark.parametrize(
    "tool, key", [("RAPID", "q_imgs"), ("RAPID", "db_imgs"), ("FTF", "db_imgs")]
)
def test_missing_image_folder_stops_before_creating_anything(tmp_path, tool, key):
    """Regression test (missing paths).

    A wrong q_imgs / db_imgs path gave a raw error from os.listdir, after the
    save folder (and the folders leading to it) had been created next to the
    wrong db_imgs. The run now stops first, naming the config setting.
    """
    import yaml

    from rapid import RAPID, FalseTagFinder

    (tmp_path / "imgs").mkdir()
    cfg = {"q_imgs": str(tmp_path / "imgs"), "db_imgs": str(tmp_path / "imgs")}
    cfg[key] = str(tmp_path / "typo" / "imgs")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    main = RAPID.main if tool == "RAPID" else FalseTagFinder.main
    with pytest.raises(FileNotFoundError, match=f"'{key}'"):
        main(cfg_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cfg.yaml", "imgs"]


def test_rapid_stops_when_database_extension_is_switched_on(
    small_bundle, small_subset, tmp_path
):
    """extend_db_while_proc of RAPID 2.0 is refused, because it overwrote the
    saved database files. A config that still switches it on stops the run
    with a clear message instead of ignoring it."""
    import shutil

    root = tmp_path / "run"
    shutil.copytree(small_subset.db_dir, root / "db")
    shutil.copytree(small_subset.query_dir, root / "query")

    with pytest.raises(ValueError, match="extend_db_while_proc"):
        _run_rapid(root, small_bundle, tmp_path, extend_db_while_proc=True)
    assert not list((root / "saved_RAPID").rglob("predictions.csv"))


def test_rapid_warns_about_an_id_whose_database_images_were_all_skipped(
    small_bundle, small_subset, tmp_path
):
    """When every database image of an ID is skipped (here all
    unreadable), the ID is missing from the database and its queries are
    always wrong. The log, summary.txt and run.json say so."""
    import json
    import shutil

    root = tmp_path / "run"
    shutil.copytree(small_subset.db_dir, root / "db")
    shutil.copytree(small_subset.query_dir, root / "query")
    z11_images = sorted((root / "db").glob("z11_*.jpg"))
    for path in z11_images:
        path.write_bytes(b"not a jpeg")

    # db_bundle=None: the database is built from root/db, without z11
    rows, _, run_dir = _run_rapid(root, small_bundle, tmp_path, db_bundle=None)

    assert rows["z11_left_img-0000141.jpg"]["same_ids"] == "False"
    facts = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert facts["missing_ids"] == [
        {"id": "z11", "database_images": len(z11_images), "queries": 1}
    ]
    expected = f"z11 ({len(z11_images)} database images, 1 queries)"
    assert expected in (run_dir / "summary.txt").read_text(encoding="utf-8")
    (log_path,) = (run_dir / "logs").glob("RAPID_*.log")
    assert expected in log_path.read_text(encoding="utf-8")


def _subset_with_a_database_copy(small_subset, tmp_path):
    """The small subset with one more query: a renamed copy of a database
    image, which RAPID skips as already in the database."""
    import shutil

    root = tmp_path / "run"
    shutil.copytree(small_subset.db_dir, root / "db")
    shutil.copytree(small_subset.query_dir, root / "query")
    original = sorted(p.name for p in (root / "db").iterdir())[0]
    copy_name = "z1_left_copy-0000001.jpg"
    shutil.copy2(root / "db" / original, root / "query" / copy_name)
    return root, copy_name, original


def test_rapid_writes_the_matches_behind_its_predictions(
    small_bundle, small_subset, tmp_path
):
    """matches.npz holds the matches of every identified query and
    of every database copy, and they are the ones the predictions came from:
    summing the weights per ID gives the vote shares of predictions.csv."""
    from rapid.modules.matches_file import read_matches

    root, copy_name, original = _subset_with_a_database_copy(small_subset, tmp_path)
    rows, _, run_dir = _run_rapid(root, small_bundle, tmp_path)
    matches = read_matches(run_dir)

    assert set(matches["query_image"]) == set(rows)  # the 4 queries and the copy
    for name, row in rows.items():
        of_query = matches[matches["query_image"] == name]
        assert set(of_query["query_path"]) == {row["query_path"]}
        if row["status"] != "identified":
            continue
        # One match per keypoint (SIFT can give a few more than nr_kps)
        assert len(of_query) == int(row["nr_keypoints"]), name
        votes = of_query.groupby("db_id")["weight"].sum() / of_query["weight"].sum()
        assert votes.idxmax() == row["predicted_id"]
        assert votes.max() == pytest.approx(float(row["weight1"]), rel=1e-12)
        # The prediction's database images, as listed in predictions.csv
        images = of_query.loc[of_query["db_id"] == row["predicted_id"], "db_path"]
        assert set(images) == set(row["images1"].split(";"))

    # The copy matched only the image it is a copy of, at distance 0
    of_copy = matches[matches["query_image"] == copy_name]
    assert rows[copy_name]["status"] == "skipped_in_database"
    assert len(of_copy) >= 150
    assert set(of_copy["db_image"]) == {original}
    assert (of_copy["distance"] == 0).all()


def test_rapid_writes_no_matches_file_when_switched_off(
    small_bundle, small_subset, tmp_path
):
    import shutil

    root = tmp_path / "run"
    shutil.copytree(small_subset.db_dir, root / "db")
    shutil.copytree(small_subset.query_dir, root / "query")

    rows, _, run_dir = _run_rapid(root, small_bundle, tmp_path, save_matches=False)

    assert len(rows) == 4  # the run itself is unchanged
    assert not (run_dir / "matches.npz").exists()


def test_exported_review_labels_are_a_label_table_of_the_query_folder(
    small_bundle, small_subset, tmp_path
):
    """The labels decided in a review of a real run folder are
    exported as a label table that loads against the query folder,
    so it can be given as q_labels or go into the next database build."""
    from rapid.modules.labels import load_label_table
    from rapid.review.decisions import (
        ACTION_ACCEPT,
        ACTION_NEW,
        ACTION_UNSURE,
        export_labels,
        record_decision,
    )
    from rapid.review.records import load_run

    root, copy_name, _ = _subset_with_a_database_copy(small_subset, tmp_path)
    _, _, run_dir = _run_rapid(root, small_bundle, tmp_path, save_matches=False)
    run = load_run(run_dir)
    accepted, new, unsure, undecided = (r for r in run.records if r.needs_decision)
    record_decision(run, accepted.query_image, ACTION_ACCEPT, accepted.predicted_id)
    record_decision(run, new.query_image, ACTION_NEW, "007")
    record_decision(run, unsure.query_image, ACTION_UNSURE)

    out_path = tmp_path / "reviewed_labels.csv"
    count = export_labels(load_run(run_dir), out_path)  # as after a restart
    table = load_label_table(out_path, root / "query")

    assert count == 2
    assert table.to_dict("records") == [
        {
            "image_id": accepted.query_image,
            "identity": accepted.predicted_id,
            "path": accepted.query_path,
        },
        {"image_id": new.query_image, "identity": "007", "path": new.query_path},
    ]
    assert undecided.query_image not in set(table["image_id"])
    assert copy_name not in set(table["image_id"])


def test_review_screen_opens_a_real_run_folder(
    small_bundle, small_subset, tmp_path, monkeypatch
):
    """The review's session and window on a run
    folder RAPID wrote: the real images are drawn in colour with their
    matches, and an action is in the decisions log of that folder."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")  # no window on the screen
    pytest.importorskip("PySide6", reason="needs the GUI install: rapid[gui]")
    from PySide6.QtWidgets import QApplication

    from rapid.gui.review_window import ReviewWindow
    from rapid.review.decisions import read_decisions
    from rapid.review.records import load_run
    from rapid.review.session import ReviewSession

    root, _, _ = _subset_with_a_database_copy(small_subset, tmp_path)
    _, _, run_dir = _run_rapid(root, small_bundle, tmp_path)
    app = QApplication.instance() or QApplication([])
    session = ReviewSession(load_run(run_dir))
    window = ReviewWindow(session)
    window.show()
    app.processEvents()

    record = session.record
    assert len(session.queue) == 4
    assert session.not_reviewed == {"skipped_in_database": 1}  # the copy
    assert window.canvas.view is not None, window.canvas.message
    # the query next to the prediction's image with the most votes
    assert window.canvas.view.db_rect is not None
    assert session.selected_image == session.candidates[0].images[0]
    assert session.db_image(session.selected_image).ndim == 3  # in colour
    # that image has matches of the query
    assert session.image_counts()[0][0][0] > 0
    # every image of every shown candidate is a small image on its card
    window.load_thumbs()
    assert len(window.shown_cards) == len(session.candidates)
    for card, candidate in zip(window.shown_cards, session.candidates, strict=True):
        assert len(card.shown_thumbs) == len(candidate.images)
        assert all(thumb.has_image for thumb in card.shown_thumbs)

    window.accept(0)

    decision = read_decisions(session.run)[record.query_image]
    assert decision.chosen_id == record.predicted_id
    assert (run_dir / "decisions.csv").is_file()
    window.close()


def test_start_screen_runs_rapid_and_offers_the_review(
    small_bundle, small_subset, tmp_path, monkeypatch
):
    """ "Identify" on the start screen runs the real RAPID command as a process
    on the form's config, shows its output and offers the review of the run
    folder it wrote. The review knows every ID of the database from the bundle
    of the run."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")  # no window on the screen
    pytest.importorskip("PySide6", reason="needs the GUI install: rapid[gui]")
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from rapid.gui.main_window import MainWindow
    from rapid.gui.start_window import StartWindow

    root, _, _ = _subset_with_a_database_copy(small_subset, tmp_path)
    app = QApplication.instance() or QApplication([])
    window = StartWindow()
    main = MainWindow(window)
    warnings = []
    monkeypatch.setattr(window, "show_warning", warnings.append)
    main.show()
    window.set_value("q_imgs", str(root / "query"))
    window.set_value("db_imgs", str(root / "db"))
    window.set_value("db_bundle", str(small_bundle))
    window.set_value("min_ratios_for_conf", 2)  # the small subset: ~16 ratios

    window.start_button.click()
    waited = 0
    while window.running and waited < 180_000:
        QTest.qWait(50)
        waited += 50
    app.processEvents()

    log = window.log_view.toPlainText()
    assert not window.running, log
    assert warnings == [], log
    (run_dir,) = (root / "saved_RAPID" / "runs").iterdir()
    assert window.run_dir == run_dir
    # the log lines of the run, and its progress bar in its last state
    assert f"Predictions saved to {run_dir / 'predictions.csv'}" in log
    assert log.count("Processing query images") == 1 and "5/5" in log
    assert main.pages == [window]  # the review does not open by itself
    window.finished_box.open_button.click()
    _, review = main.pages
    session = review.session
    assert session.run.run_dir == run_dir
    assert len(session.queue) == 4
    assert session.not_reviewed == {"skipped_in_database": 1}  # the copy
    assert review.canvas.view is not None, review.canvas.message
    assert session.run.database_ids == frozenset({"z1", "z10", "z11", "z12"})
    main.close()
