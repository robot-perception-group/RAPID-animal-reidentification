"""
GUI tests of the label check and of "Search again": the
FalseTagFinder choice of the start screen, the overview window, the review
screen of a FalseTagFinder run, and the search-again button of a RAPID run.
The screens are pages of one window.

They need the GUI install (``rapid[gui]``) and the demo data; Qt draws
offscreen. The run folders are real: FalseTagFinder and RAPID run once on the
small subset (a few seconds).
"""

import os
import shutil
import sys

import pytest
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6", reason="needs the GUI install: rapid[gui]")

from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rapid import RAPID, FalseTagFinder  # noqa: E402
from rapid.gui.main_window import MainWindow  # noqa: E402
from rapid.gui.overview_window import OverviewWindow, matrix_colors  # noqa: E402
from rapid.gui.review_window import ReviewWindow  # noqa: E402
from rapid.gui.start_window import StartWindow  # noqa: E402
from rapid.modules.run_form import (  # noqa: E402
    DB_FOLDER,
    FTF_FIELDS,
    MODE_FTF,
    MODE_REVIEW,
    RUN_DIR,
    fields_of,
)
from rapid.review.decisions import (  # noqa: E402
    ACTION_KEEP,
    read_decisions,
    read_rejections,
)
from rapid.review.records import load_run  # noqa: E402
from rapid.review.session import ReviewSession  # noqa: E402

pytestmark = pytest.mark.unit

SETTINGS = {
    "nr_kps": 150,
    "topN_ids_match": 10,
    "conf_score_limit": 500,
    "min_ratios_for_conf": 2,
    "seed": 42,
    "log_level": "WARNING",
}


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def ftf_run_dir(small_subset, small_bundle, tmp_path_factory):
    """A FalseTagFinder run folder of the small subset. Its mismatches are
    made sure of by relabelling one image in a label table of its own."""
    root = tmp_path_factory.mktemp("ftf")
    shutil.copytree(small_subset.db_dir, root / "db")
    names = sorted(p.name for p in (root / "db").iterdir())
    labels = root / "labels.csv"
    rows = ["image_id,identity,path"]
    for name in names:
        identity = name.split("_")[0]
        if name == names[0]:
            identity = "z12"  # a wrong label: a mismatch to review
        rows.append(f"{name},{identity},{name}")
    labels.write_text("\n".join(rows) + "\n")
    cfg = {"db_imgs": str(root / "db"), "db_labels": str(labels), **SETTINGS}
    path = root / "ftf.yaml"
    path.write_text(yaml.safe_dump(cfg))
    FalseTagFinder.main(path)
    (run_dir,) = (root / "saved_FalseTagFinder" / "runs").iterdir()
    return run_dir


@pytest.fixture
def ftf_copy(ftf_run_dir, tmp_path):
    """A copy of the run folder, so a test can write decisions into it."""
    copy = tmp_path / "run"
    shutil.copytree(ftf_run_dir, copy)
    return copy


@pytest.fixture
def rapid_run_dir(small_subset, small_bundle, tmp_path):
    root = tmp_path / "data"
    shutil.copytree(small_subset.db_dir, root / "db")
    shutil.copytree(small_subset.query_dir, root / "query")
    cfg = {
        "q_imgs": str(root / "query"),
        "db_imgs": str(root / "db"),
        "db_bundle": str(small_bundle),
        "viewpoint_enabled": False,
        "viewpoint_mismatch_threshold": 60,
        **SETTINGS,
    }
    path = tmp_path / "rapid.yaml"
    path.write_text(yaml.safe_dump(cfg))
    RAPID.main(path)
    (run_dir,) = (root / "saved_RAPID" / "runs").iterdir()
    return run_dir


def test_falsetagfinder_mode_asks_the_database_settings_only(qapp):
    window = StartWindow()
    window.choose_mode(MODE_FTF)
    window.set_advanced(True)
    shown = {key for key, row in window.rows.items() if not row.isHidden()}
    assert shown == {f.key for f in fields_of(MODE_FTF)} == {f.key for f in FTF_FIELDS}
    assert "q_imgs" not in shown
    assert "ground truth" in window.mode_buttons[MODE_FTF].text_label.text()
    window.close()


def test_falsetagfinder_run_offers_its_overview(qapp, ftf_run_dir, tmp_path):
    """A stand-in for FalseTagFinder copies the real run folder to where a
    run of the form would write it."""
    db = tmp_path / "db"
    db.mkdir()
    target = tmp_path / "saved_FalseTagFinder" / "runs" / "2026-12-11_10-00-00"
    script = (
        f"import shutil, sys; shutil.copytree({str(ftf_run_dir)!r}, {str(target)!r})"
    )
    window = StartWindow(
        ftf_command=lambda config: [sys.executable, "-u", "-c", script, str(config)]
    )
    main = MainWindow(window)
    window.warnings = []
    window.show_warning = window.warnings.append
    window.choose_mode(MODE_FTF)
    window.set_value("db_imgs", str(db))
    window.start_button.click()
    for _ in range(300):
        if not window.running:
            break
        QTest.qWait(100)
    assert window.warnings == []
    assert main.pages == [window]  # it does not open by itself
    assert window.review_button.text() == "Open overview"
    box = window.finished_box
    assert box.open_button.text() == "Open overview"
    box.open_button.click()
    _, overview = main.pages
    assert isinstance(overview, OverviewWindow) and overview.run_dir == target
    main.close()


def test_finished_falsetagfinder_run_opens_the_overview(qapp, ftf_copy):
    window = StartWindow()
    main = MainWindow(window)
    main.show()
    window.show_warning = pytest.fail
    window.choose_mode(MODE_REVIEW)
    window.set_value(RUN_DIR, str(ftf_copy))
    window.set_value(DB_FOLDER, "")
    window.start_button.click()
    _, overview = main.pages
    assert isinstance(overview, OverviewWindow)
    overview.review_button.click()
    _, _, review = main.pages
    assert review.session.is_ftf
    for button in (review.keep_button, review.merge_button, review.remove_image_button):
        assert not button.isHidden()
    assert review.search_button.isHidden()
    # back to the overview, which counts the decisions again
    assert not overview.apply_button.isEnabled()
    review.keep()
    assert main.back()
    assert main.pages == [window, overview] and overview.isVisible()
    assert overview.apply_button.isEnabled()
    main.close()


def test_overview_window_shows_the_run(qapp, ftf_copy):
    opened = []
    overview = OverviewWindow(ftf_copy, opened.append)
    session = ReviewSession(load_run(ftf_copy))
    assert overview.review_button.text() == f"Review mismatches ({len(session.queue)})"
    assert not overview.apply_button.isEnabled()  # no decision yet
    assert "predicted as another ID" in overview.headline.text()
    overview.review_button.click()
    assert opened == [ftf_copy]
    view = overview.confusion_view
    assert view.ids, "the wrong label gives at least one confused pair"
    row, col = next(
        (r, c)
        for r in range(len(view.ids))
        for c in range(len(view.ids))
        if view.matrix[r, c]
    )
    assert view.cell_at(QPointF(col * 12 + 1, row * 12 + 1)) == (row, col)
    assert view.cell_text(row, col).startswith(f"label {view.ids[row]} → ")
    # a decision enables the next round
    ReviewSession(load_run(ftf_copy)).keep()
    overview.update_counts()
    assert overview.apply_button.isEnabled()
    overview.close()


def test_a_removed_candidate_alone_enables_the_next_round(qapp, ftf_copy):
    overview = OverviewWindow(ftf_copy, lambda _run_dir: None)
    assert not overview.apply_button.isEnabled()
    window = ReviewWindow(ReviewSession(load_run(ftf_copy)))
    window.remove(0)
    window.close()
    overview.update_counts()
    assert overview.apply_button.isEnabled()
    assert "1 candidate ID removed (left out next round)" in (
        overview.status_label.text()
    )
    overview.close()


def test_ftf_remove_button_says_it_goes_to_the_next_round(qapp, ftf_copy):
    window = ReviewWindow(ReviewSession(load_run(ftf_copy)))
    assert "next round" in window.cards[0].remove_button.toolTip()
    window.close()


def test_matrix_colours_leave_zero_as_the_background():
    import numpy as np

    rgb = matrix_colors(np.array([[0, 1], [4, 0]]))
    assert rgb[0, 0].tolist() == [40, 40, 40]
    assert rgb[1, 0].tolist() == [250, 220, 60]  # the largest number


def test_ftf_review_keys_write_the_ftf_decisions(qapp, ftf_copy):
    window = ReviewWindow(ReviewSession(load_run(ftf_copy)))
    window.show()
    assert QTest.qWaitForWindowExposed(window)
    query = window.session.record.query_image
    QTest.keyClick(window, Qt.Key.Key_L)
    assert read_decisions(window.session.run)[query].action == ACTION_KEEP
    window.close()


def test_search_again_button_counts_the_queries(qapp, rapid_run_dir):
    window = ReviewWindow(ReviewSession(load_run(rapid_run_dir)))
    window.show()
    assert not window.search_button.isEnabled()
    window.remove(0)
    assert read_rejections(window.session.run)
    assert window.search_button.isEnabled()
    assert window.search_button.text() == "Search again (1)…"
    window.close()


def test_query_line_joins_the_queries_of_a_confused_pair(qapp, ftf_copy):
    window = ReviewWindow(ReviewSession(load_run(ftf_copy)))
    window.show()
    line = window.query_line
    assert line.groups == window.session.groups()
    assert " ↔ " in line.open_group
    runs = line.group_runs(line.items)
    assert runs and [g for g, _, _ in runs] == sorted({g for g, _, _ in runs})
    window.close()


def test_query_line_group_runs_follow_the_groups(qapp):
    from rapid.gui.query_line import QueryLine

    line = QueryLine()
    line.resize(150, 2000)
    line.set_queue(["not reviewed"] * 5, 0, [""] * 5, groups=[0, 0, 1, 2, 2])
    assert line.group_runs(line.items) == [(0, 0, 1), (1, 2, 2), (2, 3, 4)]
    line.set_queue(["not reviewed"] * 5, 0, [""] * 5)
    assert line.group_runs(line.items) == []


def test_flags_to_check_next_round_are_not_counted_as_decided(qapp):
    from rapid.gui.query_line import QueryStats
    from rapid.review.session import (
        FTF_QUERY_STATUSES,
        QUERY_DEPENDS,
        QUERY_NOT_REVIEWED,
        QUERY_RELABELLED,
    )

    stats = QueryStats(statuses=FTF_QUERY_STATUSES)
    counts = dict.fromkeys(FTF_QUERY_STATUSES, 0)
    counts.update({QUERY_RELABELLED: 1, QUERY_DEPENDS: 2, QUERY_NOT_REVIEWED: 11})
    stats.set_counts(counts)
    assert stats.total_label.text() == "14 queries"
    assert stats.decided_label.text() == "1 decided"


def test_banner_above_the_images_says_check_next_round(qapp, tmp_path):
    from rapid.review.decisions import ACTION_ACCEPT, record_decision
    from rapid.review.records import Candidate, ReviewRecord, ReviewRun

    def mismatch(image, label, predicted, top):
        return ReviewRecord(
            query_image=image,
            query_path=image,
            status="identified",
            query_id=label,
            confidence=0.5,
            candidates=(
                Candidate(id=predicted, weight=0.6, images=(top,)),
                Candidate(id=label, weight=0.4, images=()),
            ),
            copy_of="",
        )

    run = ReviewRun(
        run_dir=tmp_path,
        program="FalseTagFinder",
        query_folder=tmp_path,
        db_folder=tmp_path,
        has_matches=False,
        records=(
            mismatch("w.jpg", "c", "b", "b1.jpg"),
            mismatch("b1.jpg", "b", "c", "w.jpg"),
        ),
        database_ids=frozenset({"b", "c"}),
    )
    record_decision(run, "w.jpg", ACTION_ACCEPT, "b")
    import numpy as np

    session = ReviewSession(run, load_image=lambda path: np.zeros((4, 6), np.uint8))
    window = ReviewWindow(session)
    window.show()
    # only b1 is left, and it is to check next round: the session stays on w
    assert session.record.query_image == "w.jpg"
    assert not window.dependency_banner.isVisible()
    window.open_query(1)
    assert session.record.query_image == "b1.jpg"
    assert window.dependency_banner.isVisible()
    assert "Check next round: predicted from w.jpg" in window.dependency_banner.text()
    window.open_query(0)
    assert not window.dependency_banner.isVisible()
    window.close()


def test_next_round_replaces_the_overview(qapp, ftf_copy, ftf_run_dir):
    start = StartWindow()
    main = MainWindow(start)
    main.show()
    overview = start.open_overview(ftf_copy)

    # the run did not write a run folder: the overview stays
    assert overview.round_finished(None) is None
    assert main.pages == [start, overview] and overview.isVisible()

    new = overview.round_finished(ftf_run_dir)
    assert new.run_dir == ftf_run_dir
    assert main.pages == [start, new] and new.isVisible()
    # its review button opens the review on the new round
    new.review_button.click()
    assert main.pages[-1].session.run.run_dir == ftf_run_dir
    main.close()


def test_search_again_replaces_the_review(qapp, rapid_run_dir, tmp_path):
    start = StartWindow()
    main = MainWindow(start)
    main.show()
    window = start.open_review(rapid_run_dir)
    window.show_warning = lambda text: None

    assert window.search_finished(None) is None
    assert window.search_finished(tmp_path / "missing") is None  # cannot load
    assert main.pages == [start, window] and window.isVisible()

    new = window.search_finished(rapid_run_dir)
    assert main.pages == [start, new] and new.isVisible()
    assert main.back() and main.pages == [start]
    main.close()
