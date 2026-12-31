"""
Unit tests for the start screen (``rapid.gui.start_window``): the
window shows the form of the chosen mode, starts a run as a process and
offers the review of its run folder, a page of the window on top of it.

They need the GUI install (``rapid[gui]``) and are skipped without it. No
window appears: Qt draws offscreen. RAPID itself is not run here: a short
script stands in for it. The real run through the screen is in
tests/integration/test_query_flow.py; what the form checks is tested without
a window in test_run_form.py.
"""

import html
import json
import os
import shutil
import sys

import pandas as pd
import pytest

# Before Qt is loaded: no window on the screen, and no display needed (CI)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6", reason="needs the GUI install: rapid[gui]")

from PySide6.QtGui import QTextDocumentFragment  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QLabel,
    QLineEdit,
    QMessageBox,
    QSpinBox,
)

from rapid.gui import settings, start_app, style  # noqa: E402
from rapid.gui.crop_window import CropWindow  # noqa: E402
from rapid.gui.main_window import MainWindow  # noqa: E402
from rapid.gui.review_window import ReviewWindow  # noqa: E402
from rapid.gui.start_window import StartWindow  # noqa: E402
from rapid.modules.labels import REQUIRED_COLUMNS  # noqa: E402
from rapid.modules.run_form import (  # noqa: E402
    CROP_FOLDER,
    DB_FOLDER,
    FILENAME_FORMAT,
    MODE_ACTIONS,
    MODE_CROP,
    MODE_FTF,
    MODE_GROUPS,
    MODE_IDENTIFY,
    MODE_RENAME,
    MODE_REVIEW,
    MODE_TITLES,
    MODES,
    QUERY_FOLDER,
    RENAME_IMAGES,
    RENAME_SPREADSHEET,
    RUN_DIR,
    RUN_FIELDS,
    RUN_MODES,
    fields_of,
)
from rapid.modules.run_report import RUN_FILE, SUMMARY_FILE  # noqa: E402
from rapid.modules.utils import (  # noqa: E402
    save_prediction_results_csv,
    store_prediction_result,
)

pytestmark = pytest.mark.unit

RUN_NAME = "2026-12-08_10-00-00"

# Stands in for RAPID: it reads the config it is given, writes a progress bar
# and a run folder with run.json and summary.txt next to the database folder
FAKE_RUN = f"""
import json, pathlib, sys, yaml
config = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
print("fake run on", config["q_imgs"])
sys.stderr.write(" 10%|#\\r100%|##########\\n")
run_dir = pathlib.Path(config["db_imgs"]).parent / "saved_RAPID" / "runs" / "{RUN_NAME}"
run_dir.mkdir(parents=True)
(run_dir / "config_seen.json").write_text(json.dumps(config))
(run_dir / "{SUMMARY_FILE}").write_text("SUMMARY of the fake run")
(run_dir / "{RUN_FILE}").write_text("{{}}")
"""


def _fake(script):
    # -u as the real command: the output arrives in the order it is written
    return lambda config_path: [sys.executable, "-u", "-c", script, str(config_path)]


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def folders(tmp_path):
    """A query and a database folder that exist."""
    (tmp_path / "query").mkdir()
    (tmp_path / "db").mkdir()
    return tmp_path


@pytest.fixture
def window(qapp, monkeypatch):
    """The start screen with the stand-in run, the first page of
    ``window.main``; its warnings are collected in ``window.warnings``
    instead of a dialog."""
    window = StartWindow(command=_fake(FAKE_RUN))
    window.warnings = []
    monkeypatch.setattr(window, "show_warning", window.warnings.append)
    window.main = MainWindow(window)
    window.main.show()
    assert QTest.qWaitForWindowExposed(window.main)
    yield window
    window.main.close()


def _opened(window):
    """The pages opened from the start screen, on top of it."""
    assert window.main.pages[0] is window
    return window.main.pages[1:]


def _fill_run(window, folders):
    window.choose_mode(MODE_IDENTIFY)
    window.set_value("q_imgs", str(folders / "query"))
    window.set_value("db_imgs", str(folders / "db"))


def _wait(window, timeout_ms=30_000):
    """Until the run of the window has ended."""
    waited = 0
    while window.running and waited < timeout_ms:
        QTest.qWait(20)
        waited += 20
    assert not window.running, "the run did not end"


def _shown(window):
    return [key for key, row in window.rows.items() if row.isVisible()]


def _run_folder(root):
    """A finished run folder with one identified query, as RAPID writes it."""
    run_dir = root / "saved_RAPID" / "runs" / RUN_NAME
    run_dir.mkdir(parents=True)
    rows = []
    store_prediction_result(
        rows,
        "q.jpg",
        "q.jpg",
        "unknown",
        "a",
        0.4,
        pd.DataFrame(
            [("a", 0.75), ("b", 0.25)], columns=["n1_animal_id", "weighted_ids"]
        ),
        candidate_images={"a": ["a1.jpg"], "b": ["b1.jpg"]},
        ratio=0.5,
        n_keypoints=150,
        topN=5,
        labelled=False,
    )
    save_prediction_results_csv(rows, run_dir, topN=5)
    (run_dir / RUN_FILE).write_text(
        json.dumps(
            {
                "program": "RAPID",
                "paths": {
                    "query_folder": str(root / "query"),
                    "database_images": str(root / "db"),
                    "database_bundle": str(root / "saved_RAPID" / "database"),
                },
            }
        ),
        encoding="utf-8",
    )
    return run_dir


# ---------------------------------------------------------------------------
# What the window shows
# ---------------------------------------------------------------------------


def test_start_screen_opens_with_identify_chosen(window):
    assert set(window.mode_buttons) == set(MODES)
    assert window.mode == MODE_IDENTIFY
    assert window.mode_buttons[MODE_IDENTIFY].isChecked()
    assert window.form_title.text() == "Identify animals"
    assert _shown(window) == ["q_imgs", "db_imgs", "db_labels", "q_labels"]
    assert window.start_button.text() == "Identify"
    assert window.start_button.isEnabled()
    assert "FalseTagFinder" in window.mode_buttons[MODE_FTF].toolTip()
    assert window.log_view.isHidden()
    assert window.review_button.isHidden() and window.cancel_button.isHidden()


def test_cards_are_in_rows_by_what_they_are_for_each_in_its_colour(window):
    for group, title, modes in MODE_GROUPS:
        label = window.group_labels[group]
        assert label.text() == title and label.property("group") == group
        assert [window.mode_buttons[m].title.text() for m in modes] == [
            MODE_TITLES[m] for m in modes
        ]
        for mode in modes:
            assert window.mode_buttons[mode].property("group") == group
        assert len({window.mode_buttons[m].y() for m in modes}) == 1  # one row
        assert f'QPushButton#mode[group="{group}"]' in style.STYLESHEET
    assert set(style.GROUP_COLORS) == {group for group, _, _ in MODE_GROUPS}
    assert len(set(style.GROUP_COLORS.values())) == len(MODE_GROUPS)


def test_rapid_is_the_first_row_and_the_other_cards_are_smaller(qapp, window):
    style.apply_theme(qapp)
    QTest.qWait(50)
    first, *others = [
        [window.mode_buttons[mode] for mode in modes] for _, _, modes in MODE_GROUPS
    ]
    assert [button.mode for button in first] == [MODE_IDENTIFY, MODE_REVIEW]
    for row in others:
        for button in row:
            assert button.y() > first[0].y()
            assert button.height() < first[0].height()
    qapp.setStyleSheet("")


@pytest.mark.parametrize("width", [1400, 940, 600])
def test_texts_of_the_modes_are_not_cut(qapp, window, width):
    """On a narrow window the text wraps and the button grows. Narrower than
    the longest word of a text (600), the button stays as wide as that word."""
    window.main.resize(width, 860)
    QTest.qWait(50)
    for button in window.mode_buttons.values():
        text = button.text_label
        assert text.height() >= text.heightForWidth(text.width()), button.mode


@pytest.mark.parametrize("mode", MODES)
def test_click_on_a_mode_shows_its_form(window, mode):
    window.set_advanced(True)

    window.mode_buttons[mode].click()

    assert window.mode == mode
    assert sorted(_shown(window)) == sorted(field.key for field in fields_of(mode))
    assert window.form_title.text() == MODE_TITLES[mode]
    assert window.advanced_button.isVisible() == (mode in RUN_MODES)
    assert window.advanced_box.isVisible() == (mode in RUN_MODES)
    assert window.start_button.isEnabled()
    assert window.start_button.text() == MODE_ACTIONS[mode]
    checked = [m for m, button in window.mode_buttons.items() if button.isChecked()]
    assert checked == [mode]


def test_second_click_on_the_chosen_card_keeps_it_chosen(window):
    button = window.mode_buttons[MODE_CROP]
    button.click()
    button.click()
    assert window.mode == MODE_CROP and button.isChecked()


def test_other_run_settings_are_in_a_group_that_starts_closed(window):
    advanced = [field.key for field in RUN_FIELDS if field.advanced]
    assert _shown(window) == ["q_imgs", "db_imgs", "db_labels", "q_labels"]

    window.advanced_button.click()
    assert [key for key in _shown(window) if key in advanced] == advanced
    assert window.advanced_button.text() == "▾  Advanced settings"

    window.advanced_button.click()
    assert not any(key in advanced for key in _shown(window))
    assert window.advanced_button.text() == "▸  Advanced settings"


def test_closed_advanced_settings_name_the_paths_in_use(window):
    """A saved database remembered from an earlier run is not used unseen."""
    window.set_value("db_bundle", "/some/saved_RAPID/database")
    assert window.advanced_button.text().endswith("(in use: Saved database)")
    window.set_value("db_bundle", "")
    assert window.advanced_button.text() == "▸  Advanced settings"


@pytest.mark.parametrize("key", ["db_labels", "q_labels"])
def test_labels_come_from_the_filenames_or_from_a_label_table(window, key):
    row = window.rows[key]
    editor = row.editor
    # both choices are shown, each with its sentence; the filenames at first
    assert row.isVisible()
    texts = [label.text() for label in editor.findChildren(QLabel)]
    plain = [QTextDocumentFragment.fromHtml(text).toPlainText() for text in texts]
    assert plain == [row.field.filenames_text, row.field.table_text]
    assert all(plain)
    # the format of the filenames and the columns a table needs stand out
    for column in REQUIRED_COLUMNS:
        assert f"<i>{column}</i>" in texts[1]
    assert f"<i>{html.escape(FILENAME_FORMAT)}</i>" in texts[0]
    assert editor.filenames_button.isChecked() and window.value(key) is None
    assert not editor.path_edit.isVisible()

    editor.table_button.click()
    assert editor.path_edit.isVisible() and row.browse_button.isVisible()
    assert window.value(key) == ""  # no table yet: refused at the start
    editor.path_edit.setText("/some/labels.csv")
    assert window.value(key) == "/some/labels.csv"

    # the filenames again: the table is not used, its path is kept
    editor.filenames_button.click()
    assert window.value(key) is None and not editor.path_edit.isVisible()
    editor.table_button.click()
    assert window.value(key) == "/some/labels.csv"


def test_label_table_is_remembered_and_an_empty_one_is_the_filenames(qapp):
    settings.write(
        settings.START_VALUES, {"db_labels": "/some/labels.csv", "q_labels": ""}
    )
    window = StartWindow()
    assert window.rows["db_labels"].editor.table_button.isChecked()
    assert window.value("db_labels") == "/some/labels.csv"
    assert window.rows["q_labels"].editor.filenames_button.isChecked()
    window.close()


def test_every_field_has_its_tooltip_and_an_empty_box_its_example(window):
    for row in window.rows.values():
        field = row.field
        assert row.label.toolTip() == field.tooltip
        assert row.editor.toolTip() == field.tooltip
        if isinstance(row.editor, QLineEdit):
            assert row.editor.text() == ""
            assert row.editor.placeholderText() == field.example != ""
    assert window.rows["q_imgs"].label.text() == "Query images *"  # required
    assert window.rows["db_labels"].label.text() == "Database labels"


def test_fields_start_with_the_defaults_in_the_widget_of_their_kind(window):
    assert isinstance(window.rows["nr_kps"].editor, QSpinBox)
    assert isinstance(window.rows["save_matches"].editor, QCheckBox)
    assert isinstance(window.rows["log_level"].editor, QComboBox)
    assert isinstance(window.rows["min_kps_ratio"].editor, QDoubleSpinBox)
    assert window.value("nr_kps") == 150
    assert window.value("min_kps_ratio") == 0.5
    assert window.rows["min_kps_ratio"].editor.maximum() == 1.0
    assert window.value("topN_ids_match") == 10
    assert window.rows["topN_ids_match"].editor.minimum() == 2
    assert window.rows["topN_ids_match"].editor.maximum() == 15
    assert window.value("viewpoint_enabled") is False
    assert window.value("save_matches") is True
    assert window.value("log_level") == "INFO"


def test_given_values_replace_the_defaults(qapp):
    window = StartWindow(values={"nr_kps": 300, "q_imgs": "/some/folder"})
    assert window.value("nr_kps") == 300
    assert window.value("q_imgs") == "/some/folder"
    assert window.value("seed") == 42
    window.close()


# ---------------------------------------------------------------------------
# What the screen remembers
# ---------------------------------------------------------------------------


def test_closed_screen_is_remembered_by_the_next_one(qapp, tmp_path):
    window = StartWindow()
    window.choose_mode(MODE_REVIEW)
    window.set_value("q_imgs", str(tmp_path))
    window.set_value("nr_kps", 300)
    window.set_value("viewpoint_enabled", True)
    window._last_folder = str(tmp_path)
    window.close()

    again = StartWindow()
    assert again.mode == MODE_REVIEW
    assert again.form_title.text() == MODE_TITLES[MODE_REVIEW]
    assert again.value("q_imgs") == str(tmp_path)
    assert again.value("nr_kps") == 300
    assert again.value("viewpoint_enabled") is True
    assert again.value("seed") == 42  # not changed: the default
    assert again._last_folder == str(tmp_path)
    again.close()


def test_start_remembers_the_values_at_once(window, tmp_path):
    window.choose_mode(MODE_REVIEW)
    window.set_value(RUN_DIR, str(tmp_path))
    window.start()  # not a run folder: a warning, and nothing opens
    assert settings.read(settings.START_VALUES)[RUN_DIR] == str(tmp_path)
    assert settings.read(settings.START_MODE) == MODE_REVIEW


def test_given_values_win_over_the_remembered_ones(qapp):
    settings.write(settings.START_VALUES, {"nr_kps": 300, "seed": 7})
    window = StartWindow(values={"nr_kps": 200})
    assert window.value("nr_kps") == 200
    assert window.value("seed") == 7
    window.close()


def test_remembered_value_that_does_not_fit_keeps_the_default(qapp):
    settings.write(
        settings.START_VALUES,
        {"nr_kps": "many", "log_level": "LOUD", "no_such_field": 1, "seed": 7},
    )
    settings.write(settings.START_MODE, "no_such_mode")
    window = StartWindow()
    assert window.value("nr_kps") == 150
    assert window.value("log_level") == "INFO"
    assert window.value("seed") == 7
    assert window.mode == MODE_IDENTIFY
    window.close()


def test_browse_fills_the_path_and_the_next_dialog_starts_next_to_it(
    window, folders, monkeypatch
):
    asked = []

    def ask_folder(title, start):
        asked.append((title, start))
        return str(folders / "query") if len(asked) == 1 else None

    monkeypatch.setattr(window, "ask_folder", ask_folder)
    monkeypatch.setattr(
        window, "ask_file", lambda title, start, file_types: str(folders / "labels.csv")
    )

    window.rows["q_imgs"].browse_button.click()
    window.rows["db_imgs"].browse_button.click()  # cancelled: stays empty
    window.rows["db_labels"].browse_button.click()

    assert window.value("q_imgs") == str(folders / "query")
    assert window.value("db_imgs") == ""
    assert window.value("db_labels") == str(folders / "labels.csv")
    assert asked == [("Query images", ""), ("Database images", str(folders))]
    assert window.rows["nr_kps"].browse_button is None


def test_query_images_are_browsed_as_a_folder_or_as_an_image(
    window, folders, monkeypatch
):
    asked = []

    def ask_file(title, start, file_types):
        asked.append((title, file_types))
        return str(folders / "query" / "z1_left_1.jpg")

    monkeypatch.setattr(window, "ask_file", ask_file)
    row = window.rows["q_imgs"]
    assert (row.browse_button.text(), row.image_button.text()) == ("Folder…", "Image…")

    row.image_button.click()

    assert window.value("q_imgs") == str(folders / "query" / "z1_left_1.jpg")
    ((title, file_types),) = asked
    assert title == "Query images" and "*.jpg" in file_types
    assert window.rows["db_imgs"].image_button is None


def test_theme_styles_the_start_screen(qapp, window):
    style.apply_theme(qapp)
    for name, widget in (
        ("QPushButton#mode", window.mode_buttons[MODE_REVIEW]),
        ("QLabel#modeTitle", window.mode_buttons[MODE_REVIEW].title),
        ("QPlainTextEdit#log", window.log_view),
    ):
        assert name in qapp.styleSheet()
        assert widget.objectName() == name.split("#")[1]
    qapp.setStyleSheet("")


# ---------------------------------------------------------------------------
# A run
# ---------------------------------------------------------------------------


def test_form_with_problems_starts_nothing_and_names_them(window):
    window.start_button.click()

    assert not window.running
    assert window.warnings == [
        "Query images: choose a folder or image.\nDatabase images: choose a folder."
    ]


def test_run_gets_the_config_of_the_form_and_shows_its_output(window, folders):
    _fill_run(window, folders)
    window.set_value("nr_kps", 200)
    window.set_value("min_kps_ratio", 0.7)

    window.start_button.click()

    assert window.running
    assert window.log_view.isVisible() and window.cancel_button.isVisible()
    assert not window.start_button.isEnabled() and not window.form.isEnabled()
    assert not window.mode_buttons[MODE_REVIEW].isEnabled()
    _wait(window)

    run_dir = folders / "saved_RAPID" / "runs" / RUN_NAME
    config = json.loads((run_dir / "config_seen.json").read_text())
    assert list(config) == [field.key for field in RUN_FIELDS]
    assert config["q_imgs"] == str(folders / "query")
    assert config["nr_kps"] == 200 and config["db_bundle"] is None
    assert config["min_kps_ratio"] == 0.7
    assert window.run_dir == run_dir
    assert window.warnings == []
    # the output, the progress bar as its last state, then the summary
    text = window.log_view.toPlainText()
    assert text.startswith(f"fake run on {folders / 'query'}\n100%|##########")
    assert " 10%" not in text
    assert text.endswith("SUMMARY of the fake run")
    assert window.status_label.text() == f"Run finished: {run_dir}"
    # the form is free again, and the run can be reviewed
    assert window.start_button.isEnabled() and window.form.isEnabled()
    assert window.cancel_button.isHidden()
    assert window.review_button.isVisible()


def test_config_file_of_the_run_is_removed_after_it(window, folders):
    seen = []
    window.command = lambda path: seen.append(path) or _fake(FAKE_RUN)(path)
    _fill_run(window, folders)

    window.start()
    assert os.path.isfile(seen[0])
    _wait(window)

    assert not os.path.exists(seen[0])


@pytest.fixture
def finished(window, folders, monkeypatch):
    """The window after a run that finished; the reviews it opens are
    collected in ``window.opened`` instead."""
    window.opened = []
    monkeypatch.setattr(window, "open_review", window.opened.append)
    _fill_run(window, folders)
    window.start()
    _wait(window)
    window.expected = folders / "saved_RAPID" / "runs" / RUN_NAME
    return window


def test_finished_run_offers_the_review_and_does_not_open_it(finished):
    box = finished.finished_box
    assert box.isVisible() and box.text() == "The run has finished."
    assert box.open_button.text() == "Open review"
    assert box.later_button.text() == "Not now"
    assert finished.opened == []
    # the output behind it is not blocked
    assert not box.isModal()
    assert finished.log_view.isVisible() and finished.log_view.isEnabled()

    box.open_button.click()

    assert finished.opened == [finished.expected]
    assert finished.finished_box is None and not box.isVisible()


def test_finished_run_without_annoy_has_a_note_in_the_window(window, folders):
    search = {
        "setting": "auto",
        "used": "exact",
        "annoy_error": "ImportError: no",
        "annoy_blocked": True,
    }
    script = FAKE_RUN + (
        f"(run_dir / {RUN_FILE!r}).write_text(json.dumps({{'search': {search!r}}}))\n"
    )
    window.command = _fake(script)
    _fill_run(window, folders)

    window.start()
    _wait(window)

    box = window.finished_box
    assert box.text() == (
        "The run has finished.\n\nNote: Windows blocked RAPID's default search, so "
        "the exact search was used. Results may differ slightly."
    )
    assert box.icon() == QMessageBox.Icon.Information


def test_after_not_now_the_button_of_the_page_opens_the_review(finished):
    box = finished.finished_box
    box.later_button.click()
    assert finished.opened == []
    assert finished.finished_box is None and not box.isVisible()
    assert finished.log_view.toPlainText().endswith("SUMMARY of the fake run")

    assert finished.review_button.isVisible()
    assert finished.review_button.text() == "Open review"
    finished.review_button.click()

    assert finished.opened == [finished.expected]


@pytest.mark.parametrize(
    "action",
    [
        lambda window: window.review_button.click(),
        lambda window: window.choose_mode(MODE_CROP),
        lambda window: window.start(),
        lambda window: window.main.close(),
    ],
    ids=["review", "another form", "next run", "close"],
)
def test_finished_window_does_not_outlive_its_run(finished, action):
    box = finished.finished_box
    action(finished)
    assert finished.finished_box is None and not box.isVisible()


def test_failed_run_shows_the_end_of_its_output(window, folders):
    window.command = _fake("import sys; print('no database'); sys.exit(3)")
    _fill_run(window, folders)

    window.start()
    _wait(window)

    assert len(window.warnings) == 1
    assert window.warnings[0].startswith("The run failed")
    assert window.warnings[0].endswith("no database")
    assert "failed" in window.status_label.text()
    assert window.run_dir is None and _opened(window) == []
    assert window.finished_box is None
    assert window.start_button.isEnabled()


def test_run_that_writes_no_run_folder_is_reported(window, folders):
    window.command = _fake("print('nothing written')")
    _fill_run(window, folders)

    window.start()
    _wait(window)

    assert len(window.warnings) == 1 and "no new run folder" in window.warnings[0]
    assert window.review_button.isHidden()


def test_program_that_cannot_be_started_is_reported(window, folders):
    window.command = lambda path: [str(folders / "no_such_program")]
    _fill_run(window, folders)

    window.start()
    _wait(window)

    assert len(window.warnings) == 1
    assert window.warnings[0].startswith("The run could not be started")
    assert window.start_button.isEnabled()


def test_cancel_stops_the_run(window, folders):
    window.command = _fake("import time; print('started'); time.sleep(60)")
    _fill_run(window, folders)
    window.start()
    assert window.running

    window.cancel_button.click()
    _wait(window, timeout_ms=10_000)

    assert window.status_label.text() == "The run was cancelled."
    assert window.warnings == []
    assert window.start_button.isEnabled() and window.cancel_button.isHidden()


def test_closing_the_window_stops_the_run(qapp, folders):
    window = StartWindow(command=_fake("import time; time.sleep(60)"))
    _fill_run(window, folders)
    window.start()
    process = window.process

    window.close()

    assert not window.running
    assert process.state() == process.ProcessState.NotRunning


# ---------------------------------------------------------------------------
# The review
# ---------------------------------------------------------------------------


def test_finished_run_opens_in_the_review_screen_on_the_run_folder(window, tmp_path):
    run_dir = _run_folder(tmp_path)
    (tmp_path / "moved").mkdir()
    window.choose_mode(MODE_REVIEW)
    window.set_value(RUN_DIR, str(run_dir))
    window.set_value(DB_FOLDER, str(tmp_path / "moved"))

    window.start_button.click()

    assert window.warnings == []
    (review,) = _opened(window)
    assert isinstance(review, ReviewWindow) and review.isVisible()
    assert window.main.title_label.text() == review.windowTitle()
    session = review.session
    assert session.run.run_dir == run_dir
    assert session.run.query_folder == tmp_path / "query"  # the run's own
    assert session.run.db_folder == tmp_path / "moved"
    # both are set on the review screen
    assert session.nr_candidates == 5 and session.threshold is None
    assert session.record.query_image == "q.jpg"
    assert window.log_view.isHidden()  # nothing was run


def test_folder_that_is_not_a_run_folder_is_refused(window, tmp_path):
    window.choose_mode(MODE_REVIEW)
    window.set_value(RUN_DIR, str(tmp_path))

    window.start()

    assert len(window.warnings) == 1 and "has no run.json" in window.warnings[0]
    assert _opened(window) == []


def test_run_folder_that_cannot_be_loaded_is_shown_as_a_warning(window, tmp_path):
    (tmp_path / RUN_FILE).write_text("{}", encoding="utf-8")  # no predictions.csv
    window.choose_mode(MODE_REVIEW)
    window.set_value(RUN_DIR, str(tmp_path))

    window.start()

    assert len(window.warnings) == 1
    assert window.warnings[0].startswith(f"Cannot open the run folder {tmp_path}")
    assert _opened(window) == []


def test_missing_image_message_names_the_start_screen(window, tmp_path):
    """The images of this run folder do not exist: the review says where the
    two folders can be given."""
    run_dir = _run_folder(tmp_path)
    window.choose_mode(MODE_REVIEW)
    window.set_value(RUN_DIR, str(run_dir))

    window.start()

    (review,) = _opened(window)
    assert '"Open a finished run"' in review.canvas.message
    assert "--query-folder" not in review.canvas.message  # there is no such option
    assert QUERY_FOLDER == "query_folder"


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------


def test_command_opens_the_start_screen_with_the_theme(qapp, monkeypatch):
    shown = []
    monkeypatch.setattr(MainWindow, "show", lambda self: shown.append(self))
    monkeypatch.setattr(QApplication, "exec", lambda *args: 0)

    assert start_app.main([]) == 0

    assert len(shown) == 1 and isinstance(shown[0], MainWindow)
    assert [type(page) for page in shown[0].pages] == [StartWindow]
    assert "QPushButton#mode" in qapp.styleSheet()
    shown[0].close()
    qapp.setStyleSheet("")


# ---------------------------------------------------------------------------
# The crop tool
# ---------------------------------------------------------------------------


def test_crop_mode_opens_the_crop_tool_on_the_folder(window, tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    window.choose_mode(MODE_CROP)
    window.set_value(CROP_FOLDER, str(folder))

    window.start()

    assert not window.warnings
    (crop,) = _opened(window)
    assert isinstance(crop, CropWindow) and crop.isVisible()
    assert not window.isVisible()  # under it
    assert crop.crops.folder == folder
    assert not window.running  # nothing is run


def test_crop_mode_without_a_folder_opens_nothing(window):
    window.choose_mode(MODE_CROP)
    window.start()
    assert _opened(window) == []
    assert "Image folder" in window.warnings[0]


# ---------------------------------------------------------------------------
# The renaming: the real tool on the demo images, a few seconds
# ---------------------------------------------------------------------------


@pytest.fixture
def rename_images(demo_paths, tmp_path):
    """A copy of the 5 demo images to rename, and their spreadsheet."""
    images = tmp_path / "imgs"
    shutil.copytree(demo_paths["rename_dir"], images)
    return images, demo_paths["rename_xlsx"]


def _rename(window, images, spreadsheet):
    window.choose_mode(MODE_RENAME)
    window.set_value(RENAME_IMAGES, str(images))
    window.set_value(RENAME_SPREADSHEET, str(spreadsheet))
    window.start_button.click()
    _wait(window)


def test_rename_copies_the_images_and_says_where_they_are(
    window, rename_images, monkeypatch
):
    images, spreadsheet = rename_images
    opened = []
    monkeypatch.setattr(window, "open_folder", opened.append)

    _rename(window, images, spreadsheet)

    out = images.parent / "renamed_images"
    assert window.warnings == [], window.log.text
    assert window.renamed_dir == out
    assert str(out) in window.status_label.text()
    assert "Copied 5 of 5 images" in window.log_view.toPlainText()
    assert "zeb18_left_img-0000318.jpg" in {p.name for p in out.iterdir()}
    assert window.run_dir is None and _opened(window) == []
    assert window.finished_box is None  # only a review or an overview is offered
    window.review_button.click()
    assert window.review_button.text() == "Open folder" and opened == [out]


def test_rename_name_clash_fails_with_its_reason(window, rename_images):
    images, spreadsheet = rename_images
    _rename(window, images, spreadsheet)
    assert window.warnings == []

    _rename(window, images, spreadsheet)  # the copies are there already

    assert len(window.warnings) == 1
    assert window.warnings[0].startswith("The run failed")
    assert "already exists" in window.warnings[0]
    assert window.renamed_dir is None and window.review_button.isHidden()


def test_rename_without_its_paths_starts_nothing(window):
    window.choose_mode(MODE_RENAME)
    window.start_button.click()
    assert not window.running
    assert window.warnings[0].splitlines() == [
        "Image folder: choose a folder.",
        "Spreadsheet: choose a file.",
    ]
