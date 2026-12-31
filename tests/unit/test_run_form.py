"""
Unit tests for ``rapid.modules.run_form`` (what the start screen of the GUI
asks and does). No GUI toolkit is needed: the screen itself is
tested in test_gui_start_window.py.
"""

import sys

import pytest
import yaml

from rapid.modules import run_form
from rapid.modules.run_form import (
    CROP_FOLDER,
    DB_FOLDER,
    KIND_BOOL,
    KIND_CHOICE,
    KIND_FILE,
    KIND_FLOAT,
    KIND_INT,
    MODE_CROP,
    MODE_FTF,
    MODE_IDENTIFY,
    MODE_RENAME,
    MODE_REVIEW,
    MODES,
    PATH_KINDS,
    QUERY_FOLDER,
    RENAME_IMAGES,
    RENAME_SPREADSHEET,
    RUN_DIR,
    RUN_FIELDS,
    FormError,
    ProcessLog,
    build_config,
    default_values,
    existing_runs,
    fields_of,
    new_run_dir,
    review_settings,
    run_command,
    runs_dir,
    write_config,
)
from rapid.modules.run_report import RUN_FILE
from rapid.version import version_label

pytestmark = pytest.mark.unit


@pytest.fixture
def values(tmp_path):
    """The form filled in for a run: the two folders exist, the rest has its
    default."""
    (tmp_path / "query").mkdir()
    (tmp_path / "db").mkdir()
    return {
        **default_values(),
        "q_imgs": str(tmp_path / "query"),
        "db_imgs": str(tmp_path / "db"),
    }


# ---------------------------------------------------------------------------
# The fields
# ---------------------------------------------------------------------------


def test_run_fields_are_the_keys_of_the_config_file():
    """A key added to config_RAPID.yaml needs a field, and the other way."""
    with open(run_form.DEFAULT_CONFIG, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    assert [field.key for field in RUN_FIELDS] == list(config)


def test_field_defaults_are_the_values_of_the_config_file():
    """An install without the repository's config gives the same form."""
    with open(run_form.DEFAULT_CONFIG, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    for field in RUN_FIELDS:
        if field.kind not in PATH_KINDS:
            assert field.default == config[field.key], field.key


@pytest.mark.parametrize("mode", MODES)
def test_every_field_has_a_label_a_tooltip_and_a_known_kind(mode):
    for field in fields_of(mode):
        assert field.label and field.tooltip
        assert field.kind in (
            *PATH_KINDS,
            KIND_INT,
            KIND_FLOAT,
            KIND_BOOL,
            KIND_CHOICE,
        )
        # A box that starts empty says what goes into it
        if field.kind in PATH_KINDS:
            assert field.example, field.key


def test_fields_of_each_mode():
    assert fields_of(MODE_IDENTIFY) == RUN_FIELDS
    assert [f.key for f in fields_of(MODE_REVIEW)] == [
        RUN_DIR,
        QUERY_FOLDER,
        DB_FOLDER,
    ]
    assert [f.key for f in fields_of(MODE_CROP)] == [CROP_FOLDER]
    assert [f.key for f in fields_of(MODE_RENAME)] == [
        RENAME_IMAGES,
        RENAME_SPREADSHEET,
    ]
    with pytest.raises(ValueError, match="Unknown mode"):
        fields_of("other")


def test_every_mode_is_in_one_row_of_the_start_screen():
    grouped = [mode for _, _, modes in run_form.MODE_GROUPS for mode in modes]
    assert grouped == list(MODES)


def test_every_mode_has_its_texts():
    for texts in (run_form.MODE_TITLES, run_form.MODE_TEXTS, run_form.MODE_ACTIONS):
        assert set(texts) == set(MODES)
    # The title says what it does; the name of the program is in the tooltip
    assert "FalseTagFinder" in run_form.MODE_TEXTS[MODE_FTF]


def test_only_the_image_folders_and_the_run_folder_are_required():
    required = {f.key for mode in MODES for f in fields_of(mode) if f.required}
    assert required == {
        "q_imgs",
        "db_imgs",
        RUN_DIR,
        CROP_FOLDER,
        RENAME_IMAGES,
        RENAME_SPREADSHEET,
    }


def test_only_the_images_and_their_labels_are_outside_the_advanced_settings():
    assert [f.key for f in RUN_FIELDS if not f.advanced] == [
        "q_imgs",
        "db_imgs",
        "db_labels",
        "q_labels",
    ]


# ---------------------------------------------------------------------------
# The defaults
# ---------------------------------------------------------------------------


def test_default_values_come_from_the_config_file(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("nr_kps: 300\nseed:\nq_imgs: /some/example\n", encoding="utf-8")
    values = default_values(path)
    assert values["nr_kps"] == 300
    assert values["seed"] == 42  # left empty in the file: the field's default
    assert values["topN_ids_match"] == 10  # not in the file
    assert values["q_imgs"] == ""  # a path of the file is only an example


def test_default_values_without_a_config_file(tmp_path):
    values = default_values(tmp_path / "missing.yaml")
    assert values == {
        **{field.key: field.default for field in RUN_FIELDS},
        RUN_DIR: "",
        QUERY_FOLDER: "",
        DB_FOLDER: "",
        CROP_FOLDER: "",
        RENAME_IMAGES: "",
        RENAME_SPREADSHEET: "",
    }


# ---------------------------------------------------------------------------
# The crop tool
# ---------------------------------------------------------------------------


def test_crop_tool_gets_the_folder_of_the_form(tmp_path):
    assert run_form.crop_tool_folder({CROP_FOLDER: f"  {tmp_path}  "}) == str(tmp_path)


@pytest.mark.parametrize(
    "value, problem", [("", "choose a folder"), ("x", "no folder")]
)
def test_crop_tool_without_a_folder_is_refused(tmp_path, value, problem):
    if value:
        value = str(tmp_path / "missing")
    with pytest.raises(FormError, match=problem):
        run_form.crop_tool_folder({CROP_FOLDER: value})


# ---------------------------------------------------------------------------
# The renaming
# ---------------------------------------------------------------------------


def test_rename_gets_the_folder_and_the_spreadsheet_of_the_form(tmp_path):
    table = tmp_path / "meta.xlsx"
    table.write_text("", encoding="utf-8")
    values = {RENAME_IMAGES: f" {tmp_path} ", RENAME_SPREADSHEET: str(table)}
    assert run_form.rename_paths(values) == (str(tmp_path), str(table))


def test_rename_without_its_paths_names_both_problems(tmp_path):
    values = {RENAME_IMAGES: "", RENAME_SPREADSHEET: str(tmp_path / "missing.csv")}
    with pytest.raises(FormError) as error:
        run_form.rename_paths(values)
    assert str(error.value).splitlines() == [
        "Image folder: choose a folder.",
        f"Spreadsheet: there is no file {tmp_path / 'missing.csv'}",
    ]


def test_rename_command_runs_the_rename_tool_with_this_python(tmp_path):
    command = run_form.rename_command(tmp_path, tmp_path / "meta.csv")
    assert command[0] == sys.executable
    assert command[-6:] == [
        "-m",
        "rapid.tools.rename_imgs",
        "--images",
        str(tmp_path),
        "--spreadsheet",
        str(tmp_path / "meta.csv"),
    ]


def test_spreadsheet_dialog_offers_excel_files():
    (field,) = (f for f in fields_of(MODE_RENAME) if f.kind == KIND_FILE)
    assert "*.xlsx" in field.file_types and "*.csv" in field.file_types
    assert all(f.file_types == "CSV (*.csv)" for f in RUN_FIELDS if f.kind == KIND_FILE)


# ---------------------------------------------------------------------------
# The config of a run
# ---------------------------------------------------------------------------


def test_config_has_the_keys_of_the_config_file_in_their_order(values, tmp_path):
    config = build_config(values)
    assert list(config) == [field.key for field in RUN_FIELDS]
    assert config["q_imgs"] == str(tmp_path / "query")
    assert config["db_labels"] is None  # the filenames
    assert config["nr_kps"] == 150
    assert config["min_kps_ratio"] == 0.5
    assert config["save_matches"] is True


def test_keypoint_minimum_of_the_form_goes_into_the_config(values):
    values["min_kps_ratio"] = 0.7
    assert build_config(values)["min_kps_ratio"] == 0.7


def test_paths_are_cleaned_like_in_a_config_file(values, tmp_path):
    values["q_imgs"] = f'  "{tmp_path / "query"}/"  '
    assert build_config(values)["q_imgs"] == str(tmp_path / "query")


def test_written_config_is_read_back_as_it_was(values, tmp_path):
    config = build_config(values)
    path = write_config(config, tmp_path / "run.yaml")
    with open(path, encoding="utf-8") as f:
        read = yaml.safe_load(f)
    assert read == config
    assert list(read) == list(config)


def test_written_config_names_the_rapid_version_on_its_first_line(values, tmp_path):
    path = write_config(build_config(values), tmp_path / "run.yaml")
    first_line = path.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == f"# Written by {version_label()}"


@pytest.mark.parametrize("program", ["RAPID", "FalseTagFinder"])
def test_programs_read_the_written_config_whatever_the_system_encoding(
    program, values, tmp_path, monkeypatch
):
    # The config is written in UTF-8; on Windows open() reads cp1252 by
    # default, so a folder "Zürich" would be read as "ZÃ¼rich". Here every
    # open() of the program without an encoding gets cp1252, as on Windows. The
    # folder does not exist, so the program stops at its check and names it.
    import importlib

    module = importlib.import_module(f"rapid.{program}")

    def open_as_on_windows(*args, **kwargs):
        kwargs.setdefault("encoding", "cp1252")
        return open(*args, **kwargs)

    monkeypatch.setattr(module, "open", open_as_on_windows, raising=False)
    missing = str(tmp_path / "Zürich_ősz")
    config = {**build_config(values), "q_imgs": missing, "db_imgs": missing}
    path = write_config(config, tmp_path / "run.yaml")

    with pytest.raises(FileNotFoundError) as error:
        module.main(config_path=path)
    assert repr(missing) in str(error.value)


def test_missing_required_folders_are_all_named(values):
    values["q_imgs"] = ""
    values["db_imgs"] = "  "
    with pytest.raises(FormError) as error:
        build_config(values)
    assert str(error.value).splitlines() == [
        "Query images: choose a folder or image.",
        "Database images: choose a folder.",
    ]


def test_query_images_can_be_a_single_image(values, tmp_path):
    image = tmp_path / "query" / "z1_left_1.jpg"
    image.write_bytes(b"")
    values["q_imgs"] = str(image)
    assert build_config(values)["q_imgs"] == str(image)


def test_query_file_that_is_not_an_image_is_refused(values, tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("", encoding="utf-8")
    values["q_imgs"] = str(notes)
    with pytest.raises(FormError, match="Query images: there is no folder or image"):
        build_config(values)


def test_database_images_cannot_be_a_single_image(values, tmp_path):
    image = tmp_path / "db" / "z1_left_1.jpg"
    image.write_bytes(b"")
    values["db_imgs"] = str(image)
    with pytest.raises(FormError, match="Database images: there is no folder"):
        build_config(values)


def test_given_path_that_does_not_exist_is_refused(values, tmp_path):
    values["db_labels"] = str(tmp_path / "labels.csv")
    values["db_bundle"] = str(tmp_path / "bundle")
    with pytest.raises(FormError) as error:
        build_config(values)
    assert str(error.value).splitlines() == [
        f"Database labels: there is no label table {tmp_path / 'labels.csv'}",
        f"Saved database: there is no folder {tmp_path / 'bundle'}",
    ]


def test_folder_given_as_a_label_table_is_refused(values, tmp_path):
    values["q_labels"] = str(tmp_path / "query")
    with pytest.raises(FormError, match="Query labels: there is no label table"):
        build_config(values)


def test_label_table_chosen_without_a_path_is_refused(values):
    """Not taken as "from the filenames", which would label the images wrong."""
    values["db_labels"] = ""
    with pytest.raises(FormError, match="Database labels: choose a label table, or"):
        build_config(values)


@pytest.mark.parametrize(
    "key, value, message",
    [
        ("topN_ids_match", 1, "Candidate IDs kept"),
        ("topN_ids_match", 16, "Candidate IDs kept"),
        ("nr_kps", 0, "Keypoints per image"),
        ("nr_kps", "150", "Keypoints per image"),
        ("min_kps_ratio", 1.5, "Keypoint minimum"),
        ("min_kps_ratio", "0.5", "Keypoint minimum"),
        ("min_kps_ratio", True, "Keypoint minimum"),
        ("seed", -1, "Random seed"),
        ("seed", True, "Random seed"),
        ("viewpoint_mismatch_threshold", 181, "Viewpoint mismatch"),
        ("save_matches", "yes", "Save the keypoint matches"),
        ("search", "fast", "Search"),
        ("log_level", "LOUD", "Detail of the log shown"),
    ],
)
def test_value_rapid_would_refuse_is_named_once(values, key, value, message):
    values[key] = value
    with pytest.raises(FormError) as error:
        build_config(values)
    assert len(str(error.value).splitlines()) == 1
    assert str(error.value).startswith(message)


# ---------------------------------------------------------------------------
# The settings of the review
# ---------------------------------------------------------------------------


def test_review_settings_of_a_run_folder(tmp_path):
    (tmp_path / RUN_FILE).write_text("{}", encoding="utf-8")
    settings = review_settings(
        {**default_values(), RUN_DIR: str(tmp_path), DB_FOLDER: str(tmp_path)}
    )
    assert settings == {
        RUN_DIR: str(tmp_path),
        QUERY_FOLDER: None,
        DB_FOLDER: str(tmp_path),
    }


def test_review_problems_are_all_named(tmp_path):
    with pytest.raises(FormError) as error:
        review_settings(
            {
                RUN_DIR: str(tmp_path),  # a folder, but not of a run
                QUERY_FOLDER: str(tmp_path / "missing"),
            }
        )
    lines = str(error.value).splitlines()
    assert lines[0] == f"Query images: there is no folder {tmp_path / 'missing'}"
    assert lines[1].startswith(f"Run folder: {tmp_path} has no run.json")
    assert len(lines) == 2


def test_review_without_a_run_folder_is_refused():
    with pytest.raises(FormError, match="Run folder: choose a folder."):
        review_settings(default_values())


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def test_run_command_starts_rapid_with_this_python(tmp_path):
    command = run_command(tmp_path / "run.yaml")
    assert command[0] == sys.executable
    assert command[-4:] == ["-m", "rapid.RAPID", "--config", str(tmp_path / "run.yaml")]


def test_run_folders_are_next_to_the_database_images(tmp_path):
    config = {"db_imgs": str(tmp_path / "db") + "/"}
    assert runs_dir(config) == tmp_path / "saved_RAPID" / "runs"
    assert existing_runs(config) == set()  # no run yet: the folder is not there


def _finished_run(config, name):
    run_dir = runs_dir(config) / name
    run_dir.mkdir(parents=True)
    (run_dir / RUN_FILE).write_text("{}", encoding="utf-8")
    return run_dir


def test_new_run_folder_is_the_one_that_was_not_there_before(tmp_path):
    config = {"db_imgs": str(tmp_path / "db")}
    _finished_run(config, "2026-12-08_10-00-00")
    before = existing_runs(config)
    assert before == {"2026-12-08_10-00-00"}
    assert new_run_dir(config, before) is None
    new = _finished_run(config, "2026-12-08_11-00-00")
    assert new_run_dir(config, before) == new


def test_run_folder_without_its_run_json_is_not_a_finished_run(tmp_path):
    config = {"db_imgs": str(tmp_path / "db")}
    (runs_dir(config) / "2026-12-08_10-00-00").mkdir(parents=True)
    assert new_run_dir(config, set()) is None


def test_of_two_new_run_folders_the_last_one_counts(tmp_path):
    config = {"db_imgs": str(tmp_path / "db")}
    _finished_run(config, "2026-12-08_10-00-00")
    last = _finished_run(config, "2026-12-08_10-00-00-2")
    assert new_run_dir(config, set()) == last


# ---------------------------------------------------------------------------
# The output of the run
# ---------------------------------------------------------------------------


def test_log_keeps_the_lines_in_whatever_pieces_they_arrive():
    log = ProcessLog()
    log.feed("Loading the data")
    log.feed("base\nDone\n")
    assert log.lines == ["Loading the database", "Done", ""]
    assert log.text == "Loading the database\nDone"


def test_progress_bar_rewrites_its_line():
    log = ProcessLog()
    log.feed("Start\n 10%|#\r 50%|#####\r")
    assert log.text == "Start\n 50%|#####"
    log.feed("100%|##########\nEnd\n")
    assert log.text == "Start\n100%|##########\nEnd"


def test_windows_line_ends_do_not_empty_the_line():
    log = ProcessLog()
    log.feed("one\r\ntwo\r\n")
    assert log.text == "one\ntwo"


def test_log_keeps_only_its_last_lines():
    log = ProcessLog(max_lines=3)
    log.feed("".join(f"{i}\n" for i in range(10)))
    assert log.lines == ["8", "9", ""]


def test_tail_has_the_last_lines_that_are_not_empty():
    log = ProcessLog()
    log.feed("a\n\nb\n  \nc\n")
    assert log.tail(2) == "b\nc"
