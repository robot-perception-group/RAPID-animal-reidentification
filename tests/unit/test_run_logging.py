"""
Unit tests for ``rapid.modules.run_logging`` (the per-run log file).

Each test opens ``run_logging`` on its own ``tmp_path``, sends a few messages
through a module-style logger and checks what ended up in the file / terminal.
``capsys`` is a built-in pytest fixture that captures what is printed to the
terminal (stdout / stderr) during the test.
"""

import logging
from datetime import datetime

import pytest

import rapid.modules.run_logging as run_logging_module
from rapid.modules.run_logging import (
    PACKAGE_LOGGER,
    log_run_header,
    make_run_dir,
    parse_log_level,
    run_logging,
)

pytestmark = pytest.mark.unit

# A logger named like a RAPID module, so it is a child of the "rapid" logger.
module_logger = logging.getLogger("rapid.modules.fake_module")


def _only_log_file(save_dir):
    files = list((save_dir / "logs").glob("*.log"))
    assert len(files) == 1, files
    return files[0]


# =============================================================================
# parse_log_level
# =============================================================================


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, logging.INFO),  # key missing / empty in the YAML
        ("INFO", logging.INFO),
        ("debug", logging.DEBUG),  # case does not matter
        (" Warning ", logging.WARNING),  # surrounding spaces do not matter
    ],
)
def test_parse_log_level_accepts_names(value, expected):
    assert parse_log_level(value) == expected


def test_parse_log_level_rejects_unknown_names_with_clear_message():
    with pytest.raises(ValueError, match="DEBUG, INFO, WARNING"):
        parse_log_level("verbose")


# =============================================================================
# make_run_dir: one output folder per run
# =============================================================================


def test_run_dirs_are_named_by_start_time_and_never_reused(tmp_path, monkeypatch):
    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 4, 15, 30, 12)

    monkeypatch.setattr(run_logging_module, "datetime", FixedClock)

    # Three runs started in the same second get three folders
    dirs = [make_run_dir(tmp_path / "saved_RAPID") for _ in range(3)]

    runs = tmp_path / "saved_RAPID" / "runs"
    assert dirs == [
        runs / "2026-12-04_15-30-12",
        runs / "2026-12-04_15-30-12-2",
        runs / "2026-12-04_15-30-12-3",
    ]
    assert all(d.is_dir() for d in dirs)


# =============================================================================
# run_logging: where messages go
# =============================================================================


def test_file_gets_everything_console_only_its_level(tmp_path, capsys):
    with run_logging(tmp_path, "RAPID", console_level="INFO") as log_path:
        module_logger.debug("per-image detail")
        module_logger.info("milestone")
        module_logger.warning("something skipped")

    # File: all three, with level and module name in every line.
    text = log_path.read_text(encoding="utf-8")
    assert "DEBUG    | rapid.modules.fake_module | per-image detail" in text
    assert "INFO     | rapid.modules.fake_module | milestone" in text
    assert "WARNING  | rapid.modules.fake_module | something skipped" in text

    # Console: no DEBUG; INFO without prefix, WARNING with prefix.
    console = capsys.readouterr().err
    assert "per-image detail" not in console
    assert "milestone\n" in console and "INFO:" not in console
    assert "WARNING: something skipped" in console


def test_log_file_location_and_name(tmp_path):
    with run_logging(tmp_path, "FalseTagFinder") as log_path:
        pass
    assert log_path.parent == tmp_path / "logs"
    assert log_path.name.startswith("FalseTagFinder_")
    assert log_path.suffix == ".log"
    assert _only_log_file(tmp_path) == log_path


def test_handlers_are_removed_after_the_run(tmp_path):
    # Otherwise a second run in the same process (tests, notebooks) would write
    # every message twice and keep the first file open.
    pkg_logger = logging.getLogger(PACKAGE_LOGGER)
    handlers_before = list(pkg_logger.handlers)
    level_before = pkg_logger.level

    with run_logging(tmp_path / "run1", "RAPID") as first_log:
        module_logger.info("first run")
    with run_logging(tmp_path / "run2", "RAPID") as second_log:
        module_logger.info("second run")

    assert pkg_logger.handlers == handlers_before
    assert pkg_logger.level == level_before
    assert first_log.read_text(encoding="utf-8").count("first run") == 1
    assert "second run" not in first_log.read_text(encoding="utf-8")
    assert second_log.read_text(encoding="utf-8").count("second run") == 1


def test_crash_is_logged_with_traceback_and_re_raised(tmp_path, capsys):
    with pytest.raises(ZeroDivisionError):
        with run_logging(tmp_path, "RAPID") as log_path:
            1 / 0  # noqa: B018 - the point is to raise inside the block

    text = log_path.read_text(encoding="utf-8")
    assert "Run failed: ZeroDivisionError" in text
    assert "Traceback (most recent call last)" in text  # full traceback in file
    console = capsys.readouterr().err
    assert "ERROR: Run failed: ZeroDivisionError" in console
    assert "Traceback" not in console  # Python prints it once itself


# =============================================================================
# log_run_header
# =============================================================================


def test_run_header_records_versions_and_full_config(tmp_path, capsys):
    cfg_file = tmp_path / "config_RAPID.yaml"
    cfg_file.write_text("dummy")
    cfg = {"nr_kps": 150, "db_imgs": "/data/db", "db_annoy_index_path": None}

    with run_logging(tmp_path, "RAPID") as log_path:
        log_run_header("RAPID", cfg_file, cfg, log_path)

    text = log_path.read_text(encoding="utf-8")
    assert "RAPID " in text and "started" in text
    assert "Code version (git):" in text
    assert "Python " in text and "numpy " in text
    assert str(cfg_file.resolve()) in text
    for line in [
        "config db_annoy_index_path = None",
        "config db_imgs = '/data/db'",
        "config nr_kps = 150",
    ]:
        assert line in text
    # Only the "started" line is shown in the terminal; details stay in the file.
    console = capsys.readouterr().err
    assert "started" in console
    assert "config nr_kps" not in console
