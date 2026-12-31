"""
Unit tests for what the GUI remembers between two starts
(``rapid.gui.settings``): the file, and what a value that cannot be
read gives.

Every test has an empty settings file of its own in a temporary folder
(``gui_settings_in_a_temp_folder`` in conftest.py). What the start screen, the
window and the review remember is tested with them.
"""

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6", reason="needs the GUI install: rapid[gui]")

from PySide6.QtCore import QByteArray  # noqa: E402

from rapid.gui import settings  # noqa: E402

pytestmark = pytest.mark.unit


def test_values_keep_their_type(gui_settings_in_a_temp_folder):
    value = {"nr_kps": 300, "viewpoint_enabled": True, "below": "", "x": 0.5}
    settings.write("start/values", value)
    assert settings.read("start/values") == value
    # one text file of the user, in the folder of the test here; compared as
    # paths, because Qt writes the name with "/" on Windows too
    path = gui_settings_in_a_temp_folder / "RAPID" / "RAPID.ini"
    assert Path(settings.settings().fileName()) == path
    assert path.is_file()


def test_missing_or_unreadable_value_gives_the_default():
    assert settings.read("start/mode", "run") == "run"
    store = settings.settings()
    store.setValue("start/mode", "{not json")
    store.sync()
    assert settings.read("start/mode", "run") == "run"


def test_bytes_are_kept_as_bytes():
    assert settings.read_bytes(settings.WINDOW_GEOMETRY) is None
    settings.write_bytes(settings.WINDOW_GEOMETRY, QByteArray(b"\x01\x02"))
    assert bytes(settings.read_bytes(settings.WINDOW_GEOMETRY).data()) == b"\x01\x02"
    settings.write(settings.WINDOW_GEOMETRY, "text")
    assert settings.read_bytes(settings.WINDOW_GEOMETRY) is None
