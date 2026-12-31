"""
settings.py - what the GUI remembers between two starts: the values
of the start screen, the size of the window and the view of the review.

They are in one text file of the user, RAPID.ini: on Linux in ~/.config/RAPID/,
on Windows in %APPDATA%\\RAPID\\ (Qt's settings in the INI format).
Deleting the file starts from the defaults
again. A value is stored as JSON, so a number stays a number and a switch a
switch; a value that cannot be read is left out, and its default is used.
"""

from __future__ import annotations

import json

from PySide6.QtCore import QByteArray, QSettings

ORGANIZATION = "RAPID"
APPLICATION = "RAPID"

# The keys
START_VALUES = "start/values"  # {field key: value}
START_MODE = "start/mode"
START_LAST_FOLDER = "start/last_folder"  # where the next file dialog opens
WINDOW_GEOMETRY = "window/geometry"
REVIEW_VIEW = "review/view"  # ReviewSession.view_settings()


def settings() -> QSettings:
    """The settings file of the user."""
    return QSettings(
        QSettings.Format.IniFormat,
        QSettings.Scope.UserScope,
        ORGANIZATION,
        APPLICATION,
    )


def read(key: str, default=None):
    """The value stored under ``key``; ``default`` if there is none or it
    cannot be read."""
    text = settings().value(key)
    if not isinstance(text, str):
        return default
    try:
        return json.loads(text)
    except ValueError:
        return default


def write(key: str, value) -> None:
    """Store ``value`` (anything JSON can hold) under ``key``."""
    store = settings()
    store.setValue(key, json.dumps(value))
    store.sync()


def read_bytes(key: str) -> QByteArray | None:
    """A value Qt gave as bytes (the window's geometry), or None."""
    value = settings().value(key)
    return value if isinstance(value, QByteArray) else None


def write_bytes(key: str, value: QByteArray) -> None:
    store = settings()
    store.setValue(key, value)
    store.sync()
