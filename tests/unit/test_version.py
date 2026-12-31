"""
Unit tests for ``rapid.version`` (the RAPID version in the outputs).
"""

from importlib import metadata
from pathlib import Path

import pytest

from rapid import version
from rapid.version import (
    NOT_INSTALLED,
    rapid_version,
    stamp_figure,
    version_label,
)

pytestmark = pytest.mark.unit

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def test_version_is_the_one_in_pyproject():
    # Fails when pyproject.toml was changed without installing again (uv sync)
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    with open(PYPROJECT, "rb") as f:
        assert rapid_version() == tomllib.load(f)["project"]["version"]


def test_version_without_an_installed_package(monkeypatch):
    def not_found(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(version.metadata, "version", not_found)
    assert rapid_version() == NOT_INSTALLED


def test_label_names_rapid_and_the_version():
    assert version_label() == f"RAPID {rapid_version()}"


def test_figure_gets_the_label():
    pyplot = pytest.importorskip("matplotlib.pyplot")
    fig = pyplot.figure()
    try:
        stamp_figure(fig)
        assert [text.get_text() for text in fig.texts] == [version_label()]
    finally:
        pyplot.close(fig)
