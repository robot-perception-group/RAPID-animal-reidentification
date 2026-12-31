"""
version.py

The RAPID version written into the outputs. The number is written
once, in ``pyproject.toml``, and read here from the installed package, so a
checkout must be installed again (``uv sync``) after the number changes.
"""

from importlib import metadata

NOT_INSTALLED = "not installed"


def rapid_version() -> str:
    """The installed RAPID version, e.g. ``3.0.0.dev0``, or ``not installed``
    when the code runs without being installed."""
    try:
        return metadata.version("rapid")
    except metadata.PackageNotFoundError:
        return NOT_INSTALLED


def version_label() -> str:
    """``RAPID <version>``, the line written on plots and into saved files."""
    return f"RAPID {rapid_version()}"


def stamp_figure(fig) -> None:
    """Write ``RAPID <version>`` small into the bottom right corner of a
    matplotlib figure, before it is saved."""
    fig.text(
        0.995, 0.005, version_label(), ha="right", va="bottom", fontsize=7, color="grey"
    )
