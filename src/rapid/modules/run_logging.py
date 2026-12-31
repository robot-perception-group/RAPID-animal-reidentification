"""
run_logging.py - one log file per run, so every result can be traced back.

WHO DOES WHAT
-------------
- Every module creates its own logger at the top of the file::

      logger = logging.getLogger(__name__)   # e.g. "rapid.modules.database"

  Modules only *send* messages (``logger.info(...)``, ``logger.debug(...)``).
  They never decide where the messages end up.

- Only the programs (``RAPID.main``, ``FalseTagFinder.main``) decide that, by
  running inside ``with run_logging(...)``. It attaches two handlers to the
  ``"rapid"`` logger. Because logger names form a dotted tree, every module logger
  (``rapid.modules.*``) passes its messages up to ``"rapid"`` and so reaches both:

  * FILE    -> ``<save_dir>/logs/<program>_<YYYYmmdd-HHMMSS>.log``, level DEBUG:
               everything, including per-image values. This is the trace.
  * CONSOLE -> the terminal, level ``log_level`` from the config (default INFO):
               short and readable, does not break the tqdm progress bars.

- When the ``with`` block ends, the handlers are removed and the file is closed,
  also when the run crashes (the traceback is written to the file first).

LEVELS (which one to use when writing a message)
------------------------------------------------
- DEBUG:   internal values, one line per image (ratios, top-N, keypoint counts).
- INFO:    milestones and decisions (database built or loaded, summary numbers).
- WARNING: something was skipped or is unreliable, but the run continues.
- ERROR:   the run (or a part of it) failed.
"""

from __future__ import annotations

import contextlib
import logging
import platform
import subprocess
from collections.abc import Iterator, Mapping
from datetime import datetime
from importlib import metadata
from pathlib import Path

from tqdm import tqdm

from rapid.version import rapid_version

logger = logging.getLogger(__name__)

# Parent of all RAPID module loggers; handlers are attached here.
PACKAGE_LOGGER = "rapid"

# Each file line: when, how important, which module, what.
FILE_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

# Accepted values of the ``log_level`` config key (Python 3.10 has no public
# name -> level mapping, so it is spelled out).
LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}

# Package versions written into the log header (numbers can change between them).
LOGGED_PACKAGES = (
    "numpy",
    "opencv-python",
    "annoy",
    "pandas",
    "scipy",
    "statsmodels",
)


# =============================================================================
#                               HANDLERS
# =============================================================================


class _TqdmStreamHandler(logging.StreamHandler):
    """Console handler that prints through ``tqdm.write``.

    A plain print while a tqdm progress bar is running splits the bar into
    several broken lines. ``tqdm.write`` moves the bar out of the way, prints the
    message and redraws the bar below it.
    """

    def emit(self, record: logging.LogRecord) -> None:
        try:
            tqdm.write(self.format(record), file=self.stream)
        except Exception:
            self.handleError(record)


class _ConsoleFormatter(logging.Formatter):
    """Plain text for INFO, ``LEVEL: text`` for everything else, no tracebacks.

    Tracebacks are left out on purpose: they go to the log file, and Python
    prints the traceback of a crash to the terminal anyway.
    """

    def __init__(self) -> None:
        super().__init__("%(message)s")

    def format(self, record: logging.LogRecord) -> str:
        # Work on a copy: formatters cache the traceback text on the record, and
        # the file handler must still see the full traceback.
        record = logging.makeLogRecord(record.__dict__)
        record.exc_info = None
        record.exc_text = None
        message = super().format(record)
        if record.levelno == logging.INFO:
            return message
        return f"{record.levelname}: {message}"


# =============================================================================
#                               SETUP
# =============================================================================


def parse_log_level(value: str | None) -> int:
    """Turn the ``log_level`` config value into a logging level number.

    ``None`` (key missing or left empty in the YAML) means INFO. Anything that
    is not one of ``LOG_LEVELS`` raises a ValueError naming the allowed values.
    """
    if value is None:
        return logging.INFO
    level = LOG_LEVELS.get(str(value).strip().upper())
    if level is None:
        raise ValueError(
            f"log_level must be one of {', '.join(LOG_LEVELS)}, got {value!r}"
        )
    return level


def make_run_dir(save_dir: str | Path) -> Path:
    """Create and return a new folder ``<save_dir>/runs/<YYYY-mm-dd_HH-MM-SS>``
    for the outputs of one run, so a run never overwrites an earlier one.

    If a run started in the same second already has that folder, ``-2``,
    ``-3``, ... is appended to the name.
    """
    base = Path(save_dir) / "runs" / f"{datetime.now():%Y-%m-%d_%H-%M-%S}"
    base.parent.mkdir(parents=True, exist_ok=True)
    run_dir, n = base, 1
    while True:
        try:
            run_dir.mkdir()
            return run_dir
        except FileExistsError:
            n += 1
            run_dir = base.with_name(f"{base.name}-{n}")


@contextlib.contextmanager
def run_logging(
    save_dir: str | Path, program: str, console_level: str | None = "INFO"
) -> Iterator[Path]:
    """Log to ``<save_dir>/logs/<program>_<timestamp>.log`` and the console.

    Usage::

        with run_logging(save_dir, "RAPID", cfg.get("log_level")) as log_path:
            ...  # the whole run

    Args:
    - save_dir: output folder of the run; the ``logs`` sub-folder is created.
    - program: name used in the file name, e.g. "RAPID" or "FalseTagFinder".
    - console_level: minimum level shown in the terminal (see ``LOG_LEVELS``).
      The file always receives everything from DEBUG up.

    Yields:
    - the path of the log file.

    A crash inside the block is logged (with traceback, in the file) and then
    raised again unchanged, so callers and tests still see the exception.
    """
    level = parse_log_level(console_level)

    log_dir = Path(save_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{program}_{datetime.now():%Y%m%d-%H%M%S}.log"

    # mode="a": two runs started within the same second share one file instead of
    # the second one silently overwriting the first.
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(FILE_FORMAT))

    console_handler = _TqdmStreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(_ConsoleFormatter())

    pkg_logger = logging.getLogger(PACKAGE_LOGGER)
    previous_level = pkg_logger.level
    # The logger itself lets everything through; each handler then filters
    # with its own level (file: DEBUG, console: the configured level).
    pkg_logger.setLevel(logging.DEBUG)
    pkg_logger.addHandler(file_handler)
    pkg_logger.addHandler(console_handler)
    try:
        yield log_path
    except KeyboardInterrupt:
        logger.warning("Run interrupted by the user (Ctrl+C).")
        raise
    except BaseException as exc:
        # BaseException also covers SystemExit from the exit() calls that are
        # still in the code, so those stops are recorded too.
        logger.error(
            "Run failed: %s: %s (traceback in %s)",
            type(exc).__name__,
            exc,
            log_path,
            exc_info=True,
        )
        raise
    finally:
        # Always detach and close, otherwise a second run in the same Python
        # process (tests, notebooks) would write every line twice, and Windows
        # would keep the old log file locked.
        for handler in (file_handler, console_handler):
            pkg_logger.removeHandler(handler)
            handler.close()
        pkg_logger.setLevel(previous_level)


# =============================================================================
#                               RUN HEADER
# =============================================================================


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def code_versions() -> dict:
    """RAPID, git, Python and package versions, e.g. for run.json."""
    return {
        "rapid": rapid_version(),
        "git": _git_version(),
        "python": platform.python_version(),
        **{name: _package_version(name) for name in LOGGED_PACKAGES},
    }


def _git_version() -> str:
    """``git describe`` of the checkout this code runs from, or a short reason
    why it is unknown (e.g. installed without git). ``-dirty`` at the end means
    the code had uncommitted changes, so results may not match any commit."""
    try:
        result = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--tags"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown (git not available)"
    if result.returncode != 0:
        return "unknown (not a git checkout)"
    return result.stdout.strip()


def log_run_header(
    program: str, config_path: str | Path, cfg: Mapping, log_path: Path
) -> None:
    """Write what is needed to reproduce the run: versions and the full config.

    Only the first line is INFO (shown in the terminal); the rest is DEBUG and
    therefore only in the log file.
    """
    logger.info("%s %s started. Full log: %s", program, rapid_version(), log_path)
    logger.debug("Code version (git): %s", _git_version())
    logger.debug("Python %s on %s", platform.python_version(), platform.platform())
    logger.debug(
        "Packages: %s",
        ", ".join(f"{name} {_package_version(name)}" for name in LOGGED_PACKAGES),
    )
    logger.debug("Config file: %s", Path(config_path).resolve())
    for key in sorted(cfg):
        logger.debug("  config %s = %r", key, cfg[key])
