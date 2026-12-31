"""
Fixtures shared by the end-to-end (E2E) tests only.

A conftest.py inside a sub-folder applies to the tests in that folder (and
below), in addition to the top-level tests/conftest.py.
"""

import csv
import os
import shutil
import sys
from pathlib import Path

import pytest
import yaml

from rapid.modules.search_index import resolve_search

# Expected results of the E2E runs, committed to the repository. Runs are
# deterministic (fixed seed, sorted file order), so a run must reproduce them
# exactly. When a change is MEANT to alter results (e.g. a bug fix), regenerate
# them with
#     RAPID_UPDATE_EXPECTED=1 pytest -m e2e
# and commit the changed files together with the change: their diff then shows
# exactly which predictions moved.
#
# Windows has a set of its own in expected/windows: OpenCV's Windows build
# computes other SIFT descriptors from the same pixels, so a few borderline
# predictions and confidences differ from Linux. A change that is meant to
# alter results updates both sets, each regenerated on its own system.
#
# The exact search (RAPID_TEST_SEARCH=exact, or a computer that cannot load annoy)
# finds other matches than annoy, so it has a set of its own too: exact/ in the
# folder of the system.
EXPECTED_DIR = Path(__file__).parent / "expected"
if sys.platform == "win32":
    EXPECTED_DIR = EXPECTED_DIR / "windows"
if resolve_search() == "exact":
    EXPECTED_DIR = EXPECTED_DIR / "exact"
UPDATE_ENV = "RAPID_UPDATE_EXPECTED"

# Keys every RAPID config needs. Values mirror config/config_RAPID.yaml defaults.
RAPID_DEFAULTS = {
    "db_bundle": None,
    "nr_kps": 150,
    "topN_ids_match": 10,
    "conf_score_limit": 500,
    "viewpoint_enabled": False,
    "viewpoint_mismatch_threshold": 60,
    "seed": 42,
    "log_level": "INFO",
}

FTF_DEFAULTS = {
    "db_bundle": None,
    "nr_kps": 150,
    "topN_ids_match": 10,
    "conf_score_limit": 500,
    "seed": 42,
    "log_level": "INFO",
}


@pytest.fixture(scope="session")
def write_config():
    """Return a function that writes a YAML config file and returns its path.

    Usage:  path = write_config(tmp_dir / "cfg.yaml", "rapid", db_imgs=...)
    ``kind`` picks the defaults ("rapid" or "falsetagfinder"); the keyword
    arguments override / add keys on top of them. Path values are converted to
    strings because YAML cannot store Path objects.
    """
    defaults_by_kind = {"rapid": RAPID_DEFAULTS, "falsetagfinder": FTF_DEFAULTS}

    def _write(path: Path, kind: str, **overrides) -> Path:
        overrides = {
            k: str(v) if isinstance(v, Path) else v for k, v in overrides.items()
        }
        cfg = {**defaults_by_kind[kind], **overrides}
        path.write_text(yaml.safe_dump(cfg))
        return path

    return _write


@pytest.fixture(scope="session")
def full_demo_copy(tmp_path_factory, demo_paths):
    """Copy the RAPID demo (data/demo/rapid_demo: database and query folders)
    into a temp folder, as database/ and query/.

    Session-scoped, so it is copied once even if several E2E tests use it.
    RAPID writes its outputs to <parent of db>/saved_RAPID.
    """
    root = tmp_path_factory.mktemp("full_demo")
    shutil.copytree(demo_paths["db_dir"], root / "database")
    shutil.copytree(demo_paths["query_dir"], root / "query")
    return root


@pytest.fixture(scope="session")
def ftf_demo_copy(tmp_path_factory, demo_paths):
    """Copy the FalseTagFinder demo (data/demo/falsetagfinder_demo: database/,
    its label table with planted errors and the list of those errors) into a
    temp folder. FalseTagFinder writes its outputs to
    <parent of db>/saved_FalseTagFinder."""
    root = tmp_path_factory.mktemp("ftf_demo")
    shutil.copytree(demo_paths["ftf_dir"] / "database", root / "database")
    for name in ["database_labels_with_errors.csv", "planted_errors.csv"]:
        shutil.copy2(demo_paths["ftf_dir"] / name, root / name)
    return root


@pytest.fixture(scope="session")
def expected_rows():
    """Return a function that compares rows to a committed expected CSV.

    Usage:  expected = expected_rows("rapid_predictions.csv", rows, fields)
    ``rows`` are dicts (e.g. from csv.DictReader); only ``fields`` are kept, in
    that order. Normally the expected file is read and returned for the test
    to compare. With RAPID_UPDATE_EXPECTED=1 the file is (re)written from
    ``rows`` first, so the comparison passes and the new file can be reviewed
    with ``git diff``.
    """

    def _expected(name: str, rows: list[dict], fields: list[str]) -> list[dict]:
        path = EXPECTED_DIR / name
        if os.environ.get(UPDATE_ENV) == "1":
            EXPECTED_DIR.mkdir(parents=True, exist_ok=True)
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                for row in sorted(rows, key=lambda r: r[fields[0]]):
                    writer.writerow({k: row[k] for k in fields})
        if not path.is_file():
            pytest.fail(f"{path} missing; create it with {UPDATE_ENV}=1 pytest -m e2e")
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    return _expected
