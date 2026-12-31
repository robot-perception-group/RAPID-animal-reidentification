"""
conftest.py - shared test setup ("fixtures") for the whole test suite.

HOW THIS FILE IS USED
---------------------
pytest automatically imports every ``conftest.py`` before running tests. Anything
decorated with ``@pytest.fixture`` here can be requested by ANY test simply by
naming it as a function argument, e.g.::

    def test_something(sift, small_subset):
        ...

pytest sees the argument names, calls the matching fixture functions, and passes
in their return values. Nothing has to be imported in the test files.

FIXTURE SCOPES
--------------
- default ("function"): the fixture is re-created for every single test.
- ``scope="session"``: created ONCE for the whole test run and shared. Used for
  expensive things (copying images, building a small database) so they
  are not repeated in every test. Session fixtures must therefore be treated as
  READ-ONLY by the tests; anything a test writes goes into its own ``tmp_path``.

WHY COPY THE IMAGES
---------------------
RAPID writes its outputs (``saved_RAPID/``) NEXT TO the database folder. If tests
ran directly on ``data/demo/...`` or ``tests/data/...`` they would litter the
repository. Instead every fixture copies the images it needs into a temporary
folder that pytest creates (and cleans up) outside the repo.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pytest

# Use a non-interactive matplotlib backend: tests must never open plot windows,
# and CI machines have no display. Must happen before pyplot is imported anywhere.
matplotlib.use("Agg")


# -----------------------------------------------------------------------------
# Paths to the demo data shipped in the repository
# -----------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = REPO_ROOT / "data" / "demo"
DEMO_DB_DIR = DEMO_DIR / "rapid_demo" / "database"
DEMO_QUERY_DIR = DEMO_DIR / "rapid_demo" / "query"
DEMO_FTF_DIR = DEMO_DIR / "falsetagfinder_demo"
DEMO_RENAME_DIR = DEMO_DIR / "example_rename"
DEMO_RENAME_XLSX = DEMO_DIR / "example_rename.xlsx"

# Same settings RAPID uses in production (see RAPID.main / config_RAPID.yaml).
NR_KPS = 150  # SIFT keypoints per image
DESC_DIM = 128  # SIFT descriptor length
METRIC = "euclidean"  # Annoy distance metric

# -----------------------------------------------------------------------------
# The small real-image subset used by the integration tests
# -----------------------------------------------------------------------------
# tests/data/subset: plains zebras of StripeSpotter, the test data only.
# 4 animals x 4 database images + 1 query image per animal = 20 images.
# z1 and z10 are chosen ON PURPOSE: "z1" is a string prefix of "z10", which lets
# the integration tests expose the ID-prefix-confusion bug.
SUBSET_DB_IMAGES = [
    "z1_left_img-0000001.jpg",
    "z1_left_img-0000002.jpg",
    "z1_left_img-0000004.jpg",
    "z1_left_img-0000005.jpg",
    "z10_left_img-0000110.jpg",
    "z10_left_img-0000111.jpg",
    "z10_left_img-0000113.jpg",
    "z10_left_img-0000114.jpg",
    "z11_left_img-0000140.jpg",
    "z11_left_img-0000142.jpg",
    "z11_left_img-0000143.jpg",
    "z11_left_img-0000144.jpg",
    "z12_left_img-0000177.jpg",
    "z12_left_img-0000178.jpg",
    "z12_left_img-0000180.jpg",
    "z12_left_img-0000181.jpg",
]
SUBSET_QUERY_IMAGES = [
    "z1_left_img-0000003.jpg",
    "z10_left_img-0000112.jpg",
    "z11_left_img-0000141.jpg",
    "z12_left_img-0000176.jpg",
]
SUBSET_IDS = ["z1", "z10", "z11", "z12"]
SUBSET_DIR = REPO_ROOT / "tests" / "data" / "subset"
SUBSET_DB_DIR = SUBSET_DIR / "database"
SUBSET_QUERY_DIR = SUBSET_DIR / "query"


@dataclass(frozen=True)
class Subset:
    """Locations of a copied image subset (database + query folder)."""

    root: Path  # parent folder; RAPID would write saved_RAPID/ here
    db_dir: Path
    query_dir: Path


def _copy_files(names: list[str], src_dir: Path, dst_dir: Path) -> None:
    """Copy the named files from src_dir into a (new) dst_dir."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy2(src_dir / name, dst_dir / name)


# -----------------------------------------------------------------------------
# With or without annoy
# -----------------------------------------------------------------------------
# RAPID_TEST_SEARCH=annoy: annoy must load, or the tests stop (for the CI, where a
# missing annoy must not pass unnoticed as a run with the exact search).
# RAPID_TEST_SEARCH=exact: annoy is switched off, as on a computer that blocks
# it, so every test runs on the exact search.
# Not set: annoy if it loads, else the exact search, as a run does.
TEST_SEARCH_ENV = "RAPID_TEST_SEARCH"


def pytest_configure(config):
    wanted = os.environ.get(TEST_SEARCH_ENV)
    if not wanted:
        return
    from rapid.modules import search_index

    if wanted == "exact":
        search_index.AnnoyIndex = None
        search_index.ANNOY_ERROR = f"ImportError: off by {TEST_SEARCH_ENV}"
        search_index.ANNOY_BLOCKED = False
    elif wanted != "annoy":
        raise pytest.UsageError(f"{TEST_SEARCH_ENV} must be annoy or exact")
    elif search_index.AnnoyIndex is None:
        raise pytest.UsageError(f"annoy is not loaded: {search_index.ANNOY_ERROR}")


# =============================================================================
#                                  FIXTURES
# =============================================================================


@pytest.fixture
def needs_annoy() -> None:
    """Skip a test of annoy itself where annoy cannot be loaded."""
    from rapid.modules import search_index

    if search_index.AnnoyIndex is None:
        pytest.skip(f"annoy cannot be loaded: {search_index.ANNOY_ERROR}")


@pytest.fixture(params=["annoy", "exact"])
def search(request) -> str:
    """Runs a test once with each search; annoy only where it can be loaded."""
    if request.param == "annoy":
        request.getfixturevalue("needs_annoy")
    return request.param


@pytest.fixture
def blocked_annoy(monkeypatch) -> str:
    """A computer that cannot load annoy; the error it gives."""
    from rapid.modules import search_index

    error = "ImportError: An Application Control policy has blocked this file."
    monkeypatch.setattr(search_index, "AnnoyIndex", None)
    monkeypatch.setattr(search_index, "ANNOY_ERROR", error)
    monkeypatch.setattr(search_index, "ANNOY_BLOCKED", True)
    return error


@pytest.fixture(autouse=True)
def gui_settings_in_a_temp_folder(tmp_path_factory):
    """The GUI remembers its values in the user's RAPID.ini
    (rapid.gui.settings). Every test gets an empty one of its own in a
    temporary folder, so the tests never read or change the real file and do
    not see each other's values. Nothing to do without the GUI install."""
    try:
        from PySide6.QtCore import QSettings
    except ImportError:
        yield None
        return
    folder = tmp_path_factory.mktemp("settings")
    QSettings.setPath(
        QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(folder)
    )
    yield folder


@pytest.fixture(scope="session")
def demo_data_available() -> None:
    """Skip (not fail) tests that need demo data if it is missing, e.g. in a
    stripped-down checkout. Request this fixture in any test using demo images."""
    if not DEMO_DB_DIR.is_dir() or not DEMO_QUERY_DIR.is_dir():
        pytest.skip(f"demo data not found under {DEMO_DIR}")


@pytest.fixture(scope="session")
def demo_paths(demo_data_available) -> dict:
    """The demo-data paths as a fixture, so test files never need to import
    conftest.py directly (pytest discourages that)."""
    return {
        "db_dir": DEMO_DB_DIR,
        "query_dir": DEMO_QUERY_DIR,
        "ftf_dir": DEMO_FTF_DIR,
        "rename_dir": DEMO_RENAME_DIR,
        "rename_xlsx": DEMO_RENAME_XLSX,
    }


@pytest.fixture
def sift():
    """A fresh SIFT extractor configured exactly like RAPID's.
    Function-scoped because OpenCV objects are cheap and not guaranteed to be
    safe to share."""
    return cv2.SIFT.create(nfeatures=NR_KPS)


@pytest.fixture(scope="session")
def small_subset(tmp_path_factory) -> Subset:
    """Copy the 20-image subset (see SUBSET_* above) into a temporary folder.

    Session-scoped: copied once, shared by all integration tests. READ-ONLY -
    tests that need to change files must make their own copy.
    """
    root = tmp_path_factory.mktemp("small_subset")
    subset = Subset(root=root, db_dir=root / "db", query_dir=root / "query")
    _copy_files(SUBSET_DB_IMAGES, SUBSET_DB_DIR, subset.db_dir)
    _copy_files(SUBSET_QUERY_IMAGES, SUBSET_QUERY_DIR, subset.query_dir)
    return subset


@pytest.fixture(scope="session")
def small_db(small_subset, tmp_path_factory):
    """Build a RAPID database (search index + index map) from the small subset ONCE.

    Returns a dict with "index" and "idx_map" (what ``build_db`` returns), so
    tests can use the database without paying the build cost again. READ-ONLY.
    """
    # Imported here (not at file top) so that a broken import in the package
    # only breaks the tests that need it, not the collection of the whole suite.
    from rapid.modules.database import build_db

    index, idx_map = build_db(
        image_dir=str(small_subset.db_dir),
        feat_extractor=cv2.SIFT.create(nfeatures=NR_KPS),
        dim=DESC_DIM,
        metric=METRIC,
    )
    return {"index": index, "idx_map": idx_map}


@pytest.fixture(scope="session")
def small_bundle(small_db, small_subset, tmp_path_factory) -> Path:
    """The small database saved as a database bundle, ONCE: the
    folder to pass as db_bundle. Its ratios come from the database analysis
    with the default settings (topN_ids_match 10, conf_score_limit 500, seed
    42). READ-ONLY."""
    from rapid.modules.bundle import save_bundle
    from rapid.modules.db_analysis import database_ratios, fit_confidence_curves
    from rapid.modules.img_processing import PREPROC_WIDTH
    from rapid.modules.labels import labels_from_filenames
    from rapid.modules.search_index import ANNOY_TREES
    from rapid.modules.utils import DEFAULT_SEED

    labels = labels_from_filenames(small_subset.db_dir)
    ratios = database_ratios(
        small_subset.db_dir, 10, small_db["idx_map"], small_db["index"], n=500
    )
    settings = {
        "seed": DEFAULT_SEED,
        "metric": METRIC,
        "dim": DESC_DIM,
        "annoy_trees": ANNOY_TREES,
        "nr_kps": NR_KPS,
        "min_kps_ratio": 0.5,
        "preproc_width": PREPROC_WIDTH,
        # the small subset gives only ~16 ratios per curve
        "min_ratios_for_conf": 2,
    }
    curves = fit_confidence_curves(
        ratios["closed_correct"], ratios["closed_false"], ratios["open"], 2
    )
    folder = tmp_path_factory.mktemp("small_bundle") / "database"
    return save_bundle(
        folder,
        small_db["index"],
        small_db["idx_map"],
        labels,
        ratios,
        settings,
        curves,
        image_dir=small_subset.db_dir,
    )


@pytest.fixture
def synthetic_bgr_image() -> np.ndarray:
    """A deterministic 300x400 colour (BGR) image with texture.

    Used by unit tests so they don't depend on demo files. A fixed random seed
    makes the image identical on every run and every machine.
    """
    rng = np.random.default_rng(seed=0)
    img = rng.integers(0, 256, size=(300, 400, 3), dtype=np.uint8)
    # Draw a few shapes so the image has structure (edges/corners), not only noise.
    cv2.rectangle(img, (50, 50), (150, 200), (255, 255, 255), thickness=-1)
    cv2.circle(img, (280, 150), 60, (0, 0, 0), thickness=-1)
    return img
