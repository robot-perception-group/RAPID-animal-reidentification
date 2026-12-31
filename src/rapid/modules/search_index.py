"""
search_index.py - the search index of a database: annoy, or the exact search.

The only module that imports annoy. Two ways to find the nearest database
descriptor of a query descriptor:

- annoy: random projection trees. Fast on any database size, approximate.
  The normal way.
- exact: ExactIndex compares every query descriptor with every database
  descriptor, with numpy only. Slower on a large database, and its matches are
  not always the ones annoy finds, so predictions and confidences can differ.

annoy is a compiled package that cannot be loaded everywhere: e.g. Windows'
Smart App Control blocks files it does not know. The config setting ``search``
picks the way (parse_search): "auto" takes annoy, and the exact search only if
annoy cannot be loaded. A run without annoy says so (run_report.search_warning).

- resolve_search(search): "annoy" or "exact", what a run uses
- search_facts(search), log_search(facts): what the run uses, for run.json, and
  the line or the warning in the log
- new_index(...), build_index(...): make an index of either kind
- index_vectors(index), index_from_vectors(...): its descriptors, and back
- search_of(index): which kind an index is
"""

import ctypes
import logging
import os

import numpy as np

from rapid.modules.run_report import search_warning
from rapid.modules.utils import SEARCH_ANNOY, SEARCH_AUTO, SEARCH_EXACT, parse_search


def _blocked_by_windows(error) -> bool:
    """Whether Windows refused to load a file by a policy, e.g. Smart App
    Control. The import error has no error number, only Windows' text for it, in
    the language of the system, so that text is looked up."""
    if os.name != "nt":
        return False
    # ERROR_SYSTEM_INTEGRITY_POLICY_VIOLATION, ERROR_ACCESS_DISABLED_BY_POLICY
    texts = (ctypes.FormatError(code).strip(" .\r\n") for code in (4551, 1260))
    return any(text in str(error) for text in texts)


# Why annoy cannot be used here (None if it can), and whether Windows blocked it
ANNOY_ERROR = None
ANNOY_BLOCKED = False
try:
    from annoy import AnnoyIndex
except ImportError as error:
    # Also a file the system refuses to load, not only a missing package
    AnnoyIndex = None
    ANNOY_ERROR = f"{type(error).__name__}: {error}".rstrip(".")
    ANNOY_BLOCKED = _blocked_by_windows(error)

logger = logging.getLogger(__name__)

# Number of random projection trees in every Annoy index RAPID builds.
ANNOY_TREES = 10

# Database rows compared at once by the exact search: keeps the distance table
# small (150 keypoints x 65536 rows x 4 bytes = 39 MB), whatever the database size
CHUNK_ROWS = 65536


class ExactIndex:
    """All database descriptors in one table, searched completely.

    Has the methods of an AnnoyIndex that build and read an index (add_item,
    set_seed, build, get_n_items, get_item_vector), so the code around it is
    the same for both. The search itself is ``nearest``: a whole image at once.
    """

    def __init__(self, dim, metric):
        if metric != "euclidean":
            raise ValueError(
                f"The exact search knows only the euclidean metric, got {metric!r}"
            )
        self.dim = dim
        self.vectors = np.empty((0, dim), np.float32)
        self._squares = np.empty(0, np.float32)
        self._added = []

    @classmethod
    def from_vectors(cls, vectors, metric):
        """An index of a finished table, one row per descriptor."""
        index = cls(vectors.shape[1], metric)
        index._set(vectors)
        return index

    def _set(self, vectors) -> None:
        self.vectors = np.asarray(vectors, np.float32).reshape(-1, self.dim)
        self._squares = np.einsum("ij,ij->i", self.vectors, self.vectors)

    def add_item(self, row, vector) -> None:
        if row != len(self._added):
            raise ValueError(f"Expected row {len(self._added)}, got {row}")
        self._added.append(np.array(vector, np.float32))

    def set_seed(self, seed) -> None:
        """Nothing in the exact search is random."""

    def build(self, n_trees, n_jobs=1) -> None:
        self._set(np.array(self._added, np.float32))
        self._added = []

    def get_n_items(self) -> int:
        return len(self.vectors)

    def get_item_vector(self, row) -> list:
        return self.vectors[row].tolist()

    def nearest(self, query_vectors, exclude_rows=()):
        """
        The nearest row of every query vector, without ``exclude_rows``.

        Returns (rows, distances), one entry per query vector. Of several rows
        at the same distance the first one is taken. If every row is excluded,
        the distances are infinite and the rows mean nothing.

        |q - x|^2 = |q|^2 + |x|^2 - 2qx: one matrix product per chunk. SIFT
        descriptors are whole numbers up to 255, for which float32 has no
        rounding error here, so the result is the same on every computer.
        """
        queries = np.asarray(query_vectors, np.float32).reshape(-1, self.dim)
        query_nr = np.arange(len(queries))
        query_squares = np.einsum("ij,ij->i", queries, queries)[:, None]
        excluded = np.unique(np.asarray(list(exclude_rows), np.int64))

        best = np.full(len(queries), np.inf, np.float32)
        rows = np.zeros(len(queries), np.int64)
        for start in range(0, len(self.vectors), CHUNK_ROWS):
            stop = start + CHUNK_ROWS
            table = queries @ self.vectors[start:stop].T
            table *= -2
            table += self._squares[start:stop]
            table += query_squares
            first, last = np.searchsorted(excluded, (start, stop))
            table[:, excluded[first:last] - start] = np.inf
            nearest = table.argmin(axis=1)
            distance = table[query_nr, nearest]
            closer = distance < best
            best[closer] = distance[closer]
            rows[closer] = nearest[closer] + start

        # The distance of each match from the vectors themselves: exactly 0 for
        # an identical vector, also when the vectors are not whole numbers
        found = np.isfinite(best)
        difference = queries[found] - self.vectors[rows[found]]
        best[found] = np.sqrt(np.einsum("ij,ij->i", difference, difference))
        return rows, best


# =============================================================================
#                           WHICH SEARCH A RUN USES
# =============================================================================


def resolve_search(search=SEARCH_AUTO) -> str:
    """SEARCH_ANNOY or SEARCH_EXACT: what the ``search`` setting means on this
    computer. Raises a RuntimeError if it asks for annoy and annoy cannot be
    loaded."""
    search = parse_search(search)
    if search == SEARCH_EXACT:
        return SEARCH_EXACT
    if AnnoyIndex is not None:
        return SEARCH_ANNOY
    if search == SEARCH_ANNOY:
        logger.debug("annoy could not be loaded: %s", ANNOY_ERROR)
        raise RuntimeError(
            "RAPID's default search (annoy) cannot be used because "
            + ("Windows blocked it" if ANNOY_BLOCKED else "it could not be loaded")
            + f'. Set "search" to "{SEARCH_AUTO}" or "{SEARCH_EXACT}" to run with '
            f"the exact search."
        )
    return SEARCH_EXACT


def search_facts(search=SEARCH_AUTO) -> dict:
    """The search of a run, for run.json: the setting, what is used, why annoy
    could not be loaded (None if it was, or was not asked for), and whether
    Windows blocked it."""
    setting = parse_search(search)
    used = resolve_search(setting)
    fell_back = setting == SEARCH_AUTO and used == SEARCH_EXACT
    return {
        "setting": setting,
        "used": used,
        "annoy_error": ANNOY_ERROR if fell_back else None,
        "annoy_blocked": fell_back and ANNOY_BLOCKED,
    }


def log_search(facts: dict) -> None:
    """Say which search the run uses: a warning if annoy could not be loaded,
    with its error in the log file only."""
    warning = search_warning(facts)
    if warning is None:
        logger.info("Search: %s", facts["used"])
        return
    logger.warning(warning)
    logger.debug("annoy could not be loaded: %s", facts["annoy_error"])


# =============================================================================
#                               MAKING AN INDEX
# =============================================================================


def new_index(search, dim, metric):
    """An empty index of the kind ``search`` (resolve_search)."""
    if resolve_search(search) == SEARCH_EXACT:
        return ExactIndex(dim, metric)
    return AnnoyIndex(dim, metric)


def build_index(index, seed, n_trees=ANNOY_TREES) -> None:
    """Build ``index`` so that the same items and seed give the same trees.

    Annoy draws random split planes for every tree. ``set_seed`` fixes them, but
    only for a single-threaded build: with several threads (Annoy's default,
    ``n_jobs=-1``) the trees depend on the number of CPU cores and on thread
    timing, so two builds with the same seed still differ. Building one thread
    costs well under a second for the demo database.
    """
    index.set_seed(seed)
    index.build(n_trees, n_jobs=1)


def search_of(index) -> str:
    """SEARCH_ANNOY or SEARCH_EXACT: the kind of ``index``."""
    return SEARCH_EXACT if isinstance(index, ExactIndex) else SEARCH_ANNOY


def index_vectors(index, dim) -> np.ndarray:
    """All descriptors of an index as a float32 table, one row per item."""
    if isinstance(index, ExactIndex):
        return index.vectors
    vectors = np.empty((index.get_n_items(), dim), np.float32)
    for row in range(len(vectors)):
        vectors[row] = index.get_item_vector(row)
    return vectors


def index_from_vectors(vectors, search, metric, seed, n_trees=ANNOY_TREES):
    """A built index of the kind ``search`` from a table of descriptors."""
    if resolve_search(search) == SEARCH_EXACT:
        return ExactIndex.from_vectors(vectors, metric)
    index = AnnoyIndex(vectors.shape[1], metric)
    for row, vector in enumerate(vectors):
        index.add_item(row, vector)
    build_index(index, seed, n_trees)
    return index
