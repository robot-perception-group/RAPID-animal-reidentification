"""
calc_similarity.py

This module contains functions for similarity calculations using
k-nearest neighbors (k-NN). The functions search the database index, an Annoy
index or an ExactIndex (search_index.py), for the nearest descriptor vectors.

Functions:
- find_database_copy(similarity_df: pd.DataFrame) -> list: Database images the
  query is an exact copy of (every match at distance 0).
- check_database_copy(...) -> str | None: find_database_copy plus the warning and
  summary entry shared by RAPID, FalseTagFinder and the database analysis.

Notes:
- The functions are optimized for speed using efficient k-NN search methods and
vectorized operations.
- The module assumes that descriptor vectors are in a suitable format.
"""

import logging

import numpy as np
import pandas as pd

from rapid.modules.labels import is_labelled
from rapid.modules.search_index import ExactIndex

logger = logging.getLogger(__name__)


def find_database_copy(similarity_df: pd.DataFrame) -> list:
    """
    Database images the query is an exact copy of, found from the match distances.

    A query is a copy if the nearest neighbour of EVERY query vector is at distance
    0. This separates copies cleanly from other images:
    - SIFT descriptors are whole numbers, so two different descriptors are at
      least 1 apart; only an identical descriptor gives 0.
    - SIFT is deterministic, so identical pixels give identical descriptors, and
      an identical vector follows the same path through every Annoy tree as its
      copy: the search always finds it (the exact search does so anyway).
    A different image of the same scene may share a few identical descriptors
    (some zeros, not all) and is not a copy. Re-encoded or resized copies have no
    zero distances and are not detected.

    The check uses distances the similarity search has already computed, so it
    costs one comparison per query vector.

    Args:
    - similarity_df: result of ``similarity`` or ``similarity_w_idx_filtering``
      (needs 'n1_distance', 'n1_img_id' and 'n1_animal_id').

    Returns:
    - list of (img_id, animal_id) of the copied database image(s), the one with
      the most matches first. Several images appear only if the database itself
      holds identical images. Empty if the query is not a copy (or has no matches).
    """
    if similarity_df.empty:
        return []
    if not (similarity_df["n1_distance"].to_numpy() == 0).all():
        return []

    counts = similarity_df.groupby(["n1_img_id", "n1_animal_id"]).size()
    # Most matches first; ties in name order, so the result is deterministic
    counts = counts.reset_index(name="n").sort_values(
        ["n", "n1_img_id"], ascending=[False, True]
    )
    return [
        (str(img_id), str(animal_id))
        for img_id, animal_id in zip(
            counts["n1_img_id"], counts["n1_animal_id"], strict=True
        )
    ]


def format_database_copies(copies: list) -> str:
    """'a.jpg (ID z1); b.jpg (ID z2)' for the log and the results CSV."""
    return "; ".join(f"{img_id} (ID {animal_id})" for img_id, animal_id in copies)


def check_database_copy(
    similarity_df: pd.DataFrame,
    img_id: str,
    animal_id: str,
    copied_imgs: list,
    stage: str,
):
    """
    Check whether an image is an exact copy of a database image, and if so,
    warn and remember it for the end-of-run summary. Used by RAPID, FalseTagFinder
    and the database analysis, which then skip the image: a copy only finds itself
    (ratio 0, confidence 1) and would bias the results.

    Args:
    - similarity_df: matches of the image (for a database image, its own rows
      already excluded, so only ANOTHER file with the same image is found)
    - img_id, animal_id: the checked image and its label
    - copied_imgs: summary list; one "<img> (ID <id>) = <copies>" entry is added
    - stage: names the step in the warning, e.g. "Query" or "Database analysis"

    Returns:
    - the copied database image(s) as text (see format_database_copies), or None
      if the image is not a copy
    """
    copies = find_database_copy(similarity_df)
    if not copies:
        return None

    copies_text = format_database_copies(copies)
    # The same image with another label: one of the two labels is wrong
    # (an unlabelled image has no label to compare)
    conflict = is_labelled(animal_id) and any(
        copy_animal != animal_id for _, copy_animal in copies
    )
    logger.warning(
        "%s: skipping %s (ID %s): identical to database image %s%s",
        stage,
        img_id,
        animal_id,
        copies_text,
        ", which is labelled differently: one of the labels is wrong"
        if conflict
        else "",
    )
    copied_imgs.append(f"{img_id} (ID {animal_id}) = {copies_text}")
    return copies_text


def similarity_w_idx_filtering(
    db_annoy_index,
    idx_map,
    q_animal_id,
    q_desc_vecs,
    q_img_id,
    idx_to_filter,
    k_for_knn,
    scenario,
):
    """
    Nearest database neighbour of every query vector, ignoring the database rows
    in ``idx_to_filter``. Used by the database analysis and FalseTagFinder, where
    the query is itself a database image.

    Annoy cannot remove items from a built index, so the search asks for
    ``k_for_knn`` neighbours and takes the first one that is not excluded; if all
    of them are excluded, it asks again for more (see find_valid_knn). The exact
    search leaves the excluded rows out itself and does not need ``k_for_knn``.

    Args:
    - scenario: "closed" (``idx_to_filter`` = rows of the query image, so the
      animal stays in the database) or "open" (rows of the whole animal, so it is
      "new"). Both search the same way; the scenario only labels the log lines.

    Returns:
    - DataFrame with one row per query vector that has a valid neighbour. A vector
      has none only if every database row is excluded.
    """
    if scenario not in ("closed", "open"):
        raise ValueError(f"scenario must be 'closed' or 'open', got {scenario!r}")

    # A set, so every "is this row excluded" check is O(1)
    exclude = set(idx_to_filter)
    # Per query vector with a valid neighbour: the vector, its database row
    # and the distance; the table is made at the end (one dict per row cost
    # ~1.5 ms per query)
    q_vec_idxs, match_idxs, match_distances = [], [], []
    n_widened = 0
    n_no_match = 0

    one_by_one = q_desc_vecs
    if isinstance(db_annoy_index, ExactIndex):
        # All query vectors at once
        nearest, distances = db_annoy_index.nearest(q_desc_vecs, exclude)
        q_vec_idxs = np.flatnonzero(np.isfinite(distances))
        match_idxs, match_distances = nearest[q_vec_idxs], distances[q_vec_idxs]
        n_no_match = len(q_desc_vecs) - len(q_vec_idxs)
        one_by_one = ()

    for q_vec_idx, q_vec in enumerate(one_by_one):
        match_idx, match_distance, k_used = find_valid_knn(
            db_annoy_index, q_vec, exclude, k_for_knn
        )
        if k_used > k_for_knn:
            n_widened += 1
        if match_idx is None:
            n_no_match += 1
            continue

        q_vec_idxs.append(q_vec_idx)
        match_idxs.append(match_idx)
        match_distances.append(match_distance)

    if n_widened:
        logger.debug(
            "%s %s set: %d of %d vectors had only excluded rows among the first "
            "%d neighbours, searched further",
            q_img_id,
            scenario,
            n_widened,
            len(q_desc_vecs),
            k_for_knn,
        )
    if n_no_match:
        logger.debug(
            "%s %s set: %d of %d vectors have no neighbour outside the %d "
            "excluded rows",
            q_img_id,
            scenario,
            n_no_match,
            len(q_desc_vecs),
            len(exclude),
        )

    if len(match_idxs) == 0:
        return pd.DataFrame()
    rows = np.array(match_idxs, dtype=np.int64)
    animal_ids = idx_map.identities_of(rows)
    return pd.DataFrame(
        {
            "q_vec_idx": np.array(q_vec_idxs, dtype=np.int64),
            "q_animal_id": q_animal_id,
            "q_img_id": q_img_id,
            "n1_idx": rows,
            "n1_animal_id": animal_ids.astype(object),
            "n1_img_id": idx_map.image_ids_of(rows).astype(object),
            "n1_distance": np.array(match_distances, dtype=np.float64),
            "n1_is_correct": animal_ids == q_animal_id,
        }
    )


def find_valid_knn(annoy_index, query_vector, exclude_set, k_for_knn):
    """
    Nearest neighbour of ``query_vector`` that is not in ``exclude_set``.

    Asks Annoy for ``k_for_knn`` neighbours. If all of them are excluded, the
    search is repeated with twice as many, until a valid neighbour is found or
    the whole index has been returned. The first search is the only one in most
    cases, so a larger ``k_for_knn`` is not needed for correctness.

    Args:
    - exclude_set: database rows to ignore (a set, for fast lookups)
    - k_for_knn: number of neighbours to ask for in the first search (>= 1)

    Returns:
    - (index, distance, k_used) of the nearest valid neighbour, where k_used is
      the number of neighbours asked for in the last search; (None, None, k_used)
      if every row of the index is excluded.
    """
    if not isinstance(k_for_knn, int) or k_for_knn < 1:
        raise ValueError(f"k_for_knn must be a positive integer, got {k_for_knn!r}")

    n_items = annoy_index.get_n_items()
    k = min(k_for_knn, n_items)
    while True:
        neighbours, distances = annoy_index.get_nns_by_vector(
            query_vector, k, include_distances=True
        )
        for idx, distance in zip(neighbours, distances, strict=True):
            if idx not in exclude_set:
                return idx, distance, k
        if k >= n_items:
            return None, None, k
        k = min(2 * k, n_items)
