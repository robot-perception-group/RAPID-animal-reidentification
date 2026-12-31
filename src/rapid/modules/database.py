import logging
import os

from tqdm import tqdm

from rapid.modules.index_map import IndexMap
from rapid.modules.labels import (
    IDENTITY,
    IMAGE_ID,
    PATH,
    is_labelled,
    labels_from_filenames,
)
from rapid.modules.pipeline import extract
from rapid.modules.search_index import (
    ANNOY_TREES,
    build_index,
    new_index,
    search_of,
)
from rapid.modules.utils import (
    DEFAULT_MIN_KPS_RATIO,
    DEFAULT_SEED,
    IMAGE_SEPARATOR,
    SEARCH_AUTO,
)

logger = logging.getLogger(__name__)


def build_db(
    image_dir,
    feat_extractor,
    dim,
    metric,
    seed=DEFAULT_SEED,
    labels=None,
    min_kps_ratio=DEFAULT_MIN_KPS_RATIO,
    search=SEARCH_AUTO,
):
    """
    Build the database (search index and index map) from the images in image_dir.
    It is kept in memory; bundle.save_bundle saves it.

    Args:
        - image_dir: directory containing database images for building the index
        - feat_extractor: feature extractor object for extracting features from
        images, SIFT in our case. Images with fewer than min_kps_ratio of its
        nfeatures (nr_kps) keypoints are skipped, as are queries.
        - dim: dimension of the desc_vecs
        - metric: distance metric to use for building the index
        - seed: random seed for the Annoy trees (same seed -> same index)
        - labels: label table of image_dir (labels.py); its rows are the
        database images, in order. None builds it from the filenames.
        - min_kps_ratio: share of nr_kps keypoints an image needs (1 = all)
        - search: the kind of index, "auto", "annoy" or "exact" (search_index.py)
        Unlabelled images are left out: an image without an identity cannot
        be a database entry.

    Returns:
        - db_index: search index (AnnoyIndex or ExactIndex), for later vector search
        - idx_map: what each index row belongs to (its image, with name and ID) and
        where its keypoint lies (keypoints, responses); see IndexMap.from_rows
    """

    # Validate metric
    if metric not in ["angular", "euclidean", "manhattan"]:
        raise ValueError(
            f"Unsupported metric: {metric}. Supported metrics are 'angular', "
            f"'euclidean', 'manhattan'."
        )

    # Validate image directory
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"The image directory {image_dir} does not exist.")

    img_id_list = []
    animal_id_list = []
    kps_list = []

    db_index = new_index(search, dim, metric)

    if labels is None:
        labels = labels_from_filenames(image_dir)

    # predictions.csv lists the database images of a candidate in one cell,
    # separated by IMAGE_SEPARATOR, so no database path may contain it
    bad_paths = [p for p in labels[PATH] if IMAGE_SEPARATOR in p]
    if bad_paths:
        raise ValueError(
            f"{len(bad_paths)} database image paths contain '{IMAGE_SEPARATOR}', "
            f"which RAPID uses to separate image lists; rename them: "
            + ", ".join(bad_paths[:10])
            + (" ..." if len(bad_paths) > 10 else "")
        )

    labelled = labels[IDENTITY].map(is_labelled)
    unlabelled = labels.loc[~labelled, PATH].tolist()
    if unlabelled:
        logger.warning(
            "Leaving %d unlabelled images out of the database: %s",
            len(unlabelled),
            ", ".join(unlabelled[:10]) + (" ..." if len(unlabelled) > 10 else ""),
        )
    rows = labels.loc[labelled, [IMAGE_ID, IDENTITY, PATH]].itertuples(index=False)

    logger.info(
        "Building database from %d labelled images in %s", labelled.sum(), image_dir
    )
    skipped = []

    for img_id, animal_id, path in tqdm(
        rows, total=labelled.sum(), desc="Building the database: "
    ):
        # preprocess and extract (same keypoint minimum as for queries and the
        # database analysis)
        features = extract(os.path.join(image_dir, path), feat_extractor, min_kps_ratio)
        if features.skipped:
            logger.warning("Skipping database image %s: %s", path, features.skip_reason)
            skipped.append(path)
            continue
        kps, desc_vecs = features.kps, features.desc

        # Straight into the index, row after row: no list of all descriptors
        # (as Python floats that took ~8x the memory of the index itself)
        nr_found = len(desc_vecs)
        first_row = len(img_id_list)
        for i, desc_vec in enumerate(desc_vecs):
            db_index.add_item(first_row + i, desc_vec)
        img_id_list += [img_id] * nr_found
        animal_id_list += [animal_id] * nr_found
        kps_list += kps
        logger.debug(
            "Database image %s: ID %s, %d keypoints", path, animal_id, nr_found
        )

    #############################################
    #      BUILD THE INDEX & CREATE MAPPING
    #############################################

    # Create ID map
    idx_map = IndexMap.from_rows(animal_id_list, img_id_list, kps_list)

    # Build the search index
    build_index(db_index, seed)

    logger.info(
        "Database built: %d images of %d IDs, %d descriptors, %d images skipped, "
        "%d unlabelled left out",
        len(set(img_id_list)),
        len(set(animal_id_list)),
        len(img_id_list),
        len(skipped),
        len(unlabelled),
    )
    logger.debug(
        "Search index: %s, metric=%s, dim=%d, annoy trees=%d, seed=%d",
        search_of(db_index),
        metric,
        dim,
        ANNOY_TREES,
        seed,
    )

    return db_index, idx_map
