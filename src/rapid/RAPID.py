import json
import logging
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import yaml
from tqdm import tqdm

from rapid.modules.bundle import BUNDLE_DIR, get_database, reject_old_database_keys
from rapid.modules.inference import images_per_id
from rapid.modules.labels import (
    IDENTITY,
    IMAGE_ID,
    PATH,
    get_label_table,
    is_labelled,
    only_image,
)
from rapid.modules.matches_file import MatchesWriter
from rapid.modules.pipeline import extract, identify, log_skip_summary
from rapid.modules.run_logging import (
    code_versions,
    log_run_header,
    make_run_dir,
    run_logging,
)
from rapid.modules.run_report import (
    RUN_FILE,
    missing_ids_warning,
    run_facts,
    write_run_report,
)
from rapid.modules.search_index import log_search, search_facts
from rapid.modules.utils import (
    STATUS_FEW_KEYPOINTS,
    STATUS_IN_DATABASE,
    STATUS_NO_MATCH,
    STATUS_UNREADABLE,
    format_top_ids,
    normalize_optional_path,
    parse_min_kps_ratio,
    parse_min_ratios_for_conf,
    parse_save_matches,
    parse_search,
    parse_seed,
    parse_topN_ids_match,
    required_folder,
    required_folder_or_image,
    save_prediction_results_csv,
    store_prediction_result,
    store_skipped_query,
)
from rapid.modules.viewpoint_estimation.main import load_config as load_viewpoint_config
from rapid.modules.viewpoint_estimation.predictor import (
    ViewpointInference,
    _build_viewpoint_cache,
    _circular_diff_deg,
)

logger = logging.getLogger(__name__)


def _parse_args(default_path: Path):
    """
    Read the optional ``--config <path>`` and ``--search-again <run folder>``
    command-line arguments.

    ``--config`` was added for testability: tests and power users can point
    RAPID at any YAML config instead of the fixed ``config/config_RAPID.yaml``.
    Without the arguments the behaviour is exactly as before.
    ``parse_known_args`` is used so any other, unrelated arguments are ignored
    instead of causing an error.
    """
    import argparse

    parser = argparse.ArgumentParser(description="RAPID animal re-identification")
    parser.add_argument(
        "--config",
        type=Path,
        default=default_path,
        help=f"path to the RAPID YAML config (default: {default_path})",
    )
    parser.add_argument(
        "--search-again",
        type=Path,
        default=None,
        help="a reviewed RAPID run folder: search its queries with removed "
        "candidates and no ID again, each without its removed IDs",
    )
    args, _unknown = parser.parse_known_args()
    return args


def _search_again_config(run_dir) -> tuple[dict, str, dict]:
    """
    The config, config file and exclusions of a search again from a
    reviewed run folder: the run's own config with its folders and database
    bundle, and {query image: IDs to leave out}. Raises ValueError if no query
    has a removed candidate without an ID.
    """
    # Imported here: only a search again needs the review's files
    from rapid.review.decisions import search_again_exclusions
    from rapid.review.records import load_run

    run_dir = Path(run_dir)
    facts = json.loads((run_dir / RUN_FILE).read_text(encoding="utf-8"))
    paths = facts["paths"]
    cfg = dict(facts["config"])
    cfg["q_imgs"] = paths["query_folder"]
    cfg["db_imgs"] = paths["database_images"]
    cfg["db_bundle"] = paths["database_bundle"]
    cfg["db_labels"] = None
    exclusions = search_again_exclusions(load_run(run_dir))
    if not exclusions:
        raise ValueError(
            f"No query of {run_dir} to search again: none has a removed "
            "candidate and no ID yet"
        )
    return cfg, facts["config_file"], exclusions


def main(config_path: str | Path | None = None, search_again_from=None):
    """
    Run RAPID on the query images (a folder or one image) and the database
    folder given in the config.

    Args:
    - config_path: optional path to a YAML config. If None (the normal case when
      started from the command line / .bat script), the ``--config`` argument is
      read, falling back to ``config/config_RAPID.yaml`` in the repository.
    - search_again_from: optional reviewed run folder (or the
      ``--search-again`` argument): only its queries with removed candidates
      and no ID are searched again, each without its removed IDs, with the
      run's own settings; the config is not read then.
    """
    # LOAD CONFIG
    default_config_path = (
        Path(__file__).parent.parent.parent / "config" / "config_RAPID.yaml"
    )
    if config_path is None and search_again_from is None:
        args = _parse_args(default_config_path)
        config_path, search_again_from = args.config, args.search_again

    exclusions = None
    if search_again_from is not None:
        cfg, config_path, exclusions = _search_again_config(search_again_from)
    else:
        # UTF-8 on every system, as the start screen writes it
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

    # CHECK THE IMAGE PATHS (before save_dir is created next to db_imgs)
    cfg["q_imgs"] = required_folder_or_image(cfg, "q_imgs")
    cfg["db_imgs"] = required_folder(cfg, "db_imgs")

    # PREPARE SAVING (first, because the log file goes into the run folder).
    # save_dir keeps what belongs to the database (the bundle, with its
    # confidence plot);
    # each run writes its own results into save_dir/runs/<time>.
    save_dir = os.path.dirname(Path(cfg["db_imgs"])) + "/saved_RAPID"
    os.makedirs(save_dir, exist_ok=True)
    run_dir = make_run_dir(save_dir)
    started = datetime.now()

    # Everything from here on is written to <run_dir>/logs/RAPID_<time>.log
    with run_logging(run_dir, "RAPID", cfg.get("log_level")) as log_path:
        log_run_header("RAPID", config_path, cfg, log_path)
        logger.info("Results of this run go to %s", run_dir)
        if exclusions is not None:
            logger.info(
                "Searching %d queries of %s again, each without its removed IDs",
                len(exclusions),
                search_again_from,
            )
        _run(
            cfg,
            save_dir,
            run_dir,
            config_path,
            log_path,
            started,
            exclusions=exclusions,
            search_again_from=search_again_from,
        )


def _run(
    cfg: dict,
    save_dir: str,
    run_dir: Path,
    config_path: str | Path,
    log_path: Path,
    started: datetime,
    exclusions: dict | None = None,
    search_again_from=None,
) -> None:
    """The RAPID pipeline itself; ``main`` loads the config and sets up logging.

    exclusions: for a search again, {query image: IDs to leave out};
    only these queries are searched. None: every query, the whole database.

    save_dir gets the database bundle (with its confidence plot), run_dir the
    results of this run (predictions.csv, matches.npz, run.json, summary.txt,
    the log).
    config_path, log_path and started go into run.json and summary.txt.
    """
    ################################################################################
    #                               PREPARATION
    ################################################################################

    # Required paths. A single query image is searched as the only image of
    # its folder, so the folder in run.json leads to it as in any other run.
    q_imgs_dir = Path(cfg["q_imgs"])
    query_image = None
    if q_imgs_dir.is_file():
        q_imgs_dir, query_image = q_imgs_dir.parent, q_imgs_dir.name
    db_imgs = Path(cfg["db_imgs"])

    # The database is one bundle folder (db_bundle); a database path setting
    # of RAPID 2.0 stops the run
    reject_old_database_keys(cfg)
    db_bundle = normalize_optional_path(cfg.get("db_bundle"))
    db_labels_path = normalize_optional_path(cfg.get("db_labels"))

    # Query label table; empty or missing key: IDs from the
    # filenames. Read first, so a broken table stops the run before any long
    # step (the database table is read first thing in get_database).
    q_labels = get_label_table(q_imgs_dir, normalize_optional_path(cfg.get("q_labels")))
    if query_image is not None:
        logger.info("Only one image of the query folder is used: %s", query_image)
        q_labels = only_image(q_labels, query_image)
    if exclusions is not None:
        q_labels = q_labels[q_labels[IMAGE_ID].isin(exclusions)]

    # fine-tuning params
    nr_kps = cfg["nr_kps"]
    min_kps_ratio = parse_min_kps_ratio(cfg.get("min_kps_ratio"))
    topN_ids_match = parse_topN_ids_match(cfg["topN_ids_match"])
    conf_score_limit = cfg["conf_score_limit"]
    min_ratios_for_conf = parse_min_ratios_for_conf(cfg.get("min_ratios_for_conf"))

    # The matches file of the run folder. The matches are held in
    # memory until the end of the run, so it can be switched off.
    matches_writer = (
        MatchesWriter() if parse_save_matches(cfg.get("save_matches")) else None
    )

    # extend_db_while_proc of RAPID 2.0 is refused: it overwrote the saved
    # database files and rebuilt the whole index per accepted query.
    if cfg.get("extend_db_while_proc"):
        raise ValueError(
            "extend_db_while_proc is no longer supported (it overwrote the saved "
            "database files); remove it from the config or set it to false. "
            "Database extension will be reimplemented later."
        )

    # viewpoint parameters
    viewpoint_enabled = cfg["viewpoint_enabled"]
    viewpoint_mismatch_threshold = cfg["viewpoint_mismatch_threshold"]

    # The search: annoy, or the exact search (with a warning if annoy could not be
    # loaded)
    search = search_facts(parse_search(cfg.get("search")))
    log_search(search)

    # INIT SIFT
    desc_vec_dim = 128
    dist_metric = "euclidean"
    sift_extractor = cv2.SIFT.create(nfeatures=nr_kps)

    # One seed for every random step, so the same inputs give the same results.
    seed = parse_seed(cfg.get("seed"))
    logger.info("Random seed: %d", seed)

    prediction_results = []

    # METRICS
    q_img_counter = 0  # count query images
    unlabelled_counter = 0  # identified queries without a label (not in accuracy)
    skips = defaultdict(list)  # skip status -> query images, for the summary

    # LOAD THE DATABASE BUNDLE, OR BUILD, ANALYSE AND SAVE ONE
    db_annoy_index, idx_map, db_labels, curves = get_database(
        bundle_path=db_bundle,
        db_imgs=db_imgs,
        db_labels_path=db_labels_path,
        save_dir=save_dir,
        sift_extractor=sift_extractor,
        dim=desc_vec_dim,
        metric=dist_metric,
        seed=seed,
        topN_ids_match=topN_ids_match,
        conf_score_limit=conf_score_limit,
        min_ratios_for_conf=min_ratios_for_conf,
        min_kps_ratio=min_kps_ratio,
        search=search["used"],
    )
    closed_correct_match_func, _closed_false_match_func, open_match_func = curves
    # Database image path (relative to db_imgs) of each image_id, for the
    # candidates' image lists in predictions.csv
    db_path_of = dict(zip(db_labels[IMAGE_ID], db_labels[PATH], strict=True))

    ################################################################################
    #                               PRECOMPUTE VIEWPOINTS
    ################################################################################

    db_viewpoints = {}
    query_viewpoints = {}
    viewpoint_predictor = None
    if viewpoint_enabled:
        logger.info(
            "Viewpoint estimation enabled (mismatch threshold %s degrees)",
            viewpoint_mismatch_threshold,
        )
        viewpoint_cfg_path = (
            Path(__file__).parent
            / "modules"
            / "viewpoint_estimation"
            / "viewpoint_config.yaml"
        )

        viewpoint_cfg = load_viewpoint_config(viewpoint_cfg_path)
        viewpoint_predictor = ViewpointInference(viewpoint_cfg)

        # Keyed by image_id, which the index map stores for every database row
        db_viewpoints = _build_viewpoint_cache(
            db_imgs,
            dict(zip(db_labels[IMAGE_ID], db_labels[PATH], strict=True)),
            viewpoint_predictor,
        )
        query_viewpoints = _build_viewpoint_cache(
            q_imgs_dir,
            dict(zip(q_labels[IMAGE_ID], q_labels[PATH], strict=True)),
            viewpoint_predictor,
        )

    ################################################################################
    #                               ANALYZE QUERY IMAGES
    ################################################################################

    # ITERATE QUERY IMAGES
    logger.info("Identifying %d query images from %s", len(q_labels), q_imgs_dir)
    query_rows = q_labels[[IMAGE_ID, IDENTITY, PATH]].itertuples(index=False)
    for q_img_id, q_animal_id, q_path in tqdm(
        query_rows, total=len(q_labels), desc="Processing query images: "
    ):
        #############################
        # Module-1 + 2: PreProc and Extract
        #############################
        features = extract(
            os.path.join(q_imgs_dir, q_path), sift_extractor, min_kps_ratio
        )
        if features.skipped:
            logger.warning("Skipping query %s: %s", q_img_id, features.skip_reason)
            skips[features.skip_status].append(q_img_id)
            store_skipped_query(
                prediction_results,
                q_img_id,
                q_path,
                q_animal_id,
                features.skip_status,
            )
            continue

        #############################
        # Module-3 to 5: Similarity, Inference, Evaluate
        #############################
        # A search again leaves out the query's removed IDs; k_for_knn as in
        # the other searches with excluded rows
        excluded_rows = ()
        if exclusions is not None:
            excluded_rows = idx_map.rows_of_identities(exclusions[q_img_id])
        result = identify(
            features,
            db_annoy_index,
            idx_map,
            topN_ids_match,
            img_id=q_img_id,
            animal_id=q_animal_id,
            curves=(closed_correct_match_func, open_match_func),
            exclude_rows=excluded_rows,
            k_for_knn=10 if excluded_rows else 1,
            copied_imgs=skips[STATUS_IN_DATABASE],
        )
        # Only possible when every database row is left out
        if result.status == STATUS_NO_MATCH:
            logger.warning("Query %s: no database image left to match", q_img_id)
            store_skipped_query(
                prediction_results, q_img_id, q_path, q_animal_id, STATUS_NO_MATCH
            )
            continue
        if matches_writer is not None:
            matches_writer.add(q_img_id, q_path, features.kps, result.matches)

        # A copy of a database image would only find itself: skipped
        if result.status == STATUS_IN_DATABASE:
            store_skipped_query(
                prediction_results,
                q_img_id,
                q_path,
                q_animal_id,
                STATUS_IN_DATABASE,
                copy_of=result.copy_of,
            )
            continue

        pred, topN_ids = result.prediction, result.top_ids
        ratio, conf_score = result.ratio, result.confidence

        # Viewpoint of the database image matched by the first query keypoint
        n1_img_id = str(result.matches.iloc[0]["n1_img_id"])

        db_angle = db_viewpoints.get(n1_img_id)
        query_angle = query_viewpoints.get(q_img_id) if viewpoint_enabled else None

        query_viewpoint = "" if query_angle is None else f"{query_angle:.2f}°"
        db_viewpoint = "" if db_angle is None else f"{db_angle:.2f}°"
        viewpoint_mismatch = ""

        if query_angle is not None and db_angle is not None:
            viewpoint_mismatch = (
                _circular_diff_deg(query_angle, db_angle) > viewpoint_mismatch_threshold
            )

        # Everything that went into this prediction, one line per query
        logger.debug(
            "Query %s: provided_ID=%s predicted_ID=%s confidence=%.4f ratio=%.4f "
            "nr_keypoints=%d nearest_db_img=%s top=[%s]",
            q_img_id,
            q_animal_id,
            pred,
            conf_score,
            ratio,
            len(features.kps),
            n1_img_id,
            format_top_ids(topN_ids),
        )
        if viewpoint_enabled:
            logger.debug(
                "Query %s viewpoint: query=%s db=%s mismatch=%s",
                q_img_id,
                query_viewpoint or "n/a",
                db_viewpoint or "n/a",
                viewpoint_mismatch,
            )

        # The database images behind each written candidate, most votes first
        candidate_images = images_per_id(result.matches, topN_ids["n1_animal_id"])
        store_prediction_result(
            prediction_results,
            q_img_id,
            q_path,
            q_animal_id,
            pred,
            conf_score,
            topN_ids,
            candidate_images={
                animal_id: [db_path_of[img_id] for img_id in img_ids]
                for animal_id, img_ids in candidate_images.items()
            },
            ratio=ratio,
            n_keypoints=len(features.kps),
            topN=topN_ids_match,
            viewpoint={
                "query_viewpoint": query_viewpoint,
                "db_viewpoint": db_viewpoint,
                "viewpoint_mismatch": viewpoint_mismatch,
            }
            if viewpoint_enabled
            else None,
            labelled=is_labelled(q_animal_id),
        )
        if not is_labelled(q_animal_id):
            unlabelled_counter += 1

        q_img_counter += 1

    ################################################################################
    #                                   BYE
    ################################################################################

    save_prediction_results_csv(
        prediction_results, run_dir, topN=topN_ids_match, viewpoint=viewpoint_enabled
    )
    if matches_writer is not None:
        matches_path = matches_writer.write(run_dir, idx_map, db_path_of)
        logger.info("Matches saved to %s", matches_path)
    facts = run_facts(
        rows=prediction_results,
        program="RAPID",
        versions=code_versions(),
        started=started,
        duration_s=(datetime.now() - started).total_seconds(),
        config_file=config_path,
        config=cfg,
        run_dir=run_dir,
        log_file=log_path,
        query_folder=q_imgs_dir,
        database_bundle=db_bundle or os.path.join(save_dir, BUNDLE_DIR),
        database_images=db_imgs,
        idx_map=idx_map,
        db_labels=db_labels,
        search=search,
        extra=None
        if exclusions is None
        else {
            "search_again_of": str(search_again_from),
            "excluded_ids": {q: list(ids) for q, ids in exclusions.items()},
        },
    )
    warning = missing_ids_warning(facts)
    if warning:
        logger.warning(warning)
    _, summary_path = write_run_report(run_dir, facts)
    logger.info("Run summary saved to %s", summary_path)

    log_skip_summary(skips, "query image(s)", nr_kps, min_kps_ratio=min_kps_ratio)
    logger.info(
        "Finished. Database: %d IDs, %d images, %d descriptors. Queries: %d "
        "identified (%d unlabelled, left out of the accuracy), %d skipped (%d too "
        "few keypoints, %d already in the database, %d unreadable).",
        len(set(idx_map.identities.tolist())),
        len(idx_map.image_ids),
        len(idx_map.image),
        q_img_counter,
        unlabelled_counter,
        sum(len(names) for names in skips.values()),
        len(skips[STATUS_FEW_KEYPOINTS]),
        len(skips[STATUS_IN_DATABASE]),
        len(skips[STATUS_UNREADABLE]),
    )


# *************************************************************************
# *************************************************************************

if __name__ == "__main__":
    main()
