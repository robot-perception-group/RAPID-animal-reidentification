"""
FalseTagFinder: checks the ID labels of a database.

Every labelled database image is searched against the rest of the database,
its own image excluded. Each run writes a run folder like RAPID's
(``saved_FalseTagFinder/runs/<time>``): predictions.csv with one row per
image (the label is the query_id), matches.npz, run.json and summary.txt, the
overview of the database (db_overview.py: overview.png, overview.txt,
overview.json) and the log. The review screen opens the folder and shows the
images whose prediction is not their label.

``--corrections-from <run folder>`` first applies the review of an earlier
run (corrections.py: a new bundle database_round<N>) and then checks the
corrected database with the earlier run's settings: the next round. The
rounds are counted in run.json, so the overview shows how the number of
mismatches goes down. An image with candidate IDs removed in an earlier
review (the bundle's excluded.csv) is searched without them; run.json lists
them as ``excluded_ids``.
"""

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
from rapid.modules.corrections import (
    apply_corrections,
    read_confirmed,
    read_excluded,
    read_rounds,
)
from rapid.modules.db_overview import format_overview, overview_facts, write_overview
from rapid.modules.inference import images_per_id
from rapid.modules.labels import (
    IDENTITY,
    IMAGE_ID,
    PATH,
    is_labelled,
)
from rapid.modules.matches_file import MatchesWriter
from rapid.modules.pipeline import (
    extract,
    features_from_index,
    has_enough_keypoints,
    identify,
    log_skip_summary,
)
from rapid.modules.run_logging import (
    code_versions,
    log_run_header,
    make_run_dir,
    run_logging,
)
from rapid.modules.run_report import (
    RUN_FILE,
    run_facts,
    write_run_report,
)
from rapid.modules.search_index import log_search, search_facts
from rapid.modules.utils import (
    STATUS_IDENTIFIED,
    STATUS_IN_DATABASE,
    format_top_ids,
    normalize_optional_path,
    parse_min_kps_ratio,
    parse_min_ratios_for_conf,
    parse_save_matches,
    parse_search,
    parse_seed,
    parse_topN_ids_match,
    required_folder,
    save_prediction_results_csv,
    store_prediction_result,
    store_skipped_query,
)

logger = logging.getLogger(__name__)

PROGRAM = "FalseTagFinder"
SAVE_FOLDER = "saved_FalseTagFinder"


def _parse_args(default_path: Path):
    """
    Read the optional ``--config <path>`` and ``--corrections-from <run
    folder>`` command-line arguments.
    """
    import argparse

    parser = argparse.ArgumentParser(description="RAPID FalseTagFinder")
    parser.add_argument(
        "--config",
        type=Path,
        default=default_path,
        help=f"path to the FalseTagFinder YAML config (default: {default_path})",
    )
    parser.add_argument(
        "--corrections-from",
        type=Path,
        default=None,
        help="a reviewed FalseTagFinder run folder: apply its corrections to "
        "a new database and check that one, with the run's settings",
    )
    args, _unknown = parser.parse_known_args()
    return args


def main(config_path: str | Path | None = None, corrections_from=None):
    """
    Run FalseTagFinder on the database folder given in the config.

    Args:
    - config_path: optional path to a YAML config. If None, the ``--config``
      argument is read, falling back to ``config/config_FalseTagFinder.yaml``.
    - corrections_from: optional reviewed FalseTagFinder run folder (or the
      ``--corrections-from`` argument): its corrections are applied to a new
      database, which is then checked with the settings of that run; the
      config is not read then.
    """
    # LOAD CONFIG

    # Get path relative to this script (used when no config path is given)
    default_config_path = (
        Path(__file__).parent.parent.parent / "config" / "config_FalseTagFinder.yaml"
    )
    if config_path is None and corrections_from is None:
        args = _parse_args(default_config_path)
        config_path, corrections_from = args.config, args.corrections_from

    rounds_before = None
    if corrections_from is not None:
        # The next round: the settings of the reviewed run
        corrections_from = Path(corrections_from)
        facts = json.loads((corrections_from / RUN_FILE).read_text(encoding="utf-8"))
        cfg = dict(facts["config"])
        cfg["db_imgs"] = facts["paths"]["database_images"]
        rounds_before = facts.get("rounds", [])
        config_path = facts["config_file"]
    else:
        # UTF-8 on every system, as the start screen writes it
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

    # CHECK THE IMAGE FOLDER (before save_dir is created next to it)
    cfg["db_imgs"] = required_folder(cfg, "db_imgs")

    # CREATE SAVE DIR AND RUN FOLDER (first, because the log file goes into
    # <run_dir>/logs). save_dir keeps the databases (the bundle, the corrected
    # ones); each run writes its own results into save_dir/runs/<time>.
    save_dir = os.path.join(os.path.dirname(cfg["db_imgs"]), SAVE_FOLDER)
    os.makedirs(save_dir, exist_ok=True)
    run_dir = make_run_dir(save_dir)
    started = datetime.now()

    # Everything from here on is written to <run_dir>/logs/FalseTagFinder_<time>.log
    with run_logging(run_dir, PROGRAM, cfg.get("log_level")) as log_path:
        if corrections_from is not None:
            logger.info("Applying the review of %s", corrections_from)
            cfg["db_bundle"] = str(apply_corrections(corrections_from, rounds_before))
            cfg["db_labels"] = None
        log_run_header(PROGRAM, config_path, cfg, log_path)
        logger.info("Results of this run go to %s", run_dir)
        _run(
            cfg,
            save_dir,
            run_dir,
            config_path,
            log_path,
            started,
            corrections_from=corrections_from,
            rounds_before=rounds_before,
        )


def _run(
    cfg: dict,
    save_dir: str,
    run_dir: Path,
    config_path,
    log_path: Path,
    started: datetime,
    corrections_from=None,
    rounds_before=None,
) -> None:
    """The FalseTagFinder search itself; ``main`` loads the config and sets up
    logging.

    save_dir gets the database bundle when one is built, run_dir the results
    of this run. corrections_from and rounds_before: the run whose review
    was applied, and the rounds up to it (None for a first round).
    """
    ################################################################################
    #                               PREPARATION
    ################################################################################

    db_imgs = cfg["db_imgs"]
    # The database is one bundle folder (db_bundle); a database path setting
    # of RAPID 2.0 stops the run
    reject_old_database_keys(cfg)
    db_bundle = normalize_optional_path(cfg.get("db_bundle"))
    nr_kps = cfg["nr_kps"]
    min_kps_ratio = parse_min_kps_ratio(cfg.get("min_kps_ratio"))
    topN_ids_match = parse_topN_ids_match(cfg["topN_ids_match"])
    conf_score_limit = cfg["conf_score_limit"]
    min_ratios_for_conf = parse_min_ratios_for_conf(cfg.get("min_ratios_for_conf"))
    matches_writer = (
        MatchesWriter() if parse_save_matches(cfg.get("save_matches")) else None
    )

    # Label table; empty or missing key: IDs from the filenames.
    # Read first thing in get_database, so a broken table stops the run before
    # any long step. A loaded bundle has its own table.
    db_labels_path = normalize_optional_path(cfg.get("db_labels"))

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
    bundle_folder = db_bundle or os.path.join(save_dir, BUNDLE_DIR)
    # Database image path of each image_id, for the candidates' image lists
    db_path_of = dict(zip(db_labels[IMAGE_ID], db_labels[PATH], strict=True))
    prediction_results = []
    # The candidate IDs a reviewer removed for an image in an earlier round:
    # its search leaves them out
    excluded = read_excluded(bundle_folder)
    if excluded:
        logger.info(
            "%d images are searched without the candidate IDs removed in their review",
            len(excluded),
        )

    ################################################################################
    #                       ANALYZE GROUND TRUTH LABELS
    ################################################################################

    false_match_counter = 1
    skips = defaultdict(list)  # skip status -> database images, for the summary

    # ITERATE GROUND-TRUTH IMAGES
    # Only labelled images have a label to check
    labelled = db_labels[db_labels[IDENTITY].map(is_labelled)]
    logger.info("Checking the labels of %d database images", len(labelled))
    rows = labelled[[IMAGE_ID, IDENTITY, PATH]].itertuples(index=False)
    for q_img_id, q_animal_id, q_path in tqdm(
        rows, total=len(labelled), desc="Searching for possibly wrong labels: "
    ):
        #############################
        # Module-1 + 2: the image's features, from the database
        #############################
        # An image in the database is not read again. One that is not, or with
        # too few keypoints for this run (a bundle built with a lower
        # min_kps_ratio), is read, so its row gives the real reason it was
        # skipped.
        own_rows = idx_map.rows_of_image(q_img_id)
        if has_enough_keypoints(len(own_rows), nr_kps, min_kps_ratio):
            features = features_from_index(db_annoy_index, idx_map, own_rows)
        else:
            features = extract(
                os.path.join(db_imgs, q_path), sift_extractor, min_kps_ratio
            )
        if features.skipped:
            logger.warning("Skipping %s: %s", q_img_id, features.skip_reason)
            skips[features.skip_status].append(q_img_id)
            store_skipped_query(
                prediction_results, q_img_id, q_path, q_animal_id, features.skip_status
            )
            continue

        #############################
        # Module-3 to 5: Similarity, Inference, Evaluate
        #############################
        # The image itself is excluded, so its label is checked against the
        # other database images; so are its removed candidate IDs
        exclude_rows = own_rows
        if q_img_id in excluded:
            removed_rows = idx_map.rows_of_identities(excluded[q_img_id])
            exclude_rows = sorted(set(own_rows) | set(removed_rows))
        result = identify(
            features,
            db_annoy_index,
            idx_map,
            topN_ids_match,
            img_id=q_img_id,
            animal_id=q_animal_id,
            curves=(closed_correct_match_func, open_match_func),
            exclude_rows=exclude_rows,
            k_for_knn=10,
            stage="FalseTagFinder",
            copied_imgs=skips[STATUS_IN_DATABASE],
        )

        # The matches of identified images and of copies, as in RAPID
        if matches_writer is not None and result.status in (
            STATUS_IDENTIFIED,
            STATUS_IN_DATABASE,
        ):
            matches_writer.add(q_img_id, q_path, features.kps, result.matches)
        # A copy is another file with the same image: it would be shown as its
        # own example, so it is skipped (identify() logged it). No match is only
        # possible when no other database row is left: a database of one
        # image, or one whose other IDs were all removed for this image.
        if result.status == STATUS_IN_DATABASE:
            store_skipped_query(
                prediction_results,
                q_img_id,
                q_path,
                q_animal_id,
                STATUS_IN_DATABASE,
                copy_of=result.copy_of,
            )
        if result.status != STATUS_IDENTIFIED:
            continue

        pred, topN_ids = result.prediction, result.top_ids
        ratio, conf_score = result.ratio, result.confidence

        logger.debug(
            "Image %s: current_ID=%s predicted_ID=%s confidence=%.4f ratio=%.4f "
            "nr_keypoints=%d top=[%s]",
            q_img_id,
            q_animal_id,
            pred,
            conf_score,
            ratio,
            len(features.kps),
            format_top_ids(topN_ids),
        )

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
        )

        if pred != q_animal_id:
            logger.info(
                "Possible false label #%d: %s is labelled %s, but looks like %s "
                "(confidence %.3f)",
                false_match_counter,
                q_img_id,
                q_animal_id,
                pred,
                conf_score,
            )
            false_match_counter += 1

    ################################################################################
    #                               RUN FOLDER
    ################################################################################

    save_prediction_results_csv(prediction_results, run_dir, topN=topN_ids_match)
    if matches_writer is not None:
        matches_path = matches_writer.write(run_dir, idx_map, db_path_of)
        logger.info("Matches saved to %s", matches_path)

    # This round: the mismatches, and how many of them a reviewer confirmed
    # in an earlier round with the same prediction (not shown again)
    confirmed = read_confirmed(bundle_folder)
    mismatches = [
        r
        for r in prediction_results
        if r["status"] == STATUS_IDENTIFIED and r["predicted_id"] != r["query_id"]
    ]
    nr_confirmed = sum(
        confirmed.get(r["query_image"]) == (r["query_id"], r["predicted_id"])
        for r in mismatches
    )
    rounds = list(rounds_before if rounds_before is not None else [])
    if not rounds:
        rounds = read_rounds(bundle_folder)
    rounds.append(
        {
            "round": len(rounds) + 1,
            "run_folder": str(run_dir),
            "checked": sum(
                r["status"] == STATUS_IDENTIFIED for r in prediction_results
            ),
            "mismatches": len(mismatches),
            "confirmed": nr_confirmed,
            "to_review": len(mismatches) - nr_confirmed,
        }
    )
    facts = run_facts(
        rows=prediction_results,
        program=PROGRAM,
        versions=code_versions(),
        started=started,
        duration_s=(datetime.now() - started).total_seconds(),
        config_file=config_path,
        config=cfg,
        run_dir=run_dir,
        log_file=log_path,
        query_folder=db_imgs,
        database_bundle=bundle_folder,
        database_images=db_imgs,
        idx_map=idx_map,
        db_labels=db_labels,
        search=search,
        extra={
            "rounds": rounds,
            "corrections_from": None
            if corrections_from is None
            else str(corrections_from),
            "excluded_ids": {
                image_id: list(ids) for image_id, ids in sorted(excluded.items())
            },
        },
    )
    _, summary_path = write_run_report(run_dir, facts)
    logger.info("Run summary saved to %s", summary_path)

    overview = overview_facts(db_labels, idx_map, prediction_results, rounds)
    _, png_path, _ = write_overview(run_dir, overview)
    logger.info("Database overview saved to %s", png_path)
    logger.info("Overview:\n%s", format_overview(overview).rstrip())

    log_skip_summary(skips, "database image(s)", nr_kps, min_kps_ratio=min_kps_ratio)
    logger.info(
        "Finished. Mismatch: %d possible false label(s)", false_match_counter - 1
    )


# *************************************************************************
# *************************************************************************

if __name__ == "__main__":
    main()
