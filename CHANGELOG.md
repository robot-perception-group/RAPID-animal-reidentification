# Changelog

The notable changes of each release. Release numbers follow [semantic versioning](https://semver.org): the major
number goes up when a config, an output or a saved file of an earlier release no longer works.

## [3.0.0] – 2026-12-31

RAPID becomes a tool you can review: every run writes a folder of its own, a review screen checks its predictions,
and FalseTagFinder gets an overview and a review of the database. Configs, outputs and saved databases of 2.0.x no
longer work: see [Migrating from 2.0.x](#migrating-from-20x). The user manual is on
[GitHub Pages](https://robot-perception-group.github.io/RAPID-animal-reidentification/).

### Added

- **Start screen** (`RAPID-GUI`): one window to identify animals, open a finished run, crop images, rename images and
  check the database labels (FalseTagFinder). A run started there is a normal RAPID run; when it has finished, its
  review is offered.
- **A single query image**: `q_imgs` can be an image instead of a folder.
- **Review screen** for the predictions of a finished run folder, also one from another computer or an edge device:
  the query next to the database images of its candidates with the keypoint matches between them, decisions
  (accept, new individual, unsure, remove a candidate), undo, zoom, a queue with statistics, keyboard keys with a help
  panel, `decisions.csv` and a label export.
- **Search again**: the queries whose candidates were removed in the review are searched again without them, into a
  new run folder (also `RAPID --search-again <run folder>`).
- **FalseTagFinder overview and review**: an overview of the database (images and keypoints per ID, duplicates,
  most-confused pairs, confusion matrix, the extra columns of the label table), the review of the mismatches with
  label decisions (label correct, relabel, merge IDs, new ID, remove image), and rounds: the corrections are applied
  to a new database, which is checked again.
- **Crop tool**: one crop per image of a folder, drawn by hand; the crops are saved next to the folder.
- **Label tables**: labels from a CSV (`image_id`, `identity`, `path`), with
  the images in any folder structure, as an alternative to labels in the filenames (`db_labels`, `q_labels`).
- **Saved database**: the database is saved as one folder (`saved_RAPID/database`) and loaded from it with
  `db_bundle`, with its settings and versions; a run with other build settings stops or warns.
- **Run folder per run** (`saved_RAPID/runs/<date>_<time>`): `predictions.csv`, `summary.txt`, `run.json`, the
  matches file `matches.npz` and a log file. An earlier run is never overwritten.
- **Up to 15 candidates** per query in `predictions.csv` (`topN_ids_match`, default 10), each with its vote share
  and the database images that got its votes.
- **Copies of database images** among the queries are found and skipped (status `skipped_in_database`), and
  identical images inside the database are skipped by the analysis and FalseTagFinder.
- **Reproducible results**: `seed` (default 42) fixes the search index and the analysis sample.
- **Exact search when annoy cannot be loaded**, e.g. because Windows' Smart App Control blocks it: the run goes on with
  a slower search that compares every keypoint, instead of stopping. Its predictions and confidences can differ from
  annoy's, so the run says so in its output, log, `summary.txt` and on the start screen, and `run.json` and the saved
  database record the search. The setting `search` (`auto`, `annoy`, `exact`) chooses it.
- **Settings**: `min_kps_ratio`, `min_ratios_for_conf`, `save_matches`, `seed`, `log_level`, and the optional
  viewpoint estimation for zebras (`viewpoint_enabled`, `viewpoint_mismatch_threshold`).
- **Optional installs**: the headless core (`rapid`), the screens (`rapid[gui]`) and the viewpoint estimation
  (`rapid[viewpoint]`).
- The RAPID version in every saved file and plot.
- `CITATION.cff` and the user manual in `docs/`.

### Changed

- **Installation**: the install scripts download uv, their own Python (3.13) and the exact package versions of
  `uv.lock` into the RAPID folder; no Python, conda or compiler is needed, and a RAPID shortcut goes on the desktop.
  annoy comes as a ready-built package for Windows and Linux.
- One image pipeline shared by RAPID, FalseTagFinder and the database analysis.
- More robust fitting of the confidence curves, stored with the database.
- Images need at least `min_kps_ratio` of `nr_kps` keypoints (default 0.5: 75 of 150); fewer gives the status
  `skipped_few_keypoints`. Unreadable images are skipped with `skipped_unreadable` instead of stopping the run.
- A filename that does not follow `<id>_<viewpoint>_<rest>` makes the image unlabelled, instead of stopping the run.
- The reported accuracy leaves out unlabelled queries and is rounded to one decimal, not truncated.
- Faster: the vote, the database analysis, and saving and loading the database; less memory when the database is
  built.
- `opencv-python-headless` instead of `opencv-python`.
- Windows: image paths with non-ASCII characters are read, and `predictions.csv` and the configs are UTF-8 on every
  system.
- Windows: RAPID starts and runs with Smart App Control on. The start scripts and the shortcut start RAPID with uv's
  own Python instead of the launchers in `.venv\Scripts`, the install script makes `.venv` anew, removes the mark
  "from the internet" from the scripts and makes the shortcut start them through `cmd.exe`, and the database
  analysis loads only the part of
  statsmodels it uses; Smart App Control blocks both the launchers and compiled files of statsmodels' time-series
  part.
- **New demo data**: zebras from GiraffeZebraID, renamed for simplicity (e.g. `zebra1_left_img3.jpg`). `data/demo/rapid_demo/` (12 IDs, 72 database images, 26 queries,
  with label tables) shows a run and its review, with a copy of a database image and an animal not in the database
  among the queries; `data/demo/falsetagfinder_demo/` is a database with planted label errors for FalseTagFinder.
  The steps are in the manual ("Quick start: the demo"). They replace `data/demo/example_database` and
  `data/demo/example_query`, so the demo results differ from 2.0.x.

### Removed

- `extend_db_while_proc`: extending the database during a run. A config with it set to `true` stops with a message.
- `conf_threshold`: no longer used. The review's "Only confidence below" filter takes its place.
- The database paths `db_annoy_index_path`, `idx_map_path`, `closed_correct_ratios_path`, `closed_false_ratios_path`
  and `open_ratios_path`: `db_bundle` replaces them.
- The `FalseTagFinder` and `Rename` commands, `run_FalseTagFinder_windows.bat`, `run_Rename_windows.bat` and
  `config/config_Rename.yaml`: both run from the start screen. FalseTagFinder also runs as
  `python -m rapid.FalseTagFinder`.
- FalseTagFinder's plots in `potential_false_labels/`: the overview and the review replace them.
- `windows_requirements.yaml` and the micromamba install on Windows.

### Migrating from 2.0.x

- **Install again**, in a new folder: download 3.0.0 and run the install script of your system. The old environment
  is not updated.
- **Configs**: start from the new `config/config_RAPID.yaml` and `config/config_FalseTagFinder.yaml`, and copy your
  folders and settings over. A config that still sets one of the old database paths stops with a message; leave
  `db_bundle` empty once, so the database is built and saved in the new format.
- **Saved databases**: the Annoy index, index map and ratio files of 2.0.x cannot be loaded. Build the database once
  with 3.0.0 (it is saved to `saved_RAPID/database`), then use that folder as `db_bundle`.
- **Results**: `prediction_results_<accuracy>%_<n>query.csv` in `saved_RAPID` is replaced by
  `saved_RAPID/runs/<date>_<time>/predictions.csv`, with other columns: `query_img`, `provided_ID`, `predicted_ID`,
  `confidence_score` and `IDs_matching` are now `query_image`, `query_id`, `predicted_id`, `confidence` and
  `same_ids`, and the `pred<i>` / `weight<i>` pairs are `candidate<i>` / `weight<i>` with the images of each
  candidate. Scripts that read the old file need to be changed.
- **Predictions can differ**: images with fewer than 75 keypoints (with `nr_kps: 150`) are skipped, where 2.0.x used
  every image with at least one keypoint; set `min_kps_ratio` lower to use them. Queries that are copies of database
  images are skipped.
- **Commands**: `FalseTagFinder` and `Rename` are on the start screen (`RAPID-GUI`, or the RAPID shortcut), as
  **Check database labels** and **Rename images**.

## [2.0.1] – 2026-05-08

### Changed

- Documentation update for the Zenodo release.

## [2.0.0] – 2025-11-21

### Changed

- New project structure.
- Installation steps for Windows, simple.
- Updated, easier installation process for Linux.
- Easier run configuration with yaml files.
- Execute from terminal via simple commands.
