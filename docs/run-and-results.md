# Run RAPID and read the results

## Start a run

=== "Start screen"

    1. Choose **Identify animals**.
    2. Give the **Query images** (a folder, or a single image with **Image…**) and the **Database images**.
    3. For both labels, choose **From the filenames** or **From a label table**
       ([which one](prepare-data.md#labels-filenames-or-a-label-table)).
    4. Optional: under **Advanced settings**, choose a [saved database](#the-saved-database) to skip building it, or
       change [other settings](how-it-works.md#settings).
    5. Click **Identify**.

    Problems with the form, such as a missing folder, are listed before anything starts. **Cancel run** stops a run;
    what it wrote so far stays in its run folder. When the run has finished, click **Open review**.

=== "Command line"

    Write the folders and settings into `config/config_RAPID.yaml` and run:

    ```bash
    RAPID
    ```

    Or use a config file of your own:

    ```bash
    RAPID --config path/to/my_config.yaml
    ```

    On Linux, activate the environment first ([Install](install.md#run-rapid-on-linux)). On Windows, double-click
    `run_RAPID_windows` in the `scripts` folder, which uses `config/config_RAPID.yaml`.

    This needs only the core install, so it is the way to run RAPID on an edge device. Copy the run folder to a desktop
    to review it there with **Open a finished run**.

Both ways write the same results.

## The run folder

Every run has its own folder in `saved_RAPID`, next to the database folder. Earlier runs are never overwritten.

```
saved_RAPID/
├── database/                     the saved database
└── runs/
    └── 2026-12-04_15-30-12/      one folder per run, named by its start time
```

| File in the run folder { style="min-width: 11rem" } | What it holds |
|---|---|
| `summary.txt` | **Start with this one**: what was run, how many queries were identified or skipped and why, the [accuracy](#accuracy) if the queries have labels, and the number of queries per predicted ID |
| `predictions.csv` | one row per query image: [see below](#predictionscsv) |
| `decisions.csv` | your decisions on the [review screen](review.md#decisionscsv-and-the-label-export) |
| `matches.npz` | every keypoint match, for the review screen |
| `run.json` | the facts of `summary.txt`, the full config and all versions, for programs |
| `logs/` | the full log, with one line per query |

### Accuracy

RAPID can only compute its accuracy if the queries have ID labels too, because it compares each prediction with the
query's label. So the accuracy is for testing, e.g. on images of animals you already know. In normal use, the IDs of the
queries are unknown and there is no accuracy: use the confidence and the [review](review.md) to judge the predictions.

- **Top-1**: the share of labelled queries whose prediction is the right ID.
- **Top-5**: the share whose right ID is among the first 5 candidates.

Skipped and unlabelled queries are not counted.

### Notes on a run

!!! warning "IDs missing from the database"
    A `WARNING` line in `summary.txt` names IDs whose database images were all skipped (too few keypoints, or
    unreadable). Their queries are always counted wrong: check or replace those images.

!!! note "Search: exact"
    `exact (default search annoy not available)` in the `Search` line of `summary.txt` means that annoy could not be
    loaded, e.g. because Windows blocked it. Results may differ slightly from a run with annoy
    ([more](how-it-works.md#with-and-without-annoy)).

The matches are kept in memory until the end of the run. For very long runs, e.g. a video stream, set
`save_matches: false`; the review then shows the images without matches.

## predictions.csv

### The columns you usually need

| Column | What it holds |
|---|---|
| `query_image` | the filename of the query, or its `image_id` in the label table |
| `query_path` | its path, relative to the query folder |
| `status` | whether it was identified, see below |
| `query_id` | the query's label; `unknown` or empty if it has none |
| `predicted_id` | the prediction of RAPID |
| `same_ids` | whether `predicted_id` equals `query_id`; empty for unlabelled and skipped queries |
| `confidence` | the confidence of the prediction, from 0 to 1 ([how it is computed](how-it-works.md#confidence-score)) |

`status` is one of:

- `identified`: a normal prediction.
- `skipped_in_database`: a copy of a database image, see [below](#a-query-that-is-also-in-the-database).
- `skipped_few_keypoints`: the image has too little detail ([more](how-it-works.md#keypoints)).
- `skipped_unreadable`: the file is corrupt or in an unknown format.

### The candidates

| Column | What it holds |
|---|---|
| `weight1` | the share of the votes that went to the prediction |
| `candidate2` … `candidate10` | the next IDs, most votes first (empty when fewer IDs got votes) |
| `weight2` … `weight10` | their vote shares |
| `images1` … `images10` | the database images of the prediction and of each candidate that got votes, most votes first, separated by `;` |
| `nr_images1` … `nr_images10` | the number of these images |

- When the prediction is wrong, the confidence is low, and the right ID is often `candidate2`.
- The first image in `images1` matched the query best.
- `topN_ids_match` sets the number of candidates (2 to 15, default 10).
- Database image paths may not contain `;`. If they do, the run stops and names the files to rename.

### Detail columns

| Column | What it holds |
|---|---|
| `weight_ratio` | `weight2 / weight1`, from which the confidence is computed; close to 0 means one clear winner |
| `nr_keypoints` | the number of keypoints found in the query |
| `copy_of` | for `skipped_in_database`: the database image(s) the query is a copy of, with their ID |
| `query_viewpoint`, `db_viewpoint`, `viewpoint_mismatch` | only with `viewpoint_enabled` ([more](how-it-works.md#viewpoint-estimation-optional)) |

## A query that is also in the database

A query that is an exact copy of a database image, even under another filename, is **not identified**: it would only find
its own copy. It gets the status `skipped_in_database` and does not appear in the review. Remove such images from the
query folder, or from the database if you want them identified.

Only copies with the same pixels are found. A copy that was resized or saved again as JPEG is identified like any other
query.

Copies **inside the database** are found too. FalseTagFinder and the confidence analysis skip them, with a warning in the
log, and the [database overview](check-database.md#the-database-overview) counts them. If two copies have different IDs,
one of the labels is wrong.

## The saved database

A run that builds the database saves it in `saved_RAPID/database` (FalseTagFinder: `saved_FalseTagFinder/database`).
To skip building it next time, choose this folder as **Saved database** in the **Advanced settings** (config:
`db_bundle`).

- **After you change the database images or labels, leave Saved database empty once**, so it is built again. Until then,
  a run uses the old images and labels, and ignores the **Database labels** field.
- To use it on another computer or an edge device, copy the whole folder.
- If it was saved by an incompatible RAPID version, the run stops with a message. Leave the field empty once to rebuild
  it.
- `confidence_score_hist_and_kde.png` in the folder shows the
  [confidence analysis](how-it-works.md#confidence-score) of the database.

## Settings of the database build and settings of the run

Some settings are saved with the database. If a run on a saved database has another value for them, this happens:

| Setting | With a saved database and another value |
|---|---|
| `nr_kps` | the run stops: database and queries must be described in the same way |
| `min_ratios_for_conf` | a warning; the confidence curves of the database are used |
| `conf_score_limit` | not used: the database analysis is not run again |
| `min_kps_ratio` | a warning; the run's value only decides which queries are skipped |
| `seed` | a warning; the run's seed applies only to what is computed now |
| `search` | a warning if the database was made with the other search (annoy or exact): it works, but its confidence curves belong to the other search |
| `db_labels` | a warning; the database's own label table is used |

All other settings can change from run to run. Every setting is described under [Settings](how-it-works.md#settings).

## Reproducible results

The same images and config give exactly the same results. The search index and the confidence analysis involve chance,
which `seed` fixes (default `42`). A different seed can change some predictions and confidence scores slightly.

## Search again

In the review you can rule out candidates of a query with **Remove ID**. **Search again** then searches those queries
without their removed IDs, into a new run folder ([more](review.md#search-again)). From the command line:

```bash
RAPID --search-again path/to/saved_RAPID/runs/2026-12-04_15-30-12
```
