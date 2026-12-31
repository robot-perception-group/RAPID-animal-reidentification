# How it works

What RAPID computes, for interested readers and contributors. The method and its evaluation are published in the
[paper](https://besjournals.onlinelibrary.wiley.com/doi/10.1111/2041-210x.70332).

## Overview of the pipeline

```mermaid
flowchart LR
    A[Cropped image] --> B[Preprocess:<br>224 px wide, grey, normalised]
    B --> C[SIFT keypoints<br>and descriptors]
    C --> D[Nearest database keypoint<br>of every query keypoint]
    D --> E[Weighted vote<br>per ID]
    E --> F[Prediction and<br>candidates]
    E --> G[Ratio W2/W1]
    G --> H[Confidence from<br>the database curves]
```

Database and query images go through the same steps. No model is trained.

## Building the database

1. Every database image is read, preprocessed, and described by its keypoints (below).
2. All descriptors go into one search index ([Annoy](https://github.com/spotify/annoy), Euclidean distance, 10 trees),
   with a table that says which image and which ID each row belongs to.
3. The database is analysed for the confidence curves ([below](#confidence-score)).
4. All of it is saved as one folder, the [saved database](run-and-results.md#the-saved-database), with the settings
   and versions it was built with.

## Keypoints

Each image is scaled to **224 px wide** (keeping its proportions), turned grey and normalised to the full range of grey
levels. [SIFT](https://docs.opencv.org/4.x/da/df5/tutorial_py_sift_intro.html) (OpenCV) then finds up to `nr_kps`
keypoints (default 150): distinctive spots of the pattern, each described by 128 numbers that stay similar when the
image is scaled, turned or lit differently.

An image with fewer than `min_kps_ratio` × `nr_kps` keypoints (default 0.5 × 150 = 75) has too little detail and is
skipped, the same for database and query images.

## Search

For every keypoint of the query, the index returns its **nearest database keypoint**. Each of these matches points to
a database image and so to an ID.

Before the vote, RAPID checks whether the query is an [exact copy](run-and-results.md#a-query-that-is-also-in-the-database)
of a database image: every match at distance 0. Such a query is not identified.

### With and without annoy

Annoy is fast on any database size, and approximate. Some computers do not load it, e.g. when Windows' Smart App Control
blocks it. RAPID then uses its own **exact search**, which compares every query keypoint with every database keypoint.

!!! note "Results may differ slightly"
    With the exact search, some predictions and confidences can differ, and a large database takes longer. If annoy
    cannot be loaded, the run says so at its start, at its end and in `summary.txt`. Use one search for results you want
    to compare.

The setting `search` chooses: `auto` (annoy, or the exact search if annoy cannot be loaded), `annoy` (only annoy: the
run stops without it) or `exact` (only the exact search, e.g. to get the same results on computers with and without
annoy).

## Votes and candidates

Each match votes for its ID with the weight **1 / distance**: close matches count more. The weights are added per ID
and divided by their total, so each ID gets a share of the vote:

- the ID with the largest share (**W1**) is the **prediction**;
- the next IDs, by share, are the **candidates** (`topN_ids_match`, default 10), written to `predictions.csv` with
  their shares (`weight1`, `weight2`, …) and the database images that got their votes.

## Confidence score

The confidence comes from the ratio of the two largest shares, **W2 / W1**. Close to 0, one ID clearly won. Close to 1,
two IDs got about the same votes.

What a ratio means depends on the database. So when the database is built, a sample of its images (`conf_score_limit`,
default 500) is identified against the rest of it, twice:

- **closed set**: with only the image itself left out. This is how the ratio looks for a known animal that is predicted
  right;
- **open set**: with all images of its animal left out. This is how the ratio looks for an animal that is not in the
  database.

A smooth curve (kernel density estimate) is fitted to each set of ratios. The confidence of a query with ratio *r* is

**confidence(r) = closed(r) / (closed(r) + open(r))**

A ratio of 0 (all votes for one ID) gives 1. The plot `confidence_score_hist_and_kde.png` in the saved
database shows both curves.

The confidence is empty (NaN) when a curve could not be fitted, because fewer than `min_ratios_for_conf` (default 30)
images were analysed, or when both curves are 0 at the query's ratio, far from anything the analysis saw. Such
queries should always be reviewed.

## FalseTagFinder

FalseTagFinder runs the same search for every labelled database image, with the image itself left out, and reports
the images whose prediction is not their label ([Check the database](check-database.md)).

## Viewpoint estimation (optional)

For zebras, RAPID can estimate the viewpoint (the angle the animal is seen from) of each image, with a pose model
([Ultralytics YOLO](https://github.com/ultralytics/ultralytics)) and a small network on its keypoints. It then flags a
prediction when the query and the database image matched by the query's first keypoint are seen from angles more
than `viewpoint_mismatch_threshold` apart (default 60°). It needs the `rapid[viewpoint]`
install ([Install options](install.md#install-options)) and is off by default (`viewpoint_enabled: false`). It adds the
columns `query_viewpoint`, `db_viewpoint` and `viewpoint_mismatch` to `predictions.csv`; the prediction itself does
not change.

## Settings

The settings of `config/config_RAPID.yaml`; on the start screen, most are under **Advanced settings**.
`config/config_FalseTagFinder.yaml` has the same ones, without the queries and the viewpoint.

| Setting | Default | What it does |
|---|---|---|
| `q_imgs` | – | the query image folder, or a single query image (required) |
| `db_imgs` | – | the database image folder (required) |
| `db_labels` | empty | the database label table; empty: labels from the filenames |
| `q_labels` | empty | the query label table; empty: labels from the filenames |
| `db_bundle` | empty | a saved database folder; empty: the database is built and saved |
| `nr_kps` | 150 | the most keypoints taken from an image |
| `min_kps_ratio` | 0.5 | the share of `nr_kps` an image needs (0 to 1); images with fewer keypoints are skipped |
| `topN_ids_match` | 10 | candidate IDs kept and written per query (2 to 15) |
| `conf_score_limit` | 500 | database images sampled for the confidence analysis |
| `min_ratios_for_conf` | 30 | the fewest analysed ratios a confidence curve is fitted on; fewer: confidence NaN |
| `search` | auto | annoy, or the exact search if annoy cannot be loaded; `annoy` or `exact`: only that one ([more](#with-and-without-annoy)) |
| `viewpoint_enabled` | false | estimate the viewpoint of zebras (needs `rapid[viewpoint]`) |
| `viewpoint_mismatch_threshold` | 60 | the angle (degrees) above which query and database image count as a viewpoint mismatch |
| `save_matches` | true | write `matches.npz` for the review; false for very long runs |
| `seed` | 42 | the random seed: the same seed and inputs give the same results |
| `log_level` | INFO | how much the terminal shows: DEBUG, INFO, WARNING or ERROR (the log file always gets everything) |

Which settings belong to the database and which to the run:
[Settings of the database build](run-and-results.md#settings-of-the-database-build-and-settings-of-the-run).
