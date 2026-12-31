# Best practices and common mistakes

## Best practices

### Images

- **One animal per image, cropped.** The box does not have to be tight, but another animal in it adds wrong keypoints.
  Use the [crop tool](prepare-data.md#crop-the-images) for whole photos.
- **The same viewpoint in database and queries.** Animals show different patterns from different viewpoints. Keep as
  many viewpoints per individual in the database as possible.
- **Enough detail.** Blurred, very dark or very small crops give few keypoints, and an image with fewer than 75
  (by default) is skipped ([more](how-it-works.md#keypoints)). To see how many RAPID found, look at
  `nr_keypoints` in `predictions.csv`, or at the [database overview](check-database.md#the-database-overview).
- **Several images per animal in the database**, from different days and poses if you have them. FalseTagFinder cannot
  check the label of an animal with only one image.

### Workflow

1. Crop and label the database.
2. Run RAPID on the queries.
3. [Review](review.md) the predictions.
4. Export the labels, and [add the reviewed images](review.md#decisionscsv-and-the-label-export) to the database for the
   next survey.

Optional: after step 1, [check the database](check-database.md) with FalseTagFinder, and see if there is something that
needs to be corrected.

## Good to know

- **The confidence is an estimate, not a guarantee.** Check the results to get to know your dataset. Start with
  the low-confidence predictions, but look into the high-confidence ones too
  ([how it is computed](how-it-works.md#confidence-score)).
- **An empty confidence (NaN)** means "always review": the database was too small for the confidence analysis, or the vote
  was far outside what the analysis saw.
- **New animals get a prediction too**: the most similar animal of the database, usually with a low confidence. Name them
  in the review with **New individual**.
- **The review screen needs a wide window**, about 1216 px or more.
- **Open a run folder in one window only.** Two windows would both write into its `decisions.csv`.

## Common mistakes

| Mistake | What you see | Fix |
|---|---|---|
| Camera filenames like `IMG_2024_001.jpg` with filename labels | every image gets the ID `IMG` | use a [label table](prepare-data.md#labels-filenames-or-a-label-table) |
| Images in subfolders, with filename labels | the subfolders are not read | use a label table, or put the images directly in the folder |
| The same photos in database and queries | queries with the status `skipped_in_database` | [remove the copies](run-and-results.md#a-query-that-is-also-in-the-database) from one of the folders |
| The query's viewpoint is missing from the database | low confidences, wrong predictions of animals that are in the database | add images from that viewpoint |
| Whole photos instead of crops | wrong predictions; matches on the background in the review | [crop](prepare-data.md#crop-the-images) the animals |
| Database changed, saved database reused | the run still finds the old images and labels | leave **Saved database** empty once ([more](run-and-results.md#the-saved-database)) |
| All images of an ID skipped | a `WARNING` in `summary.txt`; its queries are always wrong | check or replace those images |
| A label table saved from Excel as plain CSV | IDs or paths with odd characters | save it as **CSV UTF-8** |
| `opencv-python` installed next to RAPID | errors when importing `cv2` | run the install script again ([more](install.md#if-the-install-fails)) |
