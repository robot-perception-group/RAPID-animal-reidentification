# Quick start: the demo

Try RAPID on two small demos of plains zebras, about 10 minutes each:

1. [Identify and review](#1-identify-and-review): identify query images, then check the predictions.
2. [Check a database](#2-check-a-database): find and correct wrong labels. Optional.

The demo images are cropped, and their names start with the right ID (e.g. `zebra1_left_img3.jpg`), so you can see
whether RAPID is right.

## Start RAPID

Double-click the **RAPID** shortcut on the desktop. No shortcut? Use `run_GUI_windows` in the `scripts` folder on
Windows, or `RAPID-GUI` in a terminal [on Linux](install.md#run-rapid-on-linux).

![The start screen](assets/screenshots/start-screen.png)

Click a card to see its fields below. Hold the mouse over a field to see what it is for.

## 1. Identify and review

The database has 72 images of 12 zebras. There are 26 query images.

### Run

1. Choose **Identify animals**.
2. **Query images**: click **Folder…** and choose `data/demo/rapid_demo/query` in the RAPID folder.
3. **Database images**: click **Browse…** and choose `data/demo/rapid_demo/database`.
4. Leave both labels on **From the filenames** and click **Identify**.

![The fields of a run](assets/screenshots/start-run-form.png)

RAPID identifies 25 queries and skips one, which is a copy of a database image. 24 of the 25 have a known ID, and RAPID
gets 22 of them right.

### Review

When the run has finished, click **Open review**.

![The review screen](assets/screenshots/review-screen.jpg)

- **Left**: the queries, lowest confidence first. A green ✔ is a right prediction, a red ✘ a wrong one.
- **Middle**: the query next to a database image, with lines between the matching keypoints.
- **Right**: the candidates. The first one is the prediction.

Go through the queries in this order:

1. **A new animal**: `unknown_left_img1.jpg` is not in the database. Press `N` and type a name, e.g. `new1`.
2. **A wrong prediction**: `zebra11_left_img8.jpg` is predicted as `zebra8`. The right ID, `zebra11`, is the 2nd
   candidate: click **Accept ID** on its card.
3. **Another wrong prediction**: `zebra10_left_img8.jpg` is predicted as `zebra3`. Press `Delete` to remove `zebra3`
   from the candidates, then `Tab` to go to the next query.
4. **The right predictions**: all other queries have a green ✔. Press `Enter` to accept each one. `Down` and `Up`
   compare the query with the other candidates.
5. **Export**: click **Export labels…** to save your decisions as a table.
6. **Search again**: click **Search again**. RAPID searches for `zebra10_left_img8.jpg` without `zebra3`, and now
   predicts `zebra10`. Press `Enter` to accept it.

Your decisions are saved at once: you can close the review and continue later with **Open a finished run**. Press `F1`
to see all keys. More in [Review the predictions](review.md).

### Results

Each run has its own folder in `data/demo/rapid_demo/saved_RAPID/runs`. Start with `summary.txt`; `predictions.csv` has
one row per query. More in [The run folder](run-and-results.md#the-run-folder).

## 2. Check a database

This demo has 49 database images and a label table with errors made on purpose: 2 images have the ID of another zebra,
and one zebra has two IDs (`zebra10` and `zebra13`).

### Run

1. Go back to the start screen (`←` at the top left) and choose **Check database labels**.
2. **Database images**: choose `data/demo/falsetagfinder_demo/database`.
3. **Database labels**: choose **From a label table**, then
   `data/demo/falsetagfinder_demo/database_labels_with_errors.csv`.
4. Click **Check labels**. When it has finished, click **Open overview**.

14 of the 49 images are predicted as another ID than their label.

### Review

Click **Review mismatches (14)**, then:

1. **One zebra with two IDs**: the first six images, labelled `zebra10` or `zebra13`, show the same zebra. Hold `Q` and
   press `Down` to go to `zebra10_left_img6.jpg`, which is labelled `zebra13`. Press `G` (**Merge IDs**): all images of
   `zebra13` get the ID `zebra10`.
2. **A wrong label**: `zebra5_left_img5.jpg` is labelled `zebra8` but predicted as `zebra5`. Press `Enter`
   (**Use this ID**).
3. **Another wrong label**: skip `zebra3_left_img4.jpg` (hold `Q` and press `Down`): its label is right. The next image,
   `zebra3_left_img5.jpg`, is labelled `zebra9` but predicted as `zebra3`. Press `Enter`.
4. **Right labels**: `zebra2_frontleft_img2.jpg` and `zebra4_left_img1.jpg` are labelled correctly. Press `L`
   (**Label correct**) on each.

The other 9 images are marked **check next round**: your corrections may already have solved them.

### Next round

Go back to the overview (`←`) and click **Apply corrections and run again…**. RAPID checks a corrected copy of the
database, and only 1 mismatch is left. Your own images and label table are not changed. More in
[Check the database](check-database.md).

## Next: your own images

[Prepare your data](prepare-data.md) (crops and labels), then run as above with your own folders.

The source and citation of the demo images are in `data/demo/README.md`.
