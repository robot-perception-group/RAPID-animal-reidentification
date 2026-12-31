# Review the predictions

The review screen shows each query next to the database images of its candidates, with the matching keypoints drawn
between them. For each query you accept a candidate, name a new individual, or mark it unsure. At the end you export
the labels.

## Open a review

- **After a run**: click **Open review**.
- **Later**: choose **Open a finished run** on the start screen and give the run folder
  (`saved_RAPID/runs/<date>_<time>`). If the run was made on another computer, or the images were moved, also give the
  query and database image folders.

Two boxes choose what you see:

- **Show**, next to **Candidates**: how many candidates each query shows (5 at first, at most the number the run wrote).
- **Only confidence below**: only the queries with a lower confidence, e.g. `0.5` for the uncertain ones.

## The review screen

![The review screen](assets/screenshots/review-screen.jpg)

**Left: the queue.** The queries, lowest confidence first, with the open one in the middle. The colour is the status:
green accepted, teal another candidate accepted, pink label kept, purple new individual, orange unsure, grey not reviewed.
Skipped queries and [copies of database images](run-and-results.md#a-query-that-is-also-in-the-database) are not in the
queue; the bottom line counts them.

**Middle: the pair.** The query and one database image of the compared candidate. The prediction and its confidence are
above them.

- **Lines** join the matching keypoints. Their colour shows how similar the two are: see the scale **Keypoint distance**
  on the right, where a small distance is a good match. The width of the scale shows how many matches have that distance.
- **Circles** are the keypoints, in the colour of the candidate they match (the colour bar on its card), or grey if that
  candidate is not shown.

**Right: the candidates.** One card each, the prediction first. A card shows:

- the candidate's share of the retrieved database images ("6 of 51 retrieved images") and of the drawn matches ("20 of
  top 150 matches");
- its database images that got votes, with their number of drawn matches. Click one to compare it;
- "+N unmatched database images": its other images, which got no votes. Click to compare them by eye.

**Bottom: the decisions and the display.**

- **Images**: **Colour** (default), **Preprocessed** (grey and 224 px wide, as RAPID uses them) or **Original** (the
  image files).
- **Keypoints** and **Matches** switch the circles and lines on and off. **Matches shown** sets how many of the closest
  matches are drawn (default 150).
- **Zoom** with the mouse wheel, drag to move, double-click to fit the image again.

## Keys

Press `F1`, or hold the pointer on the `?` at the bottom right, to see them on the screen.

| Key | What it does |
|---|---|
| `Up` / `Down` | previous / next candidate (a removed one is skipped) |
| `Left` / `Right` | previous / next image of the candidate |
| `E` | show / hide the candidate's unmatched database images |
| `Esc` | back to the best image of the best candidate |
| `Q` held + `Up` / `Down` | previous / next query (or click, or the mouse wheel, on the queue) |
| `Tab` | next query without a decision |
| `K` / `M` | keypoints / matches on and off |
| `C` / `P` / `O` | colour / preprocessed / original images |
| `[` / `]` | fewer / more matches shown |
| `Enter` | **accept** the candidate whose image is compared |
| `Delete` | **remove** that candidate for this query |
| `R` | restore the removed candidates |
| `N` | **new individual** |
| `U` | **unsure** |
| `Ctrl+Z` | undo the last change |
| `F1` | show / hide the help |

While you type into a number box, `Enter` and `Tab` only end the typing.

## Decisions

- **Accept** (`Enter`, or **Accept ID** on a card): the query shows this candidate.
- **New individual** (`N`): the animal is not in the database. Type its name; names you gave before are offered, so a
  second photo of the same animal gets the same name.
- **Unsure** (`U`): no label for this query.
- **Remove ID** (`Delete`, or on a card): the query does not show this candidate. This is not a decision yet: the query
  still needs one, or a [Search again](#search-again). **Restore** (`R`) brings removed candidates back.

After a decision, the next query without one opens. To change a decision, go back to the query and decide again, or
press `Ctrl+Z`.

## The query's current ID

If a query already has a label (from a label table, or from a filename whose ID is in the database), the review compares
the prediction with it:

- the line above the images says where the current ID is among the candidates, e.g. "current ID zebra11 is the 2nd
  candidate". The prediction is green if it is right, red if not;
- the compared candidate gets a green ✔ or a red ✘, and the card of the current ID is marked **QUERY'S CURRENT ID**;
- under the queue, **Top 1** and **Top N** count the queries whose current ID is the prediction, or among the N shown
  candidates.

If the current ID is not among the shown candidates, an extra, faded card shows its images. It says "6TH CANDIDATE · NOT
SHOWN" if the run ranked it lower, or "NOT RETRIEVED" if it is not among the candidates of the run. If the label is right
but the run missed it, accept this card to keep the label.

In a FalseTagFinder review, the image can be the only one of its ID. The card then says so, and there is nothing to
compare.

## How to read the numbers

- **"Not retrieved"** means that the ID is not among the candidates the run wrote (`topN_ids_match`, 10 by default). It
  may still have got a few votes.
- **Top 1 and Top N** count only the queries in the queue that have a current ID. With the confidence filter on, they
  differ from the accuracy in `summary.txt`.
- **Weights and rings** are vote shares, not confidences. Only the prediction has a confidence.
- **Unmatched images** come from the saved database. A run folder copied without its database does not show them.

## Search again

**Search again** searches the queries with removed candidates that you have given no ID (undecided or unsure) once more,
without the removed IDs. It writes a new run folder and opens its review, with a new prediction and confidence for each of these queries.
[Export your labels](#decisionscsv-and-the-label-export) first: the new review replaces this one.

- It needs the image folders and the saved database of the run, so it does not work on another computer that does not
  have them.
- A FalseTagFinder review has no Search again: its removed IDs are left out in the
  [next round](check-database.md#removed-ids-in-the-next-rounds).

## decisions.csv and the label export

Every decision is saved at once to `decisions.csv` in the run folder, so you can close the review at any time and
continue later. A changed decision is a new row: the last row of a query counts. Removed candidates are in
`rejected.csv`.

**Export labels…** saves the accepted IDs, new individuals and kept labels as a
[label table](prepare-data.md#labels-filenames-or-a-label-table). Unsure and not reviewed queries are left out. You can
use the table as the label table of the query folder.

To add the reviewed images to the database, copy them into the database folder and add their rows to the database label
table. Then run once without the saved database, so it is built again.
