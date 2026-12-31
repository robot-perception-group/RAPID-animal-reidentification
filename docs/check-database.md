# Check the database

## Why check a database

Wrong labels in the database lead to wrong predictions and less reliable confidence scores. They happen easily: a typo
in a filename, two animals mixed up in the field, or one animal recorded under two IDs. **FalseTagFinder** finds the
images that are probably labelled wrong, and gives an overview of the database.

## Run FalseTagFinder

1. Choose **Check database labels** on the start screen.
2. Give the **Database images** and choose where their labels come from.
3. Click **Check labels**.

FalseTagFinder identifies every labelled image against the rest of the database. An image predicted as another ID than
its label is a **mismatch**: either its label is wrong, or it is hard to match (a poor image, another side, another
animal in the crop).

The results are in a run folder like RAPID's, in `saved_FalseTagFinder` next to the database folder. In its
`predictions.csv`, each row is a database image, with its label as `query_id`.

From the command line (core install): `python -m rapid.FalseTagFinder --config config/config_FalseTagFinder.yaml`.

## The database overview

When the check has finished, click **Open overview** (**Open a finished run** opens it again later):

![The database overview](assets/screenshots/ftf-overview.png)

| Panel | What to look for |
|---|---|
| Images per ID | IDs with one image: FalseTagFinder cannot check them |
| Keypoints per image | images with few keypoints give weak matches |
| Lowest own-ID share | the IDs whose images are most often predicted as another ID |
| Most-confused pairs | which label was predicted as which ID, and how often |
| Confusions | a matrix of the IDs involved in mismatches |
| One panel per extra column of the label table | numbers as a histogram, dates as a timeline, text as bars |

The overview also counts the skipped images: unreadable ones, ones with too few keypoints, and identical copies. If two
copies have different IDs, one of the labels is wrong.

The **Confusions** tab shows a larger matrix that you can zoom. The **Text** tab has the overview as text. The run folder
holds the same overview as `overview.png`, `overview.txt` and `overview.json`.

## Review the mismatches

**Review mismatches (N)** opens the mismatches on the [review screen](review.md), with decisions about their labels:

![The review of FalseTagFinder](assets/screenshots/ftf-review.jpg)

| Decision | Key | What it means |
|---|---|---|
| **Label correct** | `L` | the label is right; the prediction is wrong |
| **Use this ID** (on a card) | `Enter` | the label is wrong: the image shows this candidate |
| **Merge IDs** | `G` | the current ID and the compared candidate are the same animal: every image of the current ID gets the candidate's ID |
| **New ID** | `N` | the image shows an animal that is not in the database under any ID |
| **Remove image** | `X` | leave the image out of the database (a bad image, no animal) |
| **Unsure** | `U` | no decision on the label |

**Remove ID** (`Delete`, or on a card) rules a candidate out for the image. It is not a decision on the label, but the
[next round](#removed-ids-in-the-next-rounds) searches without that ID.

### Confused pairs: which side is wrong?

The mismatches are grouped by **confused pair** (label A predicted as B, or B as A), the largest group first. RAPID
cannot tell which of the two labels is wrong: compare the images of both IDs before you decide.

### Merge IDs: the direction

**Merge IDs** always merges the **current ID into the compared candidate**: the current ID disappears. For the other
direction, open an image of the candidate and merge there.

### Check next round

When you change a label, the mismatches that depended on it are marked **check next round**, with an orange banner that
gives the reason. `Tab` skips them: the next round checks them again with the corrected labels.

## Rounds

1. When you have decided, go back to the overview and click **Apply corrections and run again…**. It checks a corrected
   copy of the database, with the same settings.
2. Review the mismatches of the new round. One you confirmed with **Label correct** is not shown again, as long as its
   prediction stays the same.
3. Repeat until no mismatches are left to review.
4. To use the corrected database in RAPID, give the last `database_round<N>` folder as **Saved database** in the
   **Advanced settings**.

Your own images and label table are never changed. To fix them, apply the `corrections.csv` of every `database_round<N>`
folder, in order: each has the changes of one round. The folders also have the confirmed labels (`confirmed.csv`), the
removed IDs (`excluded.csv`) and the history of the rounds (`rounds.csv`).

From the command line, `--corrections-from <reviewed run folder>` starts the next round.

### Removed IDs in the next rounds

An image is searched without its removed IDs in every later round. For example, an image labelled `zebra4` was predicted
as `zebra9`, and you removed `zebra9`. If the next round predicts `zebra4`, it is no longer a mismatch.

- An image that gets another ID loses its removed IDs: they were ruled out for its old label.
- If you removed `zebra9` and later merge it into `zebra3`, then `zebra3` is removed instead. An image is never searched
  without its own ID.

## What FalseTagFinder does not find

- **Two animals under one ID**, when each has two or more images: their images find each other and have the same label.
- **IDs with one image**: there is no other image to compare with.
- **A wrong label that is consistent**: if all images of an animal have the same wrong ID, nothing disagrees.
