# RAPID user manual

RAPID re-identifies individual animals by their coat pattern (stripes, spots, rosettes). You give it two folders: a
**database** of images of known animals, and the **query** images you want to identify. For each query, RAPID predicts
which animal of the database it shows, with a confidence score. You then check the predictions on the review screen.

![RAPID: from a cropped image to an ID with a confidence score](assets/overview.png)

RAPID needs no GPU and no training. It runs on laptops, but also on smaller computers in the field, e.g. on drones. For more,
read the [paper](https://besjournals.onlinelibrary.wiley.com/doi/10.1111/2041-210x.70332) and watch the [video abstract](https://www.youtube.com/watch?v=O6NWzLEivr8).

## What RAPID does

- **Identify**: predicts the ID of every query image, accompanied by a confidence score.
- **Review**: shows each query next to the database images of its candidates, with the matching keypoints drawn
  between them. You accept a candidate, name a new individual or mark the query unsure, and export the labels.
- **Check the database** (FalseTagFinder): finds database images that are probably labelled with the wrong ID, and
  gives an overview of the database.
- **Prepare the images**: crop the animals by hand, and rename images from a spreadsheet.

## What it is good for

- Patterned animals: RAPID has been shown to work fast and accurately with zebras, giraffes, tigers, jaguars and
  cattle (see [Capabilities and performance](performance.md)), and is currently being tested with further species.
- Images taken from the ground (e.g. hand-held cameras, camera traps) and from the air (e.g. drones).
- Small datasets: a few images per animal are enough, if the viewpoints are similar.
- Computers without a GPU, and edge devices.
- Results you can check: RAPID shows the matched keypoints of every prediction.

## What it is not good for

- Animals without a pattern on their body.
- Whole photos: RAPID needs each animal cropped (the box does not have to be tight). The
  [crop tool](prepare-data.md#crop-the-images) helps.
- Finding new animals by itself: RAPID always predicts an animal of the database. A new animal gets a prediction too,
  usually with a low confidence. You name it as a new individual in the review.
- Comparing different viewpoints: the database needs images of the animal taken from a similar viewpoint as the query.

If RAPID does not fit your data, see the other great tools we recommend: [Related tools](related-tools.md).

## Where to go next

| You want to | Read |
|---|---|
| install RAPID | [Install](install.md) |
| try it on demo images | [Quick start: the demo](quick-start.md) |
| use your own images | [Prepare your data](prepare-data.md), then [Run RAPID and read the results](run-and-results.md) |
| check the predictions | [Review the predictions](review.md) |
| find wrong labels in your database | [Check the database](check-database.md) |
| get the best results | [Best practices and common mistakes](best-practices.md) |
| know the accuracy and speed | [Capabilities and performance](performance.md) |
| understand the method or change the code | [How it works](how-it-works.md), [Contribute, contact and cite](contribute.md) |
