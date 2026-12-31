# Prepare your data

## Database and query images

RAPID compares two folders of images:

- **Database**: images of animals you know. Each image needs a **label**, the ID of its animal. RAPID can only predict
  animals that are in the database.
- **Queries**: the images you want identified. They need no label. Labels are mainly for testing: with them, RAPID also
  computes its [accuracy](run-and-results.md#accuracy), and the review shows whether each prediction is right.

Each image shows **one animal, cropped** to a box around it. The box does not have to be tight, but other animals in it
confuse the match. The database needs images from a similar viewpoint as each query (see
[Best practices](best-practices.md)).

RAPID reads `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif` and `.tiff` files. A file it cannot read is skipped and listed in
the results.

## Labels: filenames or a label table

=== "Filenames"

    The default. Name each image `animalID_viewpoint_frameID.filetype`, e.g. `jaguar7_left_23.jpg` or
    `tiger18_unknownvp_54.png`. The ID is the part before the first `_`, the viewpoint the part after it; a name needs
    at least two `_`. Images in subfolders are not read.

    On the start screen, choose **From the filenames** (in the config: leave `db_labels` and `q_labels` empty).

    To rename many images at once, see [Rename images](#rename-images).

=== "Label table"

    A CSV file with one row per image. The images can have any name and be in subfolders. On the start screen, choose
    **From a label table** and give its path (in the config: `db_labels` or `q_labels`).

    | Column | What it holds |
    |---|---|
    | `image_id` | a unique name for the image (any text, e.g. the filename) |
    | `identity` | the animal ID; empty or `unknown` means unlabelled |
    | `path` | the image file, relative to the image folder, e.g. `camera3/IMG_0012.jpg` |
    | `viewpoint` | optional: the side seen, e.g. `left`, `right` |

    ```
    image_id,identity,path
    1,jaguar7,camera3/IMG_0012.jpg
    2,007,camera3/IMG_0013.jpg
    3,,camera4/IMG_0101.jpg
    ```

    - Other columns are kept, and shown in FalseTagFinder's
      [database overview](check-database.md#the-database-overview).
    - Every value is read as text, so `007` stays `007`.
    - Examples: `database_labels.csv` and `query_labels.csv` in `data/demo/rapid_demo`.

The labels are checked before a run starts. A missing column, a repeated `image_id` or a `path` that is not an image
file stops the run with a list of the problems. Images that are not in the table are ignored, with a warning.

## Unlabelled images

- **Queries** without a label are identified as usual, but left out of the accuracy.
- **Database images** without a label are left out of the database, with a warning.

!!! warning "Camera filenames"
    With filename labels, a name like `DSC01234.JPG` counts as unlabelled. But a camera name with two underscores, such
    as `IMG_2024_001.jpg`, is read as the ID `IMG`. Give such folders a label table.

## Crop the images

If your images are whole photos, choose **Crop images** on the start screen and give the image folder:

![The crop tool](assets/screenshots/crop-tool.jpg)

- The images of the folder and its subfolders are on the left: ✔ cropped, · not cropped, ⚠ cannot be read.
- **Drag** on the image to draw the crop. Drag inside it to move it, or an edge or corner to resize it.
- `Enter` saves the crop and opens the next image. `←` and `→` save it and open the previous or next image. `Del`
  removes it.

The crops are saved with the same names (and subfolders) in `<folder>_crops`, next to the folder. Your images are never
changed. The boxes are kept in `crops.csv` there, so you can stop and continue later.

Then use the `_crops` folder as the database or query folder. If it has subfolders, give it a label table.

## Rename images

**Rename images** copies the images of a folder under RAPID's filename labels. You do not need it if you have a
[label table](#labels-filenames-or-a-label-table). It takes the names from a spreadsheet (`.xlsx`, `.xls` or `.csv`)
with the columns:

| Column | What it holds | Example |
|---|---|---|
| `filename` | the current name of the image | `id18_left_img-0000318.jpg` |
| `img-ID` | the frame or image number | `img-0000318` |
| `animal-ID` | the animal's ID | `zeb18` |
| `viewpoint` | the side seen | `left` |

The example becomes `zeb18_left_img-0000318.jpg`. The copies go to `renamed_images` next to the folder; the originals
stay as they are. To try it: `data/demo/example_rename` with `data/demo/example_rename.xlsx`.
