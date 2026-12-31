# Demo data

| Folder | What it is for |
|---|---|
| `rapid_demo/` | identify and review: 72 database images of 12 zebras, 26 query images, the same labels as tables (`database_labels.csv`, `query_labels.csv`) |
| `falsetagfinder_demo/` | check a database: 49 images, a label table with errors on purpose (`database_labels_with_errors.csv`) and the errors (`planted_errors.csv`) |
| `example_rename/`, `example_rename.xlsx` | rename images from a spreadsheet |

The steps are in the manual, "Quick start: the demo" (`docs/quick-start.md`).

## Source and licence of `rapid_demo` and `falsetagfinder_demo`

The images are from the Great Zebra and Giraffe Count and ID dataset,
<https://lila.science/datasets/great-zebra-giraffe-id>, licensed under the Community Data License Agreement –
Permissive, Version 1.0, <https://cdla.dev/permissive-1-0/>.

We cropped and downscaled them (at most 800 px), and renamed them for simplicity: `zebra1_left_img3.jpg` is image 3 of
zebra 1, seen from the left. The IDs and image numbers are not those of the original dataset.

J. Parham, J. Crall, C. Stewart, T. Berger-Wolf and D. Rubenstein. Animal population censusing at scale with
citizen science and photographic identification. AAAI Spring Symposium, 2017.
