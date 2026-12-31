# RAPID animal re-identification

![Concept_image](data/intro_overview.png)

**RAPID re-identifies individual animals by their coat pattern** (stripes, spots, rosettes). For each cropped query
image, it predicts which animal of your database is on it, with a confidence score. It is fast on a CPU, runs on edge
devices (e.g. drones), and needs no training.

- **Identify**: RAPID predicts the ID of every query image.
- **Review**: check each prediction by eye, correct it if needed, and export the labels.
- **Check the database**: FalseTagFinder finds images in your database that probably have a wrong ID.
- **Prepare the images**: crop and rename them.

**How to install and use it: [user manual](https://robot-perception-group.github.io/RAPID-animal-reidentification/).** For more, read our
[paper](https://besjournals.onlinelibrary.wiley.com/doi/10.1111/2041-210x.70332) and watch the
[video abstract](https://www.youtube.com/watch?v=O6NWzLEivr8).

## Benefits and limitations

| Benefits | Limitations |
|---|---|
| accurate and fast, without a GPU | works only with patterned animals |
| suitable for edge devices, e.g. drones | needs one cropped animal per image (the box does not have to be tight) |
| works with many species, without training | does not recognise new animals by itself: you name them in the review |
| shows the matched keypoints, so you can check every prediction by eye | the database needs images from a similar viewpoint as the query |

## Performance

Top-1 accuracy on public benchmark datasets:

| Accuracy (top-1) | Species | Dataset |
|---|---|---|
| 99% | Plains and Grevy's zebra | [StripeSpotter](https://dl.acm.org/doi/abs/10.1145/1991996.1992002) |
| 95% | Amur tiger | [ATRW](https://arxiv.org/abs/1906.05586) |
| 99% | Holstein Friesian cattle | [AerialCattle](https://openaccess.thecvf.com/content_ICCV_2017_workshops/w41/html/Andrew_Visual_Localisation_and_ICCV_2017_paper.html) |
| 89% | Masai giraffe and plains zebra | [GiraffeZebraID](https://aaai.org/papers/15245-15245-animal-population-censusing-at-scale-with-citizen-science-and-photographic-identification/) |
| 80% | Grevy's zebra | [ZebraStereoID](https://doi.org/10.18419/DARUS-5957) |
| 93% | Jaguar | [JaguarID](https://doi.org/10.18419/DARUS-5954) |

Speed per query, on the CPU only: ~60 FPS on a PC, ~50 FPS on a laptop and ~12 FPS on an edge device
([hardware](https://robot-perception-group.github.io/RAPID-animal-reidentification/performance/)). The data and splits behind the
accuracy are in the [RAPID Test Dataset](https://doi.org/10.18419/DARUS-5958).

## Install

You do not need Python or administrator rights: the install script downloads everything into the RAPID folder.

1. Download RAPID from the
   [releases page](https://github.com/robot-perception-group/RAPID-animal-reidentification/releases/latest)
   (**Source code**) and extract it, or clone it with git.
2. Run the install script in the `scripts` folder:
   - **Windows**: double-click `install_on_windows`. If you downloaded the zip, unblock it before you extract it
     (right-click, **Properties**, **Unblock**), or Windows may block the script.
   - **Linux**: in a terminal in `scripts`, run `chmod +x install_on_linux.sh` and `./install_on_linux.sh`.
3. Open RAPID with the **RAPID** shortcut on the desktop, and follow the
   [Quick start](https://robot-perception-group.github.io/RAPID-animal-reidentification/quick-start/) with the demo images.

The [install page](https://robot-perception-group.github.io/RAPID-animal-reidentification/install/) of the manual has the other
options, such as the smaller core for edge devices (`rapid`) and the viewpoint estimation for zebras
(`rapid[viewpoint]`), and help if the install fails.

## Help and contributing

Questions, bugs or ideas? [Open an issue](https://github.com/robot-perception-group/RAPID-animal-reidentification/issues/new).
We are happy to help you set up RAPID and run it on your own data.

To change the code, see [CONTRIBUTING.md](CONTRIBUTING.md). The changes of each release are in
[CHANGELOG.md](CHANGELOG.md).

## Cite

Zábó, A., Chaquinga, R., Palacios Pérez, J., Rubenstein, D., Nagy, M., & Ahmad, A. (2026). RAPID: Real-time animal
pattern re-identification on edge devices, an open-source tool for field deployment. Methods in Ecology and
Evolution, 17, 2379–2394. https://doi.org/10.1111/2041-210x.70332

## Licence

- **RAPID**: [GNU General Public License v3.0](LICENSE).
- **Viewpoint estimation** (optional, `rapid[viewpoint]`): [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
  and two YOLO pose models trained with it (`cropped_sideview.pt`, `cropped_uav.pt`) are under the AGPL-3.0.
- **Demo images** (`data/demo/rapid_demo`, `data/demo/falsetagfinder_demo`): from the Great Zebra and Giraffe Count and ID
  dataset, under the Community Data License Agreement – Permissive 1.0. We cropped, downscaled and renamed them (source
  and citation in [data/demo/README.md](data/demo/README.md)).
