# Contribute, contact and cite

## Report a bug or ask for a feature

[Open an issue on GitHub](https://github.com/robot-perception-group/RAPID-animal-reidentification/issues/new). For a
bug, please add:

- what you did, what you expected and what happened;
- the log file of the run (`saved_RAPID/runs/<date>_<time>/logs/`): it has the versions and the full config;
- your system (Windows or Linux, and its version).

We are happy to help you set up RAPID and run it on your own computer and your own data.

## Contribute code

Contributions are welcome. [CONTRIBUTING.md](https://github.com/robot-perception-group/RAPID-animal-reidentification/blob/main/CONTRIBUTING.md)
describes the development setup, the tests and the checks. In short:

```bash
uv sync --extra gui          # RAPID with its screens and the developer tools
uv run pre-commit install    # the checks on every commit
uv run pytest                # the fast tests
uv run pytest -m e2e         # the end-to-end tests on the demo data
```

Two rules guide the code:

- RAPID stays fast on a CPU and runs on edge devices. Slower features come behind a setting that is off by default.
- The predictions on the demo data change only on purpose.

To work on this manual: the pages are in `docs/`, and `uv run --group docs zensical serve` shows them at
`http://localhost:8000` while you edit.

## Contact

Questions, bugs and ideas: [GitHub issues](https://github.com/robot-perception-group/RAPID-animal-reidentification/issues).
The authors are listed in the [paper](https://besjournals.onlinelibrary.wiley.com/doi/10.1111/2041-210x.70332).

## Cite

If you use RAPID in your work, please cite:

> Zábó, A., Chaquinga, R., Palacios Pérez, J., Rubenstein, D., Nagy, M., & Ahmad, A. (2026). RAPID: Real-time animal
> pattern re-identification on edge devices, an open-source tool for field deployment. *Methods in Ecology and
> Evolution*, 17, 2379–2394. <https://doi.org/10.1111/2041-210x.70332>

## Licence

RAPID is free software under the [GNU General Public License v3.0](https://github.com/robot-perception-group/RAPID-animal-reidentification/blob/main/LICENSE).

The optional viewpoint estimation (`rapid[viewpoint]`) uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
and two YOLO pose models trained with it (`cropped_sideview.pt`, `cropped_uav.pt`), which are under the
[GNU Affero General Public License v3.0](https://www.gnu.org/licenses/agpl-3.0.html). RAPID itself stays under GPL-3.0.
