"""
run_form.py - what the start screen of the GUI asks and does, without a GUI
toolkit.

The start screen (rapid.gui.start_window) offers a RAPID run ("Identify
animals", chosen at first), the review of a finished run folder, and three
tools: the crop tool on an image folder, the renaming of the images of a
folder from a spreadsheet (rapid.tools.rename_imgs), and FalseTagFinder (the
check of the database labels, with its overview).
This module has everything of it that is not a widget, so it is tested
without the GUI install:

- the fields of each mode, with their label, tooltip and example text
  (``fields_of``); the screen only draws them
- the config of a run from the values of the form (``build_config``), with
  the same checks RAPID makes, so a mistake is shown before the run starts
- the run itself as a command (``run_command``, ``ftf_command``): the screen
  starts RAPID or FalseTagFinder as a process of its own, the same run as
  from the command line; also the next FalseTagFinder round
  (``corrections_command``), the search again of a reviewed RAPID run
  (``search_again_command``) and the renaming (``rename_command``)
- the run folder a finished run wrote (``existing_runs``, ``new_run_dir``)
- the output of the process as lines (``ProcessLog``): a progress bar
  rewrites its line instead of adding one
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from rapid.modules.run_logging import LOG_LEVELS
from rapid.modules.run_report import RUN_FILE
from rapid.modules.utils import (
    DEFAULT_MIN_KPS_RATIO,
    DEFAULT_MIN_RATIOS_FOR_CONF,
    DEFAULT_SEED,
    MAX_TOPN_IDS_MATCH,
    SEARCH_AUTO,
    SEARCH_CHOICES,
    is_image_file,
    normalize_optional_path,
    parse_min_kps_ratio,
    parse_min_ratios_for_conf,
    parse_seed,
    parse_topN_ids_match,
)
from rapid.version import version_label

# What the start screen offers: a run, the review of a finished one, the tools
MODE_IDENTIFY = "identify"
MODE_REVIEW = "review"
MODE_CROP = "crop"
MODE_RENAME = "rename"
MODE_FTF = "falsetagfinder"
MODES = (MODE_IDENTIFY, MODE_REVIEW, MODE_CROP, MODE_RENAME, MODE_FTF)
# The rows of the start screen: the modes by what they are for, RAPID first
GROUP_IDENTIFY = "identify"
GROUP_PREPARE = "prepare"
GROUP_DATABASE = "database"
MODE_GROUPS = (
    (GROUP_IDENTIFY, "Identify", (MODE_IDENTIFY, MODE_REVIEW)),
    (GROUP_PREPARE, "Prepare the images", (MODE_CROP, MODE_RENAME)),
    (GROUP_DATABASE, "Check the database", (MODE_FTF,)),
)
# The modes whose form has the settings of a run
RUN_MODES = (MODE_IDENTIFY, MODE_FTF)
MODE_TITLES = {
    MODE_IDENTIFY: "Identify animals",
    MODE_REVIEW: "Open a finished run",
    MODE_CROP: "Crop images",
    MODE_RENAME: "Rename images",
    MODE_FTF: "Check database labels",
}
MODE_TEXTS = {
    MODE_IDENTIFY: "Find out which animal of the database is on each query image.",
    MODE_REVIEW: "Check the predictions of a finished run folder, e.g. one "
    "from an edge device.",
    MODE_CROP: "Draw one crop on each image of a folder; the crops are saved "
    "next to it.",
    MODE_RENAME: "Copy the images of a folder under RAPID's names "
    "(ID_viewpoint_image), from a spreadsheet.",
    MODE_FTF: "FalseTagFinder: checks the ID labels of the database (its ground "
    "truth), with an overview of the database.",
}
# The button that starts each mode
MODE_ACTIONS = {
    MODE_IDENTIFY: "Identify",
    MODE_REVIEW: "Open review",
    MODE_CROP: "Open crop tool",
    MODE_RENAME: "Rename",
    MODE_FTF: "Check labels",
}

# What a field holds: decides its widget
KIND_FOLDER = "folder"
KIND_FILE = "file"
KIND_FOLDER_OR_IMAGE = "folder or image"
KIND_INT = "int"
KIND_FLOAT = "float"  # a number with decimals, always set
KIND_BOOL = "bool"
KIND_CHOICE = "choice"
# How an image is named when its ID is read from its filename
FILENAME_FORMAT = "<id>_<viewpoint>_<image>"
# Where the IDs of the images come from: None for their filenames, or the path of
# a label table ("" while none is chosen)
KIND_LABELS = "label table"
PATH_KINDS = (KIND_FOLDER, KIND_FILE, KIND_FOLDER_OR_IMAGE, KIND_LABELS)

# The config of the repository: its values are the defaults of the form
DEFAULT_CONFIG = Path(__file__).parents[3] / "config" / "config_RAPID.yaml"


@dataclass(frozen=True)
class Field:
    """One field of the start screen."""

    key: str  # the config key, or the name of the review setting
    label: str
    kind: str  # a KIND_* value
    tooltip: str
    example: str = ""  # shown in the empty box
    default: object = ""  # used when the config file has no value for it
    required: bool = False
    advanced: bool = False  # in the closed "Advanced settings"
    minimum: int = 0  # of an int or float field
    maximum: int = 2**31 - 1  # of an int or float field
    choices: tuple[str, ...] = ()  # of a choice field
    file_types: str = "CSV (*.csv)"  # of a file field, for its dialog
    filenames_text: str = ""  # of a labels field: when to take the filenames
    table_text: str = ""  # of a labels field: when to take a label table


# The settings of a RAPID run: the keys of config/config_RAPID.yaml
RUN_FIELDS = (
    Field(
        "q_imgs",
        "Query images",
        KIND_FOLDER_OR_IMAGE,
        "The images to identify: a folder, or a single image. Images in "
        "subfolders are only found with a query label table.",
        example="a folder or an image, e.g. /data/zebras/2026_survey",
        required=True,
    ),
    Field(
        "db_imgs",
        "Database images",
        KIND_FOLDER,
        "The folder with the images of the known individuals. The results "
        "are written next to it, into saved_RAPID/ (FalseTagFinder: "
        "saved_FalseTagFinder/).",
        example="e.g. /data/zebras/database",
        required=True,
    ),
    Field(
        "db_labels",
        "Database labels",
        KIND_LABELS,
        "Where RAPID reads which individual is on each database image. Ignored "
        "when a saved database is given: it keeps its own labels.",
        example="e.g. /data/zebras/database_labels.csv",
        default=None,
        filenames_text=f"The images are named {FILENAME_FORMAT}, e.g. "
        "zebra1_left_img1.jpg.",
        table_text="The images have other names: a CSV with the columns image_id, "
        "identity and path gives their IDs.",
    ),
    Field(
        "q_labels",
        "Query labels",
        KIND_LABELS,
        "Where RAPID reads which individual is on each query image, if that is "
        "known: the run then reports its accuracy. The labels do not change "
        "the predictions.",
        example="e.g. /data/zebras/survey_labels.csv",
        default=None,
        filenames_text=f"The images are named {FILENAME_FORMAT}, or their "
        "IDs are not known (any other name).",
        table_text="The images have other names or are in subfolders: a CSV with "
        "the columns image_id, identity and path lists them.",
    ),
    Field(
        "db_bundle",
        "Saved database",
        KIND_FOLDER,
        "Optional. The database folder an earlier run saved "
        "(saved_RAPID/database): the run then starts at once. Empty: the "
        "database is built from the database images, analysed and saved.",
        example="optional, e.g. /data/zebras/saved_RAPID/database",
        advanced=True,
    ),
    Field(
        "nr_kps",
        "Keypoints per image",
        KIND_INT,
        "The most SIFT keypoints extracted from an image. A saved database "
        "only works with the value it was built with.",
        default=150,
        advanced=True,
        minimum=1,
        maximum=100_000,
    ),
    Field(
        "min_kps_ratio",
        "Keypoint minimum (share)",
        KIND_FLOAT,
        "An image needs at least this share of the keypoints per image, or "
        "it is skipped: 1 asks for all of them, 0.5 for half (75 of 150). A "
        "saved database keeps the images its own value let in.",
        default=DEFAULT_MIN_KPS_RATIO,
        advanced=True,
        minimum=0,
        maximum=1,
    ),
    Field(
        "topN_ids_match",
        "Candidate IDs kept",
        KIND_INT,
        "The most individuals kept as candidates of a query and written to "
        "predictions.csv, and so the most the review can show (2 to "
        f"{MAX_TOPN_IDS_MATCH}: the confidence compares the best two).",
        default=10,
        advanced=True,
        minimum=2,
        maximum=MAX_TOPN_IDS_MATCH,
    ),
    Field(
        "conf_score_limit",
        "Images for the confidence analysis",
        KIND_INT,
        "The number of labelled database images sampled when a new database "
        "is analysed for the confidence score. More is slower to build.",
        default=500,
        advanced=True,
        minimum=1,
        maximum=10_000_000,
    ),
    Field(
        "min_ratios_for_conf",
        "Fewest ratios for a confidence curve",
        KIND_INT,
        "A confidence curve is only fitted on at least this many values of "
        "the database analysis; with fewer the runs have no confidence.",
        default=DEFAULT_MIN_RATIOS_FOR_CONF,
        advanced=True,
        minimum=2,
        maximum=10_000_000,
    ),
    Field(
        "search",
        "Search",
        KIND_CHOICE,
        "How the nearest database keypoints are found. auto: annoy, or the "
        "exact search if annoy cannot be loaded on this computer (the run then "
        "says so). annoy: only annoy. exact: compares every keypoint; slower on a "
        "large database, and its predictions can differ from annoy's.",
        default=SEARCH_AUTO,
        advanced=True,
        choices=SEARCH_CHOICES,
    ),
    Field(
        "viewpoint_enabled",
        "Viewpoint estimation (zebras)",
        KIND_BOOL,
        "Estimate the viewpoint of zebra images and flag predictions whose "
        "viewpoints differ. Slower, and it needs the viewpoint install "
        "(rapid[viewpoint], see README).",
        default=False,
        advanced=True,
    ),
    Field(
        "viewpoint_mismatch_threshold",
        "Viewpoint mismatch from (degrees)",
        KIND_INT,
        "Two viewpoints that differ by more than this many degrees count as "
        "a mismatch. Only used with the viewpoint estimation.",
        default=60,
        advanced=True,
        minimum=0,
        maximum=180,
    ),
    Field(
        "save_matches",
        "Save the keypoint matches",
        KIND_BOOL,
        "Write every keypoint match into the run folder (matches.npz). The "
        "review needs it to draw the matches.",
        default=True,
        advanced=True,
    ),
    Field(
        "seed",
        "Random seed",
        KIND_INT,
        "The same seed and inputs give the same results.",
        default=DEFAULT_SEED,
        advanced=True,
        minimum=0,
    ),
    Field(
        "log_level",
        "Detail of the log shown",
        KIND_CHOICE,
        "How much of the run is shown while it runs. The log file in the "
        "run folder always gets everything.",
        default="INFO",
        advanced=True,
        choices=tuple(LOG_LEVELS),
    ),
)

# The settings of a FalseTagFinder run: the run's settings without the
# queries and the viewpoint (the keys of config/config_FalseTagFinder.yaml)
FTF_KEYS = (
    "db_imgs",
    "db_labels",
    "db_bundle",
    "nr_kps",
    "min_kps_ratio",
    "topN_ids_match",
    "conf_score_limit",
    "min_ratios_for_conf",
    "search",
    "save_matches",
    "seed",
    "log_level",
)
FTF_FIELDS = tuple(field for field in RUN_FIELDS if field.key in FTF_KEYS)

# What the review of a finished run asks
RUN_DIR = "run_dir"
QUERY_FOLDER = "query_folder"
DB_FOLDER = "db_folder"

REVIEW_FIELDS = (
    Field(
        RUN_DIR,
        "Run folder",
        KIND_FOLDER,
        "The folder of a finished run, with predictions.csv and run.json. "
        "The review writes only its decisions (decisions.csv) into it.",
        example="e.g. /data/zebras/saved_RAPID/runs/2026-12-08_10-00-00",
        required=True,
    ),
    Field(
        QUERY_FOLDER,
        "Query images",
        KIND_FOLDER,
        "Optional. Where the query images of the run are on this computer. "
        "Empty: the folder the run used.",
        example="optional: only if the images are in another folder now",
    ),
    Field(
        DB_FOLDER,
        "Database images",
        KIND_FOLDER,
        "Optional. Where the database images of the run are on this "
        "computer. Empty: the folder the run used.",
        example="optional: only if the images are in another folder now",
    ),
)


# What the crop tool asks: only the folder
CROP_FOLDER = "crop_folder"

CROP_FIELDS = (
    Field(
        CROP_FOLDER,
        "Image folder",
        KIND_FOLDER,
        "The folder of the images to crop, its subfolders included. The "
        "crops are saved with the same names in <folder>_crops next to it; "
        "the images are not changed.",
        example="e.g. /data/zebras/query",
        required=True,
    ),
)


RENAME_IMAGES = "rename_images"
RENAME_SPREADSHEET = "rename_spreadsheet"

RENAME_FIELDS = (
    Field(
        RENAME_IMAGES,
        "Image folder",
        KIND_FOLDER,
        "The folder of the images to rename. They are copied, under their new "
        "names, into renamed_images next to it; the images are not changed.",
        example="e.g. /data/zebras/camera_trap",
        required=True,
    ),
    Field(
        RENAME_SPREADSHEET,
        "Spreadsheet",
        KIND_FILE,
        "A CSV or Excel file with one row per image and the columns "
        "filename (the image's name in the folder), animal-ID, viewpoint and "
        "img-ID; the new name is <animal-ID>_<viewpoint>_<img-ID>.",
        example="e.g. /data/zebras/camera_trap.xlsx",
        required=True,
        file_types="Spreadsheets (*.csv *.xlsx *.xls)",
    ),
)


def fields_of(mode: str) -> tuple[Field, ...]:
    """The fields the start screen shows for a mode, in their order."""
    if mode == MODE_IDENTIFY:
        return RUN_FIELDS
    if mode == MODE_REVIEW:
        return REVIEW_FIELDS
    if mode == MODE_FTF:
        return FTF_FIELDS
    if mode == MODE_CROP:
        return CROP_FIELDS
    if mode == MODE_RENAME:
        return RENAME_FIELDS
    raise ValueError(f"Unknown mode {mode!r}; use one of {', '.join(MODES)}")


def default_values(config_path=None) -> dict:
    """
    The value every field starts with: {key: value}, for the fields of all
    modes.

    The settings of a run take the value of the config file
    (``config_path``, default: config/config_RAPID.yaml of the repository);
    a setting the file leaves empty, or a file that cannot be read (an
    install without the repository), gives the field's own default. The path
    fields always start empty: the paths in the config file are examples.
    """
    try:
        with open(config_path or DEFAULT_CONFIG, encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        config = {}
    values = {}
    for field in RUN_FIELDS:
        value = config.get(field.key) if isinstance(config, dict) else None
        if field.kind in PATH_KINDS or value is None:
            value = field.default
        values[field.key] = value
    for field in REVIEW_FIELDS + CROP_FIELDS + RENAME_FIELDS:
        values[field.key] = field.default
    return values


class FormError(ValueError):
    """The form cannot be started as it is; the message has one line per
    problem."""


def _path(value) -> str | None:
    return normalize_optional_path(value if isinstance(value, str) else None)


def _exists(path: str, kind: str) -> bool:
    """Whether a path of this kind (a PATH_KINDS value) is there."""
    if kind in (KIND_FILE, KIND_LABELS):
        return os.path.isfile(path)
    return os.path.isdir(path) or (kind == KIND_FOLDER_OR_IMAGE and is_image_file(path))


def _checked_paths(fields, values: dict, problems: list[str]) -> dict:
    """{key: path or None} of the path fields; what is wrong with them is
    added to ``problems``."""
    paths = {}
    for field in fields:
        if field.kind not in PATH_KINDS:
            continue
        value = values.get(field.key)
        path = _path(value)
        paths[field.key] = path
        if path is None:
            if field.kind == KIND_LABELS and value is not None:
                problems.append(
                    f"{field.label}: choose a {field.kind}, or take the IDs from "
                    "the filenames."
                )
            elif field.required:
                problems.append(f"{field.label}: choose a {field.kind}.")
        elif not _exists(path, field.kind):
            problems.append(f"{field.label}: there is no {field.kind} {path}")
    return paths


def build_config(values: dict, fields=RUN_FIELDS) -> dict:
    """
    The config of a RAPID run from the values of the form: {config key:
    value}, with the keys of config/config_RAPID.yaml in their order. An
    empty path is None, as an empty line of the YAML. With ``fields``
    FTF_FIELDS: the config of a FalseTagFinder run.

    Raises a FormError that names every problem: a required folder that is
    missing, a given path that does not exist, a number RAPID would refuse.
    """
    problems: list[str] = []
    config = _checked_paths(fields, values, problems)
    for field in fields:
        if field.kind in PATH_KINDS:
            continue
        value = values.get(field.key, field.default)
        if field.kind == KIND_INT and (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not field.minimum <= value <= field.maximum
        ):
            problems.append(
                f"{field.label}: a whole number from {field.minimum} to "
                f"{field.maximum}, got {value!r}"
            )
        elif field.kind == KIND_FLOAT and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not field.minimum <= value <= field.maximum
        ):
            problems.append(
                f"{field.label}: a number from {field.minimum} to "
                f"{field.maximum}, got {value!r}"
            )
        elif field.kind == KIND_BOOL and not isinstance(value, bool):
            problems.append(f"{field.label}: on or off, got {value!r}")
        elif field.kind == KIND_CHOICE and value not in field.choices:
            problems.append(
                f"{field.label}: one of {', '.join(field.choices)}, got {value!r}"
            )
        config[field.key] = value
    # RAPID's own checks, so the form and the run agree
    for key, parse in (
        ("topN_ids_match", parse_topN_ids_match),
        ("min_kps_ratio", parse_min_kps_ratio),
        ("min_ratios_for_conf", parse_min_ratios_for_conf),
        ("seed", parse_seed),
    ):
        try:
            parse(config[key])
        except ValueError as error:
            if not any(problem.startswith(_label(key)) for problem in problems):
                problems.append(f"{_label(key)}: {error}")
    if problems:
        raise FormError("\n".join(problems))
    return {field.key: config[field.key] for field in fields}


def _label(key: str) -> str:
    return next(field.label for field in RUN_FIELDS if field.key == key)


def review_settings(values: dict) -> dict:
    """
    What the review of a finished run is opened with, from the values of the
    form: {"run_dir", "query_folder", "db_folder"}, the last two None if
    empty.

    Raises a FormError that names every problem.
    """
    problems: list[str] = []
    settings = _checked_paths(REVIEW_FIELDS, values, problems)
    run_dir = settings[RUN_DIR]
    if (
        run_dir is not None
        and os.path.isdir(run_dir)
        and not os.path.isfile(os.path.join(run_dir, RUN_FILE))
    ):
        problems.append(
            f"Run folder: {run_dir} has no {RUN_FILE}, so it is not the "
            "folder of a finished run."
        )
    if problems:
        raise FormError("\n".join(problems))
    return settings


def crop_tool_folder(values: dict) -> str:
    """The image folder the crop tool is opened on, from the values of the
    form. Raises a FormError if it is not chosen or does not exist."""
    problems: list[str] = []
    folder = _checked_paths(CROP_FIELDS, values, problems)[CROP_FOLDER]
    if problems:
        raise FormError("\n".join(problems))
    return folder


def rename_paths(values: dict) -> tuple[str, str]:
    """(image folder, spreadsheet) of the renaming, from the values of the
    form. Raises a FormError if one is not chosen or does not exist."""
    problems: list[str] = []
    paths = _checked_paths(RENAME_FIELDS, values, problems)
    if problems:
        raise FormError("\n".join(problems))
    return paths[RENAME_IMAGES], paths[RENAME_SPREADSHEET]


def write_config(config: dict, path) -> Path:
    """Write the config of a run as a YAML file, the keys in their order,
    with the RAPID version that wrote it as a comment on the first line."""
    path = Path(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Written by {version_label()}\n")
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    return path


def run_command(config_path) -> list[str]:
    """The command of a RAPID run with the given config file: this Python
    with the RAPID program, so it works without ``RAPID`` on the PATH. -u:
    the output arrives line by line, not at the end."""
    return [sys.executable, "-u", "-m", "rapid.RAPID", "--config", str(config_path)]


def ftf_command(config_path) -> list[str]:
    """The command of a FalseTagFinder run with the given config file."""
    return [
        sys.executable,
        "-u",
        "-m",
        "rapid.FalseTagFinder",
        "--config",
        str(config_path),
    ]


def corrections_command(run_dir) -> list[str]:
    """The command of the next FalseTagFinder round: apply the review of
    ``run_dir`` to a new database and check it with the run's settings."""
    return [
        sys.executable,
        "-u",
        "-m",
        "rapid.FalseTagFinder",
        "--corrections-from",
        str(run_dir),
    ]


def search_again_command(run_dir) -> list[str]:
    """The command of a search again of a reviewed RAPID run."""
    return [sys.executable, "-u", "-m", "rapid.RAPID", "--search-again", str(run_dir)]


def rename_command(images, spreadsheet) -> list[str]:
    """The command that renames the images of a folder (rapid.tools.rename_imgs)."""
    return [
        sys.executable,
        "-u",
        "-m",
        "rapid.tools.rename_imgs",
        "--images",
        str(images),
        "--spreadsheet",
        str(spreadsheet),
    ]


# The save folder of each program, next to the database image folder
SAVE_FOLDERS = {"RAPID": "saved_RAPID", "FalseTagFinder": "saved_FalseTagFinder"}


def database_images_of(run_dir) -> Path:
    """The database image folder of a finished run folder, from its
    run.json."""
    facts = json.loads((Path(run_dir) / RUN_FILE).read_text(encoding="utf-8"))
    return Path(facts["paths"]["database_images"])


def runs_dir(config: dict, program: str = "RAPID") -> Path:
    """Where a program puts the run folders of this config: saved_RAPID/runs
    (or saved_FalseTagFinder/runs) next to the database image folder (as
    RAPID.main)."""
    return (
        Path(os.path.normpath(config["db_imgs"])).parent
        / SAVE_FOLDERS[program]
        / "runs"
    )


def existing_runs(config: dict, program: str = "RAPID") -> set[str]:
    """The names of the run folders that are there now; taken before a run,
    for ``new_run_dir``."""
    folder = runs_dir(config, program)
    if not folder.is_dir():
        return set()
    return {entry.name for entry in folder.iterdir() if entry.is_dir()}


def new_run_dir(config: dict, before: set[str], program: str = "RAPID") -> Path | None:
    """
    The finished run folder that was not there ``before`` (``existing_runs``),
    or None if there is none: the run stopped before it wrote its run.json.
    With several (another run next to the same database at the same time) the
    last one by name, which is the last one started.
    """
    folder = runs_dir(config, program)
    new = sorted(
        name
        for name in existing_runs(config, program) - set(before)
        if (folder / name / RUN_FILE).is_file()
    )
    return folder / new[-1] if new else None


class ProcessLog:
    """
    The output of a run as the lines a terminal would show.

    A progress bar ends its line with a carriage return and writes it again:
    the line is then replaced, not added. ``feed`` takes the output in any
    pieces; ``lines`` has the finished lines and the one being written.
    """

    def __init__(self, max_lines: int = 5000):
        self.lines: list[str] = [""]
        self.max_lines = max_lines
        self._rewrite = False  # the next character starts the last line anew

    def feed(self, text: str) -> None:
        for char in text:
            if char == "\n":
                self.lines.append("")
                self._rewrite = False
            elif char == "\r":
                self._rewrite = True
            else:
                if self._rewrite:
                    self.lines[-1] = ""
                    self._rewrite = False
                self.lines[-1] += char
        if len(self.lines) > self.max_lines:
            del self.lines[: len(self.lines) - self.max_lines]

    @property
    def text(self) -> str:
        return "\n".join(self.lines).rstrip("\n")

    def tail(self, nr_lines: int) -> str:
        """The last ``nr_lines`` lines that are not empty."""
        return "\n".join([line for line in self.lines if line.strip()][-nr_lines:])
