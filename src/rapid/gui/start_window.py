"""
start_window.py - the start screen of the GUI.

Its cards are in rows by what they are for. The first row is RAPID: "Identify
animals", a RAPID run, which is chosen at first, and "Open a finished run", its
review. The rows under it have smaller cards: the crop tool on an image folder
(rapid.gui.crop_window), the renaming of the images of a folder from a
spreadsheet (rapid.tools.rename_imgs) and FalseTagFinder, the check of the
database labels. The form of the chosen card is under the rows. What the
fields are, how a run's config is built from them and how a run is started is
in rapid.modules.run_form, without the GUI toolkit; the window draws the
fields and passes the clicks on.

A run is a process of its own (``RAPID --config <file>`` or
``FalseTagFinder --config <file>``, the same run as from the command line), so
the window stays alive, shows the run's output and can cancel it. Nothing opens
by itself when it has finished: a small window (FinishedBox) offers the review
(of a FalseTagFinder run: its overview), and so does a button under the output.
The renaming is a process of its own too; at its end the screen says where the
copies are.

The start screen is the first page of the window (rapid.gui.main_window): the
review, the overview and the crop tool open as pages on top of it.
It remembers the chosen mode, the values of its fields and the folder of the
last file dialog for the next start (rapid.gui.settings): when something is
started and when the window closes.
"""

from __future__ import annotations

import codecs
import html
import json
import os
import re
import tempfile
from functools import partial
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, QSize, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QFontDatabase
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from rapid.gui import settings, style
from rapid.gui.crop_window import CropWindow
from rapid.gui.main_window import main_window_of
from rapid.gui.overview_window import OverviewWindow
from rapid.gui.review_window import ReviewWindow
from rapid.modules import run_form
from rapid.modules.labels import REQUIRED_COLUMNS
from rapid.modules.run_form import (
    DB_FOLDER,
    FILENAME_FORMAT,
    GROUP_IDENTIFY,
    KIND_BOOL,
    KIND_CHOICE,
    KIND_FILE,
    KIND_FLOAT,
    KIND_FOLDER,
    KIND_FOLDER_OR_IMAGE,
    KIND_INT,
    KIND_LABELS,
    MODE_ACTIONS,
    MODE_CROP,
    MODE_FTF,
    MODE_GROUPS,
    MODE_IDENTIFY,
    MODE_RENAME,
    MODE_REVIEW,
    MODE_TEXTS,
    MODE_TITLES,
    PATH_KINDS,
    QUERY_FOLDER,
    RUN_DIR,
    RUN_MODES,
    Field,
    FormError,
    ProcessLog,
)
from rapid.modules.run_report import RUN_FILE, SUMMARY_FILE, search_note
from rapid.modules.utils import IMAGE_EXTENSIONS
from rapid.review.decisions import FTF_PROGRAM
from rapid.review.records import load_run
from rapid.review.session import ReviewSession
from rapid.tools.crop_folder import CropFolder
from rapid.tools.rename_imgs import out_dir_of

LABEL_WIDTH = 270  # of the field names, px
GROUP_WIDTH = 170  # of the names of the rows of cards, px
MODES_PER_ROW = max(len(modes) for _, _, modes in MODE_GROUPS)
FAILED_LINES = 12  # of the output, shown when a run fails
IMAGE_FILE_TYPES = "Images ({})".format(
    " ".join(f"*{e} *{e.upper()}" for e in IMAGE_EXTENSIONS)
)


def _label(text: str = "", name: str = "") -> QLabel:
    label = QLabel(text)
    label.setObjectName(name)
    return label


def _frame(name: str) -> QFrame:
    frame = QFrame()
    frame.setObjectName(name)
    return frame


class ModeButton(QPushButton):
    """A card of the page: its title with a line of text under it, in the
    colour of its row (``group``). ``small``: not of the first row."""

    def __init__(self, mode: str, group: str, small: bool):
        super().__init__()
        self.mode = mode
        self.setObjectName("mode")
        self.setProperty("group", group)
        self.setCheckable(True)
        self.setToolTip(MODE_TEXTS[mode])
        self.title = _label(MODE_TITLES[mode], "modeTitle")
        self.text_label = _label(MODE_TEXTS[mode], "modeText")
        self.text_label.setWordWrap(True)
        for label in (self.title, self.text_label):
            label.setProperty("small", small)
        margin = 8 if small else 16
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, margin, 16, margin)
        layout.setSpacing(2 if small else 4)
        for label in (self.title, self.text_label):
            # The click goes to the button under the text
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            layout.addWidget(label)
        layout.addStretch(1)
        # As high as its text needs at its width: the text wraps on a narrow
        # window instead of being cut
        policy = self.sizePolicy()
        policy.setVerticalPolicy(QSizePolicy.Policy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def minimumSizeHint(self) -> QSize:
        """As wide as its title and the longest word of its text. Narrower,
        the text would wrap into more lines than its height is made for, as
        that height is worked out at the text's minimum width."""
        return self.layout().minimumSize()


class FinishedBox(QMessageBox):
    """The small window that says a run has finished and offers to open its
    result. It is not modal: the output of the run behind it can still be
    scrolled and read."""

    def __init__(self, text: str, open_text: str, parent: QWidget):
        super().__init__(parent)
        self.setIcon(QMessageBox.Icon.Information)
        self.setWindowTitle("RAPID")
        self.setText(text)
        self.open_button = self.addButton(open_text, QMessageBox.ButtonRole.AcceptRole)
        self.later_button = self.addButton("Not now", QMessageBox.ButtonRole.RejectRole)
        self.setDefaultButton(self.open_button)
        self.setEscapeButton(self.later_button)
        self.setWindowModality(Qt.WindowModality.NonModal)


def _italic_names(text: str) -> str:
    """``text`` as rich text, with the format of the filenames and the columns
    a label table needs in italic."""
    names = "|".join((re.escape(FILENAME_FORMAT), *REQUIRED_COLUMNS))
    parts = re.split(rf"(?<!\w)({names})(?!\w)", text)
    # Every second part is a name
    return "".join(
        f"<i>{html.escape(part)}</i>" if i % 2 else html.escape(part)
        for i, part in enumerate(parts)
    )


class LabelsEditor(QWidget):
    """The box of a labels field, in two halves: the IDs come from the
    filenames or from a label table, each with a sentence on when to choose it.
    The path of the table is shown while the table is chosen."""

    def __init__(self, field: Field):
        super().__init__()
        self.filenames_button = QRadioButton("From the filenames")
        self.table_button = QRadioButton("From a label table")
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText(field.example)
        self.path_edit.setClearButtonEnabled(True)
        self.browse_button = QPushButton("Browse…")
        self.path_box = QWidget()
        path = QHBoxLayout(self.path_box)
        path.setContentsMargins(0, 2, 0, 0)
        path.setSpacing(8)
        path.addWidget(self.path_edit, 1)
        path.addWidget(self.browse_button)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(20)
        for button, text in (
            (self.filenames_button, field.filenames_text),
            (self.table_button, field.table_text),
        ):
            description = _label(_italic_names(text), "muted")
            description.setTextFormat(Qt.TextFormat.RichText)
            description.setWordWrap(True)
            half = QVBoxLayout()
            half.setSpacing(2)
            half.addWidget(button)
            half.addWidget(description)
            if button is self.table_button:
                half.addWidget(self.path_box)
            half.addStretch(1)
            layout.addLayout(half, 1)
        self.table_button.toggled.connect(self.path_box.setVisible)
        self.set_value(None)

    def value(self) -> str | None:
        return self.path_edit.text() if self.table_button.isChecked() else None

    def set_value(self, value) -> None:
        """An empty value is the filenames."""
        if value:
            self.path_edit.setText(str(value))
        self.table_button.setChecked(bool(value))
        self.filenames_button.setChecked(not value)
        self.path_box.setVisible(bool(value))


class FieldRow(QWidget):
    """One field of the form: its name, its box and, for a path, a Browse
    button (for a folder or an image: one button for each). The tooltip is on
    all of them."""

    def __init__(self, field: Field, value):
        super().__init__()
        self.field = field
        self.browse_button: QPushButton | None = None
        self.image_button: QPushButton | None = None
        name = field.label + (" *" if field.required else "")
        self.label = _label(name, "fieldName")
        self.label.setFixedWidth(LABEL_WIDTH)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(self.label)

        if field.kind == KIND_INT:
            self.editor = QSpinBox()
            self.editor.setRange(field.minimum, field.maximum)
            self.editor.setFixedWidth(130)
        elif field.kind == KIND_FLOAT:
            self.editor = QDoubleSpinBox()
            self.editor.setRange(field.minimum, field.maximum)
            self.editor.setDecimals(2)
            self.editor.setSingleStep(0.05)
            self.editor.setFixedWidth(130)
        elif field.kind == KIND_BOOL:
            self.editor = QCheckBox()
        elif field.kind == KIND_CHOICE:
            self.editor = QComboBox()
            self.editor.addItems(field.choices)
            self.editor.setFixedWidth(130)
        elif field.kind == KIND_LABELS:
            self.editor = LabelsEditor(field)
        else:  # a path
            self.editor = QLineEdit()
            self.editor.setPlaceholderText(field.example)
            self.editor.setClearButtonEnabled(True)
        wide = isinstance(self.editor, (QLineEdit, LabelsEditor))
        layout.addWidget(self.editor, 1 if wide else 0)
        if field.kind == KIND_LABELS:
            self.browse_button = self.editor.browse_button
            self.browse_button.setToolTip(f"Choose the {field.kind}")
            self.label.setContentsMargins(0, 6, 0, 0)
            layout.setAlignment(self.label, Qt.AlignmentFlag.AlignTop)
        elif field.kind in PATH_KINDS:
            # A file dialog of the system chooses folders or files, not both
            either = field.kind == KIND_FOLDER_OR_IMAGE
            self.browse_button = QPushButton("Folder…" if either else "Browse…")
            self.browse_button.setToolTip(
                f"Choose the {KIND_FOLDER if either else field.kind}"
            )
            layout.addWidget(self.browse_button)
            if either:
                self.image_button = QPushButton("Image…")
                self.image_button.setToolTip("Choose a single image")
                layout.addWidget(self.image_button)
        elif not isinstance(self.editor, QLineEdit):
            layout.addStretch(1)
        for widget in (self, self.label, self.editor):
            widget.setToolTip(field.tooltip)
        self.set_value(value)

    def value(self):
        if isinstance(self.editor, (QSpinBox, QDoubleSpinBox)):
            return self.editor.value()
        if isinstance(self.editor, QCheckBox):
            return self.editor.isChecked()
        if isinstance(self.editor, QComboBox):
            return self.editor.currentText()
        if isinstance(self.editor, LabelsEditor):
            return self.editor.value()
        return self.editor.text()

    def set_value(self, value) -> None:
        if isinstance(self.editor, QSpinBox):
            self.editor.setValue(int(value))
        elif isinstance(self.editor, QDoubleSpinBox):
            self.editor.setValue(float(value))
        elif isinstance(self.editor, QCheckBox):
            self.editor.setChecked(bool(value))
        elif isinstance(self.editor, QComboBox):
            self.editor.setCurrentText(str(value))
        elif isinstance(self.editor, LabelsEditor):
            self.editor.set_value(value)
        else:
            self.editor.setText("" if value is None else str(value))


class StartWindow(QMainWindow):
    """The start screen: choose what to do, fill in its fields, start."""

    def __init__(
        self,
        values: dict | None = None,
        command=run_form.run_command,
        ftf_command=run_form.ftf_command,
        rename_command=run_form.rename_command,
    ):
        """
        Args:
        - values: {key: value} the fields start with; the others start with
          the values of the last start, or else run_form.default_values()
        - command, ftf_command: config path -> the command of a RAPID or a
          FalseTagFinder run, as a list (the tests give a stand-in)
        - rename_command: (image folder, spreadsheet) -> the command of the
          renaming
        """
        super().__init__()
        self.setWindowTitle("RAPID")
        self.command = command
        self.ftf_command = ftf_command
        self.rename_command = rename_command
        self.mode = MODE_IDENTIFY
        # The run folder of the last run that finished here
        self.run_dir: Path | None = None
        # Where the copies of the last renaming that finished here went
        self.renamed_dir: Path | None = None
        # The window that offers the result of the last run, while it is open
        self.finished_box: FinishedBox | None = None
        self.process: QProcess | None = None
        self.log = ProcessLog()
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._config: dict = {}
        self._runs_before: set[str] = set()
        self._config_file: str | None = None
        self._cancelled = False
        self._last_folder = ""

        # Top: the cards, in rows by what they are for; they have the same width
        # in every row, and are lower under the first one
        self.mode_buttons: dict[str, ModeButton] = {}
        self.group_labels: dict[str, QLabel] = {}
        self._mode_group = QButtonGroup(self)
        modes = QGridLayout()
        modes.setHorizontalSpacing(12)
        modes.setVerticalSpacing(10)
        modes.setColumnMinimumWidth(0, GROUP_WIDTH)
        for column in range(1, MODES_PER_ROW + 1):
            modes.setColumnStretch(column, 1)
        for row, (group, group_title, group_modes) in enumerate(MODE_GROUPS):
            label = _label(group_title, "groupTitle")
            label.setProperty("group", group)
            label.setWordWrap(True)
            self.group_labels[group] = label
            modes.addWidget(label, row, 0)
            small = group != GROUP_IDENTIFY
            for column, mode in enumerate(group_modes, start=1):
                button = ModeButton(mode, group, small)
                button.clicked.connect(partial(self.choose_mode, mode))
                self._mode_group.addButton(button)
                self.mode_buttons[mode] = button
                modes.addWidget(button, row, column)

        # Middle: the form of the chosen card
        values_given = dict(values or {})
        values = {**run_form.default_values(), **values_given}
        self.rows: dict[str, FieldRow] = {}
        for field in (
            *run_form.RUN_FIELDS,
            *run_form.REVIEW_FIELDS,
            *run_form.CROP_FIELDS,
            *run_form.RENAME_FIELDS,
        ):
            row = FieldRow(field, values[field.key])
            if row.browse_button is not None:
                row.browse_button.clicked.connect(partial(self.browse, field.key))
            if row.image_button is not None:
                row.image_button.clicked.connect(partial(self.browse_image, field.key))
            if field.advanced and field.kind in PATH_KINDS:
                row.editor.textChanged.connect(self._show_advanced_title)
            self.rows[field.key] = row

        self.advanced_button = QPushButton()
        self.advanced_button.setObjectName("link")
        self.advanced_button.setCheckable(True)
        self.advanced_button.setToolTip(
            "A saved database and the other settings of a run. The defaults "
            "are those of config/config_RAPID.yaml."
        )
        self.advanced_button.toggled.connect(self.set_advanced)
        self.advanced_box = QWidget()
        advanced = QVBoxLayout(self.advanced_box)
        advanced.setContentsMargins(0, 0, 0, 0)
        advanced.setSpacing(8)

        self.form_title = _label(name="cardTitle")
        self.required_note = _label("* required", "muted")

        self.form = _frame("card")
        form_layout = QVBoxLayout(self.form)
        form_layout.setContentsMargins(16, 12, 16, 14)
        form_layout.setSpacing(8)
        form_layout.addWidget(self.form_title)
        for key, row in self.rows.items():
            (advanced if row.field.advanced else form_layout).addWidget(self.rows[key])
        form_layout.addWidget(self.advanced_button, 0, Qt.AlignmentFlag.AlignLeft)
        form_layout.addWidget(self.advanced_box)
        form_layout.addWidget(self.required_note)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 8, 0)
        content_layout.addWidget(self.form)
        content_layout.addStretch(1)
        self.form_area = QScrollArea()
        self.form_area.setWidgetResizable(True)
        self.form_area.setFrameShape(QFrame.Shape.NoFrame)
        self.form_area.setWidget(content)

        # Under it: the output of a run
        self.log_view = QPlainTextEdit()
        self.log_view.setObjectName("log")
        self.log_view.setReadOnly(True)
        self.log_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.log_view.setFont(
            QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        )
        self.log_view.setMinimumHeight(220)

        # Bottom: what happens, and the buttons
        self.status_label = _label(name="muted")
        self.status_label.setWordWrap(True)
        self.status_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.review_button = QPushButton("Open review")
        self.review_button.setToolTip("Open the result of what just finished")
        self.review_button.clicked.connect(self.review_last_run)
        self.cancel_button = QPushButton("Cancel run")
        self.cancel_button.setObjectName("remove")
        self.cancel_button.setToolTip(
            "Stop the run. What it wrote so far stays in its run folder."
        )
        self.cancel_button.clicked.connect(self.cancel)
        self.start_button = QPushButton()
        self.start_button.setObjectName("accept")
        self.start_button.setMinimumWidth(140)
        self.start_button.clicked.connect(self.start)
        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        bottom.addWidget(self.status_label, 1)
        bottom.addWidget(self.review_button)
        bottom.addWidget(self.cancel_button)
        bottom.addWidget(self.start_button)

        central = QWidget()
        central.setObjectName("central")
        layout = QVBoxLayout(central)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(12)
        layout.addLayout(modes)
        layout.addWidget(self.form_area, 1)
        layout.addWidget(self.log_view, 1)
        layout.addLayout(bottom)
        self.setCentralWidget(central)
        self.setStyleSheet(style.START_STYLESHEET)
        self.resize(940, 780)

        self.set_advanced(False)
        self.log_view.hide()
        self.review_button.hide()
        self._restore(given=set(values_given))
        self._show_mode()

    # ------------------------------------------------------------------
    # What the screen remembers
    # ------------------------------------------------------------------

    def _restore(self, given: set[str]) -> None:
        """The values of the last start, except those given to the screen.
        A value that does not fit its field keeps the default."""
        remembered = settings.read(settings.START_VALUES, {})
        if isinstance(remembered, dict):
            for key, value in remembered.items():
                if key in self.rows and key not in given:
                    try:
                        self.set_value(key, value)
                    except (TypeError, ValueError):
                        pass
        folder = settings.read(settings.START_LAST_FOLDER, "")
        if isinstance(folder, str):
            self._last_folder = folder
        mode = settings.read(settings.START_MODE)
        if mode in self.mode_buttons:
            self.mode = mode

    def remember(self) -> None:
        """Keep the mode and the values of the screen for the next start."""
        settings.write(settings.START_VALUES, self.values())
        settings.write(settings.START_LAST_FOLDER, self._last_folder)
        settings.write(settings.START_MODE, self.mode)

    # ------------------------------------------------------------------
    # The form
    # ------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self.process is not None

    def choose_mode(self, mode: str) -> None:
        """Show the fields of one of the modes."""
        if mode not in self.mode_buttons:
            raise ValueError(f"Unknown mode {mode!r}")
        if mode == self.mode:
            return
        self.mode = mode
        # What the last run left on the screen belongs to the last choice
        self._close_finished_box()
        self.review_button.hide()
        self.status_label.setText("")
        self._show_mode()

    def _show_mode(self) -> None:
        """Show what belongs to the chosen mode and to a run in progress."""
        mode, running = self.mode, self.running
        shown = {field.key for field in run_form.fields_of(mode)}
        for key, row in self.rows.items():
            row.setVisible(key in shown)
        self.form_title.setText(MODE_TITLES[mode])
        self.advanced_button.setVisible(mode in RUN_MODES)
        self.advanced_box.setVisible(
            mode in RUN_MODES and self.advanced_button.isChecked()
        )
        self._show_advanced_title()
        self.start_button.setText(MODE_ACTIONS[mode])
        self.start_button.setEnabled(not running)
        self.form.setEnabled(not running)
        self.mode_buttons[mode].setChecked(True)
        for button in self.mode_buttons.values():
            button.setEnabled(not running)
        self.cancel_button.setVisible(running)

    def set_advanced(self, shown: bool) -> None:
        """Open or close the group of the other settings of a run."""
        self.advanced_button.setChecked(shown)
        self._show_advanced_title()
        self.advanced_box.setVisible(shown and self.mode in RUN_MODES)

    def _show_advanced_title(self) -> None:
        """The title of the group names the paths given in it: a saved database
        of an earlier run is not used unseen while it is closed."""
        given = [
            field.label
            for field in run_form.fields_of(self.mode)
            if field.advanced
            and field.kind in PATH_KINDS
            and str(self.value(field.key)).strip()
        ]
        self.advanced_button.setText(
            ("▾" if self.advanced_button.isChecked() else "▸")
            + "  Advanced settings"
            + (f"  (in use: {', '.join(given)})" if given else "")
        )

    def value(self, key: str):
        return self.rows[key].value()

    def set_value(self, key: str, value) -> None:
        self.rows[key].set_value(value)

    def values(self) -> dict:
        """{key: value} of every field, shown or not."""
        return {key: row.value() for key, row in self.rows.items()}

    def browse(self, key: str) -> None:
        """Fill a path field from a dialog."""
        field = self.rows[key].field
        current = str(self.value(key) or "").strip()
        start = current if os.path.exists(current) else self._last_folder
        if field.kind in (KIND_FILE, KIND_LABELS):
            path = self.ask_file(field.label, start, field.file_types)
        else:
            path = self.ask_folder(field.label, start)
        self._set_path(key, path)

    def browse_image(self, key: str) -> None:
        """Fill the field of a folder or an image with an image from a dialog."""
        current = str(self.value(key)).strip()
        start = current if os.path.exists(current) else self._last_folder
        path = self.ask_file(self.rows[key].field.label, start, IMAGE_FILE_TYPES)
        self._set_path(key, path)

    def _set_path(self, key: str, path: str | None) -> None:
        """The answer of a dialog; None if it was cancelled."""
        if path:
            self.set_value(key, path)
            # The next dialog opens where this one ended: the folders of a
            # project are usually next to each other
            self._last_folder = os.path.dirname(path)

    # ------------------------------------------------------------------
    # Start
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Do what the chosen mode says, if the form has no problem."""
        if self.running:
            return
        self.remember()
        self._close_finished_box()
        if self.mode == MODE_CROP:
            try:
                folder = run_form.crop_tool_folder(self.values())
            except FormError as error:
                self.show_warning(str(error))
                return
            self.open_crop(folder)
            return
        if self.mode == MODE_RENAME:
            try:
                images, spreadsheet = run_form.rename_paths(self.values())
            except FormError as error:
                self.show_warning(str(error))
                return
            self._start_rename(images, spreadsheet)
            return
        try:
            if self.mode == MODE_REVIEW:
                settings = run_form.review_settings(self.values())
            elif self.mode == MODE_FTF:
                config = run_form.build_config(self.values(), run_form.FTF_FIELDS)
            else:
                config = run_form.build_config(self.values())
        except FormError as error:
            self.show_warning(str(error))
            return
        if self.mode == MODE_REVIEW:
            review = partial(
                self.open_review,
                query_folder=settings[QUERY_FOLDER],
                db_folder=settings[DB_FOLDER],
            )
            if self._program_of(settings[RUN_DIR]) == FTF_PROGRAM:
                self.open_overview(settings[RUN_DIR], review)
            else:
                review(settings[RUN_DIR])
        else:
            self._start_run(config)

    @property
    def program(self) -> str:
        """The program the chosen mode runs."""
        if self.mode == MODE_RENAME:
            return "Rename"
        return FTF_PROGRAM if self.mode == MODE_FTF else "RAPID"

    @staticmethod
    def _program_of(run_dir) -> str | None:
        """The program that wrote a run folder, from its run.json."""
        try:
            facts = json.loads((Path(run_dir) / RUN_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return facts.get("program")

    def _start_run(self, config: dict) -> None:
        self._config = config
        self._program = self.program
        self._runs_before = run_form.existing_runs(config, self._program)
        self._cancelled = False
        self.run_dir = None
        # The run reads its config from a file, as from the command line
        handle, self._config_file = tempfile.mkstemp(
            prefix="rapid_gui_", suffix=".yaml"
        )
        os.close(handle)
        run_form.write_config(config, self._config_file)
        make_command = self.ftf_command if self.mode == MODE_FTF else self.command
        self._start_process(make_command(self._config_file))

    def _start_rename(self, images, spreadsheet) -> None:
        self._program = self.program
        self._cancelled = False
        self.renamed_dir = None
        self._rename_out = out_dir_of(images)
        self._start_process(self.rename_command(images, spreadsheet))

    def _start_process(self, command) -> None:
        """Start ``command`` (a list) and show its output as it comes."""
        command = [str(part) for part in command]
        self.log = ProcessLog()
        self._decoder.reset()
        self.log_view.setPlainText("")
        self.log_view.show()
        self.review_button.hide()
        self.status_label.setText(f"{self._program} is running…")

        process = QProcess(self)
        # One stream, in the order of a terminal: the progress bars and the
        # log go to the error output, print() to the standard output
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONIOENCODING", "utf-8")
        process.setProcessEnvironment(environment)
        process.readyReadStandardOutput.connect(self._read_output)
        process.finished.connect(self._run_finished)
        process.errorOccurred.connect(self._run_error)
        self.process = process
        self._show_mode()
        process.start(command[0], command[1:])

    def _read_output(self) -> None:
        if self.process is None:
            return
        data = bytes(self.process.readAllStandardOutput().data())
        if not data:
            return
        self.log.feed(self._decoder.decode(data))
        self._show_log(self.log.text)

    def _show_log(self, text: str) -> None:
        self.log_view.setPlainText(text)
        bar = self.log_view.verticalScrollBar()
        bar.setValue(bar.maximum())

    def cancel(self) -> None:
        """Stop the run in progress."""
        if self.process is not None:
            self._cancelled = True
            self.process.kill()

    def _run_error(self, error) -> None:
        """A run that could not start never finishes: end it here."""
        if error == QProcess.ProcessError.FailedToStart and self.process is not None:
            message = self.process.errorString()
            self._end_process()
            self.status_label.setText("The run could not be started.")
            self.show_warning(f"The run could not be started: {message}")

    def _end_process(self) -> None:
        """Forget the process and its config file; the form is free again."""
        process, self.process = self.process, None
        if process is not None:
            process.deleteLater()
        if self._config_file is not None:
            try:
                os.remove(self._config_file)
            except OSError:
                pass
            self._config_file = None
        self._show_mode()

    def _run_finished(self, exit_code: int, exit_status) -> None:
        if self.process is None:
            return
        self._read_output()
        mode = self.mode
        self._end_process()
        if self._cancelled:
            self.status_label.setText("The run was cancelled.")
            return
        if exit_status != QProcess.ExitStatus.NormalExit or exit_code != 0:
            self.status_label.setText("The run failed; its output is above.")
            self.show_warning(
                "The run failed. The end of its output:\n\n"
                + self.log.tail(FAILED_LINES)
            )
            return
        if mode == MODE_RENAME:
            self._rename_finished()
            return
        self.run_dir = run_form.new_run_dir(
            self._config, self._runs_before, self._program
        )
        if self.run_dir is None:
            self.status_label.setText("The run ended without a run folder.")
            self.show_warning(
                "The run ended, but no new run folder with a run.json was "
                f"found in {run_form.runs_dir(self._config, self._program)}."
            )
            return
        self.status_label.setText(f"Run finished: {self.run_dir}")
        self._show_summary()
        if mode == MODE_FTF:
            text, button = "The check of the database labels has", "Open overview"
        else:
            text, button = "The run has", "Open review"
        self.review_button.setText(button)
        self.review_button.show()
        text = f"{text} finished."
        note = self._search_note()
        if note:
            text += f"\n\n{note}"
        self._show_finished_box(text, button)

    def _search_note(self) -> str | None:
        """The note of a finished run for which annoy could not be loaded."""
        try:
            facts = json.loads((self.run_dir / RUN_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        search = facts.get("search")
        return search_note(search) if search else None

    def _show_finished_box(self, text: str, open_text: str) -> None:
        """Offer the result of the run in a small window, over the form and
        not over the output."""
        box = self.finished_box = FinishedBox(text, open_text, self)
        box.open_button.clicked.connect(self.review_last_run)
        box.finished.connect(self._close_finished_box)
        box.adjustSize()
        area = self.form_area
        center = area.mapToGlobal(area.rect().center())
        box.move(center - box.rect().center())
        box.show()

    def _close_finished_box(self) -> None:
        box, self.finished_box = self.finished_box, None
        if box is not None:
            box.close()
            box.deleteLater()

    def _rename_finished(self) -> None:
        """Say where the copies went, and offer to open the folder."""
        self.renamed_dir = self._rename_out
        self.status_label.setText(f"The renamed copies are in {self.renamed_dir}")
        self.review_button.setText("Open folder")
        self.review_button.show()

    def _show_summary(self) -> None:
        """Put the summary of the finished run under its output."""
        try:
            summary = (self.run_dir / SUMMARY_FILE).read_text(encoding="utf-8")
        except OSError:
            return
        self._show_log(f"{self.log.text}\n\n{'=' * 60}\n{summary.rstrip()}")

    # ------------------------------------------------------------------
    # The review
    # ------------------------------------------------------------------

    def review_last_run(self) -> None:
        """Open the result of what finished here: the review of a RAPID run, the
        overview of a FalseTagFinder run, the folder of the renamed copies."""
        self._close_finished_box()
        if self.mode == MODE_RENAME:
            if self.renamed_dir is not None:
                self.open_folder(self.renamed_dir)
        elif self.run_dir is None:
            return
        elif self.mode == MODE_FTF:
            self.open_overview(self.run_dir)
        else:
            self.open_review(self.run_dir)

    def open_review(
        self, run_dir, query_folder=None, db_folder=None
    ) -> ReviewWindow | None:
        """Open the review screen on a finished run folder; None, with a
        warning, if the folder cannot be loaded."""
        try:
            run = load_run(run_dir, query_folder, db_folder)
            session = ReviewSession(run)
        except (OSError, ValueError, KeyError) as error:
            self.show_warning(f"Cannot open the run folder {run_dir}: {error}")
            return None
        return self.open_page(ReviewWindow(session))

    def open_overview(self, run_dir, review=None) -> OverviewWindow:
        """Open the overview of a FalseTagFinder run folder; its button opens
        the review with ``review`` (default: ``open_review``)."""
        return self.open_page(OverviewWindow(run_dir, review or self.open_review))

    # ------------------------------------------------------------------
    # The crop tool
    # ------------------------------------------------------------------

    def open_crop(self, folder) -> CropWindow | None:
        """Open the crop tool on an image folder; None, with a warning, if
        the folder cannot be read."""
        try:
            crops = CropFolder(folder)
        except OSError as error:
            self.show_warning(f"Cannot open the folder {folder}: {error}")
            return None
        return self.open_page(CropWindow(crops))

    def open_page(self, page):
        """Show ``page`` on top of the start screen."""
        return main_window_of(self).open_page(page)

    # ------------------------------------------------------------------
    # Dialogs (the tests replace them)
    # ------------------------------------------------------------------

    def ask_folder(self, title: str, start: str) -> str | None:
        return QFileDialog.getExistingDirectory(self, title, start) or None

    def ask_file(self, title: str, start: str, file_types: str) -> str | None:
        path, _ = QFileDialog.getOpenFileName(
            self, title, start, f"{file_types};;All files (*)"
        )
        return path or None

    def open_folder(self, folder) -> None:
        """Show a folder in the file manager of the system."""
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def show_warning(self, message: str) -> None:
        QMessageBox.warning(self, "RAPID", message)

    def closeEvent(self, event) -> None:
        """A run in progress is stopped with the window: it has nowhere to
        show its end. The values of the screen are kept for the next start."""
        self.remember()
        self._close_finished_box()
        if self.process is not None:
            self._cancelled = True
            self.process.kill()
            self.process.waitForFinished(3000)
        super().closeEvent(event)
