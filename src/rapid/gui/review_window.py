"""
review_window.py - the review screen.

It shows one query of a finished run folder at a time: the query and one
database image side by side on the left (the match view), and one card per
candidate on the right with its database images as small images. A line
above the two images names the prediction and its confidence; the caption of
each image names it ("Query" with the query's current ID, the compared
candidate with the image's place and filename). There is no top bar: the
query's filename, place and decision are under it on the query line. A
click on a small image compares it with the query.
Everything the screen shows and changes is in the ReviewSession
(rapid.review.session); the window draws the session and passes the clicks
and keys on.

When the query has a current ID (its label in the run folder, if the review
trusts it), the line above the images says where it is
among the candidates, with the predicted ID green if it is the current ID and
red if not, and the compared candidate's caption has a ✔ or a ✘. Its card is
marked "QUERY'S CURRENT ID"; if it is not among the shown candidates, it has
an extra card after them. The statistics above the
query line give the top 1 and top N of the queue (N: the shown candidates).

Keys:
- Up / Down: previous / next candidate (a removed one is skipped)
- Left / Right: another database image of the selected candidate
- E: show / hide the unmatched database images of the selected candidate
- Esc: back to the image with the most votes of the best candidate on the
  screen
- Q held + Up / Down: previous / next query     Tab: next query without a
  decision
- K: keypoints on / off     M: matches (lines, by distance) on / off
- C / P / O: colour / preprocessed / original images
- [ / ]: fewer / more matches shown (M)
- Enter: accept the selected candidate (the one compared with the query);
  while a number box is being typed in, Enter only ends the typing
- Delete: remove the selected candidate     R: restore the removed ones
- N: new individual     U: unsure
- FalseTagFinder run: L label correct, G merge the current ID with
  the selected candidate, X remove the image from the database
The line on the left has the queries of the queue (query_line.py): the open
one in the middle, its neighbours smaller, the others as dots, all in the
colour of their review status. A click or the mouse wheel there moves to
another query. Above it, the number of queries and a ring of their statuses.

- F1: the help (also shown while the pointer is on the "?" at the right of the
  bottom bar)
- Ctrl+Z: undo the last change: a decision (its query opens again), a
  removal or restore, or a setting (switches, images, M, candidates, filter)

"Remove ID" of a candidate marks it removed for the open query ("not this
one"; written to rejected.csv, so it stays removed): its card stays, faded and
marked REMOVED, and Up / Down skip it. "Restore" brings the removed ones back.
"Search again" (a RAPID run) searches the queries with removed
candidates and no ID again, each without its removed IDs, and opens the new
run folder in place of this review (a page of the window,
rapid.gui.main_window). In a FalseTagFinder review the removed IDs go to the
next round instead ("Apply corrections and run again" on the overview).

A FalseTagFinder run has the database images whose prediction is not
their label as queries. "Use this ID" relabels the image to the candidate (or
keeps the label, on the card of the current ID); the bottom bar adds "Label
correct", "Merge IDs" and "Remove image".

After an action the next query without a decision is opened.

The "Images" box shows the pair in colour (the default), as the preprocessed
images RAPID found the keypoints on, or as the image files themselves. The
query and the database image each zoom with the mouse wheel, move by dragging
and fit again with a double click, apart from each other; another query opens
fitting.

The images, the keypoints and matches switches and M are kept for the next
review when the review closes (rapid.gui.settings).
"""

from __future__ import annotations

import html
import math
from functools import partial
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtGui import QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from rapid.gui import settings, style
from rapid.gui.candidate_card import (
    THUMB_GAP,
    THUMB_SIZE,
    THUMBS_PER_ROW,
    CandidateCard,
    candidate_rank,
    candidate_title,
)
from rapid.gui.distance_violin import DistanceViolin
from rapid.gui.flow_layout import FlowLayout
from rapid.gui.help_overlay import HelpIcon, HelpOverlay
from rapid.gui.main_window import main_window_of
from rapid.gui.match_canvas import IMAGE, QUERY, MatchCanvas, to_pixmap
from rapid.gui.process_dialog import ProcessDialog
from rapid.gui.query_line import THUMB_SIZES, QueryLine, QueryStats
from rapid.gui.toggle_switch import ToggleSwitch
from rapid.modules import run_form
from rapid.modules.img_processing import UnreadableImageError
from rapid.modules.labels import UNKNOWN
from rapid.review.decisions import (
    ACTION_ACCEPT,
    ACTION_KEEP,
    ACTION_MERGE,
    ACTION_NEW,
    ACTION_REMOVE,
    Decision,
    export_labels,
    search_again_exclusions,
)
from rapid.review.records import ReviewRecord, load_run
from rapid.review.session import (
    CURRENT_CANDIDATE,
    CURRENT_CORRECT,
    CURRENT_NOT_IN_DATABASE,
    IMAGE_COLOUR,
    IMAGE_ORIGINAL,
    IMAGE_PREPROCESSED,
    CurrentId,
    ReviewSession,
)

# Of the candidate cards, px: a row of small images, the margins of a card
# and the scroll bar
PANEL_WIDTH = THUMBS_PER_ROW * (THUMB_SIZE.width() + THUMB_GAP) + 44
DEFAULT_THRESHOLD = 0.5  # in the filter box, until the reviewer sets it
M_KEY_STEP = 10  # [ and ] move M to the next multiple of it
STATS_WIDTH = 170  # of the column of the queries, px
HELP_TOP = 20  # px from the top of the window to the help panel
# The choices of the "Images" box: (text, image mode, tooltip)
IMAGE_CHOICES = (
    ("Colour", IMAGE_COLOUR, "The images in colour, enlarged from 224 px wide"),
    (
        "Preprocessed",
        IMAGE_PREPROCESSED,
        "The images RAPID found the keypoints on: grey, normalized, 224 px wide",
    ),
    (
        "Original",
        IMAGE_ORIGINAL,
        "The image files as they are, brought to the same height",
    ),
)


def decision_text(decision: Decision | None, ftf: bool = False) -> str:
    """A decision as the screen shows it; ``ftf``: of a FalseTagFinder run.
    An accepted ID says whether it was the run's prediction, as the
    statistics count it ("accepted" or "other candidate")."""
    if decision is None:
        return "not reviewed"
    if decision.action == ACTION_ACCEPT:
        if ftf:
            return f"relabelled to {decision.chosen_id}"
        if decision.chosen_id == decision.predicted_id:
            return f"accepted {decision.chosen_id} (the prediction)"
        return (
            f"accepted {decision.chosen_id} (not the prediction "
            f"{decision.predicted_id})"
        )
    if decision.action == ACTION_NEW:
        return f"new individual {decision.chosen_id}"
    if decision.action == ACTION_KEEP:
        if ftf:
            return f"label {decision.chosen_id} correct"
        return f"label {decision.chosen_id} kept (not retrieved)"
    if decision.action == ACTION_MERGE:
        return f"merged with {decision.chosen_id}"
    if decision.action == ACTION_REMOVE:
        return "removed from the database"
    return "unsure"


def decision_line_text(decision: Decision | None, ftf: bool = False) -> str:
    """A decision in the narrow column of the query line: an accepted ID in
    the words of the legend, "accepted" (the prediction) or "other
    candidate"; the rest as ``decision_text``."""
    if decision is not None and decision.action == ACTION_ACCEPT and not ftf:
        if decision.chosen_id == decision.predicted_id:
            return f"accepted {decision.chosen_id}"
        return f"other candidate {decision.chosen_id}"
    return decision_text(decision, ftf)


def confidence_text(confidence: float) -> str:
    return "none" if math.isnan(confidence) else f"{confidence:.2f}"


def prediction_text(record: ReviewRecord) -> str:
    """The prediction of a query with its confidence, for the line above the
    images."""
    confidence = (
        "no confidence"
        if math.isnan(record.confidence)
        else f"{record.confidence:.0%} confidence"
    )
    return f"Prediction: {record.predicted_id}  ·  {confidence}"


def current_id_verdict(check: CurrentId) -> str:
    """Where the query's current ID is among its candidates."""
    if check.result == CURRENT_CORRECT:
        return f"current ID {check.id} is the prediction ✔"
    if check.result == CURRENT_CANDIDATE:
        return f"current ID {check.id} is the {candidate_rank(check.rank).lower()}"
    if check.result == CURRENT_NOT_IN_DATABASE:
        return f"current ID {check.id} is not in the database"
    return f"current ID {check.id} was not retrieved"


def info_text(record: ReviewRecord, check: CurrentId | None) -> str:
    """The line above the images: the prediction, its confidence and, if the
    query has a current ID, where that is among the candidates."""
    text = prediction_text(record)
    if check is None:
        return text
    return f"{text}{INFO_SEPARATOR}{current_id_verdict(check)}"


def prediction_color(check: CurrentId | None) -> str:
    """The colour of the predicted ID above the images: green if it is the
    query's current ID, red if not, the prediction's yellow without one."""
    if check is None:
        return style.PREDICTION
    return style.GOOD if check.result == CURRENT_CORRECT else style.REMOVE


INFO_SEPARATOR = "  ·  "  # between the parts of the line above the images


def info_html(record: ReviewRecord, check: CurrentId | None) -> str:
    """``info_text`` with the predicted ID in ``prediction_color``. Each
    part is kept on one line, so that on a narrow window the line wraps
    between the parts."""
    predicted = (
        f'<span style="color: {prediction_color(check)};">'
        f"{html.escape(record.predicted_id)}</span>"
    )
    parts = []
    for part in info_text(record, check).split(INFO_SEPARATOR):
        part = html.escape(part)
        if not parts:  # the prediction: its ID in colour
            rest = part.split(html.escape(record.predicted_id), 1)
            part = predicted.join(rest) if len(rest) == 2 else part
        parts.append(f'<span style="white-space: nowrap;">{part}</span>')
    return " · ".join(parts)


def candidate_mark(check: CurrentId | None, candidate_id: str) -> tuple[str, str]:
    """The mark after the compared candidate's ID above its image, with its
    colour: ✔ if it is the query's current ID, ✘ if not; none without one."""
    if check is None:
        return "", ""
    if check.id == candidate_id:
        return "✔", style.GOOD
    return "✘", style.REMOVE


def extra_rank_text(check: CurrentId | None) -> str:
    """The place shown on the extra card."""
    if check is not None and check.rank is not None:
        return f"{candidate_rank(check.rank)} · NOT SHOWN"
    return "NOT RETRIEVED"


def m_step(m: int, step: int, max_m: int) -> int:
    """M after ``[`` (``step`` -1) or ``]`` (``step`` 1): the next multiple
    of M_KEY_STEP down or up, kept between 1 and ``max_m``."""
    if step > 0:
        m = (m // M_KEY_STEP + 1) * M_KEY_STEP
    else:
        m = (m - 1) // M_KEY_STEP * M_KEY_STEP
    return min(max(m, 1), max(max_m, 1))


def _button(text: str, tooltip: str = "", name: str = "") -> QPushButton:
    """A button that never takes the keyboard focus, so that the keys of the
    review always reach the window."""
    button = QPushButton(text)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    button.setToolTip(tooltip)
    button.setObjectName(name)
    return button


def _label(text: str = "", name: str = "") -> QLabel:
    label = QLabel(text)
    label.setObjectName(name)
    return label


def _group(*widgets: QWidget) -> QWidget:
    """Widgets side by side that stay on one row of the bottom bar."""
    group = QWidget()
    layout = QHBoxLayout(group)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)
    for widget in widgets:
        layout.addWidget(widget)
    return group


def _frame(name: str) -> QFrame:
    frame = QFrame()
    frame.setObjectName(name)
    return frame


class ReviewWindow(QMainWindow):
    """The review screen of one run folder."""

    def __init__(self, session: ReviewSession):
        super().__init__()
        self.session = session
        # As the last review showed the pair; kept again on closing
        session.restore_view(settings.read(settings.REVIEW_VIEW, {}))
        kind = "FalseTagFinder review" if session.is_ftf else "RAPID review"
        self.setWindowTitle(f"{kind} – {session.run.run_dir}")
        self.cards: list[CandidateCard] = []
        # The dialog of a search again: kept, or it would close
        self.child_windows: list = []
        # The small images of the open query, by their path; None for an
        # image that could not be loaded. They are loaded one by one after
        # the match view is drawn, so a query opens without waiting for them.
        self._thumbs: dict[str, QPixmap | None] = {}
        self._thumbs_of: str | None = None  # the query they belong to
        self._thumbs_to_load: list[str] = []
        self._thumb_timer = QTimer(self)
        self._thumb_timer.setInterval(0)
        self._thumb_timer.timeout.connect(self._load_next_thumb)
        # The small images of the query line, by the query's image_id; None
        # for one that could not be loaded. Kept for the whole review.
        self._query_thumbs: dict[str, QPixmap | None] = {}
        self._query_thumbs_to_load: list[str] = []
        self._query_thumb_timer = QTimer(self)
        self._query_thumb_timer.setInterval(0)
        self._query_thumb_timer.timeout.connect(self._load_next_query_thumb)

        # Left: the query and the selected database image
        self.canvas = MatchCanvas()
        self.query_caption = self.canvas.query_caption
        self.image_caption = self.canvas.image_caption
        pair = _frame("card")
        # The colour bar of the lines, right of the pair. It keeps its place
        # when the lines are off, so the pair does not move.
        self.violin = DistanceViolin()
        self.violin.setVisible(session.run.has_matches)
        # Above the two images: the prediction, its confidence and, with a
        # current ID, where that is among the candidates
        self.info_label = _label(name="infoLine")
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.info_label.setTextFormat(Qt.TextFormat.RichText)
        # On a narrow window it wraps between its parts instead of being cut
        self.info_label.setWordWrap(True)
        self.info_label.setToolTip(
            "The run's prediction and its confidence; the current ID is the "
            "query's label in the run folder"
        )
        # FalseTagFinder: under it, when the prediction is out of date after a
        # decision on another image ("check next round")
        self.dependency_banner = _label(name="dependencyBanner")
        self.dependency_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.dependency_banner.setWordWrap(True)
        self.dependency_banner.hide()
        images = QHBoxLayout()
        images.addWidget(self.canvas, 1)
        images.addWidget(self.violin, 0, Qt.AlignmentFlag.AlignVCenter)
        pair_layout = QVBoxLayout(pair)
        pair_layout.setContentsMargins(12, 10, 12, 12)
        pair_layout.setSpacing(6)
        pair_layout.addWidget(self.info_label)
        pair_layout.addWidget(self.dependency_banner)
        pair_layout.addLayout(images, 1)

        # Right: the candidates
        self.nr_candidates_box = QSpinBox()
        self.nr_candidates_box.setToolTip("How many candidates of a query are shown")
        candidates_head = QHBoxLayout()
        candidates_head.setContentsMargins(2, 0, 12, 0)
        self.restore_button = _button(
            "Restore", "Put the removed candidates back on the screen (R)"
        )
        candidates_head.addWidget(_label("Candidates", "cardTitle"))
        candidates_head.addWidget(self.restore_button)
        candidates_head.addStretch(1)
        candidates_head.addWidget(_label("Show", "muted"))
        candidates_head.addWidget(self.nr_candidates_box)
        cards = QWidget()
        self._cards_layout = QVBoxLayout(cards)
        self._cards_layout.setContentsMargins(0, 0, 10, 0)
        self._cards_layout.setSpacing(8)
        self._cards_layout.addStretch(1)
        self.cards_area = QScrollArea()
        self.cards_area.setWidgetResizable(True)
        self.cards_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.cards_area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cards_area.setWidget(cards)
        side = QWidget()
        side.setFixedWidth(PANEL_WIDTH)
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.setSpacing(8)
        side_layout.addLayout(candidates_head)
        side_layout.addWidget(self.cards_area, 1)
        middle = QHBoxLayout()
        middle.setSpacing(10)
        middle.addWidget(pair, 1)
        middle.addWidget(side)

        # Bottom: the actions, the images, the switches, M and the filter
        self.new_button = _button("New individual  N", "Not in the database (N)")
        self.unsure_button = _button("Unsure  U", "No label for this query (U)")
        # A FalseTagFinder run only
        self.keep_button = _button(
            "Label correct  L",
            "The current label is right; the prediction is wrong. The image is "
            "not shown again in the next rounds while its prediction stays (L)",
        )
        self.merge_button = _button(
            "Merge IDs  G",
            "The current ID and the selected candidate are the same individual: "
            "every image of the current ID gets the candidate's ID (G)",
        )
        self.remove_image_button = _button(
            "Remove image  X",
            "Leave this image out of the database (e.g. a bad image or no animal) (X)",
        )
        # A RAPID run only
        self.search_button = _button(
            "Search again…",
            "Search the queries with removed candidates and no ID again, each "
            "without its removed IDs; the result opens as a new run",
        )
        ftf = session.is_ftf
        for button in (self.keep_button, self.merge_button, self.remove_image_button):
            button.setVisible(ftf)
        self.search_button.setVisible(not ftf)
        if ftf:
            self.new_button.setText("New ID  N")
            self.new_button.setToolTip(
                "The image shows an individual that is not in the database: "
                "give it a new ID (N)"
            )
        self.images_label = _label("Images", "muted")
        self.images_box = QComboBox()
        for k, (text, mode, tooltip) in enumerate(IMAGE_CHOICES):
            self.images_box.addItem(text, mode)
            self.images_box.setItemData(k, tooltip, Qt.ItemDataRole.ToolTipRole)
        self.images_box.setToolTip(
            "What the query and the database image are shown as: colour (C), "
            "preprocessed (P) or original (O)"
        )
        # A click opens it, but it never keeps the keys of the review
        self.images_box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.keypoints_switch = ToggleSwitch("Keypoints")
        self.keypoints_switch.setToolTip(
            "Mark the keypoints on the two images, in the colour of the "
            "candidate they match; grey: an individual not on the screen (K)"
        )
        self.matches_switch = ToggleSwitch("Matches")
        self.matches_switch.setToolTip(
            "Connect the matches of the two images by lines in the colour of "
            "their distance; the bar on the right is the scale (M)"
        )
        self.m_label = _label("Matches shown", "muted")
        self.m_label.setToolTip(
            "Only the M closest matches of the query are drawn ([ fewer, ] more)"
        )
        self.m_slider = QSlider(Qt.Orientation.Horizontal)
        self.m_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.m_slider.setFixedWidth(160)
        self.m_box = QSpinBox()
        self.filter_check = QCheckBox("Only confidence below")
        self.filter_box = QDoubleSpinBox()
        self.filter_box.setRange(0.0, 1.0)
        self.filter_box.setSingleStep(0.05)
        self.filter_box.setDecimals(2)
        self.filter_box.setEnabled(False)
        self.export_button = _button(
            "Export labels…", "Write the accepted and new labels as a label table"
        )
        for check in (self.keypoints_switch, self.matches_switch, self.filter_check):
            check.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for box in (self.m_box, self.filter_box, self.nr_candidates_box):
            # Typing a number takes the focus only until Enter: then the keys
            # of the review work again. The focus moves after the Enter is
            # handled, so that the Enter does not also accept a candidate.
            box.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
            box.setKeyboardTracking(False)
            box.setMinimumSize(64, 28)
            box.editingFinished.connect(
                lambda: QTimer.singleShot(0, self.canvas.setFocus)
            )
        # The bar wraps its groups into more rows on a narrow window; a group
        # is never split
        footer = _frame("bar")
        bottom = FlowLayout(footer, spacing=14)
        bottom.setContentsMargins(12, 8, 12, 8)
        # The help, at the right end
        self.help_icon = HelpIcon()
        self.bar_groups = [
            _group(
                self.keep_button,
                self.merge_button,
                self.new_button,
                self.remove_image_button,
                self.unsure_button,
                self.search_button,
            ),
            _group(self.images_label, self.images_box),
            _group(self.keypoints_switch, self.matches_switch),
            _group(self.m_label, self.m_slider, self.m_box),
            _group(self.filter_check, self.filter_box),
            _group(self.export_button, self.help_icon),
        ]
        for group in self.bar_groups:
            bottom.addWidget(group)

        # Left, the whole height: the queries of the queue
        self.query_line = QueryLine()
        self.query_line.thumb_for = self._query_thumb
        self.query_line.open_query.connect(self.open_query)
        self.query_line.step.connect(self._step_query)
        self.query_stats = QueryStats(statuses=session.statuses)
        queries = _frame("card")
        queries.setFixedWidth(STATS_WIDTH)
        self._queries_layout = QVBoxLayout(queries)
        self._queries_layout.setContentsMargins(10, 10, 10, 10)
        self._queries_layout.setSpacing(10)
        self._queries_layout.addWidget(self.query_stats)
        self._queries_layout.addWidget(
            self.query_line, 1, Qt.AlignmentFlag.AlignHCenter
        )

        central = QWidget()
        central.setObjectName("central")
        outer = QHBoxLayout(central)
        outer.setContentsMargins(12, 12, 12, 6)
        outer.setSpacing(10)
        outer.addWidget(queries)
        layout = QVBoxLayout()
        layout.setSpacing(8)
        layout.addLayout(middle, 1)
        layout.addWidget(footer)
        outer.addLayout(layout, 1)
        self.setCentralWidget(central)
        # Over everything, from the top, while the pointer is on the "?" or
        # after F1
        self.help_overlay = HelpOverlay(central)
        self._help_hovered = False
        self._help_pinned = False
        self.help_icon.hovered.connect(self._help_hover)
        self.totals_label = QLabel()
        self.statusBar().addPermanentWidget(self.totals_label)
        self.canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.canvas.setFocus()

        # The start values, before the signals are connected
        self.m_slider.setMinimum(1)
        self.m_box.setMinimum(1)
        self.nr_candidates_box.setRange(
            1, max(session.max_nr_candidates, session.nr_candidates)
        )
        self.nr_candidates_box.setValue(session.nr_candidates)
        self.matches_switch.setChecked(session.lines)
        self.keypoints_switch.setChecked(session.keypoints)
        self.images_box.setCurrentIndex(self.images_box.findData(session.image_mode))
        threshold = session.threshold
        self.filter_check.setChecked(threshold is not None)
        self.filter_box.setEnabled(threshold is not None)
        self.filter_box.setValue(DEFAULT_THRESHOLD if threshold is None else threshold)

        self.nr_candidates_box.valueChanged.connect(self.set_nr_candidates)
        self.restore_button.clicked.connect(self.restore)
        self.matches_switch.toggled.connect(self.set_lines)
        self.keypoints_switch.toggled.connect(self.set_keypoints)
        self.images_box.currentIndexChanged.connect(self._images_changed)
        self.m_slider.valueChanged.connect(self.set_m)
        self.m_box.valueChanged.connect(self.set_m)
        self.filter_check.toggled.connect(self._filter_changed)
        self.filter_box.valueChanged.connect(self._filter_changed)
        self.new_button.clicked.connect(self.new_individual)
        self.unsure_button.clicked.connect(self.unsure)
        self.keep_button.clicked.connect(self.keep)
        self.merge_button.clicked.connect(self.merge_selected)
        self.remove_image_button.clicked.connect(self.remove_image)
        self.search_button.clicked.connect(self.search_again)
        self.export_button.clicked.connect(self.export)

        self.shortcuts: dict[str, QShortcut] = {}
        self._shortcut("Up", partial(self.up_down, -1))
        self._shortcut("Down", partial(self.up_down, 1))
        self._shortcut("Left", partial(self.flip, -1))
        self._shortcut("Right", partial(self.flip, 1))
        self._shortcut("E", self.toggle_selected_unmatched)
        self._shortcut("Escape", self.first_image)
        self._shortcut("K", self.keypoints_switch.toggle)
        self._shortcut("M", self.matches_switch.toggle)
        self._shortcut("C", partial(self.set_image_mode, IMAGE_COLOUR))
        self._shortcut("P", partial(self.set_image_mode, IMAGE_PREPROCESSED))
        self._shortcut("O", partial(self.set_image_mode, IMAGE_ORIGINAL))
        self._shortcut("[", partial(self.step_m, -1))
        self._shortcut("]", partial(self.step_m, 1))
        self._shortcut("Delete", self.remove_selected)
        self._shortcut("R", self.restore)
        self._shortcut("N", self.new_individual)
        self._shortcut("U", self.unsure)
        self._shortcut("L", self.keep)
        self._shortcut("G", self.merge_selected)
        self._shortcut("X", self.remove_image)
        self._shortcut(QKeySequence.StandardKey.Undo, self.undo)
        self._shortcut("F1", self.toggle_help)
        # Q held turns Up and Down into the query keys; Enter and Tab are
        # not shortcuts, as they must reach a number box being typed in.
        # They are caught before any widget of the window gets them.
        self.q_held = False
        QApplication.instance().installEventFilter(self)

        self.resize(1640, 820)
        self.refresh()

    def _shortcut(self, key, action) -> None:
        """``key``: a key's name, or a QKeySequence.StandardKey."""
        shortcut = QShortcut(QKeySequence(key), self)
        shortcut.activated.connect(action)
        self.shortcuts[key if isinstance(key, str) else "Undo"] = shortcut

    def _typing_in_box(self) -> bool:
        """A number box of the window has the keyboard focus."""
        widget = QApplication.focusWidget()
        while widget is not None:
            if isinstance(widget, QAbstractSpinBox):
                return True
            widget = widget.parentWidget()
        return False

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Q held, Enter and Tab, for the keys that go to this window."""
        kind = event.type()
        if kind not in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            return False
        if not (
            watched is self or (watched.isWidgetType() and self.isAncestorOf(watched))
        ):
            return False  # another window, e.g. a dialog
        if not self.isVisible():
            return False  # not the page shown
        key = event.key()
        if key == Qt.Key.Key_Q:
            if not event.isAutoRepeat():
                self.q_held = kind == QEvent.Type.KeyPress
            return False
        if kind != QEvent.Type.KeyPress or self._typing_in_box():
            return False
        if event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier:
            return False
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.accept_selected()
            return True
        if key == Qt.Key.Key_Tab:
            self.next_undecided_query()
            return True
        return False

    def changeEvent(self, event) -> None:
        # A Q released in another window is never seen here
        if event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow():
            self.q_held = False
        super().changeEvent(event)

    def _help_hover(self, hovered: bool) -> None:
        self._help_hovered = hovered
        self._show_help()

    def toggle_help(self) -> None:
        """F1: show the help until F1 again."""
        self._help_pinned = not self._help_pinned
        self._show_help()

    def _show_help(self) -> None:
        show = self._help_hovered or self._help_pinned
        if show:
            self.help_overlay.place(HELP_TOP)
        self.help_overlay.setVisible(show)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.help_overlay.isVisible():
            self._show_help()

    def closeEvent(self, event) -> None:
        QApplication.instance().removeEventFilter(self)
        settings.write(settings.REVIEW_VIEW, self.session.view_settings())
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Drawing the session
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        """Show the open query of the session from scratch."""
        session = self.session
        record = session.record
        has_query = record is not None
        for widget in (
            self.new_button,
            self.unsure_button,
            self.keep_button,
            self.merge_button,
            self.remove_image_button,
        ):
            widget.setEnabled(has_query)
        self._show_search_again()

        # M: up to the number of matches of this query
        has_matches = session.max_m > 0
        for widget in (
            self.m_label,
            self.m_slider,
            self.m_box,
            self.matches_switch,
            self.keypoints_switch,
        ):
            widget.setEnabled(has_matches)
        for widget in (self.m_slider, self.m_box):
            widget.blockSignals(True)
            widget.setMaximum(max(1, session.max_m))
            widget.setValue(min(session.m, max(1, session.max_m)))
            widget.blockSignals(False)

        self.info_label.setVisible(has_query)
        if record is not None:
            check = session.current_id(record)
            self.info_label.setText(info_html(record, check))
            self.info_label.setAccessibleName(info_text(record, check))
        dependency = session.dependency(record)
        self.dependency_banner.setVisible(dependency is not None)
        if dependency is not None:
            self.dependency_banner.setText(
                f"⚠ Check next round: {dependency.text}. This prediction is out "
                "of date: the next round searches the image again with the "
                "corrected labels. It can still be decided now."
            )
        self._show_totals()
        self._show_queries()
        self._draw()

    def _show_totals(self) -> None:
        session = self.session
        parts = [f"{session.nr_decided} of {len(session.queue)} queries decided"]
        if session.nr_depending:
            parts.append(
                f"{session.nr_depending} to check in the next round: their "
                "prediction came from an image you changed"
            )
        if session.nr_confirmed:
            parts.append(
                f"{session.nr_confirmed} mismatches left out: their label was "
                "confirmed in an earlier round"
            )
        if session.not_reviewed:
            skipped = ", ".join(
                f"{count} {status}" for status, count in session.not_reviewed.items()
            )
            parts.append(f"not in the review: {skipped}")
        if not session.run.has_matches:
            parts.append("the run has no matches file")
        self.totals_label.setText("  ·  ".join(parts))

    def _show_queries(self) -> None:
        """The query line: the status of every query of the queue."""
        session = self.session
        statuses = [session.query_status(r) for r in session.queue]
        tooltips = []
        for r, status in zip(session.queue, statuses, strict=True):
            lines = [
                r.query_path,
                f"{status}  ·  confidence {confidence_text(r.confidence)}",
            ]
            # The decision in full, when it says more than the status
            decision = session.decisions.get(r.query_image)
            if decision is not None:
                text = decision_text(decision, session.is_ftf)
                if text != status:
                    lines.append(text)
            if session.is_ftf:
                lines.append(f"label {r.query_id}, predicted {r.predicted_id}")
                lines.append(f"pair {session.pair_text(r)}")
                dependency = session.dependency(r)
                if dependency is not None:
                    lines.append(f"check next round: {dependency.text}")
            tooltips.append("\n".join(lines))
        record = session.record
        name = detail = status = group = ""
        if record is not None:
            # The filename only: the folder is in the tooltip
            name = Path(record.query_path).name
            status = decision_line_text(session.decision, session.is_ftf)
            if session.dependency(record) is not None:
                status = "check next round"
            detail = f"{session.position + 1} of {len(session.queue)}"
            group = session.pair_text(record)
        self.query_line.set_queue(
            statuses,
            session.position,
            tooltips,
            name,
            detail,
            groups=session.groups() if session.is_ftf else None,
            open_group=group,
            open_decision=status,
        )
        self.query_stats.set_counts(session.status_counts())
        self.query_stats.set_accuracy(session.accuracy())

    def _query_thumb(self, index: int) -> QPixmap | None:
        """The small image of the query at ``index`` of the queue for the
        line. None if it is not loaded yet (it then waits to be loaded) or
        cannot be loaded."""
        record = self.session.queue[index]
        key = record.query_image
        if key not in self._query_thumbs and key not in self._query_thumbs_to_load:
            self._query_thumbs_to_load.append(key)
            self._query_thumb_timer.start()
        return self._query_thumbs.get(key)

    def _load_next_query_thumb(self) -> None:
        """Load one waiting small image of the line, if its query is still
        in the queue."""
        if not self._query_thumbs_to_load:
            self._query_thumb_timer.stop()
            return
        key = self._query_thumbs_to_load.pop(0)
        record = next((r for r in self.session.queue if r.query_image == key), None)
        if record is None:
            return
        width, height = THUMB_SIZES[0]
        try:
            pixmap = to_pixmap(self.session.query_preview(record)).scaled(
                width,
                height,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
        except (FileNotFoundError, UnreadableImageError):
            pixmap = None
        self._query_thumbs[key] = pixmap
        self.query_line.update()

    def load_query_thumbs(self) -> None:
        """Load the small images of the line that still wait, at once."""
        self.query_line.repaint()
        while self._query_thumbs_to_load:
            self._load_next_query_thumb()
        self._query_thumb_timer.stop()

    def _set_nr_cards(self, nr_cards: int) -> None:
        while len(self.cards) < nr_cards:
            card = CandidateCard(len(self.cards))
            card.image_clicked.connect(self.select_image)
            card.more_clicked.connect(self.toggle_unmatched)
            card.accepted.connect(self.accept)
            card.removed.connect(self.remove)
            if self.session.is_ftf:
                card.accept.setText("Use this ID")
                card.remove_button.setToolTip(
                    "Not this individual: marks it removed for this image; the "
                    "next round searches the image without it (Delete while its "
                    "image is compared)"
                )
            # Before the stretch that keeps the cards at the top
            self._cards_layout.insertWidget(len(self.cards), card)
            self.cards.append(card)
        removed = self.session.removed
        for k, card in enumerate(self.cards):
            card.setVisible(k < nr_cards)
        self.restore_button.setVisible(bool(removed))
        self.restore_button.setText(f"Restore {len(removed)}")

    @property
    def shown_cards(self) -> list[CandidateCard]:
        """The cards of the shown candidates."""
        return [card for card in self.cards if not card.isHidden()]

    def _thumb(self, path: str) -> QPixmap | None:
        """The small image of a database image of the open query. None if it
        is not loaded yet (it then waits to be loaded) or cannot be loaded."""
        if path not in self._thumbs and path not in self._thumbs_to_load:
            self._thumbs_to_load.append(path)
            self._thumb_timer.start()
        return self._thumbs.get(path)

    def _load_next_thumb(self) -> None:
        """Load one waiting small image and show it on its card."""
        if not self._thumbs_to_load:
            self._thumb_timer.stop()
            return
        path = self._thumbs_to_load.pop(0)
        try:
            pixmap = to_pixmap(self.session.db_image(path)).scaled(
                THUMB_SIZE,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
        except (FileNotFoundError, UnreadableImageError):
            # The match view says why when the image is selected
            pixmap = None
        self._thumbs[path] = pixmap
        for k, card in enumerate(self.cards[: len(self.session.candidates)]):
            images = self.session.images_of(k)
            if path in images:
                thumb = card.thumb(images.index(path))
                if thumb is not None:
                    thumb.set_pixmap(pixmap, missing=pixmap is None)

    def load_thumbs(self) -> None:
        """Load the small images that still wait, at once."""
        while self._thumbs_to_load:
            self._load_next_thumb()
        self._thumb_timer.stop()

    def _draw(self) -> None:
        """Draw the match view and the candidate cards: what changes with M,
        the lines, the selection and the number of candidates."""
        session = self.session
        record = session.record
        candidates = session.candidates
        self._set_nr_cards(len(candidates))
        distances = session.distances()
        self.violin.set_active(
            session.lines and session.selected is not None and distances is not None
        )
        if distances is not None:
            self.violin.set_distances(*distances)
        extra = session.extra_index
        if record is None:
            self._thumbs_to_load = []
            self._thumbs_of = None
            self.canvas.set_message(
                "No query to review: the run has no identified query"
                + ("" if session.threshold is None else " below this confidence")
                + "."
            )
            return
        if self._thumbs_of != record.query_image:
            # The session keeps the images of the open query only
            self._thumbs = {}
            self._thumbs_to_load = []
            self._thumbs_of = record.query_image
            # Another query opens fitting
            self.canvas.reset_zoom()

        counts = session.image_counts()
        check = session.current_id(record)
        decision = session.decision
        # A kept label in a RAPID run is marked on its extra card
        accepted_id = (
            decision.chosen_id
            if decision is not None
            and (
                decision.action == ACTION_ACCEPT
                or (decision.action == ACTION_KEEP and not session.is_ftf)
            )
            else None
        )
        for k, candidate in enumerate(candidates):
            expanded = session.expanded(k)
            # The unmatched images are loaded only when they are shown
            shown = session.images_of(k) if expanded else candidate.images
            image_shares, match_shares, own_share = session.card_shares(k)
            is_extra = k == extra
            self.cards[k].show_candidate(
                candidate,
                [self._thumb(path) for path in shown],
                [self._thumbs.get(path, 0) is None for path in shown],
                None if counts is None else counts[k],
                session.m,
                image_shares,
                match_shares,
                session.image_index[k] if session.selected == k else None,
                accepted=accepted_id == candidate.id,
                # The extra card is faded while it is not compared, unless
                # its label was kept or it has no image to compare
                dimmed=(accepted_id is not None and accepted_id != candidate.id)
                or (
                    is_extra
                    and session.selected != k
                    and accepted_id != candidate.id
                    and bool(session.images_of(k))
                ),
                unmatched=session.unmatched_images(k),
                expanded=expanded,
                removed=k in session.removed,
                own_share=own_share,
                current_id=check is not None and check.id == candidate.id,
                rank_text=extra_rank_text(check) if is_extra else None,
                retrieved=not is_extra or check is None or check.rank is not None,
                acceptable=session.can_accept(k),
            )

        # The query's current ID under "Query"
        label = f"current ID: {check.id if check is not None else UNKNOWN}"
        if session.selected is None:
            self.canvas.set_caption(
                QUERY,
                "Query",
                f"{label}  ·  "
                + (
                    "every candidate is removed"
                    if session.removed
                    else "no candidate with a database image"
                ),
            )
        else:
            self.canvas.set_caption(QUERY, "Query", label)
            k = session.selected
            index = session.image_index[k]
            nr_voted = len(candidates[k].images)
            if index < nr_voted:
                place = f"image {index + 1} of {nr_voted}"
            else:
                place = (
                    f"unmatched image {index - nr_voted + 1} of "
                    f"{len(session.unmatched_images(k))}"
                )
            title = (
                f"Current ID: {candidates[k].id}"
                if k == extra
                else candidate_title(k, candidates[k].id)
            )
            mark, color = candidate_mark(check, candidates[k].id)
            self.canvas.set_caption(
                IMAGE,
                title,
                f"{place}  ·  {Path(session.selected_image).name}",
                mark,
                color,
            )
            self.cards_area.ensureWidgetVisible(self.cards[k], 0, 8)
        try:
            self.canvas.set_view(session.view())
        except (FileNotFoundError, UnreadableImageError) as error:
            self.canvas.set_message(
                f"{error}\n\nIf the images are in another folder on this "
                'computer, go back to the start screen, choose "Open a finished '
                'run" and give the folders of the query and database images '
                "there."
            )

    # ------------------------------------------------------------------
    # What the reviewer does
    # ------------------------------------------------------------------

    def select_image(self, k: int, index: int) -> None:
        """Compare image ``index`` of candidate ``k`` with the query; an
        ``index`` below 0 takes the image of it that was compared last."""
        if index < 0:
            self.session.select(k)
        else:
            self.session.select_image(k, index)
        self._draw()

    def toggle_unmatched(self, k: int) -> None:
        """Show the unmatched images of candidate ``k``, comparing the first
        of them; if they are shown, hide them, comparing its image with the
        most votes."""
        if self.session.expanded(k):
            self.session.select_image(k, 0)
        else:
            self.session.select_image(k, len(self.session.candidates[k].images))
        self._draw()

    def up_down(self, step: int) -> None:
        """Up (``step`` -1) or Down (1): the previous or next candidate, or,
        with Q held, the previous or next query."""
        if self.q_held:
            if step < 0:
                self.previous_query()
            else:
                self.next_query()
        else:
            self.session.select_next(step)
            self._draw()

    def toggle_selected_unmatched(self) -> None:
        if self.session.selected is not None and self.session.unmatched_images(
            self.session.selected
        ):
            self.toggle_unmatched(self.session.selected)

    def first_image(self) -> None:
        """Back to the image with the most votes of the best candidate on
        the screen."""
        for k in range(len(self.session.candidates)):
            if k not in self.session.removed:
                self.select_image(k, 0)
                return

    def flip(self, step: int) -> None:
        self.session.flip(step)
        self._draw()

    def remove(self, k: int) -> None:
        self.session.remove(k)
        self._show_search_again()
        self._draw()

    def remove_selected(self) -> None:
        if self.session.selected is not None:
            self.remove(self.session.selected)

    def restore(self) -> None:
        self.session.restore()
        self._show_search_again()
        self._draw()

    def set_lines(self, lines: bool) -> None:
        self.session.set_lines(lines)
        self._draw()

    def set_keypoints(self, keypoints: bool) -> None:
        self.session.set_keypoints(keypoints)
        self._draw()

    def set_image_mode(self, mode: str) -> None:
        """Show the pair as ``mode`` (session.IMAGE_MODES); the box follows."""
        self.images_box.blockSignals(True)
        self.images_box.setCurrentIndex(self.images_box.findData(mode))
        self.images_box.blockSignals(False)
        self.session.set_image_mode(mode)
        self._draw()

    def _images_changed(self, index: int) -> None:
        self.set_image_mode(self.images_box.itemData(index))

    def set_nr_candidates(self, nr_candidates: int) -> None:
        self.session.set_nr_candidates(nr_candidates)
        # Top N follows the number of shown candidates
        self.query_stats.set_accuracy(self.session.accuracy())
        self._draw()

    def set_m(self, m: int) -> None:
        if m == self.session.m:
            return
        self.session.set_m(m)
        for widget in (self.m_slider, self.m_box):
            widget.blockSignals(True)
            widget.setValue(m)
            widget.blockSignals(False)
        self._draw()

    def step_m(self, step: int) -> None:
        """[ (``step`` -1) or ] (1): fewer or more matches shown."""
        if self.session.max_m > 0:
            self.set_m(m_step(self.session.m, step, self.session.max_m))

    def _filter_changed(self) -> None:
        on = self.filter_check.isChecked()
        self.filter_box.setEnabled(on)
        self.session.set_threshold(self.filter_box.value() if on else None)
        self.refresh()

    def open_query(self, position: int) -> None:
        """A click on the query line."""
        if self.session.go_to(position):
            self.refresh()

    def _step_query(self, step: int) -> None:
        """The mouse wheel over the query line."""
        if step < 0:
            self.previous_query()
        else:
            self.next_query()

    def previous_query(self) -> None:
        if self.session.previous():
            self.refresh()

    def next_query(self) -> None:
        if self.session.next():
            self.refresh()

    def next_undecided_query(self) -> None:
        if self.session.next_undecided():
            self.refresh()
        elif self.session.record is not None:
            self.statusBar().showMessage(
                "Every other query of the queue has a decision"
            )

    def _decided(self, decision: Decision) -> None:
        """After an action: say what was written and open the next query
        without a decision."""
        message = (
            f"{decision.query_image}: {decision_text(decision, self.session.is_ftf)}"
        )
        if not self.session.next_undecided():
            message += (
                " – nothing left to decide in this round"
                if self.session.nr_depending
                else " – every query of the queue has a decision"
            )
        self.statusBar().showMessage(message)
        self.refresh()

    def accept(self, k: int) -> None:
        if not 0 <= k < len(self.session.candidates) or k in self.session.removed:
            return  # a key of a candidate that is not on the screen
        if not self.session.can_accept(k):
            self.statusBar().showMessage(
                f"{self.session.candidates[k].id} was not retrieved for this "
                "query, so it cannot be accepted"
            )
            return
        self._decided(self.session.accept(k))

    def accept_selected(self) -> None:
        """Enter: accept the candidate whose image is compared with the
        query."""
        if self.session.selected is not None:
            self.accept(self.session.selected)

    def unsure(self) -> None:
        if self.session.record is not None:
            self._decided(self.session.unsure())

    def keep(self) -> None:
        """FalseTagFinder: the current label is right (L)."""
        if self.session.is_ftf and self.session.record is not None:
            self._decided(self.session.keep())

    def merge_selected(self) -> None:
        """FalseTagFinder: merge the current ID with the selected candidate
        (G)."""
        session = self.session
        if not session.is_ftf or session.record is None:
            return
        if session.selected is None:
            self.statusBar().showMessage("Select the candidate to merge with first")
            return
        candidate = session.candidates[session.selected]
        if candidate.id == session.record.query_id:
            self.statusBar().showMessage(
                "The selected candidate is the current ID: select another one"
            )
            return
        if not self.ask_yes(
            f"Merge {session.record.query_id} with {candidate.id}? Every image "
            f"of {session.record.query_id} gets the ID {candidate.id} when the "
            "corrections are applied."
        ):
            return
        try:
            decision = session.merge(session.selected)
        except ValueError as error:
            self.show_warning(str(error))
            return
        self._decided(decision)

    def remove_image(self) -> None:
        """FalseTagFinder: leave the image out of the database (X)."""
        if self.session.is_ftf and self.session.record is not None:
            self._decided(self.session.remove_image())

    def _show_search_again(self) -> None:
        """The number of queries "Search again" would search, on its button."""
        if self.session.is_ftf:
            return
        try:
            nr = len(search_again_exclusions(self.session.run))
        except (OSError, ValueError):
            nr = 0
        self.search_button.setEnabled(nr > 0)
        self.search_button.setText(f"Search again ({nr})…" if nr else "Search again")

    def search_again(self) -> None:
        """Search the queries with removed candidates and no ID again, in a
        process of its own; the review of the new run folder replaces this
        one (``search_finished``)."""
        run = self.session.run
        try:
            nr = len(search_again_exclusions(run))
        except (OSError, ValueError) as error:
            self.show_warning(f"Cannot search again: {error}")
            return
        if not nr:
            return
        config = {"db_imgs": str(run_form.database_images_of(run.run_dir))}
        before = run_form.existing_runs(config)
        dialog = ProcessDialog(
            f"Searching {nr} queries again",
            run_form.search_again_command(run.run_dir),
            self,
        )

        dialog.finished_ok.connect(
            lambda: self.search_finished(run_form.new_run_dir(config, before), dialog)
        )
        self.child_windows.append(dialog)
        dialog.start()

    def search_finished(self, new_dir, dialog=None) -> ReviewWindow | None:
        """After a search again ran: close the dialog of the run and show the
        review of its run folder in place of this one. If there is no new run
        folder (None), or it cannot be opened, this review stays."""
        if new_dir is None:
            return None
        window = self.open_run(new_dir)
        if window is None:
            return None
        if dialog is not None:
            dialog.close()
        main_window_of(self).replace_page(self, window)
        return window

    def open_run(self, run_dir) -> ReviewWindow | None:
        """The review of another run folder (the result of a search again),
        with the settings of this one, not shown yet; None, with a warning,
        if it cannot be loaded."""
        try:
            session = ReviewSession(
                load_run(run_dir), nr_candidates=self.session.nr_candidates
            )
        except (OSError, ValueError, KeyError) as error:
            self.show_warning(f"Cannot open the run folder {run_dir}: {error}")
            return None
        return ReviewWindow(session)

    def new_individual(self) -> None:
        if self.session.record is None:
            return
        name = self.ask_new_name()
        if name is None:
            return
        try:
            decision = self.session.new(name)
        except ValueError as error:
            self.show_warning(str(error))
            return
        self._decided(decision)

    def undo(self) -> None:
        """Ctrl+Z: take back the last change; the controls follow."""
        try:
            text = self.session.undo()
        except (ValueError, OSError) as error:
            self.show_warning(f"The decision could not be taken back: {error}")
            return
        if text is None:
            self.statusBar().showMessage("Nothing to undo")
            return
        self._sync_controls()
        self.statusBar().showMessage(f"Undone: {text}")
        self.refresh()

    def _sync_controls(self) -> None:
        """Set the switches and boxes to the session, without their signals."""
        session = self.session
        threshold = session.threshold
        for widget, set_value in (
            (self.matches_switch, lambda w: w.setChecked(session.lines)),
            (self.keypoints_switch, lambda w: w.setChecked(session.keypoints)),
            (
                self.images_box,
                lambda w: w.setCurrentIndex(w.findData(session.image_mode)),
            ),
            (self.nr_candidates_box, lambda w: w.setValue(session.nr_candidates)),
            (self.filter_check, lambda w: w.setChecked(threshold is not None)),
            (
                self.filter_box,
                lambda w: w.setValue(
                    DEFAULT_THRESHOLD if threshold is None else threshold
                ),
            ),
        ):
            widget.blockSignals(True)
            set_value(widget)
            widget.blockSignals(False)
        self.filter_box.setEnabled(threshold is not None)

    def export(self) -> None:
        path = self.ask_export_path()
        if path is None:
            return
        try:
            nr_labels = export_labels(self.session.run, path)
        except OSError as error:
            self.show_warning(f"The labels could not be written: {error}")
            return
        self.statusBar().showMessage(f"{nr_labels} labels written to {path}")

    # ------------------------------------------------------------------
    # Dialogs (the tests replace them)
    # ------------------------------------------------------------------

    def ask_new_name(self) -> str | None:
        """The name of a new individual; None if the dialog was cancelled.
        The names given so far are offered."""
        name, ok = QInputDialog.getItem(
            self,
            "New individual",
            "Name of the new individual (the names given so far are in the list):",
            self.session.new_names(),
            0,
            True,
        )
        return name if ok else None

    def default_export_path(self) -> Path:
        """Next to the run folder, not in it: the decisions log is the only
        file the review writes there."""
        run_dir = Path(self.session.run.run_dir)
        return run_dir.parent / f"labels_{run_dir.name}.csv"

    def ask_export_path(self) -> str | None:
        """Where the label table goes; None if the dialog was cancelled. The
        dialog asks before an existing file is replaced."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export labels", str(self.default_export_path()), "CSV (*.csv)"
        )
        return path or None

    def show_warning(self, message: str) -> None:
        QMessageBox.warning(self, "RAPID review", message)

    def ask_yes(self, question: str) -> bool:
        answer = QMessageBox.question(self, "RAPID review", question)
        return answer == QMessageBox.StandardButton.Yes
