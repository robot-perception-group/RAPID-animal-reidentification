"""
overview_window.py - the overview of a database after a FalseTagFinder run.

The start screen offers it when a FalseTagFinder run has finished, and opens it
for a FalseTagFinder run folder under "Open a finished run". It shows what the
run wrote (db_overview.py):

- "Overview": overview.png; the mouse wheel zooms, dragging moves, a double
  click fits it again
- "Confusions": the confusion matrix of the IDs that are confused at least
  once, at any size: row = the label, column = the prediction. It zooms and
  moves like the image; the pointer on a cell names the pair and its number
  of images.
- "Text": overview.txt and summary.txt

and two buttons: "Review mismatches" opens the review screen on the run
folder, and "Apply corrections and run again" runs the next round
(FalseTagFinder --corrections-from) and shows its overview in place of this
one. It takes the decisions of the review and its removed candidate IDs,
which the next round leaves out of the image's search. The overview and the
review are pages of the window (rapid.gui.main_window): the back arrow of the
review comes back here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from rapid.gui.main_window import main_window_of
from rapid.gui.process_dialog import ProcessDialog
from rapid.modules import run_form
from rapid.modules.db_overview import (
    OVERVIEW_PNG,
    OVERVIEW_TXT,
    confusion_matrix,
    read_overview,
)
from rapid.modules.run_report import SUMMARY_FILE
from rapid.review.decisions import read_decisions, read_rejections
from rapid.review.records import load_run
from rapid.review.session import ReviewSession

ZOOM_STEP = 1.25
CELL_PX = 12  # of a cell of the confusion matrix at zoom 1


def matrix_colors(matrix: np.ndarray) -> np.ndarray:
    """An RGB image of the matrix, one pixel per cell: 0 is the background,
    1 to the largest number goes from blue to yellow."""
    height, width = matrix.shape
    rgb = np.full((height, width, 3), 40, dtype=np.uint8)
    largest = matrix.max() if matrix.size else 0
    if largest > 0:
        share = matrix / largest
        low, high = np.array([40, 80, 200]), np.array([250, 220, 60])
        colors = low + share[..., None] * (high - low)
        rgb[matrix > 0] = colors[matrix > 0].astype(np.uint8)
    return rgb


class ZoomView(QGraphicsView):
    """A pixmap that zooms with the wheel, moves by dragging and fits again
    with a double click."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.item = QGraphicsPixmapItem()
        self.item.setTransformationMode(Qt.TransformationMode.FastTransformation)
        self.scene().addItem(self.item)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._fitted = True

    def set_pixmap(self, pixmap: QPixmap, smooth: bool = True) -> None:
        self.item.setPixmap(pixmap)
        self.item.setTransformationMode(
            Qt.TransformationMode.SmoothTransformation
            if smooth
            else Qt.TransformationMode.FastTransformation
        )
        self.scene().setSceneRect(self.item.boundingRect())
        self.fit()

    def fit(self) -> None:
        self.resetTransform()
        if not self.item.pixmap().isNull():
            self.fitInView(self.item, Qt.AspectRatioMode.KeepAspectRatio)
        self._fitted = True

    def wheelEvent(self, event) -> None:
        factor = ZOOM_STEP if event.angleDelta().y() > 0 else 1 / ZOOM_STEP
        self.scale(factor, factor)
        self._fitted = False

    def mouseDoubleClickEvent(self, event) -> None:
        self.fit()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._fitted:
            self.fit()


class ConfusionView(ZoomView):
    """The confusion matrix; the pointer on a cell names it."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.ids: list[str] = []
        self.matrix = np.zeros((0, 0), dtype=int)
        self.setMouseTracking(True)

    def set_pairs(self, pairs) -> None:
        """``pairs``: (label, prediction, images) of the run's mismatches."""
        self.ids, self.matrix = confusion_matrix(pairs)
        rgb = np.ascontiguousarray(matrix_colors(self.matrix))
        height, width = self.matrix.shape
        image = QImage(rgb.data, width, height, 3 * width, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(image.copy()).scaled(
            max(width, 1) * CELL_PX,
            max(height, 1) * CELL_PX,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self.set_pixmap(pixmap, smooth=False)

    def cell_at(self, scene_point: QPointF) -> tuple[int, int] | None:
        """(row, column) of the cell under a point of the scene; None
        outside the matrix."""
        row = int(scene_point.y() // CELL_PX)
        col = int(scene_point.x() // CELL_PX)
        if scene_point.x() < 0 or scene_point.y() < 0:
            return None
        if 0 <= row < len(self.ids) and 0 <= col < len(self.ids):
            return row, col
        return None

    def cell_text(self, row: int, col: int) -> str:
        n = int(self.matrix[row, col])
        return (
            f"label {self.ids[row]} → predicted {self.ids[col]}: "
            f"{n} image{'' if n == 1 else 's'}"
        )

    def mouseMoveEvent(self, event) -> None:
        super().mouseMoveEvent(event)
        cell = self.cell_at(self.mapToScene(event.position().toPoint()))
        if cell is None:
            QToolTip.hideText()
        else:
            QToolTip.showText(event.globalPosition().toPoint(), self.cell_text(*cell))


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


class OverviewWindow(QMainWindow):
    """The overview of one FalseTagFinder run folder."""

    def __init__(self, run_dir, open_review: Callable[[Path], object]):
        """
        Args:
        - run_dir: the FalseTagFinder run folder
        - open_review: run folder -> opens the review screen on it (the start
          screen's open_review)
        """
        super().__init__()
        self.run_dir = Path(run_dir)
        self.open_review = open_review
        # The dialog of the next round: kept, or it would close
        self.child_windows: list = []
        self.setWindowTitle(f"Database overview – {self.run_dir}")
        facts = read_overview(self.run_dir) or {}
        check = facts.get("check") or {}

        self.headline = QLabel()
        self.headline.setObjectName("cardTitle")
        self.headline.setWordWrap(True)
        self.image_view = ZoomView()
        png = self.run_dir / OVERVIEW_PNG
        if png.is_file():
            self.image_view.set_pixmap(QPixmap(str(png)))
        self.confusion_view = ConfusionView()
        self.confusion_view.set_pairs([tuple(p) for p in check.get("pairs", [])])
        confusions = QWidget()
        confusions_layout = QVBoxLayout(confusions)
        note = QLabel(
            "Rows: the label, columns: the predicted ID. Only IDs confused at "
            "least once. Wheel: zoom, drag: move, double click: fit; the pointer "
            "on a cell names it."
        )
        note.setObjectName("muted")
        note.setWordWrap(True)
        confusions_layout.addWidget(note)
        confusions_layout.addWidget(self.confusion_view, 1)
        self.text_view = QPlainTextEdit()
        self.text_view.setReadOnly(True)
        self.text_view.setPlainText(
            _read(self.run_dir / OVERVIEW_TXT)
            + "\n"
            + "=" * 60
            + "\n"
            + _read(self.run_dir / SUMMARY_FILE)
        )
        self.tabs = QTabWidget()
        self.tabs.addTab(self.image_view, "Overview")
        self.tabs.addTab(confusions, f"Confusions ({len(self.confusion_view.ids)} IDs)")
        self.tabs.addTab(self.text_view, "Text")

        self.review_button = QPushButton("Review mismatches")
        self.review_button.setObjectName("accept")
        self.review_button.setToolTip(
            "Open the review screen on the images whose prediction is not their label"
        )
        self.review_button.clicked.connect(self.review)
        self.apply_button = QPushButton("Apply corrections and run again…")
        self.apply_button.setToolTip(
            "Write a new database with the decisions of the review (relabelled, "
            "merged, new and removed images; confirmed labels; removed "
            "candidate IDs) and check it again: the next round"
        )
        self.apply_button.clicked.connect(self.apply_and_run_again)
        self.status_label = QLabel()
        self.status_label.setObjectName("muted")
        self.status_label.setWordWrap(True)
        buttons = QHBoxLayout()
        buttons.addWidget(self.status_label, 1)
        buttons.addWidget(self.review_button)
        buttons.addWidget(self.apply_button)

        central = QWidget()
        central.setObjectName("central")
        layout = QVBoxLayout(central)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.addWidget(self.headline)
        layout.addWidget(self.tabs, 1)
        layout.addLayout(buttons)
        self.setCentralWidget(central)
        self.resize(1300, 900)

        rounds = facts.get("rounds") or []
        round_text = f"Round {rounds[-1]['round']}  ·  " if rounds else ""
        self.headline.setText(
            f"{round_text}{facts.get('ids', '?')} IDs, {facts.get('images', '?')} "
            f"images  ·  {check.get('mismatches', '?')} of "
            f"{check.get('checked', '?')} images predicted as another ID than "
            "their label"
        )
        self.update_counts()

    def update_counts(self) -> None:
        """The number of mismatches to review, of decisions and of removed
        candidate IDs, on the buttons and the status line; read again whenever
        the page is shown again (after its review) or the window is
        activated."""
        try:
            session = ReviewSession(load_run(self.run_dir))
        except (OSError, ValueError, KeyError) as error:
            self.review_button.setEnabled(False)
            self.apply_button.setEnabled(False)
            self.status_label.setText(f"The run folder cannot be reviewed: {error}")
            return
        nr_queue = len(session.queue)
        nr_decisions = len(read_decisions(session.run))
        nr_removed = sum(len(ids) for ids in read_rejections(session.run).values())
        self.review_button.setEnabled(nr_queue > 0)
        self.review_button.setText(f"Review mismatches ({nr_queue})")
        self.apply_button.setEnabled(nr_decisions > 0 or nr_removed > 0)
        text = f"{session.nr_decided} of {nr_queue} mismatches decided"
        if nr_removed:
            text += (
                f"; {nr_removed} candidate ID{'s' if nr_removed > 1 else ''} "
                "removed (left out next round)"
            )
        if session.nr_confirmed:
            text += f"; {session.nr_confirmed} left out (confirmed earlier)"
        self.status_label.setText(text)

    def changeEvent(self, event) -> None:
        if (
            event.type() == QEvent.Type.ActivationChange
            and self.isActiveWindow()
            and self.isVisible()
        ):
            self.update_counts()
        super().changeEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.update_counts()

    def review(self) -> None:
        self.open_review(self.run_dir)

    def apply_and_run_again(self) -> None:
        """Run the next round in a process of its own; its overview then
        replaces this one (``round_finished``)."""
        if not self.ask_yes(
            "Write a new database with the decisions and removed candidate IDs "
            "of this review and check it again? The current database stays as "
            "it is."
        ):
            return
        config = {"db_imgs": str(run_form.database_images_of(self.run_dir))}
        before = run_form.existing_runs(config, "FalseTagFinder")
        dialog = ProcessDialog(
            "Applying the corrections and checking again",
            run_form.corrections_command(self.run_dir),
            self,
        )

        dialog.finished_ok.connect(
            lambda: self.round_finished(
                run_form.new_run_dir(config, before, "FalseTagFinder"), dialog
            )
        )
        self.child_windows.append(dialog)
        dialog.start()

    def round_finished(self, new_dir, dialog=None) -> OverviewWindow | None:
        """After the next round ran: close the dialog of the run and show the
        overview of the new round in place of this one. Without a new run
        folder (None) this overview stays."""
        if new_dir is None:
            return None
        window = OverviewWindow(new_dir, self.open_review)
        if dialog is not None:
            dialog.close()
        main_window_of(self).replace_page(self, window)
        return window

    def ask_yes(self, question: str) -> bool:
        answer = QMessageBox.question(self, "RAPID", question)
        return answer == QMessageBox.StandardButton.Yes
