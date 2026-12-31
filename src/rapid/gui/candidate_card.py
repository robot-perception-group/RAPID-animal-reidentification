"""
candidate_card.py - one candidate on the review screen: its
place and ID, its database images as small images with their matches, and the
buttons to accept it and to take it off the screen.

A stripe at the left of the heading has the colour of the candidate's
keypoint marks in the match view.

The card of the query's current ID (its label in the run folder) says
so above its place. When that ID is not among the shown
candidates it has an extra card after them, faded while it is not compared:
its place says "not retrieved" (or which candidate it was, if it is one that
is not shown), and its images are the ones with matches of the query, then
the others. If the query is the only database image of that ID, the card says
so; it cannot be compared, and it is not faded for that.

Once the query has an accepted ID, its card has a green border and the cards
of the other candidates are faded.

A removed candidate keeps its card, faded more and with a red "REMOVED" over
it; its buttons and images do nothing until it is
restored. The mark is a widget beside the card, not on it, so the fading of
the card does not fade the mark too.

The small images are the candidate's images that got votes from the query,
most votes first. A click on one compares it with the query; the compared one
has the border.

Under them, "+N unmatched database images" stands for the other database
images of the candidate's ID. A click on it, or the
Right arrow past the last voted image, compares the first of them, and the
card shows them all, with a dashed frame and no number of matches. When an
image that is not one of them is compared again, they are hidden.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsOpacityEffect,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from rapid.gui import style
from rapid.review.match_rendering import candidate_color
from rapid.review.records import Candidate

THUMB_SIZE = QSize(72, 54)
THUMBS_PER_ROW = 5
RING_SIZE = 52  # of a share ring, px
THUMB_GAP = 6
DIMMED_OPACITY = 0.35  # of a card beside the accepted one
REMOVED_OPACITY = 0.2  # of the card of a removed candidate
NO_OTHER_IMAGE = "No other database image of this ID: the query is its only one."
_THUMB_RADIUS = 6
_ENDINGS = {1: "st", 2: "nd", 3: "rd"}  # of 1st, 2nd, 3rd


def candidate_title(k: int, candidate_id: str) -> str:
    """The place and ID of candidate ``k`` (0 is the prediction)."""
    if k == 0:
        return f"Prediction: {candidate_id}"
    place = k + 1
    ending = "th" if 11 <= place % 100 <= 13 else _ENDINGS.get(place % 10, "th")
    return f"{place}{ending} candidate: {candidate_id}"


def candidate_rank(k: int) -> str:
    """The place of candidate ``k`` as the heading of its card."""
    return candidate_title(k, "").rstrip(": ").upper()


class Thumbnail(QWidget):
    """A small database image with the number of matches on it."""

    clicked = Signal(int)  # its position in Candidate.images

    def __init__(self, index: int, parent: QWidget | None = None):
        super().__init__(parent)
        self.index = index
        self.selected = False
        self.count_text = ""
        self.missing = False  # the image could not be loaded
        self.unmatched = False  # it got no votes from the query
        self._pixmap: QPixmap | None = None
        self.setFixedSize(THUMB_SIZE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    @property
    def has_image(self) -> bool:
        return self._pixmap is not None

    def set_pixmap(self, pixmap: QPixmap | None, missing: bool = False) -> None:
        """``pixmap`` is None for an image that is not loaded yet, or, with
        ``missing``, could not be loaded."""
        self._pixmap = pixmap
        self.missing = missing
        self.update()

    def show_image(
        self,
        pixmap: QPixmap | None,
        missing: bool,
        count_text: str,
        selected: bool,
        tooltip: str,
    ) -> None:
        self._pixmap = pixmap
        self.missing = missing
        self.count_text = count_text
        self.selected = selected
        self.setToolTip(tooltip)
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.index)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        frame = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        shape = QPainterPath()
        shape.addRoundedRect(frame, _THUMB_RADIUS, _THUMB_RADIUS)

        painter.save()
        painter.setClipPath(shape)
        painter.fillRect(self.rect(), QColor(style.RAISED))
        if self._pixmap is None:
            if self.missing:
                painter.setPen(QColor(style.MUTED))
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "?")
        else:
            # Fill the frame; what does not fit is cut off at both sides
            scaled = self._pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            painter.drawPixmap(
                (self.width() - scaled.width()) // 2,
                (self.height() - scaled.height()) // 2,
                scaled,
            )
        if self.count_text:
            font = QFont(self.font())
            font.setPointSizeF(8.5)
            font.setBold(True)
            painter.setFont(font)
            metrics = painter.fontMetrics()
            width = max(20, metrics.horizontalAdvance(self.count_text) + 10)
            badge = QRect(self.width() - width - 3, self.height() - 19, width, 16)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 190))
            painter.drawRoundedRect(badge, 8, 8)
            painter.setPen(QColor(style.TEXT))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, self.count_text)
        painter.restore()

        if self.selected:
            painter.setPen(QPen(QColor(style.ACCENT), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(frame, _THUMB_RADIUS, _THUMB_RADIUS)
        elif self.unmatched:
            pen = QPen(QColor(style.MUTED), 1.5)
            pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(frame, _THUMB_RADIUS, _THUMB_RADIUS)


class ShareRing(QWidget):
    """A ring that shows how something of the query is shared among its
    candidates: one segment per candidate, clockwise from the top, the best
    candidate first. The segment of this card's candidate is solid and its
    share is the number in the middle; the others are faint, and what belongs
    to no candidate is left open.

    With ``colors`` every segment is solid in its own colour and the middle
    has the share of all segments together (the statistics of the query
    line)."""

    _WIDTH = 7  # of the ring, px
    _GAP = 5  # between two segments, degrees

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.shares: list[int] = []
        self.own = 0
        self.total = 0
        self.on_light = False
        self.colors: list[str] | None = None
        self.setFixedSize(RING_SIZE, RING_SIZE)

    def show_shares(
        self,
        shares: list[int],
        own: int,
        total: int,
        on_light: bool,
        colors: list[str] | None = None,
    ) -> None:
        """
        Args:
        - shares: the number of every candidate, best first
        - own: the position of this card's candidate in ``shares``
        - total: what the shares are a part of (at least their sum)
        - on_light: the card has a light colour, so the ring is drawn dark
        - colors: one colour per share; ``own`` is then not used
        """
        self.colors = None if colors is None else list(colors)
        self.shares = list(shares)
        self.own = own
        self.total = total
        self.on_light = on_light
        self.update()

    @property
    def percent(self) -> int:
        """The share of this card's candidate, in percent; with ``colors``
        the share of all segments together."""
        if self.total <= 0:
            return 0
        if self.colors is not None:
            return round(100 * sum(self.shares) / self.total)
        if not 0 <= self.own < len(self.shares):
            return 0
        return round(100 * self.shares[self.own] / self.total)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        ink = QColor(style.ON_CURRENT if self.on_light else style.TEXT)
        margin = self._WIDTH / 2 + 1
        frame = QRectF(self.rect()).adjusted(margin, margin, -margin, -margin)

        def pen(alpha: int) -> QPen:
            color = QColor(ink)
            color.setAlpha(alpha)
            pen = QPen(color, self._WIDTH)
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            return pen

        # The track: what no candidate has stays this faint
        painter.setPen(pen(28))
        painter.drawEllipse(frame)
        angle = 0.0  # degrees from the top, clockwise
        for index, share in enumerate(self.shares):
            if self.total <= 0 or share <= 0:
                continue
            span = 360 * share / self.total
            gap = min(self._GAP, span / 2) if span < 360 else 0
            if self.colors is not None:
                segment = QPen(QColor(self.colors[index]), self._WIDTH)
                segment.setCapStyle(Qt.PenCapStyle.FlatCap)
                painter.setPen(segment)
            else:
                painter.setPen(pen(255 if index == self.own else 95))
            # Qt: 1/16 degree, from 3 o'clock, counter-clockwise
            painter.drawArc(
                frame,
                round((90 - angle - gap / 2) * 16),
                round(-(span - gap) * 16),
            )
            angle += span

        font = QFont(self.font())
        font.setPointSizeF(9)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(ink)
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, f"{self.percent}%")


class CandidateCard(QFrame):
    """One candidate: its place and ID, its share of the query's retrieved
    images and of its top M matches, its small images, and the buttons to
    accept it and to remove it from the screen."""

    image_clicked = Signal(int, int)  # candidate, image
    more_clicked = Signal(int)  # candidate: its unmatched images
    accepted = Signal(int)
    removed = Signal(int)

    def __init__(self, k: int, parent: QWidget | None = None):
        super().__init__(parent)
        self.k = k
        self.setObjectName("candidateCard")
        self.thumbs: list[Thumbnail] = []  # of the voted images
        self.unmatched_thumbs: list[Thumbnail] = []
        self.nr_voted = 0  # images of the shown candidate that got votes

        # The place above the ID. The whole card has the colour of the
        # prediction for the first candidate, and the colour of the compared
        # candidate for another one while its image is next to the query.
        self.rank = QLabel(candidate_rank(k))
        self.rank.setObjectName("rankText")
        # Above the place, on the card of the query's current ID
        self.current_id_mark = QLabel("QUERY'S CURRENT ID")
        self.current_id_mark.setObjectName("currentIdMark")
        self.current_id_mark.setToolTip(
            "The query's label in the run folder: this individual"
        )
        self.current_id_mark.hide()
        self.id_label = QLabel()
        self.id_label.setObjectName("candidateId")
        self.heading = QFrame()
        self.heading.setObjectName("rank")
        heading = QVBoxLayout(self.heading)
        heading.setContentsMargins(10, 5, 10, 6)
        heading.setSpacing(0)
        heading.addWidget(self.current_id_mark, 0, Qt.AlignmentFlag.AlignLeft)
        heading.addWidget(self.rank)
        heading.addWidget(self.id_label)
        # The colour of this candidate's keypoints in the match view
        self.color = candidate_color(k)
        self.swatch = QFrame()
        self.swatch.setObjectName("swatch")
        self.swatch.setFixedWidth(6)
        self.swatch.setStyleSheet(
            f"QFrame#swatch {{ background: {self.color}; border-radius: 3px; }}"
        )
        self.swatch.setToolTip("The colour of this candidate's keypoints")
        self.accepted_mark = QLabel("✔ accepted")
        self.accepted_mark.setObjectName("accepted")
        self.images_ring = ShareRing()
        self.matches_ring = ShareRing()
        self.images_info = QLabel()
        self.matches_info = QLabel()
        for label in (self.images_info, self.matches_info):
            label.setObjectName("muted")
            label.setWordWrap(True)
        self.accept = QPushButton("Accept ID")
        self.accept.setObjectName("accept")
        self.accept.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.accept.setToolTip(
            "The query shows this individual (Enter while its image is compared)"
        )
        self.accept.clicked.connect(lambda: self.accepted.emit(self.k))
        self.remove_button = QPushButton("Remove ID")
        self.remove_button.setObjectName("remove")
        self.remove_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.remove_button.setToolTip(
            "Not this individual: marks it removed for this query "
            "(Delete while its image is compared)"
        )
        self.remove_button.clicked.connect(lambda: self.removed.emit(self.k))

        # The buttons under each other, so the heading has room for its ID
        buttons = QVBoxLayout()
        buttons.setSpacing(4)
        buttons.addWidget(self.accept)
        buttons.addWidget(self.remove_button)
        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(self.swatch)
        head.addWidget(self.heading, 1)
        head.addLayout(buttons)
        # A ring with its text for the images, and one for the matches
        below = QHBoxLayout()
        below.setSpacing(8)
        below.addWidget(self.images_ring)
        below.addWidget(self.images_info, 1)
        below.addSpacing(6)
        below.addWidget(self.matches_ring)
        below.addWidget(self.matches_info, 1)
        self._grid = QGridLayout()
        self._grid.setSpacing(THUMB_GAP)
        self._grid.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)
        layout.addLayout(head)
        layout.addLayout(below)
        # The other images of the ID: a line that opens them, and their grid
        self.more_button = QPushButton()
        self.more_button.setObjectName("more")
        self.more_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.more_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.more_button.clicked.connect(lambda: self.more_clicked.emit(self.k))
        self._unmatched_grid = QGridLayout()
        self._unmatched_grid.setSpacing(THUMB_GAP)
        self._unmatched_grid.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        # In place of the small images when the ID has none to compare
        self.no_images_info = QLabel(NO_OTHER_IMAGE)
        self.no_images_info.setWordWrap(True)
        self.no_images_info.hide()
        layout.addLayout(self._grid)
        layout.addWidget(self.no_images_info)
        layout.addWidget(self.more_button, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addLayout(self._unmatched_grid)
        layout.addWidget(self.accepted_mark, 0, Qt.AlignmentFlag.AlignRight)

        # Fades the card when another candidate is accepted or this one is
        # removed; off otherwise
        self._fade = QGraphicsOpacityEffect(self)
        self._fade.setOpacity(DIMMED_OPACITY)
        self._fade.setEnabled(False)
        self.setGraphicsEffect(self._fade)
        # Over the card of a removed candidate. It gets the parent of the
        # card once the card is in the window (_place_mark), and the clicks
        # go through it to the card.
        self._removed = False
        self.removed_mark = QLabel("REMOVED")
        self.removed_mark.setObjectName("removedMark")
        self.removed_mark.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.removed_mark.hide()

    @property
    def dimmed(self) -> bool:
        """The card is faded: another candidate is accepted, or this one is
        removed."""
        return self._fade.isEnabled()

    @property
    def is_removed(self) -> bool:
        """The candidate is removed from the screen for the open query."""
        return self._removed

    def _place_mark(self) -> None:
        """Show the REMOVED mark in the middle of a removed card, and hide
        it otherwise."""
        mark = self.removed_mark
        parent = self.parentWidget()
        if parent is None:
            return
        if mark.parentWidget() is not parent:
            mark.setParent(parent)
        show = self._removed and self.isVisibleTo(parent)
        if show:
            mark.adjustSize()
            mark.move(self.geometry().center() - mark.rect().center())
            mark.raise_()
        mark.setVisible(show)

    def moveEvent(self, event) -> None:
        super().moveEvent(event)
        self._place_mark()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place_mark()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._place_mark()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self._place_mark()

    def _set_nr_thumbs(self, nr_thumbs: int) -> None:
        while len(self.thumbs) < nr_thumbs:
            index = len(self.thumbs)
            thumb = Thumbnail(index, self)
            thumb.clicked.connect(lambda i: self.image_clicked.emit(self.k, i))
            self._grid.addWidget(thumb, index // THUMBS_PER_ROW, index % THUMBS_PER_ROW)
            self.thumbs.append(thumb)
        for index, thumb in enumerate(self.thumbs):
            thumb.setVisible(index < nr_thumbs)

    def _set_nr_unmatched_thumbs(self, nr_thumbs: int) -> None:
        while len(self.unmatched_thumbs) < nr_thumbs:
            j = len(self.unmatched_thumbs)
            thumb = Thumbnail(j, self)
            thumb.unmatched = True
            # Its index in images_of is set by show_candidate
            thumb.clicked.connect(lambda i: self.image_clicked.emit(self.k, i))
            self._unmatched_grid.addWidget(
                thumb, j // THUMBS_PER_ROW, j % THUMBS_PER_ROW
            )
            self.unmatched_thumbs.append(thumb)
        for j, thumb in enumerate(self.unmatched_thumbs):
            thumb.setVisible(j < nr_thumbs)

    @property
    def shown_thumbs(self) -> list[Thumbnail]:
        """The small images of the shown candidate: its voted ones, then its
        unmatched ones while they are shown."""
        return [
            thumb
            for thumb in self.thumbs + self.unmatched_thumbs
            if not thumb.isHidden()
        ]

    @property
    def expanded(self) -> bool:
        """The unmatched images are shown."""
        return any(not thumb.isHidden() for thumb in self.unmatched_thumbs)

    def thumb(self, index: int) -> Thumbnail | None:
        """The small image of image ``index`` of ``images_of`` (the voted
        images, then the unmatched ones); None if it is not on the card."""
        if index < self.nr_voted:
            return self.thumbs[index]
        j = index - self.nr_voted
        if 0 <= j < len(self.unmatched_thumbs):
            return self.unmatched_thumbs[j]
        return None

    def show_candidate(
        self,
        candidate: Candidate,
        pixmaps: list[QPixmap | None],
        missing: list[bool],
        counts: list[tuple[int, int]] | None,
        m: int,
        image_shares: list[int],
        match_shares: tuple[list[int], int] | None,
        selected_image: int | None,
        accepted: bool,
        dimmed: bool = False,
        unmatched: tuple[str, ...] = (),
        expanded: bool = False,
        removed: bool = False,
        own_share: int | None = None,
        current_id: bool = False,
        rank_text: str | None = None,
        retrieved: bool = True,
        acceptable: bool = True,
    ) -> None:
        """
        Args:
        - candidate: the candidate of this card
        - pixmaps: its images, in the order of ``Candidate.images``, then,
          with ``expanded``, its unmatched images; None for one that is not
          loaded yet or could not be loaded
        - missing: per image of ``pixmaps``, whether it could not be loaded
        - counts: per image, the matches of the query on it and how many of
          them are among the top M; None for a run without a matches file
        - m: the M of the review
        - image_shares: the voted database images of every candidate of the
          query, best first (this card's candidate is number ``k``)
        - match_shares: the top M matches on the images of every candidate,
          and how many top M matches the query has; None for a run without a
          matches file
        - selected_image: the image compared with the query, its position in
          ``pixmaps``; None if another candidate is selected
        - accepted: the decision of the query is this candidate
        - dimmed: the decision of the query is another candidate, so this
          card is faded
        - unmatched: the database images of its ID that got no votes from the
          query (session.unmatched_images)
        - expanded: they are shown, as one of them is compared
        - removed: the reviewer removed the candidate for the open query: the
          card is faded more, has the REMOVED mark, and its buttons are off
        - own_share: the place of the candidate in the two share lists;
          default ``k`` (session.card_shares)
        - current_id: the candidate is the query's current ID
        - rank_text: the place shown above the ID; default the place ``k``
        - retrieved: the candidate is one of the run folder; False for an
          extra card of an ID the run did not retrieve
        - acceptable: its Accept button works (session.can_accept)
        """
        own = self.k if own_share is None else own_share
        self.id_label.setText(candidate.id)
        self.rank.setText(candidate_rank(self.k) if rank_text is None else rank_text)
        self.current_id_mark.setVisible(current_id)
        self.accepted_mark.setVisible(accepted)
        selected = selected_image is not None
        state = "prediction" if self.k == 0 else "current" if selected else "other"
        on_light = state != "other"
        nr_images = len(candidate.images)
        nr_retrieved = sum(image_shares)
        if retrieved:
            self.images_info.setText(f"{nr_images} of {nr_retrieved} retrieved images")
        else:
            self.images_info.setText(
                f"{nr_images} image{'' if nr_images == 1 else 's'} with matches, "
                "not retrieved"
            )
        self.images_ring.show_shares(image_shares, own, nr_retrieved, on_light)
        self.images_ring.setToolTip(
            "The retrieved database images of the query, by candidate"
        )
        for widget in (self.matches_ring, self.matches_info):
            widget.setVisible(match_shares is not None)
        if match_shares is not None:
            per_candidate, nr_top = match_shares
            self.matches_info.setText(f"{per_candidate[own]} of top {nr_top} matches")
            self.matches_ring.show_shares(per_candidate, own, nr_top, on_light)
            self.matches_ring.setToolTip(
                f"The top {nr_top} matches of the query, by candidate; the open "
                "part is on other individuals"
            )

        self.nr_voted = nr_images
        self._set_nr_thumbs(nr_images)
        for index, path in enumerate(candidate.images):
            tooltip = Path(path).name
            count_text = ""
            if counts is not None:
                matches, top = counts[index]
                count_text = str(top)
                tooltip += f"\n{top} of top {m} matches, {matches} of all"
            self.thumbs[index].show_image(
                pixmaps[index],
                missing[index],
                count_text,
                index == selected_image,
                tooltip,
            )
        nr_unmatched = len(unmatched)
        self.no_images_info.setVisible(nr_images == 0 and nr_unmatched == 0)
        # Without voted images the unmatched ones are always shown
        self.more_button.setVisible(nr_unmatched > 0 and nr_images > 0)
        self.more_button.setText(
            f"{'−' if expanded else '+'}{nr_unmatched} unmatched database image"
            + ("" if nr_unmatched == 1 else "s")
        )
        self.more_button.setToolTip(
            "Hide the images of this individual that got no votes"
            if expanded
            else "Show the other images of this individual in the database, "
            "which got no votes from the query (Right past the last image)"
        )
        self._set_nr_unmatched_thumbs(nr_unmatched if expanded else 0)
        if expanded:
            for j, path in enumerate(unmatched):
                index = nr_images + j
                thumb = self.unmatched_thumbs[j]
                thumb.index = index
                thumb.show_image(
                    pixmaps[index],
                    missing[index],
                    "",
                    index == selected_image,
                    f"{Path(path).name}\nunmatched: no votes from the query",
                )
        style.set_state(self, "selected", "true" if selected else "false")
        style.set_state(self, "accepted", "true" if accepted else "false")
        self._removed = removed
        self._fade.setOpacity(REMOVED_OPACITY if removed else DIMMED_OPACITY)
        self._fade.setEnabled(dimmed or removed)
        self.accept.setEnabled(not removed and acceptable)
        self.accept.setToolTip(
            "The query shows this individual (Enter while its image is compared)"
            if acceptable
            else "Not a candidate of the run for this query: the decisions log "
            "takes only candidates"
        )
        self.remove_button.setEnabled(not removed)
        self.more_button.setEnabled(not removed)
        self._place_mark()
        for widget in (
            self,
            self.heading,
            self.rank,
            self.id_label,
            self.images_info,
            self.matches_info,
            self.no_images_info,
            self.accepted_mark,
            self.more_button,
            self.current_id_mark,
        ):
            style.set_state(widget, "state", state)

    def mousePressEvent(self, event) -> None:
        """A click beside the small images compares the image of this
        candidate that was compared last."""
        if event.button() == Qt.MouseButton.LeftButton:
            self.image_clicked.emit(self.k, -1)
