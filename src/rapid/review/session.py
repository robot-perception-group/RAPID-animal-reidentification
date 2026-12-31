"""
session.py - the state of a review, without a GUI toolkit.

A ReviewSession is what the review screen shows and changes: which query is
open, which database image is compared with it (one image of one candidate
is always selected), whether the matches are connected by lines, whether the
keypoints are marked, which images are shown, M, and the decisions. The
screen only draws it and passes the clicks and keys on, so the behaviour is
tested here without a window.

- The queue has the identified queries of the run (the others cannot get a
  decision), the lowest confidence first (a FalseTagFinder run: the highest
  first, see below); a query without a confidence comes before all of them.
  An optional threshold keeps only the queries below it.
- A session starts on the first query of the queue that has no decision yet,
  so opening a run folder again resumes the review.
- Every action is written to the decisions log at once (decisions.py).
- The images of the open query are kept, so a change of M or of the
  selection only redraws the match view. Three kinds of image can be shown
  (IMAGE_MODES): in colour at the size of the preprocessed images
  (img_processing.load_color, the default), the preprocessed images RAPID
  found the keypoints on (img_processing.preproc), and the image files as
  they are (img_processing.load_img). The small images of the candidates are
  always the colour ones.
- Besides its voted images, a candidate has its unmatched images: the other
  database images of its ID, from the database bundle.
  The arrows go round both: the voted ones first, then the unmatched ones.
  A candidate's unmatched images are on the screen ("expanded") only while
  one of them is compared with the query.
- Every query of the queue has a review status (QUERY_STATUSES): not
  reviewed, or its decision, with an accepted ID split into the prediction
  and another candidate. ``status_counts`` counts them for the
  statistics of the screen.
- A query can have a current ID: its label in the run folder, if the review
  trusts it. A label from a label table is trusted; a
  label from the filename only if it is an ID of the database, as a camera's
  filename like IMG_0001_a.jpg gives the "ID" IMG. ``current_id`` compares it
  with the candidates of the query. When it is not among the shown
  candidates, but is in the database, it gets a card of its own after them
  (the extra card): its images with matches first, then its other images.
  Accepting the extra card of an ID the run did not retrieve keeps the label:
  the decision is "keep", not "accept", as the prediction was
  wrong, so it has a status of its own (QUERY_KEPT).
  ``accuracy`` counts how many queries of the queue have their current ID as
  the prediction (top 1) and among the shown candidates (top N).
- ``undo`` takes back the last change: a decision,
  a removal or restore of candidates, or a setting (lines, keypoints, image
  mode, M, the number of candidates, the threshold). Moving between queries,
  candidates and images is not a change. Undoing a decision opens its query
  and writes its earlier decision again, or "clear" if it had none. A removal
  is only taken back while its query is open.
- A removed candidate ("not this one") is written to the log of the removed
  candidates (decisions.record_rejection) and stays removed when its query is
  opened again, so "Search again" can leave it out.
- A FalseTagFinder run has the database images as queries, with
  their current label. Its queue has only the images whose prediction is not
  their label, without the ones a reviewer confirmed in an earlier round with
  the same prediction (``ReviewRun.confirmed``). Besides accept (relabel to
  the candidate), new and unsure it has three decisions of its own: keep the
  label, merge the current ID with a candidate, and remove the image from the
  database (FTF_QUERY_STATUSES).
- The queue of a FalseTagFinder run is grouped by confused pair: the
  mismatches between the same two IDs, in either direction (label A
  predicted as B, or B as A), are next to each other, the largest group
  first. Within a group, the images the other mismatches were predicted
  from come first, then the highest confidence: a confident
  mismatch is the likelier wrong label, while a low confidence is more often
  RAPID's own error. That image is often the wrong label (a wrong ID pulls
  others to it), but in a split ID it is the right one: the order only puts
  the related flags together.
- One wrong label flags more images than its own: other images are predicted
  as its wrong ID because they look like it. Once a decision changes the
  label of an image (relabel, new, merge, remove), every undecided mismatch
  whose prediction came from that image (its predicted ID's image with the
  most votes) or whose own ID was merged gets the status QUERY_DEPENDS,
  "check next round", with ``dependency`` saying why. Its prediction is out
  of date: the next round searches it again with the corrected labels. Going
  to the next query without a decision skips it; it can still be decided.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from rapid.modules.img_processing import load_color, load_img, preproc
from rapid.modules.labels import is_labelled
from rapid.review.decisions import (
    ACTION_ACCEPT,
    ACTION_CLEAR,
    ACTION_KEEP,
    ACTION_MERGE,
    ACTION_NEW,
    ACTION_REMOVE,
    ACTION_UNSURE,
    FTF_PROGRAM,
    Decision,
    read_decisions,
    read_rejections,
    record_decision,
    record_rejection,
)
from rapid.review.match_rendering import (
    DEFAULT_SCALE,
    MatchView,
    candidate_color,
    matches_per_image,
    render_matches,
    top_matches,
)
from rapid.review.records import Candidate, ReviewRecord, ReviewRun

# Candidates shown per query at the start; a run writes topN_ids_match (10 by
# default), the rest can be shown on the review screen
DEFAULT_CANDIDATES = 5
# Matches drawn at the start: all of a query at the default nr_kps (150). The
# reviewer lowers M, or switches the lines off, to see less.
DEFAULT_M = 150

# What the match view shows the query and the database image as
IMAGE_COLOUR = "colour"  # load_color, enlarged: the default
IMAGE_PREPROCESSED = "preprocessed"  # preproc: what RAPID found the keypoints on
IMAGE_ORIGINAL = "original"  # the files as they are
IMAGE_MODES = (IMAGE_COLOUR, IMAGE_PREPROCESSED, IMAGE_ORIGINAL)

# The review status of a query of the queue
QUERY_ACCEPTED = "accepted"  # the prediction was accepted
QUERY_OTHER = "other candidate"  # another candidate was accepted
# Its current ID was kept: the run did not retrieve it
QUERY_KEPT = "label kept (not retrieved)"
QUERY_NEW = "new individual"
QUERY_UNSURE = "unsure"
QUERY_NOT_REVIEWED = "not reviewed"
QUERY_STATUSES = (
    QUERY_ACCEPTED,
    QUERY_OTHER,
    QUERY_KEPT,
    QUERY_NEW,
    QUERY_UNSURE,
    QUERY_NOT_REVIEWED,
)
# The review status of a database image of a FalseTagFinder run
QUERY_KEEP = "label correct"
QUERY_RELABELLED = "relabelled"
QUERY_MERGED = "IDs merged"
QUERY_REMOVED = "removed from database"
# Undecided, but its prediction came from an image whose label a decision
# changed: the next round searches it again
QUERY_DEPENDS = "check next round"
FTF_QUERY_STATUSES = (
    QUERY_KEEP,
    QUERY_RELABELLED,
    QUERY_MERGED,
    QUERY_NEW,
    QUERY_REMOVED,
    QUERY_UNSURE,
    QUERY_DEPENDS,
    QUERY_NOT_REVIEWED,
)

# The query's current ID compared with its candidates (CurrentId.result)
CURRENT_CORRECT = "correct"  # it is the prediction
CURRENT_CANDIDATE = "candidate"  # it is another candidate of the run folder
CURRENT_NOT_RETRIEVED = "not retrieved"  # in the database, not a candidate
CURRENT_NOT_IN_DATABASE = "not in database"  # a new individual for the run


@dataclass(frozen=True)
class Dependency:
    """Why the prediction of an undecided mismatch is out of date
    (FalseTagFinder)."""

    image: str  # the image whose label changed
    new_id: str  # its label after the decisions; "" if it is removed
    decided_on: str  # the image the decision was made on
    own_label: bool  # the mismatch's own ID was merged, not its prediction

    @property
    def text(self) -> str:
        if self.own_label:
            return (
                f"its ID was merged into {self.new_id} (decided on {self.decided_on})"
            )
        change = (
            "now removed" if not self.new_id else f"now relabelled to {self.new_id}"
        )
        return f"predicted from {self.image}, {change}"


def confused_pair(record: ReviewRecord) -> tuple[str, str]:
    """The two IDs of a mismatch (its label and its prediction), sorted, so
    that both directions give the same pair."""
    return tuple(sorted((record.query_id, record.predicted_id)))


@dataclass(frozen=True)
class CurrentId:
    """The current ID of a query, compared with its candidates."""

    id: str
    result: str  # one of the CURRENT_* values
    # Its place among the candidates of the run folder (0: the prediction);
    # None if it is not one of them
    rank: int | None


@dataclass(frozen=True)
class QueueAccuracy:
    """How the predictions of the queue compare with the current IDs."""

    nr_labelled: int  # queries with a current ID that is in the database
    top1: int  # of them: the current ID is the prediction
    top_n: int  # of them: the current ID is among the first ``n`` candidates
    n: int
    # Queries with a current ID that is not in the database: not counted
    nr_not_in_database: int


# The kinds of change ``undo`` takes back
UNDO_DECISION = "decision"
UNDO_REMOVED = "removed"
UNDO_SETTING = "setting"
# The settings, by their setter (set_<name>), and how undo names them
SETTING_NAMES = {
    "lines": "matches on / off",
    "keypoints": "keypoints on / off",
    "image_mode": "images shown",
    "m": "matches shown (M)",
    "nr_candidates": "number of candidates",
    "threshold": "confidence filter",
}
# Settings whose changes in a row are one change: a slider or a number box
# gives many values on the way
_MERGED_SETTINGS = {"m", "threshold"}


def _has_confidence(record: ReviewRecord) -> bool:
    return not math.isnan(record.confidence)


class ReviewSession:
    """The review of one loaded run folder."""

    def __init__(
        self,
        run: ReviewRun,
        nr_candidates: int = DEFAULT_CANDIDATES,
        threshold: float | None = None,
        m: int = DEFAULT_M,
        load_image: Callable[[str], np.ndarray] = load_color,
        load_preprocessed: Callable[[str], np.ndarray] = preproc,
        load_original: Callable[[str], np.ndarray] = load_img,
    ):
        """
        Args:
        - run: the loaded run folder (records.load_run)
        - nr_candidates: how many candidates of a query are shown, 1 or more
        - threshold: only queries with a confidence below it are in the queue;
          None for all
        - m: only the M smallest-distance matches of a query are drawn
        - load_image: path -> image at the size of the preprocessed one
          (the keypoints are in its coordinates); the tests give their own
        - load_preprocessed, load_original: the same for the two other
          image modes (IMAGE_PREPROCESSED, IMAGE_ORIGINAL)

        Raises ValueError if ``nr_candidates`` is below 1, and what
        ``read_decisions`` raises for a decisions log that does not fit.
        """
        if nr_candidates < 1:
            raise ValueError(f"nr_candidates {nr_candidates}: at least 1 is shown")
        self.run = run
        self.nr_candidates = nr_candidates
        self.m = max(1, m)
        # Whether the matches of the shown pair are connected by lines
        self.lines = True
        # Whether the keypoints are marked on the images
        self.keypoints = True
        # Which images the match view shows (IMAGE_MODES)
        self.image_mode = IMAGE_COLOUR
        self._loaders = {
            IMAGE_COLOUR: load_image,
            IMAGE_PREPROCESSED: load_preprocessed,
            IMAGE_ORIGINAL: load_original,
        }
        self.decisions: dict[str, Decision] = read_decisions(run)
        # FalseTagFinder: {image: (label after the decisions, decided on)} of
        # the images a decision relabels; None until asked for again
        self._changes: dict[str, tuple[str, str]] | None = None
        # The record of every database image, by its image ID and its path
        self._records_by_name = {r.query_image: r for r in run.records}
        self._records_by_name.update({r.query_path: r for r in run.records})
        # The removed candidates of every query, by their ID
        self._rejected: dict[str, set[str]] = {
            q: set(ids) for q, ids in read_rejections(run).items()
        }
        # Queries that cannot get a decision, per status
        self.not_reviewed = Counter(
            r.status for r in run.records if not r.needs_decision
        )

        self.threshold: float | None = None
        self.queue: tuple[ReviewRecord, ...] = ()
        self.position = 0
        # The shown candidate whose image is compared with the query; None
        # only if no candidate is shown
        self.selected: int | None = None
        # The shown candidates the reviewer took off the screen for the open
        # query (their positions in ``candidates``)
        self.removed: set[int] = set()
        self._image_index: list[int] = []
        # The unmatched images of the open query's candidates, by their ID
        self._unmatched: dict[str, tuple[str, ...]] = {}
        # The extra card of the open query, by nr_candidates (None: none)
        self._extra: dict[int, Candidate | None] = {}
        self._images: dict[tuple[str, str, str], np.ndarray] = {}
        # What undo takes back, the last change last: (kind, what, the value
        # before). Kept from the start of the session only.
        self.undo_steps: list[tuple[str, object, object]] = []
        self._recording = False
        self.set_threshold(threshold)
        self._recording = True

    # ------------------------------------------------------------------
    # The queue
    # ------------------------------------------------------------------

    @property
    def is_ftf(self) -> bool:
        """The run is a FalseTagFinder run: its queries are database images."""
        return self.run.program == FTF_PROGRAM

    @property
    def statuses(self) -> tuple[str, ...]:
        """The review statuses of this kind of run, in their order."""
        return FTF_QUERY_STATUSES if self.is_ftf else QUERY_STATUSES

    def _in_review(self, record: ReviewRecord) -> bool:
        """The query can be in the queue: identified and, in a FalseTagFinder
        run, predicted as another ID than its label and not confirmed with
        this prediction in an earlier round."""
        if not record.needs_decision:
            return False
        if not self.is_ftf:
            return True
        if record.predicted_id == record.query_id:
            return False
        confirmed = self.run.confirmed.get(record.query_image)
        return confirmed != (record.query_id, record.predicted_id)

    @property
    def nr_confirmed(self) -> int:
        """FalseTagFinder: the mismatches left out of the queue, as their label
        was confirmed in an earlier round with the same prediction."""
        if not self.is_ftf:
            return 0
        return sum(
            r.needs_decision
            and r.predicted_id != r.query_id
            and self.run.confirmed.get(r.query_image) == (r.query_id, r.predicted_id)
            for r in self.run.records
        )

    def set_threshold(self, threshold: float | None) -> None:
        """
        Keep only the queries with a confidence below ``threshold`` in the
        queue (None: all). A query without a confidence always stays. The open
        query stays open if it is still in the queue; otherwise the first
        query without a decision is opened.
        """
        self._remember("threshold", self.threshold, threshold)
        current = self.record
        records = [r for r in self.run.records if self._in_review(r)]
        if threshold is not None:
            records = [
                r for r in records if not _has_confidence(r) or r.confidence < threshold
            ]
        # Lowest confidence first: the likelier wrong prediction of a query.
        # FalseTagFinder: highest first, the likelier wrong label.
        # Stable: queries with the same confidence stay in the file's order
        sign = -1 if self.is_ftf else 1
        records.sort(
            key=lambda r: (
                _has_confidence(r),
                sign * r.confidence if _has_confidence(r) else 0,
            )
        )
        if self.is_ftf:
            records = self._by_confused_pair(records)
        self.threshold = threshold
        self.queue = tuple(records)
        if current is not None and current in self.queue:
            # The same query: what is shown of it stays as it is
            self.position = self.queue.index(current)
            return
        self.position = 0
        self._open()
        if self.is_decided:
            self.next_undecided()

    def _top_image(self, record: ReviewRecord) -> str | None:
        """The image ID of the predicted ID's image with the most votes; None
        if the run did not write it."""
        if not record.candidates or not record.candidates[0].images:
            return None
        top = self._records_by_name.get(record.candidates[0].images[0])
        return None if top is None else top.query_image

    def _by_confused_pair(self, records: list[ReviewRecord]) -> list[ReviewRecord]:
        """FalseTagFinder: the mismatches grouped by confused pair, the
        largest group first (a tie: the group whose first mismatch comes
        first now). Within a group, first the images the most other
        mismatches of the group were predicted from, then the order now."""
        groups: dict[tuple[str, str], list[ReviewRecord]] = {}
        for record in records:
            groups.setdefault(confused_pair(record), []).append(record)
        ordered = []
        for group in sorted(groups.values(), key=len, reverse=True):
            tops = Counter(self._top_image(r) for r in group)
            ordered.extend(
                sorted(group, key=lambda r: -tops[r.query_image])  # stable
            )
        return ordered

    def pair_text(self, record: ReviewRecord) -> str:
        """FalseTagFinder: the confused pair of a mismatch and its place in
        the group, e.g. "A ↔ B · 2 of 3"; "" in another run."""
        if not self.is_ftf:
            return ""
        pair = confused_pair(record)
        group = [r for r in self.queue if confused_pair(r) == pair]
        place = next((i for i, r in enumerate(group) if r is record), None)
        where = "" if place is None else f" · {place + 1} of {len(group)}"
        return f"{pair[0]} ↔ {pair[1]}{where}"

    def groups(self) -> list[int]:
        """FalseTagFinder: one number per query of the queue, the same for
        the queries of one confused pair (0, 1, 2, ... down the queue); one
        group per query in another run."""
        numbers: dict[object, int] = {}
        keys = (
            [confused_pair(r) for r in self.queue]
            if self.is_ftf
            else range(len(self.queue))
        )
        return [numbers.setdefault(key, len(numbers)) for key in keys]

    def _label_changes(self) -> dict[str, tuple[str, str]]:
        """FalseTagFinder: {image: (label after the decisions, the image the
        decision was made on)} of every image whose label a decision changes;
        "" for a removed image. A merge of ID A into B changes every image of
        A; a decision on the image itself comes before a merge."""
        if self._changes is not None:
            return self._changes
        labels = {r.query_image: r.query_id for r in self.run.records}
        merges: dict[str, tuple[str, str]] = {}
        for image, decision in self.decisions.items():
            if decision.action == ACTION_MERGE and image in labels:
                merges[labels[image]] = (decision.chosen_id, image)
        changes = {}
        for image, label in labels.items():
            target, source, seen = label, "", {label}
            # A -> B -> C gives C; a circle stops where it closes
            while target in merges and merges[target][0] not in seen:
                target, source = merges[target]
                seen.add(target)
            decision = self.decisions.get(image)
            if decision is not None and decision.action in (ACTION_ACCEPT, ACTION_NEW):
                target, source = decision.chosen_id, image
            elif decision is not None and decision.action == ACTION_REMOVE:
                target, source = "", image
            if target != label:
                changes[image] = (target, source)
        self._changes = changes
        return changes

    def dependency(self, record: ReviewRecord | None) -> Dependency | None:
        """FalseTagFinder: why the prediction of an undecided mismatch is out
        of date after the decisions on other images; None if it is not (or
        the query has a decision, or the run is not FalseTagFinder)."""
        if record is None or not self.is_ftf or record.query_image in self.decisions:
            return None
        changes = self._label_changes()
        own = changes.get(record.query_image)
        if own is not None and own[1] != record.query_image:
            return Dependency(record.query_image, own[0], own[1], own_label=True)
        top = self._top_image(record)
        if top is not None and top != record.query_image and top in changes:
            new_id, decided_on = changes[top]
            return Dependency(top, new_id, decided_on, own_label=False)
        return None

    @property
    def nr_depending(self) -> int:
        """FalseTagFinder: the undecided mismatches of the queue whose
        prediction is out of date (QUERY_DEPENDS)."""
        return sum(self.dependency(r) is not None for r in self.queue)

    @property
    def record(self) -> ReviewRecord | None:
        """The open query; None if the queue is empty."""
        return self.queue[self.position] if self.queue else None

    def go_to(self, position: int) -> bool:
        """Open the query at ``position`` of the queue (kept inside the
        queue). Returns False if that query is already open."""
        if not self.queue:
            return False
        position = min(max(position, 0), len(self.queue) - 1)
        if position == self.position:
            return False
        self.position = position
        self._open()
        return True

    def next(self) -> bool:
        return self.go_to(self.position + 1)

    def previous(self) -> bool:
        return self.go_to(self.position - 1)

    def next_undecided(self) -> bool:
        """Open the next query without a decision: the first one after the
        open query, or else the first one before it. A FalseTagFinder
        mismatch whose prediction is out of date (``dependency``) is skipped.
        Returns False, and stays, if no such query is left."""
        order = [*range(self.position + 1, len(self.queue)), *range(self.position)]
        for position in order:
            record = self.queue[position]
            if record.query_image not in self.decisions and (
                self.dependency(record) is None
            ):
                return self.go_to(position)
        return False

    def _open(self) -> None:
        """Reset what is shown of the open query: the prediction's image with
        the most votes is selected."""
        self._extra = {}
        self._image_index = [0] * len(self.candidates)
        self.removed = self._removed_of_record()
        # The removals of the query that was open cannot be taken back
        self.undo_steps = [s for s in self.undo_steps if s[0] != UNDO_REMOVED]
        self.selected = self._first_on_screen()
        self._images = {}
        self._unmatched = {}

    def _removed_of_record(self) -> set[int]:
        """The shown candidates of the open query that the log of the removed
        candidates has."""
        if self.record is None:
            return set()
        rejected = self._rejected.get(self.record.query_image, set())
        return {k for k, c in enumerate(self.candidates) if c.id in rejected}

    def _set_removed(self, removed: set[int]) -> None:
        """Make ``removed`` the removed candidates of the open query, and write
        the change to the log of the removed candidates."""
        query = self.record.query_image
        rejected = self._rejected.setdefault(query, set())
        for k in removed - self.removed:
            candidate_id = self.candidates[k].id
            record_rejection(self.run, query, candidate_id, rejected=True)
            rejected.add(candidate_id)
        for k in self.removed - removed:
            candidate_id = self.candidates[k].id
            record_rejection(self.run, query, candidate_id, rejected=False)
            rejected.discard(candidate_id)
        self.removed = set(removed)

    # ------------------------------------------------------------------
    # What is shown of the open query
    # ------------------------------------------------------------------

    @property
    def candidates(self) -> tuple[Candidate, ...]:
        """The shown candidates of the open query, best first: the first
        ``nr_candidates`` ones, then the extra card of its current ID if it
        has one (``extra_index``). A candidate without a database image
        cannot be shown and is left out."""
        if self.record is None:
            return ()
        extra = self._extra_candidate()
        return self._ranked() + (() if extra is None else (extra,))

    def _ranked(self) -> tuple[Candidate, ...]:
        """The first ``nr_candidates`` candidates of the open query that
        have a database image."""
        return tuple(
            c for c in self.record.candidates[: self.nr_candidates] if c.images
        )

    @property
    def extra_index(self) -> int | None:
        """The place of the extra card in ``candidates`` (the last one);
        None if the open query has none."""
        if self.record is None or self._extra_candidate() is None:
            return None
        return len(self.candidates) - 1

    def _extra_candidate(self) -> Candidate | None:
        """The extra card of the open query: its current ID when that is
        in the database but not among the shown candidates. A candidate of
        the run folder after the shown ones keeps its voted images; another
        ID gets its database images with matches of the query, most matches
        first (no weight: the run gave it none). It has no image to compare
        when the query is the only database image of the ID, and there is no
        card when the images of the ID are not known."""
        if self.nr_candidates not in self._extra:
            self._extra[self.nr_candidates] = self._find_extra()
        return self._extra[self.nr_candidates]

    def _find_extra(self) -> Candidate | None:
        record = self.record
        check = self.current_id(record)
        if check is None or check.result == CURRENT_NOT_IN_DATABASE:
            return None
        if any(c.id == check.id for c in self._ranked()):
            return None
        if check.rank is not None:
            candidate = record.candidates[check.rank]
        else:
            images: tuple[str, ...] = ()
            if record.matches is not None and not record.matches.empty:
                rows = record.matches[record.matches["db_id"] == check.id]
                per_image = rows.groupby("db_path", sort=False).size()
                images = tuple(
                    per_image.sort_values(ascending=False, kind="stable").index
                )
            candidate = Candidate(id=check.id, weight=math.nan, images=images)
        if not candidate.images and not (self.run.id_images or {}).get(check.id):
            return None
        return candidate

    @property
    def max_nr_candidates(self) -> int:
        """The most candidates a query of the run has (at least 1): a larger
        ``nr_candidates`` shows nothing more."""
        return max([1] + [len(r.candidates) for r in self.run.records])

    def set_nr_candidates(self, nr_candidates: int) -> None:
        """Show the first ``nr_candidates`` candidates of a query. The
        selection stays if its candidate is still shown; otherwise the
        prediction is selected. Raises ValueError below 1."""
        if nr_candidates < 1:
            raise ValueError(f"nr_candidates {nr_candidates}: at least 1 is shown")
        self._remember("nr_candidates", self.nr_candidates, nr_candidates)
        # The extra card is another card after the change: what was shown
        # of it does not stay
        old_extra = self.extra_index
        old_ids = [c.id for c in self.candidates]
        if old_extra is not None:
            self._image_index[old_extra] = 0
            if self.selected == old_extra:
                self.selected = None
        self.nr_candidates = nr_candidates
        nr_shown = len(self.candidates)
        self._image_index = (self._image_index + [0] * nr_shown)[:nr_shown]
        # With fewer candidates the extra card can take the place of another
        # one, whose image and selection are not its own
        extra = self.extra_index
        if extra is not None and old_ids[extra : extra + 1] != [
            self.candidates[extra].id
        ]:
            self._image_index[extra] = 0
            if self.selected == extra:
                self.selected = None
        # The removed IDs stay removed, wherever their cards are now
        self.removed = self._removed_of_record()
        if self.selected is None or not self.can_select(self.selected):
            self.selected = self._first_on_screen()

    def _first_on_screen(self) -> int | None:
        """The best shown candidate that can be selected; None if none can."""
        for k in range(len(self.candidates)):
            if self.can_select(k):
                return k
        return None

    def can_select(self, k: int) -> bool:
        """The shown candidate ``k`` can be compared with the query: it is
        not removed and has a database image. The extra card has none when
        the query is the only database image of its current ID."""
        return (
            0 <= k < len(self.candidates)
            and k not in self.removed
            and bool(self.images_of(k))
        )

    def remove(self, k: int) -> None:
        """Take the shown candidate ``k`` off the screen for the open query:
        the reviewer has ruled it out ("not this one"). It is written to the
        log of the removed candidates and stays removed until ``restore``.
        If it was selected, the best candidate left is selected. A ``k`` that
        is not shown is ignored."""
        if not 0 <= k < len(self.candidates) or k in self.removed:
            return
        self._remember_removed()
        self._set_removed(self.removed | {k})
        if self.selected == k:
            self.selected = self._first_on_screen()

    def restore(self) -> None:
        """Put the removed candidates back on the screen."""
        if not self.removed:
            return
        self._remember_removed()
        self._set_removed(set())
        if self.selected is None:
            self.selected = self._first_on_screen()

    def removed_ids(self, record: ReviewRecord) -> tuple[str, ...]:
        """The removed candidates of a query, by their ID, sorted."""
        return tuple(sorted(self._rejected.get(record.query_image, ())))

    @property
    def nr_retrieved_images(self) -> int:
        """How many database images got votes from the open query, over all
        its candidates in the run folder (shown or not)."""
        if self.record is None:
            return 0
        return sum(len(c.images) for c in self.record.candidates)

    def unmatched_images(self, k: int) -> tuple[str, ...]:
        """The database images of the shown candidate ``k`` that got no votes
        from the open query: the other images of its ID in the database
        bundle, sorted, relative to the database image folder. Empty if the
        bundle is not on this computer. The query itself is left out when it
        is in the database image folder (a FalseTagFinder run)."""
        candidate = self.candidates[k]
        if candidate.id not in self._unmatched:
            id_images = self.run.id_images or {}
            voted = set(candidate.images)
            if Path(self.run.query_folder) == Path(self.run.db_folder):
                voted.add(self.record.query_path)
            self._unmatched[candidate.id] = tuple(
                path for path in id_images.get(candidate.id, ()) if path not in voted
            )
        return self._unmatched[candidate.id]

    def images_of(self, k: int) -> tuple[str, ...]:
        """Every image of the shown candidate ``k`` the arrows go through:
        its voted images (``Candidate.images``), then its unmatched ones."""
        return self.candidates[k].images + self.unmatched_images(k)

    def expanded(self, k: int) -> bool:
        """The unmatched images of the shown candidate ``k`` are on the
        screen: one of them is compared with the query. A candidate without
        voted images (an extra card) always shows them."""
        if not self.candidates[k].images:
            return True
        return self.selected == k and self._image_index[k] >= len(
            self.candidates[k].images
        )

    @property
    def image_index(self) -> tuple[int, ...]:
        """The image of every shown candidate that is compared when the
        candidate is selected: its position in ``images_of`` (0: the one with
        the most votes)."""
        return tuple(self._image_index)

    @property
    def selected_image(self) -> str | None:
        """The database image compared with the query, as its path relative
        to the database image folder; None if no candidate is shown."""
        if self.selected is None:
            return None
        return self.images_of(self.selected)[self._image_index[self.selected]]

    def select(self, k: int) -> None:
        """Select the shown candidate ``k`` (0 is the prediction), with the
        image of it that was compared last. A ``k`` that cannot be selected
        (``can_select``) is ignored."""
        if self.can_select(k):
            self.selected = k

    def select_next(self, step: int) -> None:
        """Select the next shown candidate down the list (``step`` 1) or up
        it (``step`` -1), with the image of it that was compared last. One
        that cannot be selected is skipped; at the ends the selection stays."""
        if self.selected is None:
            return
        k = self.selected + step
        while 0 <= k < len(self.candidates):
            if self.can_select(k):
                self.selected = k
                return
            k += step

    def select_image(self, k: int, i: int) -> None:
        """Compare the query with image ``i`` (its position in ``images_of``:
        the unmatched images come after the voted ones) of the shown
        candidate ``k``. A ``k`` or ``i`` that is not there, and a removed
        ``k``, is ignored."""
        if k in self.removed:
            return
        if 0 <= k < len(self.candidates) and 0 <= i < len(self.images_of(k)):
            self._image_index[k] = i
            self.selected = k

    def flip(self, step: int) -> None:
        """Compare another database image of the selected candidate:
        ``step`` images further in ``images_of`` (its voted images, then its
        unmatched ones), going round at both ends."""
        if self.selected is None:
            return
        k = self.selected
        nr_images = len(self.images_of(k))
        self._image_index[k] = (self._image_index[k] + step) % nr_images

    def set_lines(self, lines: bool) -> None:
        """Connect the matches of the shown pair by lines in the colour of
        their distance, or leave the lines out (the marks do not change)."""
        self._remember("lines", self.lines, lines)
        self.lines = lines

    def set_keypoints(self, keypoints: bool) -> None:
        """Mark the keypoints on the images, in the colour of their
        candidate, or leave them out (the lines are drawn either way)."""
        self._remember("keypoints", self.keypoints, keypoints)
        self.keypoints = keypoints

    def set_image_mode(self, mode: str) -> None:
        """Show the query and the database image as ``mode``, one of
        IMAGE_MODES. Raises ValueError for another one."""
        if mode not in IMAGE_MODES:
            raise ValueError(f"image mode {mode!r}: one of {', '.join(IMAGE_MODES)}")
        self._remember("image_mode", self.image_mode, mode)
        self.image_mode = mode

    @property
    def max_m(self) -> int:
        """The number of matches of the open query (0 without a matches
        file): a larger M draws nothing more."""
        record = self.record
        if record is None or record.matches is None:
            return 0
        return len(record.matches)

    def set_m(self, m: int) -> None:
        self._remember("m", self.m, max(1, m))
        self.m = max(1, m)

    def view_settings(self) -> dict:
        """How the pair is shown: the images, the keypoints, the lines and M.
        The GUI remembers it for the next review."""
        return {
            "image_mode": self.image_mode,
            "keypoints": self.keypoints,
            "lines": self.lines,
            "m": self.m,
        }

    def restore_view(self, view: dict) -> None:
        """Show the pair as an earlier review did (``view``, as
        ``view_settings()`` gave it). A value that does not fit is left out;
        nothing can be undone."""
        if not isinstance(view, dict):
            return
        if view.get("image_mode") in IMAGE_MODES:
            self.image_mode = view["image_mode"]
        for key in ("keypoints", "lines"):
            if isinstance(view.get(key), bool):
                setattr(self, key, view[key])
        m = view.get("m")
        if isinstance(m, int) and not isinstance(m, bool) and m >= 1:
            self.m = m

    def image_counts(self) -> list[list[tuple[int, int]]] | None:
        """For every image of every shown candidate (in the order of
        ``Candidate.images``): how many matches of the query are on it, and
        how many of them are among the top M. None if the run has no matches
        file."""
        record = self.record
        if record is None or record.matches is None:
            return None
        table = matches_per_image(record, self.m).set_index("db_path")
        return [
            [
                (int(table.at[path, "matches"]), int(table.at[path, "top_matches"]))
                if path in table.index
                else (0, 0)
                for path in candidate.images
            ]
            for candidate in self.candidates
        ]

    def image_shares(self) -> list[int]:
        """How the database images that got votes from the open query are
        shared among its candidates: the number of voted images of every
        candidate of the run folder that has one, best first. The shown
        candidates are the first ones of the list; the sum is
        ``nr_retrieved_images``."""
        if self.record is None:
            return []
        return [len(c.images) for c in self.record.candidates if c.images]

    def match_shares(self) -> tuple[list[int], int] | None:
        """How the top M matches of the open query are shared among its
        candidates: the number of them on the voted images of every candidate
        (in the order of ``image_shares``), and the number of top M matches
        there are. The rest of them are on images of other individuals. None
        if the run has no matches file."""
        record = self.record
        if record is None or record.matches is None:
            return None
        top = matches_per_image(record, self.m).set_index("db_path")["top_matches"]
        per_candidate = [
            int(top.reindex(list(c.images), fill_value=0).sum())
            for c in record.candidates
            if c.images
        ]
        return per_candidate, int(top.sum())

    def card_shares(
        self, k: int
    ) -> tuple[list[int], tuple[list[int], int] | None, int]:
        """The ``image_shares`` and ``match_shares`` the card of the shown
        candidate ``k`` draws, and the place of its candidate in them. An
        extra card whose ID is no candidate of the run folder is added at
        the end of both lists."""
        image_shares = self.image_shares()
        match_shares = self.match_shares()
        candidate = self.candidates[k]
        if k != self.extra_index:
            return image_shares, match_shares, k
        record = self.record
        with_images = [c for c in record.candidates if c.images]
        if candidate in with_images:
            return image_shares, match_shares, with_images.index(candidate)
        image_shares = image_shares + [len(candidate.images)]
        if match_shares is not None:
            top = matches_per_image(record, self.m).set_index("db_path")
            on_it = int(
                top["top_matches"].reindex(list(candidate.images), fill_value=0).sum()
            )
            match_shares = (match_shares[0] + [on_it], match_shares[1])
        return image_shares, match_shares, len(image_shares) - 1

    def candidate_colors(self) -> dict[str, str]:
        """The colour of every shown candidate that is not removed, by its ID
        (RGB hex, match_rendering.candidate_color of its place). A match on
        another individual is drawn grey."""
        return {
            candidate.id: candidate_color(k)
            for k, candidate in enumerate(self.candidates)
            if k not in self.removed
        }

    def distances(self) -> tuple[np.ndarray, float] | None:
        """The match distances of the open query, all of them, and the
        largest one among the top M (the limit of what is drawn). None if
        there is no query, no matches file or no match."""
        record = self.record
        if record is None or record.matches is None or record.matches.empty:
            return None
        distance = record.matches["distance"].to_numpy(dtype=np.float64)
        return distance, float(top_matches(record, self.m)["distance"].max())

    def _image(self, folder: Path, path: str, mode: str = IMAGE_COLOUR) -> np.ndarray:
        key = (mode, str(folder), path)
        if key not in self._images:
            self._images[key] = self._loaders[mode](str(Path(folder) / path))
        return self._images[key]

    def db_image(self, path: str) -> np.ndarray:
        """A database image of the open query (a path of
        ``images_of``), loaded once per query. The screen makes the
        small images of the candidates from it.

        Raises what the image loader raises for an image that is not in its
        folder or cannot be read."""
        return self._image(self.run.db_folder, path)

    def view(self, scale: int = DEFAULT_SCALE) -> MatchView:
        """
        The match view of the open query (match_rendering.render_matches):
        the query and the selected database image side by side, as
        ``image_mode``, with the top M matches of the query. With
        ``keypoints`` they are marked in the colour of their candidate
        (``candidate_colors``); with ``lines`` the view gives the matches
        between the two as lines in the colour of their distance
        (``MatchView.lines``), for the screen to draw. With neither the two
        images are plain. Without a shown candidate the query stands alone.

        Raises ValueError if the queue is empty, and what the image loader
        raises for an image that is not in its folder or cannot be read.
        """
        record = self.record
        if record is None:
            raise ValueError("No query is open: the queue is empty")
        mode = self.image_mode
        query_img = self._image(self.run.query_folder, record.query_path, mode)
        path = self.selected_image
        db_img = None if path is None else self._image(self.run.db_folder, path, mode)
        return render_matches(
            query_img,
            db_img,
            record,
            path,
            self.m,
            self.lines,
            scale,
            keypoints=self.keypoints,
            original=mode == IMAGE_ORIGINAL,
            candidate_colors=self.candidate_colors(),
        )

    # ------------------------------------------------------------------
    # Decisions
    # ------------------------------------------------------------------

    @property
    def decision(self) -> Decision | None:
        """The current decision of the open query; None if it has none."""
        record = self.record
        return None if record is None else self.decisions.get(record.query_image)

    @property
    def is_decided(self) -> bool:
        return self.decision is not None

    @property
    def nr_decided(self) -> int:
        """How many queries of the queue have a decision."""
        return sum(r.query_image in self.decisions for r in self.queue)

    def query_status(self, record: ReviewRecord) -> str:
        """The review status of a query (one of ``statuses``)."""
        decision = self.decisions.get(record.query_image)
        if decision is None:
            if self.dependency(record) is not None:
                return QUERY_DEPENDS
            return QUERY_NOT_REVIEWED
        if self.is_ftf:
            return {
                ACTION_KEEP: QUERY_KEEP,
                ACTION_ACCEPT: QUERY_RELABELLED,
                ACTION_MERGE: QUERY_MERGED,
                ACTION_NEW: QUERY_NEW,
                ACTION_REMOVE: QUERY_REMOVED,
            }.get(decision.action, QUERY_UNSURE)
        if decision.action == ACTION_ACCEPT:
            if decision.chosen_id == record.predicted_id:
                return QUERY_ACCEPTED
            return QUERY_OTHER
        if decision.action == ACTION_NEW:
            return QUERY_NEW
        if decision.action == ACTION_KEEP:
            return QUERY_KEPT
        return QUERY_UNSURE

    def status_counts(self) -> dict[str, int]:
        """How many queries of the queue have each review status, in the
        order of ``statuses`` (a status without a query is 0)."""
        counts = Counter(self.query_status(r) for r in self.queue)
        return {status: counts[status] for status in self.statuses}

    def current_id(self, record: ReviewRecord | None) -> CurrentId | None:
        """
        The current ID of a query compared with its candidates; None if it
        has none the review trusts: no label, or a label from the filename
        that is not an ID of the database (or the database is not known).
        A label from a label table is always trusted; it is "not in
        database" only when the database is known.
        """
        if record is None or not is_labelled(record.query_id):
            return None
        animal_id = record.query_id
        database_ids = self.run.database_ids
        in_database = database_ids is not None and animal_id in database_ids
        if not (self.run.query_labels_from_table or in_database):
            return None
        rank = next(
            (k for k, c in enumerate(record.candidates) if c.id == animal_id), None
        )
        if rank == 0:
            result = CURRENT_CORRECT
        elif rank is not None:
            result = CURRENT_CANDIDATE
        elif database_ids is not None and not in_database:
            result = CURRENT_NOT_IN_DATABASE
        else:
            result = CURRENT_NOT_RETRIEVED
        return CurrentId(id=animal_id, result=result, rank=rank)

    def accuracy(self) -> QueueAccuracy:
        """How many queries of the queue have their current ID as the
        prediction (top 1) and among the first N candidates (top N); N is
        the number of shown candidates, at most as many as the run wrote.
        Only queries with a current ID in the database are counted."""
        n = min(self.nr_candidates, self.max_nr_candidates)
        checks = [self.current_id(r) for r in self.queue]
        labelled = [
            c for c in checks if c is not None and c.result != CURRENT_NOT_IN_DATABASE
        ]
        return QueueAccuracy(
            nr_labelled=len(labelled),
            top1=sum(c.result == CURRENT_CORRECT for c in labelled),
            top_n=sum(c.rank is not None and c.rank < n for c in labelled),
            n=n,
            nr_not_in_database=sum(
                c is not None and c.result == CURRENT_NOT_IN_DATABASE for c in checks
            ),
        )

    def query_preview(self, record: ReviewRecord) -> np.ndarray:
        """The image of a query of the queue in colour, for its small image
        on the screen. Not kept: the screen keeps the small image.

        Raises what the image loader raises for an image that is not in its
        folder or cannot be read."""
        return self._loaders[IMAGE_COLOUR](
            str(Path(self.run.query_folder) / record.query_path)
        )

    def new_names(self) -> list[str]:
        """The names given to new individuals so far, sorted: a second photo
        of the same new animal gets the same name."""
        return sorted(
            {d.chosen_id for d in self.decisions.values() if d.action == ACTION_NEW}
        )

    def _decide(self, action: str, chosen_id: str = "") -> Decision:
        if self.record is None:
            raise ValueError("No query is open: the queue is empty")
        query_image = self.record.query_image
        before = self.decisions.get(query_image)
        decision = record_decision(self.run, query_image, action, chosen_id)
        self.decisions[decision.query_image] = decision
        self._changes = None
        self.undo_steps.append((UNDO_DECISION, query_image, before))
        return decision

    def can_accept(self, k: int) -> bool:
        """The shown candidate ``k`` can be accepted: it is a candidate of
        the run folder, or the card of the query's current label. In a
        FalseTagFinder run the card of the current label always keeps the
        label; in a RAPID run the extra card of a current ID the run did not
        retrieve does."""
        if not 0 <= k < len(self.candidates):
            return False
        if self._keeps_label(k):
            return True  # keeps the label, also from the extra card
        return any(c.id == self.candidates[k].id for c in self.record.candidates)

    def _keeps_label(self, k: int) -> bool:
        """Accepting the shown candidate ``k`` keeps the query's current
        label: the card of the current label in a FalseTagFinder run, or the
        extra card of a not retrieved current ID in a RAPID run."""
        if self.candidates[k].id != self.record.query_id:
            return False
        if self.is_ftf:
            return True
        check = self.current_id(self.record)
        return (
            k == self.extra_index
            and check is not None
            and check.result == CURRENT_NOT_RETRIEVED
        )

    def _check_shown(self, k: int) -> None:
        if not 0 <= k < len(self.candidates):
            raise ValueError(
                f"Candidate {k + 1} is not shown: the query has "
                f"{len(self.candidates)} shown candidates"
            )
        if k in self.removed:
            raise ValueError(f"Candidate {k + 1} is removed from the screen")

    def accept(self, k: int) -> Decision:
        """The open query shows the shown candidate ``k`` (0 is the
        prediction). In a FalseTagFinder run this relabels the image to it;
        accepting its current label keeps the label, and so does accepting
        the extra card of a not retrieved current ID in a RAPID run. Raises
        ValueError if ``k`` is not shown, is removed from the screen or
        cannot be accepted (``can_accept``)."""
        if (
            0 <= k < len(self.candidates)
            and k not in self.removed
            and self._keeps_label(k)
        ):
            return self.keep()
        if not 0 <= k < len(self.candidates):
            raise ValueError(
                f"Candidate {k + 1} is not shown: the query has "
                f"{len(self.candidates)} shown candidates"
            )
        if k in self.removed:
            raise ValueError(f"Candidate {k + 1} is removed from the screen")
        if not self.can_accept(k):
            raise ValueError(
                f"{self.candidates[k].id} is not a candidate of the query in "
                "the run folder, so it cannot be accepted"
            )
        return self._decide(ACTION_ACCEPT, self.candidates[k].id)

    def new(self, name: str) -> Decision:
        """The open query shows an individual that is not in the database.
        Raises ValueError for a name the decisions log refuses."""
        return self._decide(ACTION_NEW, name)

    def unsure(self) -> Decision:
        return self._decide(ACTION_UNSURE)

    def keep(self) -> Decision:
        """The current label of the open query is right. In a RAPID run only
        for a current ID the run did not retrieve: the decisions log refuses
        the others."""
        if self.record is None:
            raise ValueError("No query is open: the queue is empty")
        return self._decide(ACTION_KEEP, self.record.query_id)

    def merge(self, k: int) -> Decision:
        """FalseTagFinder: the current ID of the open image and the shown
        candidate ``k`` are the same individual; every image of the current ID
        gets the candidate's ID. Raises ValueError for a candidate that is not
        shown, is removed, or is the current ID itself."""
        self._check_shown(k)
        return self._decide(ACTION_MERGE, self.candidates[k].id)

    def remove_image(self) -> Decision:
        """FalseTagFinder: leave the open image out of the database."""
        return self._decide(ACTION_REMOVE)

    # ------------------------------------------------------------------
    # Undo
    # ------------------------------------------------------------------

    def _remember(self, name: str, before, after) -> None:
        """Keep the value of setting ``name`` before a change, for undo. A
        value that does not change is not a change; M and the threshold
        changed again keep the value before the first change."""
        if not self._recording or before == after:
            return
        last = self.undo_steps[-1] if self.undo_steps else None
        if (
            name in _MERGED_SETTINGS
            and last is not None
            and last[:2] == (UNDO_SETTING, name)
        ):
            return
        self.undo_steps.append((UNDO_SETTING, name, before))

    def _remember_removed(self) -> None:
        if self._recording:
            self.undo_steps.append((UNDO_REMOVED, set(self.removed), self.selected))

    def undo(self) -> str | None:
        """
        Take back the last change of the session. Returns what was taken
        back, for the screen; None if there is nothing to take back.

        A decision: its query is opened (if it is in the queue) and its
        decision before is written to the log again, or a "clear" if it had
        none. Raises what ``record_decision`` raises if that cannot be
        written; the change is then still there to take back.
        """
        if not self.undo_steps:
            return None
        kind, what, before = self.undo_steps[-1]
        self._recording = False
        try:
            if kind == UNDO_DECISION:
                self._changes = None
                if before is None:
                    record_decision(self.run, what, ACTION_CLEAR)
                    self.decisions.pop(what, None)
                    text = f"decision on {what} (not reviewed again)"
                else:
                    decision = record_decision(
                        self.run, what, before.action, before.chosen_id
                    )
                    self.decisions[what] = decision
                    text = f"last decision on {what}"
                position = next(
                    (i for i, r in enumerate(self.queue) if r.query_image == what),
                    None,
                )
                if position is not None:
                    self.go_to(position)
            elif kind == UNDO_REMOVED:
                self._set_removed(set(what))
                self.selected = before
                text = "removal or restore of candidates"
            else:
                getattr(self, f"set_{what}")(before)
                text = SETTING_NAMES[what]
        finally:
            self._recording = True
        self.undo_steps.pop()
        return text
