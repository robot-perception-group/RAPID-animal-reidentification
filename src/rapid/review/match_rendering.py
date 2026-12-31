"""
match_rendering.py - which matches of a query the review shows.

Everything here works on the matches of one review record (records.py), so it
needs no SIFT, no Annoy index and no database bundle.

- ``top_matches(record, m)``: the M smallest-distance matches of the query.
  M is a filter: the review draws and connects only these.
- ``matches_per_image(record, m)``: how many matches of the query go to each
  database image, of all its matches and of the top M.
- ``render_matches(...)``: the match view as one image, the query on the left
  and the selected database image on the right, with the top M matches
  marked on them, and the lines between the two as data (``MatchLines``):
  the screen draws them, as each of the two images has its own zoom there.
  It works on preprocessed images, as the keypoints of the matches file are
  in their coordinates; the images are enlarged before drawing (``scale``),
  so that the marks are sharp.
  With ``original`` it works on the image files themselves instead: the
  keypoints are carried over from the preprocessed size to theirs.

Two colour codes:
- a keypoint mark (a circle of its size with a line along its angle) has the
  colour of the candidate its match goes to (``candidate_color``), on the
  query and on the database image; a match on an individual that is not on
  the screen is grey (NEUTRAL_COLOR)
- a line between the pair has the colour of its match distance
  (``distance_colors``), on one scale per query: from the smallest to the
  largest distance of all its matches, so the same colour is the same
  distance on every candidate and for every M

With ``lines``, the matches on the database image are connected to the
query by lines (given, not drawn); the marks do not change. The marks
can be left out (``keypoints=False``), so a view can have marks, lines, both
or neither.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np
import pandas as pd

from rapid.modules.img_processing import PREPROC_WIDTH
from rapid.modules.matches_file import KEYPOINT_FIELDS
from rapid.review.records import ReviewRecord

# How many times the preprocessed images are enlarged before drawing. At their
# own size (224 px wide) a line cannot show a width and a small keypoint is a
# blob.
DEFAULT_SCALE = 3

# With ``original``: the images are brought to the height of the higher one,
# but not above this, so that a large photo does not make a huge canvas
MAX_ORIGINAL_HEIGHT = 2000  # px

# Layout of the match view
GAP = 8  # between the images, in px of the preprocessed image
BACKGROUND = (40, 40, 40)  # BGR, where the canvas has no image

_MIN_RADIUS = 2  # px of the canvas; a smaller keypoint would not show its colour

# The colours of the candidates on the screen, by their place (RGB hex, so the
# screen can use them too): 15, as many as a query can have candidates
# (topN_ids_match is 2 to 15), so they do not repeat. Bright and
# saturated (no white or grey, which zebra fur has), apart from each other,
# from the grey of NEUTRAL_COLOR and from the dark background, and none
# equal to a colour of the distance scale (viridis: purple, blue, teal,
# green, yellow), so a mark is not taken for a line. Picked by their CIEDE2000
# distances: at least 20 to every colour of the scale, 20 to the grey, 35 to
# the background, 12 to each other. Past the last one they repeat.
CANDIDATE_COLORS = (
    "#ff8c1a",  # orange
    "#ff4fd8",  # pink
    "#ff3b30",  # red
    "#4cc9f0",  # sky blue
    "#b388ff",  # lavender
    "#c87941",  # brown
    "#ffb4a2",  # peach
    "#558800",  # olive
    "#cc0066",  # crimson
    "#9900ff",  # violet
    "#00ffee",  # cyan
    "#bb9922",  # ochre
    "#5599ff",  # cornflower blue
    "#ffbbff",  # light pink
    "#dd7788",  # rose
)
NEUTRAL_COLOR = "#8a8a8a"  # a match on an individual that is not on the screen
DISTANCE_COLORMAP = cv2.COLORMAP_VIRIDIS  # dark: small distance, bright: large

# What identifies a database image in the matches of a record
_IMAGE_COLUMNS = ["db_id", "db_image", "db_path"]
# The two keypoints of a match in the matches of a record
_QUERY_KEYPOINT = [f"query_{name}" for name in KEYPOINT_FIELDS]
_DB_KEYPOINT = [f"db_{name}" for name in KEYPOINT_FIELDS]


def _matches_of(record: ReviewRecord) -> pd.DataFrame:
    if record.matches is None:
        raise ValueError(
            f"{record.query_image} has no matches: the run wrote no matches file"
        )
    return record.matches


def top_matches(record: ReviewRecord, m: int) -> pd.DataFrame:
    """
    The M smallest-distance matches of a query, smallest distance first.

    Matches tied with the M-th one are all kept, so more than M rows can come
    back. An M larger than the number of matches gives all of them; an M of 0
    or less gives none.

    Returns the rows of ``record.matches`` with their columns. The index is
    the row's position in ``record.matches`` (the order of the query's
    keypoints); equal distances stay in that order.

    Raises ValueError if the record has no matches table (a run without a
    matches file).
    """
    matches = _matches_of(record)
    if m <= 0 or matches.empty:
        return matches.iloc[:0]
    distance = matches["distance"].to_numpy()
    if m < len(distance):
        # The M-th smallest distance: everything up to it is kept, ties too
        limit = np.partition(distance, m - 1)[m - 1]
        matches = matches[distance <= limit]
    return matches.sort_values("distance", kind="stable")


def matches_per_image(record: ReviewRecord, m: int) -> pd.DataFrame:
    """
    How many matches of a query go to each database image.

    Returns one row per database image the query has a match on:
    - db_id, db_image, db_path: the individual, the image_id and the path
      relative to the database image folder (as in ``Candidate.images``)
    - matches: the number of the query's matches on this image
    - top_matches: how many of them are among ``top_matches(record, m)``

    The image with the most matches is first. The matches of an individual
    are the sum of its rows.

    Raises ValueError if the record has no matches table.
    """
    matches = _matches_of(record)
    per_image = matches.groupby(_IMAGE_COLUMNS, sort=False).size()
    in_top = top_matches(record, m).groupby(_IMAGE_COLUMNS, sort=False).size()
    table = pd.DataFrame(
        {
            "matches": per_image,
            "top_matches": in_top.reindex(per_image.index, fill_value=0),
        }
    ).reset_index()
    return table.sort_values(
        ["matches", "top_matches"], ascending=False, kind="stable"
    ).reset_index(drop=True)


class Rect(NamedTuple):
    """Where an image is on the canvas (px)."""

    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class MatchLines:
    """
    The lines between the query and the database image: one per match on
    that image, smallest distance first. The screen draws them on top of the
    image, last to first, so the best ones are on top.

    The points are in px of the canvas, but each from the top left of its own
    image (``MatchView.query_rect`` and ``MatchView.db_rect``), as the screen
    places and zooms the two images apart.
    """

    query_points: np.ndarray  # n x 2 float, (x, y) on the query
    db_points: np.ndarray  # n x 2 float, (x, y) on the database image
    # n x 3 uint8, BGR: the colour of each match's distance
    # (``distance_colors`` on the scale of ``distance_range``)
    colors: np.ndarray

    def __len__(self) -> int:
        return len(self.colors)


@dataclass(frozen=True)
class MatchView:
    """The rendered match view of one query."""

    image: np.ndarray  # the canvas, BGR uint8, with the marks, without lines
    query_rect: Rect
    db_rect: Rect | None  # None without a database image: the query alone
    # None without ``lines``, without a database image or without a matches
    # table
    lines: MatchLines | None = None


def hex_to_bgr(color: str) -> tuple[int, int, int]:
    """An RGB hex colour ("#rrggbb") as an OpenCV BGR tuple."""
    red, green, blue = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    return blue, green, red


def candidate_color(k: int) -> str:
    """The colour of the shown candidate ``k`` (0 is the prediction), as RGB
    hex: its keypoint marks in the match view and the stripe of its card."""
    return CANDIDATE_COLORS[k % len(CANDIDATE_COLORS)]


def distance_range(record: ReviewRecord) -> tuple[float, float]:
    """The smallest and the largest match distance of a query: the ends of
    its distance scale. Raises ValueError if the record has no matches
    table; a query without matches gives (0, 0)."""
    distance = _matches_of(record)["distance"].to_numpy(dtype=np.float64)
    if len(distance) == 0:
        return 0.0, 0.0
    return float(distance.min()), float(distance.max())


def distance_colors(distance, low: float, high: float) -> np.ndarray:
    """The colours of the given match distances on the scale from ``low``
    (darkest) to ``high`` (brightest): n x 3 uint8, BGR. Distances outside
    are clipped to the ends; with ``low == high`` all get the darkest one."""
    distance = np.asarray(distance, dtype=np.float64)
    if len(distance) == 0:
        return np.empty((0, 3), dtype=np.uint8)  # OpenCV maps no empty image
    share = np.clip((distance - low) / (high - low), 0, 1) if high > low else 0
    values = np.round(np.zeros(len(distance)) + share * 255).astype(np.uint8)
    return cv2.applyColorMap(values.reshape(-1, 1), DISTANCE_COLORMAP)[:, 0, :]


def _draw_keypoint(image, x, y, size, angle, color, thickness: int = 1) -> None:
    """A keypoint as a circle of its size with a line along its angle; the
    circle, the line and the smallest radius grow with ``thickness``."""
    center = (int(round(x)), int(round(y)))
    radius = max(_MIN_RADIUS * thickness, int(round(size / 2)))
    color = tuple(int(c) for c in color)
    cv2.circle(image, center, radius, color, thickness, cv2.LINE_AA)
    # OpenCV keypoint angle: degrees, clockwise from the x axis (y points down)
    tip = (
        int(round(x + radius * np.cos(np.deg2rad(angle)))),
        int(round(y + radius * np.sin(np.deg2rad(angle)))),
    )
    cv2.line(image, center, tip, color, thickness, cv2.LINE_AA)


def _draw_keypoints(
    canvas, rect: Rect, matches: pd.DataFrame, side: str, colors, thickness: int = 1
):
    """Draw one side ("query" or "db") of the given matches on the image at
    ``rect`` of the canvas. A mark never leaves its image. The matches are
    smallest distance first; they are drawn last to first, so the best ones
    are on top."""
    # A copy: OpenCV draws only on an array that owns its memory
    image = canvas[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width].copy()
    keypoints = matches[_QUERY_KEYPOINT if side == "query" else _DB_KEYPOINT]
    for (x, y, size, angle), color in zip(
        keypoints.to_numpy()[::-1], colors[::-1], strict=True
    ):
        _draw_keypoint(image, x, y, size, angle, color, thickness)
    canvas[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width] = image


def _enlarged_image(image: np.ndarray, scale: int) -> np.ndarray:
    """A preprocessed image in BGR, ``scale`` times its size."""
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    if scale == 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def preproc_size(width: int, height: int) -> tuple[int, int]:
    """The size (width, height) an image of the given size has after
    preprocessing (img_processing.resize_fix_ar to PREPROC_WIDTH): the
    keypoints of the matches file are in its coordinates."""
    return PREPROC_WIDTH, int(PREPROC_WIDTH * (height / width))


def _same_height(images: list[np.ndarray]) -> list[np.ndarray]:
    """Original images in BGR, all brought to the height of the highest one
    (at most MAX_ORIGINAL_HEIGHT), each keeping its aspect ratio."""
    images = [
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        for image in images
    ]
    height = min(MAX_ORIGINAL_HEIGHT, max(image.shape[0] for image in images))
    resized = []
    for image in images:
        h, w = image.shape[:2]
        if h == height:
            resized.append(image)
            continue
        width = max(1, int(round(w * height / h)))
        interpolation = cv2.INTER_AREA if height < h else cv2.INTER_CUBIC
        resized.append(cv2.resize(image, (width, height), interpolation=interpolation))
    return resized


def _display_matches(
    matches: pd.DataFrame,
    query_factor: tuple[float, float],
    db_factors: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    """The matches with both keypoints in the coordinates of the shown
    images: ``query_factor`` is (x, y) of the query, ``db_factors`` the same
    of every shown database image, by its path. The database keypoints of
    images that are not shown stay as they are: they are not drawn."""
    db_x = matches["db_path"].map(lambda p: db_factors.get(p, (1.0, 1.0))[0])
    db_y = matches["db_path"].map(lambda p: db_factors.get(p, (1.0, 1.0))[1])
    if query_factor == (1, 1) and (db_x == 1).all() and (db_y == 1).all():
        return matches
    factors = {
        "query": (query_factor[0], query_factor[1]),
        "db": (db_x.to_numpy(dtype=float), db_y.to_numpy(dtype=float)),
    }
    matches = matches.copy()
    for side, (fx, fy) in factors.items():
        # The centre of a pixel stays the centre of its enlarged area
        matches[f"{side}_x"] = (matches[f"{side}_x"] + 0.5) * fx - 0.5
        matches[f"{side}_y"] = (matches[f"{side}_y"] + 0.5) * fy - 0.5
        matches[f"{side}_size"] = matches[f"{side}_size"] * fx
    return matches


def render_matches(
    query_img: np.ndarray,
    db_img: np.ndarray | None,
    record: ReviewRecord,
    shown_image: str | None,
    m: int,
    lines: bool = False,
    scale: int = DEFAULT_SCALE,
    keypoints: bool = True,
    original: bool = False,
    candidate_colors: dict[str, str] | None = None,
) -> MatchView:
    """
    The match view of one query: the query on the left, the database image on
    the right, the top M matches of the query drawn on them.

    Args:
    - query_img, db_img: the preprocessed images (img_processing.preproc,
      or load_color), or with ``original`` the image files as they are.
      ``db_img`` None: the query alone
    - record: the query's review record
    - shown_image: the database image ``db_img`` is, as its path relative to
      the database image folder (as in ``Candidate.images``); None with
      ``db_img`` None
    - m: only the query's M smallest-distance matches are drawn (top_matches)
    - lines: give the lines between the query and the database image
    - scale: how many times the images are enlarged before drawing (a whole
      number, 1 or more). The canvas and its rectangles are in enlarged px.
      Not used with ``original``.
    - keypoints: draw the marks of the keypoints (circle and angle)
    - original: the images are the files themselves, at any size. They are
      brought to the height of the higher one (at most MAX_ORIGINAL_HEIGHT)
      and the keypoints are moved from the preprocessed size (preproc_size)
      to theirs; the marks and gaps grow with them, so they look as at the
      default scale.
    - candidate_colors: the individuals on the screen and their colours (RGB
      hex); a match on another individual is marked in NEUTRAL_COLOR. None:
      the candidates of the record, by their place (``candidate_color``)

    With ``keypoints``, every one of the top M matches is marked on the query
    as a circle of the keypoint's size with a line along its angle, in the
    colour of the individual it matches; the ones that land on the database
    image are marked on it the same way.

    With ``lines`` and a database image, the matches on that image are
    connected to the query by lines, in the colour of their distance on the
    scale of the query (``distance_range``, ``distance_colors``). They are
    not drawn: the view gives them as ``lines`` (``MatchLines``), and the
    marks do not change.

    A record without a matches table gives the images without drawings.

    Raises ValueError if only one of ``db_img`` and ``shown_image`` is given,
    or if ``scale`` is below 1.
    """
    if (db_img is None) != (shown_image is None):
        raise ValueError("db_img and shown_image must be given together")
    if scale < 1:
        raise ValueError(f"scale {scale}: the images can only be enlarged")
    images = [query_img] if db_img is None else [query_img, db_img]
    if original:
        # (x, y) factor from the preprocessed size of every image to its shown
        sizes = [preproc_size(i.shape[1], i.shape[0]) for i in images]
        images = _same_height(images)
        factors = [
            (image.shape[1] / width, image.shape[0] / height)
            for image, (width, height) in zip(images, sizes, strict=True)
        ]
        # The marks and gaps as they look at the default scale
        thickness = max(1, int(round(factors[0][0] / DEFAULT_SCALE)))
        gap = int(round(GAP * factors[0][0]))
    else:
        images = [_enlarged_image(image, scale) for image in images]
        factors = [(scale, scale)] * len(images)
        thickness = 1
        gap = GAP * scale

    # The canvas: the query at the top left, the database image right of it
    rects = [Rect(0, 0, images[0].shape[1], images[0].shape[0])]
    if db_img is not None:
        height, width = images[1].shape[:2]
        rects.append(Rect(rects[0].width + gap, 0, width, height))
    canvas = np.full(
        (
            max(r.y + r.height for r in rects),
            max(r.x + r.width for r in rects),
            3,
        ),
        BACKGROUND,
        dtype=np.uint8,
    )
    for image, rect in zip(images, rects, strict=True):
        canvas[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width] = image
    query_rect = rects[0]
    db_rect = rects[1] if db_img is not None else None
    if record.matches is None:
        return MatchView(canvas, query_rect, db_rect)

    db_factors = {} if db_img is None else {shown_image: factors[1]}
    top = _display_matches(top_matches(record, m), factors[0], db_factors)
    if candidate_colors is None:
        candidate_colors = {
            candidate.id: candidate_color(k)
            for k, candidate in enumerate(record.candidates)
        }
    palette = {id_: hex_to_bgr(color) for id_, color in candidate_colors.items()}
    neutral = hex_to_bgr(NEUTRAL_COLOR)
    id_colors = np.array(
        [palette.get(str(id_), neutral) for id_ in top["db_id"]], dtype=np.uint8
    ).reshape(-1, 3)
    on_image = top["db_path"].to_numpy() == shown_image

    match_lines = None
    if lines and db_img is not None:
        on_selected = top[on_image]
        match_lines = MatchLines(
            on_selected[["query_x", "query_y"]].to_numpy(dtype=np.float64),
            on_selected[["db_x", "db_y"]].to_numpy(dtype=np.float64),
            distance_colors(on_selected["distance"], *distance_range(record)),
        )

    if keypoints:
        _draw_keypoints(canvas, query_rect, top, "query", id_colors, thickness)
        if db_img is not None:
            _draw_keypoints(
                canvas, db_rect, top[on_image], "db", id_colors[on_image], thickness
            )
    return MatchView(canvas, query_rect, db_rect, match_lines)
