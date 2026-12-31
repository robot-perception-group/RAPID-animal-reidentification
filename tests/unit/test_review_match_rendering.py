"""
Unit tests for ``rapid.review.match_rendering``: the selection of the top M
matches, the matches per database image and the match view, also without the
keypoint marks and on the original images. The lines of the view are given
as data, not drawn.
"""

from functools import partial

import numpy as np
import pandas as pd
import pytest

from rapid.modules import img_processing
from rapid.modules.img_processing import PREPROC_WIDTH
from rapid.modules.matches_file import KEYPOINT_FIELDS
from rapid.modules.utils import STATUS_IDENTIFIED
from rapid.review import match_rendering
from rapid.review.match_rendering import (
    BACKGROUND,
    CANDIDATE_COLORS,
    DEFAULT_SCALE,
    GAP,
    NEUTRAL_COLOR,
    Rect,
    candidate_color,
    distance_colors,
    distance_range,
    hex_to_bgr,
    matches_per_image,
    preproc_size,
    render_matches,
    top_matches,
)
from rapid.review.records import Candidate, ReviewRecord

pytestmark = pytest.mark.unit

# The database images of the matches: (db_id, db_image, db_path)
A1 = ("a", "a1.jpg", "sub/a1.jpg")
A2 = ("a", "a2.jpg", "a2.jpg")
B1 = ("b", "b1.jpg", "b1.jpg")


def _record(matches):
    """A record whose matches are [(distance, database image)], in the order
    of the query's keypoints; None for a run without a matches file."""
    if matches is not None:
        matches = pd.DataFrame(
            [
                {
                    "distance": distance,
                    "db_id": image[0],
                    "db_image": image[1],
                    "db_path": image[2],
                }
                for distance, image in matches
            ],
            columns=["distance", "db_id", "db_image", "db_path"],
        )
    return ReviewRecord(
        query_image="q.jpg",
        query_path="q.jpg",
        status=STATUS_IDENTIFIED,
        query_id="a",
        confidence=0.9,
        candidates=(),
        copy_of="",
        matches=matches,
    )


# Keypoints 0-5 of the query; the smallest distances are on keypoints 3, 1, 4
RECORD = _record([(50, A1), (20, A2), (40, B1), (10, A1), (30, A1), (60, B1)])


def test_top_matches_are_the_m_smallest_distances_smallest_first():
    top = top_matches(RECORD, 3)
    assert top["distance"].tolist() == [10, 20, 30]


def test_top_matches_keep_the_keypoint_position_as_index():
    assert top_matches(RECORD, 3).index.tolist() == [3, 1, 4]


def test_top_matches_keep_the_columns_of_the_record():
    assert top_matches(RECORD, 3).columns.tolist() == RECORD.matches.columns.tolist()


def test_ties_with_the_mth_match_are_all_kept():
    record = _record([(30, A1), (10, A1), (30, A2), (30, B1), (40, B1)])
    top = top_matches(record, 2)
    # keypoints 0, 2 and 3 are tied for the second place
    assert top.index.tolist() == [1, 0, 2, 3]


def test_ties_inside_the_top_m_add_nothing():
    record = _record([(10, A1), (10, A2), (30, B1)])
    assert top_matches(record, 2).index.tolist() == [0, 1]


@pytest.mark.parametrize("m", [6, 7, 1000])
def test_m_of_all_matches_or_more_gives_all(m):
    assert top_matches(RECORD, m)["distance"].tolist() == [10, 20, 30, 40, 50, 60]


@pytest.mark.parametrize("m", [0, -1])
def test_m_of_zero_or_less_gives_none(m):
    top = top_matches(RECORD, m)
    assert top.empty
    assert top.columns.tolist() == RECORD.matches.columns.tolist()


def test_top_matches_do_not_change_the_record():
    before = RECORD.matches.copy()
    top_matches(RECORD, 3)
    pd.testing.assert_frame_equal(RECORD.matches, before)


def test_query_without_matches_has_no_top_matches():
    assert top_matches(_record([]), 3).empty


def test_matches_per_image_counts_all_matches_and_the_top_m():
    table = matches_per_image(RECORD, 3)
    assert table.columns.tolist() == [
        "db_id",
        "db_image",
        "db_path",
        "matches",
        "top_matches",
    ]
    assert table.values.tolist() == [
        ["a", "a1.jpg", "sub/a1.jpg", 3, 2],
        ["b", "b1.jpg", "b1.jpg", 2, 0],
        ["a", "a2.jpg", "a2.jpg", 1, 1],
    ]


def test_matches_of_an_individual_are_the_sum_of_its_images():
    per_id = matches_per_image(RECORD, 3).groupby("db_id")[["matches", "top_matches"]]
    assert per_id.sum().to_dict("index") == {
        "a": {"matches": 4, "top_matches": 3},
        "b": {"matches": 2, "top_matches": 0},
    }


def test_top_matches_per_image_count_the_ties_too():
    record = _record([(30, A1), (10, A1), (30, A2), (30, B1), (40, B1)])
    table = matches_per_image(record, 2).set_index("db_image")
    assert table["top_matches"].to_dict() == {"a1.jpg": 2, "a2.jpg": 1, "b1.jpg": 1}


def test_images_with_equal_matches_are_ordered_by_their_top_matches():
    record = _record([(40, A1), (10, B1), (30, A1), (20, B1)])
    assert matches_per_image(record, 2)["db_image"].tolist() == ["b1.jpg", "a1.jpg"]


def test_matches_per_image_with_m_of_all_matches():
    table = matches_per_image(RECORD, 1000)
    assert table["top_matches"].tolist() == table["matches"].tolist() == [3, 2, 1]


def test_matches_per_image_of_a_query_without_matches():
    table = matches_per_image(_record([]), 3)
    assert table.empty
    assert table.columns.tolist() == [
        "db_id",
        "db_image",
        "db_path",
        "matches",
        "top_matches",
    ]


@pytest.mark.parametrize("function", [top_matches, matches_per_image])
def test_record_of_a_run_without_a_matches_file_raises(function):
    with pytest.raises(ValueError, match="no matches file"):
        function(_record(None), 3)


# ---- the match view ----

# The view at the size of the images, so that a keypoint at (x, y) is drawn at
# pixel (x, y)
render = partial(render_matches, scale=1)

GREY = 100  # the plain test images
QUERY_IMG = np.full((120, 100), GREY, dtype=np.uint8)
DB_IMG = np.full((60, 100), GREY, dtype=np.uint8)
SHOWN_A, SHOWN_B = A1[2], B1[2]  # a shown image of candidate a and of b


VIEW_COLUMNS = ["distance", "db_id", "db_image", "db_path"] + [
    f"{side}_{name}" for side in ("query", "db") for name in KEYPOINT_FIELDS
]


def _view_record(matches, candidates=()):
    """A record whose matches are [(distance, database image, query keypoint,
    database keypoint)], a keypoint being (x, y); every keypoint has size 10
    and angle 0."""
    rows = []
    for distance, image, query, db in matches:
        row = {"distance": distance}
        row.update(zip(("db_id", "db_image", "db_path"), image, strict=True))
        for side, (x, y) in (("query", query), ("db", db)):
            row.update(
                {f"{side}_x": x, f"{side}_y": y, f"{side}_size": 10, f"{side}_angle": 0}
            )
        rows.append(row)
    record = _record([])
    return ReviewRecord(
        **{
            name: getattr(record, name)
            for name in record.__dataclass_fields__
            if name not in ("matches", "candidates")
        },
        candidates=candidates,
        matches=pd.DataFrame(rows, columns=VIEW_COLUMNS),
    )


# One match on each of the two images of a and b, one on another image (the
# worst)
VIEW_RECORD = _view_record(
    [
        (10, A1, (20, 30), (70, 40)),
        (20, B1, (80, 90), (30, 20)),
        (30, A2, (50, 60), (50, 30)),
    ]
)


def _crop(view, rect: Rect):
    return view.image[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width]


def _patch(image, x, y, half=8):
    """The area of a keypoint mark (radius 5) around (x, y)."""
    return image[y - half : y + half + 1, x - half : x + half + 1]


def _is_plain(patch) -> bool:
    return bool((patch == GREY).all())


def test_view_has_the_query_left_and_the_database_image_right():
    view = render(QUERY_IMG, DB_IMG, VIEW_RECORD, SHOWN_A, 3)
    assert view.query_rect == Rect(0, 0, 100, 120)
    assert view.db_rect == Rect(100 + GAP, 0, 100, 60)
    assert view.image.shape == (120, 100 + GAP + 100, 3)
    assert view.image.dtype == np.uint8
    # below the database image the canvas is empty
    assert (view.image[60:, 100:] == BACKGROUND).all()


def test_view_is_as_high_as_the_database_image_if_that_is_higher():
    db_img = np.full((150, 80), GREY, dtype=np.uint8)
    view = render(QUERY_IMG, db_img, VIEW_RECORD, SHOWN_A, 3)
    assert view.image.shape == (150, 100 + GAP + 80, 3)


def test_view_without_a_database_image_is_the_query():
    view = render(QUERY_IMG, None, VIEW_RECORD, None, 3)
    assert view.image.shape == (120, 100, 3)
    assert view.db_rect is None


def test_gap_between_the_images_is_background():
    view = render(QUERY_IMG, DB_IMG, VIEW_RECORD, SHOWN_A, 3)
    assert (view.image[:, 100 : 100 + GAP] == BACKGROUND).all()


def test_every_top_match_is_drawn_on_the_query():
    query = _crop(
        render(QUERY_IMG, DB_IMG, VIEW_RECORD, SHOWN_A, 3), Rect(0, 0, 100, 120)
    )
    for x, y in [(20, 30), (80, 90), (50, 60)]:
        assert not _is_plain(_patch(query, x, y))


def test_match_outside_the_top_m_is_not_drawn():
    view = render(QUERY_IMG, DB_IMG, VIEW_RECORD, SHOWN_B, 1)
    query = _crop(view, view.query_rect)
    assert not _is_plain(_patch(query, 20, 30))
    assert _is_plain(_patch(query, 80, 90))
    assert _is_plain(_patch(query, 50, 60))
    assert _is_plain(_crop(view, view.db_rect))


@pytest.mark.parametrize(
    "shown, on_query, on_image",
    [(SHOWN_A, (20, 30), (70, 40)), (SHOWN_B, (80, 90), (30, 20))],
)
def test_match_looks_the_same_on_the_query_and_on_its_database_image(
    shown, on_query, on_image
):
    view = render(QUERY_IMG, DB_IMG, VIEW_RECORD, shown, 3)
    query, image = _crop(view, view.query_rect), _crop(view, view.db_rect)
    assert (_patch(query, *on_query) == _patch(image, *on_image)).all()


@pytest.mark.parametrize("shown, mark", [(SHOWN_A, (70, 40)), (SHOWN_B, (30, 20))])
def test_database_image_has_only_the_matches_that_land_on_it(shown, mark):
    view = render(QUERY_IMG, DB_IMG, VIEW_RECORD, shown, 3)
    image = _crop(view, view.db_rect).copy()
    _patch(image, *mark)[:] = GREY  # take the one expected mark away
    assert _is_plain(image)


def test_mark_is_a_circle_of_the_keypoint_size_with_a_line_along_its_angle():
    record = _view_record([(10, A1, (50, 60), (50, 30))])
    query = _crop(render(QUERY_IMG, DB_IMG, record, SHOWN_A, 1), Rect(0, 0, 100, 120))
    drawn = (query != GREY).any(axis=2)
    assert drawn[60, 45] and drawn[60, 55]  # left and right edge of the circle
    assert drawn[65, 50] and drawn[55, 50]  # bottom and top of the circle
    assert drawn[60, 52]  # the line from the centre to the right (angle 0)
    assert not drawn[60, 48]  # nothing between the centre and the left edge
    assert not drawn[60, 57]  # nothing outside the circle


def test_images_are_not_changed():
    render(QUERY_IMG, DB_IMG, VIEW_RECORD, SHOWN_A, 3)
    assert _is_plain(QUERY_IMG) and _is_plain(DB_IMG)


def test_record_without_a_matches_table_gives_the_plain_images():
    view = render(QUERY_IMG, DB_IMG, _record(None), SHOWN_A, 3)
    for rect in (view.query_rect, view.db_rect):
        assert _is_plain(_crop(view, rect))


def test_query_without_matches_gives_the_plain_images():
    view = render(QUERY_IMG, DB_IMG, _view_record([]), SHOWN_A, 3)
    assert _is_plain(_crop(view, view.query_rect))


@pytest.mark.parametrize("db_img, shown", [(DB_IMG, None), (None, SHOWN_A)])
def test_database_image_and_its_path_must_be_given_together(db_img, shown):
    with pytest.raises(ValueError, match="given together"):
        render(QUERY_IMG, db_img, VIEW_RECORD, shown, 3)


def test_hex_colour_becomes_bgr():
    assert hex_to_bgr("#ff8000") == (0, 128, 255)


def test_candidate_colours_differ_and_repeat_after_the_last():
    colors = [candidate_color(k) for k in range(len(CANDIDATE_COLORS))]
    assert len(set(colors)) == len(colors)
    assert NEUTRAL_COLOR not in colors
    assert candidate_color(len(CANDIDATE_COLORS)) == candidate_color(0)


def _rgb(color):
    return np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)


def test_candidate_colours_are_15_and_none_is_a_colour_of_the_scale():
    """None is close to a colour of the distance scale, and they are apart
    from each other."""
    assert len(CANDIDATE_COLORS) == 15
    colors = np.array([_rgb(c) for c in CANDIDATE_COLORS])
    scale = distance_colors(np.arange(256), 0, 255)[:, ::-1].astype(float)  # RGB
    to_scale = np.linalg.norm(colors[:, None] - scale[None], axis=2).min(axis=1)
    assert to_scale.min() > 60
    apart = np.linalg.norm(colors[:, None] - colors[None], axis=2)
    assert apart[np.triu_indices(len(colors), 1)].min() > 40


def test_distance_colours_run_from_dark_to_bright():
    low, middle, high = distance_colors([10, 50, 90], 10, 90).astype(int).sum(axis=1)
    assert low < middle < high


def test_distance_colours_are_clipped_to_the_ends_of_the_scale():
    colors = distance_colors([0, 10, 90, 200], 10, 90)
    assert (colors[0] == colors[1]).all() and (colors[2] == colors[3]).all()


def test_distance_colours_of_one_distance_and_of_none():
    colors = distance_colors([5, 5], 5, 5)
    assert (colors == distance_colors([0], 0, 1)[0]).all()  # the darkest
    assert distance_colors([], 0, 1).shape == (0, 3)


def test_distance_range_is_of_all_matches_of_the_query():
    assert distance_range(RECORD) == (10, 60)
    assert distance_range(_record([])) == (0, 0)
    with pytest.raises(ValueError, match="no matches file"):
        distance_range(_record(None))


# ---- the match view with lines ----

# Keypoints 0 and 1 of the query match the image of a, keypoint 2 another
# image of a, keypoints 3 and 4 the image of b
SELECT_RECORD = _view_record(
    [
        (10, A1, (20, 30), (70, 30)),
        (85, A1, (20, 50), (70, 50)),
        (30, A2, (50, 100), (50, 30)),
        (40, B1, (80, 100), (30, 20)),
        (90, B1, (60, 110), (40, 40)),
    ]
)
GAP_X = 100 + GAP // 2  # a column of the canvas between the two images


def _with_lines(shown=SHOWN_A, m=5, record=SELECT_RECORD, lines=True):
    return render(QUERY_IMG, DB_IMG, record, shown, m, lines=lines)


def _gap_is_empty(view):
    """Whether nothing is drawn between the two images: the lines are not
    drawn into the image."""
    return bool((view.image[:, GAP_X] == BACKGROUND).all())


# Colours of the test candidates: a red, b blue (RGB hex)
COLORS = {"a": "#ff0000", "b": "#0000ff"}


def _is_mark(image, x, y, color):
    """Whether the keypoint at (x, y) (size 10, angle 0) is marked in the
    given colour (RGB hex): a circle of radius 5 and a line to the right,
    with the image inside the circle."""
    bgr = hex_to_bgr(color)

    def tinted(pixel):
        # towards the colour: its full channels up, its low ones down
        return all(
            (value > GREY) if want > GREY else (value < GREY)
            for value, want in zip(pixel.tolist(), bgr, strict=True)
        )

    on_mark = [image[y, x - 5], image[y - 5, x], image[y + 5, x], image[y, x + 3]]
    return all(tinted(pixel) for pixel in on_mark) and (image[y, x - 2] == GREY).all()


def _colored(shown=SHOWN_A, m=5, record=SELECT_RECORD, colors=COLORS, **options):
    return render(
        QUERY_IMG, DB_IMG, record, shown, m, candidate_colors=colors, **options
    )


def test_no_lines_without_lines():
    assert _with_lines(lines=False).lines is None


def test_no_lines_without_a_database_image():
    view = render(QUERY_IMG, None, SELECT_RECORD, None, 5, lines=True)
    assert view.lines is None


def test_matches_on_the_database_image_are_connected_to_the_query():
    lines = _with_lines(SHOWN_A).lines
    # smallest distance first; each point from the top left of its image
    assert lines.query_points.tolist() == [[20, 30], [20, 50]]
    assert lines.db_points.tolist() == [[70, 30], [70, 50]]


def test_lines_go_to_the_database_image_only():
    lines = _with_lines(SHOWN_B).lines
    assert lines.query_points.tolist() == [[80, 100], [60, 110]]
    assert lines.db_points.tolist() == [[30, 20], [40, 40]]


def test_lines_are_not_drawn_into_the_image():
    view = _with_lines()
    assert _gap_is_empty(view)
    assert (view.image == _with_lines(lines=False).image).all()


def test_line_has_the_colour_of_its_distance_on_the_scale_of_the_query():
    # distances 10 and 85 on the scale of all matches of the query (10 to 90)
    expected = distance_colors([10, 85], 10, 90)
    assert _with_lines().lines.colors.tolist() == expected.tolist()


def test_line_keeps_its_colour_when_m_changes():
    # M 4 keeps the match of distance 85; the scale stays 10 to 90
    assert (
        _with_lines(m=4).lines.colors.tolist() == _with_lines(m=5).lines.colors.tolist()
    )


def test_m_leaves_out_the_lines_of_the_other_matches():
    assert len(_with_lines(m=1).lines) == 1


def test_lines_of_a_query_with_one_distance_have_the_darkest_colour():
    record = _view_record([(10, A1, (20, 30), (70, 30)), (10, A1, (20, 50), (70, 50))])
    darkest = distance_colors([0], 0, 1)[0].tolist()
    assert _with_lines(record=record).lines.colors.tolist() == [darkest, darkest]


def test_database_image_without_matches_has_no_lines():
    record = _view_record([(10, A1, (20, 30), (70, 30))])
    lines = _with_lines(SHOWN_B, record=record).lines
    assert len(lines) == 0
    assert lines.query_points.shape == lines.db_points.shape == (0, 2)


def test_marks_have_the_colour_of_the_individual_they_match():
    query = _crop(_colored(), Rect(0, 0, 100, 120))
    for x, y in [(20, 30), (20, 50), (50, 100)]:
        assert _is_mark(query, x, y, COLORS["a"])
    for x, y in [(80, 100), (60, 110)]:
        assert _is_mark(query, x, y, COLORS["b"])


def test_marks_on_the_database_image_have_the_colour_of_its_individual():
    view_a, view_b = _colored(SHOWN_A), _colored(SHOWN_B)
    image_a, image_b = _crop(view_a, view_a.db_rect), _crop(view_b, view_b.db_rect)
    assert _is_mark(image_a, 70, 30, COLORS["a"])
    assert _is_mark(image_a, 70, 50, COLORS["a"])
    assert _is_mark(image_b, 30, 20, COLORS["b"])


def test_match_on_an_individual_that_is_not_on_the_screen_is_grey():
    query = _crop(_colored(colors={"a": COLORS["a"]}), Rect(0, 0, 100, 120))
    assert _is_mark(query, 20, 30, COLORS["a"])
    assert _is_mark(query, 80, 100, NEUTRAL_COLOR)


def test_without_colours_the_candidates_of_the_record_get_theirs_by_place():
    candidates = (Candidate("b", 0.6, ("b1.jpg",)), Candidate("a", 0.4, ("a2.jpg",)))
    record = _view_record(
        [(10, A1, (20, 30), (70, 30)), (20, B1, (80, 100), (30, 20))], candidates
    )
    query = _crop(_colored(record=record, colors=None), Rect(0, 0, 100, 120))
    assert _is_mark(query, 80, 100, candidate_color(0))
    assert _is_mark(query, 20, 30, candidate_color(1))


def test_lines_do_not_change_the_marks():
    before, after = _colored(lines=False), _colored(lines=True)
    assert before.lines is None and len(after.lines) == 2
    assert (before.image == after.image).all()


def test_connected_keypoints_keep_their_mark_on_both_images():
    view = _with_lines()
    query, image_a = _crop(view, view.query_rect), _crop(view, view.db_rect)
    for image, x in ((query, 20), (image_a, 70)):
        for y in (30, 50):
            assert (image[y - 5, x] != GREY).any()  # the top of the circle


def test_lines_of_a_record_without_a_matches_table_give_the_plain_images():
    view = _with_lines(record=_record(None))
    for rect in (view.query_rect, view.db_rect):
        assert _is_plain(_crop(view, rect))
    assert view.lines is None


# ---- the enlarged match view ----


def test_view_is_enlarged_three_times_by_default():
    assert DEFAULT_SCALE == 3
    view = render_matches(QUERY_IMG, DB_IMG, VIEW_RECORD, SHOWN_A, 3)
    assert view.query_rect == Rect(0, 0, 300, 360)
    assert view.db_rect == Rect(300 + 3 * GAP, 0, 300, 180)
    assert view.image.shape == (360, 300 + 3 * GAP + 300, 3)


def test_keypoints_are_enlarged_with_the_images():
    # one keypoint of size 10 at (50, 60): its pixel is now (150..152, 180..182)
    record = _view_record([(10, A1, (50, 60), (50, 30))])
    view = render_matches(QUERY_IMG, DB_IMG, record, SHOWN_A, 1, scale=3)
    drawn = (_crop(view, view.query_rect) != GREY).any(axis=2)
    assert drawn[181, 151 - 15] and drawn[181, 151 + 15]  # a circle of radius 15
    assert drawn[181 - 15, 151] and drawn[181 + 15, 151]
    assert not drawn[181, 151 - 8] and not drawn[181, 151 + 20]
    rows, columns = np.nonzero(drawn)
    assert (rows.min(), rows.max()) == (181 - 16, 181 + 16)  # with the soft edge
    assert (columns.min(), columns.max()) == (151 - 16, 151 + 16)


def test_lines_and_marks_are_on_the_enlarged_view():
    view = render_matches(QUERY_IMG, DB_IMG, SELECT_RECORD, SHOWN_A, 5, lines=True)
    # the centre of px 30 is the centre of px 91 when enlarged 3 times
    assert view.lines.query_points.tolist() == [[61, 91], [61, 151]]
    assert view.lines.db_points.tolist() == [[211, 91], [211, 151]]
    query = _crop(view, view.query_rect)
    # keypoints (50, 100) and (80, 100): circles of radius 15 around px 151, 241
    for x in (151, 241):
        assert (query[301, x - 15] != GREY).any() and (query[301, x + 15] != GREY).any()
        assert (query[301, x - 8] == GREY).all()


def test_plain_image_stays_plain_when_enlarged():
    view = render_matches(QUERY_IMG, DB_IMG, _record(None), SHOWN_A, 3, scale=2)
    assert view.query_rect == Rect(0, 0, 200, 240)
    assert _is_plain(_crop(view, view.query_rect))


@pytest.mark.parametrize("scale", [0, -1])
def test_scale_below_one_raises(scale):
    with pytest.raises(ValueError, match="scale"):
        render_matches(QUERY_IMG, DB_IMG, VIEW_RECORD, SHOWN_A, 3, scale=scale)


# ---- without the keypoint marks ----


def test_without_keypoints_the_images_stay_plain():
    view = render(QUERY_IMG, DB_IMG, VIEW_RECORD, SHOWN_A, 3, keypoints=False)
    for rect in (view.query_rect, view.db_rect):
        assert _is_plain(_crop(view, rect))


def test_without_keypoints_only_the_lines_are_given():
    view = render(
        QUERY_IMG, DB_IMG, SELECT_RECORD, SHOWN_A, 5, lines=True, keypoints=False
    )
    assert len(view.lines) == 2
    for rect in (view.query_rect, view.db_rect):
        assert _is_plain(_crop(view, rect))


# ---- on the original images ----


@pytest.mark.parametrize("size", [(224, 168), (333, 250), (100, 300), (640, 480)])
def test_preproc_size_is_the_size_of_the_preprocessed_image(size):
    width, height = size
    image = np.zeros((height, width), dtype=np.uint8)
    resized = img_processing.resize_fix_ar(image, PREPROC_WIDTH)
    assert preproc_size(width, height) == (resized.shape[1], resized.shape[0])


def _original(height, width):
    return np.full((height, width), GREY, dtype=np.uint8)


def test_original_images_are_brought_to_the_height_of_the_higher_one():
    # the query is twice the preprocessed size; the database image is
    # smaller and is enlarged to the query's height
    query, db = _original(448, 448), _original(112, 224)
    view = render_matches(query, db, _record(None), SHOWN_A, 3, scale=1, original=True)
    gap = 2 * GAP  # the gap grows with the query, from 224 px wide to 448
    assert view.query_rect == Rect(0, 0, 448, 448)
    assert view.db_rect == Rect(448 + gap, 0, 896, 448)


def test_original_images_are_not_made_higher_than_the_limit(monkeypatch):
    monkeypatch.setattr(match_rendering, "MAX_ORIGINAL_HEIGHT", 100)
    view = render_matches(
        _original(200, 300),
        _original(400, 200),
        _record(None),
        SHOWN_A,
        3,
        original=True,
    )
    assert view.query_rect.height == view.db_rect.height == 100
    assert view.query_rect.width == 150 and view.db_rect.width == 50


def test_keypoints_are_moved_to_the_original_images():
    # query 448 x 448 (twice its preprocessed size), database image 224 x 224
    # enlarged to 448: a keypoint at (50, 60) is at (100.5, 120.5) on both
    record = _view_record([(10, A1, (50, 60), (50, 60))])
    view = render_matches(
        _original(448, 448),
        _original(224, 224),
        record,
        SHOWN_A,
        1,
        original=True,
    )
    for rect in (view.query_rect, view.db_rect):
        drawn = (_crop(view, rect) != GREY).any(axis=2)
        # a circle of radius 10 (size 10, twice enlarged) around (100.5, 120.5)
        assert drawn[120, 90] and drawn[121, 111]
        assert not drawn[120, 95]  # nothing between the centre and the edge
        assert not drawn[60, 50]  # nothing where the keypoint was in 224 px
        rows, columns = np.nonzero(drawn)
        assert 105 <= rows.min() and rows.max() <= 136
        assert 85 <= columns.min() and columns.max() <= 116


def test_marks_grow_with_large_original_images():
    # the query is 8 times the preprocessed size: the marks are drawn
    # thicker than at the default scale, so they still show when the view
    # is shrunk to fit
    record = _view_record([(10, A1, (50, 60), (50, 60))])
    small = render_matches(
        _original(224, 224),
        _original(224, 224),
        record,
        SHOWN_A,
        1,
        original=True,
    )
    large = render_matches(
        _original(1792, 1792),
        _original(1792, 1792),
        record,
        SHOWN_A,
        1,
        original=True,
    )

    def ring_width(view, factor):
        """How many px wide the circle is, left of the keypoint's centre,
        on the row through it."""
        query = _crop(view, view.query_rect)
        y = int(round((60 + 0.5) * factor - 0.5))
        x = int(round((50 + 0.5) * factor - 0.5))
        return int((query[y, :x] != GREY).any(axis=1).sum())

    assert ring_width(large, 8) >= 1.5 * ring_width(small, 1) > 0
