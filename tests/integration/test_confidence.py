"""
Integration tests for the database analysis that produces the confidence-score
curves (``db_analysis.database_ratios`` + ``db_analysis.KDE_curves``).

How the analysis works (short version):
  For a sample of database images, each image is used as a query against the
  rest of the database, in two scenarios:
    - closed set: only the image itself is excluded -> the animal IS known
    - open set:   all images of that animal are excluded -> the animal is "new"
  The W2/W1 ratios from both scenarios are collected, and density curves (KDEs)
  are fitted to them. Later, a query's ratio is compared to these curves.
"""

import numpy as np
import pytest

import rapid.modules.pipeline as pipeline_module
from rapid.modules.db_analysis import KDE_curves, database_ratios

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def analysis(small_db, small_subset, tmp_path_factory):
    """Run the database analysis on the small subset ONCE for this file.

    scope="module" = shared by all tests in this file only. Returns the save
    folder of the plots, the ratios and the three fitted curves.
    """
    save_dir = tmp_path_factory.mktemp("analysis")
    ratios = database_ratios(
        db_imgs=str(small_subset.db_dir),
        topN_ids_match=10,
        idx_map=small_db["idx_map"],
        db_annoy_index=small_db["index"],
        n=500,  # more than 16 images -> every database image is analysed
    )
    # The small subset gives only ~16 ratios per curve, fewer than the
    # default min_ratios_for_conf: fit on what there is.
    curves = KDE_curves(
        ratios["closed_correct"],
        ratios["closed_false"],
        ratios["open"],
        save_dir,
        min_ratios_for_conf=2,
    )
    return save_dir, ratios, curves


def test_kde_curves_save_the_plots(analysis):
    save_dir = analysis[0]
    name = "confidence_score_hist_and_kde.png"
    assert (save_dir / name).is_file(), f"missing output: {name}"


def test_analysis_one_ratio_per_image(analysis, small_subset):
    ratios = analysis[1]
    closed, closed_false = ratios["closed_correct"], ratios["closed_false"]
    n_images = len(list(small_subset.db_dir.iterdir()))

    # Every analysed image ends up in exactly one of the two closed-set groups.
    assert len(closed) + len(closed_false) == n_images


def test_analysis_ratios_are_in_unit_interval(analysis):
    for name in ["closed_correct", "open"]:
        ratios = analysis[1][name]
        # W2/W1 with W1 the largest weight -> always within [0, 1].
        assert ((ratios >= 0) & (ratios <= 1)).all(), name


def test_analysis_known_animals_have_lower_ratios_than_new_ones(analysis):
    # The whole confidence idea rests on this: when the animal IS in the
    # database, the winner is clearer (lower W2/W1) than when it is not.
    ratios = analysis[1]
    assert np.median(ratios["closed_correct"]) < np.median(ratios["open"])


def test_analysis_curves_give_valid_confidence(analysis):
    from rapid.modules.inference import get_conf_score

    curve_correct, _, curve_open = analysis[2]
    assert curve_correct is not None and curve_open is not None
    for ratio in [0.1, 0.5, 0.9]:
        score = get_conf_score(curve_correct, curve_open, ratio)
        assert 0 <= score <= 1


def test_kde_curves_refit_on_the_same_ratios_are_identical(analysis, tmp_path):
    # A loaded database bundle refits the curves on its stored ratios: they
    # must equal the curves of the run that built it.
    _, ratios, (orig_correct, _, orig_open) = analysis

    new_correct, _, new_open = KDE_curves(
        ratios["closed_correct"],
        ratios["closed_false"],
        ratios["open"],
        tmp_path,
        min_ratios_for_conf=2,
    )

    x = np.linspace(0, 1, 11)
    np.testing.assert_allclose(new_correct.evaluate(x), orig_correct.evaluate(x))
    np.testing.assert_allclose(new_open.evaluate(x), orig_open.evaluate(x))


def test_kde_curves_lookup_table_is_close_to_the_fitted_kde(analysis):
    # The curves are tabulated on CURVE_GRID and interpolated. The
    # table must stay close to the (reflected) KDE itself, also between the
    # grid points.
    from statsmodels.nonparametric.kde import KDEUnivariate

    from rapid.modules.inference import CURVE_GRID, ConfidenceCurve

    _, ratios, (curve_correct, _, curve_open) = analysis
    x = np.random.default_rng(0).uniform(0, 1, 500)
    for curve, key in ((curve_correct, "closed_correct"), (curve_open, "open")):
        assert isinstance(curve, ConfidenceCurve)
        np.testing.assert_array_equal(curve.x, CURVE_GRID)
        kde = KDEUnivariate(ratios[key])
        kde.fit(bw="scott", gridsize=100, cut=0)
        exact = kde.evaluate(x) + kde.evaluate(-x) + kde.evaluate(2 - x)
        np.testing.assert_allclose(
            curve.evaluate(x), exact, rtol=1e-3, atol=1e-3 * exact.max()
        )


def test_fitting_the_curves_does_not_load_the_time_series_part_of_statsmodels(
    tmp_path,
):
    # Windows' Smart App Control blocks compiled files of statsmodels.tsa,
    # which statsmodels.api loads: a run then stopped while fitting. Run in a
    # fresh Python, so that no other test has loaded it already.
    import subprocess
    import sys

    code = (
        "import sys, numpy as np\n"
        "from rapid.modules.db_analysis import KDE_curves\n"
        "r = np.random.default_rng(0).uniform(0, 1, 50)\n"
        "KDE_curves(r, r, r, sys.argv[1], min_ratios_for_conf=2)\n"
        "assert not [m for m in sys.modules if m.startswith('statsmodels.tsa')]\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_plot_without_ratios_removes_an_older_plot(tmp_path):
    # A plot left in the folder by an earlier build must not stay next to a
    # bundle whose analysis gave no ratios
    from rapid.modules.db_analysis import PLOT_FILES, plot_confidence_curves

    for name in PLOT_FILES:
        (tmp_path / name).write_text("old plot")

    plot_confidence_curves([], [], [], (None, None, None), tmp_path)

    assert not list(tmp_path.iterdir())


def test_curves_do_not_drop_at_the_ends_of_the_ratio_range():
    # W2/W1 cannot leave [0, 1]. Without reflection a Gaussian KDE
    # loses half of each kernel beyond 0 and 1, so for ratios spread evenly
    # over [0, 1] it showed about 0.5 at the ends instead of 1.
    from rapid.modules.db_analysis import fit_confidence_curves
    from rapid.modules.inference import CURVE_GRID

    uniform = np.random.default_rng(0).uniform(0, 1, 5000)
    curve, _, _ = fit_confidence_curves(uniform, [], [])

    ends = curve.evaluate([0.0, 1.0])
    np.testing.assert_allclose(ends, [1.0, 1.0], atol=0.15)
    # and the whole density lies within [0, 1]
    area = np.sum((curve.density[1:] + curve.density[:-1]) / 2 * np.diff(CURVE_GRID))
    assert area == pytest.approx(1.0, abs=0.01)


def test_kde_curves_all_empty_returns_none(tmp_path):
    assert KDE_curves([], [], [], str(tmp_path)) == (None, None, None)


def test_kde_curves_need_min_ratios_for_conf(tmp_path, caplog):
    # A curve is fitted only on at least min_ratios_for_conf ratios
    rng = np.random.default_rng(0)
    enough, few = rng.uniform(0, 1, 10), rng.uniform(0, 1, 9)

    with caplog.at_level("WARNING", logger="rapid.modules.db_analysis"):
        correct, false, open_ = KDE_curves(
            enough, few, enough, tmp_path, min_ratios_for_conf=10
        )

    assert correct is not None and open_ is not None
    assert false is None
    assert caplog.text.count("No closed_false confidence curve fitted") == 1
    assert "only 9 ratio(s), min_ratios_for_conf is 10" in caplog.text


def test_kde_curves_with_all_ratios_equal_do_not_crash(tmp_path, caplog):
    # Equal ratios give bandwidth 0, which statsmodels cannot fit
    # (RuntimeError). The curve is left out, with a warning, and every
    # confidence is NaN.
    from rapid.modules.inference import get_conf_score

    equal = np.full(40, 0.5)
    spread = np.linspace(0.1, 0.9, 40)
    with caplog.at_level("WARNING", logger="rapid.modules.db_analysis"):
        correct, _, open_ = KDE_curves(spread, spread, equal, tmp_path)

    assert correct is not None and open_ is None
    assert "No open confidence curve fitted: all 40 ratios are equal" in caplog.text
    assert np.isnan(get_conf_score(correct, open_, 0.5))


def test_open_set_excludes_only_the_query_animal(
    small_db, small_subset, tmp_path, monkeypatch
):
    """Regression test for the ID-prefix confusion.

    The open-set analysis used to select "all images of this animal" with a
    substring test (`val in q_animal_id`), so for query animal z10 it also
    excluded every image of z1. Only the query animal may be excluded.

    Spy on the exclusion list passed to the similarity search.

    ``monkeypatch`` temporarily replaces a function for the duration of this test
    only. Here we wrap ``similarity_w_idx_filtering`` to RECORD its arguments,
    then call the real function, so behaviour is unchanged ("spy" pattern).
    """

    original = pipeline_module.similarity_w_idx_filtering
    calls = []

    def spy(
        db_index,
        idx_map,
        q_animal_id,
        q_desc_vecs,
        q_img_id,
        idx_to_filter,
        k_for_knn,
        scenario,
    ):
        calls.append((scenario, q_animal_id, list(idx_to_filter)))
        return original(
            db_index,
            idx_map,
            q_animal_id,
            q_desc_vecs,
            q_img_id,
            idx_to_filter,
            k_for_knn,
            scenario,
        )

    # Replace the name INSIDE the pipeline module, because that is where
    # identify() (called by database_ratios) looks it up.
    monkeypatch.setattr(pipeline_module, "similarity_w_idx_filtering", spy)

    database_ratios(
        str(small_subset.db_dir), 10, small_db["idx_map"], small_db["index"], n=500
    )

    idx_map = small_db["idx_map"]
    for scenario, q_animal, excluded in calls:
        if scenario == "open":
            excluded_animals = set(idx_map.identities_of(excluded).tolist())
            assert excluded_animals == {q_animal}, (
                f"query {q_animal}: also excluded {excluded_animals - {q_animal}}"
            )


def test_analysis_reads_no_image(small_db, small_subset, monkeypatch):
    # The descriptors come from the index, so the analysis opens no
    # image file.

    import rapid.modules.img_processing as img_processing

    def no_read(*args, **kwargs):
        raise AssertionError("the database analysis read an image")

    monkeypatch.setattr(img_processing.cv2, "imdecode", no_read)
    ratios = database_ratios(
        str(small_subset.db_dir), 10, small_db["idx_map"], small_db["index"], n=500
    )
    assert len(ratios["open"]) == len(list(small_subset.db_dir.iterdir()))


def test_analysis_sample_depends_only_on_seed(small_db, small_subset, tmp_path):
    # With n smaller than the database, only a random sample is analysed. The
    # same seed must pick the same images (identical ratios), and a different
    # seed a different sample - this shows the seed is really passed through.

    def ratios(seed):
        return database_ratios(
            str(small_subset.db_dir),
            10,
            small_db["idx_map"],
            small_db["index"],
            n=6,
            seed=seed,
        )["open"]

    np.testing.assert_array_equal(ratios(42), ratios(42))
    assert not np.array_equal(ratios(42), ratios(1))


def test_analysis_skips_images_with_too_few_keypoints(
    small_db, small_subset, tmp_path, caplog
):
    """Regression test: the analysis applies the same keypoint
    minimum as the queries. A database image with too little detail (here a
    heavily blurred copy, about 10 keypoints instead of 150) must be left out of
    the ratios, not analysed on a handful of votes. The analysis
    takes the descriptors from the index, so such an image, which the build
    left out, has none there and is left out for that reason."""
    import shutil

    import cv2

    db_dir = tmp_path / "db"
    shutil.copytree(small_subset.db_dir, db_dir)
    img = cv2.imread(str(db_dir / "z1_left_img-0000001.jpg"))
    # Blur, not downscaling: preproc resizes every image to the same width, so
    # a small image still gives the full 150 keypoints.
    blurred = cv2.GaussianBlur(img, (0, 0), 61)
    cv2.imwrite(str(db_dir / "z1_left_img-blurred.jpg"), blurred)

    with caplog.at_level("WARNING", logger="rapid.modules.db_analysis"):
        ratios = database_ratios(
            db_imgs=str(db_dir),
            topN_ids_match=10,
            idx_map=small_db["idx_map"],
            db_annoy_index=small_db["index"],
            n=500,
        )

    closed, closed_false = ratios["closed_correct"], ratios["closed_false"]
    # Only the 16 original images are analysed, not the blurred one.
    assert len(closed) + len(closed_false) == len(list(small_subset.db_dir.iterdir()))
    assert "z1_left_img-blurred.jpg" in caplog.text
    assert "not in the database index" in caplog.text


def test_open_set_matches_never_vote_for_the_query_animal(
    small_db, small_subset, tmp_path, monkeypatch
):
    """Regression test for the open-set search beyond the own animal.

    The open-set search asked for (number of images of the animal + 1)
    neighbours. When all of them belonged to the query's own animal, it returned
    the last one anyway, so the "new" animal still got votes. Every open-set
    match must now be another animal, and every analysed image must give an
    open-set ratio (the own animal can no longer win the open set).
    """

    original = pipeline_module.similarity_w_idx_filtering
    open_results = []

    def spy(*args, **kwargs):
        df = original(*args, **kwargs)
        if kwargs["scenario"] == "open":
            open_results.append((args[2], df))  # (q_animal_id, matches)
        return df

    monkeypatch.setattr(pipeline_module, "similarity_w_idx_filtering", spy)
    ratios = database_ratios(
        str(small_subset.db_dir), 10, small_db["idx_map"], small_db["index"], n=500
    )

    n_images = len(list(small_subset.db_dir.iterdir()))
    assert len(open_results) == n_images
    for q_animal, df in open_results:
        assert not df.empty
        assert (df["n1_animal_id"] != q_animal).all(), q_animal
    assert len(ratios["open"]) == n_images


def test_analysis_of_a_single_animal_database_has_no_open_ratios(
    small_subset, tmp_path, caplog
):
    """With only one animal in the database there is nothing to match in the
    open set. The analysis must return the closed-set ratios and say why the
    open-set ratios are missing, instead of crashing on zero votes."""
    import shutil

    import cv2

    from rapid.modules.database import build_db

    db_dir = tmp_path / "db"
    db_dir.mkdir()
    for img in small_subset.db_dir.glob("z1_*"):
        shutil.copy2(img, db_dir / img.name)
    sift = cv2.SIFT.create(nfeatures=150)
    index, idx_map = build_db(str(db_dir), sift, 128, "euclidean")

    with caplog.at_level("WARNING", logger="rapid.modules.db_analysis"):
        ratios = database_ratios(str(db_dir), 10, idx_map, index, n=500)

    assert len(ratios["closed_correct"]) + len(ratios["closed_false"]) == 4
    assert len(ratios["open"]) == 0
    assert "no animal other than z1" in caplog.text


def test_single_image_id_gives_no_closed_set_ratio(small_subset, tmp_path, caplog):
    """Regression test for an ID with a single database image.

    The closed-set analysis excludes only the query image. For an ID with a
    single database image, that removes the animal from the database, so the
    "closed-set" search was really an open-set one and its ratio was counted as
    closed-set false (and, identically, as open-set). Such an image must give an
    open-set ratio only.
    """
    import shutil

    import cv2

    from rapid.modules.database import build_db

    db_dir = tmp_path / "db"
    shutil.copytree(small_subset.db_dir, db_dir)
    # keep a single z12 image
    z12_imgs = sorted(db_dir.glob("z12_*"))
    for img in z12_imgs[1:]:
        img.unlink()
    n_images = len(list(db_dir.iterdir()))  # 3 x 4 + 1 = 13

    sift = cv2.SIFT.create(nfeatures=150)
    index, idx_map = build_db(str(db_dir), sift, 128, "euclidean")
    with caplog.at_level("INFO", logger="rapid.modules.db_analysis"):
        ratios = database_ratios(str(db_dir), 10, idx_map, index, n=500)

    assert len(ratios["closed_correct"]) + len(ratios["closed_false"]) == n_images - 1
    assert len(ratios["open"]) == n_images
    assert "only image of their ID" in caplog.text
    assert z12_imgs[0].name in caplog.text
