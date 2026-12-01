import numpy as np
import pandas as pd
import pytest

from scipy import stats
from scipy.integrate import quad

from src.research_metrics import (
    gaussian_scores,
    interval_hits,
    pinball_loss,
    session_bootstrap_means,
)


def test_gaussian_nll_matches_scipy():

    realised = np.array([1.0, 4.0, -2.0])
    location = np.array([0.0, 2.0, -1.0])
    scale = np.array([1.0, 2.0, 0.5])

    scores = gaussian_scores(
        realised,
        location,
        scale,
        [0.05, 0.5, 0.95],
    )

    expected = -stats.norm.logpdf(
        realised,
        loc=location,
        scale=scale,
    )

    np.testing.assert_allclose(
        scores["NLL"],
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def test_gaussian_crps_matches_numerical_integration():

    realised = 1.5
    location = 0.25
    scale = 1.2

    distribution = stats.norm(
        loc=location,
        scale=scale,
    )

    left, _ = quad(
        lambda x: distribution.cdf(x)**2,
        -np.inf,
        realised,
    )

    right, _ = quad(
        lambda x: distribution.sf(x)**2,
        realised,
        np.inf,
    )

    scores = gaussian_scores(
        [realised],
        [location],
        [scale],
        [0.5],
    )

    np.testing.assert_allclose(
        scores["CRPS"].iloc[0],
        left + right,
        rtol=1e-9,
        atol=1e-9,
    )


def test_gaussian_crps_at_distribution_mean():

    scale = 2.0

    scores = gaussian_scores(
        [5.0],
        [5.0],
        [scale],
        [0.5],
    )

    expected = (
        scale * (np.sqrt(2) - 1)
        / np.sqrt(np.pi)
    )

    assert scores["CRPS"].iloc[0] == pytest.approx(
        expected
    )

    assert scores["PIT"].iloc[0] == pytest.approx(
        0.5
    )

    assert scores["z"].iloc[0] == 0.0


def test_gaussian_crps_translation_and_scale():

    original = gaussian_scores(
        [1.0, 2.0],
        [0.0, 3.0],
        [0.5, 1.5],
        [0.5],
    )

    translated = gaussian_scores(
        [101.0, 102.0],
        [100.0, 103.0],
        [0.5, 1.5],
        [0.5],
    )

    scaled = gaussian_scores(
        [3.0, 6.0],
        [0.0, 9.0],
        [1.5, 4.5],
        [0.5],
    )

    np.testing.assert_allclose(
        translated["CRPS"],
        original["CRPS"],
    )

    np.testing.assert_allclose(
        scaled["CRPS"],
        3 * original["CRPS"],
    )


def test_pinball_loss_asymmetry():

    loss = pinball_loss(
        realised=[2.0, -2.0, 0.0],
        predicted_quantile=[0.0, 0.0, 0.0],
        tau=0.85,
    )

    np.testing.assert_allclose(
        loss,
        [1.7, 0.3, 0.0],
    )


def test_median_pinball_is_half_absolute_error():

    scores = gaussian_scores(
        [3.0, -2.0],
        [0.0, 0.0],
        [1.0, 1.0],
        [0.5],
    )

    np.testing.assert_allclose(
        scores["pinball_0"],
        0.5 * scores["MAE"],
    )


def test_interval_hits_include_boundary_equality():

    lower_hits, upper_hits = interval_hits(
        realised=[-2.0, -1.0, 0.0, 1.0, 2.0],
        lower=[-1.0] * 5,
        upper=[1.0] * 5,
    )

    np.testing.assert_array_equal(
        lower_hits,
        [True, False, False, False, False],
    )

    np.testing.assert_array_equal(
        upper_hits,
        [False, False, False, False, True],
    )


@pytest.mark.parametrize(
    "scale",
    [0.0, -1.0, np.nan, np.inf],
)
def test_gaussian_scores_reject_invalid_scale(scale):

    with pytest.raises(ValueError):

        gaussian_scores(
            [1.0],
            [0.0],
            [scale],
            [0.5],
        )


@pytest.mark.parametrize(
    "quantiles",
    [
        [],
        [0.0],
        [1.0],
        [np.nan],
        [0.95, 0.05],
        [0.5, 0.5],
    ],
)
def test_gaussian_scores_reject_invalid_quantiles(
    quantiles,
):

    with pytest.raises(ValueError):

        gaussian_scores(
            [1.0],
            [0.0],
            [1.0],
            quantiles,
        )


def test_gaussian_scores_reject_mismatched_arrays():

    with pytest.raises(ValueError):

        gaussian_scores(
            [1.0, 2.0],
            [0.0],
            [1.0, 1.0],
            [0.5],
        )


def test_interval_hits_reject_crossed_boundaries():

    with pytest.raises(ValueError):

        interval_hits(
            [0.0],
            [1.0],
            [-1.0],
        )


def test_session_bootstrap_observation_weighting():

    values = pd.DataFrame({
        "difference": [1.0, 2.0, 3.0, 10.0],
    })

    sessions = pd.Series(
        ["A", "A", "A", "B"]
    )

    seed = 42
    replications = 100

    actual = session_bootstrap_means(
        values,
        sessions,
        replications=replications,
        seed=seed,
    )

    draws = np.random.default_rng(seed).integers(
        0,
        2,
        size=(replications, 2),
    )

    totals = np.array([6.0, 10.0])
    counts = np.array([3, 1])

    expected = (
        totals[draws].sum(axis=1)
        / counts[draws].sum(axis=1)
    )

    np.testing.assert_allclose(
        actual["difference"],
        expected,
    )


def test_session_bootstrap_preserves_pairing():

    values = pd.DataFrame({
        "model_a": [1.0, 2.0, 3.0, 4.0],
        "model_b": [2.0, 4.0, 6.0, 8.0],
    })

    sessions = pd.Series(
        ["A", "A", "B", "B"]
    )

    actual = session_bootstrap_means(
        values,
        sessions,
        replications=100,
        seed=42,
    )

    np.testing.assert_allclose(
        actual["model_b"],
        2 * actual["model_a"],
    )

    repeated = session_bootstrap_means(
        values,
        sessions,
        replications=100,
        seed=42,
    )

    pd.testing.assert_frame_equal(
        actual,
        repeated,
    )


def test_session_bootstrap_rejects_misaligned_index():

    values = pd.DataFrame({
        "difference": [1.0, 2.0],
    })

    sessions = pd.Series(
        ["A", "B"],
        index=[1, 2],
    )

    with pytest.raises(ValueError):

        session_bootstrap_means(
            values,
            sessions,
            replications=100,
            seed=42,
        )


def test_session_bootstrap_default_block_equivalence():

    values = pd.DataFrame({
        "difference": [1.0, 2.0, 3.0, 10.0],
    })

    sessions = pd.Series(
        ["A", "A", "A", "B"]
    )

    original = session_bootstrap_means(
        values,
        sessions,
        replications=100,
        seed=42,
    )

    explicit = session_bootstrap_means(
        values,
        sessions,
        replications=100,
        seed=42,
        block_length=1,
    )

    pd.testing.assert_frame_equal(
        original,
        explicit,
    )


def test_moving_block_bootstrap():

    values = pd.DataFrame({
        "model_a": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
        "model_b": [2.0, 4.0, 8.0, 16.0, 32.0, 64.0],
    })

    sessions = pd.Series(
        ["A", "A", "B", "C", "C", "D"]
    )

    replications = 100
    seed = 42

    actual = session_bootstrap_means(
        values,
        sessions,
        replications=replications,
        seed=seed,
        block_length=3,
    )

    # Independently reconstruct sampled observations.
    session_ids = ["A", "B", "C", "D"]

    starts = np.random.default_rng(seed).integers(
        0,
        2,
        size=(replications, 2),
    )

    expected = []

    for first, second in starts:

        sampled_sessions = (
            session_ids[first:first + 3]
            + session_ids[second:second + 3]
        )[:4]

        sampled_values = np.concatenate([
            values.loc[
                sessions.eq(session),
                "model_a",
            ].to_numpy()

            for session in sampled_sessions
        ])

        expected.append(
            sampled_values.mean()
        )

    np.testing.assert_allclose(
        actual["model_a"],
        expected,
    )

    np.testing.assert_allclose(
        actual["model_b"],
        2 * actual["model_a"],
    )


@pytest.mark.parametrize(
    "block_length",
    [0, -1, 1.5, 3],
)
def test_session_bootstrap_rejects_invalid_block_length(
    block_length,
):

    values = pd.DataFrame({
        "difference": [1.0, 2.0],
    })

    sessions = pd.Series(
        ["A", "B"]
    )

    with pytest.raises(ValueError):

        session_bootstrap_means(
            values,
            sessions,
            replications=100,
            seed=42,
            block_length=block_length,
        )

from src.research_metrics import (
    standardized_student_t_crps,
    empirical_crps,
)


@pytest.mark.parametrize(
    "nu",
    [2.5, 4.0, 8.0, 30.0],
)
def test_student_t_crps_matches_integration(nu):

    multiplier = np.sqrt((nu - 2) / nu)

    distribution = stats.t(
        df=nu,
        scale=multiplier,
    )

    y = 1.3

    left, _ = quad(
        lambda x: distribution.cdf(x)**2,
        -np.inf,
        y,
    )

    right, _ = quad(
        lambda x: distribution.sf(x)**2,
        y,
        np.inf,
    )

    actual = standardized_student_t_crps(
        [y],
        nu,
    )[0]

    assert actual == pytest.approx(
        left + right,
        rel=1e-8,
        abs=1e-8,
    )


@pytest.mark.parametrize(
    "nu",
    [2.0, 1.0, np.nan, np.inf],
)
def test_student_t_crps_invalid_df(nu):

    with pytest.raises(ValueError):

        standardized_student_t_crps(
            [0.0],
            nu,
        )


def test_empirical_crps_matches_direct_formula():

    sample = np.array([
        -2.0, -1.0, 0.0, 0.0, 3.0,
    ])

    realised = np.array([
        -3.0, -1.0, 0.0, 1.0, 5.0,
    ])

    expected = (
        np.abs(
            realised[:, None] - sample[None, :]
        ).mean(axis=1)

        - 0.5 * np.abs(
            sample[:, None] - sample[None, :]
        ).mean()
    )

    actual = empirical_crps(
        realised,
        sample,
    )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def test_empirical_crps_point_mass():

    realised = np.array([
        -2.0, 0.0, 1.0, 3.0,
    ])

    np.testing.assert_allclose(
        empirical_crps(realised, [1.0]),
        np.abs(realised - 1.0),
    )