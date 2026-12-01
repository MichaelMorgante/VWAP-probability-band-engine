
"""Numerical verification of reference predictive estimators."""

import numpy as np
import pytest

from scipy import stats
from scipy.optimize import minimize_scalar

from src.predictive_estimators import (
    fit_adaptive_innovation_shape,
    normalised_estimation_weights,
    fit_weighted_student_shape,
    fit_conditional_scale,
    conditional_scale_multiplier,
)


def synthetic_innovations():

    probabilities = np.linspace(
        0.001,
        0.999,
        1001,
    )

    return 1.7 * stats.t.ppf(
        probabilities,
        df=6.0,
    )


def test_adaptive_innovation_shape():

    innovations = synthetic_innovations()

    correction, nu, empirical = (
        fit_adaptive_innovation_shape(
            innovations
        )
    )

    expected_correction = np.sqrt(
        np.mean(innovations**2)
    )

    assert correction == pytest.approx(
        expected_correction
    )

    assert 2.1 <= nu <= 200

    np.testing.assert_allclose(
        empirical.mean(),
        0.0,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        empirical.var(ddof=0),
        1.0,
        atol=1e-10,
    )


def test_student_shape_against_reference_likelihood():

    innovations = synthetic_innovations()

    correction = np.sqrt(
        np.mean(innovations**2)
    )

    standardised = (
        innovations / correction
    )

    def objective(nu):

        return -np.mean(
            stats.t.logpdf(
                standardised,
                df=nu,
                scale=np.sqrt((nu - 2) / nu),
            )
        )

    reference = minimize_scalar(
        objective,
        bounds=(2.1, 200),
        method="bounded",
        options={"xatol": 1e-5},
    )

    assert reference.success

    adaptive_correction, adaptive_df, _ = (
        fit_adaptive_innovation_shape(
            innovations
        )
    )

    dynamic_fit = (
        fit_weighted_student_shape(
            innovations
        )
    )

    assert adaptive_correction == pytest.approx(
        correction
    )

    assert dynamic_fit["estimation_rms"] == (
        pytest.approx(correction)
    )

    assert adaptive_df == pytest.approx(
        reference.x,
        rel=0,
        abs=1e-10,
    )

    assert dynamic_fit["df"] == pytest.approx(
        reference.x,
        rel=0,
        abs=1e-4,
    )

    assert dynamic_fit["objective"] == (
        pytest.approx(
            reference.fun,
            rel=0,
            abs=1e-10,
        )
    )


def test_uniform_weights_reproduce_default_fit():

    innovations = synthetic_innovations()

    unweighted = fit_weighted_student_shape(
        innovations
    )

    weighted = fit_weighted_student_shape(
        innovations,
        weights=np.ones(len(innovations)),
    )

    assert weighted["df"] == pytest.approx(
        unweighted["df"],
        rel=0,
        abs=1e-10,
    )

    assert weighted["estimation_rms"] == (
        pytest.approx(
            unweighted["estimation_rms"]
        )
    )


def test_weighted_rms_normalisation():

    observations = np.array(
        [-2.0, -1.0, 1.0, 4.0]
    )

    weights = np.array(
        [1.0, 2.0, 3.0, 4.0]
    )

    fit = fit_weighted_student_shape(
        observations,
        weights=weights,
    )

    expected = np.sqrt(
        np.average(
            observations**2,
            weights=weights,
        )
    )

    assert fit["estimation_rms"] == (
        pytest.approx(expected)
    )


def test_normalised_estimation_weights():

    observations, weights = (
        normalised_estimation_weights(
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 1.0],
        )
    )

    np.testing.assert_array_equal(
        observations,
        [1.0, 2.0, 3.0],
    )

    np.testing.assert_allclose(
        weights,
        [0.25, 0.5, 0.25],
    )


@pytest.mark.parametrize(
    "observations, weights",
    [
        ([], None),
        ([1.0, np.nan], None),
        ([[1.0, 2.0]], None),
        ([1.0, 2.0], [1.0]),
        ([1.0, 2.0], [-1.0, 2.0]),
        ([1.0, 2.0], [0.0, 0.0]),
    ],
)
def test_invalid_estimation_weights(
    observations,
    weights,
):

    with pytest.raises(ValueError):

        normalised_estimation_weights(
            observations,
            weights,
        )


@pytest.mark.parametrize(
    "true_beta",
    [-0.6, 0.0, 0.6],
)
def test_conditional_scale_recovers_known_parameters(
    true_beta,
):

    true_alpha = 0.2

    naive_scales = np.exp(
        np.linspace(-1.5, 1.5, 1001)
    )

    raw_covariate = (
        np.log(naive_scales)
        - np.log(np.median(naive_scales))
    )

    lower, upper = np.quantile(
        raw_covariate,
        [0.05, 0.95],
    )

    covariate = np.clip(
        raw_covariate,
        lower,
        upper,
    )

    # Deterministic synthetic observations with a
    # known conditional squared innovation.
    innovations = np.exp(
        0.5 * (
            true_alpha
            + true_beta * covariate
        )
    )

    innovations[::2] *= -1

    fitted = fit_conditional_scale(
        innovations,
        naive_scales,
    )

    assert fitted["alpha"] == pytest.approx(
        true_alpha,
        abs=1e-6,
    )

    assert fitted["beta"] == pytest.approx(
        true_beta,
        abs=1e-6,
    )

    multipliers = conditional_scale_multiplier(
        naive_scales,
        fitted,
    )

    np.testing.assert_allclose(
        multipliers**2,
        innovations**2,
        rtol=1e-6,
        atol=1e-6,
    )

    assert np.mean(
        innovations**2 / multipliers**2
    ) == pytest.approx(
        1.0,
        abs=1e-10,
    )


def test_conditional_scale_clipping():

    parameters = {
        "alpha": 0.2,
        "beta": -0.4,
        "median_scale": 10.0,
        "clip_lower": -0.5,
        "clip_upper": 0.5,
    }

    forecast_scales = np.array([
        0.001,
        10 * np.exp(-0.5),
        10.0,
        10 * np.exp(0.5),
        10000.0,
    ])

    multipliers = conditional_scale_multiplier(
        forecast_scales,
        parameters,
    )

    assert multipliers[0] == pytest.approx(
        multipliers[1]
    )

    assert multipliers[3] == pytest.approx(
        multipliers[4]
    )

    assert multipliers[2] == pytest.approx(
        np.exp(0.1)
    )


def test_conditional_scale_uses_complete_correction():

    parameters = {
        "alpha": np.log(4.0),
        "beta": 0.0,
        "median_scale": 10.0,
        "clip_lower": -0.5,
        "clip_upper": 0.5,
    }

    base_scale = 30.0
    naive_scale = 10.0

    multiplier = float(
        conditional_scale_multiplier(
            naive_scale,
            parameters,
        )
    )

    predictive_scale = (
        base_scale * multiplier
    )

    assert multiplier == pytest.approx(2.0)

    assert predictive_scale == pytest.approx(
        60.0
    )


@pytest.mark.parametrize(
    "innovations, scales",
    [
        ([], []),
        ([1.0, 2.0], [1.0]),
        ([1.0, np.nan], [1.0, 2.0]),
        ([1.0, 2.0], [0.0, 2.0]),
        ([1.0, 2.0], [1.0, 1.0]),
        ([0.0, 0.0], [1.0, 2.0]),
    ],
)
def test_invalid_conditional_estimation_inputs(
    innovations,
    scales,
):

    with pytest.raises(ValueError):

        fit_conditional_scale(
            innovations,
            scales,
        )


def test_conditional_objective_improves_nested_model():

    naive_scales = np.exp(
        np.linspace(-1.0, 1.0, 501)
    )

    innovations = np.exp(
        -0.2 * np.log(naive_scales)
    )

    fitted = fit_conditional_scale(
        innovations,
        naive_scales,
    )

    assert fitted["objective"] <= (
        fitted["unconditional_objective"]
        + 1e-10
    )

    assert fitted["beta"] < 0
