
from datetime import datetime, timezone

import numpy as np
import pytest

from scipy import stats

from src.adaptive_distribution import (
    prepare_innovation_shape,
    build_predictive_snapshot,
    build_occupancy_snapshot,
)


PROBABILITIES = (
    0.005, 0.05, 0.15,
    0.85, 0.95, 0.995,
)

ORIGIN = datetime(
    2025, 6, 2, 14, 30,
    tzinfo=timezone.utc,
)


@pytest.fixture
def empirical_innovations():

    values = np.array([
        -3.0, -1.0, -0.5,
        0.0, 0.2, 1.0, 4.0,
    ])

    return (
        values - values.mean()
    ) / values.std(ddof=0)


@pytest.fixture
def shape(empirical_innovations):

    return prepare_innovation_shape(
        correction=1.15,
        nu=5.0,
        empirical=empirical_innovations,
        probabilities=PROBABILITIES,
    )


def test_gaussian_snapshot_matches_analytical_quantiles():

    snapshot = build_predictive_snapshot(
        origin_time=ORIGIN,
        horizon_minutes=1,
        model="A",
        location=20000.0,
        base_scale=15.0,
        probabilities=PROBABILITIES,
        seasonal_ready=True,
    )

    expected = (
        20000.0
        + 15.0 * stats.norm.ppf(PROBABILITIES)
    )

    assert snapshot.ready
    assert snapshot.scale == 15.0
    assert snapshot.scale_correction == 1.0
    assert snapshot.distribution_family == "gaussian"

    np.testing.assert_allclose(
        snapshot.quantiles,
        expected,
        rtol=0,
        atol=1e-10,
    )


def test_recalibrated_gaussian_identity(
    empirical_innovations,
):

    unit_shape = prepare_innovation_shape(
        correction=1.0,
        nu=5.0,
        empirical=empirical_innovations,
        probabilities=PROBABILITIES,
    )

    inputs = dict(
        origin_time=ORIGIN,
        horizon_minutes=15,
        location=20000.0,
        base_scale=30.0,
        probabilities=PROBABILITIES,
        seasonal_ready=True,
    )

    original = build_predictive_snapshot(
        model="A",
        **inputs,
    )

    recalibrated = build_predictive_snapshot(
        model="B",
        shape=unit_shape,
        **inputs,
    )

    assert original.ready
    assert recalibrated.ready

    np.testing.assert_allclose(
        original.quantiles,
        recalibrated.quantiles,
    )


def test_student_t_snapshot_matches_standardised_distribution(
    shape,
):

    snapshot = build_predictive_snapshot(
        origin_time=ORIGIN,
        horizon_minutes=15,
        model="C",
        location=20000.0,
        base_scale=30.0,
        probabilities=PROBABILITIES,
        seasonal_ready=True,
        shape=shape,
    )

    expected_scale = 30.0 * shape.scale_correction

    expected = (
        20000.0
        + expected_scale
        * np.sqrt(
            (shape.degrees_of_freedom - 2)
            / shape.degrees_of_freedom
        )
        * stats.t.ppf(
            PROBABILITIES,
            df=shape.degrees_of_freedom,
        )
    )

    assert snapshot.ready
    assert snapshot.distribution_family == "student_t"
    assert snapshot.degrees_of_freedom == 5.0

    assert np.isfinite(snapshot.quantiles).all()
    assert (np.diff(snapshot.quantiles) >= 0).all()

    np.testing.assert_allclose(
        snapshot.quantiles,
        expected,
        rtol=0,
        atol=1e-10,
    )


def test_empirical_snapshot_matches_inverse_cdf(
    shape,
    empirical_innovations,
):

    snapshot = build_predictive_snapshot(
        origin_time=ORIGIN,
        horizon_minutes=1,
        model="D",
        location=20000.0,
        base_scale=15.0,
        probabilities=PROBABILITIES,
        seasonal_ready=True,
        shape=shape,
    )

    expected = (
        20000.0
        + 15.0 * shape.scale_correction
        * np.quantile(
            empirical_innovations,
            PROBABILITIES,
            method="inverted_cdf",
        )
    )

    assert snapshot.ready
    assert snapshot.distribution_family == "empirical"

    assert snapshot.empirical_sample_size == len(
        empirical_innovations
    )

    assert (np.diff(snapshot.quantiles) >= 0).all()

    np.testing.assert_allclose(
        snapshot.quantiles,
        expected,
        rtol=0,
        atol=1e-10,
    )


def test_occupancy_uses_latest_residual_window():

    residuals = np.array([
        1000.0,
        -8.0, -4.0, 1.0, 3.0, 7.0,
    ])

    snapshot = build_occupancy_snapshot(
        origin_time=ORIGIN,
        reference=20000.0,
        residuals=residuals,
        lookback=5,
        probabilities=PROBABILITIES,
    )

    expected = (
        20000.0
        + np.quantile(
            residuals[-5:],
            PROBABILITIES,
            method="linear",
        )
    )

    assert snapshot.ready
    assert snapshot.residual_sample_size == 5
    assert (np.diff(snapshot.quantiles) >= 0).all()

    np.testing.assert_allclose(
        snapshot.quantiles,
        expected,
        rtol=0,
        atol=1e-10,
    )


@pytest.mark.parametrize(
    "seasonal_ready,base_scale,reason",
    [
        (
            False,
            np.nan,
            "insufficient_seasonal_history",
        ),
        (
            True,
            np.nan,
            "dispersion_unavailable",
        ),
        (
            True,
            0.0,
            "nonpositive_scale",
        ),
    ],
)
def test_predictive_readiness(
    seasonal_ready,
    base_scale,
    reason,
):

    snapshot = build_predictive_snapshot(
        origin_time=ORIGIN,
        horizon_minutes=1,
        model="A",
        location=20000.0,
        base_scale=base_scale,
        probabilities=PROBABILITIES,
        seasonal_ready=seasonal_ready,
    )

    assert not snapshot.ready
    assert snapshot.readiness_reason == reason
    assert snapshot.quantiles == ()


@pytest.mark.parametrize("model", ["B", "C", "D"])
def test_shape_history_is_required(model):

    snapshot = build_predictive_snapshot(
        origin_time=ORIGIN,
        horizon_minutes=1,
        model=model,
        location=20000.0,
        base_scale=15.0,
        probabilities=PROBABILITIES,
        seasonal_ready=True,
    )

    assert not snapshot.ready
    assert (
        snapshot.readiness_reason
        == "insufficient_shape_history"
    )

    assert snapshot.quantiles == ()


@pytest.mark.parametrize(
    "reference,residuals,reason",
    [
        (
            np.nan,
            [1.0, 2.0, 3.0],
            "reference_unavailable",
        ),
        (
            20000.0,
            [1.0, 2.0],
            "insufficient_residual_history",
        ),
        (
            20000.0,
            [1.0, np.nan, 3.0],
            "insufficient_residual_history",
        ),
    ],
)
def test_occupancy_readiness(
    reference,
    residuals,
    reason,
):

    snapshot = build_occupancy_snapshot(
        origin_time=ORIGIN,
        reference=reference,
        residuals=residuals,
        lookback=3,
        probabilities=PROBABILITIES,
    )

    assert not snapshot.ready
    assert snapshot.readiness_reason == reason
    assert snapshot.quantiles == ()


def test_occupancy_does_not_require_predictive_history():

    snapshot = build_occupancy_snapshot(
        origin_time=ORIGIN,
        reference=20000.0,
        residuals=[-5.0, 0.0, 5.0],
        lookback=3,
        probabilities=PROBABILITIES,
    )

    assert snapshot.ready


def test_invalid_student_t_degrees_of_freedom(
    empirical_innovations,
):

    with pytest.raises(ValueError):

        prepare_innovation_shape(
            correction=1.0,
            nu=2.0,
            empirical=empirical_innovations,
            probabilities=PROBABILITIES,
        )


def test_invalid_probability_order():

    with pytest.raises(ValueError):

        build_predictive_snapshot(
            origin_time=ORIGIN,
            horizon_minutes=1,
            model="A",
            location=20000.0,
            base_scale=15.0,
            probabilities=[0.95, 0.05],
            seasonal_ready=True,
        )
