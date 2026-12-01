
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from scipy import stats

from src.adaptive_distribution import (
    prepare_innovation_shape,
    build_predictive_snapshot,
    build_occupancy_snapshot,
    build_session_state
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


@pytest.fixture
def session_inputs():

    index = pd.date_range(
        ORIGIN,
        periods=100,
        freq="min",
    )

    rng = np.random.default_rng(42)

    prices = pd.Series(
        20000.0 + np.cumsum(
            rng.normal(0, 10, len(index))
        ),
        index=index,
    )

    profile = pd.Series(
        np.linspace(0.5, 2.0, len(index)),
        index=index,
    )

    return prices, profile


def test_session_state_prefix_invariance(
    session_inputs,
):

    prices, profile = session_inputs

    full = build_session_state(
        prices,
        profile,
        horizons=(1, 15),
        lookback=20,
    )

    prefix = build_session_state(
        prices.iloc[:60],
        profile,
        horizons=(1, 15),
        lookback=20,
    )

    pd.testing.assert_frame_equal(
        full.iloc[:60],
        prefix,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_future_price_perturbation(
    session_inputs,
):

    prices, profile = session_inputs

    altered = prices.copy()
    altered.iloc[60:] += 10000.0

    original = build_session_state(
        prices,
        profile,
        horizons=(1, 15),
        lookback=20,
    )

    changed = build_session_state(
        altered,
        profile,
        horizons=(1, 15),
        lookback=20,
    )

    pd.testing.assert_frame_equal(
        original.iloc[:60],
        changed.iloc[:60],
    )


def test_occupancy_independent_of_seasonality(
    session_inputs,
):

    prices, profile = session_inputs

    with_profile = build_session_state(
        prices,
        profile,
        horizons=(1, 15),
        lookback=20,
    )

    without_profile = build_session_state(
        prices,
        None,
        horizons=(1, 15),
        lookback=20,
    )

    columns = [
        "close",
        "reference",
        "residual",
    ]

    pd.testing.assert_frame_equal(
        with_profile[columns],
        without_profile[columns],
    )

    assert without_profile[
        "base_scale_1"
    ].isna().all()

    assert without_profile[
        "base_scale_15"
    ].isna().all()

    assert without_profile[
        "residual"
    ].notna().any()


def test_seasonal_variance_scaling_identity(
    session_inputs,
):

    prices, profile = session_inputs

    original = build_session_state(
        prices,
        profile,
        horizons=(1, 15),
        lookback=20,
    )

    rescaled = build_session_state(
        prices,
        7.0 * profile,
        horizons=(1, 15),
        lookback=20,
    )

    # Multiplying the entire seasonal variance
    # profile by a constant must cancel between
    # normalisation and forecast rescaling.
    np.testing.assert_allclose(
        original[[
            "base_scale_1",
            "base_scale_15",
        ]],
        rescaled[[
            "base_scale_1",
            "base_scale_15",
        ]],
        rtol=1e-10,
        atol=1e-10,
        equal_nan=True,
    )


def test_constant_seasonality_reproduces_horizon_scaling(
    session_inputs,
):

    prices, profile = session_inputs

    profile[:] = 1.0

    state = build_session_state(
        prices,
        profile,
        horizons=(1, 15),
        lookback=20,
    )

    common = state[
        ["base_scale_1", "base_scale_15"]
    ].dropna()

    assert not common.empty

    np.testing.assert_allclose(
        common["base_scale_15"],
        np.sqrt(15) * common["base_scale_1"],
        rtol=1e-12,
        atol=1e-12,
    )


def test_session_readiness_transitions(
    session_inputs,
):

    prices, profile = session_inputs

    lookback = 20

    state = build_session_state(
        prices,
        profile,
        horizons=(1, 15),
        lookback=lookback,
    )

    # Twenty prices initialise the local reference.
    assert state["reference"].iloc[
        :lookback - 1
    ].isna().all()

    assert np.isfinite(
        state["reference"].iloc[lookback - 1]
    )

    # Twenty completed changes require 21 prices.
    assert state["base_scale_1"].iloc[
        :lookback
    ].isna().all()

    assert state["base_scale_1"].iloc[
        lookback
    ] > 0

    # Twenty valid residuals require additional
    # observations after reference initialisation.
    for i in range(len(state)):

        row = state.iloc[i]

        snapshot = build_occupancy_snapshot(
            origin_time=state.index[i],
            reference=row["reference"],
            residuals=state["residual"].iloc[:i + 1],
            lookback=lookback,
            probabilities=PROBABILITIES,
        )

        assert snapshot.ready == (
            i >= 2 * lookback - 1
        )


def test_constant_prices_do_not_create_fake_dispersion(
    session_inputs,
):

    prices, profile = session_inputs

    prices[:] = 20000.0

    state = build_session_state(
        prices,
        profile,
        horizons=(1, 15),
        lookback=20,
    )

    row = state.iloc[50]

    snapshot = build_predictive_snapshot(
        origin_time=state.index[50],
        horizon_minutes=1,
        model="A",
        location=row["close"],
        base_scale=row["base_scale_1"],
        probabilities=PROBABILITIES,
        seasonal_ready=True,
    )

    assert not snapshot.ready

    assert snapshot.readiness_reason == (
        "nonpositive_scale"
    )


def test_price_translation_invariance(
    session_inputs,
):

    prices, profile = session_inputs

    original = build_session_state(
        prices,
        profile,
        horizons=(1, 15),
        lookback=20,
    )

    translated = build_session_state(
        prices + 5000,
        profile,
        horizons=(1, 15),
        lookback=20,
    )

    np.testing.assert_allclose(
        translated["reference"],
        original["reference"] + 5000,
        rtol=0,
        atol=1e-8,
        equal_nan=True,
    )

    np.testing.assert_allclose(
        translated[[
            "residual",
            "base_scale_1",
            "base_scale_15",
        ]],
        original[[
            "residual",
            "base_scale_1",
            "base_scale_15",
        ]],
        rtol=0,
        atol=1e-8,
        equal_nan=True,
    )


def test_session_rejects_missing_minute(
    session_inputs,
):

    prices, profile = session_inputs

    incomplete = prices.drop(
        prices.index[30]
    )

    with pytest.raises(ValueError):

        build_session_state(
            incomplete,
            profile,
            horizons=(1, 15),
            lookback=20,
        )


def test_session_rejects_nonfinite_price(
    session_inputs,
):

    prices, profile = session_inputs

    prices.iloc[30] = np.nan

    with pytest.raises(ValueError):

        build_session_state(
            prices,
            profile,
            horizons=(1, 15),
            lookback=20,
        )


def test_session_rejects_nonpositive_seasonal_variance(
    session_inputs,
):

    prices, profile = session_inputs

    profile.iloc[30] = 0.0

    with pytest.raises(ValueError):

        build_session_state(
            prices,
            profile,
            horizons=(1, 15),
            lookback=20,
        )


def test_forecast_requires_complete_seasonal_horizon(
    session_inputs,
):

    prices, profile = session_inputs

    state = build_session_state(
        prices,
        profile,
        horizons=(1, 15),
        lookback=20,
    )

    assert state[
        "base_scale_15"
    ].iloc[-15:].isna().all()

    assert state[
        "base_scale_1"
    ].iloc[-1:].isna().all()

    assert state["reference"].iloc[-1] > 0
