
"""Verification of causal reference forecast construction."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from scipy import stats

from src.adaptive_distribution import (
    build_predictive_snapshot,
    prepare_innovation_shape,
)

from src.predictive_estimators import (
    fit_adaptive_innovation_shape,
    fit_weighted_student_shape,
    fit_conditional_scale,
)

from src.predictive_forecasts import (
    fit_reference_parameters,
    build_reference_forecast,
)

from src.research_metrics import standardized_student_t_crps


FORECAST_DATE = date(
    2025, 6, 10
)

FORECAST_ORIGIN = pd.Timestamp(
    "2025-06-10 14:30:00",
    tz="UTC",
)

QUANTILE_LEVELS = (
    0.005,
    0.05,
    0.15,
    0.5,
    0.85,
    0.95,
    0.995,
)


def synthetic_history(
    sessions=40,
    horizon=15,
):

    dates = pd.bdate_range(
        end="2025-06-09",
        periods=sessions,
    )

    origins = pd.DatetimeIndex([
        pd.Timestamp(
            day.date(),
            tz="UTC",
        ) + pd.Timedelta(hours=14, minutes=30)
        for day in dates
    ])

    naive_scales = 20 * np.exp(
        np.linspace(
            -1.0,
            1.0,
            sessions,
        )
    )

    innovations = stats.t.ppf(
        np.linspace(
            0.01,
            0.99,
            sessions,
        ),
        df=5,
    )

    return pd.DataFrame({
        "session_date": dates.date,
        "origin_time": origins,
        "target_time": (
            origins
            + pd.Timedelta(minutes=horizon)
        ),
        "horizon": horizon,
        "innovation": innovations,
        "naive_scale": naive_scales,
    })


def fit_parameters(
    history=None,
    policy="dynamic",
):

    if history is None:

        history = synthetic_history()

    return fit_reference_parameters(
        history,
        session_date=FORECAST_DATE,
        horizon_minutes=15,
        shape_policy=policy,
        parameter_reference="synthetic_reference",
    )


def make_forecast(
    parameters,
    model="C",
    **overrides,
):

    inputs = {
        "origin_time": FORECAST_ORIGIN,
        "horizon_minutes": 15,
        "model": model,
        "location": 20000.0,
        "base_scale": 30.0,
        "naive_scale": 25.0,
        "seasonal_ready": True,
        "parameters": parameters,
    }

    inputs.update(
        overrides
    )

    return build_reference_forecast(
        **inputs
    )


def test_adaptive_candidate_reproduces_existing_snapshot():

    history = synthetic_history()

    parameters = fit_parameters(
        history,
        policy="adaptive",
    )

    correction, nu, empirical = (
        fit_adaptive_innovation_shape(
            history["innovation"]
        )
    )

    shape = prepare_innovation_shape(
        correction,
        nu,
        empirical,
        QUANTILE_LEVELS,
    )

    reference = build_predictive_snapshot(
        origin_time=FORECAST_ORIGIN,
        horizon_minutes=15,
        model="C",
        location=20000.0,
        base_scale=30.0,
        probabilities=QUANTILE_LEVELS,
        seasonal_ready=True,
        shape=shape,
    )

    forecast = make_forecast(
        parameters
    )

    distribution = (
        forecast.require_distribution()
    )

    assert reference.ready

    assert forecast.ready

    assert distribution.scale == pytest.approx(
        reference.scale
    )

    assert distribution.distribution.df == (
        pytest.approx(
            reference.degrees_of_freedom
        )
    )

    np.testing.assert_allclose(
        [
            distribution.ppf(p)
            for p in QUANTILE_LEVELS
        ],
        reference.quantiles,
        rtol=0,
        atol=1e-7,
    )


def test_dynamic_candidate_reproduction():

    history = synthetic_history()

    parameters = fit_parameters(
        history
    )

    forecast = make_forecast(
        parameters
    )

    distribution = (
        forecast.require_distribution()
    )

    innovations = history[
        "innovation"
    ].to_numpy()

    expected_correction = np.sqrt(
        np.mean(innovations**2)
    )

    expected_df = fit_weighted_student_shape(
        innovations
    )["df"]

    expected_scale = (
        30.0 * expected_correction
    )

    assert distribution.scale == pytest.approx(
        expected_scale
    )

    assert distribution.distribution.df == (
        pytest.approx(expected_df)
    )

    reference = stats.t(
        df=expected_df,
        loc=20000.0,
        scale=(
            expected_scale
            * np.sqrt(
                (expected_df - 2) / expected_df
            )
        ),
    )

    np.testing.assert_allclose(
        [
            distribution.ppf(p)
            for p in QUANTILE_LEVELS
        ],
        reference.ppf(
            QUANTILE_LEVELS
        ),
        rtol=0,
        atol=1e-7,
    )


def test_conditional_scale_reproduces_reference():

    history = synthetic_history()

    parameters = fit_parameters(
        history
    )

    forecast = make_forecast(
        parameters,
        model="C-SC",
    )

    distribution = (
        forecast.require_distribution()
    )

    fitted = fit_conditional_scale(
        history["innovation"],
        history["naive_scale"],
    )

    covariate = np.clip(
        np.log(25.0)
        - np.log(fitted["median_scale"]),
        fitted["clip_lower"],
        fitted["clip_upper"],
    )

    expected_multiplier = np.exp(
        0.5 * (
            fitted["alpha"]
            + fitted["beta"] * covariate
        )
    )

    expected_scale = (
        30.0 * expected_multiplier
    )

    assert distribution.scale == pytest.approx(
        expected_scale
    )

    assert forecast.provenance.scale_multiplier == (
        pytest.approx(
            expected_multiplier
        )
    )

    # The unconditional correction must not be applied
    # on top of the complete conditional multiplier.
    assert not np.isclose(
        distribution.scale,
        (
            expected_scale
            * parameters.scale_correction
        ),
    )


def test_conditional_and_unconditional_shapes_match():

    parameters = fit_parameters()

    unconditional = make_forecast(
        parameters,
        model="C",
    )

    conditional = make_forecast(
        parameters,
        model="C-SC",
    )

    assert (
        unconditional.require_distribution()
        .distribution.df

        == conditional.require_distribution()
        .distribution.df
    )


def test_reference_parameter_provenance():

    history = synthetic_history()

    parameters = fit_parameters(
        history
    )

    forecast = make_forecast(
        parameters
    )

    assert parameters.training_sessions == 40

    assert parameters.training_observations == len(
        history
    )

    assert (
        parameters.history_available_through
        == history["target_time"].max()
    )

    assert (
        forecast.provenance.history_available_through
        < forecast.origin_time
    )

    assert (
        forecast.provenance.parameter_reference
        == "synthetic_reference"
    )


def test_parameters_reused_within_session():

    parameters = fit_parameters()

    first = make_forecast(
        parameters,
        model="C-SC",
    )

    second = make_forecast(
        parameters,
        model="C-SC",
        origin_time=(
            FORECAST_ORIGIN
            + timedelta(minutes=1)
        ),
        location=20010.0,
        naive_scale=40.0,
    )

    assert first.ready
    assert second.ready

    assert (
        first.provenance.parameter_reference
        == second.provenance.parameter_reference
    )

    assert (
        first.require_distribution()
        .distribution.df

        == second.require_distribution()
        .distribution.df
    )

    assert (
        second.require_distribution().location
        == 20010.0
    )


def test_insufficient_historical_sessions():

    history = synthetic_history(
        sessions=39
    )

    parameters = fit_parameters(
        history
    )

    assert parameters is None

    forecast = make_forecast(
        parameters
    )

    assert not forecast.ready

    assert (
        forecast.readiness_reason
        == "insufficient_shape_history"
    )


def test_current_session_history_rejected():

    history = synthetic_history()

    history.loc[
        history.index[-1],
        [
            "session_date",
            "origin_time",
            "target_time",
        ],
    ] = [
        FORECAST_DATE,
        FORECAST_ORIGIN,
        FORECAST_ORIGIN
        + timedelta(minutes=15),
    ]

    with pytest.raises(
        ValueError,
        match="current or future",
    ):

        fit_parameters(
            history
        )


def test_mixed_historical_horizons_rejected():

    history = synthetic_history()

    history.loc[
        history.index[-1],
        "horizon",
    ] = 1

    with pytest.raises(
        ValueError,
        match="horizons must match",
    ):

        fit_parameters(
            history
        )


def test_duplicate_historical_origins_rejected():

    history = synthetic_history()

    history = pd.concat(
        [
            history,
            history.iloc[[-1]],
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):

        fit_parameters(
            history
        )


def test_inconsistent_target_timestamp_rejected():

    history = synthetic_history()

    history.loc[
        history.index[-1],
        "target_time",
    ] += timedelta(minutes=1)

    with pytest.raises(
        ValueError,
        match="do not match the horizon",
    ):

        fit_parameters(
            history
        )


def test_forecast_parameter_horizon_mismatch():

    parameters = fit_parameters()

    with pytest.raises(
        ValueError,
        match="Parameter horizon differs",
    ):

        make_forecast(
            parameters,
            horizon_minutes=1,
        )


def test_forecast_parameter_session_mismatch():

    parameters = fit_parameters()

    with pytest.raises(
        ValueError,
        match="Parameter session differs",
    ):

        make_forecast(
            parameters,
            origin_time=(
                FORECAST_ORIGIN
                + timedelta(days=1)
            ),
        )


def test_conditional_requires_dynamic_shape_policy():

    parameters = fit_parameters(
        policy="adaptive"
    )

    with pytest.raises(
        ValueError,
        match="requires the dynamic",
    ):

        make_forecast(
            parameters,
            model="C-SC",
        )


def test_unestimable_conditional_scale_preserves_candidate_c():

    history = synthetic_history()

    history["naive_scale"] = 20.0

    parameters = fit_parameters(
        history
    )

    assert parameters.conditional_parameters is None

    unconditional = make_forecast(
        parameters,
        model="C",
    )

    conditional = make_forecast(
        parameters,
        model="C-SC",
    )

    assert unconditional.ready

    assert not conditional.ready

    assert (
        conditional.readiness_reason
        == "conditional_scale_unavailable"
    )


@pytest.mark.parametrize(
    "overrides, expected_reason",
    [
        (
            {"location": np.nan},
            "location_unavailable",
        ),
        (
            {"seasonal_ready": False},
            "insufficient_seasonal_history",
        ),
        (
            {"base_scale": np.nan},
            "dispersion_unavailable",
        ),
        (
            {"base_scale": 0.0},
            "nonpositive_scale",
        ),
        (
            {"naive_scale": 0.0},
            "naive_scale_unavailable",
        ),
    ],
)
def test_forecast_readiness(
    overrides,
    expected_reason,
):

    forecast = make_forecast(
        fit_parameters(),
        **overrides,
    )

    assert not forecast.ready

    assert (
        forecast.readiness_reason
        == expected_reason
    )

    with pytest.raises(RuntimeError):

        forecast.require_distribution()


def test_historical_ordering_is_reproducible():

    history = synthetic_history()

    ordered = fit_parameters(
        history
    )

    shuffled = fit_parameters(
        history.sample(
            frac=1.0,
            random_state=42,
        )
    )

    assert ordered.degrees_of_freedom == (
        shuffled.degrees_of_freedom
    )

    assert ordered.scale_correction == (
        shuffled.scale_correction
    )

    assert dict(
        ordered.conditional_parameters
    ) == dict(
        shuffled.conditional_parameters
    )



@pytest.mark.parametrize(
    "horizon",
    [1, 15],
)
@pytest.mark.parametrize(
    "policy, model",
    [
        ("adaptive", "C"),
        ("dynamic", "C"),
        ("dynamic", "C-SC"),
    ],
)
def test_reference_forecast_scores_and_probabilities(
    horizon,
    policy,
    model,
):

    history = synthetic_history(
        horizon=horizon
    )

    parameters = fit_reference_parameters(
        history,
        session_date=FORECAST_DATE,
        horizon_minutes=horizon,
        shape_policy=policy,
        parameter_reference="synthetic_score_reference",
    )

    forecast = make_forecast(
        parameters,
        model=model,
        horizon_minutes=horizon,
    )

    distribution = (
        forecast.require_distribution()
    )

    location = distribution.location
    scale = distribution.scale

    nu = (
        parameters.degrees_of_freedom
    )

    multiplier = np.sqrt(
        (nu - 2) / nu
    )

    reference = stats.t(
        df=nu,
        loc=location,
        scale=scale * multiplier,
    )

    realised_prices = np.array([
        location - 3 * scale,
        location - scale,
        location,
        location + scale,
        location + 3 * scale,
    ])

    innovations = (
        realised_prices - location
    ) / scale

    expected_crps = (
        scale * standardized_student_t_crps(
            innovations,
            nu,
        )
    )

    actual_crps = np.array([
        distribution.crps(price)

        for price in realised_prices
    ])

    np.testing.assert_allclose(
        actual_crps,
        expected_crps,
        rtol=1e-9,
        atol=1e-9,
    )

    np.testing.assert_allclose(
        [
            distribution.cdf(price)

            for price in realised_prices
        ],
        reference.cdf(realised_prices),
        rtol=1e-10,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        [
            -distribution.logpdf(price)

            for price in realised_prices
        ],
        -reference.logpdf(realised_prices),
        rtol=1e-10,
        atol=1e-12,
    )

    assert forecast.target_time == (
        FORECAST_ORIGIN
        + timedelta(minutes=horizon)
    )

    assert (
        forecast.provenance.history_available_through
        < forecast.origin_time
    )
