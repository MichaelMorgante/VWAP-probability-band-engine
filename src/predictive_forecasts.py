
"""Causal construction of reference predictive price distributions.

Historical parameter estimation and forecast issuance are separate
operations. Parameters are estimated from previously completed
eligible sessions and reused throughout the forecast session.
"""

from dataclasses import dataclass
from datetime import date, datetime
from numbers import Integral
from types import MappingProxyType
from typing import Mapping

import math

import numpy as np
import pandas as pd

from src.dynamic_distribution import TwoPieceStudentT

from src.predictive_estimators import (
    fit_adaptive_innovation_shape,
    fit_weighted_student_shape,
    fit_conditional_scale,
    conditional_scale_multiplier,
)

from src.price_probability import (
    ForecastProvenance,
    PriceDistribution,
    PriceForecast,
    _utc_datetime,
)


SESSION_TIMEZONE = "America/New_York"

REFERENCE_HORIZONS = (1, 15)

MINIMUM_TRAINING_SESSIONS = 40


@dataclass(frozen=True)
class ReferenceParameters:
    """Horizon-specific parameters fitted before a forecast session."""

    session_date: date
    horizon_minutes: int
    shape_policy: str
    parameter_reference: str

    history_available_through: datetime

    training_sessions: int
    training_observations: int

    scale_correction: float
    degrees_of_freedom: float

    conditional_parameters: Mapping[str, float] | None


def _reference_horizon(horizon):

    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, Integral)
        or horizon not in REFERENCE_HORIZONS
    ):

        raise ValueError(
            "Reference horizon must be one or fifteen minutes."
        )

    return int(horizon)


def fit_reference_parameters(
    history,
    *,
    session_date,
    horizon_minutes,
    shape_policy,
    parameter_reference,
):
    """Fit reference parameters from eligible completed sessions.

    Required history columns:

        session_date
        origin_time
        target_time
        horizon
        innovation
        naive_scale

    Innovations are arithmetic target price changes divided by
    the original forecast-time seasonal base scale.

    The caller must establish session completeness and historical
    eligibility before passing observations to this function.

    Returns None when insufficient training sessions are available.
    """

    horizon = _reference_horizon(
        horizon_minutes
    )

    if (
        not isinstance(session_date, date)
        or isinstance(session_date, datetime)
    ):

        raise ValueError(
            "Forecast session must be a calendar date."
        )

    if shape_policy not in (
        "adaptive",
        "dynamic",
    ):

        raise ValueError(
            "Unknown reference shape policy."
        )

    if (
        not isinstance(parameter_reference, str)
        or not parameter_reference.strip()
    ):

        raise ValueError(
            "Nonempty parameter reference required."
        )

    required = {
        "session_date",
        "origin_time",
        "target_time",
        "horizon",
        "innovation",
        "naive_scale",
    }

    if (
        not isinstance(history, pd.DataFrame)
        or not required.issubset(history.columns)
    ):

        raise ValueError(
            "Required historical estimation columns are missing."
        )

    if history.empty:

        return None

    origins = pd.DatetimeIndex(
        history["origin_time"]
    )

    targets = pd.DatetimeIndex(
        history["target_time"]
    )

    if (
        origins.tz is None
        or targets.tz is None
        or origins.hasnans
        or targets.hasnans
    ):

        raise ValueError(
            "Timezone-aware historical timestamps required."
        )

    origins = origins.tz_convert("UTC")
    targets = targets.tz_convert("UTC")

    if (
        not origins.equals(origins.floor("min"))
        or not targets.equals(targets.floor("min"))
    ):

        raise ValueError(
            "Historical timestamps must align with M1 boundaries."
        )

    if origins.has_duplicates:

        raise ValueError(
            "Duplicate historical forecast origins."
        )

    if not history["horizon"].eq(horizon).all():

        raise ValueError(
            "Historical forecast horizons must match."
        )

    if not (
        targets - origins
        == pd.Timedelta(minutes=horizon)
    ).all():

        raise ValueError(
            "Historical target timestamps do not match the horizon."
        )

    dates = pd.DatetimeIndex(
        pd.to_datetime(
            history["session_date"],
            errors="raise",
        )
    ).date

    origin_dates = origins.tz_convert(
        SESSION_TIMEZONE
    ).date

    target_dates = targets.tz_convert(
        SESSION_TIMEZONE
    ).date

    if not (
        np.array_equal(dates, origin_dates)
        and np.array_equal(dates, target_dates)
    ):

        raise ValueError(
            "Historical observations must remain within their session."
        )

    if any(
        historical_date >= session_date
        for historical_date in dates
    ):

        raise ValueError(
            "History contains current or future session observations."
        )

    # Preserve chronological ordering before numerical estimation.
    order = np.argsort(
        origins.asi8,
        kind="stable",
    )

    innovations = history[
        "innovation"
    ].to_numpy(dtype=float)[order]

    naive_scales = history[
        "naive_scale"
    ].to_numpy(dtype=float)[order]

    if (
        not np.isfinite(innovations).all()
        or not np.isfinite(naive_scales).all()
        or (naive_scales <= 0).any()
    ):

        raise ValueError(
            "Invalid historical innovations or naive scales."
        )

    training_sessions = len(
        set(dates)
    )

    if training_sessions < MINIMUM_TRAINING_SESSIONS:

        return None

    second_moment = np.mean(
        innovations**2
    )

    if (
        not np.isfinite(second_moment)
        or second_moment <= 0
    ):

        raise ValueError(
            "Positive finite historical second moment required."
        )

    conditional = None

    if shape_policy == "adaptive":

        correction, nu, _ = (
            fit_adaptive_innovation_shape(
                innovations
            )
        )

    else:

        student_fit = fit_weighted_student_shape(
            innovations
        )

        nu = student_fit["df"]

        # Preserve the original unweighted RMS scale
        # separately from the weighted shape objective.
        correction = np.sqrt(
            np.mean(innovations**2)
        )

        try:

            conditional = MappingProxyType(
                fit_conditional_scale(
                    innovations,
                    naive_scales,
                )
            )

        except ValueError as error:

            # A degenerate conditional covariate need not
            # invalidate the unconditional Student t model.
            if str(error) != (
                "Conditional correction is not estimable."
            ):

                raise

    return ReferenceParameters(
        session_date=session_date,
        horizon_minutes=horizon,
        shape_policy=shape_policy,
        parameter_reference=parameter_reference,
        history_available_through=(
            targets.max().to_pydatetime()
        ),
        training_sessions=training_sessions,
        training_observations=len(innovations),
        scale_correction=float(correction),
        degrees_of_freedom=float(nu),
        conditional_parameters=conditional,
    )


def build_reference_forecast(
    *,
    origin_time,
    horizon_minutes,
    model,
    location,
    base_scale,
    naive_scale,
    seasonal_ready,
    parameters,
):
    """Construct a reference Student t forecast from available inputs.

    No parameter fitting or future observation access occurs here.
    """

    origin = _utc_datetime(
        origin_time
    )

    horizon = _reference_horizon(
        horizon_minutes
    )

    if model not in (
        "C",
        "C-SC",
    ):

        raise ValueError(
            "Unknown reference predictive model."
        )

    if parameters is not None:

        if not isinstance(
            parameters,
            ReferenceParameters,
        ):

            raise TypeError(
                "Reference parameters required."
            )

        forecast_date = pd.Timestamp(
            origin
        ).tz_convert(
            SESSION_TIMEZONE
        ).date()

        if parameters.session_date != forecast_date:

            raise ValueError(
                "Parameter session differs from forecast session."
            )

        if parameters.horizon_minutes != horizon:

            raise ValueError(
                "Parameter horizon differs from forecast horizon."
            )

        if (
            parameters.history_available_through
            >= origin
        ):

            raise ValueError(
                "Historical estimation must precede forecast issuance."
            )

        if (
            model == "C-SC"
            and parameters.shape_policy != "dynamic"
        ):

            raise ValueError(
                "C-SC requires the dynamic reference parameters."
            )

    location = float(location)
    base_scale = float(base_scale)
    naive_scale = float(naive_scale)

    policy = (
        "conditional_scale_expanding_shape"
        if model == "C-SC"
        else "expanding_rms_and_shape"
    )

    if parameters is not None:

        policy = (
            f"{parameters.shape_policy}_{policy}"
        )

    provenance_inputs = {
        "estimation_policy": policy,

        "parameter_reference": (
            parameters.parameter_reference
            if parameters is not None
            else "unavailable"
        ),

        "history_available_through": (
            parameters.history_available_through
            if parameters is not None
            else None
        ),
    }

    def unavailable(reason):

        return PriceForecast(
            origin_time=origin,
            horizon_minutes=horizon,
            model=model,
            provenance=ForecastProvenance(
                **provenance_inputs
            ),
            price_distribution=None,
            readiness_reason=reason,
        )

    if not math.isfinite(location):

        return unavailable(
            "location_unavailable"
        )

    if not seasonal_ready:

        return unavailable(
            "insufficient_seasonal_history"
        )

    if not math.isfinite(base_scale):

        return unavailable(
            "dispersion_unavailable"
        )

    if base_scale <= 0:

        return unavailable(
            "nonpositive_scale"
        )

    # Both scale inputs are required to preserve the
    # reference research's matched-origin eligibility.
    if (
        not math.isfinite(naive_scale)
        or naive_scale <= 0
    ):

        return unavailable(
            "naive_scale_unavailable"
        )

    if parameters is None:

        return unavailable(
            "insufficient_shape_history"
        )

    if model == "C":

        multiplier = (
            parameters.scale_correction
        )

    else:

        if parameters.conditional_parameters is None:

            return unavailable(
                "conditional_scale_unavailable"
            )

        multiplier = float(
            conditional_scale_multiplier(
                naive_scale,
                parameters.conditional_parameters,
            )
        )

    scale = base_scale * multiplier

    if (
        not math.isfinite(scale)
        or scale <= 0
    ):

        return unavailable(
            "invalid_predictive_scale"
        )

    distribution = PriceDistribution(
        location=location,
        scale=scale,
        distribution=TwoPieceStudentT(
            parameters.degrees_of_freedom
        ),
    )

    return PriceForecast(
        origin_time=origin,
        horizon_minutes=horizon,
        model=model,
        provenance=ForecastProvenance(
            **provenance_inputs,
            base_scale=base_scale,
            scale_multiplier=multiplier,
        ),
        price_distribution=distribution,
    )
