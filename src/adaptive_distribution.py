
"""Independent predictive and descriptive occupancy band snapshots."""

from dataclasses import dataclass
from datetime import datetime

import numpy as np
from scipy.special import ndtri
from scipy.stats import t


@dataclass(frozen=True)
class InnovationShape:
    quantile_levels: tuple[float, ...]
    scale_correction: float
    degrees_of_freedom: float
    student_t_quantiles: tuple[float, ...]
    empirical_quantiles: tuple[float, ...]
    empirical_sample_size: int


@dataclass(frozen=True)
class PredictiveSnapshot:
    origin_time: datetime
    horizon_minutes: int
    model: str
    distribution_family: str
    location: float
    base_scale: float
    scale: float
    scale_correction: float | None
    degrees_of_freedom: float | None
    empirical_sample_size: int | None
    quantile_levels: tuple[float, ...]
    quantiles: tuple[float, ...]
    readiness_reason: str

    @property
    def ready(self) -> bool:
        return self.readiness_reason == "ok"


@dataclass(frozen=True)
class OccupancySnapshot:
    origin_time: datetime
    reference: float
    residual_sample_size: int
    quantile_levels: tuple[float, ...]
    quantiles: tuple[float, ...]
    readiness_reason: str

    @property
    def ready(self) -> bool:
        return self.readiness_reason == "ok"


def _quantile_levels(probabilities):
    levels = np.asarray(probabilities, dtype=float)

    if (
        levels.ndim != 1
        or levels.size == 0
        or not np.isfinite(levels).all()
        or np.any((levels <= 0) | (levels >= 1))
        or np.any(np.diff(levels) <= 0)
    ):
        raise ValueError(
            "Quantile levels must be strictly increasing in (0, 1)."
        )

    return tuple(levels.tolist())


def prepare_innovation_shape(
    correction,
    nu,
    empirical,
    probabilities,
):
    """Prepare horizon-specific shape inputs once per training update."""

    levels = _quantile_levels(probabilities)
    empirical = np.asarray(empirical, dtype=float)

    if not np.isfinite(correction) or correction <= 0:
        raise ValueError(
            "Scale correction must be finite and positive."
        )

    if not np.isfinite(nu) or nu <= 2:
        raise ValueError(
            "Student's t degrees of freedom must exceed two."
        )

    if (
        empirical.ndim != 1
        or empirical.size < 2
        or not np.isfinite(empirical).all()
        or not np.isclose(
            empirical.mean(), 0.0, atol=1e-10
        )
        or not np.isclose(
            empirical.var(),
            1.0,
            rtol=1e-10,
            atol=1e-10,
        )
    ):
        raise ValueError(
            "Empirical innovations must have mean zero and variance one."
        )

    student = (
        np.sqrt((nu - 2) / nu)
        * t.ppf(levels, df=nu)
    )

    empirical_q = np.quantile(
        empirical,
        levels,
        method="inverted_cdf",
    )

    return InnovationShape(
        quantile_levels=levels,
        scale_correction=float(correction),
        degrees_of_freedom=float(nu),
        student_t_quantiles=tuple(student.tolist()),
        empirical_quantiles=tuple(empirical_q.tolist()),
        empirical_sample_size=int(empirical.size),
    )


def build_predictive_snapshot(
    *,
    origin_time,
    horizon_minutes,
    model,
    location,
    base_scale,
    probabilities,
    seasonal_ready,
    shape=None,
):
    """Construct a predictive snapshot using already-available causal inputs."""

    families = {
        "A": "gaussian",
        "B": "gaussian",
        "C": "student_t",
        "D": "empirical",
    }

    if model not in families:
        raise ValueError(
            f"Unknown predictive model: {model}"
        )

    if (
        not isinstance(horizon_minutes, (int, np.integer))
        or horizon_minutes <= 0
    ):
        raise ValueError(
            "Forecast horizon must be a positive integer."
        )

    levels = _quantile_levels(probabilities)

    if (
        shape is not None
        and shape.quantile_levels != levels
    ):
        raise ValueError(
            "Shape and snapshot quantile levels differ."
        )

    location = float(location)
    base_scale = float(base_scale)

    scale = np.nan
    correction = 1.0 if model == "A" else None

    nu = None
    sample_size = None
    quantiles = ()
    reason = "ok"

    if not np.isfinite(location):
        reason = "location_unavailable"

    elif not seasonal_ready:
        reason = "insufficient_seasonal_history"

    elif not np.isfinite(base_scale):
        reason = "dispersion_unavailable"

    elif base_scale <= 0:
        reason = "nonpositive_scale"

    elif model != "A" and shape is None:
        reason = "insufficient_shape_history"

    else:

        if model != "A":
            correction = shape.scale_correction

        scale = base_scale * correction

        if model in ("A", "B"):

            standard = ndtri(levels)

        elif model == "C":

            nu = shape.degrees_of_freedom

            standard = np.asarray(
                shape.student_t_quantiles
            )

        else:

            sample_size = shape.empirical_sample_size

            standard = np.asarray(
                shape.empirical_quantiles
            )

        prices = location + scale * standard

        if (
            not np.isfinite(scale)
            or scale <= 0
            or not np.isfinite(prices).all()
        ):
            reason = "invalid_quantiles"

        else:
            quantiles = tuple(prices.tolist())

    return PredictiveSnapshot(
        origin_time=origin_time,
        horizon_minutes=int(horizon_minutes),
        model=model,
        distribution_family=families[model],
        location=location,
        base_scale=base_scale,
        scale=float(scale),
        scale_correction=correction,
        degrees_of_freedom=nu,
        empirical_sample_size=sample_size,
        quantile_levels=levels,
        quantiles=quantiles,
        readiness_reason=reason,
    )


def build_occupancy_snapshot(
    *,
    origin_time,
    reference,
    residuals,
    lookback,
    probabilities,
):
    """Construct descriptive local bands from the latest causal residuals."""

    if (
        not isinstance(lookback, (int, np.integer))
        or lookback <= 0
    ):
        raise ValueError(
            "Lookback must be a positive integer."
        )

    levels = _quantile_levels(probabilities)

    residuals = np.asarray(
        residuals,
        dtype=float,
    )

    if residuals.ndim != 1:
        raise ValueError(
            "Residuals must be one-dimensional."
        )

    window = residuals[-lookback:]

    count = int(
        np.isfinite(window).sum()
    )

    reference = float(reference)

    quantiles = ()
    reason = "ok"

    if not np.isfinite(reference):
        reason = "reference_unavailable"

    elif count < lookback:
        reason = "insufficient_residual_history"

    else:

        prices = reference + np.quantile(
            window,
            levels,
            method="linear",
        )

        if not np.isfinite(prices).all():
            reason = "invalid_quantiles"

        else:
            quantiles = tuple(prices.tolist())

    return OccupancySnapshot(
        origin_time=origin_time,
        reference=reference,
        residual_sample_size=count,
        quantile_levels=levels,
        quantiles=quantiles,
        readiness_reason=reason,
    )
