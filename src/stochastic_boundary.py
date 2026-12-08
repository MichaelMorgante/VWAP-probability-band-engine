"""Analytical stochastic boundary probability models."""

import numpy as np
from scipy import stats, special


def student_process_probabilities(
    distance,
    variance_time,
    degrees_of_freedom,
):
    """Directional terminal and continuous first-passage probabilities.

    X(u) = sqrt(Lambda) * W(A(u)),
    Lambda = (nu - 2) / chi_square(nu).

    The boundary distance is positive and frozen.
    Variance time includes the integrated predictive variance.
    """

    b, A = np.broadcast_arrays(
        np.asarray(distance, dtype=float),
        np.asarray(variance_time, dtype=float),
    )

    nu = float(degrees_of_freedom)

    if (
        not np.isfinite(b).all()
        or (b <= 0).any()
        or not np.isfinite(A).all()
        or (A < 0).any()
        or not nu > 2
    ):
        raise ValueError(
            "Positive distance, nonnegative variance "
            "and degrees of freedom above two required."
        )

    if np.isinf(nu):

        scale = np.sqrt(A)

    else:

        scale = np.sqrt(A * (nu - 2) / nu)

    z = np.divide(
        b,
        scale,
        out=np.full(b.shape, np.inf),
        where=scale > 0,
    )

    terminal = (
        stats.norm.sf(z)
        if np.isinf(nu)
        else stats.t.sf(z, df=nu)
    )

    return terminal, 2.0 * terminal


def student_first_passage(
    distance,
    variance_time,
    degrees_of_freedom,
):
    """First-passage interval probabilities and remaining mass.

    The variance-time array contains consecutive forecast
    horizon endpoints in increasing temporal order.
    """

    A = np.asarray(variance_time, dtype=float)

    if (
        A.ndim != 1
        or len(A) == 0
        or (np.diff(A) < 0).any()
    ):
        raise ValueError(
            "Nondecreasing one-dimensional variance time required."
        )

    _, reach = student_process_probabilities(
        float(distance),
        A,
        degrees_of_freedom,
    )

    return np.diff(np.r_[0.0, reach, 1.0])

def drifted_brownian_probabilities(
    distance,
    horizon,
    drift,
    variance_rate,
):
    """Directional terminal and continuous reach probabilities.

    X(u) = drift * u + sqrt(variance_rate) * W(u).

    Drift is expressed in common-scale units per minute.
    Variance rate is expressed in squared common-scale
    units per minute.

    For lower-boundary probabilities, reverse the drift.
    """

    b, h, mu, v = np.broadcast_arrays(
        np.asarray(distance, dtype=float),
        np.asarray(horizon, dtype=float),
        np.asarray(drift, dtype=float),
        np.asarray(variance_rate, dtype=float),
    )

    if (
        not all(
            np.isfinite(x).all()
            for x in (b, h, mu, v)
        )
        or (b <= 0).any()
        or (h < 0).any()
        or (v <= 0).any()
    ):
        raise ValueError(
            "Positive distance and variance rate, "
            "nonnegative horizon and finite drift required."
        )

    terminal = np.zeros(b.shape)
    reach = np.zeros(b.shape)

    active = h > 0

    b, h, mu, v = (
        x[active] for x in (b, h, mu, v)
    )

    sd = np.sqrt(v * h)

    z_minus = (b - mu * h) / sd
    z_plus = (b + mu * h) / sd

    tail = stats.norm.sf(z_minus)

    reflected = np.empty_like(tail)

    positive = z_plus >= 0

    # Stable evaluation using the scaled complementary
    # error function, avoiding exponential overflow.
    reflected[positive] = (
        0.5
        * np.exp(-0.5 * z_minus[positive]**2)
        * special.erfcx(
            z_plus[positive] / np.sqrt(2.0)
        )
    )

    negative = ~positive

    reflected[negative] = np.exp(
        2 * b[negative] * mu[negative] / v[negative]
        + special.log_ndtr(-z_plus[negative])
    )

    terminal[active] = tail

    reach[active] = np.minimum(
        tail + reflected, 1.0
    )

    return terminal, reach

def zone_probabilities_from_cdf(cdf):
    """Convert ordered inclusive terminal CDF thresholds into zone masses.

    The final axis contains CDF values at nondecreasing boundaries.
    Repeated boundaries are permitted and produce zero-width zone masses.
    No normalisation, clipping or reordering is performed.
    """
    cdf = np.asarray(cdf, dtype=float)
    if cdf.ndim < 1 or cdf.shape[-1] == 0:
        raise ValueError('At least one CDF threshold is required.')
    if not np.isfinite(cdf).all() or ((cdf < 0) | (cdf > 1)).any():
        raise ValueError('Finite CDF probabilities in [0, 1] are required.')
    if (np.diff(cdf, axis=-1) < 0).any():
        raise ValueError('CDF thresholds must be nondecreasing.')
    shape = cdf.shape[:-1] + (1,)
    return np.diff(np.concatenate([np.zeros(shape), cdf, np.ones(shape)], axis=-1), axis=-1)


def discrete_competing_risk_law(risk, events):
    """Estimate survival, cumulative cause incidence and first-event masses.

    Risk is the number under observation before each event-time step.
    Events has one column per mutually exclusive observed cause.
    A zero risk set with positive remaining survival leaves the suffix
    unavailable. If survival is exhausted, subsequent mass is zero.
    No independent cause extrapolation or probability clipping is used.
    """
    risk = np.asarray(risk, dtype=float)
    events = np.asarray(events, dtype=float)
    if risk.ndim != 1 or risk.size == 0 or events.ndim != 2 or events.shape[0] != risk.size or events.shape[1] == 0:
        raise ValueError('Risk and event-count arrays have incompatible shapes.')
    if not np.isfinite(risk).all() or not np.isfinite(events).all() or (risk < 0).any() or (events < 0).any():
        raise ValueError('Finite nonnegative risk and event counts are required.')
    if (events.sum(axis=1) > risk).any():
        raise ValueError('Events exceed the corresponding risk set.')
    n, causes = events.shape
    law = np.full((n, causes+1), np.nan)
    mass = np.full((n, causes), np.nan)
    survival = 1.0
    cumulative = np.zeros(causes)
    for k in range(n):
        if risk[k] == 0 and survival > 0:
            break
        if risk[k] > 0:
            hazard = events[k] / risk[k]
            mass[k] = survival * hazard
            # Preserve the original protection against floating-point roundoff.
            survival *= max(0.0, 1.0 - hazard.sum())
        else:
            mass[k] = 0.0
        cumulative += mass[k]
        law[k] = np.r_[survival, cumulative]
    return law, mass