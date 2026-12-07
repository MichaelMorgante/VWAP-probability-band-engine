"""Analytical stochastic boundary probability models."""

import numpy as np
from scipy import stats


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