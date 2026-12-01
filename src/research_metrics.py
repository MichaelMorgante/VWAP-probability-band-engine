import numpy as np
import pandas as pd

from scipy import stats, special


def _matched_arrays(*values):
    """
    Validate finite, nonempty, matched one-dimensional arrays.

    Observation matching must be established by the caller
    before passing arrays into statistical evaluation.
    """
    arrays = tuple(
        np.asarray(value, dtype=float)
        for value in values
    )

    if any(
        array.ndim != 1 or array.size == 0
        for array in arrays
    ):
        raise ValueError(
            "Expected nonempty one-dimensional arrays."
        )

    if any(
        array.shape != arrays[0].shape
        for array in arrays
    ):
        raise ValueError(
            "Observation arrays must have identical shapes."
        )

    if any(
        not np.isfinite(array).all()
        for array in arrays
    ):
        raise ValueError(
            "Observation arrays must contain finite values."
        )

    return arrays


def pinball_loss(realised, predicted_quantile, tau):
    """
    Observation-level quantile pinball loss.
    """
    if not 0 < tau < 1:
        raise ValueError(
            "Quantile probability must lie between 0 and 1."
        )

    realised, predicted_quantile = _matched_arrays(
        realised,
        predicted_quantile,
    )

    error = realised - predicted_quantile

    return np.maximum(
        tau * error,
        (tau - 1) * error,
    )


def gaussian_scores(realised, location, scale, quantiles):
    """
    Observation-level Gaussian predictive scores.

    Scale denotes predictive standard deviation.

    Returns absolute errors, negative log-likelihood,
    analytical CRPS, individual quantile pinball losses,
    mean pinball loss, standardised errors and PIT values.
    """
    realised, location, scale = _matched_arrays(
        realised,
        location,
        scale,
    )

    if (scale <= 0).any():
        raise ValueError(
            "Predictive scales must be strictly positive."
        )

    quantiles = np.asarray(
        quantiles,
        dtype=float,
    )

    if (
        quantiles.ndim != 1
        or quantiles.size == 0
        or not np.isfinite(quantiles).all()
        or (quantiles <= 0).any()
        or (quantiles >= 1).any()
        or not (np.diff(quantiles) > 0).all()
    ):
        raise ValueError(
            "Expected strictly increasing quantiles "
            "between 0 and 1."
        )

    error = realised - location
    z = error / scale

    scores = pd.DataFrame({
        "MAE": np.abs(error),

        "NLL": (
            0.5 * np.log(2 * np.pi)
            + np.log(scale)
            + 0.5 * z**2
        ),

        "CRPS": scale * (
            z * (2 * stats.norm.cdf(z) - 1)
            + 2 * stats.norm.pdf(z)
            - 1 / np.sqrt(np.pi)
        ),
    })

    pinball_columns = []

    for index, tau in enumerate(quantiles):

        predicted_quantile = (
            location + scale * stats.norm.ppf(tau)
        )

        column = f"pinball_{index}"

        scores[column] = pinball_loss(
            realised,
            predicted_quantile,
            tau,
        )

        pinball_columns.append(column)

    scores["Mean pinball"] = (
        scores[pinball_columns].mean(axis=1)
    )

    scores["z"] = z
    scores["PIT"] = stats.norm.cdf(z)

    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError(
            "Nonfinite predictive scores encountered."
        )

    return scores


def interval_hits(realised, lower, upper):
    """
    Observation-level interval exceedance indicators.

    Values exactly on a boundary are considered inside.
    """
    realised, lower, upper = _matched_arrays(
        realised,
        lower,
        upper,
    )

    if (lower > upper).any():
        raise ValueError(
            "Lower boundaries cannot exceed upper boundaries."
        )

    return (
        realised < lower,
        realised > upper,
    )


def session_bootstrap_means(
    values: pd.DataFrame,
    session_labels: pd.Series,
    *,
    replications: int,
    seed: int,
    block_length: int = 1,
):
    """
    Observation-weighted session bootstrap means.

    All columns use identical session draws, preserving
    paired comparisons across models and metrics.

    A block length of one reproduces independent
    complete-session resampling.

    Longer blocks preserve chronological dependence
    within consecutive observed sessions.
    """
    if values.empty:
        raise ValueError(
            "Bootstrap values cannot be empty."
        )

    if not values.index.equals(session_labels.index):
        raise ValueError(
            "Values and session labels must be aligned."
        )

    if session_labels.isna().any():
        raise ValueError(
            "Session labels cannot contain missing values."
        )

    if not np.isfinite(
        values.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Bootstrap values must be finite."
        )

    if (
        not isinstance(replications, (int, np.integer))
        or replications < 2
    ):
        raise ValueError(
            "At least two bootstrap replications required."
        )

    session_counts = (
        session_labels.groupby(
            session_labels,
            sort=True,
        ).size()
    )

    session_ids = session_counts.index
    number_of_sessions = len(session_ids)

    if number_of_sessions < 2:
        raise ValueError(
            "At least two sessions required."
        )

    if (
        not isinstance(block_length, (int, np.integer))
        or block_length < 1
        or block_length > number_of_sessions
    ):
        raise ValueError(
            "Invalid session bootstrap block length."
        )

    session_totals = (
        values.groupby(
            session_labels,
            sort=True,
        )
        .sum()
        .reindex(session_ids)
    )

    rng = np.random.default_rng(seed)

    if block_length == 1:

        # Preserve the original Phase 2 bootstrap.
        draws = rng.integers(
            low=0,
            high=number_of_sessions,
            size=(replications, number_of_sessions),
        )

    else:

        number_of_blocks = int(
            np.ceil(
                number_of_sessions / block_length
            )
        )

        starts = rng.integers(
            low=0,
            high=number_of_sessions - block_length + 1,
            size=(replications, number_of_blocks),
        )

        draws = (
            starts[:, :, None]
            + np.arange(block_length)
        ).reshape(
            replications,
            -1,
        )[:, :number_of_sessions]

    sampled_counts = (
        session_counts.to_numpy()[draws]
        .sum(axis=1)
    )

    bootstrap_results = {}

    for column in values.columns:

        totals = (
            session_totals[column]
            .to_numpy(dtype=float)
        )

        sampled_totals = (
            totals[draws].sum(axis=1)
        )

        bootstrap_results[column] = (
            sampled_totals / sampled_counts
        )

    return pd.DataFrame(bootstrap_results)

def standardized_student_t_crps(realised, degrees_of_freedom):
    """
    CRPS of a zero-mean, unit-variance Student's t
    distribution.

    Observations must already be expressed in
    standardised innovation units.
    """
    realised, = _matched_arrays(realised)

    nu = float(degrees_of_freedom)

    if not np.isfinite(nu) or nu <= 2:
        raise ValueError(
            "Degrees of freedom must exceed two."
        )

    multiplier = np.sqrt((nu - 2) / nu)

    x = realised / multiplier

    constant = (
        2 * np.sqrt(nu) / (nu - 1)
        * np.exp(
            special.betaln(0.5, nu - 0.5)
            - 2 * special.betaln(0.5, nu / 2)
        )
    )

    scores = multiplier * (
        x * (2 * stats.t.cdf(x, df=nu) - 1)

        + 2 * stats.t.pdf(x, df=nu)
        * (nu + x**2) / (nu - 1)

        - constant
    )

    return scores


def empirical_crps(realised, historical_sample):
    """
    Exact CRPS of an equally weighted empirical
    predictive distribution.

    Uses sorted observations and cumulative sums
    rather than constructing a pairwise distance matrix.
    """
    realised, = _matched_arrays(realised)

    historical_sample, = _matched_arrays(
        historical_sample
    )

    sample = np.sort(historical_sample)

    n = len(sample)

    cumulative = np.r_[
        0.0,
        np.cumsum(sample),
    ]

    counts = np.searchsorted(
        sample,
        realised,
        side="right",
    )

    absolute_distance = (
        realised * counts
        - cumulative[counts]

        + cumulative[-1]
        - cumulative[counts]

        - realised * (n - counts)
    ) / n

    pairwise_term = np.dot(
        2 * np.arange(n) - n + 1,
        sample,
    ) / n**2

    return absolute_distance - pairwise_term