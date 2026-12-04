"""Boundary-reach probabilities and causal interaction mathematics.

Terminal exceedance, prospective reach and observed boundary
interactions retain distinct mathematical interpretations.
"""

import numpy as np

from scipy.stats import norm as gaussian_reference

from src.dynamic_distribution import TwoPieceStudentT



def observed_candle_prefix(paths):

    """
    Validate observed OHLC geometry and identify
    consecutive follow-up before the first gap.
    """

    assert paths.ndim == 3
    assert paths.shape[2] == 4

    finite = np.isfinite(
        paths
    ).all(axis=2)

    missing = np.isnan(
        paths
    ).all(axis=2)

    assert (
        finite | missing
    ).all(), "Malformed OHLC observation."

    observed = paths[finite]

    assert (
        observed[:, 1] >= observed[:, 2]
    ).all()

    assert (
        observed[:, 1] >= observed[:, 0]
    ).all()

    assert (
        observed[:, 1] >= observed[:, 3]
    ).all()

    assert (
        observed[:, 2] <= observed[:, 0]
    ).all()

    assert (
        observed[:, 2] <= observed[:, 3]
    ).all()

    return np.logical_and.accumulate(
        finite,
        axis=1,
    )


def frozen_boundary_events(
    paths,
    prefix,
    origin_close,
    boundary,
):

    """
    Observe prospective directional threshold
    interactions with a frozen boundary.

    Unknown binary outcomes are represented by NaN.

    first_step = 0 means no identified first reach,
    not necessarily a negative event.
    """

    origin_close = np.asarray(
        origin_close,
        dtype=float,
    )

    boundary = np.asarray(
        boundary,
        dtype=float,
    )

    direction = np.sign(
        boundary - origin_close
    )

    active = (
        np.isfinite(boundary)

        & np.isfinite(origin_close)

        & (direction != 0)
    )

    complete = prefix.all(axis=1)

    extreme = np.where(
        direction[:, None] > 0,

        paths[:, :, 1],

        paths[:, :, 2],
    )

    signed_penetration = (
        direction[:, None]

        * (extreme - boundary[:, None])
    )

    reached = (
        prefix

        & active[:, None]

        & (signed_penetration >= 0)
    )

    penetrated = (
        prefix

        & active[:, None]

        & (signed_penetration > 0)
    )

    recorded_equality = (
        prefix

        & active[:, None]

        & (
            paths == boundary[:, None, None]
        ).any(axis=2)
    )


    def observed_label(indicator):

        positive = indicator.any(axis=1)

        label = np.where(
            positive,

            1.0,

            np.where(
                complete,
                0.0,
                np.nan,
            ),
        )

        return np.where(
            active,
            label,
            np.nan,
        )


    reach = observed_label(reached)

    strict = observed_label(penetrated)

    equality = observed_label(
        recorded_equality
    )

    known_reach = reached.any(axis=1)

    first_index = reached.argmax(axis=1)

    first_step = np.where(
        known_reach,

        first_index + 1,

        0,
    )

    first_open = paths[
        np.arange(len(paths)),
        first_index,
        0,
    ]

    first_open_displacement = (
        direction * (
            first_open - boundary
        )
    )


    # A strict opening gap is distinct from
    # an opening exactly at the boundary.

    first_open_gap = np.where(
        known_reach,

        (
            first_open_displacement > 0
        ).astype(float),

        np.where(
            active & complete,
            0.0,
            np.nan,
        ),
    )

    first_open_equality = np.where(
        known_reach,

        (
            first_open_displacement == 0
        ).astype(float),

        np.where(
            active & complete,
            0.0,
            np.nan,
        ),
    )

    terminal = np.where(
        active & complete,

        (
            direction

            * (
                paths[:, -1, 3]
                - boundary
            )

            >= 0

        ).astype(float),

        np.nan,
    )

    terminal_strict = np.where(
        active & complete,

        (
            direction

            * (
                paths[:, -1, 3]
                - boundary
            )

            > 0

        ).astype(float),

        np.nan,
    )


    # Necessary observed event inclusions.

    assert not (
        (terminal == 1)

        & (reach != 1)
    ).any()

    assert not (
        (terminal_strict == 1)

        & (strict != 1)
    ).any()

    assert not (
        (strict == 1)

        & (reach != 1)
    ).any()

    assert not (
        (equality == 1)

        & (reach != 1)
    ).any()

    assert not (
        (first_open_gap == 1)

        & (reach != 1)
    ).any()


    return {
        "direction": direction,

        "initial_coincidence": (
            boundary == origin_close
        ),

        "reach": reach,

        "strict_penetration": strict,

        "recorded_equality": equality,

        "first_step": first_step,

        "first_open_gap": first_open_gap,

        "first_open_equality": (
            first_open_equality
        ),

        "terminal_exceedance": terminal,

        "terminal_strict_exceedance": (
            terminal_strict
        ),
    }


def competing_boundary_events(
    paths,
    prefix,
    origin_close,
    lower,
    upper,
):

    """
    Identify observed upper-first, lower-first,
    neither, ambiguous or censored outcomes.

    A distinct enclosing boundary pair is required.
    """

    origin_close = np.asarray(
        origin_close,
        dtype=float,
    )

    lower = np.asarray(
        lower,
        dtype=float,
    )

    upper = np.asarray(
        upper,
        dtype=float,
    )

    eligible = (
        (lower < origin_close)

        & (origin_close < upper)
    )

    upper_event = frozen_boundary_events(
        paths,
        prefix,
        origin_close,
        upper,
    )

    lower_event = frozen_boundary_events(
        paths,
        prefix,
        origin_close,
        lower,
    )

    u = upper_event["first_step"]
    l = lower_event["first_step"]

    outcome = np.full(
        len(paths),

        "not_enclosed",

        dtype="<U20",
    )

    outcome[eligible] = "censored"

    outcome[
        eligible

        & (u == 0)

        & (l == 0)

        & prefix.all(axis=1)
    ] = "neither"

    outcome[
        eligible

        & (u > 0)

        & (
            (l == 0) | (u < l)
        )
    ] = "upper_first"

    outcome[
        eligible

        & (l > 0)

        & (
            (u == 0) | (l < u)
        )
    ] = "lower_first"

    simultaneous_candle = (
        eligible

        & (u > 0)

        & (u == l)
    )

    first_open = paths[
        np.arange(len(paths)),

        np.maximum(u - 1, 0),

        0,
    ]

    outcome[
        simultaneous_candle
    ] = "ambiguous"

    outcome[
        simultaneous_candle

        & (first_open >= upper)
    ] = "upper_first"

    outcome[
        simultaneous_candle

        & (first_open <= lower)
    ] = "lower_first"

    return outcome


def brownian_reach_probability(distance):

    """
    Driftless Brownian first-passage probability
    with matched terminal predictive variance.
    """

    distance = np.asarray(
        distance,
        dtype=float,
    )

    assert not np.isnan(distance).any()

    assert (distance >= 0).all()

    return 2.0 * gaussian_reference.sf(
        distance
    )


def empirical_reach_probability(
    sorted_excursions,
    distance,
):

    """
    Evaluate the inclusive empirical survival
    probability P(excursion >= distance).

    Empirical atoms are retained.

    Zero probabilities beyond historical support
    are not interpreted as physical impossibility.
    """

    excursions = np.asarray(
        sorted_excursions,
        dtype=float,
    )

    distance = np.asarray(
        distance,
        dtype=float,
    )

    assert excursions.ndim == 1

    assert len(excursions) > 0

    assert np.isfinite(excursions).all()

    assert not np.isnan(distance).any()

    assert (distance >= 0).all()

    assert (
        np.diff(excursions) >= 0
    ).all()

    index = np.searchsorted(
        excursions,
        distance,
        side="left",
    )

    return (
        len(excursions) - index
    ) / len(excursions)


def directional_reach_benchmarks(
    locations,
    scales,
    boundaries,
    degrees_of_freedom,
    historical_upper,
    historical_lower,
):

    """
    Evaluate both reach benchmarks and the
    existing directional terminal probability
    against identical frozen boundaries.
    """

    locations = np.asarray(
        locations,
        dtype=float,
    )

    scales = np.asarray(
        scales,
        dtype=float,
    )

    boundaries = np.asarray(
        boundaries,
        dtype=float,
    )

    assert boundaries.ndim == 2

    assert boundaries.shape[0] == len(
        locations
    )

    assert scales.shape == locations.shape

    assert np.isfinite(locations).all()

    assert np.isfinite(scales).all()

    assert np.isfinite(boundaries).all()

    assert (scales > 0).all()

    displacement = (
        boundaries - locations[:, None]
    )

    direction = np.sign(displacement)

    distance = (
        np.abs(displacement)
        / scales[:, None]
    )

    active = direction != 0

    brownian = brownian_reach_probability(
        distance
    )

    empirical_upper = (
        empirical_reach_probability(
            historical_upper,
            distance,
        )
    )

    empirical_lower = (
        empirical_reach_probability(
            historical_lower,
            distance,
        )
    )

    empirical = np.where(
        direction > 0,
        empirical_upper,
        empirical_lower,
    )

    historical_maximum = np.where(
        direction > 0,
        historical_upper[-1],
        historical_lower[-1],
    )

    outside_support = (
        distance > historical_maximum
    )

    # Symmetric variance-standardised Student t.
    # This is a terminal tail, not a reach model.

    innovation_law = TwoPieceStudentT(
        float(degrees_of_freedom)
    )

    terminal = innovation_law.sf(
        distance
    )

    for probability in (
        brownian,
        empirical,
        terminal,
    ):

        assert np.isfinite(
            probability
        ).all()

        assert (
            (probability >= 0)
            & (probability <= 1)
        ).all()


    # Coincident initial conditions remain
    # excluded from positive-distance analysis.

    brownian = np.where(
        active,
        brownian,
        np.nan,
    )

    empirical = np.where(
        active,
        empirical,
        np.nan,
    )

    terminal = np.where(
        active,
        terminal,
        np.nan,
    )


    return {
        "direction": direction,

        "distance": distance,

        "active": active,

        "brownian": brownian,

        "empirical": empirical,

        "terminal": terminal,

        "outside_empirical_support": (
            active & outside_support
        ),
    }


def empirical_conditional_reach_probability(
    sorted_excursions,
    sorted_terminal,
    distance,
):

    """
    Estimate P(reach | no terminal exceedance).

    The historical terminal and excursion
    samples must originate from paired
    observations satisfying event nesting.

    Inclusive survival counts retain atoms.
    """

    excursions = np.asarray(
        sorted_excursions,
        dtype=float,
    )

    terminal = np.asarray(
        sorted_terminal,
        dtype=float,
    )

    distance = np.asarray(
        distance,
        dtype=float,
    )

    assert excursions.ndim == 1
    assert terminal.shape == excursions.shape

    n = len(excursions)

    assert n > 0

    assert not np.isnan(distance).any()
    assert (distance >= 0).all()

    # Number of historical excursions
    # strictly below the boundary distance.

    excursion_below = np.searchsorted(
        excursions,
        distance,
        side="left",
    )

    # Number of historical terminal outcomes
    # strictly below the boundary distance.

    terminal_below = np.searchsorted(
        terminal,
        distance,
        side="left",
    )

    conditional_count = (
        terminal_below - excursion_below
    )

    assert (conditional_count >= 0).all()

    assert (
        conditional_count <= terminal_below
    ).all()

    supported = terminal_below > 0

    # Explicit analytical reference only where
    # the empirical conditioning event is empty.

    gaussian_tail = gaussian_reference.sf(
        distance
    )

    brownian_conditional = (
        gaussian_tail
        / (1.0 - gaussian_tail)
    )

    probability = np.divide(
        conditional_count,

        terminal_below,

        out=np.array(brownian_conditional, copy=True),

        where=supported,
    )

    assert np.isfinite(probability).all()

    assert (
        (probability >= 0)
        & (probability <= 1)
    ).all()

    return {
        "probability": probability,

        "conditioning_count": terminal_below,

        "conditional_reach_count": (
            conditional_count
        ),

        "fallback": ~supported,
    }


def coherent_reach_probability(
    terminal_probability,
    conditional_probability,
    *,
    tolerance=1e-12,
):

    """
    Combine terminal exceedance and conditional
    reach through mutually exclusive events.
    """

    terminal = np.asarray(
        terminal_probability,
        dtype=float,
    )

    conditional = np.asarray(
        conditional_probability,
        dtype=float,
    )

    assert np.isfinite(terminal).all()
    assert np.isfinite(conditional).all()

    assert (
        (terminal >= 0)
        & (terminal <= 1)
    ).all()

    assert (
        (conditional >= 0)
        & (conditional <= 1)
    ).all()

    reach = (
        terminal
        + (1.0 - terminal) * conditional
    )

    assert (reach >= terminal - tolerance).all()
    assert (reach <= 1.0 + tolerance).all()

    return reach


def causal_episode_starts(
    direction,
    eligible,
    contact,
    separated,
):

    """
    Identify distinct directional interactions
    using previously observed separation.

    Episode selection is available at completion
    of the corresponding contact candle.
    """

    direction = np.asarray(direction)
    eligible = np.asarray(eligible, dtype=bool)
    contact = np.asarray(contact, dtype=bool)
    separated = np.asarray(separated, dtype=bool)

    starts = np.zeros(len(direction), dtype=bool)

    armed_direction = 0

    for i in range(len(direction)):

        if not eligible[i]:

            armed_direction = 0

            continue

        current_direction = direction[i]

        if armed_direction != current_direction:

            armed_direction = 0

        if contact[i]:

            starts[i] = (
                armed_direction == current_direction
            )

            armed_direction = 0

        elif separated[i]:

            armed_direction = current_direction

    return starts
