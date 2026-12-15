import numpy as np

from src.boundary_probability import (
    observed_candle_prefix,
    frozen_boundary_events,
    competing_boundary_events,
    brownian_reach_probability,
    empirical_reach_probability,
    directional_reach_benchmarks,
    empirical_conditional_reach_probability,
    coherent_reach_probability,
    causal_episode_starts,
)


def test_brownian_probability():

    distances = np.array([
        0.0, 0.5, 1.0, 2.0, np.inf
    ])

    probability = brownian_reach_probability(
        distances
    )

    assert probability[0] == 1.0
    assert probability[-1] == 0.0

    assert (
        np.diff(probability) <= 0
    ).all()

    np.testing.assert_allclose(
        brownian_reach_probability(1.0),
        0.31731050786291415,
    )


def test_empirical_atoms_and_support():

    excursions = np.array([
        -0.1, 0.5, 0.5, 1.5
    ])

    distances = np.array([
        0.0, 0.5, 0.6, 1.5, 1.6
    ])

    np.testing.assert_allclose(
        empirical_reach_probability(
            excursions,
            distances,
        ),

        [0.75, 0.75, 0.25, 0.25, 0.0],
    )


def test_conditional_probability_decomposition():

    terminal = np.array([
        -1.0, 0.5, 0.5, 1.5
    ])

    excursions = np.array([
        0.0, 0.5, 1.5, 2.0
    ])

    distances = np.array([
        0.5, 1.0, 1.5, 2.0, 2.1
    ])

    conditional = (
        empirical_conditional_reach_probability(
            excursions,
            terminal,
            distances,
        )["probability"]
    )

    terminal_probability = (
        empirical_reach_probability(
            terminal,
            distances,
        )
    )

    reach = coherent_reach_probability(
        terminal_probability,
        conditional,
    )

    np.testing.assert_allclose(
        reach,

        empirical_reach_probability(
            excursions,
            distances,
        ),
    )

    assert (reach >= terminal_probability).all()
    assert (reach <= 1.0).all()

    scalar = empirical_conditional_reach_probability(
        excursions,
        terminal,
        1.0,
    )

    np.testing.assert_allclose(
        scalar["probability"],
        1.0 / 3.0,
    )


def test_unsupported_conditioning():

    result = (
        empirical_conditional_reach_probability(
            np.array([1.0, 2.0]),
            np.array([0.5, 1.0]),
            np.array([0.25]),
        )
    )

    assert result["fallback"].all()

    assert (
        result["conditioning_count"] == 0
    ).all()

    assert (
        (result["probability"] >= 0)
        & (result["probability"] <= 1)
    ).all()


def test_directional_probability_symmetry():

    history = np.array([
        0.0, 0.5, 1.0, 2.0
    ])

    result = directional_reach_benchmarks(
        locations=np.array([100.0]),

        scales=np.array([2.0]),

        boundaries=np.array([
            [96.0, 98.0, 100.0, 102.0, 104.0]
        ]),

        degrees_of_freedom=6.0,

        historical_upper=history,

        historical_lower=history,
    )

    for model in (
        "brownian",
        "empirical",
        "terminal",
    ):

        probability = result[model][0]

        np.testing.assert_allclose(
            probability[:2],
            probability[-2:][::-1],
        )

        assert np.isnan(probability[2])


def test_observation_ambiguity_and_censoring():

    missing = [np.nan] * 4

    paths = np.array([
        [
            [100, 106, 94, 100],
            [100, 102, 98, 100],
        ],

        [
            [106, 107, 94, 100],
            [100, 102, 98, 100],
        ],

        [
            [100, 104, 99, 103],
            missing,
        ],

        [
            [100, 106, 99, 104],
            missing,
        ],

        [
            [100, 105, 99, 104],
            [104, 104, 103, 103],
        ],

    ], dtype=float)

    prefix = observed_candle_prefix(paths)

    locations = np.full(5, 100.0)
    lower = np.full(5, 95.0)
    upper = np.full(5, 105.0)

    events = frozen_boundary_events(
        paths,
        prefix,
        locations,
        upper,
    )

    np.testing.assert_allclose(
        events["reach"],

        [1, 1, np.nan, 1, 1],

        equal_nan=True,
    )

    assert events["first_open_gap"][1] == 1

    assert np.isnan(
        events["terminal_exceedance"][3]
    )

    assert events["recorded_equality"][4] == 1
    assert events["strict_penetration"][4] == 0

    competing = competing_boundary_events(
        paths,
        prefix,
        locations,
        lower,
        upper,
    )

    assert competing.tolist() == [
        "ambiguous",
        "upper_first",
        "censored",
        "upper_first",
        "upper_first",
    ]


def test_causal_episode_rearming():

    direction = np.array([
        1, 1, 1, 1, 1, 1,
        -1, -1, -1, -1, -1, -1,
    ])

    eligible = np.ones(12, dtype=bool)
    eligible[9] = False

    contact = np.array([
        True, False, True, True, False, False,
        True, False, True, False, True, False,
    ])

    separated = np.array([
        False, True, False, False, True, False,
        False, True, False, False, False, True,
    ])

    episodes = causal_episode_starts(
        direction,
        eligible,
        contact,
        separated,
    )

    np.testing.assert_array_equal(
        np.flatnonzero(episodes),
        [2, 8],
    )

    np.testing.assert_array_equal(
        episodes,

        causal_episode_starts(
            -direction,
            eligible,
            contact,
            separated,
        ),
    )

    for stop in range(1, len(direction) + 1):

        np.testing.assert_array_equal(
            episodes[:stop],

            causal_episode_starts(
                direction[:stop],
                eligible[:stop],
                contact[:stop],
                separated[:stop],
            ),
        )