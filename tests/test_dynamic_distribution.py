
"""Numerical and probability-semantics tests for innovation distributions."""

import numpy as np
import pytest

from scipy import integrate, special, stats

from src.dynamic_distribution import (
    Empirical,
    Gaussian,
    Mixture,
    TwoPieceStudentT,
    cross_distance,
    distance_matrix,
    fit_skew_student,
)


@pytest.mark.parametrize(
    "df",
    [2.1, 4.0, 7.0, 200.0],
)
def test_symmetric_student_reproduces_reference(df):

    model = TwoPieceStudentT(df)

    scale = np.sqrt((df - 2) / df)

    x = np.linspace(-5, 5, 101)

    p = np.array([
        .0001, .005, .05, .5,
        .95, .995, .9999,
    ])

    np.testing.assert_allclose(
        model.cdf(x),
        stats.t.cdf(x / scale, df),
        atol=1e-13,
    )

    np.testing.assert_allclose(
        model.logpdf(x),
        stats.t.logpdf(x, df, scale=scale),
        atol=1e-12,
    )

    np.testing.assert_allclose(
        model.ppf(p),
        scale * stats.t.ppf(p, df),
        atol=1e-9,
    )

    u = x / scale

    constant = (
        2 * np.sqrt(df) / (df - 1)
        * np.exp(
            special.betaln(.5, df - .5)
            - 2 * special.betaln(.5, df / 2)
        )
    )

    expected = scale * (
        u * (2 * stats.t.cdf(u, df) - 1)

        + 2 * stats.t.pdf(u, df)
        * (df + u**2) / (df - 1)

        - constant
    )

    np.testing.assert_allclose(
        model.crps(x),
        expected,
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.parametrize(
    "df,skew",
    [
        (3.1, .5),
        (6., .8),
        (6., 1.25),
        (12., 2.),
    ],
)
def test_asymmetric_moments_density_and_inverse(
    df,
    skew,
):

    model = TwoPieceStudentT(df, skew)

    split = model.integration_points[0]

    for power, target in [
        (0, 1),
        (1, 0),
        (2, 1),
    ]:

        def integrand(x):

            return (
                x**power
                * float(np.exp(model.logpdf(x)))
            )

        value = (
            integrate.quad(
                integrand,
                -np.inf,
                split,
                epsabs=1e-8,
            )[0]

            + integrate.quad(
                integrand,
                split,
                np.inf,
                epsabs=1e-8,
            )[0]
        )

        assert value == pytest.approx(
            target,
            abs=2e-7,
        )

    p = np.array([
        .000001,
        .005,
        .05,
        .15,
        .5,
        .85,
        .95,
        .995,
        .999999,
    ])

    q = model.ppf(p)

    assert np.all(np.diff(q) > 0)

    np.testing.assert_allclose(
        model.cdf(q),
        p,
        atol=1e-9,
    )

    np.testing.assert_allclose(
        model.cdf(q) + model.sf(q),
        1,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        model.cdf(q),
        model.cdf_left(q),
    )


@pytest.mark.parametrize(
    "skew",
    [.7, 1.4],
)
def test_asymmetric_absolute_moment_and_crps(skew):

    model = TwoPieceStudentT(5.5, skew)

    for y in [-2., 0., 1.5]:

        edges = [
            -np.inf,

            *sorted([
                y,
                *model.integration_points,
            ]),

            np.inf,
        ]

        expected_abs = sum(
            integrate.quad(
                lambda x: (
                    abs(x - y)
                    * float(np.exp(model.logpdf(x)))
                ),
                a,
                b,
            )[0]

            for a, b in zip(
                edges[:-1],
                edges[1:],
            )
        )

        assert model.abs_moment(y) == pytest.approx(
            expected_abs,
            abs=1e-8,
        )

        expected_crps = sum(
            integrate.quad(
                lambda x: float(
                    model.cdf(x)**2

                    if x < y

                    else model.sf(x)**2
                ),

                a,
                b,
            )[0]

            for a, b in zip(
                edges[:-1],
                edges[1:],
            )
        )

        assert model.crps(y) == pytest.approx(
            expected_crps,
            abs=1e-8,
        )


def test_skew_fit_recovers_asymmetry_and_nests_symmetric_model():

    true = TwoPieceStudentT(7., .8)

    z = true.ppf(
        (np.arange(2000) + .5) / 2000
    )

    fitted = fit_skew_student(z, 7.)

    assert fitted.skew == pytest.approx(
        .8,
        abs=.015,
    )

    assert (
        fitted.logpdf(z).mean()

        >= TwoPieceStudentT(7.).logpdf(z).mean()
    )


def test_empirical_atoms_and_exact_crps():

    d = Empirical([
        -2., 0., 0., 1., 3.,
    ])

    atom = d.sample[1]

    assert d.cdf(atom) == pytest.approx(.6)

    assert d.cdf_left(atom) == pytest.approx(.2)

    assert d.sf(atom) == pytest.approx(.4)

    assert d.ppf(.6) == atom

    y = np.array([
        -10., 0., atom, 10.,
    ])

    exact = (
        np.abs(
            y[:, None] - d.sample
        ).mean(axis=1)

        - .5 * np.abs(
            d.sample[:, None] - d.sample
        ).mean()
    )

    np.testing.assert_allclose(
        d.crps(y),
        exact,
        atol=1e-12,
    )

    with pytest.raises(TypeError):

        d.logpdf(y)


def test_mixture_cross_distance_and_crps():

    components = (
        Gaussian(),
        TwoPieceStudentT(6., .8),
        Empirical([-3., 0., 0., 2.]),
    )

    w = np.array([.2, .5, .3])

    matrix, errors = distance_matrix(
        components
    )

    mix = Mixture(
        components,
        w,
        distances=matrix,
    )

    assert np.allclose(matrix, matrix.T)

    assert (errors >= 0).all()

    assert mix.mean == 0
    assert mix.variance == 1

    grid = np.linspace(-10, 10, 1001)

    assert np.all(
        np.diff(mix.cdf(grid)) >= -1e-12
    )

    np.testing.assert_allclose(
        mix.cdf(grid) + mix.sf(grid),
        1,
        atol=1e-12,
    )

    for y in [-2., 0., 1.]:

        edges = [
            -np.inf,

            *sorted(set([
                y,
                *mix.integration_points,
                *components[2].sample,
            ])),

            np.inf,
        ]

        expected = sum(
            integrate.quad(
                lambda x: float(
                    mix.cdf(x)**2

                    if x < y

                    else mix.sf(x)**2
                ),

                a,
                b,
            )[0]

            for a, b in zip(
                edges[:-1],
                edges[1:],
            )
        )

        assert mix.crps(y) == pytest.approx(
            expected,
            abs=1e-8,
        )

        weighted_crps = sum(
            weight * d.crps(y)

            for weight, d in zip(
                w,
                components,
            )
        )

        assert (
            mix.crps(y)
            <= weighted_crps + 1e-9
        )

    with pytest.raises(TypeError):

        mix.logpdf(0.)


def test_generalised_mixture_inverse_at_atoms_and_extreme_tails():

    empirical = Empirical([
        -2., 0., 0., 3.,
    ])

    mix = Mixture(
        (Gaussian(), empirical),
        [.4, .6],
    )

    for atom in np.unique(empirical.sample):

        p = (
            mix.cdf_left(atom)
            + mix.cdf(atom)
        ) / 2

        assert mix.ppf(p) == atom

    probabilities = np.linspace(
        .00001,
        .99999,
        201,
    )

    q = mix.ppf(probabilities)

    assert (
        np.diff(q) >= -1e-10
    ).all()

    assert (
        mix.cdf_left(q)
        <= probabilities + 1e-9
    ).all()

    assert (
        mix.cdf(q)
        >= probabilities - 1e-9
    ).all()

    lo, hi = mix.ppf([.005, .995])

    lower = mix.cdf_left(lo)
    upper = mix.sf(hi)

    interval = (
        mix.cdf(hi)
        - mix.cdf_left(lo)
    )

    assert (
        lower + upper + interval
    ) == pytest.approx(1.)


def test_degenerate_and_continuous_mixtures():

    g = Gaussian()
    t = TwoPieceStudentT(8.)
    d = Empirical([-1., 1.])

    x = np.array([-2., 0., 3.])

    p = np.array([.005, .5, .995])

    singleton = Mixture(
        (g, d),
        [1., 0.],
    )

    assert singleton.continuous

    np.testing.assert_allclose(
        singleton.crps(x),
        g.crps(x),
    )

    np.testing.assert_allclose(
        singleton.ppf(p),
        g.ppf(p),
    )

    np.testing.assert_allclose(
        singleton.logpdf(x),
        g.logpdf(x),
    )

    mix = Mixture(
        (g, t),
        [.25, .75],
    )

    np.testing.assert_allclose(
        np.exp(mix.logpdf(x)),

        .25 * np.exp(g.logpdf(x))
        + .75 * np.exp(t.logpdf(x)),
    )

    same, error = cross_distance(
        g,
        Gaussian(),
    )

    assert same == pytest.approx(
        g.self_distance,
        abs=1e-8,
    )

    assert error < 1e-7


@pytest.mark.parametrize(
    "weights",
    [
        [-.1, 1.1],
        [.2, .2],
        [np.nan, 1.],
        [1.],
    ],
)
def test_invalid_mixture_weights(weights):

    with pytest.raises(ValueError):

        Mixture(
            (Gaussian(), Gaussian()),
            weights,
        )


@pytest.mark.parametrize(
    "df,skew",
    [
        (2., 1.),
        (np.nan, 1.),
        (6., 0.),
        (6., np.inf),
    ],
)
def test_invalid_student_parameters(df, skew):

    with pytest.raises(ValueError):

        TwoPieceStudentT(df, skew)


def test_invalid_quantiles_and_empirical_inputs():

    with pytest.raises(ValueError):

        Gaussian().ppf([0., .5])

    with pytest.raises(ValueError):

        Empirical([1., 1.])

    with pytest.raises(ValueError):

        Empirical([1., np.nan])
