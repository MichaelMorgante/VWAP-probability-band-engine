import numpy as np

from scipy import stats
from scipy.integrate import quad

from src.stochastic_boundary import (
    student_process_probabilities,
    student_first_passage,
    drifted_brownian_probabilities,
)


def test_student_scale_mixture_identity():

    nu = 5.0
    A = 3.0
    b = 1.5

    terminal, reach = student_process_probabilities(
        b, A, nu
    )

    def integrand(u):

        conditional_tail = stats.norm.sf(
            b * np.sqrt(u / ((nu - 2) * A))
        )

        return conditional_tail * stats.chi2.pdf(u, nu)

    integrated_tail = quad(
        integrand, 0, np.inf
    )[0]

    np.testing.assert_allclose(
        terminal, integrated_tail, atol=1e-9
    )

    np.testing.assert_allclose(
        reach, 2 * integrated_tail, atol=1e-9
    )


def test_brownian_limit():

    distances = np.array([0.5, 1.0, 2.0, 3.0])

    terminal, reach = student_process_probabilities(
        distances, 1.0, np.inf
    )

    np.testing.assert_allclose(
        terminal, stats.norm.sf(distances)
    )

    np.testing.assert_allclose(
        reach, 2 * stats.norm.sf(distances)
    )

    _, large_df_reach = student_process_probabilities(
        distances, 1.0, 1e6
    )

    np.testing.assert_allclose(
        large_df_reach, reach, atol=1e-6
    )


def test_probability_monotonicity():

    distances = np.linspace(0.1, 5, 100)
    A = np.arange(16, dtype=float)

    terminal, reach = student_process_probabilities(
        distances[None, :],
        A[:, None],
        5.0,
    )

    assert (terminal <= reach).all()
    assert (reach >= 0).all()
    assert (reach <= 1).all()

    assert (np.diff(reach, axis=0) >= 0).all()
    assert (np.diff(reach, axis=1) <= 0).all()

    assert (reach[0] == 0).all()


def test_first_passage_partition():

    A = np.arange(1, 16, dtype=float)

    passage = student_first_passage(
        2.0, A, 5.0
    )

    assert len(passage) == 16
    assert (passage >= 0).all()

    np.testing.assert_allclose(
        passage.sum(), 1.0
    )

    _, reach = student_process_probabilities(
        2.0, A, 5.0
    )

    np.testing.assert_allclose(
        np.cumsum(passage[:-1]), reach
    )

def test_drifted_brownian_zero_drift():

    distances = np.array([0.5, 1.0, 2.0, 3.0])
    horizon = 15.0
    variance_rate = 1.2

    terminal, reach = drifted_brownian_probabilities(
        distances,
        horizon,
        0.0,
        variance_rate,
    )

    expected_terminal, expected_reach = (
        student_process_probabilities(
            distances,
            variance_rate * horizon,
            np.inf,
        )
    )

    np.testing.assert_allclose(
        terminal, expected_terminal
    )

    np.testing.assert_allclose(
        reach, expected_reach
    )


def test_drifted_first_passage_density():

    b = 1.3
    v = 0.8
    h = 4.0

    for mu in (-1.2, 0.0, 0.7):

        _, reach = drifted_brownian_probabilities(
            b, h, mu, v
        )

        def density(u):

            return (
                b / np.sqrt(2 * np.pi * v * u**3)
                * np.exp(
                    -(b - mu * u)**2 / (2 * v * u)
                )
            )

        integrated_density = quad(
            density, 0, h
        )[0]

        np.testing.assert_allclose(
            reach,
            integrated_density,
            atol=1e-10,
        )


def test_drifted_probability_coherence():

    distances = np.array([0.5, 1.0, 2.0, 3.0])
    horizons = np.arange(16, dtype=float)

    for mu in (-100.0, -0.25, 0.0, 0.25, 100.0):

        terminal, reach = drifted_brownian_probabilities(
            distances[None, :],
            horizons[:, None],
            mu,
            1.0,
        )

        assert np.isfinite(reach).all()

        assert (terminal <= reach).all()
        assert (reach >= 0).all()
        assert (reach <= 1).all()

        assert (
            np.diff(reach, axis=0) >= -1e-12
        ).all()

        assert (
            np.diff(reach, axis=1) <= 1e-12
        ).all()

        assert (reach[0] == 0).all()

    _, positive = drifted_brownian_probabilities(
        distances, 15, 0.1, 1.0
    )

    _, negative = drifted_brownian_probabilities(
        distances, 15, -0.1, 1.0
    )

    assert (positive > negative).all()