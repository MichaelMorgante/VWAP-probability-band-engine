
"""Mathematical verification of price-space probability queries."""

from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
import math

import numpy as np
import pytest

from scipy import stats

from src.dynamic_distribution import (
    Empirical,
    Gaussian,
    Mixture,
    TwoPieceStudentT,
)

from src.price_probability import (
    ForecastProvenance,
    PriceDistribution,
    PriceForecast,
)


def test_gaussian_price_transformation():

    model = PriceDistribution(
        20000.0,
        50.0,
        Gaussian(),
    )

    reference = stats.norm(
        loc=20000.0,
        scale=50.0,
    )

    for price in (19800, 19950, 20000, 20050, 20200):

        assert model.cdf(price) == pytest.approx(
            reference.cdf(price)
        )

        assert model.sf(price) == pytest.approx(
            reference.sf(price)
        )

        assert model.pdf(price) == pytest.approx(
            reference.pdf(price)
        )

        assert model.logpdf(price) == pytest.approx(
            reference.logpdf(price)
        )

        assert model.atom(price) == 0.0

        assert model.cdf_left(price) == model.cdf(price)

        assert model.sf_inclusive(price) == model.sf(price)


@pytest.mark.parametrize("df", [2.1, 3.0, 5.0, 30.0, 200.0])
def test_student_t_price_transformation(df):

    location = 20000.0
    scale = 50.0

    model = PriceDistribution(
        location,
        scale,
        TwoPieceStudentT(df),
    )

    reference = stats.t(
        df=df,
        loc=location,
        scale=scale * math.sqrt((df - 2) / df),
    )

    for price in (19800, 19950, 20000, 20050, 20200):

        assert model.cdf(price) == pytest.approx(
            reference.cdf(price)
        )

        assert model.sf(price) == pytest.approx(
            reference.sf(price)
        )

        assert model.pdf(price) == pytest.approx(
            reference.pdf(price)
        )

    for p in (0.005, 0.05, 0.15, 0.5, 0.85, 0.95, 0.995):

        assert model.ppf(p) == pytest.approx(
            reference.ppf(p),
            rel=0,
            abs=1e-6,
        )


def test_empirical_price_atoms():

    distribution = Empirical(
        [-1.0, 0.0, 0.0, 2.0]
    )

    model = PriceDistribution(
        20000.0,
        17.3,
        distribution,
    )

    atom_price = model.ppf(0.5)

    assert model.cdf_left(atom_price) == pytest.approx(0.25)

    assert model.cdf(atom_price) == pytest.approx(0.75)

    assert model.atom(atom_price) == pytest.approx(0.5)

    assert model.sf(atom_price) == pytest.approx(0.25)

    assert model.sf_inclusive(atom_price) == pytest.approx(0.75)

    immediately_below = np.nextafter(
        atom_price,
        -np.inf,
    )

    immediately_above = np.nextafter(
        atom_price,
        np.inf,
    )

    assert model.cdf(immediately_below) == pytest.approx(0.25)

    assert model.cdf(immediately_above) == pytest.approx(0.75)


@pytest.mark.parametrize(
    "lower_inclusive, upper_inclusive, expected",
    [
        (False, True, 0.50),
        (True, True, 0.75),
        (False, False, 0.00),
        (True, False, 0.25),
    ],
)
def test_empirical_interval_conventions(
    lower_inclusive,
    upper_inclusive,
    expected,
):

    model = PriceDistribution(
        20000.0,
        17.3,
        Empirical([-1.0, 0.0, 0.0, 2.0]),
    )

    lower = model.ppf(0.1)
    upper = model.ppf(0.5)

    mass = model.interval_mass(
        lower,
        upper,
        lower_inclusive=lower_inclusive,
        upper_inclusive=upper_inclusive,
    )

    assert mass == pytest.approx(expected)


@pytest.mark.parametrize(
    "lower_inclusive, upper_inclusive, expected",
    [
        (False, True, 0.0),
        (True, True, 0.5),
        (False, False, 0.0),
        (True, False, 0.0),
    ],
)
def test_coincident_interval_endpoints(
    lower_inclusive,
    upper_inclusive,
    expected,
):

    model = PriceDistribution(
        20000.0,
        17.3,
        Empirical([-1.0, 0.0, 0.0, 2.0]),
    )

    boundary = model.ppf(0.5)

    assert model.interval_mass(
        boundary,
        boundary,
        lower_inclusive=lower_inclusive,
        upper_inclusive=upper_inclusive,
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "distribution",
    [
        Gaussian(),
        TwoPieceStudentT(5),
        Empirical([-1.0, 0.0, 0.0, 2.0]),
    ],
)
def test_infinite_endpoints(distribution):

    model = PriceDistribution(
        20000.0,
        50.0,
        distribution,
    )

    assert model.cdf(-np.inf) == 0.0
    assert model.cdf(np.inf) == 1.0

    assert model.cdf_left(-np.inf) == 0.0
    assert model.cdf_left(np.inf) == 1.0

    assert model.sf(-np.inf) == 1.0
    assert model.sf(np.inf) == 0.0

    assert model.sf_inclusive(-np.inf) == 1.0
    assert model.sf_inclusive(np.inf) == 0.0

    assert model.atom(-np.inf) == 0.0
    assert model.atom(np.inf) == 0.0

    assert model.interval_mass(
        -np.inf,
        np.inf,
    ) == 1.0

    assert model.interval_mass(
        -np.inf,
        -np.inf,
        lower_inclusive=True,
    ) == 0.0


def test_numerically_stable_upper_tail():

    model = PriceDistribution(
        20000.0,
        50.0,
        Gaussian(),
    )

    # Standardised interval (9, 10].
    lower = 20450.0
    upper = 20500.0

    expected = stats.norm.sf(9) - stats.norm.sf(10)

    actual = model.interval_mass(lower, upper)

    assert actual > 0

    assert actual == pytest.approx(
        expected,
        rel=1e-12,
        abs=0,
    )


def test_mixture_retains_empirical_atoms():

    empirical = Empirical(
        [-1.0, 0.0, 0.0, 2.0]
    )

    model = PriceDistribution(
        20000.0,
        17.3,
        Mixture(
            [Gaussian(), empirical],
            [0.7, 0.3],
        ),
    )

    atom_price = (
        20000.0
        + 17.3 * float(empirical.ppf(0.5))
    )

    assert model.atom(atom_price) == pytest.approx(0.15)

    assert (
        model.cdf(atom_price)
        - model.cdf_left(atom_price)
    ) == pytest.approx(0.15)

    assert (
        model.sf_inclusive(atom_price)
        - model.sf(atom_price)
    ) == pytest.approx(0.15)

    assert model.interval_mass(
        atom_price,
        atom_price,
        lower_inclusive=True,
    ) == pytest.approx(0.15)

    with pytest.raises(TypeError):

        model.pdf(atom_price)


def test_complete_quantile_partition():

    model = PriceDistribution(
        20000.0,
        50.0,
        TwoPieceStudentT(5),
    )

    levels = [
        0.005,
        0.05,
        0.15,
        0.85,
        0.95,
        0.995,
    ]

    edges = [
        -np.inf,
        *[model.ppf(p) for p in levels],
        np.inf,
    ]

    masses = [
        model.interval_mass(lower, upper)

        for lower, upper in zip(
            edges[:-1],
            edges[1:],
        )
    ]

    np.testing.assert_allclose(
        masses,
        [0.005, 0.045, 0.10, 0.70, 0.10, 0.045, 0.005],
        rtol=0,
        atol=1e-9,
    )

    assert sum(masses) == pytest.approx(1.0)


def test_crps_location_scale_transformation():

    model = PriceDistribution(
        20000.0,
        50.0,
        Gaussian(),
    )

    expected = 50.0 * (
        2 * stats.norm.pdf(0)
        - 1 / math.sqrt(math.pi)
    )

    assert model.crps(20000.0) == pytest.approx(expected)


@pytest.mark.parametrize(
    "scale",
    [0.0, -1.0, np.nan, np.inf],
)
def test_invalid_predictive_scale(scale):

    with pytest.raises(ValueError):

        PriceDistribution(
            20000.0,
            scale,
            Gaussian(),
        )


def test_invalid_probability_queries():

    model = PriceDistribution(
        20000.0,
        50.0,
        Gaussian(),
    )

    with pytest.raises(ValueError):

        model.interval_mass(20100, 19900)

    with pytest.raises(ValueError):

        model.cdf(np.nan)

    with pytest.raises(ValueError):

        model.ppf(0.0)

    with pytest.raises(ValueError):

        model.ppf(1.0)


def test_empirical_density_is_undefined():

    model = PriceDistribution(
        20000.0,
        50.0,
        Empirical([-1.0, 0.0, 1.0]),
    )

    with pytest.raises(TypeError):

        model.pdf(20000.0)

    with pytest.raises(TypeError):

        model.logpdf(20000.0)



def _forecast_origin():

    return datetime(
        2025, 6, 10, 14, 30,
        tzinfo=timezone.utc,
    )


def _forecast_provenance():

    return ForecastProvenance(
        estimation_policy="expanding_history",
        parameter_reference="synthetic_reference",
        history_available_through=(
            _forecast_origin()
            - timedelta(days=1)
        ),
        base_scale=40.0,
        scale_multiplier=1.25,
    )


def test_forecast_retains_predictive_distribution():

    distribution = PriceDistribution(
        20000.0,
        50.0,
        TwoPieceStudentT(5.0),
    )

    forecast = PriceForecast(
        origin_time=_forecast_origin(),
        horizon_minutes=15,
        model="C",
        provenance=_forecast_provenance(),
        price_distribution=distribution,
    )

    assert forecast.ready

    assert forecast.require_distribution() is distribution

    assert (
        forecast.distribution_family
        == "TwoPieceStudentT"
    )

    assert (
        forecast.target_time
        == _forecast_origin()
        + timedelta(minutes=15)
    )

    assert (
        forecast.require_distribution().cdf(20000)
        == pytest.approx(0.5)
    )

    assert (
        forecast.provenance.reconstructed_scale
        == pytest.approx(50.0)
    )


def test_forecast_normalises_timezone():

    local_origin = datetime(
        2025, 6, 10, 10, 30,
        tzinfo=timezone(
            timedelta(hours=-4)
        ),
    )

    forecast = PriceForecast(
        origin_time=local_origin,
        horizon_minutes=np.int64(15),
        model="C",
        provenance=_forecast_provenance(),
        price_distribution=PriceDistribution(
            20000,
            50,
            TwoPieceStudentT(5),
        ),
    )

    assert (
        forecast.origin_time
        == _forecast_origin()
    )

    assert (
        forecast.origin_time.tzinfo
        == timezone.utc
    )

    assert type(forecast.horizon_minutes) is int


@pytest.mark.parametrize(
    "horizon",
    [0, -1, 1.5, True, "15"],
)
def test_invalid_forecast_horizon(horizon):

    with pytest.raises(ValueError):

        PriceForecast(
            origin_time=_forecast_origin(),
            horizon_minutes=horizon,
            model="C",
            provenance=_forecast_provenance(),
            price_distribution=PriceDistribution(
                20000,
                50,
                Gaussian(),
            ),
        )


@pytest.mark.parametrize(
    "origin",
    [
        datetime(2025, 6, 10, 14, 30),

        datetime(
            2025, 6, 10, 14, 30, 1,
            tzinfo=timezone.utc,
        ),

        datetime(
            2025, 6, 10, 14, 30, 0, 1,
            tzinfo=timezone.utc,
        ),
    ],
)
def test_invalid_forecast_origin(origin):

    with pytest.raises(ValueError):

        PriceForecast(
            origin_time=origin,
            horizon_minutes=15,
            model="C",
            provenance=_forecast_provenance(),
            price_distribution=PriceDistribution(
                20000,
                50,
                Gaussian(),
            ),
        )


def test_forecast_rejects_future_estimation_history():

    provenance = ForecastProvenance(
        estimation_policy="expanding_history",
        parameter_reference="synthetic_reference",
        history_available_through=(
            _forecast_origin()
            + timedelta(minutes=1)
        ),
    )

    with pytest.raises(
        ValueError,
        match="extends beyond forecast origin",
    ):

        PriceForecast(
            origin_time=_forecast_origin(),
            horizon_minutes=15,
            model="C",
            provenance=provenance,
            price_distribution=PriceDistribution(
                20000,
                50,
                TwoPieceStudentT(5),
            ),
        )


def test_forecast_rejects_inconsistent_scale():

    with pytest.raises(
        ValueError,
        match="differs from its provenance",
    ):

        PriceForecast(
            origin_time=_forecast_origin(),
            horizon_minutes=15,
            model="C",
            provenance=_forecast_provenance(),
            price_distribution=PriceDistribution(
                20000,
                60,
                TwoPieceStudentT(5),
            ),
        )


@pytest.mark.parametrize(
    "base_scale, multiplier",
    [
        (40.0, None),
        (None, 1.25),
        (0.0, 1.25),
        (40.0, -1.0),
        (np.inf, 1.25),
        (40.0, np.nan),
    ],
)
def test_invalid_scale_provenance(
    base_scale,
    multiplier,
):

    with pytest.raises(ValueError):

        ForecastProvenance(
            estimation_policy="expanding_history",
            parameter_reference="synthetic_reference",
            base_scale=base_scale,
            scale_multiplier=multiplier,
        )


def test_unavailable_forecast():

    forecast = PriceForecast(
        origin_time=_forecast_origin(),
        horizon_minutes=15,
        model="C",
        provenance=ForecastProvenance(
            estimation_policy="expanding_history",
            parameter_reference="insufficient_history",
        ),
        price_distribution=None,
        readiness_reason="insufficient_shape_history",
    )

    assert not forecast.ready

    assert forecast.distribution_family is None

    assert forecast.price_distribution is None

    with pytest.raises(
        RuntimeError,
        match="insufficient_shape_history",
    ):

        forecast.require_distribution()


def test_ready_forecast_requires_distribution():

    with pytest.raises(ValueError):

        PriceForecast(
            origin_time=_forecast_origin(),
            horizon_minutes=15,
            model="C",
            provenance=_forecast_provenance(),
            price_distribution=None,
        )


def test_unavailable_forecast_cannot_contain_distribution():

    with pytest.raises(ValueError):

        PriceForecast(
            origin_time=_forecast_origin(),
            horizon_minutes=15,
            model="C",
            provenance=_forecast_provenance(),
            price_distribution=PriceDistribution(
                20000,
                50,
                Gaussian(),
            ),
            readiness_reason="insufficient_shape_history",
        )


def test_forecast_metadata_is_immutable():

    forecast = PriceForecast(
        origin_time=_forecast_origin(),
        horizon_minutes=15,
        model="C",
        provenance=_forecast_provenance(),
        price_distribution=PriceDistribution(
            20000,
            50,
            TwoPieceStudentT(5),
        ),
    )

    with pytest.raises(FrozenInstanceError):

        forecast.horizon_minutes = 1

    with pytest.raises(FrozenInstanceError):

        forecast.provenance.scale_multiplier = 2.0
