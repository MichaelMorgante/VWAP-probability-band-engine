
"""Location-scale distributions and price-space probability queries.

Terminal probabilities retain continuous and discrete distribution
semantics, including empirical atoms and explicit interval endpoints.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from numbers import Integral
import math

from src.dynamic_distribution import (
    Empirical,
    Gaussian,
    Mixture,
    TwoPieceStudentT,
)


@dataclass(frozen=True)
class PriceDistribution:
    """A standardised innovation distribution in market price space.

    The supplied distribution is treated as fixed after construction.
    Probability queries operate on scalar price boundaries.
    """

    location: float
    scale: float
    distribution: Gaussian | TwoPieceStudentT | Empirical | Mixture

    def __post_init__(self):

        location = float(self.location)
        scale = float(self.scale)

        if not math.isfinite(location):
            raise ValueError("Finite location required.")

        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Positive finite scale required.")

        if not isinstance(
            self.distribution,
            (Gaussian, TwoPieceStudentT, Empirical, Mixture),
        ):
            raise TypeError("Unsupported innovation distribution.")

        object.__setattr__(self, "location", location)
        object.__setattr__(self, "scale", scale)

    @staticmethod
    def _endpoint(price):

        price = float(price)

        if math.isnan(price):
            raise ValueError("NaN price boundary is invalid.")

        return price

    def _to_price(self, innovation):

        return self.location + self.scale * float(innovation)

    def _standardise(self, price):

        difference = price - self.location

        if math.isinf(difference) and math.isfinite(price):

            return (
                price / self.scale
                - self.location / self.scale
            )

        return difference / self.scale

    @property
    def continuous(self):

        return self.distribution.continuous

    @property
    def support_bounds(self):

        lower, upper = self.distribution.support_bounds

        return (
            self._to_price(lower),
            self._to_price(upper),
        )

    def _probability(self, distribution, price, method):

        # Evaluate mixtures componentwise, retaining atoms.
        if isinstance(distribution, Mixture):

            return math.fsum(
                float(weight)
                * self._probability(component, price, method)

                for component, weight in zip(
                    distribution.components,
                    distribution.weights,
                )

                if weight > 0
            )

        # Search the empirical sample in price coordinates.
        # This avoids inverse-transform rounding at atoms.
        if isinstance(distribution, Empirical):

            sample = distribution.sample
            n = distribution.n

            left = bisect_left(
                sample,
                price,
                key=self._to_price,
            )

            right = bisect_right(
                sample,
                price,
                key=self._to_price,
            )

            if method == "cdf":
                return right / n

            if method == "cdf_left":
                return left / n

            if method == "sf":
                return (n - right) / n

            if method == "sf_inclusive":
                return (n - left) / n

            if method == "atom":
                return (right - left) / n

        # Continuous distributions contain no probability atoms.
        if method == "atom":

            return 0.0

        z = self._standardise(price)

        if method in ("cdf", "cdf_left"):

            if math.isinf(z):
                return float(z > 0)

            return float(distribution.cdf(z))

        if method in ("sf", "sf_inclusive"):

            if math.isinf(z):
                return float(z < 0)

            return float(distribution.sf(z))

        raise ValueError("Unknown probability query.")

    def _query(self, price, method):

        price = self._endpoint(price)

        if math.isinf(price):

            if method == "atom":
                return 0.0

            if method in ("cdf", "cdf_left"):
                return float(price > 0)

            return float(price < 0)

        return self._probability(
            self.distribution,
            price,
            method,
        )

    def cdf(self, price):
        """P(X <= price)."""

        return self._query(price, "cdf")

    def cdf_left(self, price):
        """P(X < price)."""

        return self._query(price, "cdf_left")

    def sf(self, price):
        """P(X > price)."""

        return self._query(price, "sf")

    def sf_inclusive(self, price):
        """P(X >= price)."""

        return self._query(price, "sf_inclusive")

    def atom(self, price):
        """P(X = price)."""

        return self._query(price, "atom")

    def interval_mass(
        self,
        lower,
        upper,
        *,
        lower_inclusive=False,
        upper_inclusive=True,
    ):
        """Probability mass between explicitly defined endpoints."""

        lower = self._endpoint(lower)
        upper = self._endpoint(upper)

        if lower > upper:

            raise ValueError("Reversed interval endpoints.")

        if lower == upper:

            if lower_inclusive and upper_inclusive:

                return self.atom(lower)

            return 0.0

        
        # Evaluate mixture intervals componentwise to retain
        # small probability contributions that may disappear
        # when subtracting the aggregate CDF values.
        if isinstance(self.distribution, Mixture):

            return math.fsum(
                float(weight)
                * PriceDistribution(
                    self.location,
                    self.scale,
                    component,
                ).interval_mass(
                    lower,
                    upper,
                    lower_inclusive=lower_inclusive,
                    upper_inclusive=upper_inclusive,
                )

                for component, weight in zip(
                    self.distribution.components,
                    self.distribution.weights,
                )

                if weight > 0
            )

        # Count empirical observations directly rather than
        # subtracting two separately rounded probabilities.
        if isinstance(self.distribution, Empirical):

            sample = self.distribution.sample

            lower_search = (
                bisect_left
                if lower_inclusive
                else bisect_right
            )

            upper_search = (
                bisect_right
                if upper_inclusive
                else bisect_left
            )

            start = lower_search(
                sample,
                lower,
                key=self._to_price,
            )

            stop = upper_search(
                sample,
                upper,
                key=self._to_price,
            )

            return (
                (stop - start)
                / self.distribution.n
            )


        
        lower_cdf = (
            self.cdf_left(lower)
            if lower_inclusive
            else self.cdf(lower)
        )

        upper_cdf = (
            self.cdf(upper)
            if upper_inclusive
            else self.cdf_left(upper)
        )

        # Use survival differences in the upper tail to avoid
        # cancellation between CDF values close to one.
        if lower_cdf >= 0.5:

            lower_tail = (
                self.sf_inclusive(lower)
                if lower_inclusive
                else self.sf(lower)
            )

            upper_tail = (
                self.sf(upper)
                if upper_inclusive
                else self.sf_inclusive(upper)
            )

            mass = lower_tail - upper_tail

        else:

            mass = upper_cdf - lower_cdf

        if mass < -1e-14 or mass > 1 + 1e-14:

            raise ArithmeticError("Invalid interval probability.")

        # Correct only negligible floating-point roundoff.
        return min(1.0, max(0.0, mass))

    
    def partition_masses(self, boundaries):
        """Terminal probability masses across ordered price zones.

        The partition uses the convention (lower, upper], with
        implicit infinite outer endpoints.

        Coincident boundaries retain their empty intermediate
        zones. An empty boundary sequence represents the
        entire real line.
        """

        boundaries = tuple(
            self._endpoint(value)
            for value in boundaries
        )

        if not all(
            math.isfinite(value)
            for value in boundaries
        ):

            raise ValueError(
                "Partition boundaries must be finite."
            )

        if any(
            left > right

            for left, right in zip(
                boundaries[:-1],
                boundaries[1:],
            )
        ):

            raise ValueError(
                "Partition boundaries must be ordered."
            )

        edges = (
            -math.inf,
            *boundaries,
            math.inf,
        )

        masses = tuple(
            self.interval_mass(
                lower,
                upper,
            )

            for lower, upper in zip(
                edges[:-1],
                edges[1:],
            )
        )

        if any(
            not math.isfinite(mass)
            or mass < 0
            or mass > 1

            for mass in masses
        ):

            raise ArithmeticError(
                "Invalid partition probability."
            )

        if not math.isclose(
            math.fsum(masses),
            1.0,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):

            raise ArithmeticError(
                "Partition probabilities do not sum to one."
            )

        return masses


    
    def ppf(self, probability):
        """Generalised quantile for an interior probability."""

        p = float(probability)

        if not 0 < p < 1:

            raise ValueError(
                "Probability must lie strictly between zero and one."
            )

        price = self._to_price(
            self.distribution.ppf(p)
        )

        if not math.isfinite(price):

            raise ArithmeticError("Nonfinite price quantile.")

        return price

    def logpdf(self, price):
        """Continuous log density in inverse price units."""

        if not self.continuous:

            raise TypeError(
                "Distributions containing atoms have no "
                "ordinary continuous density."
            )

        price = self._endpoint(price)

        z = self._standardise(price)

        if math.isinf(z):

            return -math.inf

        return (
            float(self.distribution.logpdf(z))
            - math.log(self.scale)
        )

    def pdf(self, price):
        """Continuous density in inverse price units."""

        return math.exp(self.logpdf(price))

    def crps(self, realised):
        """Continuous ranked probability score in price units."""

        realised = self._endpoint(realised)

        if not math.isfinite(realised):

            raise ValueError("Finite realised price required.")

        return self.scale * float(
            self.distribution.crps(
                self._standardise(realised)
            )
        )


def _utc_datetime(value):
    """Validate and normalise an information timestamp."""

    if (
        not isinstance(value, datetime)
        or value.tzinfo is None
        or value.utcoffset() is None
    ):

        raise ValueError(
            "Timezone-aware datetime required."
        )

    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class ForecastProvenance:
    """Estimation information associated with a predictive forecast.

    The historical cutoff identifies when the latest observation
    used in parameter estimation became available.

    The scale multiplier is the complete correction applied to
    the base predictive scale, not an additional correction.
    """

    estimation_policy: str
    parameter_reference: str
    history_available_through: datetime | None = None
    base_scale: float | None = None
    scale_multiplier: float | None = None

    def __post_init__(self):

        for name in (
            "estimation_policy",
            "parameter_reference",
        ):

            value = getattr(self, name)

            if (
                not isinstance(value, str)
                or not value.strip()
            ):

                raise ValueError(
                    f"Nonempty {name} required."
                )

        if self.history_available_through is not None:

            object.__setattr__(
                self,
                "history_available_through",
                _utc_datetime(
                    self.history_available_through
                ),
            )

        # A scale decomposition must be complete when supplied.
        if (
            (self.base_scale is None)
            != (self.scale_multiplier is None)
        ):

            raise ValueError(
                "Base scale and multiplier must be supplied together."
            )

        for name in (
            "base_scale",
            "scale_multiplier",
        ):

            value = getattr(self, name)

            if value is not None:

                value = float(value)

                if (
                    not math.isfinite(value)
                    or value <= 0
                ):

                    raise ValueError(
                        f"Positive finite {name} required."
                    )

                object.__setattr__(
                    self,
                    name,
                    value,
                )

    @property
    def reconstructed_scale(self):
        """Predictive scale implied by the recorded decomposition."""

        if self.base_scale is None:

            return None

        return (
            self.base_scale
            * self.scale_multiplier
        )


@dataclass(frozen=True)
class PriceForecast:
    """Terminal price distribution at a causal forecast origin.

    Forecast origins denote completed-candle information
    availability rather than candle-opening timestamps.

    An unavailable forecast retains its readiness reason but
    does not expose a usable predictive distribution.
    """

    origin_time: datetime
    horizon_minutes: int
    model: str
    provenance: ForecastProvenance
    price_distribution: PriceDistribution | None
    readiness_reason: str = "ok"

    def __post_init__(self):

        origin = _utc_datetime(
            self.origin_time
        )

        if (
            origin.second != 0
            or origin.microsecond != 0
            or getattr(origin, "nanosecond", 0) != 0
        ):

            raise ValueError(
                "Forecast origin must be aligned to an M1 boundary."
            )

        object.__setattr__(
            self,
            "origin_time",
            origin,
        )

        if (
            isinstance(self.horizon_minutes, bool)
            or not isinstance(
                self.horizon_minutes,
                Integral,
            )
            or self.horizon_minutes <= 0
        ):

            raise ValueError(
                "Positive integer forecast horizon required."
            )

        object.__setattr__(
            self,
            "horizon_minutes",
            int(self.horizon_minutes),
        )

        if (
            not isinstance(self.model, str)
            or not self.model.strip()
        ):

            raise ValueError(
                "Nonempty model identity required."
            )

        if not isinstance(
            self.provenance,
            ForecastProvenance,
        ):

            raise TypeError(
                "Forecast provenance required."
            )

        if (
            not isinstance(self.readiness_reason, str)
            or not self.readiness_reason.strip()
        ):

            raise ValueError(
                "Nonempty readiness reason required."
            )

        cutoff = (
            self.provenance.history_available_through
        )

        if (
            cutoff is not None
            and cutoff > origin
        ):

            raise ValueError(
                "Estimation history extends beyond forecast origin."
            )

        if self.ready:

            if not isinstance(
                self.price_distribution,
                PriceDistribution,
            ):

                raise ValueError(
                    "Ready forecast requires a price distribution."
                )

            reconstructed = (
                self.provenance.reconstructed_scale
            )

            if (
                reconstructed is not None
                and not math.isclose(
                    reconstructed,
                    self.price_distribution.scale,
                    rel_tol=1e-12,
                    abs_tol=0.0,
                )
            ):

                raise ValueError(
                    "Predictive scale differs from its provenance."
                )

        elif self.price_distribution is not None:

            raise ValueError(
                "Unavailable forecast must not contain "
                "a predictive distribution."
            )

    @property
    def ready(self):
        """Whether the predictive distribution is available."""

        return self.readiness_reason == "ok"

    @property
    def target_time(self):
        """Information-availability timestamp of the terminal target."""

        return (
            self.origin_time
            + timedelta(
                minutes=self.horizon_minutes
            )
        )

    @property
    def distribution_family(self):
        """Identity of the retained innovation distribution."""

        if not self.ready:

            return None

        return type(
            self.price_distribution.distribution
        ).__name__

    def require_distribution(self):
        """Return the predictive law or reject an unavailable query."""

        if not self.ready:

            raise RuntimeError(
                f"Forecast unavailable: {self.readiness_reason}"
            )

        return self.price_distribution
