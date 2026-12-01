
"""Location-scale distributions and price-space probability queries.

Terminal probabilities retain continuous and discrete distribution
semantics, including empirical atoms and explicit interval endpoints.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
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
