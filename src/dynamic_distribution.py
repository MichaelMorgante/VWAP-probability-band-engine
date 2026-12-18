
"""Standardised innovation distributions and predictive combinations.

All component distributions have mean zero and variance one. Price-space
forecasts use a separate location and strictly positive predictive scale.
Empirical atoms retain discrete probability semantics.
"""

from functools import cached_property
from itertools import combinations

import warnings

import numpy as np
from scipy import integrate, optimize, special, stats


_QUAD_TOL = 1e-9


def _finite(values):
    values = np.asarray(values, dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Finite values required.")

    return values


def _probabilities(values):
    values = _finite(values)

    if np.any((values <= 0) | (values >= 1)):
        raise ValueError(
            "Probabilities must lie strictly between zero and one."
        )

    return values


def _integral(function, points=()):
    """Integrate over the real line with numerical error estimation."""

    edges = [
        -np.inf,
        *sorted(set([0.0, *points])),
        np.inf,
    ]

    value = error = 0.0

    for left, right in zip(edges[:-1], edges[1:]):

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                integrate.IntegrationWarning,
            )

            part, err = integrate.quad(
                function,
                left,
                right,
                epsabs=_QUAD_TOL,
                epsrel=_QUAD_TOL,
                limit=150,
            )

        value += part
        error += err

    if (
        not np.isfinite([value, error]).all()
        or error > 1e-7 * max(1.0, abs(value))
    ):

        raise ArithmeticError(
            "Distribution distance quadrature did not converge."
        )

    return value, error


class _StandardisedDistribution:

    mean = 0.0
    variance = 1.0
    continuous = True

    integration_points = ()
    support_bounds = (-np.inf, np.inf)
    self_distance_error = 0.0

    def __setattr__(self, name, value):
        if getattr(self, "_issued_frozen", False):
            raise AttributeError("Issued distribution is immutable")
        object.__setattr__(self, name, value)

    def freeze(self):
        """Freeze a newly constructed law before publishing it."""
        object.__setattr__(self, "_issued_frozen", True)
        return self
    
    def cdf_left(self, values):
        return self.cdf(values)

    @cached_property
    def self_distance(self):

        return _integral(
            lambda x: float(
                2 * self.cdf(x) * self.sf(x)
            ),
            self.integration_points,
        )[0]

    def crps(self, realised):

        return (
            self.abs_moment(realised)
            - 0.5 * self.self_distance
        )


class Gaussian(_StandardisedDistribution):
    """Standard normal innovation distribution."""

    def cdf(self, values):
        return special.ndtr(_finite(values))

    def sf(self, values):
        return special.ndtr(-_finite(values))

    def ppf(self, probabilities):
        return special.ndtri(
            _probabilities(probabilities)
        )

    def logpdf(self, values):
        return stats.norm.logpdf(_finite(values))

    def abs_moment(self, values):

        x = _finite(values)

        return (
            x * (2 * self.cdf(x) - 1)
            + 2 * stats.norm.pdf(x)
        )

    @cached_property
    def self_distance(self):

        return 2.0 / np.sqrt(np.pi)


class TwoPieceStudentT(_StandardisedDistribution):
    """Centred, unit-variance two-piece Student's t.

    Before standardisation, the left scale is 1/skew and the
    right scale is skew. A skew value of one recovers the
    symmetric Student's t distribution.
    """

    def __init__(self, df, skew=1.0):

        self.df = float(df)
        self.skew = float(skew)

        if (
            not np.isfinite(
                [self.df, self.skew]
            ).all()

            or self.df <= 2
            or self.skew <= 0
        ):

            raise ValueError(
                "Finite df > 2 and positive skew required."
            )

        self.left = 1.0 / self.skew
        self.right = self.skew

        self.coefficient = (
            2.0 / (self.left + self.right)
        )

        self.left_mass = (
            self.left / (self.left + self.right)
        )

        self.right_mass = (
            self.right / (self.left + self.right)
        )

        self.log_t_at_zero = (
            special.gammaln((self.df + 1) / 2)
            - special.gammaln(self.df / 2)
            - 0.5 * np.log(np.pi * self.df)
        )

        self.half_first_moment = (
            self.df / (self.df - 1)
            * np.exp(self.log_t_at_zero)
        )

        self.raw_mean = (
            self.coefficient
            * self.half_first_moment
            * (self.right**2 - self.left**2)
        )

        raw_second = (
            (self.left**3 + self.right**3)
            / (self.left + self.right)
            * self.df / (self.df - 2)
        )

        self.raw_sd = np.sqrt(
            raw_second - self.raw_mean**2
        )

        if (
            not np.isfinite(self.raw_sd)
            or self.raw_sd <= 0
        ):

            raise ValueError(
                "Invalid two-piece distribution moments."
            )

        self.integration_points = (
            -self.raw_mean / self.raw_sd,
        )

    def _raw(self, values):

        return (
            _finite(values) * self.raw_sd
            + self.raw_mean
        )

    def _t_logpdf(self, values):

        return (
            self.log_t_at_zero
            - 0.5 * (self.df + 1)
            * np.log1p(values**2 / self.df)
        )

    def cdf(self, values):

        y = self._raw(values)

        return np.where(
            y < 0,

            2 * self.left_mass
            * special.stdtr(
                self.df,
                y / self.left,
            ),

            1 - 2 * self.right_mass
            * special.stdtr(
                self.df,
                -y / self.right,
            ),
        )

    def sf(self, values):

        y = self._raw(values)

        return np.where(
            y < 0,

            1 - 2 * self.left_mass
            * special.stdtr(
                self.df,
                y / self.left,
            ),

            2 * self.right_mass
            * special.stdtr(
                self.df,
                -y / self.right,
            ),
        )

    def ppf(self, probabilities):

        p = _probabilities(probabilities)

        left = p < self.left_mass

        # Avoid invalid probabilities in unused branches.
        lower_p = np.where(
            left,
            p / (2 * self.left_mass),
            0.5,
        )

        upper_p = np.where(
            left,
            0.5,
            (1 - p) / (2 * self.right_mass),
        )

        y = np.where(
            left,

            self.left
            * special.stdtrit(self.df, lower_p),

            -self.right
            * special.stdtrit(self.df, upper_p),
        )

        return (
            (y - self.raw_mean)
            / self.raw_sd
        )

    def logpdf(self, values):

        y = self._raw(values)

        scale = np.where(
            y < 0,
            self.left,
            self.right,
        )

        return (
            np.log(
                self.coefficient * self.raw_sd
            )

            + self._t_logpdf(y / scale)
        )

    def abs_moment(self, values):
        """Exact E|Z-y| from partial first moments."""

        z = _finite(values)
        y = self._raw(z)

        side = np.where(
            y < 0,
            self.left,
            self.right,
        )

        x = y / side

        tail_moment = (
            (self.df + x**2)
            / (self.df - 1)
            * np.exp(self._t_logpdf(x))
        )

        raw_partial = np.where(
            y < 0,

            -self.coefficient
            * self.left**2
            * tail_moment,

            self.coefficient * (
                -self.left**2
                * self.half_first_moment

                + self.right**2 * (
                    self.half_first_moment
                    - tail_moment
                )
            ),
        )

        cdf = self.cdf(z)

        partial = (
            raw_partial
            - self.raw_mean * cdf
        ) / self.raw_sd

        return (
            z * (2 * cdf - 1)
            - 2 * partial
        )

    @cached_property
    def self_distance_estimate(self):

        if self.skew == 1.0:

            nu = self.df

            constant = (
                2 * np.sqrt(nu)
                / (nu - 1)

                * np.exp(
                    special.betaln(
                        0.5,
                        nu - 0.5,
                    )

                    - 2 * special.betaln(
                        0.5,
                        nu / 2,
                    )
                )
            )

            return (
                2 * np.sqrt((nu - 2) / nu)
                * constant,
                0.0,
            )

        return _integral(
            lambda x: float(
                2 * self.cdf(x) * self.sf(x)
            ),
            self.integration_points,
        )

    @property
    def self_distance(self):

        return self.self_distance_estimate[0]

    @property
    def self_distance_error(self):

        return self.self_distance_estimate[1]


class Empirical(_StandardisedDistribution):
    """Standardised innovations, or exact raw atoms via from_atoms."""

    continuous = False

    def __init__(self, observations):

        sample = _finite(observations)

        if (
            sample.ndim != 1
            or len(sample) < 2
            or sample.std(ddof=0) <= 0
        ):

            raise ValueError(
                "Nonconstant one-dimensional empirical sample required."
            )

        self._install_sample(np.sort(
            (sample - sample.mean()) / sample.std(ddof=0)
        ))

    def _install_sample(self, sorted_sample):
        # Bytes-backed arrays cannot be made writeable again by a consumer.
        def immutable(x):
            return np.frombuffer(np.asarray(x, dtype=float).tobytes(), dtype=float)

        self.sample = immutable(sorted_sample)
        self.n = len(self.sample)
        self.support_bounds = (float(self.sample[0]), float(self.sample[-1]))
        self.cumulative = immutable(np.r_[0.0, np.cumsum(self.sample)])
        self.probability_grid = immutable(np.arange(1, self.n + 1) / self.n)

    @classmethod
    def from_atoms(cls, observations):
        """Equal-mass atoms on their original scale, never recentered or rescaled."""
        sample = _finite(observations)
        if sample.ndim != 1 or len(sample) == 0:
            raise ValueError("Nonempty one-dimensional empirical atoms required")
        obj = cls.__new__(cls)
        obj.mean = float(sample.mean())
        obj.variance = float(sample.var(ddof=0))
        obj.standardised = False
        obj._install_sample(np.sort(sample))
        return obj.freeze()

    def cdf(self, values):

        return np.searchsorted(
            self.sample,
            _finite(values),
            side="right",
        ) / self.n

    def cdf_left(self, values):

        return np.searchsorted(
            self.sample,
            _finite(values),
            side="left",
        ) / self.n

    def sf(self, values):

        return (
            self.n
            - np.searchsorted(
                self.sample,
                _finite(values),
                side="right",
            )
        ) / self.n

    def ppf(self, probabilities):

        indices = np.searchsorted(
            self.probability_grid,
            _probabilities(probabilities),
            side="left",
        )

        return self.sample[indices]

    def logpdf(self, values):

        raise TypeError(
            "Discrete empirical distributions have "
            "no ordinary continuous density."
        )

    def abs_moment(self, values):

        x = _finite(values)

        count = np.searchsorted(
            self.sample,
            x,
            side="right",
        )

        lower = (
            x * count
            - self.cumulative[count]
        )

        upper = (
            self.cumulative[-1]
            - self.cumulative[count]
            - x * (self.n - count)
        )

        return (lower + upper) / self.n

    @cached_property
    def self_distance(self):

        return float(
            2 * np.dot(
                2 * np.arange(self.n)
                - self.n + 1,

                self.sample,
            ) / self.n**2
        )


def fit_skew_student(
    innovations,
    df,
    *,
    log_skew_bound=np.log(2.0),
):
    """Estimate asymmetry with fixed reference degrees of freedom."""

    values = _finite(innovations)

    if (
        values.ndim != 1
        or len(values) < 4
    ):

        raise ValueError(
            "At least four finite innovations required."
        )

    if (
        not np.isfinite(log_skew_bound)
        or log_skew_bound <= 0
    ):

        raise ValueError(
            "Positive finite log-skew bound required."
        )

    def objective(log_skew):

        model = TwoPieceStudentT(
            df,
            np.exp(log_skew),
        )

        return -float(
            np.mean(model.logpdf(values))
        )

    fitted = optimize.minimize_scalar(
        objective,

        bounds=(
            -log_skew_bound,
            log_skew_bound,
        ),

        method="bounded",

        options={
            "xatol": 1e-6,
        },
    )

    if not fitted.success:

        raise RuntimeError(
            "Asymmetric Student's t fit failed."
        )

    # Explicitly retain symmetry and both boundaries
    # as eligible estimation outcomes.
    log_skew = min(
        [
            0.0,
            -log_skew_bound,
            log_skew_bound,
            float(fitted.x),
        ],

        key=objective,
    )

    return TwoPieceStudentT(
        df,
        np.exp(log_skew),
    )


def cross_distance(first, second):
    """Return E|X-Y| and estimated quadrature error."""

    if first is second:

        return (
            first.self_distance,
            first.self_distance_error,
        )

    if isinstance(first, Empirical):

        return float(
            np.mean(
                second.abs_moment(first.sample)
            )
        ), 0.0

    if isinstance(second, Empirical):

        return float(
            np.mean(
                first.abs_moment(second.sample)
            )
        ), 0.0

    return _integral(
        lambda x: float(
            first.cdf(x) * second.sf(x)
            + second.cdf(x) * first.sf(x)
        ),

        (
            *first.integration_points,
            *second.integration_points,
        ),
    )


def distance_matrix(components):
    """Pairwise absolute distances for predictive mixture scoring."""

    n = len(components)

    if n == 0:

        raise ValueError(
            "At least one component required."
        )

    distances = np.zeros((n, n))
    errors = np.zeros((n, n))

    for i, component in enumerate(components):

        distances[i, i] = (
            component.self_distance
        )

        errors[i, i] = (
            component.self_distance_error
        )

    for i, j in combinations(range(n), 2):

        value, error = cross_distance(
            components[i],
            components[j],
        )

        distances[i, j] = distances[j, i] = value
        errors[i, j] = errors[j, i] = error

    return distances, errors


class Mixture(_StandardisedDistribution):
    """Finite mixture of standardised innovation distributions.

    Quantiles use the generalised inverse, including empirical
    atoms. Ordinary continuous log density is unavailable when
    a positive-weight component is discrete.
    """

    def __init__(
        self,
        components,
        weights,
        *,
        distances=None,
    ):

        self.components = tuple(components)

        if any(
            not isinstance(
                c,
                (Gaussian, TwoPieceStudentT, Empirical),
            )

            or not getattr(c, "standardised", True)
            for c in self.components
        ):

            raise TypeError(
                "Mixtures require standardised Gaussian, "
                "Student t or empirical components."
            )

        w = _finite(weights)

        n = len(self.components)

        if (
            n == 0
            or w.shape != (n,)
            or (w < 0).any()

            or not np.isclose(
                w.sum(),
                1.0,
                rtol=0,
                atol=1e-12,
            )
        ):

            raise ValueError(
                "Nonnegative mixture weights must sum to one."
            )

        self.weights = (
            w / w.sum()
        ).copy()

        self.weights.setflags(write=False)

        self.continuous = all(
            c.continuous

            for c, weight in zip(
                self.components,
                self.weights,
            )

            if weight > 0
        )

        self.integration_points = tuple(
            point

            for c, weight in zip(
                self.components,
                self.weights,
            )

            if weight > 0

            for point in c.integration_points
        )

        self.atoms = tuple(
            c.sample

            for c, weight in zip(
                self.components,
                self.weights,
            )

            if weight > 0
            and isinstance(c, Empirical)
        )

        active = [
            c

            for c, weight in zip(
                self.components,
                self.weights,
            )

            if weight > 0
        ]

        self.support_bounds = (
            min(
                c.support_bounds[0]
                for c in active
            ),

            max(
                c.support_bounds[1]
                for c in active
            ),
        )

        self._distances = None

        if distances is not None:

            distances = _finite(distances)

            if (
                distances.shape != (n, n)
                or (distances < 0).any()

                or not np.allclose(
                    distances,
                    distances.T,
                )
            ):

                raise ValueError(
                    "Invalid component distance matrix."
                )

            self._distances = distances.copy()

    def _weighted(self, method, values):

        x = _finite(values)

        return sum(
            weight * getattr(c, method)(x)

            for c, weight in zip(
                self.components,
                self.weights,
            )

            if weight > 0
        )

    def cdf(self, values):

        return np.clip(
            self._weighted("cdf", values),
            0.0,
            1.0,
        )

    def cdf_left(self, values):

        return np.clip(
            self._weighted("cdf_left", values),
            0.0,
            1.0,
        )

    def sf(self, values):

        return np.clip(
            self._weighted("sf", values),
            0.0,
            1.0,
        )

    def abs_moment(self, values):

        return self._weighted(
            "abs_moment",
            values,
        )

    def logpdf(self, values):

        if not self.continuous:

            raise TypeError(
                "A mixture containing atoms has no "
                "ordinary continuous density."
            )

        return special.logsumexp(
            np.stack([
                np.log(weight)
                + c.logpdf(values)

                for c, weight in zip(
                    self.components,
                    self.weights,
                )

                if weight > 0
            ]),

            axis=0,
        )

    @cached_property
    def self_distance(self):

        matrix = self._distances

        if matrix is None:

            active = self.weights > 0

            components = [
                c

                for c, use in zip(
                    self.components,
                    active,
                )

                if use
            ]

            matrix, _ = distance_matrix(
                components
            )

            w = self.weights[active]

        else:

            w = self.weights

        return float(w @ matrix @ w)

    def ppf(self, probabilities):

        p = _probabilities(probabilities)

        flat = p.ravel()

        result = np.empty(len(flat))

        active = [
            c

            for c, w in zip(
                self.components,
                self.weights,
            )

            if w > 0
        ]

        if len(active) == 1:

            return active[0].ppf(p)

        for i, probability in enumerate(flat):

            component_quantiles = [
                float(c.ppf(probability))
                for c in active
            ]

            lower = min(component_quantiles)
            upper = max(component_quantiles)

            # Component quantiles bracket the
            # corresponding mixture quantile.
            if self.cdf(lower) >= probability:

                result[i] = lower
                continue

            for _ in range(160):

                if (
                    upper - lower
                    <= 1e-11
                    * max(1.0, abs(lower), abs(upper))
                ):

                    break

                mid = lower + (upper - lower) / 2

                if self.cdf(mid) >= probability:

                    upper = mid

                else:

                    lower = mid

            else:

                raise ArithmeticError(
                    "Mixture quantile inversion did not converge."
                )

            # Recover an exact empirical atom when
            # the requested probability lies in its jump.
            tolerance = (
                2e-11
                * max(1.0, abs(lower), abs(upper))
            )

            atom = None

            for support in self.atoms:

                start = np.searchsorted(
                    support,
                    lower - tolerance,
                    side="left",
                )

                stop = np.searchsorted(
                    support,
                    upper + tolerance,
                    side="right",
                )

                for candidate in np.unique(
                    support[start:stop]
                ):

                    if (
                        self.cdf_left(candidate)
                        < probability
                        <= self.cdf(candidate)
                    ):

                        atom = (
                            candidate

                            if atom is None

                            else min(atom, candidate)
                        )

            result[i] = (
                upper
                if atom is None
                else atom
            )

        return result.reshape(p.shape)
