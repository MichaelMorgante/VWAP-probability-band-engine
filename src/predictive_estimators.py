"""Reference innovation and conditional scale estimators.

The estimation functions preserve the numerical constructions
established in the adaptive and dynamic distribution studies.

Historical inputs must consist exclusively of eligible,
previously completed observations.
"""

import numpy as np

from scipy import stats
from scipy.optimize import minimize_scalar


# Reference estimation settings.
shape_df_bounds = (2.1, 200)

student_df_bounds = (2.1, 200)
student_optimizer_tolerance = 1e-5

conditional_clip_probabilities = (0.05, 0.95)
conditional_slope_bounds = (-1.0, 1.0)


def fit_adaptive_innovation_shape(innovations):
    """
    Estimate marginal innovation shape using
    previously completed observations.

    The scale correction is shared by all
    recalibrated distribution candidates.
    """
    innovations = np.asarray(
        innovations,
        dtype=float,
    )

    assert np.isfinite(innovations).all()

    correction = np.sqrt(
        np.mean(innovations**2)
    )

    assert correction > 0

    normalised = innovations / correction


    # Fit a zero-mean, unit-variance Student's t.
    def objective(nu):

        multiplier = np.sqrt(
            (nu - 2) / nu
        )

        return -stats.t.logpdf(
            normalised,
            df=nu,
            scale=multiplier,
        ).mean()


    fitted = minimize_scalar(
        objective,
        bounds=shape_df_bounds,
        method="bounded",
        options={"xatol": 1e-5},
    )

    if not fitted.success:
        raise RuntimeError(
            "Student's t shape estimation failed."
        )

    nu = float(fitted.x)

    assert nu > 2


    # Isolate empirical distributional shape.
    empirical_std = normalised.std(ddof=0)

    assert empirical_std > 0

    empirical = (
        normalised - normalised.mean()
    ) / empirical_std


    np.testing.assert_allclose(
        empirical.mean(),
        0.0,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        empirical.var(ddof=0),
        1.0,
        rtol=1e-10,
        atol=1e-10,
    )


    return correction, nu, empirical


def normalised_estimation_weights(
    observations,
    weights=None,
):
    """
    Validate a one-dimensional estimation sample
    and its nonnegative observation weights.
    """
    values = np.asarray(
        observations,
        dtype=float,
    )

    if (
        values.ndim != 1
        or len(values) == 0
        or not np.isfinite(values).all()
    ):

        raise ValueError(
            "Finite one-dimensional observations required."
        )


    if weights is None:

        weights = np.ones(
            len(values),
            dtype=float,
        )

    else:

        weights = np.asarray(
            weights,
            dtype=float,
        )


    if (
        weights.shape != values.shape
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or weights.sum() <= 0
    ):

        raise ValueError(
            "Invalid estimation weights."
        )


    return values, weights / weights.sum()


def fit_weighted_student_shape(
    innovations,
    weights=None,
):
    """
    Fit a zero-mean, unit-variance Student's t
    distribution after weighted RMS normalisation.
    """
    e, weights = normalised_estimation_weights(
        innovations,
        weights,
    )

    second_moment = np.dot(
        weights,
        e**2,
    )

    if (
        not np.isfinite(second_moment)
        or second_moment <= 0
    ):

        raise ValueError(
            "Positive second moment required."
        )


    rms = np.sqrt(second_moment)
    z = e / rms

    np.testing.assert_allclose(
        np.dot(weights, z**2),
        1.0,
        rtol=1e-10,
        atol=1e-10,
    )


    def objective(nu):

        multiplier = np.sqrt(
            (nu - 2) / nu
        )

        return -np.dot(
            weights,

            stats.t.logpdf(
                z,
                df=nu,
                scale=multiplier,
            ),
        )


    fitted = minimize_scalar(
        objective,
        bounds=student_df_bounds,
        method="bounded",
        options={
            "xatol": student_optimizer_tolerance,
        },
    )


    if not fitted.success:

        raise RuntimeError(
            "Student's t estimation failed."
        )


    nu = float(fitted.x)

    assert student_df_bounds[0] <= nu
    assert nu <= student_df_bounds[1]
    assert np.isfinite(fitted.fun)


    return {
        "df": nu,
        "estimation_rms": float(rms),
        "objective": float(fitted.fun),
        "observations": len(e),
    }


def fit_conditional_scale(
    innovations,
    naive_scales,
):
    """
    Profiled Gaussian quasi-likelihood estimation
    of a conditional innovation second moment.

    All input observations must belong to
    previously completed sessions.
    """
    e = np.asarray(
        innovations,
        dtype=float,
    )

    b = np.asarray(
        naive_scales,
        dtype=float,
    )


    if (
        e.ndim != 1
        or len(e) == 0
        or e.shape != b.shape
        or not np.isfinite(e).all()
        or not np.isfinite(b).all()
        or (b <= 0).any()
    ):

        raise ValueError(
            "Valid matched innovations and scales required."
        )


    median_scale = float(
        np.median(b)
    )

    raw_covariate = (
        np.log(b)
        - np.log(median_scale)
    )

    lower, upper = np.quantile(
        raw_covariate,
        conditional_clip_probabilities,
    )

    x = np.clip(
        raw_covariate,
        lower,
        upper,
    )

    e_squared = e**2


    if (
        not np.isfinite(e_squared).all()
        or e_squared.mean() <= 0
        or lower >= upper
    ):

        raise ValueError(
            "Conditional correction is not estimable."
        )


    def profiled_intercept(beta):

        variance_level = np.mean(
            e_squared * np.exp(-beta * x)
        )

        return np.log(variance_level)


    def profiled_objective(beta):

        alpha = profiled_intercept(beta)

        return (
            alpha
            + beta * x.mean()
            + 1.0
        )


    fitted = minimize_scalar(
        profiled_objective,

        bounds=conditional_slope_bounds,
        method="bounded",

        options={
            "xatol": 1e-6,
        },
    )


    if not fitted.success:

        raise RuntimeError(
            "Conditional scale estimation failed."
        )


    # Include the boundaries and nested
    # unconditional model explicitly.
    candidate_slopes = [
        float(fitted.x),
        conditional_slope_bounds[0],
        conditional_slope_bounds[1],
        0.0,
    ]

    beta = min(
        candidate_slopes,
        key=profiled_objective,
    )

    alpha = float(
        profiled_intercept(beta)
    )


    assert np.isfinite(alpha)
    assert np.isfinite(beta)

    assert (
        profiled_objective(beta)
        <= profiled_objective(0.0) + 1e-10
    )


    conditional_variance = np.exp(
        alpha + beta * x
    )


    # The intercept first-order condition
    # implies unit mean fitted squared residual.
    np.testing.assert_allclose(
        np.mean(
            e_squared / conditional_variance
        ),
        1.0,
        rtol=1e-10,
        atol=1e-10,
    )


    return {
        "alpha": alpha,
        "beta": float(beta),

        "median_scale": median_scale,

        "clip_lower": float(lower),
        "clip_upper": float(upper),

        "objective": float(
            profiled_objective(beta)
        ),

        "unconditional_objective": float(
            profiled_objective(0.0)
        ),

        "slope_at_bound": bool(
            beta in conditional_slope_bounds
        ),
    }


def conditional_scale_multiplier(
    naive_scales,
    parameters,
):
    """
    Apply previously estimated conditional scale
    parameters to available forecast-time scales.
    """
    b = np.asarray(
        naive_scales,
        dtype=float,
    )

    if (
        not np.isfinite(b).all()
        or (b <= 0).any()
    ):

        raise ValueError(
            "Positive forecast-time scales required."
        )


    x = (
        np.log(b)
        - np.log(parameters["median_scale"])
    )

    x = np.clip(
        x,
        parameters["clip_lower"],
        parameters["clip_upper"],
    )


    multiplier = np.exp(
        0.5 * (
            parameters["alpha"]
            + parameters["beta"] * x
        )
    )


    assert np.isfinite(multiplier).all()
    assert (multiplier > 0).all()


    return multiplier
