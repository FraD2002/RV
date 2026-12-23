"""Exact Ornstein–Uhlenbeck estimation and distributions in observation time."""

import math

import numpy as np


PARAMETERS = ("mu", "k", "sigma", "half_life")


def _estimate(levels):
    """Fit one or more histories along the last axis, conditioning on the first level."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # Shift first so rounding the mean of a constant series cannot create variation.
        x = levels[..., :-1] - levels[..., :1]
        y = levels[..., 1:] - levels[..., :1]
        x_mean = x.mean(axis=-1)
        x -= x_mean[..., None]
        y -= y.mean(axis=-1, keepdims=True)
        ss = (x * x).sum(axis=-1)
        b = (x * y).sum(axis=-1) / ss
        residuals = y - b[..., None] * x
        v = (residuals * residuals).mean(axis=-1)

        # The mean change telescopes. Avoid subtracting two nearly equal means.
        change = (levels[..., -1] - levels[..., 0]) / x.shape[-1]
        gap = 1 - b
        mu = levels[..., 0] + x_mean + change / gap
        k = -np.log(b)
        sigma = np.sqrt(v) * np.sqrt((2 * k / gap) / (1 + b))
        half_life = np.log(2) / k

    fit = dict(mu=mu, k=k, sigma=sigma, half_life=half_life, b=b, v=v)
    # Allow for a few rounding errors from centering, regression and subtraction.
    roundoff = 8 * np.finfo(float).eps
    tolerance = roundoff * np.max(np.abs(levels), axis=-1)
    checks = (
        (ss > 0, "Starting levels must vary."),
        ((b > roundoff) & (gap > roundoff),
         "The fitted slope must lie strictly between zero and one."),
        (np.sqrt(v) > tolerance, "Residual variance is zero or numerically negligible."),
        (np.isfinite(list(fit.values())).all(axis=0), "OU estimates must be finite."),
    )
    valid = True
    for ok, message in checks:
        if levels.ndim == 1 and not ok:
            raise ValueError(message)
        valid = valid & ok
    return fit, valid


def fit_ou(series):
    """Estimate OU parameters by exact Gaussian conditional maximum likelihood."""
    levels = np.asarray(series, dtype=float)
    if levels.ndim != 1 or len(levels) < 4:
        raise ValueError("OU estimation requires at least four levels.")
    if not np.isfinite(levels).all():
        raise ValueError("OU estimation requires finite levels.")
    return _estimate(levels)[0]


def moments(fit, x):
    """Conditional mean and standard deviation of the next change at each level."""
    x = np.asarray(x, dtype=float)
    return (1 - fit["b"]) * (fit["mu"] - x), np.full_like(x, np.sqrt(fit["v"]))


def conditional_distributions(fit, x, steps, periods=None):
    """Return OU forecasts and stationary variance. Supply observations per year for convergence Sharpe ratios."""
    mu, k, v = fit["mu"], fit["k"], fit["v"]
    n = np.array(steps, dtype=float, ndmin=1)
    if n.ndim != 1 or not n.size or not np.isfinite(n).all() or np.any(n <= 0):
        raise ValueError("Horizons must be finite and positive.")
    if not np.isfinite([x, mu]).all():
        raise ValueError("The current level and long-run mean must be finite.")
    if not np.isfinite([k, v]).all() or k <= 0 or v <= 0:
        raise ValueError("The OU speed and innovation variance must be finite and positive.")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        change = (mu - x) * -np.expm1(-k * n)
        mean = x + change
        stationary_variance = v / -np.expm1(-2 * k)
        sd = np.sqrt(stationary_variance * -np.expm1(-2 * k * n))
        z = change / sd
    if not np.isfinite(stationary_variance) or not np.isfinite([mean, change, sd, z]).all() or np.any(sd <= 0):
        raise ValueError("The OU distribution requires finite moments and a positive standard deviation.")

    # Evaluate each tail directly to preserve small probabilities.
    def cdf(values):
        return np.array([0.5 * math.erfc(-value / math.sqrt(2)) for value in values])

    result = dict(mean=mean, change=change, sd=sd, increase=cdf(z), decrease=cdf(-z))
    if periods is not None:
        if not np.isfinite(periods) or periods <= 0:
            raise ValueError("Observations per year must be finite and positive.")
        # A unit convergence position is long below the mean and short above it.
        sharpe = np.abs(z)
        result.update(sharpe=sharpe, annualized_sharpe=sharpe * np.sqrt(periods / n))
    return result, stationary_variance


def annualize(values, periods):
    """Use the same reporting scale for estimates, refits and precision summaries."""
    result = dict(mu=values["mu"], k=periods * values["k"], sigma=np.sqrt(periods) * values["sigma"],
                  half_life=values["half_life"])
    if periods != 1:
        result["half_life_years"] = values["half_life"] / periods
    return result


def coefficients(annual, x):
    """Instantaneous drift and diffusion in model years."""
    x = np.asarray(x, dtype=float)
    return annual["k"] * (annual["mu"] - x), np.full_like(x, annual["sigma"])


def precision(series, fit, simulations=10_000, seed=42):
    """Simulate exact OU histories and keep valid refits in PARAMETERS order."""
    levels = np.asarray(series, dtype=float)
    rng = np.random.default_rng(seed)
    mu, b, sd = fit["mu"], fit["b"], np.sqrt(fit["v"])
    batch = max(1, 2_000_000 // len(levels))
    estimates = []
    for start in range(0, simulations, batch):
        size = min(batch, simulations - start)
        # Contiguous histories keep the reductions identical to a single fit.
        paths = np.empty((len(levels), size), order="F")
        paths[0] = levels[0]
        paths[1:] = mu * (1 - b) + sd * rng.standard_normal((size, len(levels) - 1)).T
        for previous, current in zip(paths, paths[1:]):
            current += b * previous
        params, valid = _estimate(paths.T)
        estimates.append(np.column_stack([params[key][valid] for key in PARAMETERS]))

    refits = np.concatenate(estimates)
    summary = None
    if len(refits) >= 2:
        se = refits.std(axis=0, ddof=1)
        quantiles = np.quantile(refits, [0.025, 0.975], axis=0)
        summary = np.column_stack((se, quantiles.T))
    return dict(refits=refits, attempted=simulations, seed=seed, summary=summary)
