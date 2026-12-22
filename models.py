"""Exact OU and Gaussian pseudo-likelihood estimation in observation time."""

import numpy as np
from scipy.optimize import minimize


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


def _coefficients(x, mu, k, v0, a=0, q=0, c=0):
    """Drift and variance per observation step, with v0 the minimum variance."""
    z = mu - x
    return z * (k + a * z**2), v0 + q * (x - c)**2


def pmle_moments(fit, x):
    """Euler approximation to the moments of one subsequent change."""
    mean, variance = _coefficients(np.asarray(x, dtype=float), fit["mu"], fit["k"], fit["sigma"]**2,
                                   fit.get("a", 0), fit.get("q", 0), fit.get("c", 0))
    return mean, np.sqrt(variance)


def gaussian_loss(fit, x, changes):
    """Negative Gaussian log pseudo-likelihood and gradient in free-parameter order."""
    mean, variance = _coefficients(x, **fit)
    error = mean - changes
    loss = .5 * np.sum(np.log(2 * np.pi * variance) + error**2 / variance)
    dm = error / variance
    dv = .5 * (1 / variance - dm**2)
    z = fit["mu"] - x
    gradient = dict(mu=np.sum(dm * (fit["k"] + 3 * fit.get("a", 0) * z**2)),
                    k=np.sum(dm * z), v0=dv.sum())
    if "a" in fit:
        gradient["a"] = np.sum(dm * z**3)
    if "c" in fit:
        w = x - fit["c"]
        gradient["q"] = np.sum(dv * w**2)
        gradient["c"] = -2 * fit["q"] * np.sum(dv * w)
    return loss, np.array([gradient[key] for key in fit])


def fit_pmle(series, model):
    """Fit the free coefficients of specification 2, 3 or 4 on all transitions."""
    if model not in (2, 3, 4):
        raise ValueError("Gaussian PMLE applies to models 2, 3 and 4.")
    cubic, quadratic = model in (3, 4), model in (2, 4)
    levels = np.asarray(series, dtype=float)
    if len(levels) - 1 <= 3 + cubic + 2 * quadratic:
        raise ValueError("Too few transitions for the free parameters.")
    if not np.isfinite(levels).all():
        raise ValueError("Estimation requires finite levels.")
    if np.unique(levels[:-1]).size < 3 + cubic:
        raise ValueError("Too few distinct starting levels to identify the coefficients.")

    starts = levels[:-1] - levels[0]
    location, scale = starts.mean(), starts.std()
    x = (starts - location) / scale
    changes = np.diff(levels) / scale
    speed = -np.mean(x * changes)
    residual = changes - changes.mean() + speed * x
    if np.mean(residual**2) <= np.finfo(float).eps * np.mean(changes**2):
        raise ValueError("The changes have no usable residual variation.")

    # Optimize the minimum variance directly so a vanishing scale cannot mask its gradient.
    variance = changes.var()
    factors = dict(mu=1, k=variance, v0=variance)
    if cubic:
        factors.update(a=variance)
    if quadratic:
        factors.update(q=variance, c=1)
    units = np.array(list(factors.values()))
    # Resolve boundary hits relative to the variance of the standardized changes.
    tolerance = np.sqrt(np.finfo(float).eps) * variance
    lower = {"mu": None, "c": None, "v0": np.finfo(float).eps}
    bounds = [(lower.get(p, 0), None) for p in factors]

    def objective(params):
        loss, gradient = gaussian_loss(dict(zip(factors, params * units)), x, changes)
        return loss, gradient * units

    seeds = [(0., 0.), (.2, 0.)]
    if quadratic:
        seeds += [(.2, -1.), (.2, 1.)]
    best = None
    reason = "The optimizer did not converge."
    for fraction, centre in seeds:
        initial = dict(mu=changes.mean() / speed if speed > 0 and not fraction else 0.,
                       k=speed / variance if speed > 0 else .5, v0=1., a=fraction, q=fraction, c=centre)
        try:
            result = minimize(objective, [initial[p] for p in factors], jac=True, method="L-BFGS-B",
                              bounds=bounds, options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 500})
        except FloatingPointError:
            reason = "The likelihood could not be evaluated reliably."
            continue
        if not result.success or not np.isfinite(result.fun) or not np.isfinite(result.x).all():
            continue
        fit = dict(zip(factors, result.x * units))
        if fit["k"] <= tolerance:
            reason = "The linear drift coefficient is zero or numerically negligible."
            continue
        if fit["v0"] <= tolerance:
            reason = "The volatility scale collapsed to zero."
            continue
        if 0 < fit.get("q", 0) <= tolerance:
            reason = "The minimum of the variance is poorly identified."
            continue
        if best is None or result.fun < best[0]:
            best = result.fun, fit
    if best is None:
        raise ValueError(reason)

    _, fit = best
    if quadratic and fit["q"] == 0:
        del fit["c"]
    for key in ("mu", "c"):
        if key in fit:
            fit[key] = levels[0] + location + scale * fit[key]
    fit["sigma"] = np.sqrt(fit.pop("v0")) * scale
    if cubic:
        fit["a"] /= scale**2
    else:
        fit["half_life"] = np.log(2) / fit["k"]
    if not np.isfinite(list(fit.values())).all() or fit["sigma"] <= 0:
        raise ValueError("Unusable parameter scale.")
    return fit


def fit_all(series):
    """A failure in one specification leaves all other estimates available."""
    fits, errors = {}, {}
    for model in (1, 2, 3, 4):
        try:
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                fits[model] = fit_ou(series) if model == 1 else fit_pmle(series, model)
        except (ValueError, ArithmeticError) as exc:
            errors[model] = str(exc)
    return fits, errors


def annualize(values, periods):
    """Convert estimates, refits or summary columns, leaving one-step moments untouched."""
    factors = dict(mu=1, k=periods, a=periods, sigma=np.sqrt(periods), q=periods, c=1, half_life=1)
    result = {key: values[key] * factor for key, factor in factors.items() if key in values}
    if "half_life" in result and periods != 1:
        result["half_life_years"] = result["half_life"] / periods
    return result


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
