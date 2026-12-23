"""Exact Ornstein–Uhlenbeck estimation and distributions in observation time."""

import math

import numpy as np
from scipy.integrate import trapezoid
from scipy.stats import gaussian_kde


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


def _transition(fit, dt):
    """Fraction of the gap closed, innovation SD and limiting variance in observation time."""
    k = fit["k"]
    stationary = fit["v"] / -np.expm1(-2 * k)
    return -np.expm1(-k * dt), np.sqrt(stationary * -np.expm1(-2 * k * dt)), stationary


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
        pull, sd, stationary_variance = _transition(fit, n)
        change = (mu - x) * pull
        mean = x + change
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


def passage_step(fit, periods):
    """Maximum interval for monitoring crossings, in observation steps."""
    return min(periods / 1008, .05 / fit["k"])


def first_passage_times(fit, current, barriers, horizon, periods, simulations=10_000, seed=42,
                        *, reports=(), max_step=None):
    """Simulate marginal first hits in observation intervals. Infinite times are right-censored."""
    mu, k, v = fit["mu"], fit["k"], fit["v"]
    levels = dict.fromkeys(barriers)
    if not levels or not np.isfinite([current, mu, *levels]).all():
        raise ValueError("Provide finite starting and barrier levels.")
    if not np.isfinite([k, v, horizon, periods]).all() or min(k, v, horizon, periods, simulations) <= 0:
        raise ValueError("OU speed, innovation variance, horizon, frequency and path count must be positive.")

    times = {b: np.full(simulations, 0. if b == current else np.inf) for b in levels}
    sides = [[b for b in levels if b < current], [b for b in levels if b > current]]
    sides = [group for group in sides if group]
    if not sides:
        return times

    rng = np.random.default_rng(seed)
    active = np.arange(simulations)
    y = np.full(simulations, current, dtype=float)
    limit = passage_step(fit, periods)
    if max_step is not None:
        if not np.isfinite(max_step) or max_step <= 0:
            raise ValueError("The simulation step must be finite and positive.")
        limit = min(limit, max_step)

    start = 0.
    for end in sorted({t for t in reports if 0 < t < horizon} | {horizon}):
        count = math.ceil((end - start) / limit)
        dt = (end - start) / count
        pull, sd, _ = _transition(fit, dt)
        scale = sd**2 / (2 * np.exp(-k * dt))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("The transition variance is outside numerical precision.")
        for i in range(1, count + 1):
            t = end if i == count else start + i * dt
            following = y + pull * (mu - y) + sd * rng.standard_normal(y.size)
            waiting = np.zeros(y.size, dtype=bool)
            for group in sides:
                # Log form of the bridge test. Share a uniform across nested barriers.
                threshold = -scale * np.log1p(-rng.random(y.size))
                for b in group:
                    pending = np.isinf(times[b][active])
                    # An endpoint crossing gives a nonpositive product and always counts.
                    with np.errstate(over="ignore"):
                        crossed = (y - b) * (following - b) <= threshold
                    times[b][active[pending & crossed]] = t
                    waiting |= pending & ~crossed
            active, y = active[waiting], following[waiting]
            if not active.size:
                return times
        start = end
    return times


def _passage_density(hits, horizon, fraction):
    """Reflect the Gaussian KDE at the boundaries and retain only the observed probability mass."""
    if len(hits) < 20 or np.unique(hits).size < 3:
        return None, None
    try:
        kernel = gaussian_kde(hits)
    except np.linalg.LinAlgError:
        return None, None
    # Resolve the observed support even when it occupies a small part of the horizon.
    margin = 8 * math.sqrt(kernel.covariance[0, 0])
    interior = np.linspace(max(0., hits[0] - margin), min(horizon, hits[-1] + margin), 513)
    grid = np.unique(np.r_[0., interior, horizon])
    density = kernel(grid) + kernel(-grid) + kernel(2 * horizon - grid)
    area = trapezoid(density, grid)
    if not np.isfinite(area) or area <= 0:
        return None, None
    density *= fraction / area
    peak = density.argmax()
    mode = grid[peak] if 0 < peak < len(grid) - 1 else None
    return (grid, density), mode


def passage_statistics(times, horizon, reports):
    """Use all paths for the empirical CDF, inverse CDF and mean capped at the horizon."""
    times = np.asarray(times, dtype=float)
    hits = np.sort(times[np.isfinite(times)])
    fraction = len(hits) / len(times)
    grid = np.unique(np.r_[0., hits, horizon])
    cdf = np.searchsorted(hits, grid, side="right") / len(times)
    reports = np.asarray(reports, dtype=float)
    probabilities = np.searchsorted(hits, reports, side="right") / len(times)
    probabilities[reports > horizon] = np.nan
    quantiles = np.quantile(times, [.15, .50, .85], method="inverted_cdf")
    density, mode = _passage_density(hits, horizon, fraction)
    sd = times.std(ddof=1) if fraction == 1 and len(times) > 1 else None
    return dict(times=times, cdf=(grid, cdf), probabilities=probabilities, fraction=fraction,
                mean=np.minimum(times, horizon).mean(), sd=sd, quantiles=quantiles, density=density, mode=mode)
