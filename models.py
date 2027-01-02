"""Exact Ornstein–Uhlenbeck estimates, forecasts and simulation in observation time."""

import math
from functools import lru_cache

import numpy as np
from scipy.integrate import quad, trapezoid
from scipy.special import erfc, erfcinv, erfcx, ndtr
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


def binomial_interval(count, n):
    """95% Wilson interval, including samples with no events or all events."""
    z = 1.959963984540054
    p = np.asarray(count) / n
    center = (np.asarray(count) + z*z/2) / (n + z*z)
    half = z * np.sqrt(n*p*(1-p) + z*z/4) / (n + z*z)
    return np.where(p == 0, 0., center-half), np.where(p == 1, 1., center+half)


def path_batches(series, fit, steps, simulations=10_000, seed=42):
    """Simulate exact OU transitions from the latest observation, including entry."""
    if (not np.isfinite([steps, simulations]).all() or steps < 1 or steps != int(steps)
            or simulations < 1 or simulations != int(simulations)):
        raise ValueError("Choose positive whole observation and path counts.")
    steps, simulations = int(steps), int(simulations)
    rng = np.random.default_rng([seed, 0, 1])
    start = np.asarray(series, dtype=float)[-1]
    pull, sd, _ = _transition(fit, 1)
    batch = max(1, 1_000_000 // (steps + 1))
    for offset in range(0, simulations, batch):
        size = min(batch, simulations - offset)
        paths = np.empty((steps + 1, size))
        paths[0] = start
        with np.errstate(over="ignore", invalid="ignore"):
            paths[1:] = sd * rng.standard_normal((steps, size))
            for prev, current in zip(paths, paths[1:]):
                current += prev + pull * (fit["mu"] - prev)
        if not np.isfinite(paths).all():
            raise ValueError("Simulation produced a nonfinite path. No paths were discarded.")
        yield paths.T


def conditional_distributions(fit, x, steps):
    """Return exact OU forecasts and stationary variance in observation units."""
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
    return dict(mean=mean, change=change, sd=sd, increase=ndtr(z), decrease=ndtr(-z)), stationary_variance


def normal_grid(mean, sd):
    z = np.linspace(-4, 4, 321)
    return mean + sd*z, np.exp(-z**2 / 2) / (sd * np.sqrt(2*np.pi))


def trade_outcomes(fit, x, values, direction):
    """Gross convergence and adverse two-standard-deviation outcomes per unit spread."""
    if direction is None:
        return {}
    expected = direction * values["change"]
    width = 2 * values["sd"]
    return dict(at_mean=direction * (fit["mu"] - x), expected=expected,
                band=values["mean"] - direction * width, at_band=expected - width)


def trade_ratios(values, steps, periods, direction, carry=None, cost=None):
    """Signed unit-spread ratios. Adjustments accrue for the full holding period."""
    if not np.isfinite(periods) or periods <= 0:
        raise ValueError("Observations per year must be finite and positive.")
    years = np.array(steps, dtype=float, ndmin=1) / periods
    gain = values["change"] * (np.nan if direction is None else direction)
    sd = values["sd"]

    def ratio(pnl):
        return np.divide(pnl, sd, out=np.full_like(years, np.nan), where=sd > 0)

    raw = ratio(gain)
    ratios = dict(sharpe=raw, annualized_sharpe=raw / np.sqrt(years))
    if carry is not None or cost is not None:
        adjusted = ratio(gain + (carry or 0.) * years - 2 * (cost or 0.))
        ratios.update(adjusted=adjusted, adjusted_annual=adjusted / np.sqrt(years))
    return ratios


def annualize(values, periods):
    """Use the same reporting scale for estimates, refits and precision summaries."""
    return dict(mu=values["mu"], k=periods * values["k"], sigma=np.sqrt(periods) * values["sigma"],
                half_life=values["half_life"])


def precision(series, fit, simulations=10_000, seed=42, *, progress=None):
    """Refit exact OU histories of the same length conditional on the original first level."""
    levels = np.asarray(series, dtype=float)
    if not np.isfinite(simulations) or simulations < 1 or simulations != int(simulations):
        raise ValueError("Choose a positive whole number of refits.")
    simulations = int(simulations)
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
        if progress:
            progress((start + size) / simulations)
    refits = np.concatenate(estimates)
    summary = None
    if len(refits) >= 2:
        summary = np.column_stack((refits.std(axis=0, ddof=1),
                                   np.quantile(refits, [.025, .975], axis=0).T))
    return dict(refits=refits, attempted=simulations, seed=seed, summary=summary, parameters=PARAMETERS)


def _passage_scale(fit, current):
    k = fit["k"]
    if not np.isfinite([current, fit["mu"], k]).all() or k <= 0:
        raise ValueError("Provide finite OU levels and a positive, finite speed.")
    sigma = fit.get("sigma")
    if sigma is None and fit.get("v", 0) > 0:
        sigma = math.sqrt(fit["v"]) * math.sqrt(2 * k / -math.expm1(-2 * k))
    if sigma is None or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("The OU diffusion must be finite and positive.")
    return math.sqrt(k) / sigma


@lru_cache(maxsize=128)
def _passage_integral(k, lower, upper):
    if not -math.inf < lower < upper < math.inf:
        return None
    # With full_output, quad returns a message instead of emitting a convergence warning.
    area, _, _, *failure = quad(erfcx, lower, upper, full_output=True)
    mean = math.sqrt(math.pi) * area / k
    return mean if not failure and 0 < mean < math.inf else None


def mean_hitting_time(fit, current, barrier):
    """Unrestricted continuous OU mean to a single fixed level, in observation units."""
    scale = _passage_scale(fit, current)
    if not math.isfinite(barrier):
        raise ValueError("The barrier must be finite.")
    if current == barrier:
        return 0.
    mu = float(fit["mu"])
    if current < barrier:
        scale = -scale
    mean = _passage_integral(float(fit["k"]), (float(barrier) - mu) * scale, (float(current) - mu) * scale)
    if mean is None:
        raise ArithmeticError("The continuous OU mean could not be evaluated reliably.")
    return mean


def equilibrium_cdf(fit, current, t):
    """Probability of a first continuous hit of the OU mean by time t."""
    d = _passage_scale(fit, current) * abs(current - fit["mu"])
    t = np.asarray(t, dtype=float)
    if not np.isfinite(t).all() or np.any(t < 0):
        raise ValueError("Elapsed time must be finite and nonnegative.")
    if current == fit["mu"]:
        return np.ones_like(t)
    # Scale both numerator and denominator by exp(-kt) to avoid large positive exponents.
    with np.errstate(divide="ignore", over="ignore"):
        h = fit["k"] * t
        return erfc(d * np.exp(-h) / np.sqrt(-np.expm1(-2 * h)))


def passage_step(fit, periods):
    """Maximum interval for monitoring crossings, in observation steps."""
    return min(periods / 1008, .05 / fit["k"])


def first_passage_times(fit, current, barriers, horizon, periods, simulations=10_000, seed=42,
                        *, reports=(), max_step=None, extrema=None):
    """Simulate marginal first hits in observation intervals. Infinite times are right-censored."""
    mu, k, v = fit["mu"], fit["k"], fit["v"]
    levels = dict.fromkeys(barriers)
    if not levels or not np.isfinite([current, mu, *levels]).all():
        raise ValueError("Provide finite starting and barrier levels.")
    if not np.isfinite([k, v, horizon, periods]).all() or min(k, v, horizon, periods, simulations) <= 0:
        raise ValueError("OU speed, innovation variance, horizon, frequency and path count must be positive.")

    times = {b: np.full(simulations, 0. if b == current else np.inf) for b in levels}
    sides = [[b for b in levels if b < current], [b for b in levels if b > current]]
    if extrema is None and not any(sides):
        return times

    rng = np.random.default_rng(seed)
    active = np.arange(simulations)
    y = np.full(simulations, current, dtype=float)
    if extrema is not None:
        extrema.update(minimum=y.copy(), maximum=y.copy())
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
            if not np.isfinite(following).all():
                raise ValueError("A simulated OU level is nonfinite.")
            middle, half = y / 2 + following / 2, y / 2 - following / 2
            if extrema is None:
                waiting = np.zeros(y.size, dtype=bool)
            for upper, group in enumerate(sides):
                if not group and extrema is None:
                    continue
                # Solve (y-a)(z-a) = threshold once per side, sharing the draw across nested barriers.
                threshold = -scale * np.log1p(-rng.random(y.size))
                radius = np.hypot(half, np.sqrt(threshold))
                edge = middle + radius if upper else middle - radius
                if extrema is not None:
                    best = extrema["maximum" if upper else "minimum"]
                    update = np.maximum if upper else np.minimum
                    update(best, edge, out=best)
                for b in group:
                    pending = np.isinf(times[b][active])
                    crossed = edge >= b if upper else edge <= b
                    times[b][active[pending & crossed]] = t
                    if extrema is None:
                        waiting |= pending & ~crossed
            if extrema is not None:
                y = following
            else:
                active, y = active[waiting], following[waiting]
                if not active.size:
                    return times
        start = end
    return times


def monitored_passages(series, fit, barriers, steps, simulations=10_000, seed=42):
    """First hits on the same observation grid used for execution. Keep monitoring after hits."""
    x = float(np.asarray(series)[-1])
    times = {b: np.full(simulations, np.inf) for b in barriers}
    if not times or not np.isfinite([x, *times]).all():
        raise ValueError("Provide finite starting and barrier levels.")
    minimum, maximum = np.empty(simulations), np.empty(simulations)
    start = 0
    for paths in path_batches(series, fit, steps, simulations, seed):
        rows = slice(start, start + len(paths))
        minimum[rows], maximum[rows] = paths.min(axis=1), paths.max(axis=1)
        for b, t in times.items():
            hits = paths >= b if b >= x else paths <= b
            t[rows] = np.where(hits.any(axis=1), hits.argmax(axis=1), np.inf)
        start += len(paths)
    if start != simulations:
        raise ValueError("Incomplete simulation batch.")
    return dict(times=times, minimum=minimum, maximum=maximum)


def inverse_stop(paths, entry, probability, upper):
    """Return a fixed level from path extrema and count ties in the achieved rate."""
    if not 0 < probability < 1:
        raise ValueError("The desired probability must be strictly between zero and one.")
    extrema = paths["maximum" if upper else "minimum"]
    level = np.quantile(extrema, 1 - probability if upper else probability)
    if level == entry:
        return None, (extrema != entry).mean()
    return level, (extrema >= level if upper else extrema <= level).mean()


def passage_interval(times, start, end):
    """Empirical probability of the first hit in (start, end], including censored paths."""
    times = np.asarray(times)
    return ((times > start) & (times <= end)).mean()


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


def passage_statistics(times, horizon, reports, *, discrete=False, fit=None, current=None, barrier=None):
    """Keep simulated diagnostics separate from unrestricted continuous OU results."""
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not times.size or np.isnan(times).any() or np.any(times < 0):
        raise ValueError("Invalid first passage times.")
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("The first passage horizon must be finite and positive.")
    times = np.where(times > horizon, np.inf, times)
    hits = np.sort(times[np.isfinite(times)])
    fraction = len(hits) / len(times)
    reports = np.asarray(reports, dtype=float)
    empirical = np.searchsorted(hits, reports, side="right") / len(times)
    empirical[reports > horizon] = np.nan
    capped = np.minimum(times, horizon)
    restricted = capped.mean()
    mean = restricted if fraction == 1 else None
    error = None
    continuous = not discrete and fit is not None
    if continuous:
        try:
            mean = mean_hitting_time(fit, current, barrier)
        except ArithmeticError as exc:
            mean, error = None, str(exc)
    analytic = continuous and barrier == fit["mu"]
    if analytic:
        grid = np.unique(np.r_[np.linspace(0, horizon, 513), reports[reports <= horizon]])
        cdf = equilibrium_cdf(fit, current, grid)
        probabilities = np.where(reports <= horizon, equilibrium_cdf(fit, current, reports), np.nan)
        d = _passage_scale(fit, current) * abs(current - fit["mu"])
        z = erfcinv([.5, .9])
        # Evaluate log(1 + (d/z)^2) without squaring a potentially huge ratio.
        quantiles = (np.log1p((d/z)**2) if d <= 1 else
                     2 * (math.log(d) - np.log(z)) + np.log1p((z/d)**2)) / (2 * fit["k"])
    else:
        grid = np.unique(np.r_[0., hits, horizon])
        cdf = np.searchsorted(hits, grid, side="right") / len(times)
        probabilities = empirical
        quantiles = np.quantile(times, [.50, .90], method="inverted_cdf")
    mass = density = mode = None
    if discrete:
        dates, counts = np.unique(hits, return_counts=True)
        mass = dates, counts / len(times)
        if counts.size and np.count_nonzero(counts == counts.max()) == 1:
            mode = dates[counts.argmax()]
    else:
        density, mode = _passage_density(hits, horizon, fraction)
    sd = capped.std(ddof=1) if len(times) > 1 else None
    se = sd / np.sqrt(len(times)) if sd is not None else None
    if fraction < 1:
        mode = sd = None
    elif hits[-1] == 0:
        mode = 0.
    return dict(times=times, cdf=(grid, cdf), analytic=analytic, probabilities=probabilities,
                empirical=empirical, fraction=fraction, mean=mean, restricted=restricted, error=error,
                se=se, sd=sd, quantiles=quantiles, density=density, mass=mass, mode=mode)
