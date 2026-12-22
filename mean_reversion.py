"""Chapter 2. Inspect the empirical coefficients before choosing an equation."""

from dataclasses import dataclass, replace
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import gamma, invgamma, norm
from statsmodels.tsa.stattools import acf

from data import check_grid


def check_parameters(params, bounds):
    if bounds.keys() - params.keys():
        raise ValueError("Provide starting values for every parameter with bounds.")
    for name, value in params.items():
        low, high = bounds.get(name, (None, None))
        if value is None or not np.isfinite(value):
            raise ValueError(f"Enter a finite initial value for {name}.")
        if any(b is not None and not np.isfinite(b) for b in (low, high)):
            raise ValueError(f"Use finite bounds or leave them blank for {name}.")
        if low is not None and high is not None and low >= high:
            raise ValueError(f"The lower bound must be below the upper bound for {name}.")
        if (low is not None and value < low) or (high is not None and value > high):
            raise ValueError(f"{name} = {value:g} is outside its bounds [{low}, {high}].")


def check_states(x, domain):
    x = np.asarray(x, dtype=float)
    bad = ~np.isfinite(x) | ((domain == "positive") & (x <= 0))
    if np.any(bad):
        requirement = "finite and strictly positive" if domain == "positive" else "finite"
        raise ValueError(f"Spread {x[bad][0]:g} is outside the domain. Values must be {requirement}.")
    return x


def coefficient(function, x, params, kind):
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        values = np.asarray(function(x, params))
    if np.iscomplexobj(values) or values.shape not in ((), np.shape(x)):
        raise ValueError(f"{kind} must return a real scalar or one real value per starting spread.")
    values = np.broadcast_to(values.astype(float, copy=False), np.shape(x))
    bad = ~np.isfinite(values) | ((kind == "Diffusion") & (values <= 0))
    if bad.any():
        rule = "finite and strictly positive" if kind == "Diffusion" else "finite"
        raise ValueError(f"{kind} {function} gives {values[bad][0]:g} at x = {x[bad][0]:g}. It must be {rule}.")
    return values


@dataclass(frozen=True)
class SDE:
    """The optional transition(x, h, params) returns a frozen SciPy distribution."""
    drift: Callable
    diffusion: Callable
    params: dict
    dt: float = 1.
    transition: Callable | None = None
    bounds: dict | None = None
    description: str = ""
    domain: str = "real"
    forms: tuple = (None, None)

    def __post_init__(self):
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("Time per observation must be finite and positive.")
        if self.domain not in ("real", "positive"):
            raise ValueError("Choose the real line or the strictly positive half-line.")
        check_parameters(self.params, self.bounds or {})

    def coefficients(self, x):
        x = check_states(x, self.domain)
        return (coefficient(self.drift, x, self.params, "Drift"),
                coefficient(self.diffusion, x, self.params, "Diffusion"))

    def conditional(self, x):
        """One observed step, using the same law for estimation and validation."""
        f, g = self.coefficients(x)
        if self.transition is not None:
            return self.transition(x, self.dt, self.params)
        return norm(x + f*self.dt, g*np.sqrt(self.dt))


def buckets(s, bins=12, dt=1.):
    """Group each change by the starting spread. Keep empty intervals."""
    check_grid(s)
    if not np.isfinite(dt) or dt <= 0 or len(s) < 2:
        raise ValueError("Provide at least one transition and a positive time step.")
    values = s.to_numpy(dtype=float)
    edges = np.histogram_bin_edges(values[:-1], bins=bins)
    labels = pd.cut(values[:-1], edges, include_lowest=True)
    if labels.isna().any():
        raise ValueError("Intervals must cover every starting spread.")
    groups = pd.DataFrame(dict(start=values[:-1], change=np.diff(values))).groupby(labels, observed=False)
    table = groups.change.agg(["size", "mean", "std", "sem"])
    table["start_mean"] = groups.start.mean()
    table["left"], table["right"] = edges[:-1], edges[1:]
    table.index = pd.Index((edges[:-1]+edges[1:])/2, name="midpoint")
    table["drift"] = table.pop("mean") / dt
    table["drift_se"] = table.pop("sem") / dt
    table["diffusion"] = table.pop("std") / np.sqrt(dt)
    # Approximate standard error of a sample SD under local normality.
    table["diffusion_se"] = table.diffusion / np.sqrt(2*(table["size"]-1).where(table["size"] > 1))
    return table


def mixture_moments(start, changes, variances, table):
    """Total variance includes dispersion of conditional means within each interval."""
    edges = np.r_[table.left.iloc[0], table.right]
    labels = pd.cut(start, edges, include_lowest=True)
    groups = pd.DataFrame(dict(change=changes, variance=variances)).groupby(labels, observed=False)
    return (groups.change.mean().to_numpy(),
            (groups.variance.mean() + groups.change.var(ddof=0)).to_numpy())


def validation(s, model, table):
    values = s.to_numpy(dtype=float)
    x, y = values[:-1], values[1:]
    law = model.conditional(x)
    mean, var = np.broadcast_arrays(law.mean(), law.var(), x)[:2]
    if (var <= 0).any() or not np.isfinite([mean, var]).all():
        raise ValueError("The one-step conditional mean or variance is invalid. Review the equation.")
    errors = pd.Series((y-mean)/np.sqrt(var), index=s.index[1:], name="Standardized error")
    if not np.isfinite(errors).all():
        raise ValueError("Nonfinite prediction error. Check the conditional variance.")
    change, variance = mixture_moments(x, mean-x, var, table)
    matched = table.assign(step_drift=change/model.dt, step_diffusion=np.sqrt(variance/model.dt))
    return matched, errors


def error_plot(errors):
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.6), width_ratios=[2, 1, 1], layout="constrained")
    axes[0].plot(errors.index, errors, lw=1)
    axes[0].set(xlabel="Observation date", ylabel="Standardized error")
    for ax, values, title in zip(axes[1:], [errors, errors**2], ["Errors", "Squared errors"]):
        ax.set(title=title, xlabel="Lag (observations)", ylabel="Autocorrelation")
        ax.axhline(0, color="grey", lw=.8)
        if values.nunique() > 1:
            corr = acf(values, nlags=min(20, len(errors)-1))[1:]
            ax.bar(np.arange(1, len(corr)+1), corr)
        else:
            ax.set_title(f"{title} · unavailable")
    return fig


def diagnostic_figure(table, dt, curves=(), roots=(), step_label=None, unit="quote units"):
    """Overlay smooth curves on fixed intervals. Each curve can omit either component."""
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, layout="constrained")
    for i, (ax, key, scale) in enumerate(zip(axes, ["drift", "diffusion"], ["time", "√time"])):
        ax.errorbar(table.index, table[key], yerr=table[key+"_se"], fmt="o", label="Empirical ± 1 SE")
        for j, (label, grid, f, g) in enumerate(curves):
            curve = (f, g)[i]
            if curve is not None:
                style = "--" if label == "Initial" else "-" if label == "Fitted" else ["-", "--", "-.", ":"][j%4]
                ax.plot(grid, curve, ls=style, label=label)
        if step_label:
            ax.plot(table.index, table["step_"+key], "x:", label=step_label)
        period = scale.replace("time", "observation") if dt == 1 else scale
        ax.set_ylabel(f"{key.title()} ({unit}/{period})")
        ax.legend(fontsize="small", ncol=2)
    axes[0].axhline(0, color="grey", lw=.8)
    for root in roots:
        axes[0].axvline(root, color="grey", ls=":", lw=1)
    axes[2].bar(table.index, table["size"], width=.85*(table.right-table.left))
    axes[2].set(xlabel=f"Starting level ({unit}) · interval midpoint", ylabel="Observations",
                xlim=(table.left.iloc[0], table.right.iloc[-1]))
    fig.suptitle(f"Empirical coefficients · Δt = {dt:g} per observation")
    return fig


def diagnose(s, bins=12, *, dt=None, model=None):
    if dt is None:
        dt = 1. if model is None else model.dt
    elif model is not None and dt != model.dt:
        raise ValueError("The diagnostic and model time steps must match.")
    table = buckets(s, bins, dt)
    unit = s.attrs.get("unit", "quote units")
    if model is None:
        return table, diagnostic_figure(table, dt, unit=unit)
    table, _ = validation(s, model, table)
    table["fitted_drift"], table["fitted_diffusion"] = model.coefficients(table.index.to_numpy())
    grid = np.linspace(s.min(), s.max(), 401)
    curves = [("Fitted", grid, *model.coefficients(grid))]
    step_label = "Exact one-step" if model.transition else "Approximate one-step"
    return table, diagnostic_figure(table, dt, curves, step_label=step_label, unit=unit)


def _fit_ou(model, x, y):
    """Conditional AR(1) MLE with a one-dimensional profile for active bounds."""
    from scipy.optimize import minimize_scalar
    from models import _ou_factors

    # Subtract a reference first so a constant regressor centers to exactly zero.
    u, v = x-x[0], y-y[0]
    center = u.mean()
    u -= center
    v -= v.mean()
    if np.linalg.matrix_rank(np.column_stack((u, v))) < 2:
        raise ValueError("OU estimation needs varying starting levels and nonzero innovation variance.")
    slope = (u @ v) / (u @ u)
    if not 0 < slope < 1:
        raise ValueError(f"No interior OU estimate. The AR(1) slope {slope:g} must lie strictly between 0 and 1.")
    speed = -np.log(slope)/model.dt
    change = y-x
    drift = change.mean()
    bounds = model.bounds or {}

    def profile(kappa):
        # At fixed speed the conditional mean is x + fraction*(mu-x).
        fraction, factor = _ou_factors(kappa, model.dt)
        mean = x[0] + (center + drift/fraction)
        mu = np.clip(mean, *bounds.get("mu", (None, None)))
        mse = np.mean((change - fraction*(mu-x))**2)
        scale = np.sqrt(mse/factor)
        sigma = np.clip(scale, *bounds.get("sigma", (None, None)))
        variance = sigma**2 * factor
        loss = np.log(variance) + mse/variance
        return loss, dict(kappa=kappa, mu=mu, sigma=sigma), mu != mean or sigma != scale

    loss, params, constrained = profile(speed)
    low, high = bounds.get("kappa", (None, None))
    if constrained or (low is not None and speed < low) or (high is not None and speed > high):
        # Beyond this speed the one-step slope is indistinguishable from zero.
        limit = -np.log(np.finfo(float).eps)/model.dt
        lo, hi = low or np.finfo(float).eps/model.dt, min(high or limit, limit)
        if not 0 < lo < hi:
            raise ValueError("The speed bounds leave no numerically identifiable OU slope.")
        opt = minimize_scalar(lambda k: profile(k)[0], bounds=(lo, hi), method="bounded",
                              options={"xatol": np.finfo(float).eps/model.dt})
        loss, params, _ = min(map(profile, (lo, opt.x, hi)), key=lambda row: row[0])
        if not opt.success or params["kappa"] == limit or loss > profile(model.params["kappa"])[0] + 1e-12:
            raise ValueError("Constrained OU likelihood is unreliable. Check the bounds and time step.")
    if not np.isfinite(loss):
        raise ValueError("The OU likelihood is nonfinite. Check the data scale and time step.")
    return replace(model, params=params)


def fit(s, model):
    """Maximize the conditional likelihood on consecutive observations only."""
    from models import ou

    check_grid(s)
    values = s.to_numpy(dtype=float)
    x, y = values[:-1], values[1:]
    names = list(model.params)
    model.coefficients(values)
    if not names or len(x) < len(names):
        raise ValueError("Provide initial parameters and at least one transition per parameter.")
    if values.min() == values.max():
        raise ValueError("A constant series cannot identify a diffusion.")
    if model.transition is ou:
        return _fit_ou(model, x, y)
    grid = np.r_[values[-1], np.linspace(values.min(), values.max(), 401)]
    model.coefficients(grid)
    initial = np.asarray(list(model.params.values()), dtype=float)
    # Optimize in comparable units, particularly for high powers of a spread in bp.
    scales = np.where(initial != 0, np.abs(initial), 1.)
    for i, name in enumerate(names):
        if model.forms[0] in ("Quadratic", "Cubic") and name in ("a0", "a1", "a2", "a3"):
            scales[i] = max(scales[i] if initial[i] else 0., np.std(np.diff(values)) /
                            (model.dt * max(abs(values).max(), 1.)**int(name[1])), 1e-14)
        if name in ("mu", "m"):
            scales[i] = max(scales[i], values.std())
    limits = [(model.bounds or {}).get(name, (None, None)) for name in names]
    bounds = [(None if low is None else low/scale, None if high is None else high/scale)
              for (low, high), scale in zip(limits, scales)]

    def candidate(theta):
        params = theta*scales
        # A scaled endpoint can round one floating-point step outside its original bound.
        for i, (low, high) in enumerate(bounds):
            if theta[i] == low:
                params[i] = limits[i][0]
            elif theta[i] == high:
                params[i] = limits[i][1]
        return replace(model, params=dict(zip(names, params)))

    def objective(theta):
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                trial = candidate(theta)
                trial.coefficients(grid)
                loss = -np.sum(trial.conditional(x).logpdf(y))
        except (ArithmeticError, ValueError):
            return np.inf
        return loss if np.isfinite(loss) else np.inf

    start = initial/scales
    if not np.isfinite(objective(start)):
        raise ValueError("Invalid initial likelihood. Check the coefficients, bounds and time step.")
    result = minimize(objective, start, bounds=bounds, method="L-BFGS-B", jac="3-point",
                      options={"ftol": 1e-12, "maxls": 50})
    if not result.success or not np.isfinite(result.fun) or not np.isfinite(objective(result.x)):
        raise ValueError(f"Estimation failed. {result.message}. Review the initial values and bounds.")
    if not np.isfinite(result.jac).all():
        raise ValueError("The likelihood gradient is undefined. Check the domain and parameter bounds.")
    return candidate(result.x)


def simulate(model, start, steps, count=10000, seed=None, substeps=1):
    """Return paths at observation times, including time zero. Refine Euler steps with substeps."""
    if min(steps, count, substeps) < 1:
        raise ValueError("Path count and step counts must be positive.")
    if model.forms == ("Linear", "Square root"):
        p = model.params
        if 2*p["kappa"]*p["mu"] < p["sigma"]**2:
            raise ValueError("CIR can reach zero. This simulation requires a strictly positive path.")
    rng = np.random.default_rng(seed)
    paths = np.empty((count, steps+1))
    paths[:, 0] = start
    x = paths[:, 0]
    f, g = model.coefficients(x)
    h = model.dt/substeps
    for t in range(steps):
        if model.transition is not None:
            x = model.transition(x, model.dt, model.params).rvs(size=count, random_state=rng)
            model.coefficients(x)
        else:
            for _ in range(substeps):
                with np.errstate(over="raise", invalid="raise"):
                    x = x + f*h + g*np.sqrt(h)*rng.standard_normal(count)
                f, g = model.coefficients(x)
        paths[:, t+1] = x
    return paths


def refinement(model, start, steps, count, seed, substeps):
    """Compare independent Euler samples at all monitored dates before using the finer grid."""
    if count < 2:
        raise ValueError("Step refinement needs at least two paths.")
    seeds = np.random.SeedSequence(seed).spawn(2)

    def moments(n, rng):
        change = simulate(model, start, steps, count, rng, n)[:, 1:] - start
        with np.errstate(over="raise", invalid="raise"):
            values = np.stack((change, change**2))
            return values.mean(axis=1), values.var(axis=1, ddof=1)/count

    coarse, vc = moments(substeps, seeds[0])
    fine, vf = moments(2*substeps, seeds[1])
    se = np.sqrt(vc+vf)
    # Approximate simultaneous 99% Monte Carlo bands for both moments at every date.
    limit = norm.isf(.01/(4*steps))
    gap = abs(fine-coarse)
    if not np.isfinite([gap, se]).all():
        raise ValueError("Nonfinite moments during step refinement. Check the specification and step size.")
    failed = gap > limit*se
    if failed.any():
        i, t = np.argwhere(failed)[0]
        moment = "mean change" if i == 0 else "mean squared change"
        raise ValueError(f"At observation {t+1}, step refinement shifted the {moment} by {gap[i,t]:.4g} "
                         f"(Monte Carlo SE {se[i,t]:.4g}). Results withheld. Increase Euler substeps "
                         "or reconsider the equation.")
    return pd.DataFrame({"Moment at deadline": ["Change", "Squared change"],
                         "Coarse": coarse[:, -1], "Fine": fine[:, -1], "SE of difference": se[:, -1]})


# At least one expected draw per 2.5% tail of the reported interval.
MIN_BOOTSTRAP = 40


def bootstrap(s, model, count=200, seed=None, substeps=1):
    """Refit the same specification on paths with the calibration sample's length and clock."""
    check_grid(s)
    estimates = []
    for path in simulate(model, s.iloc[0], len(s)-1, count, seed, substeps):
        try:
            estimates.append(fit(pd.Series(path), model).params)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            continue
    summary = pd.DataFrame({"fit": pd.Series(model.params)})
    if len(estimates) >= MIN_BOOTSTRAP:
        draws = pd.DataFrame(estimates)
        summary = summary.assign(bias=draws.mean()-summary["fit"], se=draws.std(),
                                 p025=draws.quantile(.025), p975=draws.quantile(.975))
    return summary, count-len(estimates)


def conditional_outcomes(model, start, horizons, *, count=10000, seed=None, substeps=1):
    """Yield the exact law or samples from common paths at each observation horizon."""
    model.coefficients(start)
    steps = np.asarray(horizons)
    if steps.ndim != 1 or not steps.size or steps.dtype.kind not in "iu" or (steps < 1).any():
        raise ValueError("Use positive integer observation horizons.")
    paths = None
    if model.transition is None:
        if count < 2:
            raise ValueError("At least two paths are required to estimate conditional risk.")
        paths = simulate(model, start, steps.max(), count, seed, substeps)
    for step in steps:
        h = step * model.dt
        if paths is None:
            yield h, model.transition(start, h, model.params), None
        else:
            yield h, None, paths[:, step]


def stationary_law(model):
    """Analytic invariant densities for supported mean-reverting diffusions."""
    from models import cir, ou

    p = model.params
    if model.transition is ou:
        return norm(p["mu"], p["sigma"]/np.sqrt(2*p["kappa"]))
    if model.transition is cir:
        scale = p["sigma"]**2/(2*p["kappa"])
        return gamma(p["mu"]/scale, scale=scale)
    if model.forms == ("Linear", "Proportional") and p["mu"] > 0:
        ratio = 2*p["kappa"]/p["sigma"]**2
        return invgamma(1+ratio, scale=ratio*p["mu"])


def forecasts(model, start, horizons, *, ax=None, count=10000, seed=None, substeps=1):
    """Forecast moments and conditional intervals at the fitted parameter values."""
    def density(axis, law, label, style="-"):
        grid = np.linspace(*law.ppf([.001, .999]), 300)
        axis.plot(grid, law.pdf(grid), style, label=label)

    rows = []
    for h, law, values in conditional_outcomes(model, start, horizons, count=count, seed=seed, substeps=substeps):
        if law is not None:
            mean, sd = law.mean(), law.std()
            low, high = law.ppf([.025, .975])
            if ax is not None:
                density(ax, law, f"t = {h:g}")
        else:
            mean, sd = values.mean(), values.std(ddof=1)
            low, high = np.quantile(values, [.025, .975])
            if ax is not None:
                ax.hist(values, bins="auto", density=True, histtype="step", label=f"t = {h:g}")
        if not np.isfinite([mean, sd, low, high]).all() or sd <= 0:
            raise ValueError("The forecast distribution is numerically invalid. Review the horizon and parameters.")
        rows.append(dict(time=h, mean=mean, sd=sd, p025=low, p975=high))
    if ax is not None:
        reference = stationary_law(model)
        if reference is not None:
            density(ax, reference, "Stationary", "--")
        ax.axvline(start, color="grey", label=f"Current {start:g}")
        ax.set(xlabel="Level", ylabel="Probability density")
        ax.legend()
    return pd.DataFrame(rows).set_index("time")


def passage(paths, level, dt=1.):
    """First monitored crossing time per path. Infinity denotes censoring at the deadline."""
    start = paths[0, 0]
    if not np.all(paths[:, 0] == start) or not np.isfinite([level, dt]).all() or dt <= 0:
        raise ValueError("A common start, finite barrier and positive time step are required.")
    hit = paths >= level if level >= start else paths <= level
    return np.where(hit.any(axis=1), hit.argmax(axis=1)*dt, np.inf)


def passage_table(paths, level, dt=1.):
    """Keep censored paths in each probability denominator. Average only observed hits."""
    times = passage(paths, level, dt)
    observations = np.arange(1, paths.shape[1])
    deadlines = observations * dt
    hits = np.sort(times[np.isfinite(times)])
    counts = np.searchsorted(hits, deadlines, side="right")
    total = np.r_[0., hits.cumsum()][counts]
    means = np.divide(total, counts, out=np.full(len(counts), np.nan), where=counts > 0)
    return pd.DataFrame(dict(observations=observations, time=deadlines, barrier=level,
                             p_hit=counts/len(times), censored=len(times)-counts, mean_time_given_hit=means))
