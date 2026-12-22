"""Chapter 2. Inspect the empirical coefficients before choosing an equation."""

from dataclasses import dataclass, replace
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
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
    bad = ~np.isfinite(x)
    if domain == "positive":
        bad |= x <= 0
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
    bad = ~np.isfinite(values)
    if kind == "Diffusion":
        bad |= values <= 0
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
    groups = pd.Series(np.diff(values)).groupby(labels, observed=False)
    table = groups.agg(["size", "mean", "std", "sem"])
    table["start_mean"] = pd.Series(values[:-1]).groupby(labels, observed=False).mean()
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


def diagnostic_figure(table, dt, curves=(), roots=(), step_label=None, unit="bp"):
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
        ax.set_ylabel(f"{key.title()} ({unit}/{scale})")
        ax.legend(fontsize="small", ncol=2)
    axes[0].axhline(0, color="grey", lw=.8)
    for root in roots:
        axes[0].axvline(root, color="grey", ls=":", lw=1)
    axes[2].bar(table.index, table["size"], width=.85*(table.right-table.left))
    axes[2].set(xlabel=f"Starting spread ({unit}) · interval midpoint", ylabel="Observations",
                xlim=(table.left.iloc[0], table.right.iloc[-1]))
    fig.suptitle(f"Spread diagnostics · Δt = {dt:g} per observation")
    return fig


def diagnose(s, bins=12, *, dt=None, model=None):
    if model is not None:
        if dt is not None and dt != model.dt:
            raise ValueError("The diagnostic and model time steps must match.")
        dt = model.dt
    dt = 1. if dt is None else dt
    table = buckets(s, bins, dt)
    curves = []
    step_label = None
    if model is not None:
        table, _ = validation(s, model, table)
        table["fitted_drift"], table["fitted_diffusion"] = model.coefficients(table.index.to_numpy())
        grid = np.linspace(s.min(), s.max(), 401)
        curves.append(("Fitted", grid, *model.coefficients(grid)))
        step_label = "Exact one-step" if model.transition else "Approximate one-step"
    return table, diagnostic_figure(table, dt, curves, step_label=step_label, unit=s.attrs.get("unit", "bp"))


def fit(s, model):
    """Maximize the conditional likelihood on consecutive observations only."""
    check_grid(s)
    values = s.to_numpy(dtype=float)
    x, y = values[:-1], values[1:]
    names = list(model.params)
    model.coefficients(values)
    if not names or len(x) < len(names):
        raise ValueError("Provide initial parameters and at least one transition per parameter.")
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
    model.coefficients(start)
    rng = np.random.default_rng(seed)
    paths = np.empty((count, steps+1))
    paths[:, 0] = start
    h = model.dt/substeps
    for t in range(steps):
        x = paths[:, t]
        if model.transition is not None:
            law = model.transition(x, model.dt, model.params)
            x = law.rvs(size=count, random_state=rng)
            model.coefficients(x)
        else:
            f, g = model.coefficients(x)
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


def bootstrap(s, model, count=200, seed=None, substeps=1):
    """Refit the same specification on paths with the calibration sample's length and clock."""
    check_grid(s)
    estimates = []
    for path in simulate(model, s.iloc[0], len(s)-1, count, seed, substeps):
        try:
            estimates.append(fit(pd.Series(path), model).params)
        except ValueError:
            continue
    if not estimates:
        raise ValueError(f"All {count} bootstrap refits failed. Review the equation and starting values.")
    draws = pd.DataFrame(estimates)
    base = pd.Series(model.params)
    summary = pd.DataFrame({"fit": base, "bias": draws.mean()-base, "se": draws.std(),
                            "p025": draws.quantile(.025), "p975": draws.quantile(.975)})
    return summary, count-len(draws)


def forecasts(model, start, horizons, *, ax=None, count=10000, seed=None, substeps=1):
    """Horizons count observations. Supply a Matplotlib axis to plot conditional densities."""
    model.coefficients(start)
    steps = np.asarray(horizons)
    if steps.ndim != 1 or not steps.size or steps.dtype.kind not in "iu" or (steps < 1).any():
        raise ValueError("Use positive integer observation horizons.")
    if model.transition is None:
        paths = simulate(model, start, steps.max(), count, seed, substeps)
    rows = []
    for step in steps:
        h = step * model.dt
        if model.transition is not None:
            law = model.transition(start, h, model.params)
            mean, sd = law.mean(), law.std()
            low, high = law.ppf([.025, .975])
            if ax is not None:
                grid = np.linspace(*law.ppf([.001, .999]), 300)
                ax.plot(grid, law.pdf(grid), label=f"t = {h:g}")
        else:
            values = paths[:, step]
            mean, sd = values.mean(), values.std(ddof=1)
            low, high = np.quantile(values, [.025, .975])
            if ax is not None:
                ax.hist(values, bins="auto", density=True, histtype="step", label=f"t = {h:g}")
        if not np.isfinite([mean, sd, low, high]).all() or sd <= 0:
            raise ValueError("The forecast distribution is numerically invalid. Review the horizon and parameters.")
        rows.append(dict(time=h, mean=mean, sd=sd, p025=low, p975=high))
    if ax is not None:
        ax.set(xlabel="Spread", ylabel="Conditional density")
        ax.legend()
    return pd.DataFrame(rows).set_index("time")


def passage(paths, level, dt=1.):
    """First monitored crossing time per path. Infinity denotes censoring at the deadline."""
    start = paths[0, 0]
    if not np.all(paths[:, 0] == start) or not np.isfinite([level, dt]).all() or dt <= 0:
        raise ValueError("A common start, finite barrier and positive time step are required.")
    hit = paths >= level if level >= start else paths <= level
    return np.where(hit.any(axis=1), hit.argmax(axis=1)*dt, np.inf)
