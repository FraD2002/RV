"""Chapter 2. Run diagnose(spread) first. Specify f and g only after inspecting the plots."""

from dataclasses import dataclass, replace
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from data import check_grid


@dataclass(frozen=True)
class SDE:
    """drift(x, params) and diffusion(x, params) accept arrays of starting levels.

    dt is the time per observation. If known, transition(x, h, params) returns
    the exact conditional law as a frozen SciPy distribution over elapsed time h.
    """
    drift: Callable
    diffusion: Callable
    params: dict
    dt: float = 1.
    transition: Callable | None = None
    bounds: dict | None = None

    def __post_init__(self):
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("Time per observation must be finite and positive.")

    def coefficients(self, x):
        f = np.broadcast_to(self.drift(x, self.params), np.shape(x))
        g = np.broadcast_to(self.diffusion(x, self.params), np.shape(x))
        if not np.isfinite(f).all() or not np.isfinite(g).all() or (g <= 0).any():
            raise ValueError("Drift and diffusion must be finite and diffusion must be positive.")
        return f, g


def buckets(s, bins=12, dt=1.):
    """Estimate instantaneous coefficients on a regular grid, grouped by the starting level."""
    check_grid(s)
    if not np.isfinite(dt) or dt <= 0 or len(s) < 2:
        raise ValueError("Provide at least one transition and a positive time step.")
    start = s.to_numpy(dtype=float)[:-1]
    edges = np.histogram_bin_edges(start, bins=bins)
    labels = pd.cut(start, edges, include_lowest=True)
    if labels.isna().any():
        raise ValueError("Bucket edges must cover every starting level.")
    changes = pd.Series(np.diff(s.to_numpy(dtype=float)))
    groups = changes.groupby(labels, observed=False)
    table = groups.agg(["size", "mean", "std", "sem"])
    table.index = pd.Index((edges[:-1]+edges[1:])/2, name="level")
    table["drift"] = table.pop("mean") / dt
    table["drift_se"] = table.pop("sem") / dt
    table["diffusion"] = table.pop("std") / np.sqrt(dt)
    # Approximate standard error of a sample SD under local normality.
    table["diffusion_se"] = table.diffusion / np.sqrt(2*(table["size"]-1).clip(lower=1))
    return table


def diagnose(s, bins=12, *, dt=None, model=None):
    """Return bucket estimates and a figure. Pass a fitted SDE to overlay its coefficients."""
    if model is not None:
        if dt is not None and dt != model.dt:
            raise ValueError("The diagnostic and model time steps must match.")
        dt = model.dt
    dt = 1. if dt is None else dt
    table = buckets(s, bins, dt)
    x = table.index.to_numpy()
    if model is not None:
        table["fitted_drift"], table["fitted_diffusion"] = model.coefficients(x)
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, layout="constrained")
    unit = s.attrs.get("unit", "spread units")
    for ax, key, scale in zip(axes, ["drift", "diffusion"], ["time", "√time"]):
        ax.errorbar(x, table[key], yerr=table[key+"_se"], fmt="o", label="Estimate ± 1 SE")
        if model is not None:
            ax.plot(x, table["fitted_"+key], label="Fitted coefficient")
        ax.set_ylabel(f"{key.title()} ({unit}/{scale})")
        ax.legend()
    axes[0].axhline(0, color="grey", lw=.8)
    axes[2].bar(x, table["size"], width=.85*np.min(np.diff(x)) if len(x) > 1 else 1.)
    axes[2].set(xlabel=f"Starting spread ({unit})", ylabel="Observations")
    fig.suptitle(f"Spread diagnostics · Δt = {dt:g} per observation")
    return table, fig


def fit(s, model):
    """Conditional MLE with an exact law, or local Gaussian PMLE for short time steps."""
    check_grid(s)
    values = s.to_numpy(dtype=float)
    x, y = values[:-1], values[1:]
    names = list(model.params)
    if not names or len(x) < len(names):
        raise ValueError("Provide initial parameters and at least one transition per parameter.")

    def objective(theta):
        trial = replace(model, params=dict(zip(names, theta)))
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                f, g = trial.coefficients(x)
                if trial.transition is None:
                    law = norm(x + f*trial.dt, g*np.sqrt(trial.dt))
                else:
                    law = trial.transition(x, trial.dt, trial.params)
                loss = -np.sum(law.logpdf(y))
        except (FloatingPointError, ValueError):
            return np.inf
        return loss if np.isfinite(loss) else np.inf

    initial = list(model.params.values())
    if not np.isfinite(objective(initial)):
        raise ValueError("Invalid coefficients or likelihood at the initial parameters.")
    bounds = [(model.bounds or {}).get(name, (None, None)) for name in names]
    result = minimize(objective, initial, bounds=bounds, jac="3-point")
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f"Estimation failed. {result.message}")
    return replace(model, params=dict(zip(names, result.x)))


def simulate(model, start, steps, count=10000, seed=None, substeps=1):
    """Return paths at observation times, including time zero. Refine Euler steps with substeps."""
    if min(steps, count, substeps) < 1:
        raise ValueError("Path count and step counts must be positive.")
    rng = np.random.default_rng(seed)
    paths = np.empty((count, steps+1))
    paths[:, 0] = start
    h = model.dt/substeps
    for t in range(steps):
        x = paths[:, t]
        if model.transition is not None:
            law = model.transition(x, model.dt, model.params)
            x = law.rvs(size=count, random_state=rng)
        else:
            for _ in range(substeps):
                f, g = model.coefficients(x)
                x = x + f*h + g*np.sqrt(h)*rng.standard_normal(count)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite simulated level. Check the specification and step size.")
        paths[:, t+1] = x
    return paths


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
        raise ValueError("All bootstrap refits failed.")
    draws = pd.DataFrame(estimates)
    base = pd.Series(model.params)
    summary = pd.DataFrame({"fit": base, "bias": draws.mean()-base, "se": draws.std(),
                            "p025": draws.quantile(.025), "p975": draws.quantile(.975)})
    return summary, count-len(draws)


def forecasts(model, start, horizons, *, ax=None, count=10000, seed=None, substeps=1):
    """Horizons count observations. Supply a Matplotlib axis to plot conditional densities."""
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


if __name__ == "__main__":
    import argparse
    from data import load_pair
    from spread import construct_spread

    parser = argparse.ArgumentParser(description="Screen a dated CSV and plot empirical spread diagnostics.")
    parser.add_argument("csv", help="CSV with date and two yield columns")
    parser.add_argument("x")
    parser.add_argument("y")
    parser.add_argument("--unit", choices=["bp", "percent", "decimal"], default="bp")
    parser.add_argument("--beta", type=float, default=1.)
    parser.add_argument("--estimate-beta", action="store_true")
    parser.add_argument("--bins", type=int, default=12)
    parser.add_argument("--dt", type=float, default=1., help="Time per observed session")
    parser.add_argument("--calendar", help="CSV with an ordered date column for expected sessions")
    args = parser.parse_args()
    calendar = pd.read_csv(args.calendar)["date"] if args.calendar else None
    pair, report = load_pair(args.csv, args.x, args.y, args.unit, calendar, return_report=True)
    for check, dates in report.items():
        if dates:
            print(check, *dates)
    result = construct_spread(pair, None if args.estimate_beta else args.beta)
    print(result["decision"], result["reason"])
    if result["decision"] == "Proceed":
        print(result["spread"].name)
        table, figure = diagnose(result["spread"], args.bins, dt=args.dt)
        print(table.to_string())
        plt.show()
