"""Chapter 2 empirical coefficients, forecast checks and monitored simulations."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import norm
from statsmodels.tsa.stattools import acf

from data import check_grid
from models import OU, EMPIRICAL, Model, advance, fit_parametric, interval, moments


MIN_CHANGES = 30
FIT_ERRORS = (ValueError, ArithmeticError, np.linalg.LinAlgError)


def buckets(s, bins=10, dt=1.):
    """Include both endpoints. A change belongs to its starting level, never its ending level."""
    check_grid(s)
    if not np.isfinite(dt) or dt <= 0 or len(s) < 2:
        raise ValueError("Provide at least one transition and a positive time step.")
    values = s.to_numpy(dtype=float)
    edges = np.histogram_bin_edges(values[:-1], bins=bins)
    labels = interval(edges, values[:-1])
    groups = pd.Series(np.diff(values)).groupby(labels)
    table = groups.agg(["size", "mean", "std", "sem"]).reindex(range(len(edges)-1))
    table["size"] = table["size"].fillna(0).astype(int)
    table["left"], table["right"] = edges[:-1], edges[1:]
    table.index = pd.Index((edges[:-1]+edges[1:])/2, name="midpoint")
    table["drift"] = table.pop("mean") / dt
    table["drift_se"] = table.pop("sem") / dt
    table["diffusion"] = table.pop("std") / np.sqrt(dt)
    # Approximate standard error of the sample SD under local normality.
    table["diffusion_se"] = table.diffusion / np.sqrt(2*(table["size"]-1).where(table["size"] > 1))
    return table


def edges_of(table):
    return np.r_[table.left.iloc[0], table.right]


def partition(s, bins, dt, table=None):
    """Try the displayed partition first. Use counts alone to decide whether to reduce it."""
    if table is not None and len(table) >= 3 and table["size"].min() >= MIN_CHANGES:
        return table
    start = s.to_numpy()[:-1]
    upper = bins if table is None else bins-1
    for n in range(min(upper, len(start)//MIN_CHANGES), 2, -1):
        edges = np.histogram_bin_edges(start, bins=n)
        if np.bincount(interval(edges, start), minlength=n).min() >= MIN_CHANGES:
            return buckets(s, edges, dt)
    raise ValueError("Simulation needs at least three intervals with 30 changes each. "
                     "These count defaults cannot guarantee precision.")


def fit(s, kind, dt=1., bins=10):
    """Estimate the chosen model on consecutive transitions."""
    check_grid(s)
    if kind == EMPIRICAL:
        return empirical_model(partition(s, bins, dt), s.iloc[-1], dt)
    return fit_parametric(s.to_numpy(dtype=float), kind, dt)


def empirical_model(table, current, dt):
    f, g = table.drift.to_numpy(), table.diffusion.to_numpy()
    if not np.isfinite([f, g]).all() or min(g) <= 0:
        raise ValueError("Each fitted interval needs a finite drift and a positive change SD.")
    edges = edges_of(table)
    warnings = []
    if not edges[0] <= current <= edges[-1]:
        warnings.append("The current level is outside the observed starting range.")
    if not f[0] > 0 > f[-1]:
        warnings.append("The outer drifts do not both point inward. Use finite horizons only.")
    return Model(EMPIRICAL, dt, {}, edges, f, g, tuple(warnings))


def mixture_moments(start, changes, variances, table):
    """Total variance includes dispersion of conditional means within each interval."""
    groups = pd.DataFrame(dict(change=changes, variance=variances)).groupby(interval(edges_of(table), start))
    mean = groups.change.mean()
    variance = groups.variance.mean() + groups.change.var(ddof=0)
    return mean.reindex(range(len(table))).to_numpy(), variance.reindex(range(len(table))).to_numpy()


def validation(s, model, table):
    x = s.to_numpy()[:-1]
    moments(model, s.iloc[-1])  # Also require a valid transition from today.
    mean, var = moments(model, x)
    change, variance = mixture_moments(x, mean-x, var, table)
    return table.assign(step_drift=change/model.dt, step_diffusion=np.sqrt(variance/model.dt))


def chronological(s, kind, dt, bins):
    """Freeze a separate estimate before the last 20% of transitions."""
    cut = 4*(len(s)-1)//5
    if len(s)-1-cut < 2:
        raise ValueError("Too few held-out changes to measure dispersion.")
    model = fit(s.iloc[:cut+1], kind, dt, bins)
    x, y = s.to_numpy()[cut:-1], s.to_numpy()[cut+1:]
    mean, variance = moments(model, x)
    low, high = s.iloc[:cut].min(), s.iloc[:cut].max()
    errors = pd.Series((y-mean)/np.sqrt(variance), index=s.index[cut+1:], name="Standardized error")
    if not np.isfinite(errors).all():
        raise ValueError("Undefined held-out errors.")
    return dict(training=cut, rmse=np.sqrt(np.mean((y-mean)**2)), baseline=np.sqrt(np.mean((y-x)**2)),
                errors=errors, outside=np.count_nonzero((x < low) | (x > high)))


def error_plot(errors):
    fig, axes = plt.subplot_mosaic([["time", "time"], ["raw", "squared"]], figsize=(6, 4), layout="constrained")
    axes["time"].plot(errors.index, errors, lw=1)
    axes["time"].set_ylabel("Standardized error")
    for ax, values, title in [(axes["raw"], errors, "Errors"), (axes["squared"], errors**2, "Squared errors")]:
        ax.set(title=title, xlabel="Lag (steps)", ylabel="Autocorrelation")
        ax.axhline(0, color="grey", lw=.8)
        if values.nunique() > 1:
            corr = acf(values, nlags=min(20, len(errors)-1))[1:]
            ax.bar(np.arange(1, len(corr)+1), corr)
        else:
            ax.set_title(f"{title} · unavailable")
    return fig


def diagnostic_figure(table, s, dt):
    """Figures 2.20 and 2.21 share a partition and show finite-step predictions."""
    unit = s.attrs["unit"]
    current = int(interval(edges_of(table), s.iloc[-1]))
    period = "step" if dt == 1 else "year"
    changes, start = np.diff(s), s.to_numpy()[:-1]
    below, above = changes[start < s.mean()], changes[start > s.mean()]

    def show(value):
        return f"{value:+.3g}" if np.isfinite(value) else "unavailable"

    caption = (f"Mean next change below the sample mean {show(below.mean() if below.size else np.nan)} "
               f"and above it {show(above.mean() if above.size else np.nan)} {unit}. "
               "Drift reversals can reflect sampling noise. The signs alone cannot establish stationarity.")
    sd = table.diffusion * np.sqrt(dt)
    comparison = (f"Change SD in the lowest and highest intervals {show(sd.iloc[0])} and {show(sd.iloc[-1])} "
                  f"{unit}. Average interior SD {show(sd.iloc[1:-1].mean())} {unit}.")
    if min(table['size'].iloc[[0, -1]]) < MIN_CHANGES:
        comparison += " A tail has fewer than 30 changes. Its estimate may be imprecise."
    for key, title, scale, note in [("drift", "2.20 · Mean next change", period, caption),
                                    ("diffusion", "2.21 · Volatility of changes", "√"+period, comparison)]:
        if key == "drift":
            fig, ax = plt.subplots(figsize=(6, 2.6), layout="constrained")
            ax.axhline(0, color="grey", lw=.8)
            ax.set_xlabel(f"Starting level ({unit})")
        else:
            fig, (ax, counts) = plt.subplots(2, 1, figsize=(6, 3.7), sharex=True,
                                             height_ratios=[3, 1], layout="constrained")
            bars = counts.bar(table.index, table["size"], width=.85*(table.right-table.left))
            bars[current].set_hatch("//")
            counts.set(xlabel=f"Starting level ({unit})", ylabel="Count")
        ax.axvspan(table.left.iloc[current], table.right.iloc[current], color="orange", alpha=.13)
        ax.errorbar(table.index, table[key], yerr=table[key+"_se"], fmt="o", ms=4, elinewidth=.8,
                    capsize=2, label="Observed ± 1 SE")
        if "step_"+key in table:
            ax.plot(table.index, table["step_"+key], lw=1.4, label="Fitted one-step")
        ax.set(ylabel=f"{key.title()} ({unit}/{scale})", xlim=(table.left.iloc[0], table.right.iloc[-1]))
        ax.legend(fontsize=8, ncol=2)
        yield title, fig, note


def sensitivity(s, table, dt):
    rows = []
    for n in (len(table)-1, len(table), len(table)+1):
        grouped = table if n == len(table) else buckets(s, n, dt)
        row = grouped.iloc[int(interval(edges_of(grouped), s.iloc[-1]))]
        rows.append({"Intervals": n, "Current count": int(row["size"]), "Mean next change": row.drift*dt})
    return pd.DataFrame(rows)


def simulate(model, start, steps, count=10000, seed=42, substeps=None):
    """Retain observation dates only. Exact and empirical transitions are indivisible."""
    discrete = model.kind in (OU, EMPIRICAL)
    if substeps is None:
        substeps = 1 if discrete else 4
    if min(steps, count, substeps) < 1 or (discrete and substeps != 1):
        raise ValueError("Use positive lengths and one transition per exact or empirical observation.")
    if count*(steps+1) > 25_000_000:
        raise ValueError("Shorten the horizon or reduce the path count to keep memory bounded.")
    rng = np.random.default_rng(seed)
    paths = np.empty((steps+1, count))
    paths[0] = start
    x = paths[0]
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for t in range(1, steps+1):
            for _ in range(substeps):
                x = advance(model, x, rng.standard_normal(count), model.dt/substeps)
            paths[t] = x
    if not np.isfinite(paths).all():
        raise ValueError("Nonfinite paths. Reconsider the specification and horizon.")
    return paths.T


def refinement(model, paths):
    """Compare two and four substeps at the monitored dates using independent paths."""
    coarse = simulate(model, paths[0, 0], paths.shape[1]-1, min(len(paths), 2000), 43, 2)
    fine = paths[:len(coarse)]
    for power in (1, 2):
        a, b = [(p[:, 1:]-p[:, :1])**power for p in (coarse, fine)]
        se = np.sqrt((a.var(axis=0, ddof=1)+b.var(axis=0, ddof=1))/len(a))
        # Simultaneous approximate 99% bands across both moments and all dates.
        if (abs(a.mean(axis=0)-b.mean(axis=0)) > norm.isf(.01/(4*len(se)))*se).any():
            return "Step refinement changed the first or second moment beyond Monte Carlo uncertainty. Use caution."
    return "Two and four substeps gave comparable first and second moments on the monitoring grid."


def bootstrap(s, model, count=100, seed=44):
    """Simulate full histories from the first quote. Keep empirical boundaries fixed and open outside."""
    rng = np.random.default_rng(seed)
    empirical = model.kind == EMPIRICAL

    def coefficients(f, g):
        return {f"{name} {i+1}": v for name, a in [("Drift", f), ("Volatility", g)] for i, v in enumerate(a)}

    original = coefficients(model.drift, model.diffusion) if empirical else model.params
    estimates = []
    batch = max(1, 2_000_000//len(s))
    for i in range(0, count, batch):
        for path in simulate(model, s.iloc[0], len(s)-1, min(count-i, batch), rng):
            try:
                if empirical:
                    table = buckets(pd.Series(path), model.edges, model.dt)
                    valid = (table["size"] >= MIN_CHANGES) & (table.diffusion > 0)
                    estimates.append(coefficients(table.drift.where(valid), table.diffusion.where(valid)))
                else:
                    estimates.append(fit_parametric(path, model.kind, model.dt).params)
            except FIT_ERRORS:
                continue
    draws = pd.DataFrame(estimates, columns=list(original), dtype=float)
    summary = pd.DataFrame({"Fit": pd.Series(original), "Valid": draws.count()})
    reliable = draws.loc[:, draws.count() >= 40]  # One expected draw in each 2.5% tail.
    summary["Bias"] = reliable.mean()-summary.Fit
    summary["SE"] = reliable.std()
    summary["2.5%"], summary["97.5%"] = reliable.quantile(.025), reliable.quantile(.975)
    return summary, count-len(draws.dropna(how="all"))


def stationary(model, s):
    """Check for agreement across starting levels and run lengths before pooling a reference."""
    if model.kind == OU:
        p = model.params
        return norm(p["mu"], p["sigma"]/np.sqrt(2*p["kappa"])), "Exact stationary law."
    if model.kind == EMPIRICAL and not model.drift[0] > 0 > model.drift[-1]:
        return None, "No stationary reference. The two outer intervals need inward drift."
    if model.params.get("q", 0) and model.params["q"] >= 2*model.params["kappa"]:
        return None, "Stationary variance is infinite. No stable dispersion comparison is available."
    n = 1024  # Independent of the chosen forecast horizons and deadline.
    # Independent batches estimate sampling uncertainty in location, spread and quantiles.
    start = np.repeat([s.min(), s.max()], 1500)
    paths = simulate(model, start, 2*n, len(start), 45)
    samples = paths[:, [n, 2*n]].T.reshape(4, 15, 100)
    stats = np.stack([samples.mean(2), samples.std(2), *np.quantile(samples, [.1, .5, .9], axis=2)])
    averages = stats.mean(2)
    se = stats.std(2, ddof=1)/np.sqrt(stats.shape[2])
    if (np.ptp(averages, axis=1) > 4*se.max(1)).any() or se.max() > .1*averages[1].mean():
        return None, f"No stable reference across starts and lengths of {n} and {2*n} steps."
    return paths[:, -1].copy(), (f"Simulated reference from both sample extremes. Means, SDs and 10th, 50th "
                                f"and 90th percentiles agreed within simulation uncertainty at {n} and {2*n} steps.")


def forecasts(model, paths, horizons, reference, unit):
    """Only density display uses smoothing. Risk and hits use the unaltered draws or law."""
    fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
    start = paths[0, 0]
    for label, n in list(horizons.items()) + ([("Stationary", None)] if reference is not None else []):
        if model.kind == OU:
            if n is None:
                law = reference
            else:
                mean, var = moments(model, start, n)
                law = norm(mean, np.sqrt(var))
            grid = np.linspace(*law.ppf([.0001, .9999]), 350)
            density = law.pdf(grid)
        else:
            values = reference if n is None else paths[:, n]
            counts, edges = np.histogram(values, bins=160, density=True)
            grid = (edges[:-1]+edges[1:])/2
            density = gaussian_filter1d(counts, 2)
            density /= np.trapezoid(density, grid)
        ax.plot(grid, density, ls="--" if n is None else "-", lw=1.5, label=label)
    ax.axvline(start, color="grey", label=f"Current {start:g}")
    ax.set(xlabel=f"Level ({unit})", ylabel="Probability density")
    ax.legend(fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1))
    return fig


def passage(paths, level):
    """First monitored crossing in observation steps, with infinity for right censoring."""
    start = paths[0, 0]
    if not np.all(paths[:, 0] == start) or not np.isfinite([level, start]).all():
        raise ValueError("A common finite start and a finite barrier are required.")
    hit = paths >= level if level >= start else paths <= level
    return np.where(hit.any(axis=1), hit.argmax(axis=1), np.inf)


def hit_distribution(times, deadline):
    observed = times[times <= deadline].astype(int)
    return np.bincount(observed, minlength=deadline+1)/len(times)


def passage_figure(times, deadline, label):
    mass = hit_distribution(times, deadline)
    fig, ax = plt.subplots(figsize=(6, 2.4), layout="constrained")
    ax.vlines(np.arange(len(mass)), 0, mass, lw=1.4)
    ax.set(xlabel="First observed crossing (steps)", ylabel="Probability per step", xlim=(-.5, deadline+.5))
    reached = (times <= deadline)
    p = reached.mean()
    timing = (f"Mode {mass.argmax()} steps · Mean among hits {times[reached].mean():.2f} steps."
              if p else "No observed crossings.")
    return fig, (f"{label} · {p:.2%} reached (SE {np.sqrt(p*(1-p)/len(times)):.2%}) · "
                 f"{1-p:.2%} unhit. {timing}")


def passage_table(hits, deadline, window):
    """Marginal crossing probabilities and a separate race between opposing barriers."""
    low, high = window
    if not 0 <= low < high <= deadline:
        raise ValueError("Choose a window within the monitoring period.")
    steps = sorted({n for n in (5, 10, 15, 20, 30, 40, 50, deadline) if n <= deadline})
    rows = {}
    for label, times in hits.items():
        cumulative = hit_distribution(times, deadline).cumsum()
        rows[label] = [*cumulative[steps], cumulative[high]-cumulative[low]]
    table = pd.DataFrame(rows, index=[*map(str, steps), f"({low}, {high}]"]).rename_axis("Steps")
    if "Stop" in hits and "Target" in hits:
        a, b = hits["Target"], hits["Stop"]
        table["Target first"] = [((a < b) & (a <= n)).mean() for n in steps] + [np.nan]
        table["Stop first"] = [((b < a) & (b <= n)).mean() for n in steps] + [np.nan]
        table["Neither"] = 1-table["Target first"]-table["Stop first"]
    return table
