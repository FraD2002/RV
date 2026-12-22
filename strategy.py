"""One spread unit. Carry is per long unit per observation and cost is per side."""

import numpy as np
import pandas as pd
from scipy.special import ndtr

from models import EMPIRICAL, OU, moments


def _start(paths, direction, cost, carry):
    if direction not in (-1, 1, None) or not np.isfinite([cost, carry]).all() or cost < 0:
        raise ValueError("Choose long or short, a finite carry and a nonnegative cost per side.")
    if (paths.ndim != 2 or len(paths) < 2 or not paths.shape[1]
            or not np.isfinite(paths[0, 0]) or not np.all(paths[:, 0] == paths[0, 0])):
        raise ValueError("Supply at least two paths from the same starting level.")
    return paths[0, 0]


def _probability(row, label, events):
    p = events.mean()
    row[f"P({label})"] = p
    row[f"{label.capitalize()} SE"] = np.sqrt(p*(1-p)/len(events))


def _sample(values):
    if not np.isfinite(values).all():
        raise ValueError("A simulated outcome is nonfinite. Review the model and horizon.")
    return values.mean(), values.std(ddof=1) if np.ptp(values) else 0.


def horizon_risk(model, paths, horizons, direction=None, annual=None, cost=0., carry=0.):
    """Use exact OU probabilities or the common paths, independent of plot smoothing."""
    start = _start(paths, direction, cost, carry)
    if annual is not None and not 0 < annual < np.inf:
        raise ValueError("Observations per year must be finite and positive.")
    rows = {}
    checked = 0
    outside = np.zeros(len(paths), dtype=bool)
    for label, n in sorted(horizons.items(), key=lambda item: item[1]):
        if not isinstance(n, (int, np.integer)) or not 0 < n < paths.shape[1]:
            raise ValueError("Choose a positive whole number of steps within the simulated horizon.")
        values = paths[:, n]
        if model.kind == OU:
            mean, variance = moments(model, start, n)
            mean = float(mean)
            sd = np.sqrt(variance)
            row = {"Steps": n, "Mean": mean, "SD": sd, "P(above)": ndtr((mean-start)/sd)}
        else:
            mean, sd = _sample(values)
            row = dict(Steps=n, Mean=mean, SD=sd)
            _probability(row, "above", values > start)
        if direction is not None:
            net = direction*(mean-start+carry*n) - 2*cost
            row["Net change"] = net
            if model.kind == OU:
                row["P(loss)"] = ndtr(-net/sd)
            else:
                _probability(row, "loss", direction*(values-start+carry*n) < 2*cost)
            row["Sharpe"] = net/sd if sd else np.nan
            if annual is not None:
                row["Annualized"] = row["Sharpe"] * np.sqrt(annual/n)
        if model.kind == EMPIRICAL:
            if n >= checked:
                block = paths[:, checked:n+1]
                outside |= (block.min(axis=1) < model.edges[0]) | (block.max(axis=1) > model.edges[-1])
                checked = n+1
            _probability(row, "left range", outside)
        rows[label] = row
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("Horizon")


def execution(paths, direction, hits, cost=0., carry=0.):
    """Enter now. Exit at the first observed crossing or on the last supplied date."""
    if direction is None:
        raise ValueError("Choose long or short to compare execution rules.")
    start = _start(paths, direction, cost, carry)
    rows = {}
    for label, first in hits.items():
        steps = np.minimum(first, paths.shape[1]-1)
        if steps.shape != (len(paths),) or (steps < 0).any() or not np.all(steps == np.floor(steps)):
            raise ValueError("Supply a first hit step or positive infinity for each path.")
        levels = paths[np.arange(len(paths)), steps.astype(int)]
        net = direction*(levels-start+carry*steps) - 2*cost
        mean, sd = _sample(net)
        row = {"Net change": mean, "SD": sd}
        _probability(row, "loss", net < 0)
        row["Mean / SD"] = mean/sd if sd else np.nan
        rows[label] = row
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("Exit")
