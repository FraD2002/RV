"""Execution on common observation-date paths with fixed entry information."""

import numpy as np

import models


STOP_TYPES = ("No stop", "Fixed level", "Moving 2 SD band")
SIZE_RULES = ("One unit", "Capped scaling")


def _moments(series, fit, steps, simulations, seed):
    if fit.get("mean", "linear") == "linear" or steps == 1:
        return models.forecast_moments(series, fit, steps)

    # Pool independent pilot batches, keeping only the mean and sum of squared deviations.
    count = 0
    mean, ss = np.zeros(steps), np.zeros(steps)
    for paths in models.path_batches(series, fit, steps, simulations, seed, stream=1):
        future = paths[:, 1:]
        n = len(paths)
        delta = future.mean(axis=0) - mean
        ss += n * future.var(axis=0) + delta**2 * count * n / (count + n)
        mean += delta * n / (count + n)
        count += n
    if count != simulations:
        raise ValueError("Incomplete pilot simulation.")
    variance = ss / (count - 1)
    first, h = models.forecast_moments(series, fit, 1)
    mean[0], variance[0] = first[0], h[0]
    return mean, variance


def _account(paths, rules, band, direction, cap, carry_step, cost):
    """Update all rules (rows) on the same market paths (columns)."""
    target = np.array([r["target"] if r["target"] is not None else direction * np.inf for r in rules])[:, None]
    stop = np.array([r["stop"] if r["stop"] is not None else -direction * np.inf for r in rules])[:, None]
    moving = np.array([r["moving"] for r in rules])[:, None]
    scaled = np.array([r["scaled"] for r in rules])[:, None]
    distance = np.where(scaled, abs(target - paths[0, 0]), 1.)
    shape = (len(rules), len(paths))
    weight = np.ones(shape)
    peak_size, turnover = weight.copy(), weight.copy()
    pnl = np.full(shape, -cost, dtype=float)
    peak = np.zeros(shape)  # Zero mark immediately before paying the entry cost.
    drawdown = -pnl
    horizon = paths.shape[1] - 1
    holding = np.full(shape, horizon)
    event = np.zeros(shape, dtype=np.int8)  # +1 target, -1 stop, 0 time exit.

    for j in range(1, horizon + 1):
        level = paths[:, j]
        # Mark one-unit trades from entry so equal exits cannot acquire spurious risk from rounding.
        unit = direction * (level - paths[:, 0]) + j * carry_step - cost
        change = direction * (level - paths[:, j-1]) + carry_step
        pnl = np.where((weight > 0) & ~scaled, unit, pnl + weight * change)
        remaining = direction * (target - level)
        hit = remaining <= 0
        stopped = direction * (level - np.where(moving, band[j-1], stop)) <= 0
        exit_now = (weight > 0) & (hit | stopped)
        holding[exit_now] = j
        event[exit_now] = np.where(hit[exit_now], 1, -1)

        size = np.where(scaled, np.minimum(cap, remaining / distance), 1.)
        size[(weight == 0) | exit_now | (j == horizon)] = 0
        traded = abs(size - weight)
        turnover += traded
        pnl -= cost * traded
        weight = size
        np.maximum(peak_size, weight, out=peak_size)
        np.maximum(peak, pnl, out=peak)
        np.maximum(drawdown, peak - pnl, out=drawdown)

    if not np.isfinite(pnl).all() or not np.isfinite(drawdown).all():
        raise ValueError("A trading path exceeded numerical precision. No paths were discarded.")
    return dict(pnl=pnl, drawdown=drawdown, holding=holding, event=event, turnover=turnover, peak=peak_size)


def _summary(sample, limit, tolerance):
    pnl, dd, event = sample["pnl"], sample["drawdown"], sample["event"]
    mean, sd = pnl.mean(), pnl.std(ddof=1) if np.ptp(pnl) else 0.
    if not np.isfinite([mean, sd, dd.mean()]).all():
        raise ValueError("Execution statistics exceeded numerical precision.")
    breach = None if limit is None else (dd > limit).mean()
    status = "" if sd > 0 else "Undefined ratio"
    if breach is not None and breach > tolerance:
        status = "Drawdown limit exceeded"
    return dict(mean=mean, sd=sd, se=sd / np.sqrt(len(pnl)), ratio=mean / sd if sd > 0 else None,
                loss=(pnl < 0).mean(), median=np.median(sample["holding"]), drawdown=dd.mean(),
                breach=breach, status=status, target_first=(event == 1).mean(),
                stop_first=(event == -1).mean(), time_exit=(event == 0).mean(),
                turnover=sample["turnover"].mean(), peak=sample["peak"].mean())


def validate_plan(entry, steps, direction, *, target=None, stop_type, stop=None, size_rule, cap=None):
    """Check the analyst's instructions before drawing paths."""
    if direction not in (-1, 1):
        raise ValueError("Choose a direction.")
    if stop_type not in STOP_TYPES:
        raise ValueError("Choose a stop type.")
    if size_rule not in SIZE_RULES:
        raise ValueError("Choose a size rule.")
    if steps is None or not np.isfinite(steps) or steps < 1 or steps != int(steps):
        raise ValueError("Use a positive whole number of observations for the holding period.")
    if not all(np.isfinite(v) for v in (entry, target, stop, cap) if v is not None):
        raise ValueError("Levels and the size cap must be finite.")
    if target is not None and direction * (target - entry) <= 0:
        raise ValueError("The target must be above entry for a long position or below entry for a short position.")
    if stop_type == "Fixed level":
        if stop is None or direction * (stop - entry) >= 0:
            raise ValueError("Enter a fixed stop below entry for a long position or above entry for a short position.")
    elif stop is not None:
        raise ValueError("Choose Fixed level to use a stop level.")
    if size_rule == "Capped scaling":
        if target is None or cap is None or cap < 1:
            raise ValueError("Capped scaling requires a profit target and a size cap of at least one.")
    elif cap is not None:
        raise ValueError("Choose Capped scaling to use a size cap.")


def evaluate(series, fit, steps, periods, direction, *, target=None, stop_type, stop=None, size_rule, cap=None,
             carry=0., cost=0., limit=None, tolerance=.05, simulations=10_000, seed=42):
    """Evaluate the specified plan and a one-unit hold on the same observation paths."""
    entry = np.asarray(series, dtype=float)[-1]
    validate_plan(entry, steps, direction, target=target, stop_type=stop_type, stop=stop, size_rule=size_rule, cap=cap)
    if not np.isfinite([periods, carry, cost, tolerance, simulations]).all() or periods <= 0 or cost < 0:
        raise ValueError("Use finite settings, a positive frequency and nonnegative costs.")
    if not 0 <= tolerance <= 1 or (limit is not None and (not np.isfinite(limit) or limit < 0)):
        raise ValueError("Use a nonnegative drawdown limit and a probability between zero and one.")
    if simulations < 2 or simulations != int(simulations):
        raise ValueError("Choose at least two paths.")
    steps, simulations = int(steps), int(simulations)
    mean, variance = _moments(series, fit, steps, simulations, seed)
    sd = np.sqrt(variance)
    band = mean - 2 * direction * sd
    if not np.isfinite(band).all():
        raise ValueError("The stop schedule is outside numerical precision.")
    moving = stop_type == "Moving 2 SD band"
    if moving and target is not None and np.any(direction * (target - band) <= 0):
        raise ValueError("The moving stop reaches or crosses the target during the holding period.")

    rows = [dict(rule="Your plan", target=target, stop=stop, moving=moving, scaled=size_rule == "Capped scaling")]
    if target is not None or stop_type != "No stop":
        rows.append(dict(rule="Hold to horizon", target=None, stop=None, moving=False, scaled=False))
    paths = models.path_batches(series, fit, steps, simulations, seed)
    parts = [_account(batch[i:i+10_000], rows, band, direction, cap or 1., carry / periods, cost)
             for batch in paths for i in range(0, len(batch), 10_000)]
    if sum(part["pnl"].shape[1] for part in parts) != simulations:
        raise ValueError("Incomplete execution simulation.")
    for i, row in enumerate(rows):
        sample = {k: np.concatenate([part[k][i] for part in parts]) for k in parts[0]}
        row.update(_summary(sample, limit, tolerance))
    return dict(rows=rows, mean=mean, sd=sd, band=band)
