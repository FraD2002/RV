"""Execution on common observation-date paths with fixed entry information."""

import math

import numpy as np

import models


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


def _rules(entry, reference, direction, target, stop, band):
    yield dict(rule="Hold", target=None, stop=None, moving=False, scaled=False, status="Feasible")
    targets = {}
    for i in (25, 50, 75, 100):
        value = reference if i == 100 else entry + (reference - entry) * (i / 100)
        if target is not None and math.isclose(value-entry, target-entry, rel_tol=1e-14):
            value = target
        targets.setdefault(value, f"{i}%")
    if target is not None:
        targets.setdefault(target, "Custom")
    stops = [("No stop", None, False)]
    if stop is not None and direction * (entry - stop) > 0:
        stops.append(("Fixed stop", stop, False))
    stops.append(("Moving band", None, True))

    # Stable sorting preserves this order for tied ratios.
    for scaled in (False, True):
        for label, barrier, moving in stops:
            for level, name in targets.items():
                if direction * (level - entry) <= 0:
                    continue
                overlap = moving and np.any(direction * (level - band) <= 0)
                sizing = "Scaled" if scaled else "One unit"
                yield dict(rule=f"{name} · {label} · {sizing}", target=level, stop=barrier, moving=moving,
                           scaled=scaled, status="Overlapping barriers" if overlap else "Feasible")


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
        pnl += weight * (direction * (level - paths[:, j-1]) + carry_step)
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
    status = "Feasible" if sd > 0 else "Undefined ratio"
    if breach is not None and breach > tolerance:
        status = "Drawdown limit exceeded"
    return dict(mean=mean, sd=sd, se=sd / np.sqrt(len(pnl)), ratio=mean / sd if sd > 0 else None,
                loss=(pnl < 0).mean(), median=np.median(sample["holding"]), drawdown=dd.mean(),
                breach=breach, status=status, target_first=(event == 1).mean(),
                stop_first=(event == -1).mean(), time_exit=(event == 0).mean(),
                turnover=sample["turnover"].mean(), peak=sample["peak"].mean())


def _paired_interval(pnl, seed):
    """Percentile interval for the difference in ratios, resampling whole paired paths."""
    rng = np.random.default_rng([seed, 5, 1])
    n = pnl.shape[1]
    batch = max(1, 200_000 // n)
    draws = []
    for i in range(0, 499, batch):
        sample = pnl[:, rng.integers(n, size=(min(499-i, batch), n))]
        sd = sample.std(axis=2, ddof=1)
        if np.any(np.ptp(sample, axis=2) == 0) or not np.isfinite(sd).all():
            return None, None
        baseline, chosen = sample.mean(axis=2) / sd
        draws.append(chosen - baseline)
    return np.quantile(np.concatenate(draws), [.025, .975])


def _confirm(feasible, samples, fit, limit, tolerance, seed):
    rule = feasible[0]["rule"]
    fresh = {name: _summary(sample, limit, tolerance) for name, sample in zip(("Hold", rule), samples)}
    check = fresh.get(rule)
    heavy = rule != "Hold" and fit.get("params", {}).get("nu", math.inf) <= 4
    low = high = diff = None
    if rule != "Hold" and check and check["ratio"] is not None and fresh["Hold"]["ratio"] is not None:
        diff = check["ratio"] - fresh["Hold"]["ratio"]
        if not heavy:
            low, high = _paired_interval(np.stack([s["pnl"] for s in samples]), seed)

    only_hold = rule == "Hold" and len(feasible) == 1
    status = "Hold was the only eligible rule." if only_hold else f"{rule} led the initial ranking."
    if check and check["status"] != "Feasible":
        status += f" {check['status']} on fresh paths."
    elif rule == "Hold":
        if check:
            status += " Hold passed the fresh risk check."
    elif diff is None:
        status += " Hold's ratio is undefined on fresh paths."
    elif low is None or high is None or low <= 0 <= high:
        status += " The fresh comparison with Hold is inconclusive."
    else:
        first, second = (rule, "Hold") if low > 0 else ("Hold", rule)
        status = f"The fresh comparison favours {first} over {second}."
    return dict(rule=rule, difference=diff, low=low, high=high, breach=check and check["breach"],
                fresh=fresh, heavy=heavy, status=status)


def compare(series, fit, steps, periods, direction, *, reference=None, target=None, stop=None,
            cap=2., carry=0., cost=0., limit=None, tolerance=.05, simulations=10_000, seed=42):
    """Rank the preset rules, then compare the leader and hold on fresh paired paths."""
    entry = np.asarray(series, dtype=float)[-1]
    if reference is None:
        reference = models.reference(fit)
    values = [entry, reference, cap, carry, cost, tolerance, periods, steps, simulations]
    if not np.isfinite(values + [v for v in (target, stop, limit) if v is not None]).all():
        raise ValueError("Execution settings must be finite.")
    if direction not in (-1, 1) or cap < 1 or cost < 0 or periods <= 0:
        raise ValueError("Choose a side, a size cap of at least one, nonnegative costs and a valid frequency.")
    if not 0 <= tolerance <= 1 or (limit is not None and limit < 0):
        raise ValueError("Use a nonnegative drawdown limit and a probability between zero and one.")
    if steps < 1 or steps != int(steps) or simulations < 2 or simulations != int(simulations):
        raise ValueError("Choose at least one whole observation and at least two paths.")
    steps, simulations = int(steps), int(simulations)
    mean, variance = _moments(series, fit, steps, simulations, seed)
    sd = np.sqrt(variance)
    band = mean - 2 * direction * sd
    if not np.isfinite(band).all():
        raise ValueError("The stop schedule is outside numerical precision.")

    def evaluate(rules, stream):
        paths = models.path_batches(series, fit, steps, simulations, seed, stream=stream)
        parts = [_account(batch[i:i+10_000], rules, band, direction, cap, carry / periods, cost)
                 for batch in paths for i in range(0, len(batch), 10_000)]
        if sum(part["pnl"].shape[1] for part in parts) != simulations:
            raise ValueError("Incomplete execution simulation.")
        return [{k: np.concatenate([part[k][i] for part in parts]) for k in parts[0]} for i in range(len(rules))]

    rows = list(_rules(entry, reference, direction, target, stop, band))
    eligible = [r for r in rows if r["status"] == "Feasible"]
    baseline = rows[0]
    for row, sample in zip(eligible, evaluate(eligible, 0)):
        row.update(_summary(sample, limit, tolerance))
    for row in rows:
        for key in baseline:
            row.setdefault(key, None)
    rows.sort(key=lambda r: (r["status"] != "Feasible", -(r["ratio"] or 0)))
    confirmation = None
    feasible = [row for row in rows if row["status"] == "Feasible"]
    if feasible:
        paired = feasible[0] is not baseline
        rules = [baseline, feasible[0]] if paired else [baseline]
        samples = evaluate(rules, 2) if paired or limit is not None else []
        confirmation = _confirm(feasible, samples, fit, limit, tolerance, seed)
    return dict(rows=rows, mean=mean, sd=sd, band=band, confirmation=confirmation)
