"""Conditional returns in spread units. Cost is per unit traded, carry per long unit of time."""

import numpy as np
import pandas as pd

from mean_reversion import forecasts, simulate


def _sharpe(mean, sd):
    return np.divide(mean, sd, out=np.full_like(mean, np.nan, dtype=float), where=sd > 0)


def horizon_risk(model, start, horizons, quantity, *, cost=0., carry=0., **simulation):
    """Signed quantity, immediate entry and liquidation at each observation horizon."""
    if cost < 0:
        raise ValueError("Cost cannot be negative.")
    forecast = forecasts(model, start, horizons, **simulation)
    change = forecast["mean"] - start + carry*forecast.index
    net = quantity*change - 2*abs(quantity)*cost
    sd = abs(quantity)*forecast.sd
    return pd.DataFrame({"net": net, "sd": sd, "sharpe": _sharpe(net, sd)})


def execute_paths(paths, equilibrium, *, entry=0., fraction=.5, stop=None, scale=None,
                  quantity=1., cost=0., carry=0., dt=1., delay=1):
    """One convergence trade per path. Distances are in spread units, delay in observations.

    Enter when the distance reaches entry. Stop on an adverse move from the fill.
    If scale is set, hold half size inside that distance from equilibrium and full
    size outside. Close all remaining positions at the last observation.
    """
    if not (0 < fraction <= 1 and entry >= 0 and quantity > 0 and cost >= 0 and dt > 0):
        raise ValueError("Invalid execution parameters.")
    if (stop is not None and stop <= 0) or (scale is not None and scale <= 0):
        raise ValueError("Stop and scaling distances must be positive.")
    n, length = paths.shape
    last = length-1
    if not isinstance(delay, int) or not 0 <= delay < last:
        raise ValueError("Execution delay must leave time for a trade.")

    # Identify the first actionable signal. Exit and resizing decisions use the same delay.
    gap = equilibrium - paths[:, :last-delay]
    signal = (abs(gap) >= entry) & (gap != 0)
    first = signal.argmax(axis=1)
    entered = signal.any(axis=1)
    fill = np.where(entered, first+delay, -1)
    side = np.sign(gap[np.arange(n), first])
    initial = paths[np.arange(n), fill.clip(min=0)]
    target = initial + fraction*(equilibrium-initial)
    position = np.zeros(n)
    pnl = np.zeros(n)
    turnover = np.zeros(n)
    holding = np.zeros(n, dtype=int)
    reason = np.where(entered, "time", "no_entry")

    for t in range(length):
        if t:
            pnl += position*(paths[:, t]-paths[:, t-1]+carry*dt)
            holding += position != 0
        if t < delay:
            continue
        observed = paths[:, t-delay]
        active = entered & (t >= fill) & (reason == "time")
        can_exit = active & (t-delay >= fill)
        reason[can_exit & (side*(observed-target) >= 0)] = "target"
        if stop is not None:
            reason[can_exit & (side*(observed-initial) <= -stop)] = "stop"
        size = quantity
        if scale is not None:
            size = quantity*np.where(abs(equilibrium-observed) >= scale, 1., .5)
        desired = np.where(active & (reason == "time") & (t < last), side*size, 0.)
        change = abs(desired-position)
        pnl -= cost*change
        turnover += change
        position = desired

    return pd.DataFrame(dict(net=pnl, turnover=turnover, holding=holding*dt, reason=reason))


def compare_rules(model, start, equilibrium, steps, rules, *, cost=0., carry=0.,
                  delay=1, count=10000, seed=None, substeps=1):
    """Compare analyst-supplied rule dictionaries on common paths by conditional Sharpe."""
    paths = simulate(model, start, steps, count, seed, substeps)
    rows = {}
    for name, rule in rules.items():
        trades = execute_paths(paths, equilibrium, cost=cost, carry=carry, dt=model.dt,
                               delay=delay, **rule)
        pnl = trades.net
        entered = trades.reason != "no_entry"
        mean, sd = pnl.mean(), pnl.std(ddof=1)
        rows[name] = dict(net=mean, sd=sd, sharpe=float(_sharpe(mean, sd)),
                          p_loss=(pnl < 0).mean(), turnover=trades.turnover.mean(),
                          holding_given_entry=trades.loc[entered, "holding"].mean(),
                          p_target=(trades.reason == "target").mean(),
                          p_stop=(trades.reason == "stop").mean(),
                          p_time=(trades.reason == "time").mean(), p_no_entry=(~entered).mean())
    return pd.DataFrame.from_dict(rows, orient="index").sort_values("sharpe", ascending=False)
