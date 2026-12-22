"""Conditional returns in spread units. Cost is per unit traded, carry per long unit of time."""

import numpy as np
import pandas as pd

from mean_reversion import conditional_outcomes, simulate


def horizon_risk(model, start, horizons, quantity, *, cost=0., carry=0., **simulation):
    """Signed exposure, immediate entry and liquidation at each observation horizon."""
    if not np.isfinite([quantity, cost, carry]).all() or quantity == 0 or cost < 0:
        raise ValueError("Use finite inputs, a nonzero signed quantity and a nonnegative cost per side.")
    rows = []
    for h, law, values in conditional_outcomes(model, start, horizons, **simulation):
        offset = quantity*carry*h - 2*abs(quantity)*cost
        if law is not None:
            mean = quantity*(law.mean()-start) + offset
            sd = abs(quantity)*law.std()
            breakeven = start - offset/quantity
            loss = law.cdf(breakeven) if quantity > 0 else law.sf(breakeven)
        else:
            net = quantity*(values-start) + offset
            mean, sd, loss = net.mean(), net.std(ddof=1), (net < 0).mean()
        if not np.isfinite([mean, sd, loss]).all() or sd <= 0:
            raise ValueError("Invalid conditional risk. Check the horizon, model and exposure.")
        rows.append(dict(time=h, net=mean, sd=sd, p_loss=loss, sharpe=mean/sd))
    return pd.DataFrame(rows).set_index("time")


def execute_paths(paths, equilibrium, *, entry=0., fraction=.5, stop=None, scale=None,
                  quantity=1., cost=0., carry=0., dt=1., delay=1):
    """One convergence trade per path. Distances are in spread units, delay in observations.

    Enter when the distance reaches entry. Stop on an adverse move from the fill.
    If scale is set, hold half size inside that distance from equilibrium and full
    size outside. Close all remaining positions at the last observation.
    """
    if not np.isfinite([equilibrium, entry, fraction, quantity, cost, carry, dt]).all():
        raise ValueError("Execution settings must be finite.")
    if not (0 < fraction <= 1 and entry >= 0 and quantity > 0 and cost >= 0 and dt > 0):
        raise ValueError("Invalid execution parameters.")
    if any(v is not None and not 0 < v < np.inf for v in (stop, scale)):
        raise ValueError("Stop and scaling distances must be finite and positive.")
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
        rows[name] = dict(net=mean, sd=sd, sharpe=mean/sd if sd > 0 else np.nan,
                          p_loss=(pnl < 0).mean(), turnover=trades.turnover.mean(),
                          holding_given_entry=trades.loc[entered, "holding"].mean(),
                          p_target=(trades.reason == "target").mean(),
                          p_stop=(trades.reason == "stop").mean(),
                          p_time=(trades.reason == "time").mean(), p_no_entry=(~entered).mean())
    return pd.DataFrame.from_dict(rows, orient="index").sort_values("sharpe", ascending=False)
