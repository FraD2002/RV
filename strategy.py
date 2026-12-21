import numpy as np
import pandas as pd
from statsmodels.stats.sandwich_covariance import cov_hac
from statsmodels.api import OLS

from scipy.stats import norm

from mean_reversion import (describe, fit, moments, partial_mean, quantile,
                            simulate, standardize, transition)


def horizon_risk(model, start, horizons, cost=.15, confidence=.95, quantity=1.):
    """Enter at the current level and exit at h, measured in spread units."""
    if cost < 0 or quantity <= 0 or not 0 < confidence < 1:
        raise ValueError("Invalid cost, quantity or confidence level.")
    side = np.sign(model["mu"] - start)
    units = quantity * side
    h = np.asarray(horizons)
    mean, variance = moments(start, h, **model)
    gross = units * (mean - start)
    fees = 2*cost*abs(units)
    net = gross - fees
    sd = abs(units)*np.sqrt(variance)
    # Reflect the latent deviation for shorts so the lower tail always represents losses.
    loc, scale = transition(start, h, **model)
    tail = 1-confidence
    conditional = partial_mean(side*loc, scale, model.get("width"), norm.ppf(tail))/tail
    es = fees - units*(model["mu"]-start) - abs(units)*conditional
    adverse = quantile(model, start, h, tail if side > 0 else confidence)
    var = fees - units*(adverse-start)
    threshold = standardize(model, start, np.where(h == 0, 1, h), start + side*2*cost)
    sr = np.divide(net, sd, out=np.full_like(net, np.nan), where=sd > 0)
    return pd.DataFrame(dict(units=units, gross=gross, net=net, sd=sd,
                             p_loss=np.where(sd > 0, norm.cdf(side*threshold), (net < 0).astype(float)),
                             sharpe_h=sr, VaR=var, ES=es), index=horizons)


def book_check():
    params = dict(mu=1.046, kappa=16.5, sigma=28.25)
    result = horizon_risk(params, 12.35, [7/365], cost=0.).iloc[0]
    return pd.Series({"P(S₇ > 12.35)": result.p_loss, "7-day gross short Sharpe ratio": result.sharpe_h})


def execute_paths(paths, model, *, entry=1.5, fraction=.5, stop="fixed",
                  half_lives=2, sizing="fixed", scale=False, wait=5, delay=1,
                  cost=.15, cap=1., budget=10., vol_target=1.5):
    """Signal at the close. Allow one pending order per path and charge each fill."""
    if not (0 < fraction <= 1 and entry > 0 and half_lives > 0 and delay >= 1
            and wait >= 0 and cost >= 0 and min(cap, budget, vol_target) > 0):
        raise ValueError("Invalid execution parameters.")
    if stop not in ("fixed", "dynamic", "none") or sizing not in ("fixed", "volatility"):
        raise ValueError("Unknown rule.")
    mu = model["mu"]
    params = describe(model, paths[0, 0])
    if not np.isfinite(params["half_life"]):
        raise ValueError("This rule requires a defined half-life at the starting level.")
    sd = params["stationary_sd"]
    limit = max(delay, round(half_lives*params["half_life"]))
    if paths.shape[1] <= wait + delay + limit:
        raise ValueError("Paths are too short for the waiting period, delay and deadline.")
    size = cap
    n = len(paths)
    side = np.zeros(n)
    fill = np.full(n, -1)
    # The signal sets direction. The fill price sets the target.
    for t in range(wait+1):
        gap = mu - paths[:, t]
        signal = (fill < 0) & (abs(gap) >= entry*sd)
        fill[signal] = t+delay
        side[signal] = np.sign(gap[signal])
    entered = fill >= 0
    if sizing == "volatility":
        signal_price = paths[np.arange(n), (fill-delay).clip(min=0)]
        size = np.minimum(cap, vol_target / np.sqrt(moments(signal_price, 1, **model)[1]))
    initial = paths[np.arange(n), fill.clip(min=0)]
    target = initial + fraction*(mu-initial)
    position = np.zeros(n)
    pnl = np.zeros(n)
    turnover = np.zeros(n)
    peak = np.zeros(n)
    worst = np.zeros(n)
    pending = fill.copy()
    order = side * size * (.5 if scale else 1.)
    reason = np.full(n, "no_entry", dtype="U10")
    holding = np.zeros(n, dtype=int)
    for t in range(1, wait+delay+limit+1):
        price = paths[:, t]
        pnl += position * (price - paths[:, t-1])
        due = pending == t
        change = np.where(due, abs(order-position), 0.)
        pnl -= cost*change
        turnover += change
        position[due] = order[due]
        pending[due] = -1
        peak = np.maximum(peak, abs(position))
        worst = np.minimum(worst, pnl - cost*abs(position))
        active = (position != 0) & (pending < 0)
        age = t-fill
        if stop == "dynamic":
            center, variance = moments(initial, age.clip(min=0), **model)
            breached = (age > 0) & (side*(price-center) <= -2*np.sqrt(variance))
        elif stop == "fixed":
            breached = side*(price-initial) <= -sd
        else:
            breached = np.zeros(n, dtype=bool)
        # Schedule liquidation at the deadline even for a late signal.
        exit_type = np.select([pnl - cost*abs(position) <= -budget, breached,
                               side*(price-target) >= 0, age+delay >= limit],
                              ["budget", "stop", "target", "time"], default="")
        closing = active & (exit_type != "")
        reason[closing] = exit_type[closing]
        holding[closing] = age[closing] + delay
        pending[closing] = t+delay
        order[closing] = 0.
        if scale:
            distance = side*(mu-price)/sd
            desired = side*size*np.where(distance >= 2.5, 1., .5)
            resize = active & ~closing & (desired != position) & (age+2*delay <= limit)
            pending[resize] = t+delay
            order[resize] = desired[resize]
    if np.any(position) or np.any(entered & (reason == "no_entry")):
        raise RuntimeError("Positions remain open at the deadline.")
    return pd.DataFrame(dict(net=pnl, turnover=turnover, peak=peak, breached=worst < -budget,
                             holding=holding, reason=reason, fill=fill, target=np.where(entered, target, np.nan)))


def summarize_execution(trades, confidence=.95):
    if not 0 < confidence < 1:
        raise ValueError("Confidence level out of range.")
    pnl = trades.net
    sd = 0. if pnl.nunique() == 1 else pnl.std()
    losses = -pnl
    var = np.quantile(losses, confidence, method="inverted_cdf")
    # Integrate loss quantiles including the probability mass at VaR.
    es = var + (losses-var).clip(lower=0).mean()/(1-confidence)
    frequency = trades.reason.value_counts(normalize=True)
    entered = trades.fill >= 0
    stats = dict(net=pnl.mean(), sd=sd, p_loss=(pnl < 0).mean(),
                 sharpe=pnl.mean()/sd if sd > 0 else np.nan, VaR=var, ES=es,
                 entries=entered.sum(), loss_given_entry=(pnl[entered] < 0).mean(),
                 holding=trades.loc[entered, "holding"].mean(),
                 turnover=trades.turnover.mean(), peak=trades.peak.max(),
                 p_over_budget=trades.breached.mean())
    for name in ("target", "stop", "budget", "time", "no_entry"):
        stats["p_"+name] = frequency.get(name, 0.)
    return stats


def compare_rules(assessment, rules, *, scenario=None, count=20000, seed=7,
                  cost=.15, confidence=.95, wait=5, delay=1, cap=1., budget=10.):
    if assessment["decision"] != "Proceed":
        raise ValueError(assessment["reason"])
    model = assessment["model"]
    start = assessment["current"]
    half_life = describe(model, start)["half_life"]
    settings = pd.DataFrame.from_dict({
        name: dict({"entry": 1.5, "fraction": .5, "stop": "fixed", "half_lives": 2,
                    "sizing": "fixed", "scale": False}, **rule)
        for name, rule in rules.items()}, orient="index")
    if not np.isfinite(half_life):
        return settings.assign(skipped="Undefined half-life at the current level.")
    settings["limit"] = (settings.half_lives*half_life).round().astype(int).clip(lower=delay)
    steps = wait + delay + int(settings.limit.max())
    paths = simulate(scenario or model, start, steps, count, seed)
    rows = {}
    for name, rule in rules.items():
        trades = execute_paths(paths, model, wait=wait, delay=delay, cap=cap,
                              cost=cost, budget=budget, **rule)
        rows[name] = summarize_execution(trades, confidence)
    results = pd.DataFrame.from_dict(rows, orient="index")
    # Linear costs allow scaling down notional to match ex ante risk.
    positive_sd = results.sd.where(results.sd > 0)
    results["risk_scale"] = positive_sd.min()/positive_sd
    results["net_equal_sd"] = results.net*results.risk_scale
    results["ES_equal_sd"] = results.ES*results.risk_scale
    return settings.join(results)


# Historical backtest functions for the next phase.
def trade(prices, signal, mu, sd, target=0.5, stop=3, limit=20,
          scale=False, cost=0.15, delay=1, budget=10):
    """One unit earns one bp per bp of spread movement. Freeze signal-time bands."""
    if delay < 1 or cost < 0 or budget <= 0 or limit < 1:
        raise ValueError("Invalid execution assumptions")
    side = np.sign(mu-prices[signal])
    size = min(1., budget / (max(0., stop*sd-abs(prices[signal]-mu))+2*cost+1e-12))
    last = len(prices)-1
    fill = signal+delay
    position = side*size*(.5 if scale else 1.)
    orders = [(fill, position)]
    pnl = -cost*abs(position)
    for t in range(fill, last):
        if t > fill:
            pnl += position*(prices[t]-prices[t-1])
        distance = side*(mu-prices[t])/sd
        if distance <= target or distance >= stop or pnl <= -budget or t+delay >= fill+limit:
            orders.append((min(t+delay, last), 0.))
            break
        if scale and abs(position) < size and distance >= 2 and t+delay < last:
            # Account for the pending increase at its actual fill.
            if len(orders) == 1:
                orders.append((t+delay, side*size))
        if len(orders) == 2 and orders[1][0] == t:
            pnl -= cost*abs(orders[1][1]-position)
            position = orders[1][1]
    else:
        orders.append((last, 0.))
    return orders


def ledger(prices, orders, cost):
    # Positions persist between fills, including while exit orders are pending.
    position = np.full(len(prices), np.nan)
    position[0] = 0.
    for t, quantity in orders:
        position[t] = quantity
    position = pd.Series(position).ffill().to_numpy()
    turnover = np.abs(np.diff(position, prepend=0.))
    net = np.r_[0., position[:-1]*np.diff(prices)] - cost*turnover
    return pd.DataFrame(dict(position=position, turnover=turnover, net_bp=net))


def walk_forward(train, validation, entry=1.5, window=750, cost=.15, delay=1, **rules):
    prices = pd.concat([train, validation]).to_numpy()
    orders = []
    t = len(train)-1
    while t+delay < len(prices)-1:
        history = prices[max(0, t-window+1):t+1]
        model = describe(fit(history), prices[t])
        if entry <= abs(model["z"]) < rules.get("stop", 3):
            fills = trade(prices, t, model["mu"], model["stationary_sd"],
                          cost=cost, delay=delay, **rules)
            orders.extend(fills)
            t = fills[-1][0]
        else:
            t += 1
    result = ledger(prices, orders, cost).iloc[len(train):].copy()
    result.index = validation.index
    return result


def performance(result):
    pnl, exposure = result.net_bp, result.position.abs()
    equity = pnl.cumsum()
    trades = ((exposure > 0) & (exposure.shift(fill_value=0) == 0)).sum()
    se = np.sqrt(cov_hac(OLS(pnl, np.ones(len(pnl))).fit(), nlags=20)[0, 0])
    return dict(net_bp=pnl.sum(), max_drawdown_bp=(equity.cummax().clip(lower=0)-equity).max(),
                turnover=result.turnover.sum(), mean_exposure=exposure.mean(),
                peak_exposure=exposure.max(), trades=trades,
                mean_sessions=(exposure > 0).sum()/trades if trades else np.nan,
                hac_mean_t=pnl.mean()/se if se else np.nan)
