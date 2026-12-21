import numpy as np
import pandas as pd
from statsmodels.stats.sandwich_covariance import cov_hac
from statsmodels.api import OLS

from mean_reversion import describe, fit, simulate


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


def execution(model, entry=1.5, scenario=None, count=2000, seed=7, cost=.15, **rules):
    sd = model["sigma"]/np.sqrt(2*model["kappa"])
    start = model["mu"] + entry*sd
    steps = rules.get("limit", 20) + 2*rules.get("delay", 1)
    paths = simulate(scenario or model, start, steps, count, seed)
    profits = []
    for path in paths:
        orders = trade(path, 0, model["mu"], sd, cost=cost, **rules)
        previous = 0.
        profit = 0.
        for t, quantity in orders:
            profit -= (quantity-previous)*path[t] + cost*abs(quantity-previous)
            previous = quantity
        profits.append(profit)
    p = np.array(profits)
    return dict(mean_bp=p.mean(), sd_bp=p.std(ddof=1), loss_prob=(p < 0).mean(),
                conditional_sharpe=p.mean()/p.std(ddof=1), p05_bp=np.quantile(p, .05))
