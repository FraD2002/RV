import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import probplot
from statsmodels.api import OLS, add_constant
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, coint, kpss, zivot_andrews

from data import check_grid


# A. Univariate analysis

def _chart_window(n, window):
    """Keep more than one rolling estimate when the requested window spans the sample."""
    if n < 3 or window < 2:
        raise ValueError("Rolling charts need at least three observations and a window of two or more.")
    return window if window < n else max(2, n // 2)


def _correlograms(axes, values, lags, label):
    lags = min(lags, (len(values)-1)//2)
    if lags < 1 or values.nunique() < 2:
        for ax in axes:
            ax.set_axis_off()
            ax.set_title(f"{label} needs more varying observations.")
        return
    title = f"{label} · {lags} lags"
    plot_acf(values, ax=axes[0], lags=lags, title="ACF · " + title)
    plot_pacf(values, ax=axes[1], lags=lags, method="ywm", title="PACF · " + title)


def analyze_series(s, window=126, lags=30):
    check_grid(s)
    window = _chart_window(len(s), window)
    change = s.diff().dropna()
    fig, axes = plt.subplots(3, 3, figsize=(13, 7), layout="constrained")
    fig.suptitle(f"{s.name} · {window}-session window")
    for row, values, label in zip(axes, [s, change], ["Level", "First difference"]):
        values.plot(ax=row[0], title=label + " (bp)", lw=.8)
        _correlograms(row[1:], values, lags, label)
    s.rolling(window).mean().plot(ax=axes[0, 0], label="Rolling mean", legend=True)
    s.rolling(window).std().plot(ax=axes[2, 0], title="Rolling standard deviation (bp)")
    axes[2, 1].hist(change, bins=40)
    axes[2, 1].set_title("Distribution of first differences")
    probplot(change, plot=axes[2, 2])
    axes[2, 2].set(title="First difference Q–Q plot", xlabel="Normal quantiles", ylabel="bp")
    return fig


def classify(adf_reject, kpss_reject, regression="c"):
    if adf_reject and not kpss_reject:
        return "I(0)" if regression == "c" else "Trend"
    if not adf_reject and kpss_reject:
        return "Unit root"
    return "Review"


def _test(name, sample, spec, stat, p, lags, n, critical, level):
    bound = ""
    if name == "KPSS":
        bound = {0.01: "<", 0.1: ">"}.get(p, "")
    if name == "Zivot-Andrews":
        bound = {0.001: "<", 0.999: ">"}.get(p, "")
    null = {"KPSS": "stationarity around the " + ("mean" if spec == "c" else "trend"),
            "ADF": "unit root",
            "Engle-Granger": "no cointegration", "Zivot-Andrews": "unit root"}
    return dict(test=name, sample=sample, H0=null[name], spec=spec, statistic=stat,
                p_value=p, bound=bound, reject=p < level or (bound == "<" and p == level),
                lags=lags, n=n, **critical)


def _unit_tests(s, sample, regression, level):
    adf = adfuller(s, regression=regression, autolag="AIC", result_object=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        kp = kpss(s, regression=regression, nlags="auto", result_object=False)
    rows = [_test("ADF", sample, regression, *adf[:5], level),
            _test("KPSS", sample, regression, kp[0], kp[1], kp[2], len(s), kp[3], level)]
    result = classify(rows[0]["reject"], rows[1]["reject"], regression)
    return rows, result


def _break_test(s, regression, level):
    stat, p, critical, lags, pos = zivot_andrews(s, regression=regression, autolag="AIC")
    row = _test("Zivot-Andrews", s.name, regression, stat, p, lags, len(s), critical, level)
    row["break_date"] = s.index[pos]
    return row


def stationarity_tests(s, regression="c", level=.05, check_break=False):
    if not .01 <= level <= .10:
        raise ValueError("The KPSS table covers significance levels from 1% to 10%.")
    rows = []
    order = "Review"
    try:
        check_grid(s)
        if s.nunique() < 2:
            raise ValueError("Stationarity tests require variation.")
        rows, status = _unit_tests(s, s.name, regression, level)
        if status == "Unit root":
            extra, diff = _unit_tests(s.diff().dropna(), f"Δ {s.name}", "c", level)
            rows.extend(extra)
            order = "I(1)" if diff == "I(0)" else "Review"
        else:
            order = status
        reason = {"I(0)": "Evidence supports level stationarity.",
                  "I(1)": "Levels suggest a unit root and first differences are stationary.",
                  "Trend": "Trend stationarity requires further review.",
                  "Review": "Conflicting or insufficient evidence. Check persistence and structural breaks."}[order]
        if check_break:
            rows.append(_break_test(s, regression, level))
            order, reason = "Review", "Investigate the possible break before estimating the weight."
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        order, reason = "Review", str(exc)
    return dict(order=order, reason=reason, tests=pd.DataFrame(rows))


# B. Pair analysis

def analyze_pair(pair, window=126, *, return_figure=False):
    check_grid(pair)
    x, y = pair.columns
    change = pair.diff().dropna()
    window = _chart_window(len(change), window)
    rolling = change[x].rolling(window).corr(change[y])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
    if rolling.notna().any():
        rolling.plot(ax=axes[0], title=f"Correlation of first differences · {window} sessions")
    else:
        axes[0].set_title(f"No variation in one leg's changes over {window} sessions")
        axes[0].set_axis_off()
    axes[1].scatter(change[y], change[x], alpha=.25, s=6)
    axes[1].set(xlabel=f"Δ {y} (bp)", ylabel=f"Δ {x} (bp)")
    correlations = pd.Series({"levels": pair[x].corr(pair[y]), "differences": change[x].corr(change[y])})
    return (correlations, fig) if return_figure else correlations


def curve(pair, beta=1.0):
    x, y = pair.columns
    spread = (pair[x] - beta * pair[y]).rename(f"{x} - {beta:g} * {y} (bp)")
    spread.attrs = pair.attrs.copy()
    spread.attrs.update(legs=(x, y), beta=beta)
    return spread


def _weight(pair, method):
    x, y = pair.columns
    if method == "minimum variance":
        changes = pair.diff().dropna()
        if changes[y].var() == 0:
            raise ValueError("Changes in Y have zero variance.")
        return None, changes[x].cov(changes[y]) / changes[y].var()
    intercept, beta = OLS(pair[x], add_constant(pair[y])).fit().params
    return intercept, beta


def validate_spread(pair, beta, method, level=.05, check_break=False):
    s = curve(pair, beta)
    rows = []
    decision = "Proceed"
    reason = "Evidence supports stationarity. Inspect the rolling and subperiod statistics for stability."
    if method != "Engle-Granger":
        rows, status = _unit_tests(s, s.name, "c", level)
        if status == "Unit root":
            decision, reason = "Reject", "The spread still shows evidence of a unit root."
        elif status != "I(0)":
            decision, reason = "Review", "ADF and KPSS results for the spread are inconclusive."
    stats = []
    for period in (pair, pair.iloc[:len(pair)//2], pair.iloc[len(pair)//2:]):
        sub = s.loc[period.index]
        weight = beta if method == "fixed" else _weight(period, method)[1]
        stats.append(dict(n=len(sub), mean=sub.mean(), sd=sub.std(), beta=weight))
    parts = pd.DataFrame(stats, index=["full sample", "first half", "second half"])
    if check_break:
        if method != "Engle-Granger":
            rows.append(_break_test(s, "c", level))
        decision, reason = "Review", "Investigate the suspected structural break."
    return dict(spread=s, tests=pd.DataFrame(rows), stability=parts,
                decision=decision, reason=reason)


def construct_spread(pair, beta=1., regression=("c", "c"), level=.05,
                     breaks=(), check_spread_break=False):
    """With beta=None, the integration orders determine the estimation method."""
    x, y = pair.columns
    diagnostics = {c: stationarity_tests(pair[c], spec, level, c in breaks)
                   for c, spec in zip([x, y], regression, strict=True)}
    orders = {c: d["order"] for c, d in diagnostics.items()}
    result = dict(orders=orders, diagnostics=diagnostics, method="fixed" if beta is not None else "pending",
                  beta=beta, alpha=None, cointegration="not applicable", spread=None,
                  tests=pd.DataFrame(), stability=None, decision="Review")
    if any(v not in ("I(0)", "I(1)") for v in orders.values()):
        return dict(result, reason="Review before proceeding with " + " ".join(
            f"{c} ({d['reason']})" for c, d in diagnostics.items() if d["order"] in ("Review", "Trend")))
    if orders[x] != orders[y]:
        return dict(result, decision="Reject", reason="Different integration orders leave a stochastic trend.")
    try:
        if beta is None:
            method = "Engle-Granger" if orders[x] == "I(1)" else "minimum variance"
            intercept, beta = _weight(pair, method)
            result.update(method=method, alpha=intercept, beta=beta)
        if not np.isfinite(beta) or beta == 0:
            return dict(result, decision="Reject", reason="The weight must retain exposure to both series.")
        s = curve(pair, beta)
        result["spread"] = s
        if s.nunique() < 2:
            return dict(result, reason="No measurable variation in the spread.")
        if result["method"] == "Engle-Granger":
            # Use ADF only for lag selection. Inference uses cointegration critical values.
            lags = adfuller(s - intercept, regression="n", autolag="AIC", result_object=False)[2]
            stat, p, cv = coint(pair[x], pair[y], trend="c", maxlag=lags, autolag=None)
            if not np.isfinite(stat) or not np.isfinite(p):
                return dict(result, reason="Degenerate cointegration test.")
            result["cointegration"] = _test("Engle-Granger", f"{x}, {y}", "c", stat, p, lags,
                                            len(pair), dict(zip(["1%", "5%", "10%"], cv)), level)
            if p >= level:
                return dict(result, decision="Reject", reason="Insufficient evidence of cointegration.")
        result.update(validate_spread(pair, beta, result["method"], level, check_spread_break))
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return dict(result, reason=str(exc))
    return result


def plot_spread(s, window=126, lags=30):
    window = _chart_window(len(s), window)
    fig, axes = plt.subplots(2, 2, figsize=(11, 5), layout="constrained")
    s.plot(ax=axes[0, 0], alpha=.6, title=s.name)
    s.rolling(window).mean().plot(ax=axes[0, 0], label=f"{window}-session mean", legend=True)
    s.rolling(window).std().plot(ax=axes[0, 1], title="Rolling standard deviation (bp)")
    _correlograms(axes[1], s, lags, "Spread")
    return fig
