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

def analyze_series(s, window=126, lags=30):
    check_grid(s)
    change = s.diff().dropna()
    fig, axes = plt.subplots(3, 3, figsize=(13, 7), layout="constrained")
    fig.suptitle(f"{s.name} · {window}-session window · {lags} lags")
    for row, values, label in zip(axes, [s, change], ["Level", "First difference"]):
        values.plot(ax=row[0], title=label + " (bp)", lw=.8)
        plot_acf(values, ax=row[1], lags=lags, title="ACF · " + label)
        plot_pacf(values, ax=row[2], lags=lags, method="ywm", title="PACF · " + label)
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
            _test("KPSS", sample, regression, *kp[:3], len(s), kp[3], level)]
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
        if len(s) < 60 or s.nunique() < 3:
            raise ValueError("Short sample or insufficient variation.")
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
    except (ValueError, np.linalg.LinAlgError) as exc:
        order, reason = "Review", str(exc)
    return dict(order=order, reason=reason, tests=pd.DataFrame(rows))


# B. Pair analysis

def analyze_pair(pair, window=126):
    check_grid(pair)
    x, y = pair.columns
    change = pair.diff().dropna()
    rolling = change[x].rolling(window).corr(change[y])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
    rolling.plot(ax=axes[0], title=f"Correlation of first differences · {window} sessions")
    axes[1].scatter(change[y], change[x], alpha=.25, s=6)
    axes[1].set(xlabel=f"Δ {y} (bp)", ylabel=f"Δ {x} (bp)")
    return pd.Series({"levels": pair[x].corr(pair[y]), "differences": change[x].corr(change[y])})


def curve(pair, beta=1.0):
    x, y = pair.columns
    spread = (pair[x] - beta * pair[y]).rename(f"{x} − {beta:g} × {y} (bp)")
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
    reason = "Evidence supports stationarity and a stable equilibrium across subperiods."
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
    full, first, last = stats
    # These prespecified descriptive thresholds are not significance tests.
    reasons = []
    if abs(first["mean"] - last["mean"]) > .75 * full["sd"]:
        reasons.append("shift in the mean")
    if max(first["sd"], last["sd"]) > 2 * min(first["sd"], last["sd"]):
        reasons.append("unstable volatility")
    if not np.isfinite(parts.beta).all() or abs(first["beta"] - last["beta"]) * pair.iloc[:, 1].std() > full["sd"]:
        reasons.append("material change in weight relative to spread volatility")
    if check_break or reasons:
        if method != "Engle-Granger":
            rows.append(_break_test(s, "c", level))
        decision, reason = "Review", "Possible structural break. " + ", ".join(reasons or ["Check the regime."])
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
            result["method"] = method
            intercept, beta = _weight(pair, method)
            result.update(alpha=intercept, beta=beta)
            if method == "Engle-Granger":
                if curve(pair, beta).std() <= 1e-10:
                    return dict(result, reason="No measurable variation in the spread.")
                stat, p, cv = coint(pair[x], pair[y], trend="c", autolag="aic")
                if not np.isfinite(stat) or not np.isfinite(p):
                    return dict(result, reason="Degenerate cointegration test.")
                # Recover the second-stage AIC lag count without using the ordinary ADF p-value.
                residual = curve(pair, beta) - intercept
                lags = adfuller(residual, regression="n", autolag="AIC", result_object=False)[2]
                result["cointegration"] = _test(method, f"{x}, {y}", "c", stat, p, lags,
                                                len(pair), dict(zip(["1%", "5%", "10%"], cv)), level)
                if p >= level:
                    return dict(result, decision="Reject", reason="Insufficient evidence of cointegration.")
        if not np.isfinite(beta) or beta == 0:
            return dict(result, decision="Reject", reason="The weight must retain exposure to both series.")
        if curve(pair, beta).std() <= 1e-10:
            return dict(result, reason="No measurable variation in the spread.")
        result.update(validate_spread(pair, beta, result["method"], level, check_spread_break))
    except (ValueError, np.linalg.LinAlgError) as exc:
        return dict(result, reason=str(exc))
    return result


def plot_spread(s, window=126, lags=30):
    fig, axes = plt.subplots(2, 2, figsize=(11, 5), layout="constrained")
    s.plot(ax=axes[0, 0], alpha=.6, title=s.name)
    s.rolling(window).mean().plot(ax=axes[0, 0], label=f"{window}-session mean", legend=True)
    s.rolling(window).std().plot(ax=axes[0, 1], title="Rolling standard deviation (bp)")
    plot_acf(s, ax=axes[1, 0], lags=lags)
    plot_pacf(s, ax=axes[1, 1], lags=lags, method="ywm")
    return fig
