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


# A. Analisi univariata

def analyze_series(s, window=126, lags=30):
    check_grid(s)
    change = s.diff().dropna()
    fig, axes = plt.subplots(3, 3, figsize=(13, 7), layout="constrained")
    fig.suptitle(f"{s.name} · finestra {window} sedute · {lags} ritardi")
    for row, values, label in zip(axes, [s, change], ["Livello", "Differenza"]):
        values.plot(ax=row[0], title=label + " (bp)", lw=.8)
        plot_acf(values, ax=row[1], lags=lags, title="ACF · " + label)
        plot_pacf(values, ax=row[2], lags=lags, method="ywm", title="PACF · " + label)
    s.rolling(window).mean().plot(ax=axes[0, 0], label="Media mobile", legend=True)
    s.rolling(window).std().plot(ax=axes[2, 0], title="Deviazione standard mobile (bp)")
    axes[2, 1].hist(change, bins=40)
    axes[2, 1].set_title("Distribuzione delle differenze")
    probplot(change, plot=axes[2, 2])
    axes[2, 2].set(title="Q–Q delle differenze", xlabel="Quantili normali", ylabel="bp")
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
    null = {"KPSS": "stazionarietà attorno alla " + ("media" if spec == "c" else "tendenza"),
            "ADF": "radice unitaria",
            "Engle-Granger": "assenza di cointegrazione", "Zivot-Andrews": "radice unitaria"}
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
        raise ValueError("La tabella KPSS copre livelli tra 1% e 10%.")
    rows = []
    order = "Review"
    try:
        check_grid(s)
        if len(s) < 60 or s.nunique() < 3:
            raise ValueError("Campione breve o variazione insufficiente.")
        rows, status = _unit_tests(s, s.name, regression, level)
        if status == "Unit root":
            extra, diff = _unit_tests(s.diff().dropna(), f"Δ {s.name}", "c", level)
            rows.extend(extra)
            order = "I(1)" if diff == "I(0)" else "Review"
        else:
            order = status
        reason = {"I(0)": "Livelli compatibili con stazionarietà.",
                  "I(1)": "Radice unitaria plausibile nei livelli, differenze stazionarie.",
                  "Trend": "Stazionarietà attorno a un trend da risolvere.",
                  "Review": "Evidenza discordante o insufficiente. Verificare persistenza e rotture."}[order]
        if check_break:
            rows.append(_break_test(s, regression, level))
            order, reason = "Review", "Possibile rottura da esaminare prima di stimare il peso."
    except (ValueError, np.linalg.LinAlgError) as exc:
        order, reason = "Review", str(exc)
    return dict(order=order, reason=reason, tests=pd.DataFrame(rows))


# B. Analisi della coppia

def analyze_pair(pair, window=126):
    check_grid(pair)
    x, y = pair.columns
    change = pair.diff().dropna()
    rolling = change[x].rolling(window).corr(change[y])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
    rolling.plot(ax=axes[0], title=f"Correlazione delle differenze · {window} sedute")
    axes[1].scatter(change[y], change[x], alpha=.25, s=6)
    axes[1].set(xlabel=f"Δ {y} (bp)", ylabel=f"Δ {x} (bp)")
    return pd.Series({"livelli": pair[x].corr(pair[y]), "differenze": change[x].corr(change[y])})


def curve(pair, beta=1.0):
    x, y = pair.columns
    spread = (pair[x] - beta * pair[y]).rename(f"{x} − {beta:g} × {y} (bp)")
    spread.attrs = pair.attrs.copy()
    return spread


def _weight(pair, method):
    x, y = pair.columns
    if method == "minimum variance":
        changes = pair.diff().dropna()
        if changes[y].var() == 0:
            raise ValueError("Varianza delle variazioni di Y nulla.")
        return None, changes[x].cov(changes[y]) / changes[y].var()
    intercept, beta = OLS(pair[x], add_constant(pair[y])).fit().params
    return intercept, beta


def validate_spread(pair, beta, method, level=.05, check_break=False):
    s = curve(pair, beta)
    rows = []
    decision = "Proceed"
    reason = "Equilibrio compatibile con stazionarietà e sottoperiodi stabili."
    if method != "Engle-Granger":
        rows, status = _unit_tests(s, s.name, "c", level)
        if status == "Unit root":
            decision, reason = "Reject", "Lo spread conserva una radice unitaria plausibile."
        elif status != "I(0)":
            decision, reason = "Review", "ADF e KPSS sullo spread non sono conclusivi."
    stats = []
    for period in (pair, pair.iloc[:len(pair)//2], pair.iloc[len(pair)//2:]):
        sub = s.loc[period.index]
        weight = beta if method == "fixed" else _weight(period, method)[1]
        stats.append(dict(n=len(sub), mean=sub.mean(), sd=sub.std(), beta=weight))
    parts = pd.DataFrame(stats, index=["intero", "prima metà", "seconda metà"])
    full, first, last = stats
    # Soglie descrittive fissate prima dell'analisi, non test di significatività.
    reasons = []
    if abs(first["mean"] - last["mean"]) > .75 * full["sd"]:
        reasons.append("spostamento della media")
    if max(first["sd"], last["sd"]) > 2 * min(first["sd"], last["sd"]):
        reasons.append("volatilità instabile")
    if not np.isfinite(parts.beta).all() or abs(first["beta"] - last["beta"]) * pair.iloc[:, 1].std() > full["sd"]:
        reasons.append("variazione del peso rilevante rispetto allo spread")
    if check_break or reasons:
        if method != "Engle-Granger":
            rows.append(_break_test(s, "c", level))
        decision, reason = "Review", "Possibile rottura. " + ", ".join(reasons or ["Verificare il regime."])
    return dict(spread=s, tests=pd.DataFrame(rows), stability=parts,
                decision=decision, reason=reason)


def construct_spread(pair, beta=1., regression=("c", "c"), level=.05,
                     breaks=(), check_spread_break=False):
    """beta=None seleziona il criterio di stima in base agli ordini di integrazione."""
    x, y = pair.columns
    diagnostics = {c: stationarity_tests(pair[c], spec, level, c in breaks)
                   for c, spec in zip([x, y], regression, strict=True)}
    orders = {c: d["order"] for c, d in diagnostics.items()}
    result = dict(orders=orders, diagnostics=diagnostics, method="fixed" if beta is not None else "pending",
                  beta=beta, alpha=None, cointegration="not applicable", spread=None,
                  tests=pd.DataFrame(), stability=None, decision="Review")
    if any(v not in ("I(0)", "I(1)") for v in orders.values()):
        return dict(result, reason="Prima di procedere chiarire " + " ".join(
            f"{c} ({d['reason']})" for c, d in diagnostics.items() if d["order"] in ("Review", "Trend")))
    if orders[x] != orders[y]:
        return dict(result, decision="Reject", reason="Ordini diversi. Resta il trend stocastico.")
    try:
        if beta is None:
            method = "Engle-Granger" if orders[x] == "I(1)" else "minimum variance"
            result["method"] = method
            intercept, beta = _weight(pair, method)
            result.update(alpha=intercept, beta=beta)
            if method == "Engle-Granger":
                if curve(pair, beta).std() <= 1e-10:
                    return dict(result, reason="Spread privo di variabilità misurabile.")
                stat, p, cv = coint(pair[x], pair[y], trend="c", autolag="aic")
                if not np.isfinite(stat) or not np.isfinite(p):
                    return dict(result, reason="Test di cointegrazione degenere.")
                # Stesso ritardo AIC della seconda fase, senza usare il p-value ADF ordinario.
                residual = curve(pair, beta) - intercept
                lags = adfuller(residual, regression="n", autolag="AIC", result_object=False)[2]
                result["cointegration"] = _test(method, f"{x}, {y}", "c", stat, p, lags,
                                                len(pair), dict(zip(["1%", "5%", "10%"], cv)), level)
                if p >= level:
                    return dict(result, decision="Reject", reason="Evidenza di cointegrazione insufficiente.")
        if not np.isfinite(beta) or beta == 0:
            return dict(result, decision="Reject", reason="Il peso deve esporre a entrambe le serie.")
        if curve(pair, beta).std() <= 1e-10:
            return dict(result, reason="Spread privo di variabilità misurabile.")
        result.update(validate_spread(pair, beta, result["method"], level, check_spread_break))
    except (ValueError, np.linalg.LinAlgError) as exc:
        return dict(result, reason=str(exc))
    return result


def plot_spread(s, window=126, lags=30):
    fig, axes = plt.subplots(2, 2, figsize=(11, 5), layout="constrained")
    s.plot(ax=axes[0, 0], alpha=.6, title=s.name)
    s.rolling(window).mean().plot(ax=axes[0, 0], label=f"Media a {window} sedute", legend=True)
    s.rolling(window).std().plot(ax=axes[0, 1], title="Deviazione standard mobile (bp)")
    plot_acf(s, ax=axes[1, 0], lags=lags)
    plot_pacf(s, ax=axes[1, 1], lags=lags, method="ywm")
    return fig
