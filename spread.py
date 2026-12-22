"""Unit-root evidence and spread construction on one ordered sample."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import probplot
from statsmodels.api import OLS, add_constant
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tools.sm_exceptions import CollinearityWarning, InterpolationWarning
from statsmodels.tsa.stattools import adfuller, coint, kpss, zivot_andrews

from data import check_grid


TEST_ERRORS = (ValueError, ArithmeticError, np.linalg.LinAlgError, IndexError, RuntimeError)
TERMS = {"c": "Constant", "ct": "Constant and linear trend"}


def classify(adf_reject, kpss_reject, regression="c"):
    """Joint interpretation for one transformation, before inferring integration order."""
    if pd.isna(adf_reject) or pd.isna(kpss_reject):
        return "Unavailable"
    if adf_reject and not kpss_reject:
        return "I(0)" if regression == "c" else "Trend allowed"
    if not adf_reject and kpss_reject:
        return "Unit root"
    return "Conflicting" if adf_reject else "Inconclusive"


def _hypotheses(test, spec):
    stationary = "Stationary around " + ("a constant mean" if spec == "c" else "a linear trend")
    if test == "ADF":
        return "Unit root", stationary
    if test == "KPSS":
        return stationary, "Nonstationary with a random walk component"
    if test == "Zivot-Andrews":
        shift = "level" if spec == "c" else "level and slope"
        return "Unit root", f"Stationary around a trend with one break in {shift}"
    return "No cointegration", "Cointegration with an intercept"


def _test(name, sample, spec, stat, p, lags, n, critical, level):
    if not np.isfinite(stat) or not 0 <= p <= 1 or not np.isfinite(list(critical.values())).all():
        raise ValueError("The test did not return finite statistics and critical values.")
    bound = ""
    if name == "KPSS":
        if stat < 0:
            raise ValueError("The estimated long-run variance is invalid.")
        if stat > critical["1%"]:
            bound = "<"
        elif stat < critical["10%"]:
            bound = ">"
    if name == "Zivot-Andrews" and p >= .999:
        bound = "≥"
    null, alternative = _hypotheses(name, spec)
    reject = p < level or (bound == "<" and p == level)
    row = dict(test=name, sample=sample, spec=spec, H0=null, H1=alternative, statistic=stat,
               p_value=p, bound=bound, reject=bool(reject), n=n, **critical)
    if name == "KPSS":
        row["bandwidth"] = lags
    elif lags is not None:
        row["lags"] = lags
    return row


def _unavailable(test, sample, spec, error):
    null, alternative = _hypotheses(test, spec)
    return dict(test=test, sample=sample, spec=spec, H0=null, H1=alternative,
                statistic=np.nan, p_value=np.nan, reject=None, error=str(error))


def _evaluate(s, test, spec, level, *, bandwidth="auto"):
    """Keep failures local to one test. Only a fitted ADF regression supplies residuals."""
    residuals = None
    try:
        if len(s) < 3 or s.nunique() < 2:
            raise ValueError("The sample has too few observations or no variation.")
        if (spec == "ct" or test != "KPSS") and np.ptp(np.diff(s)) == 0:
            raise ValueError("First differences have no variation.")
        if test == "ADF":
            a = adfuller(s, regression=spec, autolag="AIC", store=True, result_object=True)
            fit = a.resstore.resols
            if fit.df_resid <= 0 or fit.model.rank < fit.model.exog.shape[1] or fit.ssr <= 0:
                raise ValueError("The ADF regression lacks independent variation or residual degrees of freedom.")
            row = _test(test, s.name, spec, a.statistic, a.pvalue, a.lags, a.nobs, a.critical_values, level)
            row.update(max_lags=a.resstore.maxlag, at_limit=a.lags == a.resstore.maxlag)
            residuals = np.asarray(fit.resid)
        elif test == "KPSS":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", InterpolationWarning)
                k = kpss(s, regression=spec, nlags=bandwidth, result_object=False)
            row = _test(test, s.name, spec, k[0], k[1], k[2], len(s), k[3], level)
        else:
            stat, p, critical, lags, pos = zivot_andrews(s, regression=spec, autolag="AIC")
            row = _test(test, s.name, spec, stat, p, lags, len(s)-lags-1, critical, level)
            row["break_date"] = s.index[pos]
    except TEST_ERRORS as exc:
        row = _unavailable(test, s.name, spec, exc)
    if test == "KPSS":
        row["bandwidth_rule"] = bandwidth
    return row, residuals


def _unit_tests(s, spec, level, sensitivity):
    adf, residuals = _evaluate(s, "ADF", spec, level)
    kp, _ = _evaluate(s, "KPSS", spec, level)
    status = classify(adf["reject"], kp["reject"], spec)
    rows = [adf, kp]
    if sensitivity and status == "Conflicting":
        legacy, _ = _evaluate(s, "KPSS", spec, level, bandwidth="legacy")
        rows.append(legacy)
    return rows, status, residuals


INTERPRETATION = {
    "I(0)": "Evidence supports stationarity around a constant mean.",
    "Trend allowed": "Stationarity is plausible after allowing for a linear trend. "
                     "Neither a nonzero slope nor a constant equilibrium is established.",
    "Unit root": "The results are consistent with a unit root.",
    "Conflicting": "Both tests reject their nulls. Review the specification, serial dependence and possible breaks.",
    "Inconclusive": "Neither test rejects its null. Sample length and persistence may limit the evidence.",
    "Unavailable": "At least one test is unavailable. Check variation and sample size.",
}


def stationarity_tests(s, regression="c", level=.05, check_break=False, *, sensitivity=False,
                       test_differences=True):
    if regression not in TERMS or not .01 <= level <= .10:
        raise ValueError("Choose c or ct and a significance level between 1% and 10%.")
    try:
        check_grid(s)
    except ValueError as exc:
        return dict(order="Review", status="Unavailable", reason=str(exc), tests=pd.DataFrame(), residuals={})

    rows, status, residual = _unit_tests(s, regression, level, sensitivity)
    residuals = {"Level": residual}
    for row in rows:
        row["transformation"] = "Level"
    order = "I(0)" if status == "I(0)" else "Review"
    reason = INTERPRETATION[status]
    if status == "Unit root" and test_differences:
        extra, diff, residuals["First difference"] = _unit_tests(s.diff().iloc[1:], "c", level, sensitivity)
        for row in extra:
            row["transformation"] = "First difference"
        rows.extend(extra)
        if diff == "I(0)":
            order = "I(1)"
            reason += " The first differences support I(0), providing evidence for I(1) in levels."
        else:
            reason = ("Levels are consistent with a unit root. First differences leave the order unresolved. "
                      + INTERPRETATION[diff])
    if check_break:
        test, _ = _evaluate(s, "Zivot-Andrews", regression, level)
        rows.append(dict(test, transformation="Level"))
        order = "Review"
        reason += " Investigate the suspected break. A candidate date alone cannot establish a break."
    for row in rows:
        if row.get("error") and row.get("bandwidth_rule") != "legacy":
            reason += f" {row['transformation']} {row['test']} · {row['error']}"
    return dict(order=order, status=status, reason=reason, tests=pd.DataFrame(rows), residuals=residuals)


def format_p(row):
    p = row["p_value"]
    if pd.isna(p):
        return "Unavailable"
    if p < .001:
        return "p < 0.001"
    if row.get("bound"):
        return f"p {row['bound']} {p:.2f}" if p < .999 else "p ≥ 0.999"
    return f"p = {p:.4f}"


def series_table(diagnostics):
    """Report the primary tests only. A dash means no test was needed."""
    rows = []
    for side, (name, evidence) in zip("XY", diagnostics.items()):
        p = {(r["transformation"], r["test"]): format_p(r)
             for r in evidence["tests"].to_dict("records") if r.get("bandwidth_rule") != "legacy"}
        order = evidence["order"]
        if evidence["status"] == "Trend allowed":
            order = "Stationarity plausible around a trend"
        rows.append({"Series": f"{side} · {name}", "ADF level p": p.get(("Level", "ADF"), "—"),
                     "KPSS level p": p.get(("Level", "KPSS"), "—"),
                     "ADF Δ p": p.get(("First difference", "ADF"), "—"),
                     "KPSS Δ p": p.get(("First difference", "KPSS"), "—"), "Order": order})
    return pd.DataFrame(rows)


def spread_table(tests):
    """Keep optional break and bandwidth investigations in Details."""
    return pd.DataFrame([{"Test": r["test"], "Statistic": r["statistic"], "p-value": format_p(r)}
                         for r in tests.to_dict("records")
                         if r["test"] != "Zivot-Andrews" and r.get("bandwidth_rule") != "legacy"])


def test_tables(tests):
    """Use the same labels and precision in the dashboard and command line."""
    summary, details = [], []
    for r in tests.to_dict("records"):
        name = r["test"]
        if r.get("bandwidth_rule") == "legacy":
            name = "KPSS sensitivity"
        label = {"Series": r["sample"], "Sample": r["transformation"], "Test": name}
        decision = "Unavailable" if pd.isna(r["reject"]) else "Reject" if r["reject"] else "Do not reject"
        summary.append({**label, "Null hypothesis": r["H0"], "Statistic": r["statistic"],
                        "p-value": format_p(r), "Conclusion": decision})
        spec = TERMS[r["spec"]]
        if name == "Zivot-Andrews":
            spec = "Level shift" if r["spec"] == "c" else "Level and slope shifts"
        detail = {**label, "Specification": spec, "Alternative": r["H1"]}
        for key, title in [("n", "Observations"), ("lags", "Lagged differences"), ("max_lags", "ADF maximum"),
                           ("at_limit", "ADF at maximum"), ("bandwidth", "KPSS bandwidth"),
                           ("bandwidth_rule", "Bandwidth rule"), ("break_date", "Candidate date"),
                           ("error", "Reason unavailable")]:
            if pd.notna(r.get(key)):
                detail[title] = r[key]
        detail.update({k: v for k, v in r.items() if k.endswith("%") and pd.notna(v)})
        details.append(detail)
    return pd.DataFrame(summary), pd.DataFrame(details).convert_dtypes()


def curve(pair, beta=1.0):
    x, y = pair.columns
    label = f"{x} - {y}" if beta == 1 else f"{x} - ({beta:.8g}) × {y}"
    spread = (pair[x] - beta * pair[y]).rename(label)
    spread.attrs.update(legs=(x, y), beta=beta)
    return spread


def _collinear(pair):
    return np.linalg.matrix_rank(np.column_stack((np.ones(len(pair)), pair))) < 3


def minimum_variance_weight(pair):
    """Optional hedge based on changes, separate from the order-based spread workflow."""
    x, y = pair.columns
    changes = pair.diff().dropna()
    variance = changes[y].var()
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError(f"Changes in {y} need positive variance.")
    return changes[x].cov(changes[y]) / variance


def _weight(pair):
    """Estimate X on a constant and Y, preserving the selected orientation."""
    x, y = pair.columns
    intercept, beta = OLS(pair[x], add_constant(pair[y])).fit().params
    if not np.isfinite([intercept, beta]).all():
        raise ValueError("The estimated intercept or weight is not finite.")
    return intercept, beta


def _stability(spread, beta):
    mid = len(spread)//2
    periods = {"Full sample": spread, "First half": spread.iloc[:mid], "Second half": spread.iloc[mid:]}
    return pd.DataFrame([dict(period=name, n=len(s), mean=s.mean(), sd=s.std(), beta=beta)
                         for name, s in periods.items()]).set_index("period")


def validate_spread(pair, beta, method, level=.05, check_break=False, *, sensitivity=False):
    """Test a fixed combination in levels or use cointegration inference for the fitted weight."""
    s = curve(pair, beta)
    if not np.isfinite(s).all() or s.nunique() < 2:
        return dict(decision="Reject", reason="The spread needs finite values and nonzero variation.")
    result = dict(spread=s, stability=_stability(s, beta), residuals={}, tests=pd.DataFrame())
    if method == "Engle-Granger":
        x, y = pair.columns
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", CollinearityWarning)
                stat, p, critical = coint(pair[x], pair[y], trend="c", autolag="aic")
            row = _test("Engle-Granger", f"{x}, {y}", "c", stat, p, None, len(pair),
                        dict(zip(["1%", "5%", "10%"], critical)), level)
        except CollinearityWarning:
            return dict(result, decision="Reject", reason="Collinearity prevents reliable cointegration inference.")
        except TEST_ERRORS as exc:
            row = _unavailable("Engle-Granger", f"{x}, {y}", "c", exc)
        row["transformation"] = "Levels"
        result.update(cointegration=row, tests=pd.DataFrame([row]))
        if row["reject"] is None:
            decision, reason = "Review", f"Cointegration test unavailable. {row['error']}"
        elif row["reject"]:
            decision, reason = "Proceed", "Engle–Granger supports cointegration. Review equilibrium stability."
        else:
            decision, reason = "Reject", "There is insufficient evidence of cointegration."
    else:
        evidence = stationarity_tests(s, "c", level, check_break, sensitivity=sensitivity, test_differences=False)
        result.update(tests=evidence["tests"], residuals=evidence["residuals"])
        status = evidence["status"]
        if status == "I(0)":
            decision, reason = "Proceed", "The spread tests support stationarity around a constant mean."
        elif status == "Unit root":
            decision, reason = "Reject", "The spread evidence is consistent with a unit root."
        else:
            decision, reason = "Review", evidence["reason"]
    if check_break:
        decision, reason = "Review", "Investigate the suspected spread break before fitting."
    return dict(result, decision=decision, reason=reason)


def construct_spread(pair, beta=None, regression=("c", "c"), level=.05,
                     breaks=(), check_spread_break=False, *, sensitivity=False, prespecified=True,
                     comparable=True, justification=""):
    """Resolve both orders before considering a single fixed or estimated combination."""
    x, y = pair.columns
    result = dict(method="pending", beta=beta, alpha=None, diagnostics={}, orders={}, cointegration=None,
                  spread=None, stability=None, tests=pd.DataFrame(), residuals={}, decision="Review",
                  prespecified=prespecified, justification=justification)
    try:
        check_grid(pair)
    except ValueError as exc:
        return dict(result, reason=str(exc))

    diagnostics = {name: stationarity_tests(pair[name], spec, level, name in breaks, sensitivity=sensitivity)
                   for name, spec in zip((x, y), regression, strict=True)}
    orders = {name: evidence["order"] for name, evidence in diagnostics.items()}
    result.update(diagnostics=diagnostics, orders=orders)
    unresolved = [f"{name} · {diagnostics[name].get('reason', 'Integration order unresolved.')}"
                  for name, order in orders.items() if order not in ("I(0)", "I(1)")]
    if unresolved:
        return dict(result, reason=" ".join(unresolved))
    if orders[x] != orders[y]:
        return dict(result, decision="Reject",
                    reason="With one I(0) and one I(1) series, any nonzero weights leave a stochastic trend.")
    if not comparable and (beta is None or not justification.strip()):
        return dict(result, reason="Specify a fixed economic weight and explain why it is appropriate.")
    if _collinear(pair):
        return dict(result, decision="Reject", reason="Perfect collinearity prevents a meaningful spread.")

    if beta is None and orders[x] == "I(1)":
        if check_spread_break:
            return dict(result, reason="Investigate the suspected break before estimating a relationship.")
        try:
            result["alpha"], beta = _weight(pair)
        except TEST_ERRORS as exc:
            return dict(result, reason=f"Weight estimation failed. {exc}")
        method = "Engle-Granger"
    else:
        beta = 1. if beta is None else beta
        method = "fixed"
    if not np.isfinite(beta) or beta == 0:
        return dict(result, decision="Reject", reason="A finite, nonzero weight is required for a two-series spread.")

    result.update(beta=beta, method=method)
    result.update(validate_spread(pair, beta, method, level, check_spread_break, sensitivity=sensitivity))
    if not prespecified:
        result["decision"] = "Review"
        result["reason"] = (f"{result['reason']} The weight was chosen after inspection. "
                            "This exploratory result needs independent review.")
    return result


def _chart_window(n, window):
    """Keep more than one rolling estimate when the requested window spans the sample."""
    if n < 3 or window < 2:
        raise ValueError("Rolling charts need at least three observations and a window of two or more.")
    return window if window < n else max(2, n // 2)


def plot_inputs(pair):
    """Display aligned levels and changes without constructing a spread."""
    check_grid(pair)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 4), layout="constrained")
    for ax, values, label in zip(axes, (pair, pair.diff()), ("Level (bp)", "First difference (bp)")):
        for name, style in zip(values.columns, ("-", "--")):
            ax.plot(values.index, values[name], style, lw=.9, label=name)
        ax.set_ylabel(label)
    axes[0].legend(ncol=2)
    axes[1].set_xlabel("Observation date")
    return fig


def analyze_series(s, window=126, lags=30):
    """The chart lag argument is retained for callers. Correlograms are requested separately."""
    check_grid(s)
    window = _chart_window(len(s), window)
    change = s.diff()
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 6), layout="constrained")
    fig.suptitle(f"{s.name} · Rolling window of {window} observations")
    s.plot(ax=axes[0], label="Level", lw=.8)
    s.rolling(window).mean().plot(ax=axes[0], label="Rolling mean", legend=True)
    change.plot(ax=axes[1], title="First differences", lw=.8)
    change.rolling(window).std().plot(ax=axes[2], title="Rolling standard deviation of first differences")
    for ax in axes:
        ax.set_ylabel("bp")
    return fig


def plot_spread(s, window=126, lags=30):
    window = _chart_window(len(s), window)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 5), layout="constrained")
    fig.suptitle(f"{s.name} · Rolling window of {window} observations")
    s.plot(ax=axes[0], lw=.8, label="Spread")
    s.rolling(window).mean().plot(ax=axes[0], label="Rolling mean", legend=True)
    s.rolling(window).std().plot(ax=axes[1], title="Rolling standard deviation of spread levels")
    for ax in axes:
        ax.set_ylabel("bp")
    return fig


def plot_details(s, residuals, lags=30, *, pacf=False, distribution=False):
    """Use the original ADF residuals without estimating another regression."""
    change = s.diff().iloc[1:]
    series = [("Level", s), ("First difference", change)]
    series.extend((f"ADF residuals · {key.lower()}", v) for key, v in residuals.items() if v is not None)
    acf_rows = (len(series) + 1)//2
    rows = acf_rows + pacf + distribution
    fig, axes = plt.subplots(rows, 2, figsize=(11, 3*rows), squeeze=False, layout="constrained")
    for i, (name, values) in enumerate(series):
        ax = axes[i//2, i%2]
        limit = min(lags, len(values) - 1)
        if limit > 0 and np.ptp(values) > 0:
            plot_acf(values, ax=ax, lags=limit, title=f"ACF · {name} · {limit} lags")
        else:
            ax.set_title(f"ACF unavailable for {name.lower()}")
    if len(series) == 3:
        axes[1, 1].set_visible(False)
    if pacf:
        for ax, (name, values) in zip(axes[acf_rows], series[:2]):
            limit = min(lags, (len(values)-1)//2)
            if limit > 0 and np.ptp(values) > 0:
                plot_pacf(values, ax=ax, lags=limit, method="ywm", title=f"PACF · {name} · {limit} lags")
            else:
                ax.set_title(f"PACF unavailable for {name.lower()}")
    if distribution:
        axes[-1, 0].hist(change, bins="auto")
        axes[-1, 0].set(title="Distribution of first differences", xlabel="bp")
        probplot(change, plot=axes[-1, 1])
        axes[-1, 1].set(title="Normal Q–Q plot of first differences", xlabel="Normal quantiles", ylabel="bp")
    return fig


def analyze_pair(pair, window=126, *, return_figure=False):
    check_grid(pair)
    x, y = pair.columns
    change = pair.diff().dropna()
    correlations = pd.Series({"levels": pair[x].corr(pair[y]), "differences": change[x].corr(change[y])})
    if not return_figure:
        return correlations
    window = _chart_window(len(change), window)
    rolling = change[x].rolling(window).corr(change[y])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3), layout="constrained")
    if rolling.notna().any():
        rolling.plot(ax=axes[0], title=f"Correlation of first differences · rolling window of {window} observations")
    else:
        axes[0].set_title(f"Correlation unavailable over {window} observations")
        axes[0].set_axis_off()
    axes[1].scatter(change[y], change[x], alpha=.25, s=6)
    axes[1].set(xlabel=f"Δ {y} (bp)", ylabel=f"Δ {x} (bp)")
    return correlations, fig
