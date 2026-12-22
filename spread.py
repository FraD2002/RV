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
        null, alternative = _hypotheses(test, spec)
        row = dict(test=test, sample=s.name, spec=spec, H0=null, H1=alternative,
                   statistic=np.nan, p_value=np.nan, reject=None, error=str(exc))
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
                     "These tests do not establish a nonzero slope.",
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
            reason += f" Tests on first differences leave the order unresolved. {INTERPRETATION[diff]}"
    if check_break:
        test, _ = _evaluate(s, "Zivot-Andrews", regression, level)
        rows.append(dict(test, transformation="Level"))
        order = "Review"
        reason += " Investigate the suspected break. A candidate date alone cannot establish a break."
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
    label = f"{x} - {y}" if beta == 1 else f"{x} - ({beta:g}) × {y}"
    spread = (pair[x] - beta * pair[y]).rename(label)
    spread.attrs.update(legs=(x, y), beta=beta)
    return spread


def _collinear(pair):
    return np.linalg.matrix_rank(np.column_stack((np.ones(len(pair)), pair))) < 3


def _weight(pair, method):
    x, y = pair.columns
    if method == "minimum variance":
        changes = pair.diff().iloc[1:]
        variance = changes[y].var()
        if not np.isfinite(variance) or variance <= 0:
            raise ValueError(f"Changes in {y} need positive variance.")
        return None, changes[x].cov(changes[y]) / variance
    if pair[y].nunique() < 2:
        raise ValueError(f"{y} needs positive variance for the regression.")
    intercept, beta = OLS(pair[x], add_constant(pair[y])).fit().params
    if not np.isfinite([intercept, beta]).all():
        raise ValueError("The estimated intercept or weight is not finite.")
    return intercept, beta


def _stability(pair, spread, beta, method):
    """Only the comparison weights are re-estimated. All moments use the same spread."""
    mid = len(pair)//2
    rows = []
    for period, part in [("Full sample", slice(None)), ("First half", slice(mid)), ("Second half", slice(mid, None))]:
        sample = spread.iloc[part]
        row = dict(period=period, n=len(sample), mean=sample.mean(), sd=sample.std(), beta=beta)
        if method != "fixed" and period != "Full sample":
            try:
                row["comparison_beta"] = _weight(pair.iloc[part], method)[1]
            except TEST_ERRORS:
                row["comparison_beta"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("period")


def _spread_decision(status, method):
    if method == "minimum variance":
        if status == "I(0)":
            return "Proceed", ("Both series support I(0). The spread evidence is descriptive. "
                               "Check joint stability before fitting.")
        return "Review", "The descriptive spread checks need review. " + INTERPRETATION[status]
    if status == "I(0)":
        return "Proceed", "The spread tests support a constant mean. Review its stability before fitting."
    if status == "Unit root":
        return "Reject", "The spread shows insufficient evidence of stationarity around a constant mean. Stop before fitting a model."
    return "Review", INTERPRETATION[status] + " Review the spread before fitting."


def validate_spread(pair, beta, method, level=.05, check_break=False, *, sensitivity=False):
    """Use cointegration inference only for estimated weights on two I(1) series."""
    s = curve(pair, beta)
    result = dict(spread=s, tests=pd.DataFrame(), residuals={}, decision="Review",
                  stability=_stability(pair, s, beta, method))
    if not np.isfinite(s).all() or s.nunique() < 2:
        return dict(result, reason="The spread needs finite values and nonzero variation.")
    if method == "Engle-Granger":
        x, y = pair.columns
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", CollinearityWarning)
                stat, p, critical = coint(pair[x], pair[y], trend="c", autolag="aic")
            row = _test("Engle-Granger", f"{x}, {y}", "c", stat, p, None, len(pair),
                        dict(zip(["1%", "5%", "10%"], critical)), level)
        except (CollinearityWarning, *TEST_ERRORS) as exc:
            return dict(result, reason=f"Cointegration test unavailable. {exc}")
        row["transformation"] = "Levels"
        result.update(cointegration=row, tests=pd.DataFrame([row]))
        if row["reject"]:
            decision, reason = "Proceed", "Evidence supports cointegration. Review equilibrium stability before fitting."
        else:
            decision, reason = "Reject", "There is insufficient evidence of cointegration. Stop before fitting a model."
    else:
        evidence = stationarity_tests(s, "c", level, check_break, sensitivity=sensitivity, test_differences=False)
        result.update(tests=evidence["tests"], residuals=evidence["residuals"])
        decision, reason = _spread_decision(evidence["status"], method)
    if check_break:
        decision, reason = "Review", "Investigate the suspected spread break before fitting."
    return dict(result, decision=decision, reason=reason)


def construct_spread(pair, beta=1., regression=("c", "c"), level=.05,
                     breaks=(), check_spread_break=False, *, sensitivity=False, prespecified=True):
    """A fixed spread is testable even if a component's integration order is unclear."""
    x, y = pair.columns
    result = dict(method="fixed" if beta is not None else "pending", beta=beta, alpha=None,
                  diagnostics={}, orders={}, cointegration=None, spread=None, stability=None,
                  tests=pd.DataFrame(), residuals={}, decision="Review", prespecified=prespecified)
    try:
        check_grid(pair)
    except ValueError as exc:
        return dict(result, reason=str(exc))

    diagnostics = {name: stationarity_tests(pair[name], spec, level, name in breaks, sensitivity=sensitivity)
                   for name, spec in zip((x, y), regression, strict=True)}
    orders = {name: evidence["order"] for name, evidence in diagnostics.items()}
    result.update(diagnostics=diagnostics, orders=orders)
    mixed = set(orders.values()) == {"I(0)", "I(1)"}
    mixed_reason = "Different integration orders leave a stochastic trend with both weights nonzero."
    if beta is None:
        if mixed:
            return dict(result, decision="Reject", reason=mixed_reason + " Stop before estimating a weight.")
        unresolved = [name for name, order in orders.items() if order not in ("I(0)", "I(1)")]
        if unresolved or check_spread_break:
            concern = ", ".join(unresolved) or "the suspected spread break"
            return dict(result, reason=f"Review {concern} before estimating a weight. "
                        "A common integration order and a stable relationship are required.")
        if _collinear(pair):
            return dict(result, reason="Weight estimation requires variation in both series without perfect collinearity.")
        method = "minimum variance" if orders[x] == "I(0)" else "Engle-Granger"
        try:
            intercept, beta = _weight(pair, method)
        except TEST_ERRORS as exc:
            return dict(result, reason=f"Weight estimation failed. {exc}")
        result.update(method=method, beta=beta, alpha=intercept)
    if not np.isfinite(beta) or beta == 0:
        return dict(result, reason="A finite, nonzero weight is required for a two-series spread.")

    result.update(validate_spread(pair, beta, result["method"], level, check_spread_break,
                                  sensitivity=sensitivity))
    if mixed:
        return dict(result, decision="Reject", reason=mixed_reason + " Investigate any contrary spread evidence.")
    if result["method"] == "fixed" and not prespecified:
        return dict(result, decision="Review", reason="The weight was chosen after examining this sample. "
                    "Treat the spread tests as descriptive and check the specification independently.")
    if result["decision"] == "Proceed":
        if breaks:
            return dict(result, decision="Review", reason="Investigate the suspected break before fitting.")
        if any(d["status"] == "Unavailable" for d in diagnostics.values()):
            return dict(result, decision="Review", reason="Resolve the unavailable series tests before fitting.")
        if result["method"] == "fixed" and _collinear(pair):
            return dict(result, decision="Review", reason="Perfect collinearity prevents a meaningful two-series analysis.")
    return result


def _chart_window(n, window):
    """Keep more than one rolling estimate when the requested window spans the sample."""
    if n < 3 or window < 2:
        raise ValueError("Rolling charts need at least three observations and a window of two or more.")
    return window if window < n else max(2, n // 2)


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
