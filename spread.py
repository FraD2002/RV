"""Unit-root evidence and spread construction on one ordered sample."""

import warnings
from numbers import Real

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import probplot
from statsmodels.api import OLS, add_constant
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tools.sm_exceptions import CollinearityWarning, InterpolationWarning
from statsmodels.tsa.stattools import adfuller, coint, kpss

from data import check_grid


TEST_ERRORS = (TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError, IndexError, RuntimeError)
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
    return "No cointegration (residual unit root)", "Cointegration (stationary residual)"


def _test(name, sample, spec, stat, p, lags, n, critical, level):
    if not np.isfinite(stat) or not 0 <= p <= 1 or not np.isfinite(list(critical.values())).all():
        raise ValueError("The test did not return finite statistics and critical values.")
    bound = ""
    if name == "KPSS":
        if stat < 0:
            raise ValueError("The estimated long-run variance is invalid.")
        bound = "<" if stat > critical["1%"] else ">" if stat < critical["10%"] else ""
    null, alternative = _hypotheses(name, spec)
    reject = p < level or (bound == "<" and p == level)
    row = dict(test=name, sample=sample, spec=spec, H0=null, H1=alternative, statistic=stat,
               p_value=p, level=level, bound=bound, reject=bool(reject), n=n, **critical)
    if lags is not None:
        row["bandwidth" if name == "KPSS" else "lags"] = lags
    return row


def _unavailable(test, sample, spec, error):
    null, alternative = _hypotheses(test, spec)
    return dict(test=test, sample=sample, spec=spec, H0=null, H1=alternative,
                statistic=np.nan, p_value=np.nan, reject=None, error=str(error))


def _unit_tests(s, spec, level, transformation):
    """Keep failures local to each test. Only ADF supplies regression residuals."""
    rows, residuals = [], None
    enough = len(s) >= 3 and s.nunique() >= 2
    constant_change = enough and np.ptp(np.diff(s)) == 0
    for test in ("ADF", "KPSS"):
        try:
            if not enough:
                raise ValueError("The sample has too few observations or no variation.")
            if constant_change and (spec == "ct" or test == "ADF"):
                raise ValueError("First differences have no variation.")
            if test == "ADF":
                a = adfuller(s, regression=spec, autolag="AIC", store=True, result_object=True)
                fit = a.resstore.resols
                if fit.df_resid <= 0 or fit.model.rank < fit.model.exog.shape[1] or not 0 < fit.ssr < np.inf:
                    raise ValueError("The ADF regression lacks independent variation or residual degrees of freedom.")
                row = _test(test, s.name, spec, a.statistic, a.pvalue, a.lags, a.nobs, a.critical_values, level)
                row.update(max_lags=a.resstore.maxlag, at_limit=a.lags == a.resstore.maxlag)
                residuals = np.asarray(fit.resid)
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", InterpolationWarning)
                    stat, p, bandwidth, critical = kpss(s, regression=spec, nlags="auto", result_object=False)
                row = _test(test, s.name, spec, stat, p, bandwidth, len(s), critical, level)
        except TEST_ERRORS as exc:
            row = _unavailable(test, s.name, spec, exc)
        rows.append(dict(row, transformation=transformation))
    adf, kpss_result = rows
    return rows, classify(adf["reject"], kpss_result["reject"], spec), residuals


INTERPRETATION = {
    "I(0)": "Stationarity around a constant mean is supported.",
    "Trend allowed": "Stationarity around a trend is plausible. Neither a nonzero slope nor a constant mean is established.",
    "Unit root": "The evidence is consistent with a unit root.",
    "Conflicting": "Both tests reject their nulls.",
    "Inconclusive": "Neither test rejects its null.",
    "Unavailable": "Test unavailable.",
}


def stationarity_tests(s, regression="c", level=.05, *, test_differences=True):
    if regression not in TERMS or not .01 <= level <= .10:
        raise ValueError("Choose c or ct and a significance level between 1% and 10%.")
    try:
        check_grid(s)
    except ValueError as exc:
        return dict(order="Review", status="Unavailable", reason=str(exc), tests=pd.DataFrame(), residuals={})

    residuals = {}
    rows, status, residuals["Level"] = _unit_tests(s, regression, level, "Level")
    if status == "Unit root" and test_differences:
        sample = "First differences"
        extra, outcome, residuals["First difference"] = _unit_tests(s.diff().iloc[1:], "c", level, "First difference")
        rows.extend(extra)
        order = "I(1)" if outcome == "I(0)" else "Review"
    else:
        sample, outcome = "Levels", status
        order = "I(0)" if status == "I(0)" else "Review"
    reason = f"{sample} · {INTERPRETATION[outcome]}"
    if outcome == "Unavailable":
        reason += " " + " ".join(f"{r['test']} · {r['error']}" for r in rows if "error" in r)
    return dict(order=order, status=status, outcome=outcome, reason=reason, tests=pd.DataFrame(rows), residuals=residuals)


def format_p(row):
    p = row["p_value"]
    if pd.isna(p):
        return "Unavailable"
    if row.get("bound"):
        return f"p {row['bound']} {p:.2f}"
    if p < .001:
        return "p < 0.001"
    level = row.get("level", .05)
    return f"p = {p}" if round(p, 4) == round(level, 4) else f"p = {p:.4f}"


def series_table(diagnostics):
    rows = []
    for side, (name, evidence) in zip("XY", diagnostics.items()):
        p = {(r["transformation"], r["test"]): format_p(r) for r in evidence["tests"].to_dict("records")}
        order = evidence["order"]
        if order == "Review":
            outcome = evidence.get("outcome", evidence["status"])
            order = {"Trend allowed": "Trend requires review", "Unavailable": "Unavailable"}.get(outcome, "Inconclusive")
        rows.append({"Series": f"{side} · {name}", "ADF level p": p.get(("Level", "ADF"), "—"),
                     "KPSS level p": p.get(("Level", "KPSS"), "—"),
                     "ADF Δ p": p.get(("First difference", "ADF"), "—"),
                     "KPSS Δ p": p.get(("First difference", "KPSS"), "—"), "Order": order})
    return pd.DataFrame(rows)


def spread_table(tests):
    return pd.DataFrame([{"Test": r["test"], "Statistic": r["statistic"], "p-value": format_p(r)}
                         for r in tests.to_dict("records")])


def test_details(tests):
    """The same evidence, including failed tests, in both interfaces."""
    table = spread_table(tests)
    table.insert(0, "Sample", tests.transformation)
    table["Decision"] = tests.reject.map({True: "Reject", False: "Do not reject"}).fillna("Unavailable")
    table["Terms"] = tests.spec.map(TERMS)
    columns = {"H0": "Null hypothesis", "H1": "Alternative", "n": "Observations", "lags": "Lagged differences",
               "max_lags": "ADF maximum", "at_limit": "ADF at maximum",
               "bandwidth": "KPSS bandwidth", "error": "Reason unavailable"}
    columns.update({k: k for k in tests if k.endswith("%")})
    return table.join(tests.filter(items=list(columns)).rename(columns=columns)).convert_dtypes()


def normalize_beta(beta):
    """Only an explicit request to estimate can leave the slope unknown."""
    if isinstance(beta, str) and beta.strip() == "estimate":
        return None
    try:
        if isinstance(beta, (str, Real)) and not isinstance(beta, bool):
            weight = float(beta)
            if np.isfinite(weight) and weight != 0:
                return weight
    except (ValueError, OverflowError):
        pass
    raise ValueError("Specify beta as a finite, nonzero number or 'estimate'.")


def curve(pair, beta):
    x, y = pair.columns
    label = f"{x} - {y}" if beta == 1 else f"{x} - ({beta}) × {y}"
    with np.errstate(over="ignore", invalid="ignore"):
        spread = (pair[x] - beta * pair[y]).rename(label)
    spread.attrs.update(legs=(x, y), beta=beta)
    return spread


def _weight(pair):
    """OLS of X on a constant and Y, preserving the selected orientation."""
    x, y = pair.columns
    if pair[y].nunique() < 2:
        raise ValueError(f"The slope is unidentified because {y} has no variation.")
    fit = OLS(pair[x], add_constant(pair[y], has_constant="add")).fit()
    if fit.model.rank < 2 or not np.isfinite(fit.params).all():
        raise ValueError(f"The slope is unidentified. Check variation in {y}.")
    return tuple(fit.params)


def _stability(pair, spread, estimated_beta=None):
    """Period slopes are descriptive. All moments use the original spread."""
    mid = len(spread) // 2
    periods = {"Full sample": slice(None), "First half": slice(mid), "Second half": slice(mid, None)}
    rows = []
    for period, part in periods.items():
        s = spread.iloc[part]
        # Scale before squaring to avoid overflow for large but finite spreads.
        scale = s.abs().max() or 1.
        values = s / scale
        row = dict(period=period, n=len(s), mean=values.mean()*scale, sd=values.std()*scale)
        if estimated_beta is not None:
            try:
                row["beta"] = estimated_beta if period == "Full sample" else _weight(pair.iloc[part])[1]
            except TEST_ERRORS as exc:
                row["reason"] = str(exc)
        rows.append(row)
    return pd.DataFrame(rows).set_index("period")


def _cointegration(pair, level):
    x, y = pair.columns
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", CollinearityWarning)
            stat, p, critical = coint(pair[x], pair[y], trend="c", autolag="aic")
        row = _test("Engle-Granger", f"{x}, {y}", "c", stat, p, None, len(pair),
                    dict(zip(["1%", "5%", "10%"], critical, strict=True)), level)
    except (CollinearityWarning, *TEST_ERRORS) as exc:
        row = _unavailable("Engle-Granger", f"{x}, {y}", "c", exc)
    return dict(row, transformation="Levels")


def construct_spread(pair, beta, regression=("c", "c"), level=.05, breaks=(), check_spread_break=False,
                     *, prespecified=True, comparable=True, justification=""):
    """Test a fixed level spread directly, or estimate X on Y only for two plausible I(1) series."""
    beta = normalize_beta(beta)
    estimated = beta is None
    x, y = pair.columns
    diagnostics, orders = {}, {}
    result = dict(method="Engle-Granger" if estimated else "fixed", beta=beta, alpha=None,
                  diagnostics=diagnostics, orders=orders, cointegration=None,
                  spread=None, stability=None, tests=pd.DataFrame(), residuals={}, decision="Review",
                  prespecified=prespecified, justification="" if estimated else justification)
    try:
        check_grid(pair)
    except ValueError as exc:
        return dict(result, reason=str(exc))

    if x == y or np.array_equal(pair[x], pair[y]):
        return dict(result, decision="Reject", reason="Choose two distinct series.")
    concerns = [f"Investigate the suspected break in {name}." for name in pair if name in breaks]
    if estimated:
        for name, spec in zip(pair, regression, strict=True):
            evidence = diagnostics[name] = stationarity_tests(pair[name], spec, level)
            orders[name] = evidence["order"]
            if orders[name] not in ("I(0)", "I(1)"):
                concerns.append(f"{name} · {evidence['reason']}")
        if concerns:
            return dict(result, reason=" ".join(concerns))
        if orders[x] != orders[y]:
            return dict(result, decision="Reject", reason="With one I(0) and one I(1) series, the stochastic trend remains.")
        if orders[x] == "I(0)":
            return dict(result, decision="Reject", reason="Both series are I(0). Cointegration is inapplicable. "
                        "A separately justified fixed spread remains possible.")
        try:
            if np.linalg.matrix_rank(np.column_stack((np.ones(len(pair)), pair))) < 3:
                return dict(result, decision="Reject", reason="Perfect collinearity prevents a meaningful spread.")
            result["alpha"], beta = _weight(pair)
        except TEST_ERRORS as exc:
            return dict(result, reason=f"Weight estimation failed. {exc}")
        if not np.isfinite(beta) or beta == 0:
            return dict(result, decision="Reject", reason="The estimated weight must be finite and nonzero.")
    elif not comparable and not (justification or "").strip():
        return dict(result, reason="Explain the economic basis for the fixed weight.")

    s = curve(pair, beta)
    if not np.isfinite(s).all() or s.nunique() < 2:
        return dict(result, decision="Reject", reason="The spread needs finite values and nonzero variation.")

    if estimated:
        row = _cointegration(pair, level)
        result.update(cointegration=row, tests=pd.DataFrame([row]))
        if row["reject"] is None:
            decision, reason = "Review", f"Cointegration test unavailable. {row['error']}"
        elif row["reject"]:
            decision, reason = "Proceed", "Engle–Granger supports cointegration."
        else:
            decision, reason = "Reject", "There is insufficient evidence of cointegration."
    else:
        evidence = stationarity_tests(s, regression="c", level=level, test_differences=False)
        result.update(tests=evidence["tests"], residuals=evidence["residuals"])
        decision = {"I(0)": "Proceed", "Unit root": "Reject"}.get(evidence["status"], "Review")
        reason = evidence["reason"]
    stability = _stability(pair, s, beta if estimated and decision == "Proceed" else None)
    if "reason" in stability or not np.isfinite(stability[["mean", "sd"]]).all().all():
        concerns.append("A stability comparison is unavailable. Check Details.")
    if check_spread_break:
        concerns.append("Resolve the spread stability concern before modelling.")
    if not prespecified:
        concerns.append("Choices made after inspection are exploratory and need independent review.")
    if concerns and decision == "Proceed":
        decision = "Review"
    return dict(result, beta=beta, spread=s, stability=stability, decision=decision, reason=" ".join([reason, *concerns]))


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


def analyze_series(s, window=126, *, spread=False):
    """Use SD of changes for individual series and SD of levels for the spread."""
    if not spread:
        check_grid(s)
    window = _chart_window(len(s), window)
    fig, axes = plt.subplots(2 if spread else 3, 1, sharex=True, figsize=(10, 5 if spread else 6), layout="constrained")
    fig.suptitle(f"{'Spread' if spread else s.name} · Rolling window of {window} observations")
    s.plot(ax=axes[0], label="Spread" if spread else "Level", lw=.8)
    s.rolling(window).mean().plot(ax=axes[0], label="Rolling mean of levels", legend=True)
    values, label = (s, "spread levels") if spread else (s.diff(), "first differences")
    if not spread:
        values.plot(ax=axes[1], title="First differences", lw=.8)
    values.rolling(window).std().plot(ax=axes[-1], title=f"Rolling standard deviation of {label}")
    for ax in axes:
        ax.set_ylabel("bp")
    return fig


def plot_spread(s, window=126):
    return analyze_series(s, window, spread=True)


def plot_details(s, residuals, lags=30, *, pacf=False, distribution=False):
    """Use the original ADF residuals without estimating another regression."""
    change = s.diff().iloc[1:]
    series = [("Level", s), ("First difference", change)]
    series.extend((f"ADF residuals · {key.lower()}", v) for key, v in residuals.items() if v is not None)
    acf_rows = (len(series) + 1)//2
    rows = acf_rows + pacf + distribution
    fig, axes = plt.subplots(rows, 2, figsize=(11, 3*rows), squeeze=False, layout="constrained")
    panels = [("ACF", axes.flat, plot_acf, 1, {})]
    if pacf:
        panels.append(("PACF", axes[acf_rows], plot_pacf, 2, {"method": "ywm"}))
    for label, cells, plot, divisor, options in panels:
        for ax, (name, values) in zip(cells, series):
            limit = min(lags, (len(values)-1)//divisor)
            if limit > 0 and np.ptp(values) > 0:
                plot(values, ax=ax, lags=limit, title=f"{label} · {name} · {limit} lags", **options)
            else:
                ax.set_title(f"{label} unavailable for {name.lower()}")
    if len(series) == 3:
        axes[1, 1].set_visible(False)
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
