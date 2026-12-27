"""Histories, bucket diagnostics, fitted models, precision and distributions."""

from decimal import Decimal
from math import ceil
from textwrap import fill
import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import SingularMatrixWarning
from statsmodels.tsa.stattools import adfuller

import data
import models


INK = "#252b2e"
ACCENT = "#116964"
PALETTE = ("#225E91", "#B65119", "#148071", "#7853A2", "#A03C59", "#867120", "#357F99", "#5A7542")


STATIONARITY_SPECIFICATION = "ADF-AIC / KPSS-AR(1)-Bartlett-auto-v1"


def changes(series):
    """Subtract quoted levels before converting differences to floats."""
    levels = series.map(lambda value: Decimal(str(value)))
    return levels.diff().iloc[1:].astype(float)


def summary(values):
    lower, median, upper = values.quantile([.25, .5, .75], interpolation="linear")
    stats = {"Average": values.mean(), "Median": median, "25%": lower, "75%": upper,
             "Min": values.min(), "Max": values.max(), "Std. dev.": (values - median).std(ddof=1)}
    return "   ".join(f"{key} {value:.5g}" if pd.notna(value) else f"{key} —"
                      for key, value in stats.items())


def _adf(levels):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SingularMatrixWarning)
        result = adfuller(levels, regression="c", autolag="AIC", store=True, result_object=True)
    stat, p = result.statistic, result.pvalue
    if not np.isfinite([stat, p]).all():
        return None
    # A singular or perfectly fitted regression has no usable unit-root t statistic.
    fit = result.resstore.resols
    roundoff = fit.nobs * np.finfo(float).eps
    if fit.model.rank < result.lags + 2 or fit.ssr <= roundoff**2 * fit.uncentered_tss:
        return None
    return stat, result.lags, p, "", p <= .05


def _kpss_components(levels):
    """Keep the original KPSS numerator and prewhiten only for the long-run variance."""
    levels = np.asarray(levels, dtype=float)
    u = levels - levels[0]
    u -= u.mean()
    sums = np.cumsum(u)
    eta = (sums @ sums) / len(u)**2
    phi = (u[:-1] @ u[1:]) / (u[:-1] @ u[:-1])
    if not np.isfinite(phi) or phi == 1:
        raise ValueError("Undefined AR estimate or singular recolouring factor.")
    v = u[1:] - phi * u[:-1]
    v -= v.mean()
    m = len(v)

    def gamma(j):
        return (v[j:] @ v[:m-j]) / m

    q = int(m**(2/9))
    if (q + 1)**9 <= m**2:  # Floating point rounds 512**(2/9) just below 4.
        q += 1
    cov = [gamma(j) for j in range(q + 1)]
    s0 = cov[0] + 2 * sum(cov[1:])
    s1 = 2 * sum(j * cov[j] for j in range(1, q + 1))
    roundoff = m * np.finfo(float).eps
    if cov[0] <= roundoff**2 * (u @ u) / m or abs(s0) <= roundoff * cov[0]:
        raise ValueError("Degenerate AR residuals or undefined Bartlett pilot ratio.")
    bandwidth = min(m - 1, int(1.1447 * np.cbrt((s1 / s0)**2 * m)))
    cov.extend(gamma(j) for j in range(q + 1, bandwidth + 1))
    hac = cov[0] + 2 * sum((1 - j / (bandwidth + 1)) * cov[j] for j in range(1, bandwidth + 1))
    omega = hac / (1 - phi)**2
    if hac <= roundoff * cov[0] or omega <= 0 or not np.isfinite([eta, omega]).all():
        raise ValueError("Undefined KPSS long-run variance.")
    return phi, bandwidth, eta, omega


def _kpss_result(stat, bandwidth):
    """Interpolate conventional asymptotic p-values, retaining strict table bounds."""
    p = np.interp(stat, [.347, .463, .574, .739], [.10, .05, .025, .01])
    bound = ">" if stat < .347 else "<" if stat > .739 else ""
    return stat, bandwidth, p, bound, bool(stat >= .463)


def stationarity(series):
    """Test stationarity around a constant. Each test can be unavailable independently."""
    levels = np.asarray(series, dtype=float)
    if levels.ndim != 1 or len(levels) < 3 or not np.isfinite(levels).all() or levels.min() == levels.max():
        return None, None
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        try:
            adf = _adf(levels)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            adf = None
        if len(levels) < 4:
            return adf, None
        try:
            _, bandwidth, eta, omega = _kpss_components(levels)
            return adf, _kpss_result(eta / omega, bandwidth)
        except (ValueError, ArithmeticError):
            return adf, None


def joint_stationarity(adf, kpss):
    """Return evidence for stationarity (True), against it (False) or neither (None)."""
    if adf is None or kpss is None:
        return None, "Insufficient information to determine stationarity."
    return {
        (True, False): (True, "The tests provide evidence of stationarity."),
        (False, True): (False, "The tests provide evidence of nonstationarity."),
        (True, True): (None, "ADF and KPSS give conflicting results."),
        (False, False): (None, "The tests provide insufficient evidence to determine stationarity."),
    }[adf[-1], kpss[-1]]


def stationarity_gate(tests, splits, bounds):
    """Keep the statistical evidence separate from eligibility for a single equilibrium."""
    evidence, explanation = joint_stationarity(*tests)
    if bounds is None or bounds[0] >= bounds[1]:
        return evidence, "Select a period containing observations."
    if splits is None:
        return evidence, "Level break analysis is unavailable for the selected period."
    start, end = bounds
    if any(start < t < end for t in splits):
        return evidence, "Select a period within one estimated segment. This sample spans a level break."
    if evidence is True:
        return evidence, None
    if evidence is False:
        return evidence, "ADF does not reject a unit root and KPSS rejects stationarity."
    if None in tests:
        missing = [name for name, result in zip(("ADF", "KPSS"), tests) if result is None]
        return evidence, f"Unavailable test results for {' and '.join(missing)}."
    return evidence, explanation


def integration_order(levels, differences):
    if levels is True:
        return "Consistent with I(0)"
    if levels is False and differences is True:
        return "Consistent with I(1)"
    return "Inconclusive"


def _bucket_labels(series, upper):
    return np.searchsorted(np.asarray(upper)[:-1], series.iloc[:-1], side="left")


def buckets(series, count=10):
    """Group each subsequent change by its starting level. Shared edges belong on the left."""
    if count < 1:
        raise ValueError("Choose at least one bucket.")
    if len(series) < 3:
        raise ValueError("At least three observations are needed for two starting levels.")
    starts = series.iloc[:-1]
    low, high = Decimal(str(starts.min())), Decimal(str(starts.max()))
    if low == high:
        raise ValueError("All starting levels are identical.")
    # Keep quoted boundaries exact, e.g. 4.70 must not fall to the right of 4.70.
    edges = [low + (high - low) * i / count for i in range(count + 1)]
    bounds = np.array(edges, dtype=float)
    labels = _bucket_labels(series, bounds[1:])
    groups = changes(series).groupby(labels)
    table = groups.agg(count="size", drift="mean", diffusion="std").reindex(range(count))
    table["count"] = table["count"].fillna(0).astype(int)
    table["lower"], table["upper"] = bounds[:-1], bounds[1:]
    table.index = pd.Index([float((a + b) / 2) for a, b in zip(edges, edges[1:])], name="level")
    assert table["count"].sum() == len(series) - 1
    return table


def date_axis(index):
    """Label the same dates on both charts. ECharts hides collisions as the screen narrows."""
    start, end = index[0], index[-1]
    span = (end - start).days
    if span >= 6 * 365:
        freq, label = "YS", "{yyyy}"
    elif span >= 180:
        freq, label = "MS", "{MMM} {yyyy}"
    else:
        freq, label = "D", "{dd} {MMM}"
    margin = pd.Timedelta(days=span * .01 if span else 1)
    first = (start - margin).ceil("D") if span else start
    ticks = pd.date_range(first, end, freq=freq)
    dates = ticks[::ceil(len(ticks) / 10)].as_unit("ms").asi8.tolist()
    return dict(type="time", min=(start - margin).timestamp() * 1000, max=(end + margin).timestamp() * 1000,
                axisLabel=dict(customValues=dates, formatter=label, hideOverlap=True),
                axisTick=dict(customValues=dates))


def _axes(x_axis, y_label, scale=False):
    """Keep grid margins consistent so related figures line up vertically."""
    if len(y_label) > 50:
        y_label = fill(y_label, width=36)
    axis = dict(splitLine=dict(show=True, lineStyle=dict(color="#DFE5E8", width=.8)),
                axisLine=dict(onZero=False, lineStyle=dict(color="#51565A")))
    return dict(
        animation=False, useUTC=True, backgroundColor="white",
        grid=dict(left=110, right=35, top=26, bottom=55),
        xAxis={**axis, "axisLabel": dict(hideOverlap=True), **x_axis},
        yAxis=dict(**axis, type="value", scale=scale, name=y_label,
                   nameLocation="middle", nameGap=60),
    )


def chart(values, x_axis, y_label, style, *, scale=False):
    return dict(**_axes(x_axis, y_label, scale), dataset=dict(source=values.reset_index()),
                series=[dict(encode=dict(x=0, y=1), silent=True, **style)])


def change_unit(series):
    unit = series.attrs["unit"]
    return "percentage points" if unit == "%" else unit


def change_label(series, name):
    frequency = series.attrs["frequency"]
    change = f"{frequency} change in {name}" if frequency else f"Change between observations in {name}"
    return f"{change} ({change_unit(series)})"


def zero_line():
    return dict(symbol="none", z=0, label=dict(show=False), data=[dict(yAxis=0)],
                lineStyle=dict(type="solid", color="#777", width=1))


def period_stats(full, splits):
    """Each split starts the next period. Include both observed endpoints in the table."""
    rows = []
    for i, (start, end) in enumerate(zip((0, *splits), (*splits, len(full))), 1):
        segment = full.iloc[start:end]
        rows.append((i, segment.index[0].date(), segment.index[-1].date(), len(segment),
                     segment.mean(), segment.std(ddof=1)))
    return pd.DataFrame(rows, columns=["Period", "Start", "End", "Observations", "Mean", "Std. dev."])


def history(series, *, differences=None, periods=None, sample=None):
    """Keep levels on their full dates and assign each change to its ending date."""
    values = series if differences is None else differences
    label = f"{series.name} ({series.attrs['unit']})"
    line: dict = dict(type="line", showSymbol=len(values) == 1, lineStyle=dict(color="#495962", width=1.2))
    if differences is not None:
        label = change_label(series, series.name)
        line["markLine"] = zero_line()
    if periods is not None:
        marks = []
        for row in periods.itertuples():
            first, last = pd.DatetimeIndex([row.Start, row.End]).as_unit("ms").asi8
            if row.Period > 1:
                marks.append(dict(xAxis=first, lineStyle=dict(type="dashed", color="#64748b", width=1)))
            marks.append([dict(coord=[first, row.Mean]), dict(coord=[last, row.Mean])])
        line["markLine"] = dict(symbol="none", label=dict(show=False), data=marks,
                                lineStyle=dict(type="solid", color=ACCENT, width=1.5))
    if sample is not None:
        start, end = sample.index.as_unit("ms").asi8[[0, -1]]
        if start == end:
            line["markPoint"] = dict(symbol="circle", symbolSize=8, label=dict(show=False),
                                     data=[dict(coord=[start, sample.iloc[0]])])
        else:
            line["markArea"] = dict(itemStyle=dict(color=ACCENT, opacity=.09),
                                    data=[[dict(xAxis=start), dict(xAxis=end)]])
    points = pd.Series(values.to_numpy(), index=values.index.as_unit("ms").asi8, name="value")
    return chart(points, date_axis(series.index), label, line, scale=differences is None)


def _whiskers(rows, field):
    n = rows["count"]
    error = rows.diffusion / np.sqrt(n if field == "drift" else 2 * (n - 1))
    lower, upper = rows[field] - error, rows[field] + error
    bars = [dict(coords=[[x, a], [x, b]]) for x, a, b in zip(rows.index, lower, upper)]
    style = dict(type="lines", name="±1 SE", coordinateSystem="cartesian2d",
                 data=bars, silent=True, z=0, symbol="rect", symbolSize=[[7, 1], [7, 1]],
                 lineStyle=dict(color="#80868b", opacity=1))
    return style, lower, upper


def _limits(figure, values, from_zero=False):
    """Include the visible segments and error bars that ECharts ignores when scaling."""
    figure["grid"]["right"] = 60
    low, high = np.min(values), np.max(values)
    margin = .06 * (high - low or abs(high))
    if margin:
        figure["yAxis"].update(min=0 if from_zero else low - margin, max=high + margin,
                               axisLabel=dict(showMinLabel=from_zero, showMaxLabel=False))
    elif from_zero:
        figure["yAxis"]["min"] = 0


def _fitted_changes(series, table, bounds, fit):
    """Use one-step innovation SDs for level-only models and mixture SDs for GARCH."""
    if "params" not in fit:
        return [(bounds, y) for y in models.moments(fit, bounds)]

    p = fit["params"]
    x = np.linspace(*bounds, 201)
    if bounds[0] < p["m"] < bounds[1]:
        x = np.unique(np.append(x, p["m"]))  # Include the threshold kink exactly.
    change = models.expected_change(x, fit["mean"], p, fit["scale"])
    if fit["variance"] in ("constant", "quadratic"):
        sd = np.sqrt(p["omega"] + p.get("q", 0) * (x - p["m"])**2)
        return (x, change), (x, sd)

    # Total variance in each interval is E[h] + Var[a], with equal transition weights.
    labels = _bucket_labels(series, table.upper)
    groups = pd.DataFrame(dict(a=fit["change"], h=fit["h"])).groupby(labels)
    variance = groups.h.mean() + groups.a.var(ddof=0)
    keep = np.flatnonzero(table["count"] >= 2)
    return (x, change), (table.index[keep], np.sqrt(variance.loc[keep]))


def estimates(series, table, fit=None, steps=False, annual=None):
    """Show one-step changes or the annual OU coefficients on the same starting range."""
    name = series.name
    bounds = [table.lower.iloc[0], table.upper.iloc[-1]]
    axis = dict(type="value", name=fill(f"Level of {name} ({series.attrs['unit']})", width=34),
                nameLocation="middle", nameGap=34, scale=True, min=bounds[0], max=bounds[1])
    overlay = dict(z=1, lineStyle=dict(color=ACCENT, width=1.5, opacity=1))
    line = dict(type="line", showSymbol=False, **overlay)
    if annual is not None:
        drift, diffusion = models.coefficients(annual, bounds)
        levels = pd.Index(bounds, name="level")
        unit = change_unit(series)
        f = chart(pd.Series(drift, levels, name="drift"), axis, f"Drift ({unit} per year)", line)
        g = chart(pd.Series(diffusion, levels, name="diffusion"), axis, f"Diffusion ({unit} per √year)", line)
        f["series"][0]["markLine"] = zero_line()
        _limits(f, [0, *drift])
        _limits(g, diffusion)
        yield f, "The fitted drift is zero at the long-run mean."
        yield g, "Instantaneous volatility is constant across starting levels."
        return

    fitted = _fitted_changes(series, table, bounds, fit) if fit is not None else None
    garch = fit is not None and fit.get("variance") in ("garch", "combined")
    change = change_label(series, name)
    diamond = dict(type="scatter", symbol="diamond", symbolSize=10, itemStyle=dict(color="#454545"),
                   label=dict(show=True, position="right", distance=3, offset=[0, -9], formatter="n={@count}",
                              color="#454545", textBorderColor="white", textBorderWidth=3),
                   labelLayout=dict(hideOverlap=True))
    repeated = table[table["count"] >= 2]
    for i, (field, prefix) in enumerate([("drift", "Average"), ("diffusion", "Standard deviation of")]):
        label = f"{prefix} {change[0].lower() + change[1:]}"
        supported = table.dropna(subset=[field])
        figure = chart(supported[[field, "count"]], axis, label, diamond)
        extent = [[0], supported[field]]
        if fitted is not None:
            levels, values = fitted[i]
            style = line
            if field == "diffusion" and garch and len(levels):
                label = "Fitted SD by starting interval"
                style = dict(type="scatter", name=label, symbol="circle", symbolSize=13,
                             itemStyle=dict(color="transparent", borderColor=ACCENT, borderWidth=2))
                figure["legend"] = dict(data=[label], selectedMode=False, top=0)
            if len(levels):
                points = [[x, y] for x, y in zip(levels, values)]
                figure["series"].append(dict(silent=True, data=points, **style))
                extent.append(values)
        elif steps and not supported.empty:
            rows = supported[["lower", "upper", field]].itertuples(index=False)
            segments = [dict(coords=[[a, y], [b, y]]) for a, b, y in rows]
            figure["series"].append(dict(type="lines", coordinateSystem="cartesian2d", data=segments,
                                         silent=True, **overlay))

        if field == "drift":
            caption = "Each diamond pools changes starting in one interval."
            if fit is not None:
                caption += " The line shows the model value at each starting level."
            elif steps:
                caption = "Steps and diamonds use the same observations. Their agreement gives no independent evidence of fit."
            figure["series"][0]["markLine"] = zero_line()
        else:
            caption = "Each standard deviation requires at least two observations."
            if garch and not repeated.empty:
                caption += " Circles combine variance forecasts before each move with the variation in expected changes."
            if len(table) > 1:
                counts = table["count"]
                caption += f" Lowest bucket · n={counts.iloc[0]:,}. Highest bucket · n={counts.iloc[-1]:,}."

        if not repeated.empty:
            bars, lower, upper = _whiskers(repeated, field)
            figure["series"].append(bars)
            extent.extend((lower, upper))
            if field == "drift":
                caption += (" Whiskers show ±1 SE, assuming independent changes. "
                            "Serial dependence can affect this approximation.")
            else:
                caption += (" Whiskers show approximately ±1 SE, assuming independent, normally distributed changes "
                            "within each interval. Heavy tails and volatility clustering can affect accuracy.")

        _limits(figure, np.concatenate(extent), from_zero=field == "diffusion")
        yield figure, caption


def histogram(values, observed, label):
    """Count refitted estimates in equal-width intervals and mark the original estimate."""
    try:
        counts, edges = np.histogram(values, bins="sturges")
    except ValueError:
        # Adjacent floating-point values may leave no room for an interior boundary.
        edges = [np.nextafter(min(values), -np.inf), np.nextafter(max(values), np.inf)]
        counts, edges = np.histogram(values, bins=edges)
    midpoints = pd.Index((edges[:-1] + edges[1:]) / 2, name="midpoint")
    axis = dict(type="value", name=label, nameLocation="middle", nameGap=34,
                min=min(edges[0], observed), max=max(edges[-1], observed),
                axisLabel=dict(hideOverlap=True, showMinLabel=False, showMaxLabel=False))
    # ECharts otherwise rounds the marker coordinate to two decimal places.
    marker = dict(symbol="none", precision=-1, data=[dict(xAxis=observed)], label=dict(formatter="Observed"),
                  lineStyle=dict(type="dashed", color="#27333d", width=2))
    bars = dict(type="bar", barWidth="100%", itemStyle=dict(color="#a9b5b5"), markLine=marker)
    figure = chart(pd.Series(counts, index=midpoints, name="count"), axis, "Valid refits", bars)
    figure["yAxis"].update(min=0, minInterval=1)
    return figure


def _lines(values, x_label, y_label, dashed=()):
    """Line comparisons with the same axes and legend as the density chart."""
    axis = dict(type="value" if x_label else "time", scale=True, name=x_label,
                nameLocation="middle", nameGap=34)
    if not x_label:
        axis = date_axis(values.index)
        values = values.set_axis(values.index.as_unit("ms").asi8)
    figure = _axes(axis, y_label, scale=True)
    lines = [dict(type="line", name=name, encode=dict(x=0, y=i), showSymbol=False,
                  lineStyle=dict(width=1.6, type="dashed" if name in dashed else "solid"))
             for i, name in enumerate(values.columns, 1)]
    figure["grid"]["top"] = 52
    figure.update(dataset=dict(source=values.reset_index()), series=lines,
                  legend=dict(type="scroll", top=0, data=list(values.columns)),
                  color=[INK, ACCENT, ACCENT, "#51565a", "#838c90", "#474e53"])
    return figure


def _point(x, y, color=ACCENT, name="Latest"):
    return dict(symbol="circle", symbolSize=10, label=dict(show=False),
                itemStyle=dict(color=color, borderColor="white", borderWidth=1.5),
                data=[dict(name=name, coord=[x, y])])


def _series_index(name, position):
    """Keep a factor's colour and line pattern when displayed alone or on a second axis."""
    label, _, number = str(name).partition(" ")
    return int(number) - 1 if label == "Factor" and number.isdecimal() else position


def timeline(values, label, right=None, *, selected=None):
    """Compare raw levels on one time axis. The final series may have a separate scale."""
    styles = [_series_index(c, i) for i, c in enumerate(values.columns)]
    if right:
        names = [f"{c} ({'right' if i == len(values.columns)-1 else 'left'})"
                 for i, c in enumerate(values.columns)]
        values = values.set_axis(names, axis=1)
    figure = _lines(values, "", label)
    figure["grid"].update(left=76, right=76 if right else 28, top=42)
    figure["xAxis"].update(name="Date", nameLocation="middle", nameGap=32)
    figure["yAxis"].update(nameGap=50, scale=bool(right) and len(values.columns) == 2)
    if right:
        axis = figure["yAxis"]
        figure["yAxis"] = [axis, dict(axis, name=right, position="right", splitLine=dict(show=False))]
    if len(values.columns) == 1:
        figure.pop("legend")
        figure["grid"]["top"] = 16
    figure["series"][0]["markLine"] = zero_line()
    point = values.iloc[-1] if selected is None else values.loc[selected]
    for i, line in enumerate(figure["series"]):
        line["yAxisIndex"] = int(bool(right) and i == len(values.columns)-1)
        color = INK if right and len(values.columns) == 2 and i == 0 else PALETTE[styles[i] % len(PALETTE)]
        line["itemStyle"] = dict(color=color)
        line["lineStyle"].update(color=color, width=1.7, type=("solid", "dashed", "dotted")[styles[i] % 3])
        y = point.iloc[i]
        if pd.notna(y):
            x = point.name.timestamp() * 1000
            line["markPoint"] = _point(x, y, color) if selected is None else _point(x, y, PALETTE[1], "Selected")
    figure.update(tooltip=dict(trigger="axis", confine=True))
    return figure


def observed_curve(years, yields, tenors):
    """Use actual maturities for horizontal distance and mark only observed yields."""
    points = pd.DataFrame({"Years": years, "Yield": yields, "Tenor": tenors}).sort_values("Years")
    axis = dict(type="value", scale=True, name="Maturity (years)", nameLocation="middle", nameGap=32)
    figure = _axes(axis, "Yield (%)", scale=True)
    figure["grid"].update(left=76, right=30, top=30)
    line = dict(type="line", encode=dict(x=0, y=1), smooth=False, showSymbol=True, symbol="circle",
                symbolSize=7, itemStyle=dict(color=PALETTE[0]), lineStyle=dict(width=1.8),
                label=dict(show=True, position="top", distance=9, formatter="{@Tenor}", color=INK),
                labelLayout=dict(hideOverlap=True))
    figure.update(dataset=dict(source=points.reset_index(drop=True)), series=[line],
                  tooltip=dict(trigger="item", confine=True, formatter="{@Tenor} · {@Yield}%"))
    return figure


def profile(values, axis, label, bars=True):
    """Show sensitivities, residuals or observed and reconstructed curves in panel order."""
    figure = _lines(values, axis, label)
    figure["grid"].update(left=76, right=24, top=44)
    figure["xAxis"].update(type="category", axisLabel=dict(hideOverlap=True), splitLine=dict(show=False))
    figure["yAxis"].update(scale=not bars, nameGap=50)
    colors = [PALETTE[_series_index(c, i) % len(PALETTE)] for i, c in enumerate(values.columns)]
    figure.update(color=colors, tooltip=dict(trigger="axis", confine=True))
    if len(values.columns) == 1:
        figure.pop("legend")
        figure["grid"]["top"] = 16
    if bars:
        for line in figure["series"]:
            line.update(type="bar", barGap="5%", barMaxWidth=85,
                        itemStyle=dict(borderColor=INK, borderWidth=.4))
        figure["series"][0]["markLine"] = zero_line()
    else:
        for line, style, marker in zip(figure["series"], ("solid", "dashed"), ("circle", "emptyDiamond")):
            line.update(showSymbol=True, symbol=marker, symbolSize=8, lineStyle=dict(type=style, width=2))
        _limits(figure, values.to_numpy())
    return figure


def scatter(x, y, xlabel, ylabel, fit=None, limits=None, *, xlimits=None, recent=None):
    """Label instruments directly and show observation dates on hover."""
    figure = _axes(dict(type="value", scale=True, name=xlabel, nameLocation="middle", nameGap=30),
                   ylabel, scale=True)
    figure["grid"].update(left=72, right=24, top=18, bottom=48)
    figure["yAxis"]["nameGap"] = 48
    for axis, bounds in (("xAxis", xlimits), ("yAxis", limits)):
        if bounds:
            figure[axis].update(min=bounds[0], max=bounds[1],
                                axisLabel=dict(showMinLabel=False, showMaxLabel=False, hideOverlap=True))
    dated = isinstance(x.index, pd.DatetimeIndex)
    labels = x.index.strftime("%Y-%m-%d") if dated else x.index
    if xlabel == ylabel:
        xlabel = f"X · {xlabel}"
    frame = pd.DataFrame({"Label": labels, xlabel: x.to_numpy(), ylabel: y.to_numpy()})
    points: dict = dict(type="scatter", symbol="diamond", symbolSize=6, color="#5b6265",
                        encode=dict(x=1, y=2, itemName=0, tooltip=[0, 1, 2]))
    figure.update(dataset=dict(source=frame), series=[points], tooltip=dict(trigger="item", confine=True))
    if dated and (fit is None or recent is not None):
        points["encode"]["tooltip"] = [1, 2]  # The date is already the item name.
    elif fit is None:
        points.update(label=dict(show=True, formatter="{b}", position="top"), labelLayout=dict(hideOverlap=True))
    if fit is not None:
        ends = [[a, fit["intercept"] + fit["slope"] * a] for a in (x.min(), x.max())]
        figure["series"].append(dict(type="line", data=ends, showSymbol=False, color=INK,
                                     lineStyle=dict(width=1.5), silent=True))
    if fit is not None or recent is not None:
        points["markPoint"] = _point(x.iloc[-1], y.iloc[-1])
    if recent is not None:
        points["markPoint"].update(silent=True, symbolSize=13,
                                   itemStyle=dict(color="transparent", borderColor=INK, borderWidth=2))
        frame["Recent"] = x.index.isin(recent).astype(int)
        figure["visualMap"] = dict(type="piecewise", show=False, seriesIndex=0, dimension=3,
                                   pieces=[dict(value=0, color="#89939e"), dict(value=1, color=ACCENT)])
    return figure


def conditional_path(series, frame, clock):
    """Align the past and future at step zero, leaving absent calendar periods empty."""
    dates = series.index
    if series.attrs["frequency"] == "Daily":
        steps = ((dates - dates[-1]).days if (dates.day_of_week >= 5).any() else
                 np.busday_count(dates[-1].date(), dates.to_numpy(dtype="datetime64[D]")))
    else:
        steps = dates.to_period(data.PERIOD[series.attrs["frequency"]]).asi8
        steps = steps - steps[-1]
    frame = frame.reindex(range(int(steps[0]), len(frame)))
    frame.insert(0, "History", series.set_axis(steps))
    figure = _lines(frame, f"Steps from entry ({clock})", f"Level ({series.attrs['unit']})",
                    dashed=["−2 SD", "+2 SD"])
    figure["color"] = [INK, ACCENT, "#677174", "#677174", "#494f50"]
    figure["tooltip"] = dict(trigger="axis", confine=True)
    lines = figure["series"]
    lines[0]["markLine"] = dict(symbol="none", data=[dict(xAxis=0)], lineStyle=dict(color=INK, width=1),
                                label=dict(formatter="Entry", position="insideEndTop"))
    lines[1]["lineStyle"]["width"] = 2.5
    if "Observed" in frame:
        lines[-1].update(showSymbol=True, symbolSize=4, symbol="diamond")
    return figure


def reference_label(fit):
    return {"linear": "Long-run mean", "threshold": "Zero-drift level"}.get(
        fit.get("mean", "linear"), "Stationary centre")


def distance_chart(series, fit):
    starts = series.to_numpy()[:-1]
    distance = models.reference(fit) - starts
    grid = np.linspace(starts.min(), starts.max(), 401)
    if "params" in fit:
        fitted = models.expected_change(grid, fit["mean"], fit["params"], fit["scale"])
    else:
        fitted = models.moments(fit, grid)[0]
    axis = dict(type="value", name=f"{reference_label(fit)} minus starting level ({change_unit(series)})",
                nameLocation="middle", nameGap=34, scale=True)
    points = pd.Series(np.diff(series), index=pd.Index(distance, name="distance"), name="change")
    figure = chart(points, axis, f"Next change ({change_unit(series)})",
                   dict(type="scatter", symbolSize=4, itemStyle=dict(color="#495962", opacity=.4)))
    figure["series"].append(dict(type="line", showSymbol=False, lineStyle=dict(color=ACCENT, width=2),
                                 data=np.column_stack((models.reference(fit) - grid, fitted)).tolist()))
    return figure


def strategy_chart(result, row, entry, clock, unit):
    mean, sd = result["mean"], result["sd"]
    curves = {"Expected level": np.r_[entry, mean], "+2 SD": np.r_[entry, mean + 2*sd],
              "−2 SD": np.r_[entry, mean - 2*sd], "Entry": entry}
    if row["target"] is not None:
        curves["Target"] = row["target"]
    if row["moving"]:
        curves["Moving stop"] = np.r_[np.nan, result["band"]]
    elif row["stop"] is not None:
        curves["Stop"] = row["stop"]
    return _lines(pd.DataFrame(curves), clock.capitalize(), f"Level ({unit})", ("+2 SD", "−2 SD", "Entry"))


def sharpe_chart(steps, ratios, clock):
    frame = pd.DataFrame({"Holding period": ratios["sharpe"], "Annualized": ratios["annualized_sharpe"]},
                         index=pd.Index(steps, name="steps"))
    return _lines(frame, clock.capitalize(), "Signed Sharpe ratio")


def terminal_chart(samples, curve, kde, unit):
    """Normalized terminal histogram and KDE, with an exact density if available."""
    height, edges = np.histogram(samples, bins="sturges", density=True)
    axis = dict(type="value", name=f"Future level ({unit})", nameLocation="middle", nameGap=34, scale=True)
    values = pd.Series(height, index=(edges[:-1] + edges[1:]) / 2, name="density")
    figure = chart(values, axis, "Probability density",
                   dict(type="bar", barWidth="100%", name="Terminal draws", itemStyle=dict(color="#c9d1d1")))
    for name, points, color in (("Exact density", curve, INK), ("KDE", kde, ACCENT)):
        if points is not None:
            figure["series"].append(dict(type="line", name=name, showSymbol=False, lineStyle=dict(color=color),
                                         data=np.column_stack(points).tolist()))
    figure["legend"] = dict(type="scroll", top=0)
    figure["grid"]["top"] = 52
    return figure


def densities(curves, current, unit):
    """Plot the density coordinates shared with the terminal detail chart."""
    points, lines = {}, []
    low = high = current
    for name, (level, density) in curves.items():
        if not np.isfinite([level, density]).all() or np.any(np.diff(level) <= 0):
            raise ValueError(f"The {name} density exceeds the available numerical precision.")
        low, high = min(low, level[0]), max(high, level[-1])
        x, y = f"{name} level", f"{name} density"
        points[x], points[y] = pd.Series(level), pd.Series(density)
        style = dict(width=1.6, type=("solid", "dashed", "dotted")[len(lines) % 3])
        if name in ("Unconditional", "Stationary"):
            style = dict(width=2, type="dashed")
        lines.append(dict(type="line", name=name, encode=dict(x=x, y=y), lineStyle=style,
                          showSymbol=False, symbol="none"))

    # A separate, invisible series keeps the marker when any curve is hidden.
    marker = dict(symbol="none", precision=-1, data=[dict(xAxis=current)], label=dict(formatter="Current"),
                  lineStyle=dict(color="#80868b", type="solid", width=2))
    lines.append(dict(type="scatter", data=[], silent=True, symbol="none", markLine=marker))
    margin = .01 * (high - low)
    axis = dict(type="value", name=f"Future level ({unit})", nameLocation="middle", nameGap=34,
                scale=True, min=low - margin, max=high + margin,
                axisLabel=dict(hideOverlap=True, showMinLabel=False, showMaxLabel=False))
    figure = _axes(axis, "Probability density")
    figure["grid"]["top"] = 58
    figure["yAxis"]["min"] = 0
    figure.update(dataset=dict(source=pd.DataFrame(points)), series=lines,
                  legend=dict(type="scroll", top=0, data=list(curves), selectedMode="multiple",
                              pageButtonPosition="start", itemWidth=22, itemStyle=dict(opacity=0)),
                  color=[INK, ACCENT, "#7b8387", "#434d55"])
    return figure


def passage_chart(results, horizon, unit, cumulative=False):
    """Plot marginal hitting times, keeping censored paths in the histogram denominator."""
    axis = dict(type="value", name=f"First passage time ({unit})", nameLocation="middle", nameGap=34,
                min=0, max=horizon, axisLabel=dict(hideOverlap=True))
    discrete = any(result["mass"] is not None for result in results.values())
    if discrete:
        axis["minInterval"] = 1
    label = "Probability mass (%)" if discrete else "Probability density"
    figure = _axes(axis, "Cumulative probability (%)" if cumulative else label)
    figure["grid"]["top"] = 48
    figure["yAxis"]["min"] = 0
    datasets, series = [], []
    if cumulative:
        figure["yAxis"]["max"] = 100
    elif not discrete:
        # A jump at entry is a point mass. Only positive first passage times belong in a histogram.
        observed = [(name, r) for name, r in results.items() if r["cdf"][1][-1] > r["cdf"][1][0]]
        if len(observed) == 1:
            name, result = observed[0]
            times = result["times"]
            hits = times[np.isfinite(times) & (times > 0)]
            counts, edges = np.histogram(hits, bins=ceil(2 * np.cbrt(len(hits))), range=(0, horizon))
            density = counts / (len(times) * np.diff(edges))
            samples = pd.DataFrame(dict(time=(edges[:-1] + edges[1:]) / 2, density=density))
            datasets.append(dict(source=samples))
            label = "Histogram" if result["density"] is not None else f"{name} histogram"
            series.append(dict(type="bar", name=label, datasetIndex=0, barWidth="100%", itemStyle=dict(color="#bcc6c6")))

    styles = [(INK, "solid", "circle"), (ACCENT, "dashed", "diamond"), ("#7b8387", "dotted", "triangle")]
    for (name, result), (color, style, marker) in zip(results.items(), styles):
        if discrete and not cumulative:
            dates, mass = result["mass"]
            if len(dates):
                samples = pd.DataFrame(dict(time=dates, probability=100 * mass))
                series.append(dict(type="scatter", name=name, datasetIndex=len(datasets), symbol=marker,
                                   symbolSize=8, clip=False, itemStyle=dict(color=color)))
                datasets.append(dict(source=samples))
            continue
        curve = result["cdf" if cumulative else "density"]
        if curve is None:
            continue
        x, y = curve
        samples = pd.DataFrame(dict(time=x, probability=100 * y) if cumulative else dict(time=x, density=y))
        series.append(dict(type="line", name=name, datasetIndex=len(datasets), step="end" if cumulative else False,
                           showSymbol=False, symbol="none", itemStyle=dict(color=color),
                           lineStyle=dict(width=1.7, type=style)))
        datasets.append(dict(source=samples))
    if not series:
        return None
    if len(results) == 1 and not cumulative:
        result = next(iter(results.values()))
        if result.get("fraction") == 1 and result.get("mean", 0) > 0:
            mean = result["mean"]
            series[-1]["markLine"] = dict(symbol="none", data=[dict(xAxis=mean)],
                lineStyle=dict(color=ACCENT, type="solid", width=1.5),
                label=dict(formatter=f"Mean {mean:.3g}", position="insideEndTop"))
    figure["tooltip"] = dict(trigger="axis", confine=True)
    figure.update(dataset=datasets, series=series, legend=dict(type="scroll", top=0, pageButtonPosition="start"))
    return figure
