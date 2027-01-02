"""Histories, bucket diagnostics, OU estimates, precision and distributions."""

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
import pca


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


def level_tests(series, *, issue_frequency=None):
    """Keep the original test pair and its joint interpretation for screening and inspection."""
    levels = (None, None)
    try:
        if issue_frequency is not None:
            series = pca.issue_sample(series, issue_frequency)
            if len(series) == 1:
                raise ValueError("Only one independent observation.")
            if series.min() == series.max():
                raise ValueError("The yield residual is constant.")
        levels = stationarity(series)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return dict(levels=levels, evidence=None, label="Unavailable", reason=str(exc))
    evidence, reason = joint_stationarity(*levels)
    if None in levels:
        missing = [name for name, result in zip(("ADF", "KPSS"), levels) if result is None]
        label, reason = "Unavailable", f"Unavailable test results for {' and '.join(missing)}."
    elif evidence is False:
        label, reason = "Fail", "ADF does not reject a unit root and KPSS rejects stationarity."
    elif evidence is True:
        label, reason = "Pass", None
    else:
        label = "Inconclusive"
    return dict(levels=levels, evidence=evidence, label=label, reason=reason)


def integration_order(levels, differences):
    if levels is True:
        return "Consistent with I(0)"
    if levels is False and differences is True:
        return "Consistent with I(1)"
    return "Inconclusive"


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
    labels = np.searchsorted(bounds[1:-1], starts, side="left")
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


def issue_scatter(bonds, field, ylabel):
    """One maturity axis for observed issue yields and both measures of price residual."""
    axis = dict(type="time", name="Maturity date", nameLocation="middle", nameGap=32,
                axisLabel=dict(formatter="{MMM} {yyyy}", hideOverlap=True))
    figure = _axes(axis, ylabel, scale=True)
    values = bonds[field] * (100 if field == "ytm" else 1)
    # Keep identifiers and contractual dates as text in the tooltip, independent of browser timezone.
    points = [dict(value=[d.value // 1_000_000, y],
                   name=f"{issue} · {coupon:g}% · {d:%Y-%m-%d} · {ylabel} {y}")
              for d, y, issue, coupon in zip(bonds.maturity_date, values, bonds.issue_id, bonds.coupon_pct)]
    series = dict(type="scatter", data=points, symbol="diamond", symbolSize=10,
                  itemStyle=dict(color=ACCENT))
    if field != "ytm":
        series["markLine"] = zero_line()
        figure["yAxis"]["scale"] = False
    figure.update(series=[series], tooltip=dict(trigger="item", confine=True, formatter="{b}"))
    return figure


def zero_line():
    return dict(symbol="none", z=0, label=dict(show=False), data=[dict(yAxis=0)],
                lineStyle=dict(type="solid", color="#777", width=1))


def history(series, *, differences=None):
    """Keep levels on their full dates and assign each change to its ending date."""
    values = series if differences is None else differences
    label = f"{series.name} ({series.attrs['unit']})"
    line: dict = dict(type="line", showSymbol=len(values) == 1, lineStyle=dict(color="#495962", width=1.2))
    if differences is not None:
        label = change_label(series, series.name)
        line["markLine"] = zero_line()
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


def estimates(series, table, fit=None):
    """Compare bucket estimates with the fitted OU moments over one observation interval."""
    name = series.name
    bounds = [table.lower.iloc[0], table.upper.iloc[-1]]
    axis = dict(type="value", name=fill(f"Level of {name} ({series.attrs['unit']})", width=34),
                nameLocation="middle", nameGap=34, scale=True, min=bounds[0], max=bounds[1],
                axisLabel=dict(hideOverlap=True, showMinLabel=False, showMaxLabel=False))
    fitted = models.moments(fit, bounds) if fit is not None else None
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
            points = [[x, y] for x, y in zip(bounds, fitted[i])]
            figure["series"].append(dict(type="line", data=points, silent=True, showSymbol=False, z=1,
                                         lineStyle=dict(color=ACCENT, width=1.5)))
            extent.append(fitted[i])

        if field == "drift":
            caption = "Each diamond pools changes starting in one interval."
            if fit is not None:
                caption += " The line shows the expected change under OU."
            figure["series"][0]["markLine"] = zero_line()
        else:
            caption = "Each standard deviation requires at least two observations."
            if fit is not None:
                caption += " The line shows the OU innovation standard deviation."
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


def observed_curve(years, yields, tenors, ylabel):
    """Use actual maturities for horizontal distance and mark only observed yields."""
    points = pd.DataFrame({"Years": years, "Yield": yields, "Tenor": tenors}).sort_values("Years")
    axis = dict(type="value", scale=True, name="Maturity (years)", nameLocation="middle", nameGap=32)
    figure = _axes(axis, ylabel, scale=True)
    figure["grid"].update(left=76, right=30, top=30)
    line = dict(type="line", encode=dict(x=0, y=1), smooth=False, showSymbol=True, symbol="circle",
                symbolSize=7, itemStyle=dict(color=PALETTE[0]), lineStyle=dict(width=1.8),
                label=dict(show=True, position="top", distance=9, formatter="{@Tenor}", color=INK),
                labelLayout=dict(hideOverlap=True))
    figure.update(dataset=dict(source=points.reset_index(drop=True)), series=[line],
                  tooltip=dict(trigger="item", confine=True, formatter="{@Tenor} · {@Yield}%"))
    return figure


def yield_comparison(values, ylabel):
    """Keep maturity spacing and missing nodes in the two quoted yield series."""
    points = values.sort_index().rename_axis("Years").reset_index()
    axis = dict(type="value", scale=True, name="Maturity (years)", nameLocation="middle", nameGap=32)
    figure = _axes(axis, ylabel, scale=True)
    figure["grid"].update(left=76, right=30, top=46 if len(values.columns) > 1 else 20)
    lines = []
    for name in values:
        external = name == "External"
        lines.append(dict(name=name, type="line", encode=dict(x="Years", y=name), connectNulls=False,
                          smooth=False, symbol="diamond" if external else "circle", symbolSize=8,
                          itemStyle=dict(color=PALETTE[int(external)]),
                          lineStyle=dict(type="dashed" if external else "solid", width=2),
                          tooltip=dict(formatter=f"{name} · {{@Years}}Y · {{@{name}}}%")))
    if len(lines) > 1:
        figure["legend"] = dict(top=2)
    figure.update(dataset=dict(source=points), series=lines, tooltip=dict(trigger="item", confine=True))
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
        _limits(figure, values.stack().dropna().to_numpy())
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


def conditional_path(series, frame, clock, mu, horizons=None, pnl=None):
    """Align the past and future at step zero and retain fractional forecast horizons."""
    dates = series.index
    if series.attrs["frequency"] == "Daily":
        steps = ((dates - dates[-1]).days if (dates.day_of_week >= 5).any() else
                 np.busday_count(dates[-1].date(), dates.to_numpy(dtype="datetime64[D]")))
    else:
        steps = dates.to_period(data.PERIOD[series.attrs["frequency"]]).asi8
        steps = steps - steps[-1]
    frame = frame.reindex(np.r_[np.arange(steps[0], 0), frame.index])
    frame.insert(0, "History", series.set_axis(steps))
    frame["Long-run mean"] = mu
    figure = _lines(frame, f"Steps from entry ({clock})", f"Level ({series.attrs['unit']})",
                    dashed=["−2 SD", "+2 SD"])
    figure["color"] = [INK, ACCENT, "#677174", "#677174", "#494f50", "#494f50"]
    figure["tooltip"] = dict(trigger="axis", confine=True)
    lines = figure["series"]
    lines[0]["markLine"] = dict(symbol="none", data=[dict(xAxis=0)], lineStyle=dict(color=INK, width=1),
                                label=dict(formatter=f"Entry {dates[-1]:%Y-%m-%d}", position="insideEndTop"))
    lines[1]["name"] = figure["legend"]["data"][1] = "Conditional expectation"
    lines[1]["lineStyle"]["width"] = 2.5
    lines[-1]["lineStyle"]["type"] = "dotted"
    if "Observed" in frame:
        # Fractional forecasts are not missing quotes. Only gaps at observation dates break this line.
        observed = frame["Observed"].reindex(range(int(frame.index[-1]) + 1))
        points = [[i, y if pd.notna(y) else None] for i, y in observed.items()]
        lines[-2].update(data=points, encode=dict(x=0, y=1), showSymbol=True, symbolSize=4, symbol="diamond")
    if horizons is not None:
        # Keep hover fields out of the plotted series. The overlay has a separate, integer-only grid.
        if "Observed" in frame:
            lines[-2]["tooltip"] = dict(show=False)
        unit, change = series.attrs["unit"], change_unit(series)
        tips = {n: f"{date:%Y-%m-%d}\nObserved level  {x:.6g} {unit}"
                for n, date, x in zip(steps, dates, series)}
        future = frame.loc[frame.index > 0, ["Mean", "−2 SD", "+2 SD"]]
        for i, (n, mean, lower, upper) in enumerate(future.itertuples(name=None)):
            fields = [f"Horizon  {horizons[n]}", f"Expected level  {mean:.6g} {unit}"]
            if pnl:
                fields.append(f"Expected gross P&L  {pnl['expected'][i]:+z.6g} {change}")
            fields.extend([f"Lower band (−2 SD)  {lower:.6g} {unit}", f"Upper band (+2 SD)  {upper:.6g} {unit}"])
            if pnl:
                fields.append(f"Gross P&L at adverse band  {pnl['at_band'][i]:+z.6g} {change}")
            if "Observed" in frame and pd.notna(frame.at[n, "Observed"]):
                fields.append(f"Observed level  {frame.at[n, 'Observed']:.6g} {unit}")
            tips[n] = "\n".join(fields)
        figure["dataset"]["source"]["Hover"] = frame.index.map(tips).fillna("")
        figure["tooltip"].update(formatter="{@Hover}", extraCssText="white-space:pre")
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


def densities(curves, current, unit):
    """Compare exact conditional and unconditional densities with the entry level."""
    styles = {
        "1W": (PALETTE[0], "solid"), "2W": (PALETTE[1], "solid"),
        "1M": (PALETTE[2], "solid"), "2M": (PALETTE[3], "solid"),
        "3M": (PALETTE[0], [7, 5]), "6M": (PALETTE[1], [10, 5]),
        "9M": (PALETTE[2], [6, 6]), "1Y": (PALETTE[3], [4, 6]),
        "Unconditional": (INK, "dashed"),
    }
    points, lines = {}, []
    low = high = current
    for name, (level, density) in curves.items():
        if not np.isfinite([level, density]).all() or np.any(np.diff(level) <= 0):
            raise ValueError(f"The {name} density exceeds the available numerical precision.")
        low, high = min(low, level[0]), max(high, level[-1])
        x, y = f"{name} level", f"{name} density"
        points[x], points[y] = pd.Series(level), pd.Series(density)
        color, stroke = styles.get(name, (PALETTE[4], "dotted"))
        reference = name == "Unconditional"
        lines.append(dict(type="line", name=name, encode=dict(x=x, y=y), z=1 if reference else 2,
                          lineStyle=dict(color=color, width=2.8 if reference else 2, type=stroke),
                          itemStyle=dict(color=color), showSymbol=False, symbol="none"))

    # A separate, invisible series keeps the marker when any curve is hidden.
    marker = dict(symbol="none", z=6, precision=-1, data=[dict(xAxis=current)], label=dict(formatter="Current"),
                  lineStyle=dict(color="#80868b", type="solid", width=2))
    lines.append(dict(type="scatter", data=[], silent=True, symbol="none", markLine=marker))
    margin = .01 * (high - low)
    axis = dict(type="value", name=f"Future level ({unit})", nameLocation="middle", nameGap=34,
                scale=True, min=low - margin, max=high + margin,
                axisLabel=dict(hideOverlap=True, showMinLabel=False, showMaxLabel=False))
    figure = _axes(axis, "Probability density")
    figure["grid"]["top"] = 58
    figure["yAxis"]["min"] = 0
    figure.update(dataset=dict(source=pd.DataFrame(points)), series=lines, tooltip=dict(trigger="axis", confine=True),
                  legend=dict(type="scroll", top=0, data=list(curves), selectedMode="multiple",
                              pageButtonPosition="start", itemWidth=28, itemStyle=dict(opacity=0),
                              lineStyle=dict(width="inherit")))
    return figure


def passage_chart(results, horizon, unit, cumulative=False):
    """Plot marginal hitting times, keeping censored paths in the histogram denominator."""
    styles = {
        "Long-run mean": (PALETTE[0], "solid", "circle"),
        "Target": (PALETTE[2], "dashed", "diamond"),
        "Stop": (PALETTE[4], "dotted", "triangle"),
        "Zero residual": (PALETTE[3], [9, 4, 2, 4], "rect"),
    }
    single = len(results) == 1
    entry = single and next(iter(results.values()))["cdf"][1][0] == 1
    discrete = any(result["mass"] is not None for result in results.values())
    density = not (cumulative or discrete or entry)
    axis = dict(type="value", name=f"Elapsed time ({unit})", nameLocation="middle", nameGap=34,
                min=0, max=horizon, axisPointer=dict(label=dict(formatter="%.4g")))
    if discrete:
        axis["minInterval"] = 1
    label = "Probability density" if density else "Probability mass (%)"
    figure = _axes(axis, "Cumulative probability (%)" if cumulative else label)
    figure["grid"]["top"] = 56
    figure["yAxis"]["min"] = 0
    if cumulative or entry:
        figure["yAxis"]["max"] = 100
    datasets, series = [], []
    for name, result in results.items():
        color, style, marker = styles[name.split(" / ")[0]]
        if density and single:
            times = result["times"]
            hits = times[np.isfinite(times) & (times > 0)]
            if not len(hits):
                continue
            counts, edges = np.histogram(hits, bins=ceil(2 * np.cbrt(len(hits))), range=(0, horizon))
            samples = dict(time=(edges[:-1] + edges[1:]) / 2, density=counts / (len(times) * np.diff(edges)))
            datasets.append(dict(source=pd.DataFrame(samples)))
            label = "Histogram" if result["density"] is not None else f"{name} histogram"
            series.append(dict(type="bar", name=label, datasetIndex=0, barWidth="100%",
                               itemStyle=dict(color=color, opacity=.22)))
        if not (cumulative or density):
            x, y = result["mass"] if discrete else ([0], np.array([1.]))
            if not len(x):
                continue
            layer = (dict(type="bar", barMaxWidth=22) if single else
                     dict(type="scatter", symbol=marker, symbolSize=8, clip=False))
        else:
            curve = result["cdf" if cumulative else "density"]
            if curve is None:
                continue
            x, y = curve
            step = "end" if cumulative and not result.get("analytic") else False
            layer = dict(type="line", step=step, showSymbol=False, symbol="none",
                         lineStyle=dict(width=2, color=color, type=style))
        series.append(dict(**layer, name=name, datasetIndex=len(datasets), itemStyle=dict(color=color)))
        samples = dict(time=x, density=y) if density else dict(time=x, probability=100 * y)
        datasets.append(dict(source=pd.DataFrame(samples)))
    if not series:
        return None
    if single and density:
        mean = next(iter(results.values()))["mean"]
        if mean is not None and np.isfinite(mean) and 0 < mean <= horizon:
            series[-1]["markLine"] = dict(symbol="none", precision=-1, data=[dict(xAxis=mean)],
                lineStyle=dict(color=INK, type="solid", width=1.5),
                label=dict(formatter=f"Mean {mean:.4g} {unit}", position="end",
                           align="left" if mean < horizon / 2 else "right"))
    for layer in series:
        layer["encode"] = dict(x=0, y=1, tooltip=1)
    figure["tooltip"] = dict(trigger="axis", confine=True, valueFormatter="%.4g" if density else "%.2f%%")
    figure.update(dataset=datasets, series=series, legend=dict(type="scroll", top=0, pageButtonPosition="start"))
    return figure
