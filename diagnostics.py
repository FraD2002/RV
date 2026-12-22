"""Histories, bucket diagnostics, fitted OU curves and estimation precision."""

from decimal import Decimal
from math import ceil
from textwrap import fill

import numpy as np
import pandas as pd

import models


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


def chart(values, x_axis, y_label, style, *, scale=False):
    """Use one grid for both figures so equal x coordinates line up vertically."""
    if len(y_label) > 50:
        y_label = fill(y_label, width=36)
    axis = dict(splitLine=dict(show=True, lineStyle=dict(color="#D7D7D7", width=.7)),
                axisLine=dict(onZero=False, lineStyle=dict(color="#51565A")))
    return dict(
        animation=False, useUTC=True, backgroundColor="white",
        grid=dict(left=110, right=35, top=26, bottom=55),
        xAxis=dict(**axis, **x_axis),
        yAxis=dict(**axis, type="value", scale=scale, name=y_label,
                   nameLocation="middle", nameGap=60),
        dataset=dict(source=values.reset_index()),
        series=[dict(encode=dict(x=0, y=1), silent=True, **style)],
    )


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


def history(series):
    """Keep the original levels and assign differences to their ending dates."""
    axis = date_axis(series.index)
    level = f"{series.name} ({series.attrs['unit']})"

    def plot(values, label, difference=False):
        line: dict = dict(type="line", showSymbol=len(values) == 1, lineStyle=dict(color="#495962", width=1.2))
        if difference:
            line["markLine"] = zero_line()
        points = pd.Series(values.to_numpy(), index=values.index.as_unit("ms").asi8, name="value")
        return chart(points, axis, label, line, scale=not difference), summary(values)

    yield plot(series, level)
    yield plot(changes(series), change_label(series, series.name), difference=True)


def _whiskers(rows):
    error = rows.diffusion / np.sqrt(rows["count"])
    lower, upper = rows.drift - error, rows.drift + error
    bars = [dict(coords=[[x, a], [x, b]]) for x, a, b in zip(rows.index, lower, upper)]
    style = dict(type="lines", name="±1 SE, assuming independent changes", coordinateSystem="cartesian2d",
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


def estimates(series, table, paired, fit=None, steps=False, annual=None):
    """Show one-step changes or the annual OU coefficients on the same starting range."""
    name = "spread" if paired else series.name
    bounds = [table.lower.iloc[0], table.upper.iloc[-1]]
    axis = dict(type="value", name=fill(f"Level of {name} ({series.attrs['unit']})", width=34),
                nameLocation="middle", nameGap=34, scale=True, min=bounds[0], max=bounds[1])
    blue = dict(z=1, lineStyle=dict(color="#2563eb", width=1.5, opacity=1))
    line = dict(type="line", showSymbol=False, **blue)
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

    moments = models.moments(fit, bounds) if fit is not None else None
    change = change_label(series, name)
    diamond = dict(type="scatter", symbol="diamond", symbolSize=10, itemStyle=dict(color="#454545"),
                   label=dict(show=True, position="right", distance=3, offset=[0, -9], formatter="n={@count}",
                              color="#454545", textBorderColor="white", textBorderWidth=3),
                   labelLayout=dict(hideOverlap=True))
    for i, (field, prefix) in enumerate([("drift", "Average"), ("diffusion", "Standard deviation of")]):
        label = f"{prefix} {change[0].lower() + change[1:]}"
        supported = table.dropna(subset=[field])
        figure = chart(supported[[field, "count"]], axis, label, diamond)
        extent = [[0], supported[field]]
        if moments is not None:
            points = [[x, y] for x, y in zip(bounds, moments[i])]
            figure["series"].append(dict(silent=True, data=points, **line))
            extent.append(moments[i])
        elif steps and not supported.empty:
            rows = supported[["lower", "upper", field]].itertuples(index=False)
            segments = [dict(coords=[[a, y], [b, y]]) for a, b, y in rows]
            figure["series"].append(dict(type="lines", coordinateSystem="cartesian2d", data=segments, silent=True, **blue))

        if field == "drift":
            caption = "Each diamond pools changes starting in one interval."
            if fit is not None:
                caption += " The line shows the model value at each starting level."
            elif steps:
                caption = "Steps and diamonds use the same observations. Their agreement gives no independent evidence of fit."
            figure["series"][0]["markLine"] = zero_line()
            rows = table[table["count"] >= 2]
            if not rows.empty:
                bars, lower, upper = _whiskers(rows)
                figure["series"].append(bars)
                extent.extend((lower, upper))
                caption += f" Whiskers show {bars['name']}. Serial dependence can affect this approximation."
        else:
            caption = "Each standard deviation requires at least two observations."
            if len(table) > 1:
                counts = table["count"]
                caption += f" Lowest bucket · n={counts.iloc[0]:,}. Highest bucket · n={counts.iloc[-1]:,}."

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
    bars = dict(type="bar", barWidth="100%", itemStyle=dict(color="#7da9d8"), markLine=marker)
    figure = chart(pd.Series(counts, index=midpoints, name="count"), axis, "Valid refits", bars)
    figure["yAxis"].update(min=0, minInterval=1)
    return figure
