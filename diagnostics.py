"""Histories and first-order empirical estimates in observation time (Figures 2.18–2.21)."""

from decimal import Decimal
from math import ceil
from textwrap import fill

import numpy as np
import pandas as pd


def changes(series):
    """Subtract quoted levels before converting differences to floats."""
    levels = series.map(lambda value: Decimal(str(value)))
    return levels.diff().iloc[1:].astype(float)


def summary(values):
    lower, median, upper = values.quantile([.25, .5, .75], interpolation="linear")
    stats = {"Average": values.mean(), "Median": median, "25%": lower, "75%": upper,
             "Min": values.min(), "Max": values.max(), "Std. dev.": values.std(ddof=1)}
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
    labels = np.searchsorted(np.array(edges[1:-1], dtype=float), starts, side="left")
    groups = changes(series).groupby(labels)
    table = groups.agg(count="size", drift="mean", diffusion="std").reindex(range(count))
    table["count"] = table["count"].fillna(0).astype(int)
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
        grid=dict(left=100, right=35, top=20, bottom=55),
        xAxis=dict(**axis, **x_axis),
        yAxis=dict(**axis, type="value", scale=scale, name=y_label,
                   nameLocation="middle", nameGap=60),
        dataset=dict(source=values.reset_index()),
        series=[dict(encode=dict(x=0, y=1), silent=True, **style)],
    )


def change_label(series, name):
    unit = series.attrs["unit"]
    frequency = series.attrs["frequency"]
    change = f"{frequency} change in {name}" if frequency else f"Change between observations in {name}"
    return f"{change} ({'percentage points' if unit == '%' else unit})"


def history(series):
    """Keep the original levels and assign differences to their ending dates."""
    axis = date_axis(series.index)
    level = f"{series.name} ({series.attrs['unit']})"

    def plot(values, label, difference=False):
        line: dict = dict(type="line", showSymbol=len(values) == 1, lineStyle=dict(color="#495962", width=1.2))
        if difference:
            line["markLine"] = dict(symbol="none", label=dict(show=False), data=[dict(yAxis=0)],
                                    lineStyle=dict(type="solid", color="#777", width=1))
        points = pd.Series(values.to_numpy(), index=values.index.as_unit("ms").asi8, name="value")
        return chart(points, axis, label, line, scale=not difference), summary(values)

    yield plot(series, level)
    yield plot(changes(series), change_label(series, series.name), difference=True)


def estimates(series, table, paired):
    name = "spread" if paired else series.name
    axis = dict(type="value", name=fill(f"Level of {name} ({series.attrs['unit']})", width=34),
                nameLocation="middle", nameGap=34, scale=True,
                min=float(series.iloc[:-1].min()), max=float(series.iloc[:-1].max()))
    change = change_label(series, name)
    diamond = dict(type="scatter", symbol="diamond", symbolSize=10, itemStyle=dict(color="#454545"),
                   label=dict(show=True, position="top", formatter="n={@count}", color="#454545"),
                   labelLayout=dict(hideOverlap=True))
    for field, prefix in [("drift", "Average"), ("diffusion", "Standard deviation of")]:
        label = f"{prefix} {change[0].lower() + change[1:]}"
        figure = chart(table[[field, "count"]].dropna(), axis, label, diamond)
        if field == "diffusion":
            figure["yAxis"]["min"] = 0
        yield figure, f"First-order nonparametric estimate of the {field} coefficient."
