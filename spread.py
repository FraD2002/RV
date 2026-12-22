"""An ordered yield difference or a supplied series, followed by Figures 2.17–2.19."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import FACTORS, check_grid


def construct_spread(quotes, idea):
    """The first yield is the longer tenor. Position direction is independent of this order."""
    columns = tuple(quotes.columns)
    if len(columns) != {"curve": 2, "series": 1}.get(idea) or not quotes.columns.is_unique or quotes.empty:
        raise ValueError("Choose two distinct yields on one curve or one supplied series.")
    check_grid(quotes)
    s = quotes[columns[0]].copy()
    if idea == "curve":
        if quotes.attrs["unit"] != "bp":
            raise ValueError("Convert both yields to bp before subtraction.")
        s = (s - quotes[columns[1]]).rename(" − ".join(columns))
    s.attrs = dict(quotes.attrs, idea=idea, legs=columns)
    check_grid(s)
    return s


def latest(quotes, s):
    """Show original source units alongside the most recent level."""
    result = f"{s.iloc[-1]:+.8g} {s.attrs['unit']}"
    inputs = quotes.attrs["input_units"]
    if len(inputs) == 1 and inputs[s.name] == s.attrs["unit"]:
        return f"{s.name} · {result}"
    parts = []
    for name in s.attrs["legs"]:
        unit = inputs[name]
        value = quotes[name].iloc[-1] / FACTORS[unit]
        quote = f"{value:.8g}%" if unit == "percent" else f"{value:.8g} {unit}"
        parts.append(f"({quote})" if parts and value < 0 else quote)
    return f"{s.name} · {' − '.join(parts)} = {result}"


def history(s, quotes=None):
    """Use one date range and assign each change to its ending date, including at the split."""
    unit = s.attrs["unit"]
    pair = quotes is not None and len(quotes.columns) == 2

    def chart(values, label):
        fig, ax = plt.subplots(figsize=(5.6, 2.45), layout="constrained")
        ax.plot(values.index, values, lw=1, marker="." if len(values) < 10 else None)
        if len(s) <= 2:
            dates = mdates.date2num(s.index)
            ax.set_xlim(dates[0] - .3, dates[-1] + .3)
            ax.set_xticks(dates, s.index.strftime("%Y-%m-%d"))
        else:
            locator = mdates.AutoDateLocator(minticks=2, maxticks=5)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
            ax.set_xlim(s.index[0], s.index[-1])
        ax.set(xlabel="Observation date", ylabel=f"{label} ({unit})")
        if label == "Yield":
            ax.legend(values.columns, fontsize=9)
        elif label == "Change" or s.min() <= 0 <= s.max():
            ax.axhline(0, color="grey", lw=.8, zorder=0)
        return fig

    def amount(value):
        return f"{value:.5g} {unit}" if np.isfinite(value) else "unavailable"

    if pair:
        corr = quotes.iloc[:, 0].corr(quotes.iloc[:, 1]) if quotes.nunique().min() > 1 else np.nan
        value = f"{corr:.4f}" if np.isfinite(corr) else "unavailable"
        yield "2.17 · Aligned yields", chart(quotes, "Yield"), f"Pearson correlation of yield levels is {value}."

    cut = (len(s) + 1) // 2
    caption = (f"Latest {amount(s.iloc[-1])} · Historical mean {amount(s.mean())} · "
               f"First half {amount(s.iloc[:cut].mean())} · Second half {amount(s.iloc[cut:].mean())}")
    yield f"2.18 · {s.name}", chart(s, "Spread" if pair else "Level"), caption

    changes = s.diff().iloc[1:]
    first, second = changes.iloc[:cut-1].std(), changes.iloc[cut-1:].std()
    caption = f"Sample SD of changes · First half {amount(first)} · Second half {amount(second)}."
    if np.isfinite(first) and np.isfinite(second):
        if first == second:
            caption += " Both halves had equal volatility."
        else:
            period = "first" if first > second else "second"
            caption += f" The {period} half was more volatile by {amount(abs(first-second))}."
    yield f"2.19 · Changes in {s.name}", chart(changes, "Change"), caption
