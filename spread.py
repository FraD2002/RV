"""Economic quote definitions and descriptive charts for one dated research variable."""

import matplotlib.pyplot as plt
import numpy as np

from data import FACTORS, VOL_FACTORS, check_grid


# Name, example, ordered input roles and the conventions the source must satisfy.
IDEAS = {
    "curve": ("Curve spread", "US 10Y − US 2Y", ("Longer tenor yield", "Shorter tenor yield"),
              "Use one curve and the same quote convention."),
    "cross-market": ("Cross-market spread", "Italy 10Y − Germany 10Y", ("First market yield", "Second market yield"),
                     "Match tenor, instrument type and observation time. Currency exposure is unhedged."),
    "swap": ("Swap spread", "USD 10Y swap rate − US 10Y Treasury yield", ("Swap rate", "Government bond yield"),
             "Match currency and tenor. Subtracting these quotes does not price an asset swap."),
    "swaption": ("Swaption volatility spread", "EUR 5Y5Y − GBP 5Y5Y", ("First normal volatility", "Second normal volatility"),
                 "Match expiry, underlying tenor, strike and annualization. Use absolute normal volatilities only."),
    "credit": ("Credit spread comparison", "Issuer spread − peer spread", ("Quoted credit spread", "Peer credit spread"),
               "Match benchmark, seniority, tenor, currency and spread convention."),
    "reference": ("Reference rate comparison", "First reference rate − second reference rate",
                  ("First reference rate", "Second reference rate"), "Match currency, tenor and fixing conventions."),
    "breakeven": ("Breakeven", "Nominal yield − real yield", ("Nominal yield", "Inflation-linked real yield"),
                  "Match currency and maturity. Inflation risk and liquidity premia can affect this difference."),
    "series": ("Use an existing series", "", ("Rate, spread or normal volatility",),
               "Supply one dated series, including a spread or butterfly calculated elsewhere."),
}

UNAVAILABLE = {
    "Duration-matched or DV01-neutral bonds": "Requires prices or sensitivities, instrument terms, FX and sizing.",
    "Butterfly, box or basket": "Requires three or more aligned legs and explicit weights.",
    "Bond rich/cheap versus fitted curve": "Requires cash flows, curve fitting and valuation.",
    "Cash–futures basis": "Requires contract terms, deliverables, conversion factors, delivery and repo.",
    "Asset swap, CDS–bond or cross-currency basis": "Requires pricing curves, conventions, funding and FX.",
    "PCA or multivariate relative value": "Requires synchronized series and a separate multivariate model.",
    "Delta/vega-hedged options": "Requires sensitivities, hedging instruments and rebalancing.",
}


def construct_spread(quotes, idea, *, reverse=False):
    """Preserve the quote scale, calendar and source identities through one subtraction."""
    if idea not in IDEAS or len(quotes.columns) != len(IDEAS[idea][2]):
        raise ValueError("Select exactly the quotes required for this trade idea.")
    if reverse and idea in ("series", "breakeven"):
        raise ValueError("This definition has a fixed order.")
    if not quotes.columns.is_unique or quotes.empty:
        raise ValueError("Select distinct quotes with a shared history.")
    check_grid(quotes)
    unit = quotes.attrs["unit"]
    if idea != "series" and unit != ("bp/√year" if idea == "swaption" else "bp"):
        raise ValueError("Use annualized normal volatility for swaptions and comparable rate units for other pairs.")
    columns = tuple(reversed(quotes.columns)) if reverse else tuple(quotes.columns)
    s = quotes[columns[0]].copy()
    if len(columns) == 2:
        s = (s - quotes[columns[1]]).rename(" − ".join(columns))
    s.attrs = dict(quotes.attrs, idea=idea, legs=columns, reverse=reverse)
    check_grid(s)
    return s


def latest(quotes, s):
    """Show the source quotes in their original units and the result in normalized units."""
    parts = []
    for name in s.attrs["legs"]:
        unit = quotes.attrs["input_units"][name]
        factor = (VOL_FACTORS if unit in VOL_FACTORS else FACTORS)[unit]
        value = quotes[name].iloc[-1] / factor
        parts.append(f"{value:.8g}%" if unit == "percent" else f"{value:.8g} {unit}")
    return f"{s.name} · {' − '.join(parts)} = {s.iloc[-1]:+.8g} {s.attrs['unit']}"


def history(s):
    unit = s.attrs["unit"]
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 4), layout="constrained")
    for ax, values, label in zip(axes, (s, s.diff()), ("Level", "Change")):
        ax.plot(s.index, values, lw=.9, marker="." if len(s) < 10 else None)
        ax.set_ylabel(f"{label} ({unit})")
    axes[1].set_xlabel("Observation date")
    return fig


def rolling(s, window, quotes):
    """Descriptive moments of levels. Only pairs have source histories and correlations."""
    pair = len(quotes.columns) == 2
    fig, axes = plt.subplots(4 if pair else 2, 1, sharex=True, figsize=(10, 8 if pair else 4), layout="constrained")
    stats = s.rolling(window)
    for ax, values, label in zip(axes, (stats.mean(), stats.std()), ("Rolling mean", "Rolling SD")):
        ax.plot(s.index, values)
        ax.set_ylabel(f"{label} ({s.attrs['unit']})")
    if pair:
        quotes.plot(ax=axes[2], ylabel=f"Sources ({s.attrs['unit']})", lw=.9)
        x, y = quotes.columns
        changes = quotes.diff()
        axes[3].plot(s.index, changes[x].rolling(window).corr(changes[y]))
        axes[3].set_ylabel("Rolling correlation\nof changes")
    axes[-1].set_xlabel("Observation date")
    return fig
