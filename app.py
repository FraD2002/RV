"""Relative value · Principal components, position analysis and implementation.

Bond RV uses Chapter 8 issue valuations as inputs to Chapter 2. Screening with
ADF and KPSS, gating the fit and freezing normalized cash BPVs are choices of
this dashboard. Each basket is tested and modelled on its own joint history.
"""

from datetime import date
from itertools import combinations
import math

import numpy as np
import pandas as pd
import streamlit as st

import benchmarks
import curves
import data
import diagnostics
import execution
import models
import pca


PAGES = {
    "sources": ("Data", "Sources",
        "Load dated bond prices per 100 and optionally an external curve. Check coupon units, price convention "
        "and settlement under Edit data. Choose a history on Yield Curves before running PCA."),
    "curves": ("Data", "Yield Curves",
        "Review the curve, choose a history for PCA or analyse fitted bond valuations on the selected quote date."),
    "individual": ("Principal Component Analysis", "Individual Series",
        "Inspect each series on the dates shared by the instruments. Check for gaps, unusual moves "
        "and inconsistent units."),
    "rich_cheap": ("Bond Relative Value", "Rich/Cheap Analysis",
        "Positive yield residuals indicate cheap bonds and negative residuals indicate rich bonds. "
        "Z-scores compare each issue with its own history. Short histories can give unreliable OU estimates. "
        "Gross Sharpe measures residual convergence for a long bond. A short reverses the sign. "
        "It excludes outright rate exposure, carry, financing and trading costs. "
        "It is not the expected return of an unhedged bond."),
    "valuation_history": ("Bond Relative Value", "Valuation History",
        "Compare selected issues through the quote date or inspect one issue. "
        "The fitted equilibrium can differ from zero. Only a stationarity pass opens model diagnostics."),
    "rv_trade": ("Bond Relative Value", "Trade Construction",
        "Set the side and cash BPV for each issue. Entry BPVs fix the weights. The combined residual needs "
        "its own stationarity tests and diagnostics, even if each issue passes independently."),
    "structure": ("Principal Component Analysis", "Factor Structure",
        "See how much variation each component explains and how each maturity responds to it. "
        "Decide which movements have an economic interpretation."),
    "factors": ("Principal Component Analysis", "Factor Histories",
        "Compare each score with its full history. In Changes mode, Latest change is the latest centred "
        "factor movement. Half-life is the time for the expected gap to the fitted equilibrium to halve. "
        "A finite estimate alone cannot establish mean reversion. Factors are uncorrelated over the full "
        "PCA sample but can move together over shorter periods."),
    "external": ("Principal Component Analysis", "External Variables",
        "Check whether a factor has moved with another market or an economic variable. This "
        "comparison leaves the position unchanged."),
    "idea": ("Trade Construction", "Trade Idea",
        "Choose the factor you expect to rise or fall. Consider its history, economic conditions and "
        "market flows. The chart shows how the instruments would move if only that factor changed."),
    "maturities": ("Trade Construction", "Maturity Selection",
        "Compare observed yields with the curve reconstructed from the retained factors. Choose "
        "the maturities that best express your view."),
    "hedge": ("Trade Construction", "Hedge Ratios",
        "Check the reference weights and their factor sensitivities. Choose a direction for the spread."),
    "exposure": ("Trade Construction", "Factor Exposure",
        "Examine the historical behaviour of the position and verify its exposure to each principal component."),
    "stability": ("Trade Construction", "Hedge Stability",
        "Check whether the spread moved with a factor you intended to hedge. Then see how the same "
        "weights would respond if the shape of that factor changed."),
    "spread": ("Mean Reversion", "Spread",
        "Check the confirmed spread for stationarity over the dates selected on Sources. "
        "The same estimated weights apply throughout. Estimating the weights affects inference. "
        "A pass does not establish cointegration or future profitability."),
    "diagnostics": ("Mean Reversion", "Diagnostics",
        "Look for a roughly linear decline in average changes and broadly constant dispersion. "
        "Sparse tails can be misleading. Stop here if the OU assumptions look unsuitable."),
    "estimation": ("Mean Reversion", "OU Estimation",
        "Fit the Ornstein–Uhlenbeck process to consecutive spread levels by exact Gaussian conditional "
        "maximum likelihood. Compare its one-step predictions with the empirical changes."),
    "precision": ("Mean Reversion", "Precision",
        "Examine how much the parameter estimates could vary across samples under the fitted "
        "model. The position weights are held fixed."),
    "distributions": ("Mean Reversion", "Conditional Distributions",
        "Gross P&L uses the direction chosen on Hedge Ratios and is per spread unit before carry and trading costs. "
        "P&L at the mean assumes an exit at equilibrium with no fixed date. The ±2 SD bands cover about 95.45% "
        "of the Gaussian forecast at each date given the fitted parameters. The spread can cross either band "
        "earlier. The bands neither limit losses nor trigger exits. You can choose a moving stop on Execution Strategies. "
        "The adverse band is the lower band for a long position and the upper band for a short position. "
        "The model estimates the Sharpe ratio as expected gross P&L divided by its standard deviation. "
        "Annualization assumes repeatable opportunities with comparable, independent returns."),
    "passage": ("Mean Reversion", "First Passage Times",
        "Time runs from entry to the first touch or crossing of each fixed level. Half-life measures how long "
        "the expected gap takes to halve. Continuous means use the OU integral. Equilibrium probabilities and "
        "percentiles use the exact OU distribution. Other continuous probabilities, inverse levels and densities "
        "use simulated bridge crossings. Observation dates count only sampled levels. Target and stop levels "
        "here do not set trade exits."),
    "bonds": ("Trade Implementation", "Bond Selection & Carry",
        "Compare issues near each target maturity, size the chosen bonds using observed BPVs and estimate "
        "dirty price change, coupons and funding under an unchanged curve. Issue forecasts are separate "
        "from the constant-maturity portfolio model."),
    "rv_carry": ("Trade Implementation", "Carry & Financing",
        "Estimate cash flows on the confirmed holdings under an unchanged curve. Funding and costs depend "
        "on your trading terms. Residual convergence is a separate estimate."),
    "execution": ("Trade Implementation", "Execution Strategies",
        "Evaluate the direction, size and exit rules you choose. Compare the result with holding "
        "the same side to the horizon."),
}
RV_PAGES = {"rich_cheap", "valuation_history"}
FIT_PAGES = {"precision", "distributions", "passage", "execution"}
RESEARCH = {"diagnostics", "estimation"} | FIT_PAGES
SIDES = {"Long spread": 1, "Short spread": -1}
PERIODS = {"Daily": "trading days", "Weekly": "weeks", "Monthly": "months", "Quarterly": "quarters", "Annual": "years"}
state = st.session_state
parse = st.cache_data(scope="session", show_spinner="Reading local file…")(data.read_table)
sheets = st.cache_data(scope="session", show_spinner=False)(data.sheet_names)


def source_key(prefix, *identity):
    return prefix + "_" + data.sha256(repr(identity).encode()).hexdigest()[:16]


def change_files(key):
    state.pop(key + "_columns", None)
    if key == "valuations":
        clear_issues()
    if key == "curve":
        drop_keys("curve_market", "curve_effects", "curve_loss")
    if key == "pca":
        for setting in ("pca_currency", "pca_frequency", "pca_base", "ref_issuer", "ref_kind"):
            state.pop(setting, None)


def source_files(key, many=True, label="Local files"):
    available = data.local_files("bond_data" if key in ("curve", "terms", "valuations") else "market_series")
    files_key = key + "_files"
    previous = state.get(files_key)
    if previous:
        missing = [f for f in (previous if many else [previous]) if f not in available]
        if missing:
            st.warning("No longer available · " + ", ".join(missing))
            available += missing
    options: dict = dict(key=files_key, persist_state="session", on_change=change_files, args=(key,))
    return (st.multiselect(label, available, placeholder="Select local files", wrap=False, **options) if many
            else st.selectbox("Local file", available, index=None, **options))


def source_tables(key, names):
    """Read each selected sheet separately. Keep parsing controls available on a failed read."""
    tables = {}
    delimiters = {"Automatic": None, "Comma": ",", "Semicolon": ";", "Tab": "\t", "Pipe": "|"}
    for name in names:
        content = data.read_local(name)
        digest = data.sha256(content).hexdigest()
        prefix = source_key(key, name)
        workbook = name.lower().endswith(".xlsx")
        try:
            pages = sheets(content) if workbook else [None]
        except ValueError as exc:
            raise ValueError(f"{name} · {exc}") from exc
        if len(pages) > 1:
            pages = st.multiselect(f"Sheets · {name}", pages, default=pages[:1], select_all=True,
                                   key=prefix + "_sheets", persist_state="session",
                                   on_change=change_files, args=(key,))
        if not pages:
            raise ValueError(f"{name} · Select at least one sheet.")
        for sheet in pages:
            source = f"{name} · {sheet}" if sheet else name
            tables[source] = (name, sheet, content, digest)

    result = {}
    labels = ["Header row", "First data row", "Last data row"]
    saved = state.setdefault("source_rows", {})
    with st.expander("File settings", expanded=state.get(key + "_problem", False)) as settings:
        for source, (name, sheet, content, digest) in tables.items():
            ident = source_key(key, source)
            with st.container(horizontal=True):
                if len(tables) > 1:
                    st.caption(source)
                previous = saved.get(ident, {})
                limits = st.data_editor(
                    pd.DataFrame([previous], columns=labels, dtype="Int64"),
                    key=ident + "_rows", hide_index=True, placeholder="Automatic",
                    column_config={c: st.column_config.NumberColumn(min_value=int(c != "Header row"), step=1,
                                   help="Use 0 for no header." if c == "Header row" else "Original row number, starting at 1.")
                                   for c in labels}, alt="Optional header and data boundaries")
                saved[ident] = limits.iloc[0].dropna().to_dict()
                header, first, last = (saved[ident].get(c) for c in labels)
                if header != previous.get("Header row"):
                    change_files(key)
                delimiter = None
                if not sheet:
                    delimiter = delimiters[st.selectbox("Delimiter", list(delimiters), key=ident + "_delimiter",
                                                       persist_state="session", on_change=change_files, args=(key,))]
            try:
                frame = parse(content, name, sheet, header, delimiter, first, last)
            except ValueError as exc:
                raise ValueError(f"{source} · {exc} Check File settings.") from exc
            frame.attrs.update(file=name, digest=digest)
            result[source] = frame
    return result, settings


def source_preview(key, tables):
    st.markdown("**Preview**" if key == "curve" else "**Raw preview**")
    source = (st.selectbox("Preview source", list(tables), key=key + "_preview") if len(tables) > 1
              else next(iter(tables)))
    area = st.empty()
    if key != "curve":
        area.dataframe(tables[source].head(5).rename_axis("Row"), row_height=28, alt="Original source rows and values")
    return source, area


def layouts(key, tables, settings, detect):
    """Share controls only when both the headings and their inferred meanings match."""
    groups = {}
    for source, frame in tables.items():
        fields = detect(frame)
        coupon = next((c for c, k in fields.get("mapping", {}).items() if k == "coupon_pct"), None)
        layout = (tuple(frame), tuple(frame.attrs["percent"]), repr(fields),
                  data.coupon_unit(frame, coupon) if coupon else None)
        groups.setdefault(layout, ({}, fields))[0][source] = frame
    for layout, (group, fields) in groups.items():
        name = next(iter(group))
        ident = source_key(key, name, layout)
        if len(group) > 1 and settings.checkbox(f"Map separately · {', '.join(group)}",
                                                key=ident + "_separate", persist_state="session"):
            for source, frame in group.items():
                yield source_key(key, source, layout), {source: frame}, fields
        else:
            yield ident, group, fields


def choice(label, options, default, key, placeholder="Automatic", **options_kw):
    index = options.index(default) if default in options else None
    return st.selectbox(label, options, index=index, key=key, persist_state="session", placeholder=placeholder,
                        **options_kw)


def conventions(settings, key, group, fields):
    with settings:
        if len(group) > 1:
            st.caption("Shared settings · " + ", ".join(group))
        with st.container(horizontal=True):
            dates = choice("Date format", ["Day first", "Month first"], fields.get("date_format"), key + "_dates")
            decimal = choice("Decimal separator", [".", ","], fields.get("decimal"), key + "_decimal")
    return dict(date_format=dates, decimal=decimal)


def series_inputs(key, tables, settings, start, asof):
    result = []
    for ident, group, fields in layouts(key, tables, settings, data.series_fields):
        frame = next(iter(group.values()))
        with settings:
            if len(group) != len(tables):
                st.caption(", ".join(group))
            with st.container(horizontal=True):
                def column(label, field, placeholder="None"):
                    return choice(label, list(frame), fields[field], ident + "_" + field, placeholder,
                                  on_change=change_files, args=(key,))
                day = column("Observation date", "date", "Select a column")
                publication = column("Publication date", "publication")
                series = column("Series identifier or tenor", "series", "Wide table")
                quote = column("Quote", "quote", "Select a column") if series else None
        formats = conventions(settings, ident, group, fields)
        if not day or series and not quote:
            raise ValueError(f"{next(iter(group))} · Choose the observation date and quote columns in File settings.")
        for source, frame in group.items():
            try:
                file = data.series_file(frame, source, frame.attrs["digest"], day, publication, series, quote,
                                        asof=asof, start=start, date_format=formats["date_format"])
            except data.Ambiguous as exc:
                raise ValueError(f"{source} · {exc} Resolve this in File settings.") from exc
            file.raw.attrs.update(formats=formats, key=key)
            result.append(file)
    return result


def source_columns(key, names, start, asof, preview=None, instruments=st):
    """Keep local source selections separate for the panel and external relationships."""
    if not names:
        return {}
    many = isinstance(names, list)
    tables, settings = source_tables(key, names if many else [names])
    if key == "pca":
        with preview:
            source_preview(key, tables)
        parameters = {k: t for k, t in tables.items()
                      if {"BETA0", "BETA1", "BETA2", "TAU1"} <= {data._field(c).upper() for c in t}}
        if parameters:
            tables = {k: t for k, t in tables.items() if k not in parameters}
            try:
                parameter_source(parameters, settings)
            except ValueError as exc:
                if not tables:
                    raise
                preview.warning(str(exc))
            if not tables:
                return {}
    inputs = series_inputs(key, tables, settings, start, asof)
    items = [(file, pos, label) for file in inputs for pos, label in file.labels.items()]
    labels = [label for _, _, label in items]
    choices = {label if labels.count(label) == 1 else f"{label} ({file.name})": (file, pos)
               for file, pos, label in items}
    defaults = [label for label, (file, pos) in choices.items() if pos in file.defaults]
    columns_key = key + "_columns"
    old = state.get(columns_key)
    labels = list(choices)
    if old:
        labels += [c for c in (old if many else [old]) if c not in choices]
    options = dict(key=columns_key, persist_state="session")
    if many:
        label = "Instrument columns" if key == "pca" else "Columns"
        selected = instruments.multiselect(label, labels, default=defaults, wrap=False if key == "pca" else None, **options)
    else:
        selected = st.selectbox("Column", labels, index=0 if len(labels) == 1 else None, **options)
    if not selected:
        return {}
    selection = selected if many else [selected]
    missing = [c for c in selection if c not in choices]
    if missing:
        raise ValueError("Missing selected columns · " + ", ".join(missing))
    return {c: choices[c] for c in selection}


def quote_history(columns, units, asof, start):
    series, later, details, identity = {}, {}, [], []
    for label, (file, pos) in columns.items():
        attrs = file.raw.attrs
        column = file.column(pos)
        settings = attrs["formats"].copy()
        overrides = attrs.setdefault("overrides", {})
        if column in overrides:
            settings["decimal"] = overrides[column]
        while True:
            try:
                quotes, future, note = data.asof_quotes(file, pos, units[label], asof, start=start, **settings)
                break
            except data.Ambiguous as exc:
                if exc.field == "date_format":
                    raise ValueError(f"{file.name} · {exc} Resolve this in File settings.") from exc
                mark = choice(f"Decimal separator · {file.name} · {column}", list(exc.options), None,
                              source_key("decimal", attrs["key"], file.name, column), "Choose a separator")
                if not mark:
                    raise ValueError(str(exc)) from exc
                settings["decimal"] = overrides[column] = mark
            except ValueError as exc:
                raise ValueError(f"{label} · {exc}") from exc
        if "warning" in future.attrs:
            st.caption(future.attrs["warning"])
        series[label], later[label] = quotes, future
        details.append({"Label": label, "Quotes": len(quotes), "Excluded": quotes.attrs["excluded"],
                        "Cleaning": note or "None", "Source": file.name, "Column": column,
                        "Header row": attrs["header"], "Footers": attrs["footer"],
                        "Delimiter": repr(attrs["delimiter"]) if attrs["delimiter"] else "Excel",
                        "Date format": settings["date_format"] or "Detected",
                        "Decimal": settings["decimal"] or "Detected", "Publication dates": file.publication is not None})
        identity.append((file.name, file.labels[pos], label, quotes.attrs["unit"],
                         quotes.attrs["digest"], tuple(settings.items())))
    digests = {file.raw.attrs["file"]: file.digest for file, _ in columns.values()}
    return series, later, pd.DataFrame(details), tuple(identity), digests


def external_series(panel, key, many=False):
    """Return external quotes on their original dates for exact-date matching by the caller."""
    try:
        columns = source_columns(key, source_files(key, many), panel["levels"].index[0], panel["asof"])
        if not columns:
            return None
        unit = st.selectbox("External quote unit", [*data.FACTORS, "index points"], index=None,
                            accept_new_options=True, placeholder="As quoted", key=key + "_unit",
                            persist_state="session")
        result = quote_history(columns, dict.fromkeys(columns, unit), panel["asof"], panel["levels"].index[0])
        series, later, _, identity, digests = result
        units = {k: v.attrs["unit"] for k, v in series.items()}
        def combine(parts):
            values = pd.concat(parts, axis=1, sort=True) if many else next(iter(parts.values()))
            values.attrs.update(digests=digests, units=units, unit=next(iter(units.values())))
            return values
        return combine(series), combine(later), identity
    except (OSError, ValueError) as exc:
        st.warning(str(exc))


def set_source_unit(editor, ids):
    """Apply a bulk edit once, solely to the currently selected instruments."""
    unit = state.pop("pca_unit", None)
    if unit:
        for ident in ids:
            state.pca_edits.setdefault(ident, {})["Unit"] = unit
        state.pop(editor, None)


def instrument_table(columns, market):
    numeric = {}
    if market in ("Yield curve", "Sovereign CDS"):
        for file, pos in columns.values():
            if file.labels[pos].replace(",", ".").replace(".", "", 1).isdigit():
                numeric[file.name] = file.tenor_unit
        for source, unit in numeric.items():
            numeric[source] = choice(f"Tenor unit · {source}", ["Months", "Years"], unit,
                                     source_key("pca_tenor", source), "Select a unit")
    rows = [{"File": f.name, "Column": f.labels[i], "Label": label,
             **data.series_instrument(f, i, market, numeric.get(f.name))} for label, (f, i) in columns.items()]
    meta = pd.DataFrame(rows)
    curves = meta.pop("Curve").dropna() if "Curve" in meta else pd.Series(dtype=str)
    suggested = meta.pop("Currency").dropna() if "Currency" in meta else pd.Series(dtype=str)
    expected = suggested.iloc[0] if not suggested.empty else ""
    ids = [(market, f.name, f.column(i), f.labels[i]) for f, i in columns.values()]
    editor = source_key("pca_meta", ids, rows)
    edits = state.setdefault("pca_edits", {})
    # Keep a stable editor input while mounted. Restore only edited cells on remount.
    if editor not in state:
        state.pca_table_source = pd.DataFrame([row | edits.get(ident, {}) for row, ident in
                                               zip(meta.to_dict("records"), ids)])
    currency = ""
    with st.container(horizontal=True):
        if market == "Yield curve":
            currency = st.text_input("Curve currency", expected, key="pca_currency",
                                     persist_state="session", width=180).strip().upper()
        st.selectbox("Set the source unit for all selected instruments",
                     [*data.FACTORS, "volatility points", "index points", "USD", "EUR"], index=None,
                     placeholder="Keep individual units", accept_new_options=True, key="pca_unit",
                     on_change=set_source_unit, args=(editor, ids))
    if market == "FX":
        st.caption("Set quote directions for a common reference currency. Enter units after inversion.")
    config = {name: st.column_config.NumberColumn(f"{name} (years)") for name in
              ("Maturity", "Expiry", "Underlying", "Start", "End")}
    config["Direction"] = st.column_config.SelectboxColumn(options=["As quoted", "Reciprocal"], required=True)
    edited = st.data_editor(state.pca_table_source, hide_index=True, disabled=["File", "Column"],
                            column_config=config, key=editor, row_height=30,
                            alt="Selected quotes, display labels, source units and tenor details")
    for field in ("Label", "Unit"):
        edited[field] = edited[field].fillna("").str.strip()
    changed = edited.ne(meta) & ~(edited.isna() & meta.isna())
    for i, ident in enumerate(ids):
        edits[ident] = edited.loc[i, changed.loc[i]].to_dict()
    if any(unit is None for unit in numeric.values()):
        raise ValueError("Choose months or years for numeric tenors.")
    if curves.nunique() > 1 or suggested.nunique() > 1:
        raise ValueError("Choose one yield curve. Incompatible series · " + ", ".join(edited.Column[curves.index]))
    if market == "Yield curve" and (not currency or expected and currency != expected):
        raise ValueError("Check the curve currency for " + ", ".join(edited.Column) + ".")
    result = data.coordinates(edited.set_index("Label"), market, minimum=1 if market == "Yield curve" else 2)
    if market == "Yield curve" and not curves.empty:
        result.attrs["nominal"] = curves.iloc[0] != "Indexed"
    return result, currency


def tenor(years):
    return f"{12 * years:g}M" if years < 1 else f"{years:g}Y"


def observation_clock(levels, frequency, identity, clock):
    """Explicit equal-time acknowledgement applies only to the same observation schedule."""
    if not frequency:
        state.pop(clock + "_equal_time", None)
        st.warning("Choose a source frequency for time-based analysis.")
        return False
    dates, source = levels.index, "selected period"
    panel = state.get("panel")
    if panel and identity == panel["identity"] and "confirmed" in state and data.regular(dates, frequency):
        dates, source = state.confirmed["series"].index, "confirmed spread"
    missing = data.missing_periods(dates, frequency)
    schedule = (frequency, source, dates.asi8.tobytes()) if missing else None
    if not missing or schedule != state.get(clock + "_schedule"):
        state.pop(clock + "_equal_time", None)
    state[clock + "_schedule"] = schedule
    if not missing:
        return False
    st.warning(f"{missing:,} missing period{'s' if missing != 1 else ''} in the {source}, including any holidays. "
               "Adjust the dates or specify equal observation time.")
    return st.checkbox("Treat successive observations as equally spaced", key=clock + "_equal_time",
                       persist_state="session", help="Count each interval as one period, including gaps.")


def sampled_date(label, dates, key):
    if key in state and state[key] not in dates:
        del state[key]
    return st.selectbox(label, list(dates), format_func=lambda d: f"{d:%Y-%m-%d}",
                        key=key, persist_state="session", width=220)


def analysis_period():
    st.subheader("Analysis period")
    start, end, mode = st.columns(3)
    dates: dict = dict(min_value=date(1700, 1, 1), max_value=date(2200, 1, 1),
                       format="YYYY-MM-DD", persist_state="session")
    start.date_input("Start date", None, key="pca_start", **dates)
    end.date_input("End date (as of)", None, key="pca_asof",
                   help="Only observations available by this date are used.", **dates)
    if state.cutoff_note:
        end.caption(f"Using {state.effective_cutoff:%d %b %Y} · {state.cutoff_note}")
    mode.selectbox("PCA input", ["Levels", "Changes"], key="pca_mode", persist_state="session")
    if state.pop("daily_input", False):
        st.checkbox("Weekly sampling · last common observation by Friday", value=True,
                    key="pca_weekly", persist_state="session")


def source_period(*, bonds=None, series=None, parameters=None):
    """Resolve the cutoff once, in source order. Never write an inferred date to the date widget."""
    start, cutoff = state.get("pca_start"), state.effective_cutoff
    if cutoff is None:
        if bonds:
            cutoff = max(data.bond_quote_dates(raw, opts["mapping"], opts["quote_date"],
                                               opts["date_format"]).max() for raw, opts in bonds.values())
            reason = "latest bond quote"
        elif series:
            cutoff = data.common_cutoff(series)
            reason = "latest common observation" if len(series) > 1 else "latest observation"
        else:
            cutoff = parameters.max()
            reason = "latest parameter observation"
        if pd.isna(cutoff):
            raise ValueError("Check the observation dates.")
        state.effective_cutoff, state.cutoff_note = cutoff, reason
    if start and pd.Timestamp(start) > cutoff:
        raise ValueError("Start date must be on or before End date (as of).")
    return start, cutoff, state.get("pca_mode", "Levels")


def sampling(frequency, key="pca"):
    if frequency:
        state.pop(key + "_frequency", None)
    else:
        frequency = st.selectbox({"book": "Bond frequency", "gsw": "Parameter frequency"}.get(key, "Source frequency"), list(data.FREQUENCIES), index=None,
                                 key=key + "_frequency", persist_state="session") or ""
    if frequency == "Daily":
        state.daily_input = True
    return frequency, frequency == "Daily" and state.get("pca_weekly", True)


def make_panel(common, future, meta, market, currency, mode, start, asof, frequency, weekly, identity, digests, clock="pca"):
    """Sample aligned levels and freeze the scale and cutoff for either source."""
    if frequency in data.PERIOD and not common.index.to_period(data.PERIOD[frequency]).is_unique:
        raise ValueError(f"Multiple observations per period. Check the {frequency.lower()} source frequency.")
    levels = data.common_quotes(dict(common.items()), weekly=True) if weekly else common
    if len(levels) < 2 + (mode == "Changes"):
        raise ValueError("Choose a period with at least two usable PCA observations.")
    later = data.common_quotes(future, weekly)
    if weekly:
        frequency = "Weekly"
        end_week = levels.index[-1].to_period("W-FRI")
        later = later[later.index.to_period("W-FRI") > end_week]
        if levels.index[-1].day_of_week != 4 and pd.Period(asof, freq="W-FRI") == end_week:
            st.caption("Partial final week · only common observations through the cutoff are included.")
    base = None
    if market in ("Commodities", "FX") and st.checkbox("Rebase to one", key="pca_rebase", persist_state="session"):
        base = sampled_date("Common base date", levels.index, "pca_base")
    levels, later, meta, unit = data.transform(levels, later, meta, market, base)
    duplicates = levels.columns[levels.T.duplicated(keep=False)]
    if len(duplicates):
        raise ValueError("Duplicate series · " + ", ".join(duplicates))
    sampling = "Weekly from daily quotes" if weekly else frequency or "Frequency unknown"
    cutoff_note = f" · Decision cutoff {asof:%Y-%m-%d}" if asof != levels.index[-1] else ""
    if page == "sources":
        st.caption(f"{len(meta)} series in {unit} · {len(common):,} common dates "
                   f"({common.index[0]:%Y-%m-%d} to {common.index[-1]:%Y-%m-%d}) · "
                   f"{pca_period(levels, mode)} · {sampling}{cutoff_note}")
        if (levels.index[-1] - levels.index[0]).days < 365:
            st.caption("The selected period covers less than a year.")
    signature = (identity, market, mode, currency, start, asof, frequency, weekly, base,
                 tuple(meta.itertuples(name=None)))
    equal = observation_clock(levels, frequency, signature, clock)
    if mode == "Changes" and not (frequency and (equal or data.regular(levels.index, frequency))):
        raise ValueError("Changes require a frequency and regular intervals or equal observation time.")
    return dict(levels=levels, later=later, mode=mode, market=market,
                ordered=market in ("Yield curve", "Swap forwards"), frequency=frequency,
                unit=unit, currency=currency, meta=meta, asof=asof, base=base, equal_time=equal,
                clock=clock, identity=signature, digests=digests)


def add_reference(series, meta, currency, columns, digests, asof, weekly):
    data.analysis_unit(meta, "Yield curve")
    info = benchmarks.describe(meta, currency)
    issuer, kind = info["issuer"], info["kind"]
    if not issuer or not kind:
        with st.container(horizontal=True):
            if not issuer:
                issuer = choice("Reference issuer", list(curves.FREQUENCY), None, "ref_issuer", "Unspecified")
            if not kind:
                kind = choice("Yield convention", list(benchmarks.KINDS), None, "ref_kind", "Unspecified")
            if info["nominal"] is None:
                basis = choice("Yield basis", ["Nominal", "Real"], None, source_key("ref_basis", tuple(meta.Column)),
                               "Unspecified")
                meta.attrs["nominal"] = None if not basis else basis == "Nominal"
    levels = pd.concat(series, axis=1).sort_index().mul(meta.Unit.map(data.FACTORS))
    ref = benchmarks.reference(levels, meta, currency, columns=columns, issuer=issuer, kind=kind, asof=asof)
    ref.update(digests=digests, weekly=weekly, asof=asof)
    state.references["Reference rates"] = ref


def parameter_source(tables, settings):
    if len(tables) != 1:
        raise ValueError("Select one Fed parameter table.")
    name, frame = next(iter(tables.items()))
    fields = data.series_fields(frame)
    key = source_key("gsw", name, tuple(frame))
    with settings, st.container(horizontal=True):
        day = choice("Observation date", list(frame), fields["date"], key + "_day")
        published = choice("Publication date", list(frame), fields["publication"], key + "_release", "None")
    formats = conventions(settings, key, tables, fields)
    with st.container(horizontal=True):
        kind = choice("Calculated yields", ["Par", "Continuous zero"], "Par", "gsw_kind")
        unit = choice("Beta unit", ["%", "decimal"], "%", key + "_unit")
    if not day:
        raise ValueError("Choose the parameter observation date.")
    state.gsw_input = frame, dict(kind=kind, beta_unit=unit, date=day, publication=published, source=name, **formats)


def parameter_history(years):
    frame, options = state.gsw_input
    name, kind = options["source"], options["kind"]
    dates = data._dates(frame[options["date"]], options["date_format"], state.effective_cutoff)
    start, asof, mode = source_period(parameters=dates)
    ref = benchmarks.parameters(frame, years, start=start, asof=asof, **options)
    if page == "sources":
        index = ref["levels"].index
        state.gsw_clock = sampling(data.source_frequency(index), "gsw") if len(index) > 1 else ("", False)
    frequency, weekly = state.gsw_clock
    label = "Fed GSW parameters"
    state.references[label] = ref
    ref.update(digests={frame.attrs["file"]: frame.attrs["digest"]}, weekly=weekly, asof=asof)
    levels = ref["levels"].dropna()
    if levels.empty:
        st.warning(next(iter(ref["errors"].values()), "No usable parameter observations."))
        return
    if len(levels) < 2 + (mode == "Changes") or len(years) < 2:
        return
    meta = pd.DataFrame(dict(File=name, Column=levels.columns.map(tenor), Unit="bp", Maturity=levels.columns),
                        index=levels.columns.map(tenor).rename("Label"))
    levels = levels.set_axis(meta.index, axis=1)
    future = levels.iloc[:0]
    if (dates > asof).any():
        try:
            overlay = benchmarks.parameters(frame.loc[dates > asof], years, **options)
            future = overlay["levels"].dropna().set_axis(meta.index, axis=1)
        except ValueError as exc:
            st.caption(f"Later observations unavailable · {exc}")
    panel = make_panel(levels, dict(future.items()), meta, "Yield curve", "USD", mode, start, asof, frequency, weekly,
                       ref["identity"], ref["digests"], clock="gsw")
    ref["panel"] = dict(panel, origin=label, issuer=ref["issuer"], nominal=True, kind=kind,
                        retrospective=ref["retrospective"])


def pca_sources(files, summary, preview, instruments):
    markets = ["Yield curve", "Swap forwards", "Volatility surface", "Sovereign CDS", "Commodities", "FX", "Other"]
    market = "Yield curve"
    if not state.get("curve_files"):
        market = st.selectbox("Market", markets, key="pca_market", persist_state="session")
    elif state.get("pca_market", market) != market:
        raise ValueError("Clear the standalone market files to compare yields, or remove the bond prices.")
    try:
        selected = source_columns("pca", files, state.get("pca_start"), state.effective_cutoff, preview, instruments)
        if not selected:
            return
        if len(selected) < 2:
            preview.info("Select at least two comparable series for PCA.")
            if market != "Yield curve":
                return
        try:
            start, asof, mode = source_period(series=selected)
            for file, _ in selected.values():
                if file.available is None:
                    frame = file.raw
                    release = frame.columns[file.publication] if file.publication is not None else None
                    file.available = data.series_availability(frame, frame.columns[file.date], release,
                                                              frame.attrs["formats"]["date_format"], start, asof)
        finally:
            # Keep the instrument editor available while the analyst resolves a date ambiguity.
            meta, currency = instrument_table(selected, market)
        lookup = {(f.name, f.labels[i]): (f, i) for f, i in selected.values()}
        columns = {row.Index: lookup[row.File, row.Column] for row in meta.itertuples()}
        result = quote_history(columns, meta.Unit, asof, start)
        series, future, details, identity, digests = result
        common = data.common_quotes(series)
        schedules = {k: s.attrs["source_frequency"] for k, s in series.items()}
        observed = set(schedules.values()) - {""}
        if len(observed) > 1:
            raise ValueError("Different source frequencies · " + ", ".join(f"{k} {v}" for k, v in schedules.items()))
        frequency, weekly = sampling(next(iter(observed), "")) if len(common) > 1 else ("", False)
        if market == "Yield curve":
            try:
                add_reference(series, meta, currency, columns, digests, asof, weekly)
                ref = state.references["Reference rates"]
                identity = (identity, ref["issuer"], ref["nominal"], ref["kind"])
            except ValueError as exc:
                if state.get("curve_files"):
                    raise
                st.caption(f"Reference comparison unavailable · {exc}")
        if common.empty:
            raise ValueError("The selected series have no common dates in this period.")
        if len(meta) < 2:
            return
        if len(common) < 2 + (mode == "Changes"):
            preview.info("PCA requires at least two observations after sampling and differencing.")
            return
        panel = make_panel(common, future, meta, market, currency, mode, start, asof, frequency, weekly, identity, digests)
        if market == "Yield curve":
            ref = state.references.get("Reference rates")
            if ref is None:
                # A mixed external reference can still be analysed, but cannot supply matched bond valuations.
                ref = benchmarks.reference(common.mul(meta.Unit.map(data.FACTORS)), meta.assign(Column="External"),
                                           currency, asof=asof)
                ref.update(digests=digests, weekly=weekly, asof=asof)
                state.references["Reference rates"] = ref
            panel.update(origin="Reference rates", issuer=ref["issuer"], nominal=ref["nominal"], kind=ref["kind"],
                         retrospective=ref["retrospective"])
            ref["panel"] = panel
        else:
            summary.caption(f"{market} · {panel['unit']}  \n{short_dates(common.index[0], common.index[-1])} · "
                            f"{len(common):,} common dates · {len(meta)} series")
        with st.expander("Source details"):
            details.insert(2, "Unmatched", details.Quotes - len(common))
            st.dataframe(details, hide_index=True, alt="Excluded, unmatched and retained source observations")
            if not details["Publication dates"].all():
                st.caption("Retrospective series · Publication times are unknown for some or all quotes.")
            if panel["base"] is not None:
                st.caption(f"Base quotes on {panel['base']:%Y-%m-%d} · scale applies after quote direction.")
        return panel
    finally:
        if "gsw_input" in state:
            parameter_history(state.get("curve_years") or DEFAULT_YEARS)
        for ref in state.references.values():
            levels = ref["levels"]
            if not levels.empty:
                summary.caption(f"{ref['provider']} · {ref['currency']} · {ref['kind'] or 'Convention unspecified'}  \n"
                                f"{short_dates(levels.index.min(), levels.index.max())} · {len(levels):,} dates · "
                                f"{len(levels.columns)} maturities")


def bond_mapping(role, key, group, fields, settings):
    """Keep edits with the source column and classify unfamiliar labels in the same table."""
    source = next(iter(group))
    frame = group[source]
    defaults = fields["mapping"]
    labels = data.BOND_LABELS | {k: k.replace("_", " ").capitalize() for k in defaults.values()
                                 if k.startswith(data.BASKET_PREFIXES)}
    saved = state.setdefault("curve_assignments", {})
    overrides, types = saved.get((role, source), ({}, {}))
    mapping = defaults | {c: k for (c, original), k in overrides.items() if defaults.get(c) == original and k in labels}
    names = {label: field for field, label in labels.items()}
    formats = conventions(settings, source_key(role, source, fields["decimal"]), group, fields)
    if fields["prices"]:
        st.caption("Assign one observed price in Use as · " + ", ".join(fields["prices"]))
    coupon = basis = None
    with st.container(horizontal=True):
        coupon_col = next((c for c, k in mapping.items() if k == "coupon_pct"), None)
        if coupon_col:
            unit = data.coupon_unit(frame, coupon_col)
            coupon = choice("Annual coupon unit", ["Percent", "Decimal"], unit,
                            source_key(role, source, coupon_col, unit), "Choose a unit")
        price_cols = [c for c, k in mapping.items() if k in ("price", "wide_price")]
        if price_cols:
            basis = choice("Price basis", ["Clean", "Dirty"], None,
                           source_key(role, source, price_cols), "Choose a basis")

    rows = []
    for col, field in mapping.items():
        example = next((v for v in frame[col] if v), "")
        rows.append((col, example, labels[field], data.bond_interpretation(field, example, coupon, **formats)))
    type_col = next((c for c, k in mapping.items() if k == "instrument_type"), None)
    unknown = sorted({v for f in group.values() for v in f[type_col].unique()
                      if v.lower() not in data.MISSING and curves.unfamiliar_type(v)}) if type_col else []
    categories = ["Bond", "Note", "Exclude"] if unknown else []
    rows.extend((type_col, v, types.get(v, "Exclude"), "Bond, Note or Exclude") for v in unknown)
    table = pd.DataFrame(rows, columns=["Source column", "Example", "Use as", "Interpretation"])
    config = {"Use as": st.column_config.SelectboxColumn(options=[*names, *categories], required=True)}
    edited = st.data_editor(table, hide_index=True, column_config=config, key=source_key(key, type_col, unknown) + "_map",
                            disabled=["Source column", "Example", "Interpretation"], row_height=30,
                            alt="Source columns, assigned bond fields and security classifications")["Use as"]
    n = len(mapping)
    if not edited.iloc[:n].isin(names).all() or not edited.iloc[n:].isin(categories).all():
        raise ValueError("Assign fields to source columns and Bond, Note or Exclude to security labels.")
    assigned = {c: names[v] for c, v in zip(frame, edited)}
    types = dict(zip(unknown, edited.iloc[n:]))
    for name in group:
        saved[role, name] = ({(c, defaults[c]): k for c, k in assigned.items() if k != defaults[c]}, types)
    if assigned != mapping:
        st.rerun()
    if sum(mapping[col] in ("price", "dirty_price", "clean_price") for col in fields["prices"]) > 1:
        raise ValueError(f"{source} · Choose one observed price from the alternatives.")
    return dict(mapping=mapping, **formats, coupon_unit=coupon, price_basis=basis and basis.lower() + "_price",
                classifications={v: k for v, k in types.items() if k != "Exclude"})


def snapshot_dates(group, formats):
    dates = {}
    for source, frame in group.items():
        try:
            day, origin = data.snapshot_date(frame, frame.attrs["file"], frame.attrs["sheet"], formats["date_format"])
        except ValueError as exc:
            st.warning(f"{source} · {exc}")
            day, origin = None, "Resolve the quote date"
        key = source_key("curve_quote", source, day or frame.attrs["digest"], origin)
        value = st.date_input(f"Quote date · {source}", day.date() if day is not None else None,
                              key=key, persist_state="session", format="YYYY-MM-DD",
                              min_value=date(1700, 1, 1), max_value=date(2200, 1, 1))
        if origin and value and day is not None and value == day.date():
            st.caption("Quote date from " + origin + ".")
        dates[source] = value
    return dates


def bond_inputs(key, tables, settings, terms=False):
    inputs = {}
    for ident, group, fields in layouts(key, tables, settings, lambda frame: data.bond_layout(frame, terms)):
        if len(tables) > 1:
            st.caption(", ".join(group))
        options = bond_mapping(key, ident, group, fields, settings)
        days = {} if terms or "quote_date" in options["mapping"].values() else snapshot_dates(group, options)
        for source, frame in group.items():
            inputs[source] = (frame, dict(options, quote_date=days.get(source), source=source, terms=terms))
    return inputs


def mapped_bonds(inputs, asof, start=None):
    parts = []
    for source, (frame, options) in inputs.items():
        try:
            parts.append(data.map_bonds(frame, asof=asof, start=start, **options))
        except data.Ambiguous as exc:
            raise ValueError(f"{source} · {exc} Resolve this in File settings.") from exc
        except ValueError as exc:
            raise ValueError(f"{source} · {exc}") from exc
    return pd.concat(parts, ignore_index=True)


def bond_preview(area, rows, selected):
    sample = rows.loc[rows._source == selected].head(5).set_index("_row").rename_axis("Row")
    first = ["quote_date", "issue_id", "clean_price", "dirty_price", "maturity_date"]
    sample = sample.filter(first + [c for c in sample if not c.startswith("_") and c not in first])
    area.dataframe(sample.rename(columns=data.BOND_LABELS | {"coupon_pct": "Annual coupon (%)"}),
                   row_height=28, placeholder="—", alt="Interpreted bond quotes per 100")


def settlement_dates(prices):
    """Only snapshots may use a manually supplied common settlement."""
    counts = prices.groupby("_source").quote_date.nunique()
    supplied = prices.get("settlement_date", pd.Series(index=prices.index, dtype="str"))
    for day, rows in prices[supplied.isna()].groupby("quote_date"):
        sources = list(rows._source.unique())
        if counts.loc[sources].max() > 1:
            continue
        value = st.date_input(f"Settlement date · {day}", None, format="YYYY-MM-DD",
                              min_value=date(1700, 1, 1), max_value=date(2200, 1, 1),
                              key=source_key("curve_settlement", day, sources), persist_state="session")
        if value:
            prices.loc[rows.index, "settlement_date"] = value.isoformat()


def bond_sources(files, summary, preview):
    tables, settings = source_tables("curve", files)
    with preview:
        selected, area = source_preview("curve", tables)
    st.dataframe(tables[selected].head(5).rename_axis("Raw row"), row_height=28,
                 alt="Raw bond data before mapping and unit conversion")
    market_area = st.container()
    st.markdown("**Column mapping**")
    inputs = bond_inputs("curve", tables, settings)
    suggested = None
    try:
        start, asof, mode = source_period(bonds=inputs)
        all_prices = mapped_bonds(inputs, asof, start)
        _, eligible, _ = data.bond_sample(all_prices, start, asof)
        prices = all_prices.loc[eligible].copy()
        if "market" in prices and prices.market.notna().any():
            suggested = data.bond_market(prices[["market"]], None, None, None)[2]
    finally:
        with market_area:
            market = choice("Market convention", list(curves.FREQUENCY), suggested, "curve_market", "Choose a market")
    settlement_dates(prices)
    terms = {}
    coupons = prices.loc[~data.bill_mask(prices)]
    needs_terms = ("maturity_date" not in prices or prices.maturity_date.isna().any()
                   or not coupons.empty and ("coupon_pct" not in coupons or coupons.coupon_pct.isna().any()))
    with st.expander("Bond terms", expanded=needs_terms):
        term_files = source_files("terms", label="Terms and dated issue characteristics")
        if term_files:
            term_tables, term_settings = source_tables("terms", term_files)
            if set(tables).intersection(term_tables):
                raise ValueError("Choose separate sources for prices and bond terms.")
            terms = bond_inputs("terms", term_tables, term_settings, terms=True)
    if not market:
        bond_preview(area, prices, selected)
        raise ValueError("Choose the market convention in Edit data.")
    contracts = mapped_bonds(terms, asof) if terms else None
    frame = data.prepare_bonds(prices, market, terms=contracts)
    source = data.bond_history(frame, {col: col for col in frame}, market, None, market, start, asof)
    history = source["history"]
    dates = pd.DatetimeIndex(history)
    frequency, weekly = sampling(data.source_frequency(dates), "book") if len(dates) > 1 else ("", False)
    sample = frame.loc[source.pop("sample")]
    bond_preview(area, sample, selected)
    issues = sample.groupby("quote_date").issue_id.nunique()
    conventions = [k.split("_")[0].capitalize() for k in ("clean_price", "dirty_price")
                   if k in sample and sample[k].notna().any()]
    basis = " / ".join(conventions) + " per 100" if conventions else "Bill yields"
    summary.caption(f"{market} · {source['currency']} · {basis}  \n{short_dates(dates.min(), dates.max())} · "
                    f"{len(dates):,} dates · {sample.issue_id.nunique():,} issues")
    failures = {d: msg for d, msg in history.items() if isinstance(msg, str)}
    retrospective = bool(data.valuation_timing(sample, source["asof"]))
    with st.expander("Source details", expanded=bool(failures)):
        if retrospective:
            st.caption("Retrospective prices · Some publication times are unknown or later than the quote date.")
        for name, (raw, options) in {**inputs, **terms}.items():
            attrs = raw.attrs
            st.caption(f"{name} · Header row {attrs['header']} · {attrs['blanks']} blank rows · "
                       f"{attrs['footer']} footers · {options['date_format'] or 'Automatic dates'} · "
                       f"Decimal separator {options['decimal'] or 'automatic'}")
        for day, message in failures.items():
            st.warning(f"{day:%Y-%m-%d} · {message}")
        if len(dates) > 1:
            st.dataframe(issues.reset_index(name="Issues").rename(columns={"quote_date": "Quote date"}),
                         hide_index=True, alt="Distinct issues per quote date before checking eligibility")
    mapped = {**inputs, **terms}
    digests = {raw.attrs["file"]: raw.attrs["digest"] for raw, _ in mapped.values()}
    used = set(source["fields"]) | {"price", "wide_price", "effective_date", "issue_part_1", "issue_part_2", "issue_part_3"}
    columns = tuple((name, tuple((col, k) for col, k in opts["mapping"].items() if k.replace("_mn", "_bn") in used),
                     opts["date_format"], opts["decimal"], opts["coupon_unit"], opts["price_basis"])
                    for name, (_, opts) in mapped.items())
    identity = (columns, source["digest"], source["market"], source["issuer"], source["currency"], start, asof)
    return dict(source, identity=identity, digests=digests, start=start, mode=mode, evaluation=(all_prices, contracts),
                retrospective=retrospective, frequency=frequency, weekly=weekly)


DEFAULT_YEARS = [2, 5, 7, 10]


def source_section(key, files, area, instruments=None):
    problem = key + "_problem"
    if not files and (key == "curve" or state.get("curve_files")):
        state.pop(key + "_market", None)
        state.pop(problem, None)
        return
    summary = area.container(gap=None)
    preview = area.container()
    try:
        with area.expander("Edit data", expanded=state.get(problem, False)):
            if key == "curve":
                source = bond_sources(files, summary, preview)
            else:
                source = pca_sources(files, summary, preview, instruments)
    except (OSError, ValueError) as exc:
        if not state.get(problem):
            state[problem] = True
            st.rerun()
        preview.warning(str(exc))
        return
    state.pop(problem, None)
    return source


def show_sources():
    override = state.get("pca_asof")
    state.effective_cutoff = pd.Timestamp(override) if override else None
    state.cutoff_note = ""
    state.references = {}
    state.pop("curve_compare", None)
    state.pop("gsw_input", None)
    state.daily_input = False
    left, right = st.columns(2)
    with left:
        bonds = source_files("curve", label="**Bond prices**")
    with right:
        external = source_files("pca", label="**External curve (optional)**")
    instruments = st.container()
    left, right = st.columns(2) if bonds and external else (st, st)
    load_bonds(source_section("curve", bonds, left))
    panel = source_section("pca", external, right, instruments)
    if bonds or external:
        analysis_period()
    active = state.get("panel", {})
    if panel and panel["market"] != "Yield curve":
        load_pca(panel)
    elif active.get("origin") != "Bond curve" and active:
        candidate = state.references.get(active.get("origin"), {}).get("panel")
        if candidate and candidate["identity"] == active["identity"]:
            load_pca(candidate)
        else:
            reset_panel()


def clear_issues():
    drop_keys("bond_fit_", "bond_terms", "bond_cash", "bond_lot_", "bond_rate_", "bond_funding_",
              "bond_choice", "bond_settlement", "bond_entry_date", "bond_date")


def clear_curves():
    if state.get("panel", {}).get("origin") == "Bond curve":
        reset_panel()
    if state.pop("bond_active_fit", None) is not None:
        clear_issues()
        state.bond_review = True
        state.pop("bond_valuation_source", None)
    drop_keys("curve_result", "curve_rates", "curve_compare", "curve_section", "curve_view", "curve_unit",
              "rv_", "valuation_issue", "bond_analysis")


def load_bonds(source):
    previous = state.get("curve_source", {})
    if not previous and not source:
        return
    if not source or previous.get("identity") != source["identity"]:
        clear_curves()
        if not source:
            state.pop("curve_source", None)
            if issue_research:
                state.analysis = "PCA"
                st.rerun()
            return
        state.pop("curve_date", None)
        if set(state.get("curve_effects", ())) - set(source["fields"]):
            state.pop("curve_effects", None)
            st.warning("An issue effect is no longer available. Review the fit settings.")
    elif state.get("panel", {}).get("origin") == "Bond curve":
        if any(previous[k] != source[k] for k in ("mode", "frequency", "weekly")):
            reset_panel()
        else:
            state.panel["digests"] = source["digests"]
    if any(previous.get(k) != source[k] for k in ("frequency", "weekly")):
        drop_keys("rv_")
    state.curve_source = source


def effect_label(name):
    for prefix in curves.BASKETS:
        if name.startswith(prefix):
            label = prefix.rstrip("_").replace("_", " ").capitalize().replace("ctd", "CTD")
            return f"{label} · {name[len(prefix):].replace('_', ' ').upper()}"
    return {"issue_date": "Issue age", "amount_outstanding_bn": "Amount outstanding",
            "net_flow_bn": "Market flows", "repo_specialness_bp": "Repo specialness",
            "bid_ask_price": "Bid–ask spread", "benchmark": "Benchmark status",
            "on_the_run": "On-the-run", "first_off_the_run": "First off-the-run"}.get(name, name)


def us_treasury(source):
    return (source["market"] == "US Treasury" and source["currency"] == "USD"
            and source["issuer"].lower() in data._MARKETS["US Treasury"][1])


def method_label(method, source):
    if us_treasury(source):
        if method == "Monotone convex":
            return "Monotone convex (US Treasury, from 6 Dec 2021)"
        if method == "Svensson":
            return "Svensson (Federal Reserve GSW, from 1980)"
    return method


def fit_settings(source, method):
    if method not in curves.BOOK:
        return 0, (), (), None, method
    settings = dict(on_change=clear_curves, persist_state="session")
    fields = source["fields"]
    baskets = [k for k in fields if k.startswith(curves.BASKETS)]
    options = [k for k in (*curves.EFFECTS, *baskets) if k in fields]
    if set(state.get("curve_effects", ())) - set(options):
        state.pop("curve_effects", None)
    text = ""
    with st.expander("Fit settings"):
        if method == curves.BOOK[0]:
            text = st.text_input("Spline knots (years)", ", ".join(map(str, curves.KNOTS)), key="curve_knots", **settings)
            st.caption("Natural cubic spline of −log D(t) on ACT/365 fixed payment times.")
        else:
            st.caption("Seven exponential terms with a fitted decay rate and D(0) = 1.")
        losses = [v for v in curves.LOSSES if v != curves.LOSSES[2] or "price_variance" in fields]
        if state.get("curve_loss") not in losses:
            state.pop("curve_loss", None)
        loss = st.selectbox("Loss", losses, key="curve_loss", **settings)
        limit = st.checkbox("Exclude maturities below one year", True, key="curve_minimum", **settings)
        effects = st.multiselect("Issue effects", options, format_func=effect_label, key="curve_effects",
                                 disabled=not options, placeholder="Curve only", **settings)
        st.caption("Coupons follow Actual/Actual ICMA with following business-day payments. No extrapolation.")
    knots = ()
    if method == curves.BOOK[0]:
        try:
            knots = tuple(curves.knot_grid([n.strip() for n in text.split(",")]))
        except ValueError:
            raise ValueError("Enter increasing, comma-separated knots in years, beginning at zero.") from None
    return int(limit), knots, tuple(effects), loss, method


def fit_problem(section, settings):
    if "error" in section:
        return section["error"]
    _, knots, effects, loss, method = settings
    if method in curves.BOOK:
        bonds = section["bonds"]
        count = (len(knots) - 1 if knots else 7) + len(effects)
        if len(bonds) <= count:
            return f"{len(bonds)} bonds available for {count} parameters. Include more eligible bonds or reduce the fit."
        for field in effects + (("price_variance",) if loss == curves.LOSSES[2] else ()):
            if problem := curves.effect_problem(bonds, field):
                return problem


def bond_yields(section):
    bonds = section.get("bonds")
    if bonds is None or bonds.empty:
        return
    figure = diagnostics.issue_scatter(bonds, "ytm", "Yield to maturity (%)")
    pca_chart(figure, "Observed bond yields by contractual maturity", 365, key="market_yields")
    dates = bonds.settlement_date.dt.strftime("%d %b %Y").unique()
    st.caption(f"{len(bonds):,} eligible issues · Settlement {', '.join(dates)}")


def effect_order(field):
    if field in ("amount_outstanding_bn", "issue_date"):
        return 0 if field == "amount_outstanding_bn" else 1
    for i, names in enumerate((("schatz", "fgbs"), ("bobl", "fgbm"), ("bund", "fgbl"), ("buxl", "fgbx")), 2):
        if field.startswith("deliverable_") and any(k in field for k in names):
            return i
    return 6


YIELD_RESIDUAL = "Yield residual (bp)"


def show_valuations(result, currency):
    bonds = result["bonds"]
    unit = st.segmented_control("Residual units", ["Price per 100", "Basis points"], required=True,
                                default="Price per 100", key="curve_unit", label_visibility="collapsed",
                                persist_state="session")
    field, label = ("residual", currency) if unit == "Price per 100" else ("residual_bp", "bp")
    sample = bonds.loc[bonds.independent & np.isfinite(bonds[field])]
    if sample.empty:
        st.info("All issues are mechanically repriced or outside the supported range. No independent residuals.")
    else:
        title = f"Price residual ({label})"
        figure = diagnostics.issue_scatter(sample, field, title)
        pca_chart(figure, f"{title} by maturity", 365, key="curve_" + field)
        st.caption(f"Mean absolute price residual · {sample[field].abs().mean():.5g} {label} · {len(sample):,} issues")
    coefficients = result["coefficients"]
    if not coefficients.empty:
        st.subheader("Regression coefficients")
        table = [[effect_label(k), coefficients[k], curves.effect_unit(k)] for k in sorted(coefficients.index, key=effect_order)]
        st.dataframe(pd.DataFrame(table, columns=["Independent variable", "Coefficient estimate", "Unit"]),
                     hide_index=True, alt="Jointly estimated price effects and delivery premia")
    with st.expander("Bond valuations", key="curve_valuations", on_change="rerun") as view:
        if not view.open:
            return
        st.caption("Prices and BPV per 100. A positive price residual or a negative yield residual indicates richness.")
        labels = {"issue_id": "Issue ID", "maturity_date": "Maturity", "ytm": "Yield to maturity (%)",
                  "fitted_ytm": "Fitted yield to maturity (%)", "spread_bp": YIELD_RESIDUAL, "status": "Status",
                  "coupon_pct": "Coupon (%)", "clean_price": "Clean price", "accrued": "Accrued",
                  "dirty_price": "Observed dirty", "common_price": "Common value", "premium": "Issue effect",
                  "fitted_price": "Fitted dirty", "bpv": "BPV", "residual": f"Price residual ({currency})",
                  "residual_bp": "Price residual (bp)"}
        table = bonds.filter(items=labels).copy()
        table.loc[~bonds.independent & bonds.fitted_price.notna(), "status"] = "Mechanically fitted"
        table[["ytm", "fitted_ytm"]] *= 100
        st.dataframe(table.rename(columns=labels), hide_index=True, placeholder="—",
                     alt="Bond yields to maturity, price and yield residuals, valuation status and BPVs")
        if not coefficients.empty:
            issue = st.selectbox("Issue contributions", list(bonds.issue_id), key="valuation_issue")
            parts = result["contributions"].loc[bonds.issue_id == issue].iloc[0].rename(index=effect_label)
            parts.loc["Total issue effect"] = parts.sum()
            st.dataframe(parts.to_frame(f"{currency} per 100"), alt="Contributions to the fitted issue price")


def curve_panel(source, rates, years):
    mode = source["mode"]
    rates = rates.dropna()
    if len(years) < 2 or len(rates) < 2 + (mode == "Changes"):
        return
    meta = pd.DataFrame({"File": "Fitted curve", "Column": rates.columns, "Unit": "decimal", "Maturity": years},
                        index=rates.columns.rename("Label"))
    meta = data.coordinates(meta, "Yield curve")
    result = state.curve_result
    panel = make_panel(rates, dict(rates.iloc[:0].items()), meta, "Yield curve", source["currency"], mode,
                       source["start"], source["asof"], source["frequency"], source["weekly"],
                       (source["identity"], result["settings"]), source["digests"], clock="book")
    return dict(panel, origin="Bond curve", issuer=source["issuer"], nominal=True, method=result["settings"][-1],
                method_label=method_label(result["settings"][-1], source), kind="Par", retrospective=source["retrospective"])


YIELD_LABELS = {"Par": "Par yields", "Continuous zero": "Continuously compounded zero-coupon yields",
                "Annual zero": "Annually compounded zero-coupon yields"}


def yield_axis(kind):
    if kind == "Par":
        return "Par yield (%)"
    return "Zero-coupon yield (%)" if kind in ("Continuous zero", "Annual zero") else "Yield (%)"


def comparison_caption(gap, weekly):
    paired = gap.loc[benchmarks.comparison_dates(gap, weekly)].to_numpy()
    finite = np.isfinite(paired)
    dates = finite.any(axis=1).sum()
    if dates:
        st.caption(f"Mean absolute difference · {np.abs(paired[finite]).mean():.2f} bp · "
                   f"{dates:,} common date{'s' if dates != 1 else ''}")
    else:
        st.warning("No common dates with comparable yields.")


def compare_curves(ref, source, years):
    result = state.curve_result
    key = (ref["identity"], source["identity"], result["settings"], years)
    if state.get("curve_compare", (None,))[0] != key:
        compared = benchmarks.compare(ref, result["history"], source["market"], years, par=state.curve_rates,
                                      asof=source["asof"], issuer=source["issuer"])
        state.curve_compare = key, compared
    return state.curve_compare[1]


def show_yields(source, ref, day, years):
    """Inspect one date at full precision. Only the historical summary is sampled weekly."""
    gap = message = None
    if source:
        rates, errors = state.curve_rates
        points = pd.DataFrame({"Fitted": rates.loc[day].to_numpy() * 100}, index=years)
        kind = "Par"
        if ref:
            try:
                fitted, other, gap = compare_curves(ref, source, years)
                if other.loc[day].notna().any():
                    kind = ref["kind"]
                    points["Fitted"] = fitted.loc[day] / 100
                    points["External"] = other.loc[day] / 100
                    points["Difference (bp)"] = gap.loc[day]
                    errors = gap.attrs["errors"]
                else:
                    message = ref["errors"].get(day, "No matching external observation on this quote date.")
            except ValueError as exc:
                message = str(exc)
        if day in errors and day not in state.curve_rates[1]:
            st.warning(errors[day])
    else:
        kind = ref["kind"]
        points = ref["levels"].loc[day].sort_index().to_frame("External") / 100
        message = ref["errors"].get(day)
    label = yield_axis(kind)
    convention = f" · {ref['compounding']} compounding" if kind in ("Continuous zero", "Annual zero") else ""
    st.markdown(f"**{label}**{convention} · {day:%d %b %Y}")
    chart = points.filter(items=["Fitted", "External"]).dropna(axis=1, how="all")
    if not chart.empty:
        pca_chart(diagnostics.yield_comparison(chart, label), f"{label} by maturity on {day:%Y-%m-%d}", 365,
                  key="curve_yields")
    if gap is not None:
        comparison_caption(gap, ref["weekly"] or source["weekly"])
    if message:
        st.warning(message)
    if points.notna().any().any():
        points.insert(0, "Maturity", points.index.map(tenor))
        if ref and "direct" in ref and "External" in points:
            points["External source"] = ["Published quote" if t in ref["direct"] else "Derived" for t in points.index]
        columns = {k: f"{k} {label.lower()}" for k in ("Fitted", "External")}
        formats = {columns["Fitted"]: "{:.4f}", columns["External"]: "{:.4f}", "Difference (bp)": "{:.2f}"}
        st.table(points.rename(columns=columns).style.format(formats, na_rep="—"), hide_index=True, border="horizontal",
                 height=360 if len(points) > 8 else "content",
                 alt=f"{label} by maturity and fitted minus external differences in basis points")
    return kind != "Par" or (source and "External" in points and ref["provider"] == benchmarks.GSW
                             and state.curve_result["settings"][-1] in curves.BOOK)


def fit_warnings(source, day, current, method):
    """Report the inspected date and flag problems elsewhere in the fitted sample."""
    notes = [w for w in current.get("warnings", ()) if w != "Approximate Treasury inputs"]
    if "anchors" in current:
        anchors = current["anchors"]
        replacements = anchors.loc[anchors.substitution]
        if not replacements.empty:
            first = replacements.iloc[0]
            notes.append(f"Substituted inputs ({len(replacements)}) · {first.sector} {first.issue_id} · {first.source}")
    routine = ("Below the minimum remaining maturity.", "Only nominal fixed-rate bullet issues are supported.")
    excluded = [s for s in current.get("excluded", ()) if not s.endswith(routine)]
    if excluded:
        notes.append(f"{len(excluded)} excluded · {excluded[0]}")
    if "curve_result" in state:
        history = state.curve_result["history"]
        start = {"Monotone convex": "2021-12-06", "Svensson": "1980-01-01"}.get(method)
        if start and us_treasury(source) and min(history) < pd.Timestamp(start):
            notes.append("Some dates precede the official introduction of this method.")
        errors = state.get("curve_rates", (None, {}))[1]
        failed = {d: r["error"] for d, r in history.items() if "error" in r}
        incomplete = {d: reason for d, reason in errors.items() if d not in failed}
        for label, problems in (("Fit failed", failed), ("Incomplete yields", incomplete)):
            if problems:
                date = day if day in problems else next(iter(problems))
                notes.append(f"{label} on {len(problems)} of {len(history)} dates · {date:%Y-%m-%d} · {problems[date]}")
        if not current.get("warnings"):
            other = next(((d, r["warnings"][0]) for d, r in history.items() if r.get("warnings")), None)
            if other:
                notes.append(f"{other[0]:%Y-%m-%d} · {other[1]}")
    if notes:
        st.warning(" · ".join(notes))


def output_changed():
    drop_keys("curve_rates", "curve_compare")
    if state.get("panel", {}).get("origin") in ("Bond curve", "Fed GSW parameters"):
        reset_panel()


def quote_section(source, day, settings):
    if "curve_result" in state:
        return state.curve_result["history"][day]
    minimum, method = settings[0], settings[-1]
    key = (source["identity"], day, method, minimum)
    if state.get("curve_section", (None,))[0] != key:
        section = curves.cross_section(source["history"][day], source["market"], minimum,
                                       when_issued=method in curves.TREASURY)
        state.curve_section = key, section
    return state.curve_section[1]


def curve_controls(source, day, settings, button):
    history, market = source["history"], source["market"]
    current = quote_section(source, day, settings)
    result = state.get("curve_result")
    problem = None if result else fit_problem(current, settings)
    if button.button("Fit curve", type="primary", key="curve_run", width="stretch",
                     disabled=bool(problem and len(history) == 1)):
        progress = st.progress(0., text="Fitting dated curves…")
        try:
            fitted = curves.fit_history(history, market, *settings, progress=progress.progress,
                                        prepared=None if result else {day: current})
        finally:
            progress.empty()
        clear_curves()
        state.curve_result = dict(history=fitted, settings=settings, source=source["identity"])
        current = fitted[day]
        problem = None
    if problem:
        st.warning(problem)
    return current


def pca_history(source, years, different_convention):
    st.subheader("Principal Component Analysis")
    refs = state.references
    choices = {k: v["panel"] for k, v in refs.items() if "panel" in v and (years or k != "Fed GSW parameters")}
    if "curve_rates" in state:
        try:
            panel = curve_panel(source, state.curve_rates[0], years)
            if panel:
                choices["Bond curve"] = panel
        except ValueError as exc:
            st.warning(str(exc))
    active = state.get("panel", {}).get("origin")
    if len(choices) > 1:
        chosen = st.selectbox("PCA history", list(choices), index=list(choices).index(active) if active in choices else None,
                              placeholder="Choose a history", key="curve_pca_source", label_visibility="collapsed",
                              persist_state="session")
    else:
        chosen = next(iter(choices), None)
    panel = choices.get(chosen)
    if panel:
        dates = panel["levels"].index[int(panel["mode"] == "Changes"):]
        label = panel.get("method_label") or refs[chosen]["provider"]
        kind = YIELD_LABELS.get(panel["kind"], "Unspecified yield convention")
        tenors = ", ".join(panel["meta"].Maturity.map(tenor))
        frequency = panel["frequency"] or "Frequency unknown"
        note = "Local par yields" if chosen == "Bond curve" and different_convention else kind
        st.caption(f"{label} · {note} · {tenors} · {frequency} {panel['mode'].lower()} · "
                   f"{short_dates(dates[0], dates[-1])} · {len(dates):,} observations")
    else:
        st.caption("Choose a history for PCA." if choices else "PCA requires two maturities and two common observations.")
    return panel


def show_curves(source):
    refs = state.references
    name = st.selectbox("External curve", list(refs), key="selected_reference") if len(refs) > 1 else next(iter(refs), None)
    ref = refs.get(name)
    info = source or ref
    dates = sorted(source["history"] if source else ref["levels"].index)
    if not dates:
        st.info("No eligible quotes in the selected period.")
        return
    span = short_dates(dates[0], dates[-1]) if len(dates) > 1 else f"{dates[0]:%d %b %Y}"
    cutoff = f" · Cutoff {info['asof']:%d %b %Y}" if info["asof"] != dates[-1] else ""
    st.caption(f"{info['issuer'] or info['provider']} · {info['currency']} · {span}{cutoff}")
    view = "Fitted curve"
    date_area = st
    if source:
        selector, date_area, button = st.columns([3, 1.3, 1], vertical_alignment="bottom")
        methods = [m for m in curves.METHODS if us_treasury(source) or m not in curves.TREASURY]
        if state.get("curve_method") not in methods:
            state.pop("curve_method", None)
        method = selector.selectbox("Estimation method", methods, key="curve_method", on_change=clear_curves,
                                    format_func=lambda m: method_label(m, source), persist_state="session")
        settings = fit_settings(source, method)
    day = dates[-1]
    if len(dates) == 1:
        date_area.markdown(f"Quote date · {day:%d %b %Y}")
    else:
        if state.get("curve_date") not in dates:
            state.pop("curve_date", None)
            if source:
                # Start with observable yields, but leave every failed date available for inspection.
                for candidate in reversed(dates):
                    if len(quote_section(source, candidate, settings).get("bonds", ())):
                        state.curve_date = candidate
                        break
        day = date_area.selectbox("Quote date", dates[::-1], format_func=lambda d: f"{d:%Y-%m-%d}", key="curve_date",
                                  width="stretch" if source else 220, persist_state="session",
                                  on_change=change_quote_date)
    if source:
        current = curve_controls(source, day, settings, button)
        view = "Bond yields"
        if "curve_result" in state:
            view = st.segmented_control("Curve view", ["Bond yields", "Residuals", "Fitted curve"],
                                        default="Fitted curve", required=True, key="curve_view", persist_state="session",
                                        label_visibility="collapsed")
        else:
            st.markdown("**Bond yields**")
    years = tuple(sorted(state.get("curve_years", DEFAULT_YEARS)))
    if view == "Fitted curve" and (source or name == "Fed GSW parameters"):
        years = tuple(sorted(st.multiselect("Output maturities", range(1, 36), default=DEFAULT_YEARS,
                                            format_func=tenor, key="curve_years", persist_state="session",
                                            on_change=output_changed)))
        if not years:
            st.info("Choose at least one output maturity.")
        elif "Fed GSW parameters" in refs and tuple(refs["Fed GSW parameters"]["levels"].columns) != years:
            parameter_history(years)
            ref = refs.get(name)
    if years and "curve_result" in state and "curve_rates" not in state:
        state.curve_rates = curves.par_history(state.curve_result["history"], years, source["market"])
    different = False
    if view == "Bond yields":
        bond_yields(current)
    elif view == "Residuals":
        if "error" not in current:
            show_valuations(current, source["currency"])
    elif years or not source and name != "Fed GSW parameters":
        different = show_yields(source, ref, day, years)
    if source:
        fit_warnings(source, day, current, method)
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(height="stretch"):
            panel = pca_history(source, years, different)
        if st.button("Use for PCA", key="curve_use", disabled=panel is None, width="stretch"):
            load_pca(panel)
            state.update(analysis="PCA", page="individual")
            st.rerun()
    with right:
        problem = valuation_problem()
        with st.container(height="stretch"):
            st.subheader("Bond Relative Value")
            st.caption(problem or f"{day:%d %b %Y} · {valued(current['bonds']).sum():,} valued issues")
        st.button("Analyse bonds", key="rv_open", disabled=bool(problem), width="stretch",
                  on_click=state.update, kwargs={"analysis": "Bond RV", "page": "rich_cheap"})


def drop_keys(*prefixes):
    for key in list(state):
        if key.startswith(prefixes):
            del state[key]


def clear_confirmation():
    state.pop("confirmed", None)
    state.pop("side", None)
    clock = state.get("panel", {}).get("clock", "pca")
    schedule = state.get(clock + "_schedule")
    if schedule and schedule[1] == "confirmed spread" and page != "sources":
        state.panel["equal_time"] = False
        state.pop(clock + "_schedule", None)
        state.pop(clock + "_equal_time", None)
    clear_issues()
    drop_keys("bond_scale")
    state.pop("tests", None)
    clear_results()


def revoke():
    state.pop("draft", None)
    state.pop("pc_residual", None)
    clear_confirmation()


def reset_panel():
    revoke()
    drop_keys("pc_", "bond_", "explore_")
    for key in ("panel", "basis"):
        state.pop(key, None)


def reset_legs():
    revoke()
    drop_keys("pc_anchor", "pc_weight", "pc_external", "pc_restrict", "pc_size")


def reset_view(*, keep_direction=False):
    reset_legs()
    state.pop("pc_legs", None)
    if not keep_direction:
        state.pop("pc_direction", None)
        state.pop("pc_regression_factors", None)


def clear_execution():
    state.pop("execution_result", None)


def change_direction(side_changed=True):
    if side_changed:
        clear_issues()
    drop_keys("bond_cash", "execution_")
    for key in ("carry", "stop_type", "size_rule", "size_cap"):
        state.pop(key, None)


def model_key(name):
    """Keep the issue's model results and persistent widgets separate from the portfolio."""
    return "rv_ou_" + name if issue_research else name


def clear_passage():
    if issue_research:
        state.pop(model_key("passage_result"), None)
        return
    drop_keys("bond_cash", "bond_date")
    state.pop("passage_result", None)
    clear_execution()


def clear_results():
    change_direction(False)
    drop_keys("passage_", "bond_date")
    for key in ("fit", "simulation", "simulations", "parameter", "refit_seed", "pc_overlay",
                "cost", "drawdown_limit", "tolerance", "show_sharpe"):
        state.pop(key, None)


def observation_unit(series, frequency=None):
    frequency = frequency or series.attrs["frequency"]
    if frequency == "Daily" and series.index.day_of_week.max() >= 5:
        return "observations"
    return PERIODS[frequency]


def period(series, noun="observation"):
    dates = f"{series.index[0]:%Y-%m-%d} to {series.index[-1]:%Y-%m-%d}"
    return f"{dates} · {len(series):,} {noun}{'s' if len(series) != 1 else ''}"


def short_dates(start, end):
    return f"{start.day} {start:%b %Y} – {end.day} {end:%b %Y}"


def pca_period(levels, mode):
    changes = f" · {len(levels) - 1:,} changes" if mode == "Changes" else ""
    return period(levels, "level") + changes


def title(key):
    if key == "diagnostics" and issue_research:
        return "Model Diagnostics"
    if key == "maturities" and not state.get("panel", {}).get("ordered", True):
        return "Asset Selection"
    return PAGES[key][1]


def header():
    _, _, help_text = PAGES[page]
    if issue_research:
        help_text = {
            "diagnostics": "Check the active residual's empirical changes and dispersion. A stationarity pass "
                           "does not establish that the combined residual follows an OU process.",
            "precision": "Assess uncertainty by simulating and refitting residual histories under the fitted OU model.",
            "distributions": "Inspect residual forecasts before redemption. Residual Sharpe measures convergence "
                             "only. Outright curve risk, carry, financing and costs can change the cash result.",
            "execution": "Compare holding with exits chosen at entry. Simulations use residual levels on "
                         "observation dates. Later prices are indicative marks for evaluation only.",
        }.get(page, help_text.replace("spread levels", "residual levels"))
    panel = state.get("panel", {})
    if page == "distributions" and not issue_research:
        if panel.get("frequency") == "Daily":
            help_text += " One week represents five daily observations."
        elif panel.get("frequency") in ("Monthly", "Quarterly", "Annual"):
            help_text += " One week falls between observations. The forecast uses OU model interpolation."
    if panel.get("mode") == "Changes":
        if page == "idea":
            help_text = ("Choose a shock one standard deviation above or below the factor’s sample mean. "
                         "All other factors are held fixed.")
        elif page == "maturities":
            help_text = ("Compare observed changes with changes reconstructed from the retained factors. "
                         "Choose the maturities that best express your view.")
    if page not in RV_PAGES and panel.get("market") != "Yield curve":
        help_text = help_text.replace("maturity", "instrument").replace("maturities", "instruments")
        help_text = help_text.replace("yields", "quotes").replace("curve reconstructed", "quotes reconstructed")
    with st.container(horizontal=True, vertical_alignment="center", wrap=False, key="page_header"):
        st.title(title(page))
        # Native disclosure supports touch and keyboard without a Python rerun.
        st.html(f"""
            <style>
            .st-key-page_header {{overflow:visible}}
            .rv-help {{position:relative; font-size:1rem}}
            .rv-help summary {{cursor:pointer; list-style:none; text-align:center; width:2.5rem;
                line-height:2.5rem; font-size:1.35rem; color:inherit}}
            .rv-help span {{display:none; position:absolute; z-index:20; right:0; top:100%;
                width:min(20rem,75vw); padding:.85rem 1rem; text-align:left; font:400 .93rem/1.5 sans-serif;
                background:white; color:#252b2e; border:1px solid #aeb8b8; border-radius:.4rem}}
            .rv-help summary:hover span,.rv-help summary:focus-visible span,.rv-help[open] span {{display:block}}
            </style>
            <details class="rv-help"><summary aria-label="About {title(page)}" aria-describedby="page-explanation">
            ⓘ<span id="page-explanation">{help_text}</span></summary></details>
        """, width="content")


def position_label(draft):
    label = f"{factor_name(draft['view'])} · " + " / ".join(draft["legs"])
    if draft.get("external"):
        return label + " · External residual"
    return label + (" · External hedge incomplete" if draft.get("pending") else "")


def context_line():
    if issue_research:
        if page not in RESEARCH | {"rv_carry"} or "rv_sample" not in state:
            return
        sample = state.rv_sample
        method = method_label(state.curve_result["settings"][-1], state.curve_source)
        position = active_trade()
        label = trade_formula(position) if position else f"{sample.name} · Issue research"
        st.caption(f"{state.curve_source['market']} · {method} · {label} · {YIELD_RESIDUAL} · "
                   f"{sample.attrs['frequency']} · {period(sample)}")
        return
    if page in RV_PAGES or page in ("sources", "curves", "bonds") or "panel" not in state:
        return
    panel = state.panel
    if page == "maturities" and (view := complete_view()):
        st.markdown(f"**{trade_context(view, panel)}**")
    elif page in ("hedge", "exposure", "stability"):
        draft = state.get("draft") if page == "stability" else None
        view = draft["view"] if draft else state.pc_view
        legs = draft["legs"] if draft else [name for name in panel["levels"] if name in state.get("pc_legs", [])]
        names = "–".join(leg_labels(panel, legs))
        if view.startswith("PC"):
            label = f"{factor_name(view)} · {direction_label()} · {names} {trade_shape(panel, len(legs))}"
        else:
            label = f"{view} · {names}" if names else view
        if draft:
            if draft["local"] is not None:
                label += " · Restricted hedge"
            if draft["external"]:
                label += " · External residual"
            label += f" · {panel['mode']} · {panel['frequency'] or 'Frequency unknown'} · {panel['unit']}"
            label += " · " + short_dates(*state.basis["x"].index[[0, -1]])
        st.caption(label)
    elif "draft" in state and page not in ("individual", "structure", "factors", "external", "idea"):
        status = "Confirmed" if "confirmed" in state else "Draft"
        label = f"{status} · {position_label(state.draft)} · {panel['unit']} · {panel['frequency']}"
        if page in ("distributions", "execution"):
            label += " · " + (state.get("side") or "No position")
        if "confirmed" in state and (page == "spread" or page in RESEARCH):
            label += " · " + period(state.confirmed["series"])
        st.caption(label)
    else:
        st.caption(f"{panel['market']} · {panel['mode']} · {panel['unit']} · "
                   f"{panel['frequency'] or 'Frequency unknown'} · {period(panel['levels'], 'level')}")


def in_route(key):
    if key in ("sources", "curves") or key in RESEARCH:
        return True
    return (key in RV_PAGES or key in ("rv_trade", "rv_carry")) == issue_research


def locked(key, reason):
    if not in_route(key):
        return "Switch analysis routes to open this page."
    if key == "sources":
        return None
    if key == "curves":
        return None if "curve_source" in state or state.get("references") else "Select a reference or bond prices on Sources."
    if key == "rv_trade" and not state.get("rv_ids"):
        return "Choose Build trade on Valuation History."
    if key in RV_PAGES or key == "rv_trade":
        return valuation_problem()
    if key in RESEARCH or key in ("spread", "rv_carry"):
        if issue_research:
            if key in ("rv_carry", "execution") and not active_trade():
                return "Confirm a position on Trade Construction."
            if "rv_sample" not in state:
                return "Analyse an issue or confirm a position first."
            reason = state.rv_ou_tests["reason"]
            if reason:
                return reason
            if key in ("rv_carry", "execution") and not rv_steps(state.rv_sample):
                return "Choose a forecast horizon before redemption on Rich/Cheap Analysis."
        else:
            if "confirmed" not in state:
                return "Confirm a spread on Hedge Stability."
            if key in RESEARCH and reason:
                return title("spread") + " · " + reason
        if key in FIT_PAGES | {"rv_carry"} and model_key("fit") not in state:
            return "Fit OU on OU Estimation."
        if issue_research and key in ("distributions", "passage") and state.rv_sample.attrs["limit"] < 1:
            return "The next observation would reach or pass redemption."
        return None
    if "panel" not in state:
        if "curve_source" in state or state.get("references"):
            return "Confirm a history on Yield Curves."
        return "Select at least two comparable series on Sources."
    if key == "hedge":
        view = complete_view()
        if not view:
            return "Complete your view on Trade Idea."
        if view != EXISTING and len(state.get("pc_legs", [])) != required_legs(view):
            return f"Choose {required_legs(view)} instruments on {title('maturities')}."
    if key in ("exposure", "stability", "bonds"):
        if key == "bonds" and state.panel["market"] != "Yield curve":
            return "Bond calculations require a yield curve on Sources."
        if "draft" not in state:
            return "Define a position on Hedge Ratios."
        if key == "bonds" and (state.draft["external"] or state.draft.get("pending")):
            return "Bond calculations require a basket without an external hedge on Hedge Ratios."
    return None


def sidebar(reason):
    with st.sidebar.container(gap=None):
        section = None
        for key, (group, *_) in PAGES.items():
            if key == "individual" and "curve_source" in state:
                st.space(8)
                st.segmented_control("Analysis", ["PCA", "Bond RV"], required=True, key="analysis",
                                     width="stretch", on_change=state.update, kwargs={"page": None})
            if not in_route(key) or key == "curves" and locked(key, reason):
                continue
            if group != section:
                st.space(8)
                st.markdown(f"**{group}**")
                section = group
            why = locked(key, reason)
            st.button(title(key), key=key, width="stretch", size="medium", wrap=False,
                      type="primary" if page == key else "tertiary", disabled=bool(why), help=why,
                      on_click=state.update, kwargs={"page": key})


def forward(key, label=None):
    if not locked(key, reason):
        st.button(label or title(key), key=f"next_{key}", icon=":material/arrow_forward:", icon_position="right",
                  on_click=state.update, kwargs={"page": key})


def show_stationarity(tests, sample):
    def row(name, null, result):
        if result is None:
            return name, null, None, None, None, None
        stat, lags, p, bound, reject = result
        label = f"p {bound} {p:.2f}" if bound else f"{p:.5g}"
        return name, null, stat, lags, label, "Reject H0" if reject else "Do not reject H0"

    st.subheader(f"Stationarity tests · {sample}", help=(
        "Both tests include an intercept and no trend. ADF uses AIC to select lags. Its alternative is "
        "stationarity around a constant mean. KPSS tests against nonstationarity. Its long-run variance uses "
        "AR(1) prewhitening, automatic Bartlett bandwidth selection and recolouring. The table shows ADF lags "
        "and the KPSS bandwidth. KPSS p-values are approximate. The conventional asymptotic reference values "
        "have not been recalibrated for prewhitening. A dash indicates an unavailable result."
    ))
    adf, kpss = tests
    table = pd.DataFrame([
        row("ADF", "The series has a unit root.", adf),
        row("KPSS (AR(1) prewhitening)", "The series is stationary around a constant mean.", kpss),
    ], columns=["Test", "Null hypothesis", "Statistic", "Lags / bandwidth", "p-value", "Decision at 5%"])
    st.dataframe(table, hide_index=True, placeholder="—",
                 column_config={"Statistic": st.column_config.NumberColumn(format="%.5g"),
                                "Lags / bandwidth": st.column_config.NumberColumn(format="%d")},
                 alt=f"ADF and KPSS results for {sample.lower()} at the 5% significance level")


def plot_history(series, differences=None):
    figure = diagnostics.history(series, differences=differences)
    key = "levels" if differences is None else "changes"
    st.echarts_chart(figure, height=315, theme=None, key=key, alt=figure["yAxis"]["name"] + " by date")


def show_history(series):
    st.subheader(series.name)
    gaps = series.index.to_series().diff().dt.days
    st.caption(f"Days between observations · Min {gaps.min():g}   Max {gaps.max():g}")
    plot_history(series)
    st.text(diagnostics.summary(series))
    show_changes(series)


def show_changes(series):
    changes = diagnostics.changes(series)
    if page == "individual":
        st.caption(f"First differences · {period(changes)}")
    plot_history(series, differences=changes)
    st.text(diagnostics.summary(changes))
    return changes


def show_spread(series, tests, reason):
    plot_history(series)
    st.text(diagnostics.summary(series))
    if state.confirmed["external"]:
        st.caption("Ordinary ADF reference distributions on estimated residuals do not give a formal "
                   "Engle–Granger test.")
    show_stationarity(tests["levels"], "Levels")
    if reason:
        st.warning(reason)
    else:
        st.text("Eligible for mean reversion analysis.")
    show_differences(series, tests)


def show_differences(series, tests):
    with st.expander("First differences", key=model_key("differences"),
                     on_change="rerun" if issue_research else "ignore") as view:
        if issue_research and not view.open:
            return
        changes = show_changes(series)
        if "changes" not in tests:
            tests["changes"] = diagnostics.stationarity(changes)
        differences = tests["changes"]
        show_stationarity(differences, "First differences")
        support, explanation = diagnostics.joint_stationarity(*differences)
        st.caption(explanation)
        st.subheader("Order of integration")
        st.text(diagnostics.integration_order(tests["evidence"], support))


def screen(series, source):
    identity = source, diagnostics.STATIONARITY_SPECIFICATION
    if state.get("tests", {}).get("identity") != identity:
        if page in ("factors", "idea", "maturities"):
            return "Review the confirmed position on Spread."
        clear_results()
        state.tests = dict(identity=identity, **diagnostics.level_tests(series))
    tests = state.tests
    reason = tests["reason"]
    if not time_ready(series):
        reason = "Check the frequency and gaps on Sources."
    if reason and "fit" in state:
        clear_results()
    if page == "spread":
        show_spread(series, tests, reason)
    return reason


EXISTING = "Existing portfolio"
DIRECTIONAL = "Directional bond selection"
CONDOR = "Residual after three factors"
FACTOR_DIRECTIONS = {"Increase": 1, "Decrease": -1}
SHOCK_LABELS = {"Increase": "Positive shock (+1 SD)", "Decrease": "Negative shock (−1 SD)"}


def pca_chart(figure, alt, height=290, *, key=None):
    st.echarts_chart(figure, height=height, theme=None, alt=alt, key=key)


def factor_name(name):
    return "Factor " + name[2:] if name and name.startswith("PC") and name[2:].isdigit() else name


def direction_label():
    return SHOCK_LABELS[state.pc_direction] if state.basis["changes"] else state.pc_direction


def chart_period(frame):
    frequency = state.panel["frequency"] or "Frequency unknown"
    return f"{frequency} · {period(frame)}"


def dated_chart(values, label, key=None, *, right=None, height=310, limits=None, selected=None, frequency=None, mean=None):
    """Leave a break in the displayed line wherever observation periods are missing."""
    dates = values.index
    frequency = state.panel["frequency"] if frequency is None else frequency
    if frequency and len(dates) > 1:
        if frequency == "Daily":
            days = dates.to_numpy(dtype="datetime64[D]")
            gaps = np.busday_count(days[:-1] + np.timedelta64(1, "D"), days[1:]) > 0
        else:
            gaps = np.diff(dates.to_period(data.PERIOD[frequency]).asi8) > 1
        if gaps.any():
            blank = dates[:-1][gaps] + pd.Timedelta(days=1)
            values = values.reindex(dates.union(blank))
    figure = diagnostics.timeline(values, label, right, selected=selected)
    if key == "rv_comparison":
        for line, count in zip(figure["series"], values.count()):
            if count == 1:
                line.update(showSymbol=True, symbol="circle")
    if mean is not None:
        figure["series"][0]["markLine"]["data"].append(
            dict(yAxis=mean, lineStyle=dict(type="dashed", color=diagnostics.ACCENT)))
    if limits:
        figure["yAxis"].update(min=limits[0], max=limits[1])
    pca_chart(figure, " and ".join(values.columns) + " by observation date", height, key=key)


def history_chart(series, unit, height=235):
    st.markdown(f"**{series.name}**")
    dated_chart(series.to_frame(), f"Value ({unit})", height=height)
    last = f"{series.iloc[-1]:+.6g} {unit}" if pd.notna(series.iloc[-1]) else "unavailable"
    st.caption(f"{chart_period(series)} · Latest {last}")


def profile_chart(panel, values, label, key, *, bars=True):
    axis, meta = "Instrument", panel["meta"]
    if panel["market"] == "Yield curve":
        axis = "Maturity"
        values = values.set_axis(meta.Maturity.map(tenor))
    elif panel["market"] == "Swap forwards":
        length = meta.End - meta.Start
        if np.allclose(length, length.iloc[0]):
            axis = f"Start of {length.iloc[0]:g}Y forward (years)"
            values = values.set_axis([f"{a:g}" for a in meta.Start])
        else:
            axis = "Forward start × length"
            values = values.set_axis([f"{a:g}Y × {d:g}Y" for a, d in zip(meta.Start, length)])
    elif panel["market"] == "Sovereign CDS":
        axis = "Issuer"
    figure = diagnostics.profile(values, axis, label, bars)
    if key == "pc_residuals":
        line = figure["series"][0]
        line.update(barWidth="40%", itemStyle=dict(color="#b1b4b8", borderColor=diagnostics.INK, borderWidth=1))
        line["markLine"]["lineStyle"].update(color=diagnostics.INK, width=1.5)
    pca_chart(figure, f"{label} by {axis.lower()}", key=key)


def relationship(fit, x, y, key):
    figure = diagnostics.scatter(fit["x"], fit["y"], x, y, fit)
    pca_chart(figure, f"{y} regressed on {x} with the latest pair marked", key=key)
    stats = f"y = {fit['slope']:.4g}x {fit['intercept']:+.4g}"
    stats += f" · R² {fit['r2']:.4g}"
    st.caption(f"{stats} · Correlation {fit['corr']:+.3f}  \n{chart_period(fit['x'])}")


# Reuse exploratory calculations when the analyst changes the display.
cache_result = st.cache_data(show_spinner=False, scope="session", max_entries=4)
bucket_estimates = cache_result(diagnostics.buckets)
pair_regression = cache_result(pca.regress)
rolling_correlation = cache_result(pca.rolling)
scenario_moves = cache_result(pca.scenario)
scenario_shock = cache_result(pca.external_shock)
scenario_hedge = cache_result(pca.hedge)


def rolling_chart(y, x, key):
    count = len(y.index.intersection(x.index))
    if count < 3:
        st.info("Rolling correlation requires three matched observations.")
        return
    window = st.number_input("Rolling window (matched observations)", 3, count, min(count, 26),
                             key=key, persist_state="session")
    values = rolling_correlation(y, x, window).iloc[window - 1:]
    if values.isna().all():
        st.info("Too little variation to estimate rolling correlations.")
        return
    history_chart(values.rename(f"{y.name} vs {x.name}"), "correlation")


def pair_inputs(names, key, labels=("Horizontal axis", "Vertical axis")):
    with st.container(horizontal=True):
        x = st.selectbox(labels[0], names, key=key + "_x", format_func=factor_name, persist_state="session")
        y = st.selectbox(labels[1], [i for i in names if i != x], key=key + "_y",
                         format_func=factor_name, persist_state="session")
    return x, y


def regression_start(series, key, **options):
    return st.date_input("Regression start", None, min_value=series.index[0].date(),
                         max_value=series.index[-1].date(), key=key, persist_state="session", **options)


@st.cache_data(show_spinner=False, scope="session", max_entries=1)
def external_comparison(scores, aligned):
    """Match external observations independently without changing the PCA dates."""
    rows, fits = [], {}
    for name, x in aligned.items():
        matches = x.dropna()
        row = {"Series": name, "N": len(matches), "First match": matches.index.min(), "Last match": matches.index.max()}
        for pc, score in scores.items():
            try:
                fit = fits[name, pc] = pca.regress(score, x)
                row[pc] = fit["corr"]
            except ValueError:
                row[pc] = np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("Series"), fits


def explore_external(panel, b):
    factors = b["factors"]
    if not factors:
        st.info("Comparisons require an identifiable factor.")
        return
    selected = external_series(panel, "explore", many=True)
    if not selected:
        st.info("Choose one or more explanatory columns for exact-date comparisons.")
        return
    quotes, _, _ = selected
    scores = b["scores"][factors]
    aligned = quotes.reindex(b["levels"].index)
    if b["changes"]:
        aligned = aligned.diff().iloc[1:]
        st.caption("Changes require quotes at both factor interval endpoints.")
    table, fits = external_comparison(scores, aligned)
    st.subheader("Correlations")
    main = table[factors[:3]].rename(columns=factor_name)
    correlation_matrix(main, "Signed correlations with factors", row_height=None)
    st.caption(f"{chart_period(scores)} · Exact matches by variable. Dashes mean too little overlap or variation.")
    for name, last in table["Last match"].items():
        if pd.notna(last) and last < scores.index[-1]:
            st.warning(f"Stale comparison · {name} last matched on {last:%Y-%m-%d}.")
    with st.expander("Matching dates, counts and further factors"):
        details = table.drop(columns=factors[:3]).rename(columns=factor_name)
        correlation_matrix(details, "Exact matched dates, sample sizes and remaining correlations",
                           columns=[factor_name(pc) for pc in factors[3:]], row_height=None)
        st.caption("Trending levels and searches across relationships can produce misleading correlations.")
    with st.container(horizontal=True):
        name = st.selectbox("Explanatory series", list(quotes), key="explore_series", persist_state="session")
        pc = st.selectbox("Factor", factors, format_func=factor_name, key="explore_factor", persist_state="session")
        start = regression_start(scores, "explore_start")
    fit = fits.get((name, pc))
    if start:
        fit = pair_regression(scores[pc], aligned[name], start)
    if not fit:
        st.info("At least three matched observations with variation in both series are needed.")
        return
    unit, external_unit = panel["unit"], quotes.attrs["units"][name]
    y, x = fit["y"].rename(factor_name(pc)), fit["x"].rename(name)
    dated_chart(pd.concat([x, y], axis=1), external_unit, "explore_chart", right=unit)
    st.caption(f"{chart_period(y)} · Matched observations for the selected regression.")
    relationship(fit, f"{name} ({external_unit})", f"{factor_name(pc)} ({unit})", "explore_fit")
    with st.expander("Residuals and rolling correlation", key="explore_details", on_change="rerun") as details:
        if details.open:
            history_chart(fit["residual"], unit)
            rolling_chart(y, x, "explore_roll")


def variance_percent(value):
    return "<0.001%" if 0 < value < .001 else f"{value:.3f}%"


def show_structure(panel, b):
    factors, v, unit = b["factors"], b["loadings"], panel["unit"]
    st.subheader("Explained variance")
    shares = 100 * b["shares"]
    bars = shares.set_axis([str(i + 1) for i in range(len(shares))]).to_frame("Explained variance")
    figure = diagnostics.profile(bars, "Component number", "Explained variance")
    figure["color"] = list(diagnostics.PALETTE)
    figure["series"][0]["colorBy"] = "data"
    figure["yAxis"].update(min=0, max=100, axisLabel=dict(formatter="{value}%"))
    figure["dataset"]["source"]["Percentage"] = shares.map(variance_percent).to_numpy()
    figure["tooltip"].update(trigger="item", formatter="Factor {b} · {@Percentage}")
    pca_chart(figure, "Percentage of variance explained by each component", 245, key="pc_variance")
    eigenvalue = "Eigenvalue" if unit == "dimensionless" else f"Eigenvalue ({unit}²)"
    table = pd.DataFrame({eigenvalue: b["values"], "Explained variance": shares,
                          "Cumulative explained variance": 100 * b["shares"].cumsum()})
    table = table.rename(index=factor_name).reset_index()
    st.dataframe(table.style.format({
        eigenvalue: lambda x: f"{x:.3g}" if 0 < x < .005 else f"{x:.2f}",
        "Explained variance": variance_percent, "Cumulative explained variance": variance_percent,
    }), hide_index=True, row_height=28, alt="Eigenvalues and individual and cumulative explained variance")
    if b["rank"] < len(shares):
        st.warning(f"Only {b['rank']} of {len(shares)} directions have measurable variance.")
    if factors:
        st.subheader("Eigenvectors")
        shown = factors[:3]
        if len(factors) > 3:
            extra = st.selectbox("Additional factor", factors[3:], index=None, key="pc_extra",
                                 format_func=factor_name, persist_state="session", width=250)
            if extra:
                shown.append(extra)
        loadings = v[shown].rename(columns=factor_name).rename_axis("Instrument")
        if panel["market"] == "Yield curve":
            loadings = loadings.set_axis(panel["meta"].Maturity.map(tenor))
        figure = diagnostics.profile(loadings, loadings.index.name, "Sensitivity")
        pca_chart(figure, "Factor sensitivities in instrument order", key="pc_loadings_chart")
        st.dataframe(loadings, row_height=28, alt="Normalized eigenvectors in chart order",
                     column_config={c: st.column_config.NumberColumn(format="%+.3f") for c in loadings})
        st.caption("Each dimensionless coefficient gives the change in one quote for a one-unit increase "
                   "in that factor, holding all other factors fixed.")
        if panel["market"] == "Volatility surface":
            volatility_loadings(b, panel["meta"])


def volatility_loadings(b, meta):
    factors, v = b["factors"], b["loadings"]
    with st.expander("Loading surface", key="pc_loading_surface", on_change="rerun") as surface:
        if surface.open:
            pc = st.selectbox("Loading", factors, format_func=factor_name, key="pc_surface", persist_state="session")
            grid = pca.surface(v[pc], meta.Expiry, meta.Underlying)
            st.caption("Expiry by underlying tenor (years) · Missing coordinates are blank.")
            st.dataframe(grid.rename(columns=lambda t: f"{t:g}Y"), placeholder="",
                         alt=f"{factor_name(pc)} loading surface")
    if len(factors) > 1:
        with st.expander("Loading pairs", key="pc_loading_pairs", on_change="rerun") as pairs:
            if pairs.open:
                x, y = pair_inputs(factors, "pc_loadings")
                chart = diagnostics.scatter(v[x], v[y], f"{factor_name(x)} loading", f"{factor_name(y)} loading")
                pca_chart(chart, "Instrument sensitivities to two selected factors", key="pc_loading_pair")
                st.caption("Each point represents one instrument.")


def show_factors(panel, b):
    if b["factors"]:
        factor_history_chart(panel, b)
        monitor_factors(panel, b)
        if len(b["factors"]) > 1:
            factor_correlations(b["scores"][b["factors"]])


@st.fragment
def factor_history_chart(panel, b):
    factors, unit = b["factors"], panel["unit"]
    solo = st.selectbox("Inspect one factor", factors, index=None, key="pc_solo", persist_state="session",
                        format_func=factor_name, placeholder="Leading factors", width=250)
    shown = [solo] if solo else factors[:3]
    right = f"Score ({unit})" if panel["market"] == "Yield curve" and len(shown) == 3 else None
    values = b["scores"][shown].rename(columns=factor_name)
    dated_chart(values, f"Score ({unit})", "pc_histories_chart", right=right, height=375 if solo else 320)
    st.caption(f"{chart_period(values)} · Raw factor scores. Circles mark the last observation.")


def factor_summary(b):
    if "pc_summary" not in state:
        state.pc_summary = pca.monitor(b, estimate_ou=time_ready(b["levels"]))
    return state.pc_summary


def factor_table(panel, table, labels, alt):
    if "Half-life" in table:
        freq = panel["frequency"]
        levels = panel["levels"]
        clock = observation_unit(levels, freq) if data.regular(levels.index, freq) else "observations"
        labels["Half-life"] = f"Half-life ({clock})"
    if "View" in table:
        labels["View"] = "View"
    config = {name: st.column_config.NumberColumn(format="%.2f" if key == "Z" else "%.4g")
              for key, name in labels.items() if key != "View"}
    st.dataframe(table[list(labels)].rename(index=factor_name, columns=labels), placeholder="—", row_height=28,
                 column_config=config, alt=alt)


def monitor_factors(panel, b):
    st.subheader("Summary statistics")
    table, unit = factor_summary(b), panel["unit"]
    current = "Latest change" if b["changes"] else "Current"
    labels = {"Current": f"{current} ({unit})", "SD": f"Std. dev. ({unit})", "Z": "Z-score"}
    if "OU mean" in table:
        labels["OU mean"] = f"OU mean ({unit})"
    factor_table(panel, table, labels, "Summary statistics for all identifiable factors")
    if "OU mean" in table:
        st.caption("Z-scores use the historical mean of zero. The OU model estimates its own equilibrium and half-life.")
        for pc, error in table.Reason[table.Reason != ""].items():
            st.caption(f"{factor_name(pc)} · {error}")
    elif not b["changes"]:
        st.caption("OU estimates require a known frequency. For irregular intervals, select equal observation time on Sources.")


def correlation_window(dates):
    bounds = pca.window_bounds(dates)
    if bounds is None:
        st.info("No shorter calendar window contains at least three observations.")
        return None
    low, high = bounds
    value = min(high, max(low, state.get("correlation_months", 6)))
    months = st.number_input("Window (months)", low, high, value=value, width=180, key="pc_roll_months",
                             persist_state="session", help="Shared by Factor Histories and Hedge Stability.")
    state.correlation_months = months
    return months


@st.fragment
def factor_correlations(scores):
    st.subheader("Correlation between factors")
    months = correlation_window(scores.index)
    if months is None:
        return
    dates, matrix = pca.recent_correlations(scores, months)
    st.caption(period(scores.loc[dates]))
    correlation_matrix(matrix.rename(index=factor_name, columns=factor_name), "Recent factor correlations")
    with st.expander("Rolling correlation", key="pc_roll", on_change="rerun") as rolling:
        if rolling.open:
            x, y = pair_inputs(list(scores), "pc_rolling", ("First factor", "Second factor"))
            series = pca.rolling_factors(scores[[x, y]], months)
            if series.notna().any():
                dated_chart(series.to_frame(), "Correlation", "pc_rolling_chart", limits=(-1, 1), height=245)
            else:
                st.info("No complete window has three observations and variation in both factors.")


def complete_view():
    view = state.get("pc_view")
    if view in (EXISTING, DIRECTIONAL, CONDOR):
        return view
    if view and view in state.basis["factors"] and state.get("pc_direction") in FACTOR_DIRECTIONS:
        return view


def view_input(panel, b):
    options = list(b["factors"])
    if panel["market"] == "Yield curve" and "PC1" in options:
        options.append(DIRECTIONAL)
    if b["rank"] > 3 and all(f in options for f in ("PC1", "PC2", "PC3")):
        options.append(CONDOR)
    with st.container(horizontal=True):
        view = st.selectbox("View", [*options, EXISTING], index=None, key="pc_view", persist_state="session",
                            placeholder="Choose a factor or portfolio", format_func=factor_name, on_change=reset_view)
        if view in b["factors"]:
            label = "shock" if b["changes"] else "direction"
            st.selectbox(f"Factor {label}", list(FACTOR_DIRECTIONS), index=None, key="pc_direction",
                         placeholder=f"Choose a {label}", format_func=SHOCK_LABELS.get if b["changes"] else str,
                         persist_state="session", on_change=reset_view, kwargs={"keep_direction": True})


def implied_yields(panel, loading, move):
    changes = panel["mode"] == "Changes"
    column = "Yield contribution (bp)" if changes else "Yield change"
    table = pd.DataFrame({
        "Maturity": panel["meta"].Maturity.map(tenor),
        "Eigenvector": loading,
        column: move,
        "Bond price": np.sign(move).map({-1: "↑", 0: "—", 1: "↓"}),
    })
    colors = {"↑": "color: #15803d", "↓": "color: #dc2626", "—": ""}
    formats = {"Eigenvector": "%+.3f", column: "%+.3f" if changes else "%+.2f bp"}
    description = "Yield contributions" if changes else "Implied yield changes"
    st.dataframe(table.style.apply(lambda col: col.map(colors), subset=["Bond price"]),
                 column_config={k: st.column_config.NumberColumn(format=v) for k, v in formats.items()},
                 hide_index=True, row_height=28, alt=f"{description} and bond price direction by maturity")


def show_idea(panel, b):
    summary = st.container()
    view_input(panel, b)
    if not b["factors"]:
        return
    view = complete_view()
    table = factor_summary(b).assign(View="No view")
    if view in b["factors"]:
        table.at[view, "View"] = direction_label()
    with summary:
        st.subheader("Factor summary")
        factor_table(panel, table, {"Z": "Z-score"}, "Historical statistics and your view on each factor")
    if view not in b["factors"]:
        return

    name, direction = factor_name(view), state.pc_direction
    st.markdown(f"**{trade_context(view)}**")
    sign = FACTOR_DIRECTIONS[direction]
    loading = b["loadings"][view]
    move = loading * (sign * table.at[view, "SD"])
    is_yield = panel["market"] == "Yield curve"
    if b["changes"]:
        label = "Contribution to change"
        quote = "yield" if is_yield else "quote"
        caption = f"Contributions to {quote} changes from the selected factor shock, holding all other factors fixed."
    else:
        label = "Yield change" if is_yield else "Quote change"
        caption = f"{name} {'rises' if sign > 0 else 'falls'} by one standard deviation. All other factors are held fixed."
    unit = "percentage points" if panel["unit"] == "%" else panel["unit"]
    profile_chart(panel, move.to_frame(name), f"{label} ({unit})", "pc_idea_chart")
    if is_yield:
        implied_yields(panel, loading, move)
    st.caption(caption)


def required_legs(view):
    if not view or view == EXISTING:
        return 0
    return 4 if view == CONDOR else 1 if view == DIRECTIONAL else int(view[2:])


def trade_shape(panel, n):
    names = {1: "Single instrument"}
    if panel["ordered"]:
        names = {1: "Outright", 2: "Spread", 3: "Butterfly", 4: "Condor"}
    return names.get(n, f"{n}-instrument basket")


def trade_context(view, panel=None):
    if not view.startswith("PC"):
        return view
    legs = required_legs(view)
    parts = [factor_name(view), direction_label()]
    if panel:
        parts.append(trade_shape(panel, legs))
    hedges = {1: "No earlier factors to hedge", 2: "Hedge Factor 1", 3: "Hedge Factors 1 and 2"}
    parts.append(hedges.get(legs, f"Hedge Factors 1–{legs - 1}"))
    return " · ".join(parts)


def leg_input(panel, view):
    n = required_legs(view)
    names = list(panel["levels"])
    selected = st.multiselect("Instruments" + (f" · select {n}" if n else ""), names, max_selections=n or None,
                              key="pc_legs", persist_state="session", on_change=reset_legs)
    if not selected or (n and len(selected) != n):
        return []
    return [name for name in names if name in selected]


def relative_value_table(panel, current):
    labels = np.sign(current).map({-1: "Rich", 0: "Neutral", 1: "Cheap"})
    table = pd.DataFrame({"Maturity": panel["meta"].Maturity.map(tenor),
                          "Residual (bp)": current, "Relative value": labels})
    colors = {"Rich": "background-color: #faebdd; color: #733b14",
              "Cheap": "background-color: #e2effa; color: #18476e", "Neutral": ""}
    st.dataframe(table.style.apply(lambda col: col.map(colors), subset=["Relative value"]),
                 column_config={"Residual (bp)": st.column_config.NumberColumn(format="%+.2f"),
                                "Relative value": st.column_config.TextColumn(help="Relative to the reconstructed curve.")},
                 hide_index=True, row_height=28, alt="Yield residuals and value relative to the reconstructed curve")


def residual_history(residual, date, unit, tolerance):
    name = st.selectbox("Residual history", list(residual), key="pc_residual_history", persist_state="session")
    series = residual[name]
    if series.abs().max() <= tolerance[name]:
        series = pd.Series(0., index=series.index, name=name)
    value, sd = series.at[date], series.std(ddof=1)
    z = (value - series.mean()) / sd if np.isfinite(sd) and sd > tolerance[name] else np.nan
    label = f"Residual ({unit})"
    dated_chart(series.to_frame(), label, "pc_history_chart", height=245, selected=date)
    st.caption(f"Selected observation · {date:%Y-%m-%d}")
    summary = pd.DataFrame([[value, sd, z]], columns=[label, f"Historical SD ({unit})", "Z-score"])
    formats = ("%+.2f", "%.2f", "%+.2f") if unit == "bp" else ("%+.4g", "%.4g", "%+.2f")
    st.dataframe(summary, hide_index=True, row_height=28, placeholder="—",
                 column_config={c: st.column_config.NumberColumn(format=f) for c, f in zip(summary, formats)},
                 alt=f"{name} residual at the selected date and full-sample dispersion")


@cache_result
def screen_maturities(b, view, date):
    """Keep the original PCA fixed and match both regressions to the residual date."""
    n = required_legs(view)
    levels = b["levels"].loc[:date]
    sample = dict(b, levels=levels, scores=b["scores"].loc[:date, [view]])
    rows = []
    for legs in combinations(levels, n):
        # Match the spread and butterfly conventions. Anchor larger baskets at +1 on the first leg.
        anchor = legs[1] if n in (2, 3) else legs[0]
        try:
            weights = pca.hedge(b, legs, anchor, -1 if n == 3 else 1, view)
        except (ValueError, np.linalg.LinAlgError):
            continue
        position = pca.project(levels, b["center"], weights)
        fits = {}
        full = pca.regressions(sample, position, fits=fits).at[view, "R²"]
        recent = pca.regressions(sample, position, months=6).at[view, "R²"]
        y = fits[view]["y"]
        sd = y.std(ddof=1)
        z = (y.iloc[-1] - y.mean()) / sd if sd > 0 else np.nan
        rows.append((legs, z, full, recent))
    z_label = "Change Z-score" if b["changes"] else "Spread Z-score"
    columns = ["Maturities", z_label, f"R² with {view}", "R² last 6 months"]
    return pd.DataFrame(rows, columns=columns).sort_values(columns[2], ascending=False, kind="stable")


def maturity_table(panel, b, view, date):
    table = screen_maturities(b, view, date)
    legs = table["Maturities"].tolist()
    names = dict(zip(b["levels"], leg_labels(panel, list(b["levels"]))))
    table["Maturities"] = ["–".join(names[i] for i in row) for row in legs]
    shape = trade_shape(panel, required_legs(view)).lower()
    if len(table) != 1:
        shape = "butterflies" if shape == "butterfly" else shape + "s"
    st.markdown(f"**{view} · {direction_label()} · {len(table):,} possible {shape}**")

    def select():
        rows = state.pc_candidates["selection"]["rows"]
        reset_legs()
        state.pc_legs = list(legs[rows[0]]) if rows else []

    selected = set(state.get("pc_legs", []))
    checked = [i for i, row in enumerate(legs) if set(row) == selected]
    if "pc_candidates" not in state or state.pc_candidates["selection"]["rows"] != checked:
        state.pc_candidates = {"selection": {"rows": checked, "columns": [], "cells": []}}

    _, z, full, recent = table.columns
    style = table.style.format({z: "{:z.2f}", full: "{:.2%}", recent: "{:.2%}"}, na_rep="—")
    st.dataframe(style, key="pc_candidates", on_select=select, selection_mode="single-row",
                 hide_index=True, row_height=28, placeholder="—", alt=f"Possible maturities for {view}")


def show_residuals(panel, b):
    view = complete_view()
    if view == EXISTING:
        st.info("Choose the instruments and enter signed weights on Hedge Ratios.")
    elif not view:
        st.info("Complete your view on Trade Idea to select instruments.")
    if not view or view == EXISTING:
        choices = [k for k in range(b["rank"] + 1) if k not in b["tied_splits"]]
        k = st.selectbox("Retained factors for inspection", choices, index=int(1 in choices), key="pc_retain",
                         persist_state="session")
    else:
        k = 1 if view == DIRECTIONAL else required_legs(view) - 1
    if state.get("pc_projection", (None,))[0] != k:
        state.pc_projection = (k, *pca.reconstruct(b, k))
    _, fitted, residual = state.pc_projection
    x, unit = b["x"], panel["unit"]
    if unit == "%":
        unit = "percentage points"
    count = ("Zero", "One", "Two", "Three")[k] if k <= 3 else k
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader(f"{count}-factor residuals")
        date = sampled_date("Display date", x.index[::-1], "pc_display_date")
    interval = f"{date:%Y-%m-%d}"
    if b["changes"]:
        previous = b["levels"].index[x.index.get_loc(date)]
        interval = f"{previous:%Y-%m-%d} to {date:%Y-%m-%d}"
        st.caption(f"Quote changes · {interval}")
    if k == 0:
        st.caption("Residuals measure deviations from the sample mean.")
    if view == DIRECTIONAL:
        st.caption("The selected bond retains directional risk.")

    # Ignore roundoff from subtracting reconstructed quotes at the original quote scale.
    tolerance = 32 * np.finfo(float).eps * x.abs().max()
    current = residual.loc[date]
    current = current.mask(current.abs() <= tolerance, 0.)
    profile_chart(panel, current.to_frame("Residual"), f"Residual ({unit})", "pc_residuals")
    if panel["market"] == "Yield curve" and not b["changes"]:
        relative_value_table(panel, current)
    if view and view != EXISTING:
        if panel["ordered"] and view in b["factors"] and k >= 1:
            maturity_table(panel, b, view, date)
        leg_input(panel, view)

    generated = panel.get("origin") in ("Bond curve", "Fed GSW parameters")
    yield_type = panel.get("kind", "Par").lower()
    heading = f"Input {yield_type} yields and PCA reconstruction" if generated else "Observed and reconstructed quotes"
    with st.expander(heading, key="pc_curves", on_change="rerun") as curves_view:
        if curves_view.open:
            values = pd.DataFrame({"Observed": x.loc[date], "Reconstructed": fitted.loc[date]})
            if generated:
                field = "yield changes" if b["changes"] else "yields"
                values.columns = [f"Input {yield_type} {field}", "PCA reconstruction"]
            label = "Yield" if panel["market"] == "Yield curve" else "Quote"
            if b["changes"]:
                label += " change"
            quote_unit = unit if b["changes"] else panel["unit"]
            profile_chart(panel, values, f"{label} ({quote_unit})", "pc_curve", bars=False)
            basis = "the retained factors" if k else "the sample mean"
            quote = "input" if generated else "observed"
            st.caption(f"{interval} · Reconstruction uses {basis}. Residuals are {quote} minus reconstructed values.")
    with st.expander("Individual residual history", key="pc_history", on_change="rerun") as history:
        if history.open:
            residual_history(residual, date, unit, tolerance)


def describe_position(series, panel):
    series.attrs.update(unit=panel["unit"], frequency=panel["frequency"], source="PCA")
    return series


def manual_weights(panel, b, legs):
    nominal = panel["market"] == "Yield curve" and st.checkbox(
        "Use signed bond face amounts", key="pc_weight_face", persist_state="session", on_change=revoke)
    fields = ["Signed face", "BPV", "Face unit"] if nominal else ["Signed quote weight"]
    entries = {}
    if nominal:
        currency = panel["currency"]
        st.caption(f"Positive face means long. BPV is the {currency} loss per 1 bp rise per stated face unit.")
    for name in legs:
        with st.container(horizontal=True):
            entries[name] = [st.number_input(f"{name} · {field}", value=None, format="%.12g",
                             key=f"pc_weight_{field}_{name}", persist_state="session", on_change=revoke)
                             for field in fields]
    if nominal:
        scale = st.number_input(f"Money per synthetic bp ({currency})", value=None, format="%.12g",
                                key="pc_weight_scale", persist_state="session", on_change=revoke)
        if scale is None:
            return None
    if any(None in row for row in entries.values()):
        return None
    amounts = np.array(list(entries.values())).T
    signed = pca.quote_weights(*amounts, scale) if nominal else amounts[0]
    return pca.weights(b, pd.Series(signed, index=legs))


def candidate_weights(panel, b, view, legs, settings):
    if view == EXISTING:
        weights = manual_weights(panel, b, legs)
        return state.get("draft") or make_draft(panel, b, view, legs, weights)
    n = len(legs)
    if panel["ordered"] and n in (2, 3):
        anchor = legs[1]
        sign = 1 if n == 2 else -1
    elif n == 1:
        anchor, sign = legs[0], 1
    else:
        anchor = st.selectbox("Anchor", legs, index=None, key="pc_anchor", persist_state="session", on_change=revoke)
        if anchor is None:
            return None
        sign = None
    restricted = 1 < n < len(b["center"]) and settings.checkbox(
        "Refit PCA on selected legs", key="pc_restrict", persist_state="session", on_change=revoke)
    control = settings if sign else st
    size = control.number_input(f"{anchor} · {'Anchor scale' if sign else 'Signed coefficient'}", value=1.,
                                format="%.12g", key="pc_size", persist_state="session", on_change=revoke)
    if sign and size <= 0:
        raise ValueError("Use a positive scale for the reference position.")
    coefficient = (sign or 1) * size
    if "draft" in state:
        return state.draft
    basis = pca.fit(b["levels"][legs], b["changes"]) if restricted else b
    target = view if view.startswith("PC") else None
    w = pca.hedge(basis, legs, anchor, coefficient, target)
    local = pca.exposures(basis, w) if restricted else None
    w = pca.weights(b, w)
    if restricted and target and abs(w @ b["loadings"][target]) <= np.sqrt(np.finfo(float).eps) * abs(w).sum():
        raise ValueError("This restricted hedge has negligible exposure to the intended broad factor.")
    benchmark = pca.benchmark(legs, anchor, coefficient) if n > 1 else None
    return make_draft(panel, b, view, legs, w, anchor, benchmark, local)


def make_draft(panel, b, view, legs, w, anchor=None, benchmark=None, local=None):
    if w is None:
        return None
    fits = {}
    risk = pca.exposures(b, w, fits=fits)
    position = describe_position(pca.project(panel["levels"], b["center"], w), panel)
    # The covariance fixes the basis up to sign and rotations in tied eigenspaces.
    key = (panel["identity"], tuple(b["center"]), b["cov"].to_numpy().tobytes(), view,
           tuple(legs), anchor, local is not None, tuple(w))
    state.draft = dict(view=view, legs=legs, weights=w, position=position, anchor=anchor, benchmark=benchmark,
                       local=local, risk=risk, fits=fits, key=key, identity=key, series=position,
                       pending=False, external=None)
    return state.draft


def basis_label(draft):
    if draft["view"] == EXISTING:
        return "Supplied weights"
    return "Restricted PCA" if draft["local"] is not None else "Broad PCA"


def hedge_direction(draft):
    view, risk = draft["view"], draft["risk"]["1 SD"]
    sign = FACTOR_DIRECTIONS.get(state.get("pc_direction"))
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("**Direction**", width="content")
        choice = st.selectbox("Direction", list(SIDES), index=None, placeholder="Select direction",
                              label_visibility="collapsed", key="side", width=265, persist_state="session",
                              on_change=change_direction)
        side = SIDES.get(choice)
        if not sign or view not in risk or draft["external"] or draft["pending"]:
            return side
        # The signed one-SD exposures always refer to the broad PCA, even for a restricted hedge.
        move = sign * risk[view]
        if not np.isfinite(move) or abs(move) <= np.sqrt(np.finfo(float).eps) * risk.abs().max():
            return side
        suggestion = "Long spread" if move > 0 else "Short spread"
        unit = diagnostics.change_unit(draft["position"])
        st.badge(f"Suggested · {suggestion}", color="green",
                 help=f"The {factor_name(view)} scenario moves the reference spread by {move:+.4g} {unit}. "
                      "This checks exposure to your view and does not forecast profit.")
    if side and side * move < 0:
        st.caption(f":orange[This position takes the opposite exposure to your {factor_name(view)} view.]")
    return side


def leg_labels(panel, legs):
    if panel["market"] == "Yield curve":
        return panel["meta"].loc[legs, "Maturity"].map(tenor).tolist()
    return legs


def signed_value(x):
    return f"{x:+.3f}" if round(x, 3) else "0.000"


def factor_sensitivities(b, draft, w, axis, labels):
    view = draft["view"]
    n = 3 if view == CONDOR else required_legs(view)
    if not n:
        return
    st.subheader("Factor sensitivities", help=(
        "Change in the reference spread for a one-unit increase in each factor, holding the others fixed."))
    if draft["local"] is not None:
        st.caption("Weights hedge the restricted PCA factors. Sensitivities below use the original PCA factors.")
    factors = b["loadings"].columns[:n]
    table = b["loadings"].loc[w.index, factors].mul(w, axis=0).reset_index(drop=True)
    table.loc[len(w)] = draft["risk"].loc[factors, "Exposure"]
    table = table.rename(columns=factor_name)
    table.insert(0, axis, [*labels, "Total"])
    styled = table.style.format(signed_value, subset=table.columns[1:])
    st.dataframe(styled, hide_index=True, row_height=28,
                 alt="Instrument contributions and total reference spread sensitivity to the original factors")


def spread_definition(panel, labels, w):
    yields = panel["market"] == "Yield curve"
    symbol = "y" if yields else "q"
    escapes = str.maketrans({c: "\\" + c for c in "#$%&_{}"} | {
        "\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"})
    terms = []
    for label, weight in zip(labels, w):
        if not weight:
            continue
        sign = "-" if weight < 0 else "+" if terms else ""
        size = np.format_float_positional(abs(weight), precision=5, fractional=abs(weight) >= 1e-5, trim="-")
        coefficient = "" if size == "1" else size
        name = label.translate(escapes)
        terms.append(rf"{sign}{coefficient}\tilde {symbol}_{{\text{{{name}}},t}}")
    st.subheader("Spread definition")
    st.latex("P_t = " + " ".join(terms))
    unit = "basis points" if panel["unit"] == "bp" else panel["unit"]
    st.caption(f"{'Yields' if yields else 'Quotes'} are expressed in {unit} and centred on their historical means.")


def show_position(panel, b, draft):
    legs, anchor = draft["legs"], draft["anchor"]
    w = draft["weights"][legs]
    labels = leg_labels(panel, legs)
    yields = panel["market"] == "Yield curve"
    axis = "Maturity" if yields else "Instrument"
    st.subheader("PCA-neutral weights" if anchor is not None and len(legs) > 1 else "Reference weights")
    if anchor is not None and len(legs) in (2, 3) and (w.drop(anchor) * w[anchor] >= 0).any():
        st.warning("At least one other coefficient does not have the opposite sign to the anchor.")
    reference = st.container()
    side = hedge_direction(draft)
    coefficient = "Yield coefficient" if yields else "Quote coefficient"
    table = pd.DataFrame({axis: labels, coefficient: w})
    if yields:
        table["Bond position"] = (-(side or 0) * np.sign(w)).map({1: "Long", -1: "Short", 0: "—"})
    reference.dataframe(table, hide_index=True, row_height=28,
                        column_config={coefficient: st.column_config.NumberColumn(format="%+.5f")},
                        alt="Reference coefficients by instrument and bond positions where applicable")
    factor_sensitivities(b, draft, w, axis, labels)
    spread_definition(panel, labels, w)
    if panel["market"] in ("FX", "Commodities", "Volatility surface"):
        st.caption("Quote exposure only. Contract sizes, vega and currency P&L require instrument terms.")


@cache_result
def matched_fits(b, position, months=None):
    fits = {}
    table = pca.regressions(b, position, months, fits=fits)
    return table, fits


def regression_table(table, alt):
    rates = {c: st.column_config.NumberColumn(format="%.5g") for c in table if table[c].dtype.kind == "f"}
    for factor, reason in table["Reason"].items():
        if reason:
            st.caption(f"{factor_name(factor)} · {reason}")
    st.dataframe(table.drop(columns="Reason").rename(index=factor_name), column_config=rates,
                 placeholder="—", alt=alt)


# Clean presentation only. A regression R² has the squared roundoff scale of its correlation.
_ROUNDOFF = 64 * np.finfo(float).eps


def exposure_number(x, scale=0.):
    if abs(x) <= _ROUNDOFF * scale:
        return "0.000"
    return f"{x:.3g}" if 0 < abs(x) < .01 else f"{x:.3f}"


def exposure_percent(r2):
    return f"{100 * r2:.2g}%" if _ROUNDOFF**2 < r2 < .00005 else f"{r2:.2%}"


def position_history(series, name, unit):
    st.subheader(f"Historical {name.lower()}")
    dated_chart(series.to_frame(name), f"{name} ({unit})", "pc_position_history", height=265)
    current, mean, sd = series.iloc[-1], series.mean(), series.std(ddof=1)
    z = (current - mean) / sd if sd > 0 else np.nan
    columns = [f"Current ({unit})", f"Mean ({unit})", f"Std. dev. ({unit})", "Z-score"]
    row = pd.DataFrame([[current, mean, sd, z]], columns=columns)
    style = row.style.format(lambda x: exposure_number(x, sd), subset=columns[:3])
    st.dataframe(style.format("{:z.2f}", subset=["Z-score"], na_rep="—"), hide_index=True, row_height=28,
                 alt="Latest reference position, historical mean, sample standard deviation and Z-score")


def exposure_equation(fit):
    a = fit["intercept"]
    if abs(a) <= _ROUNDOFF * fit["y"].abs().max():
        a = 0.
    if abs(fit["corr"]) <= _ROUNDOFF:
        return f"y = {exposure_number(a)} · R² = 0.000"
    equation = f"y = {exposure_number(fit['slope'])}x"
    if a:
        equation += f" {'+' if a > 0 else '−'} {exposure_number(abs(a))}"
    return f"{equation} · R² = {exposure_number(fit['r2'])}"


def regression_limits(series):
    low, high = min(s.min() for s in series), max(s.max() for s in series)
    if high > low:
        pad = (high - low) * .06
        return low - pad, high + pad


def exposure_row(pc, name, unit, changes, comparisons, first=False, *, key="pc_exposure", recent=None):
    stability = recent is not None
    pairs = [fits[pc] for _, _, fits in comparisons.values() if stability or "slope" in fits[pc]]
    if not pairs:
        return
    shared = None if stability else regression_limits([pair["y"] for pair in pairs])
    x = f"{factor_name(pc)}{' change' if changes else ''}"
    y = f"{name}{' change' if changes else ''}"
    grid = st.grid(len(comparisons), min_column_width=392 if stability else 315)
    for symbol, (label, table, fits) in comparisons.items():
        with grid.cell():
            fit = fits[pc]
            dates = fit["x"].index
            if first:
                help_text = None
                if label == "DV01-neutral" and name == "Butterfly":
                    help_text = ("The DV01-neutral butterfly distributes the offsetting yield exposure equally across "
                                 "the two wings. A parallel shift in yields leaves its value unchanged to first order.")
                st.markdown(f"**{label}**", help=help_text)
                if stability and len(dates):
                    count = "observation" if len(dates) == 1 else "observations"
                    st.caption(f"{short_dates(dates[0], dates[-1])} · {len(dates):,} {count}")
            if stability and dates.empty:
                if first:
                    st.caption("0 matched observations")
                continue
            reason = table.at[pc, "Reason"]
            if reason and not stability:
                st.caption(reason)
                continue
            limits, xlimits = shared, None
            if stability:
                xlimits = regression_limits([fit["x"]])
                ys = [fit["y"]]
                if not reason:
                    ys.append(fit["intercept"] + fit["slope"] * fit["x"])
                limits = regression_limits(ys)
            figure = diagnostics.scatter(fit["x"], fit["y"], f"{x} ({unit})", f"{y} ({unit})",
                                         None if reason else fit, limits, xlimits=xlimits, recent=recent)
            points = figure["series"][0]
            points["symbolSize"] = 7
            title = f"{y} vs {x}"
            if stability and not first:
                title += f" · {label}"
            equation = "y = — · R² = —" if reason else exposure_equation(fit)
            if stability:
                corr = "—" if reason else signed_stat(fit["corr"])
                equation += f" · Correlation = {corr}"
            else:
                points["color"] = diagnostics.PALETTE[0 if symbol == "P" else 1]
                points.pop("markPoint")
            figure["title"] = dict(text=title, subtext=equation, left="center", itemGap=5,
                                   textStyle=dict(fontSize=13), subtextStyle=dict(fontSize=12, color=diagnostics.INK))
            figure["grid"]["top"] = 56
            pca_chart(figure, f"{label} · {title} · {equation}", 350 if stability else 268, key=f"{key}_{symbol}_{pc}")
            if reason:
                st.caption(reason)


def explained_variance(comparisons, factors, view):
    st.subheader("Explained variance", help=(
        "Each percentage measures the proportion of the position’s historical variance explained by the "
        "corresponding factor over the PCA estimation period."))
    values = {}
    for label, table, _ in comparisons.values():
        values[f"{label} R²"] = table.loc[factors, "R²"]
        for pc, reason in table.loc[factors, "Reason"].items():
            if reason:
                st.warning(f"{label} · {factor_name(pc)} · {reason}")
    table = pd.DataFrame(values).rename(index=factor_name).reset_index()
    style = table.style.format(exposure_percent, subset=table.columns[1:], na_rep="—")
    if view in factors:
        style.set_properties(subset=pd.IndexSlice[[factors.index(view)], :],
                             **{"background-color": "#e2effa", "color": "#18476e"})
    st.dataframe(style, hide_index=True, row_height=28, alt="Variance explained by each original PCA factor")


def position_name(panel, draft):
    if draft["external"]:
        return "Internal basket"
    return "Portfolio" if draft["view"] == EXISTING else trade_shape(panel, len(draft["legs"]))


def exposure_factors(factors, view):
    default = factors[:3] + ([view] if view in factors[3:] else [])
    selected = st.multiselect("Factors to display", factors, default, wrap=True,
                              key="pc_regression_factors", persist_state="session", select_all=True,
                              placeholder="Select one or more factors")
    return [pc for pc in factors if pc in selected]


def show_exposure(panel, b, draft):
    unit, factors = panel["unit"], b["factors"]
    view, local, benchmark = draft["view"], draft["local"], draft["benchmark"]
    name = position_name(panel, draft)
    position_history(draft["position"], name, unit)
    if not factors:
        st.info("Individual factor comparisons require an identifiable factor.")
        if draft["external"]:
            history_chart(draft["series"].rename("Final residual"), unit)
        return

    label = "PCA-neutral" if benchmark is not None else name
    if local is not None:
        label = "Restricted hedge"
    comparisons = {"P": (label, draft["risk"], draft["fits"])}
    if benchmark is not None:
        label = "DV01-neutral" if panel["market"] == "Yield curve" else "Parallel-neutral"
        try:
            if "conventional" not in draft:
                fits = {}
                draft["conventional"] = pca.exposures(b, benchmark, fits=fits), fits
            comparisons["C"] = (label, *draft["conventional"])
        except ValueError as exc:
            st.warning(f"{label} comparison unavailable. {exc}")

    st.subheader("Factor regressions" if local is None else "Factor regressions · Original PCA")
    change_unit = diagnostics.change_unit(draft["position"]) if b["changes"] else unit
    for i, pc in enumerate(exposure_factors(factors, view)):
        exposure_row(pc, name, change_unit, b["changes"], comparisons, first=i == 0)

    explained_variance(comparisons, factors, view)
    if local is not None:
        with st.expander("Restricted PCA factors"):
            table = local[["Exposure", "R²"]].rename(index=factor_name)
            scale = draft["weights"].abs().sum()
            formats = {"Exposure": lambda x: exposure_number(x, scale), "R²": exposure_percent}
            st.dataframe(table.style.format(formats, na_rep="—"),
                         row_height=28, alt="Sensitivities and explained variance on the restricted PCA basis")
    if draft["external"]:
        st.subheader("Final residual", help="Regressions use dates shared with the external hedge.")
        history_chart(draft["series"], unit)
        table, _ = matched_fits(b, draft["series"])
        regression_table(table.loc[factors], "Final residual regressions on original factors")
    with st.expander("Scenarios", key="pc_scenarios", on_change="rerun") as scenarios:
        if scenarios.open:
            if draft["external"]:
                st.caption("Scenarios apply to the internal basket P only. The external hedge is excluded.")
            try:
                show_scenario(panel, b, draft["weights"])
            except ValueError as exc:
                st.info(str(exc))


def block_comparison(panel, b, draft, pc):
    st.subheader(f"{factor_name(pc)} loadings")
    st.caption("We estimate the factor again in each period and keep the original spread weights fixed.")
    if draft["external"]:
        st.caption("This comparison uses the internal basket P only.")

    dates = b["levels"].index
    offsets = dates.year - dates[0].year
    minimum = 2 + int(b["changes"])  # Two PCA observations per block, before checking rank.
    lengths = [n for n in (1, 5) if (np.bincount(offsets // n) >= minimum).sum() >= 2]
    if not lengths:
        st.info("The sample is too short to estimate the factor in two calendar periods.")
        return
    if len(lengths) == 1:
        years = lengths[0]
        st.markdown("**Annual**" if years == 1 else "**5 years**")
    else:
        years = st.segmented_control("Block length", lengths, default=1, required=True,
                                     format_func=lambda n: "Annual" if n == 1 else "5 years",
                                     key="pc_years", persist_state="session")
    blocks = draft.setdefault("blocks", {})
    if years not in blocks:
        blocks[years] = pca.stability(b, draft["weights"], years)
    table, profiles = blocks[years]
    selected = table[table.Factor.eq(pc) | table.Factor.isna()]
    unit = diagnostics.change_unit(draft["position"])
    labels, ranges = {}, {"Full sample": short_dates(dates[0], dates[-1])}
    for _, row in selected.iterrows():
        label = row.Block
        if row.Partial:
            label = f"{row.End:%b %Y}"
            if row.Start.year != row.End.year:
                label = f"{row.Start:%b %Y}–{label}"
            elif row.Start.month != row.End.month:
                label = f"{row.Start:%b}–{label}"
        labels[row.Block] = label
        ranges[label] = short_dates(row.Start, row.End)
        if row.Note:
            note = f"{label} · {row.Note}"
            if pd.notna(row.get("Alignment")):
                note += f" Alignment {row.Alignment:.3f}."
            elif "Pair" in table:
                pairs = table.loc[table.Block.eq(row.Block) & table.Pair.str.contains(rf"\b{pc}\b", na=False)]
                for pair, risk in pairs[["Pair", "Joint risk"]].dropna().values:
                    note += f" Joint risk for {pair} is {risk:.3f} {unit}."
            st.caption(note)

    values = {labels[k]: v[pc] for k, v in profiles.items() if pc in v}
    if len(values) < 2:
        st.info(f"At least two periods with an identifiable {factor_name(pc)} are needed for comparison.")
        return
    loadings = pd.DataFrame(values).T.set_axis(leg_labels(panel, list(b["levels"])), axis=1)
    figure = diagnostics.profile(loadings, "Period", f"{factor_name(pc)} coefficient")
    pca_chart(figure, f"Sign-aligned {factor_name(pc)} coefficients by period and instrument", key="pc_blocks_chart")

    columns = ["N", "1 SD", "Exposure"]
    full = draft["risk"].loc[[pc], columns].set_axis(["Full sample"])
    rows = selected.dropna(subset=["Exposure"]).set_index("Block").rename(index=labels)
    summary = pd.concat([full, rows[columns]]).rename_axis("Period").reset_index()
    move = "Contribution to spread change for +1 SD" if b["changes"] else "Spread move for +1 SD"
    move = f"{move} ({unit})"
    summary.columns = ["Period", "Observations", move, "Exposure"]
    style = summary.drop(columns="Exposure").style.format(
        {"Period": lambda name: f"{name} · {ranges[name]}", move: signed_stat})
    st.dataframe(style, hide_index=True, row_height=28,
                 column_config={move: st.column_config.NumberColumn(
                     help="Each row uses the factor’s own standard deviation for that period.")},
                 alt="Spread sensitivity to a one-standard-deviation move in the selected factor")
    with st.expander("Factor loadings"):
        loadings.loc["Full sample"] = b["loadings"][pc].to_numpy()
        loadings = loadings.reindex(summary.Period).assign(Exposure=summary.Exposure.to_numpy())
        st.dataframe(loadings.style.format(signed_stat, na_rep="—"), row_height=28,
                     column_config={"Exposure": st.column_config.NumberColumn(
                         help="Spread sensitivity to a one-unit increase in the factor.")},
                     alt=f"Aligned {factor_name(pc)} loadings and spread exposure per unit")


def show_scenario(panel, b, weights):
    st.caption("Conditional quote moves with no assigned probability.")
    if any("future" in name.lower() for name in panel["levels"]):
        st.caption("Quote moves do not determine futures contract sizes.")
    kind = st.radio("Assumption", ["One factor", "Leading factors", "External shock"], horizontal=True,
                    key="pc_assumption", persist_state="session")
    unit = panel["unit"]
    hedge = None
    if kind == "External shock":
        selected = external_series(panel, "explore_shock")
        if not selected:
            st.info("Supply an explanatory quote and a change in its units.")
            return
        index = selected[0]
        start = regression_start(b["scores"], "explore_shock_start")
        shock = st.number_input(f"Change in {index.name} ({index.attrs['unit']})", value=None,
                                key=f"explore_shock_{index.name}_{index.attrs['unit']}", persist_state="session")
        if shock is None:
            return
        moves, slopes = scenario_shock(b, index, shock, start)
        st.caption("Each identifiable factor change is its fitted slope times the shock. Both endpoints must match.")
        st.dataframe(slopes.rename("Change slope"), alt="Matched change sensitivities")
    else:
        single = kind == "One factor"
        if single:
            factors = [st.selectbox("Moving factor", b["factors"], format_func=factor_name,
                                    key="pc_moving", persist_state="session")]
        else:
            k = st.number_input("Leading factor count", 1, int(b["rank"]), value=1,
                                key="pc_count", persist_state="session")
            factors = list(b["scores"])[:k]
        instruments = list(b["levels"])
        known = st.multiselect("Known quote moves", instruments, max_selections=len(factors),
                               key=f"pc_known_{len(factors)}", persist_state="session")
        if len(known) != len(factors):
            st.caption(f"Supply exactly {len(factors)} known moves.")
            return
        changes = {name: st.number_input(f"Move in {name} ({unit})", value=None,
                                         key=f"pc_move_{name}", persist_state="session") for name in known}
        if None in changes.values():
            return
        moves = scenario_moves(b, changes, factors)
        if not single and len(known) < len(instruments):
            other = st.selectbox("Hedge another quote", [i for i in instruments if i not in known], index=None,
                                 key="pc_other", persist_state="session")
            if other:
                hedge = scenario_hedge(b, known + [other], other)
    st.text(f"Implied change in P · {weights @ moves:+.7g} {unit}")
    table = moves.to_frame(f"Move ({unit})")
    if hedge is not None:
        table["Unit hedge"] = hedge
    st.dataframe(table, alt="Factor-implied moves across the panel")


def signed_stat(value):
    return f"{value:+.3g}" if _ROUNDOFF < abs(value) < .0005 else signed_value(value)


def stability_rows(b, series, name, symbol, full, months, title, factors):
    comparisons = {"full": ("Full sample", *full)}
    recent = []
    if months:
        table, fits = matched_fits(b, series, months)
        first = b["factors"][0]
        recent = fits[first]["x"].index
        if len(recent) and len(recent) == full[0].at[first, "N"]:
            st.info("The selected window covers all matched observations.")
        else:
            comparisons["recent"] = title, table, fits

    unit = diagnostics.change_unit(series) if b["changes"] else series.attrs["unit"]
    for i, pc in enumerate(factors):
        exposure_row(pc, name, unit, b["changes"], comparisons, first=i == 0,
                     key=f"pc_stability_{symbol}", recent=recent)


def hedge_details(panel, b, draft):
    if not b["factors"]:
        st.info("Individual factor comparisons require an identifiable factor.")
        return
    view = st.segmented_control("View", ["Spread correlations", "Eigenvectors over time"],
                                default="Spread correlations", required=True, key="pc_stability_view",
                                label_visibility="collapsed")
    if view == "Eigenvectors over time":
        pc = st.selectbox("Factor to check", b["factors"], format_func=factor_name,
                           key="pc_stability_factor", persist_state="session", width=250)
        block_comparison(panel, b, draft, pc)
        return
    with st.container(horizontal=True):
        months = correlation_window(b["scores"].index)
        shown = exposure_factors(b["factors"], draft["view"])
    if not shown:
        return
    title = "Last month" if months == 1 else f"Last {months} months"
    legend = f'<span style="color:{diagnostics.ACCENT}">◆</span> {title} &nbsp; ' if months else ""
    st.caption(legend + "◯ Latest observation · Each chart uses its own axis limits", unsafe_allow_html=True)
    if draft["external"]:
        st.markdown("**Internal basket P**")
    stability_rows(b, draft["position"], position_name(panel, draft), "P",
                   (draft["risk"], draft["fits"]), months, title, shown)
    if draft["external"]:
        st.markdown("**Final residual e**")
        stability_rows(b, draft["series"], "Residual", "e", matched_fits(b, draft["series"]), months, title, shown)


def hedge_external(panel, draft):
    selected = external_series(panel, "pc_external")
    if not selected:
        raise ValueError("Choose an external series with a quote at the position cutoff.")
    index, later, identity = selected
    start = regression_start(draft["position"], "pc_external_start")
    key = identity, start
    hedge = draft.get("hedge")
    if not hedge or hedge["key"] != key:
        if hedge:
            clear_confirmation()
            state.pop("pc_residual", None)
        result = pca.external_hedge(draft["position"], index, start)
        a, beta = result["intercept"], result["slope"]
        formula = f"e = P − ({a:.8g} {beta:+.8g} × {index.name})"
        hedge = draft["hedge"] = dict(key=key, identity=(identity, start, a, beta),
            intercept=a, slope=beta, formula=formula, r2=result["r2"], period=period(result["x"]),
            series=describe_position(result["series"], panel))
    hedge.update(digests=index.attrs["digests"], later=later)
    st.text(hedge["formula"])
    st.caption(f"P on {index.name} · {hedge['period']} · R² {hedge['r2']:.3%} · "
               f"Slope in {panel['unit']} per {index.attrs['unit']}. Coefficients fixed across all common dates.")
    if st.checkbox("Use this residual", key="pc_residual", persist_state="session", on_change=clear_confirmation):
        draft.update(series=hedge["series"], identity=(draft["key"], hedge["identity"]),
                     external=hedge, pending=False)
    else:
        st.info("Select the residual to continue, or turn off the external hedge to use the basket.")


def show_hedge(panel, b):
    view = state.pc_view
    if panel["market"] == "Swap forwards":
        st.caption("For a spanning swap supply valuation weights under Existing portfolio.")
    if view == EXISTING:
        legs = leg_input(panel, view)
        if not legs:
            return
    else:
        legs = [name for name in panel["levels"] if name in state.pc_legs]
    position = st.container()
    settings = st.expander("Advanced settings", key="pc_advanced")
    with position:
        draft = candidate_weights(panel, b, view, legs, settings)
    if draft is None:
        return
    if settings.checkbox("Hedge against external series", key="pc_external_on",
                         persist_state="session", on_change=revoke):
        draft.update(series=None, external=None, pending=True)
        try:
            with settings:
                hedge_external(panel, draft)
        except ValueError as exc:
            if draft.pop("hedge", None):
                clear_confirmation()
                state.pop("pc_residual", None)
            st.warning(str(exc))
    with position:
        show_position(panel, b, draft)


def confirm_position(panel, draft):
    if draft.get("pending"):
        return
    st.markdown("**Proposed spread**" if "confirmed" not in state else "**Confirmed spread**")
    weights = draft["weights"]
    labels = leg_labels(panel, draft["legs"])
    legs = " · ".join(f"{label} {weight:+.5g}" for label, weight in zip(labels, weights[draft["legs"]]))
    st.caption(f"{basis_label(draft)} · {legs}")
    if draft["external"]:
        st.text(draft["external"]["formula"])
    if "confirmed" in state:
        forward("spread", "View spread")
    elif st.button("Use this spread", key="pc_confirm", type="primary"):
        state.confirmed = {key: draft[key] for key in ("identity", "series", "external", "weights")}
        state.page = "spread"
        st.rerun()


@st.fragment
def compare_series(panel):
    with st.expander("Compare two series", key="pc_compare", on_change="rerun") as comparison:
        if comparison.open:
            values, unit = state.basis["x"], panel["unit"]
            x, y = pair_inputs(list(values), "pc_quotes")
            st.caption(f"{panel['mode']} · Each point represents one date.")
            chart = diagnostics.scatter(values[x], values[y], f"{x} ({unit})", f"{y} ({unit})")
            pca_chart(chart, f"{y} against {x} by observation date", key="pc_quote_pair")


def correlation_color(r):
    if pd.isna(r):
        return ""
    end = (0, 90, 60) if r > 0 else (172, 27, 42)
    rgb = tuple(round(249 + abs(r) * (c - 249)) for c in end)
    text = "#fff" if abs(r) > .75 else "#000"
    return f"background-color: rgb{rgb}; color: {text}"


def correlation_matrix(matrix, alt, *, columns=None, row_height=28):
    columns = list(matrix) if columns is None else columns
    if columns:
        matrix = matrix.style.apply(lambda col: col.map(correlation_color), subset=columns).format(
            lambda r: f"{r:+.2f}" if abs(r) >= .005 else "0.00", subset=columns, na_rep="—")
    st.dataframe(matrix, row_height=row_height, placeholder="—", alt=alt)


def show_individual(panel):
    levels = panel["levels"]
    if panel["market"] == "Yield curve":
        heading = "Constant-maturity par yields" if panel.get("origin") == "Bond curve" else "Observed yield curve"
        if panel.get("origin") == "Fed GSW parameters":
            heading = f"Fed GSW · {panel['kind']} yields"
        st.subheader(heading)
        date = sampled_date("Curve date", levels.index[::-1], "pc_curve_date")
        years = panel["meta"].Maturity
        yields = levels.loc[date, years.index] / 100
        curve = diagnostics.observed_curve(years, yields, years.map(tenor), yield_axis(panel.get("kind")))
        pca_chart(curve, f"{heading} in percent on {date:%Y-%m-%d}", 245, key="pc_observed_curve")
    name = st.selectbox("Series", list(levels), key="pc_individual", persist_state="session")
    show_history(describe_position(levels[name].copy(), panel))
    with st.expander("Correlation matrix", key="pc_correlations", on_change="rerun") as correlations:
        if correlations.open:
            correlation_matrix(state.basis["x"].corr(method="pearson"), "Pearson correlations between PCA input series")
    compare_series(panel)


def show_parameters(series, fit, summary=None):
    periods = data.FREQUENCIES[series.attrs["frequency"]]
    labels = {
        "mu": ("Long-run mean", "μ", series.attrs["unit"]),
        "k": ("Speed of mean reversion", "κ", "per year"),
        "sigma": ("Instantaneous volatility", "σ", f"{diagnostics.change_unit(series)} per √year"),
        "half_life": ("Half-life", "H", observation_unit(series)),
    }
    values = pd.DataFrame.from_dict(labels, orient="index", columns=["Parameter", "Symbol", "Unit"])
    values["Estimate"] = pd.Series(models.annualize(fit, periods))
    if summary is not None:
        stats = models.annualize(summary, periods)
        values[["Bootstrap SE", "2.5% quantile", "97.5% quantile"]] = pd.DataFrame(stats).T
    numbers = {col: st.column_config.NumberColumn(format="%.6g") for col in values.columns[3:]}
    st.dataframe(values, hide_index=True, column_config=numbers, alt="OU parameter estimates and reporting units")
    return values


def show_estimate(series):
    key = model_key("fit")
    st.latex(r"dX_t=\kappa(\mu-X_t)\,dt+\sigma\,dW_t")
    if issue_research:
        fits = state.rv_analysis["fits"]
        identity = state.rv_model
        if identity not in fits and st.button("Fit OU", key="estimate", type="primary"):
            try:
                fits[identity] = state[key] = models.fit_ou(series)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                fits[identity] = str(exc)
        if isinstance(fits.get(identity), str):
            st.warning(f"OU fit unavailable · {fits[identity]}")
    elif st.button("Fit OU", key="estimate", type="primary"):
        clear_results()
        try:
            state[key] = models.fit_ou(series)
        except (ValueError, ArithmeticError) as exc:
            st.warning(str(exc))
    if key in state:
        show_parameters(series, state[key])
        st.caption("Half-life is the time for the expected gap to the fitted mean to halve.")
    show_diagnostics(series, state.get(key))


def barrier_input(series, label, key):
    return st.number_input(f"{label} · {series.attrs['unit']}", value=None, format="%.12g",
                           key=model_key(key), persist_state="session",
                           on_change=clear_passage if page == "passage" else clear_execution)


def path_inputs(prefix, reset):
    settings: dict = dict(on_change=reset, persist_state="session")
    count = st.number_input("Paths", 2, value=10_000, key=model_key(f"{prefix}_count"), **settings)
    seed = st.number_input("Seed", 0, value=42, key=model_key(f"{prefix}_seed"), **settings)
    return count, seed


def horizon_input(series, label):
    year = data.FREQUENCIES[series.attrs["frequency"]]
    limit = series.attrs.get("limit")
    return st.number_input(f"{label} ({observation_unit(series)})", 1, limit, value=min(year, limit or year),
                           key=model_key("passage_steps"), on_change=clear_passage, persist_state="session")


def trade_inputs(series):
    unit = diagnostics.change_unit(series)
    with st.container(horizontal=True):
        carry = st.number_input(f"Annual net carry ({unit})", value=None, key="carry", format="%.6g",
                                disabled=not state.get("side"), on_change=clear_execution, persist_state="session")
        cost = st.number_input(f"One-way cost per unit ({unit})", min_value=0., value=None, key="cost",
                               format="%.6g", on_change=clear_execution, persist_state="session")
    st.caption("Signed carry includes rolldown and pull-to-par net of financing. Blank inputs are excluded.")
    return carry, cost


def show_diagnostics(series, fit=None):
    if page == "diagnostics":
        st.number_input("Number of buckets", 1, 1000, 10, key=model_key("buckets"), width=200, persist_state="session")
    table = bucket_estimates(series, state.get(model_key("buckets"), 10))
    for figure, caption in diagnostics.estimates(series, table, fit):
        st.echarts_chart(figure, height=335, theme=None, alt=figure["yAxis"]["name"] + " by starting level")
        st.caption(caption)
    if page == "diagnostics":
        with st.expander("Bucket estimates"):
            st.caption(f"Levels in {series.attrs['unit']} · Changes in {diagnostics.change_unit(series)} · "
                       "Shared boundaries belong to the lower interval.")
            values = table.reset_index()[["lower", "upper", "level", "count", "drift", "diffusion"]]
            values.columns = ["Lower bound", "Upper bound", "Midpoint", "Observations", "Mean change", "Std. dev."]
            st.dataframe(values, hide_index=True, placeholder="—",
                         alt="Subsequent changes by starting interval, including empty buckets")


def bond_grid(key, identity, initial, **options):
    """Streamlit stores only cell edits. Restore the last table after navigation."""
    editor = f"{key}_edit_{hash(identity)}"
    previous, base, edited = state.get(key, (None, None, None))
    if previous != identity:
        base = initial
    elif editor not in state:
        base = edited.reset_index(drop=True) if options.get("num_rows") == "dynamic" else edited
    edited = st.data_editor(base, key=editor, hide_index=True, **options)
    state[key] = identity, base, edited
    return edited


def duration(value, unit):
    return f"{value:.5g} {unit.removesuffix('s') if value == 1 else unit}"


def supplied_issues(market, day, cutoff):
    """Use one valuation basis for all pasted or imported issues."""
    with st.container(horizontal=True):
        settings = dict(on_change=clear_issues, persist_state="session")
        basis = st.selectbox("Valuation basis", ["Issue-adjusted", "Curve-only"], key="bond_basis", **settings)
        unit = st.selectbox("Supplied yield unit", ["Percent", "Decimal", "bp"], key="bond_unit", **settings)
    with st.expander("Valuation file"):
        files = source_files("valuations")
        if files:
            frame, _ = source_tables("valuations", files)
            source_preview("valuations", frame)
    if not files:
        st.caption("Paste ID, issuer, currency, quote date, maturity and the yield residual in bp, or both yields to maturity. "
                   "Use YYYY-MM-DD. Prices and coupons are per 100. BPV uses the supplied face unit.")
        fields = ["ID", "Issuer", "Currency", "Quote", "Maturity", "Spread", "Observed yield", "Fitted yield",
                  "Coupon %", "Settlement", "Clean price", "Dirty price", "Fitted price", "BPV", "Face",
                  "Published", "Repo rate %", "Repo tenor", "Repo date", "Repo currency", "Repo source"]
        scale = "%" if unit == "Percent" else unit.lower()
        frame = bond_grid("bond_issues", (market, day), pd.DataFrame(columns=fields, dtype=str),
                          column_config={"Spread": YIELD_RESIDUAL, "Observed yield": f"Yield to maturity ({scale})",
                                         "Fitted yield": f"Fitted yield to maturity ({scale})"},
                          num_rows="dynamic", on_change=clear_issues, alt="Supplied issue valuations and optional terms")
        if frame.empty:
            return
    rows = data.issue_valuations(frame, market, day, cutoff, basis, unit, start=state.get("pca_start"))
    timing = data.valuation_timing(rows, cutoff)
    if timing:
        st.caption(timing)
    history = {d: dict(bonds=group) for d, group in rows.groupby("quote_date")}
    values = rows.drop(columns="bond", errors="ignore").to_csv(index=False)
    version = (basis, unit, data.sha256(values.encode()).hexdigest())
    return history, data.source_frequency(pd.DatetimeIndex(history)), False, version


def show_rv_trade(ids, bonds, lines, stats, day, clock, currency, horizon):
    """Keep edits by issue ID while updating face and achieved BPV in the same grid."""
    rows = bonds.loc[ids]
    st.caption(f"Quote {day:%d %b %Y} · {currency} · Horizon {horizon or 'unavailable'}")
    table = pd.DataFrame({"Issue ID": ids, "Maturity": rows.maturity_date.dt.date, "Status": rows.status,
                          "Suggested": stats.loc[ids, "suggested"]})
    editable = ["Side", "Target BPV"]
    table["Side"] = pd.Series(index=rows.index, dtype="str")
    table["Target BPV"] = np.nan
    if "rv_edit_draft" in state:
        table[editable] = state.rv_edit_draft
    for i, changes in state.get("rv_edit_table", {}).get("edited_rows", {}).items():
        for field in changes.keys() & set(editable):
            table.at[ids[i], field] = changes[field]
    with st.container(horizontal=True, vertical_alignment="bottom"):
        suggested = table.Suggested.isin(["Buy", "Sell"])
        if st.button("Apply suggestions", key="rv_edit_apply", disabled=not suggested.any()):
            table.loc[suggested, "Side"] = table.loc[suggested, "Suggested"]
            state.pop("rv_edit_table", None)
        switch = len(ids) == 2 and set(table.Side) == {"Buy", "Sell"}
        common = switch and st.checkbox("Equal BPV", value=table["Target BPV"].nunique() <= 1,
                                        key="rv_edit_equal", persist_state="session")
        if common:
            target = table["Target BPV"].dropna()
            amount = st.number_input(f"BPV per leg ({currency})", min_value=0., width=190,
                                     value=None if target.empty else float(target.iloc[0]),
                                     key="rv_edit_amount", persist_state="session")
            table["Target BPV"] = np.nan if amount is None else amount
    state.rv_edit_draft = table[editable].copy()
    grid = st.container()
    with st.expander("Lot rounding"), st.container(horizontal=True):
        lots = [st.number_input(f"Face lot · {i}", value=None, key=f"rv_edit_lot_{i}", persist_state="session")
                for i in ids]
    table[["Signed face", "Achieved BPV"]] = np.nan
    position = None
    try:
        position = pca.residual_position(rows, lines, day, clock, currency, table.Side, table["Target BPV"], lots)
        legs = position["legs"]
        table["Signed face"], table["Achieved BPV"] = legs.face, legs.signed_bpv
    except ValueError as exc:
        st.caption(str(exc))
    colors = {"Buy": "color: #137066", "Sell": "color: #a33e36"}
    grid.data_editor(table.style.map(colors.get, subset=["Suggested"]), key="rv_edit_table", hide_index=True,
                     disabled=table.columns.difference(editable).tolist(), placeholder="—",
                     column_config={"Side": st.column_config.SelectboxColumn(options=["Buy", "Sell"]),
                                    "Target BPV": st.column_config.NumberColumn(min_value=0., format="%.2f", disabled=common),
                                    "Signed face": st.column_config.NumberColumn(format="%,.2f"),
                                    "Achieved BPV": st.column_config.NumberColumn(format="%+.2f")},
                     alt="Choose sides and target BPVs to review signed face amounts and achieved BPVs")
    opposite = table.index[suggested & table.Side.notna() & table.Side.ne(table.Suggested)]
    if len(opposite):
        st.caption("Opposite to the residual forecast · " + ", ".join(opposite))
    if position:
        kind = "Outright holding" if len(ids) == 1 else "Bond switch" if switch else "Portfolio"
        net = legs.signed_bpv.sum()
        st.markdown(f"**{kind}** · Net BPV {net:+,.2f} {currency}/bp")
        if net:
            st.caption("The position retains exposure to a parallel rate shift.")
        else:
            st.caption("A small parallel rate shift is offset to first order. Slope, curvature and issue risk remain.")
    return position


def change_rv_horizon():
    drop_keys("rv_cash_", "rv_exit_")


def active_trade():
    return None if state.get("rv_research") else state.get("rv_position")


def activate_rv(series, identity):
    """The curve, cutoff and clock own the cache. Only signed relative weights identify a basket within it."""
    cache = state.rv_analysis
    if identity != state.get("rv_model"):
        drop_keys("rv_ou_", "rv_exit_result")
    if identity not in cache["tests"]:
        cache["tests"][identity] = diagnostics.level_tests(series, issue_frequency=series.attrs["frequency"])
    state.rv_model, state.rv_sample = identity, series
    state.rv_ou_tests = cache["tests"][identity]
    fit = cache["fits"].get(identity)
    if isinstance(fit, dict):
        state.rv_ou_fit = fit


def analyse_issue(issue):
    clock = "Weekly" if state.curve_source["weekly"] else state.curve_source["frequency"]
    day = valuation_date()
    bonds = rv_bonds(state.curve_result["history"][day]["bonds"])
    sample = pca.issue_sample(state.rv_analysis["lines"][issue], clock).copy()
    sample.attrs.update(unit="bp", frequency=clock, limit=pca.issue_horizon(day, bonds.at[issue, "maturity_date"], clock))
    activate_rv(sample, issue)
    state.rv_research = True
    state.page = "diagnostics"


def clear_rv_position():
    drop_keys("rv_position", "rv_sample", "rv_model", "rv_research", "rv_ou_")
    change_rv_horizon()


def build_trade(ids):
    if set(ids) != set(state.get("rv_ids", [])):
        clear_rv_position()
        drop_keys("rv_edit_")
        state.rv_ids = list(ids)
    state.page = "rv_trade"


def trade_formula(position):
    legs = position["legs"]
    if len(legs) == 1:
        return ("Buy " if position["direction"] < 0 else "Sell ") + legs.index[0]
    terms = []
    for issue, w in position["weights"].items():
        sign = "− " if w < 0 else "+ " if terms else ""
        coefficient = "" if abs(w) == 1 else f"{abs(w):.8g} × "
        terms.append(f"{sign}{coefficient}r({issue})")
    return "S = " + " ".join(terms)


def construct_trade():
    ids, day = state.rv_ids, valuation_date()
    source, history = state.curve_source, state.curve_result["history"]
    bonds = rv_bonds(history[day]["bonds"])
    clock = "Weekly" if source["weekly"] else source["frequency"]
    lines, stats, horizon = issue_estimates(history, day, clock, state.rv_analysis, ids, None, "rv_horizon")
    draft = show_rv_trade(ids, bonds, lines, stats, day, clock, source["currency"], horizon)
    position = state.get("rv_position")
    if position and (not draft or not draft["legs"].face.equals(position["legs"].face)):
        if draft and draft["weights"].equals(position["weights"]):
            # A change in scale affects cash, but leaves the residual paths intact.
            drop_keys("rv_position", "rv_sample")
            change_rv_horizon()
        else:
            clear_rv_position()
        position = None
    with st.container(horizontal=True):
        st.button("Back to Valuation History", key="rv_review", on_click=state.update, kwargs={"page": "valuation_history"})
        confirm = st.button("Confirm position", key="rv_confirm", type="primary", disabled=draft is None or bool(position))
    if confirm:
        state.rv_position = position = draft
    if not position:
        return
    state.rv_research = False
    series = position["series"]
    # A single issue retains its own level and fit on both sides.
    identity = ids[0] if len(ids) == 1 else tuple(position["weights"].sort_index().items())
    activate_rv(series, identity)
    tests = state.rv_ou_tests
    st.markdown(f"**{trade_formula(position)}**")
    if len(ids) > 1:
        st.caption(f"One bp lower is approximately {position['currency']} {position['scale']:,.2f} of convergence gain.")
        dated_chart(series.to_frame(), "Combined residual (bp)", "rv_combined", frequency=clock, selected=day)
        st.caption(f"{period(series)} · Current {series.iloc[-1]:+.3f} bp · Sample mean {series.mean():+.3f} bp")
        if clock == "Weekly" and day.day_of_week != 4:
            st.caption("Partial final week · Through the selected quote date.")
        show_stationarity(tests["levels"], "Combined residual")
    if tests["reason"]:
        st.warning(f"{tests['label']} · {tests['reason']}")
    else:
        st.caption("Stationarity · Pass")
        forward("diagnostics")


def fitted_issues(panel, market, day):
    """Keep the original cross-section and curve, independent of the inspection dates."""
    source = state.get("curve_source")
    result = state.get("curve_result")
    cutoff = panel["asof"]
    match = result["history"].get(day) if result else None
    problem = None
    if not source or not result:
        problem = "Load bond prices on Sources and fit a curve on Yield Curves, or supply issue valuations below."
    elif (source["currency"] != panel["currency"] or source["market"] != market
          or source["issuer"].lower() not in data._MARKETS[market][1]):
        problem = "The fitted issuer differs from the PCA issuer."
    elif source["asof"] != cutoff or result.get("source") != source["identity"]:
        problem = f"Refit the bonds with the same information cutoff of {cutoff:%Y-%m-%d}."
    elif not match or "error" in match:
        problem = f"No successful issue fit on {day:%Y-%m-%d}." + (f" {match['error']}" if match else "")
    elif not match["bonds"].fitted_price.notna().any():
        problem = f"No supported bond valuations on the portfolio entry date {day:%Y-%m-%d}."
    else:
        _, _, effects, loss, method = result["settings"]
        terms = (*effects, "price_variance") if loss == curves.LOSSES[2] else effects
        try:
            timing = data.valuation_timing(match["bonds"], cutoff, terms)
        except ValueError as exc:
            problem = str(exc)
    if problem:
        st.caption(problem)
        forward("sources" if not source or result else "curves")
    else:
        basis = "Issue-adjusted" if effects else "Curve-only"
        label = f"{method_label(method, source)} · {basis}"
        choice = st.segmented_control("Issue valuations", [label, "Supplied valuations"],
                                      default=None if state.get("bond_review") else label,
                                      key="bond_valuation_source", persist_state="session", on_change=clear_issues)
        if choice is None:
            st.caption("Choose the new fit or supply valuations before selecting bonds.")
            return
        if choice == label:
            state.pop("bond_review", None)
            state.bond_active_fit = True
            if timing:
                st.caption(timing)
            elif source["retrospective"]:
                st.caption("Retrospective history · Some publication times are unknown or later than the quote date.")
            return (result["history"], source["frequency"], source["weekly"],
                    (source["identity"], result["settings"]))
    state.pop("bond_active_fit", None)
    return supplied_issues(market, day, cutoff)


def change_quote_date():
    selected = state.get("rv_selected", [])
    drop_keys("rv_")
    state.rv_selected = selected


def valuation_date():
    history = state.curve_result["history"]
    return next(iter(history)) if len(history) == 1 else state.curve_date


def valued(bonds):
    return np.isfinite(bonds.fitted_price) & np.isfinite(bonds.spread_bp)


def rv_bonds(entry):
    bonds = entry.loc[valued(entry)].set_index("issue_id")
    bonds["status"] = np.select([~bonds.independent, bonds.spread_bp > 0, bonds.spread_bp < 0],
                                ["Mechanically fitted", "Cheap", "Rich"], default="At fitted value")
    return bonds


def valuation_problem():
    if "curve_result" not in state:
        return "Fit a curve to bond prices first."
    day = valuation_date()
    result = state.curve_result["history"][day]
    if "error" in result:
        return f"{day:%Y-%m-%d} · {result['error']}"
    if not valued(result["bonds"]).any():
        return f"No supported issue valuations on {day:%Y-%m-%d}."


def issue_estimates(history, day, clock, cache, requested, area, key):
    """Cache the observed sample separately from its horizon-specific forecasts."""
    entry = history[day]["bonds"]
    if "lines" not in cache:
        cache["lines"] = pca.issue_history(history, entry.issue_id, day, clock == "Weekly")
    lines = cache["lines"]
    options = horizons(clock, grid=True) if clock and len(lines) > 1 else {}
    horizon = None
    if options:
        default = "2W" if "2W" in options else next(iter(options))
        if area is None:
            horizon = state.setdefault(key, default)
        else:
            horizon = area.selectbox("Issue forecast horizon", list(options), index=list(options).index(default),
                                     key=key, persist_state="session", width=220,
                                     on_change=change_rv_horizon if issue_research else None)
    steps = options.get(horizon)
    fits = cache.setdefault("fits", {})
    base = cache.get(None, pd.DataFrame())
    missing = [i for i in requested if i not in base.index]
    if missing:
        eligible = None
        if issue_research:
            tests = cache.setdefault("tests", {})
            for issue in missing:
                tests[issue] = diagnostics.level_tests(lines[issue], issue_frequency=clock)
            eligible = {i for i in missing if tests[i]["label"] == "Pass"}
        calculated = pca.issue_stats(lines[missing], entry, clock, eligible=eligible, fits=fits)
        if issue_research:
            calculated["stationarity"] = [tests[i]["label"] for i in missing]
            calculated["suggested"] = ""
        base = cache[None] = pd.concat([base, calculated])
    stats = cache.get(steps, pd.DataFrame())
    missing = [i for i in requested if i not in stats.index]
    if missing:
        calculated = pca.issue_forecasts(base.loc[missing], fits, entry, day, clock, steps, direction=1)
        if issue_research:
            change = calculated.change
            calculated["suggested"] = np.select([change < 0, change > 0], ["Buy", "Sell"], default="")
        stats = cache[steps] = pd.concat([stats, calculated])
    return lines, stats, horizon


def issue_table(bonds, stats, clock, horizon, *, compare=False):
    table = bonds[["maturity_date", "spread_bp", "status"]].rename(columns={
        "maturity_date": "Maturity", "spread_bp": YIELD_RESIDUAL, "status": "Status"})
    table["Obs."] = stats["count"]
    table["Z-score"] = stats.z
    table["Stationarity"] = stats.stationarity
    half = f"Half-life ({PERIODS[clock]})" if clock else "Half-life"
    sharpe = "Residual Sharpe" + (f" · {horizon}" if horizon else "")
    table["Suggested side"] = stats.suggested
    table[sharpe] = stats.sharpe * stats.suggested.map({"Buy": 1, "Sell": -1})
    table[half] = stats.half_life
    if not compare:
        table = filter_issues(table)
    colors = {"Rich": "color: #a33e36", "Cheap": "color: #137066", "Pass": "color: #137066",
              "Fail": "color: #a33e36", "Inconclusive": "color: #85610e", "Unavailable": "color: #66717c"}
    display = table.rename_axis("Issue ID").reset_index().style.map(colors.get, subset=["Status", "Stationarity"])
    formats = {k: st.column_config.NumberColumn(format="%.2f") for k in ("Z-score", half)}
    formats[sharpe] = st.column_config.NumberColumn(format="%.2f", help=(
        "Expected gain from convergence divided by its forecast standard deviation for the suggested side. "
        "Excludes curve moves, carry, financing and trading costs."))
    formats["Maturity"] = st.column_config.DateColumn(format="YYYY-MM-DD")
    formats[YIELD_RESIDUAL] = st.column_config.NumberColumn(format="%.3f")
    formats["Stationarity"] = st.column_config.TextColumn(help=(
        "ADF and KPSS test each issue individually at 5%. Screening many bonds can produce false positives. "
        "A pass does not establish profitable convergence."))
    options = dict(column_config=formats, hide_index=True, row_height=28, placeholder="—",
                   alt="Current issue valuations, stationarity and residual forecasts for the suggested sides")
    if compare:
        st.dataframe(display, key="rv_compare_table", **options)
        return
    rich_cheap_table(display, table.index, options)


def filter_issues(table):
    with st.expander("Filters"):
        left, right = st.columns(2)
        first, last = table.Maturity.min().date(), table.Maturity.max().date()
        dates = left.date_input("Maturity range", (first, last), min_value=first, max_value=last,
                                key="rv_maturity", persist_state="session", format="YYYY-MM-DD")
        status = right.multiselect("Status", ["Rich", "Cheap"], key="rv_status", persist_state="session")
        score = left.number_input("Minimum absolute Z-score", min_value=0., value=None, step=.1,
                                  key="rv_score", persist_state="session")
        results = right.multiselect("Stationarity", ["Pass", "Fail", "Inconclusive", "Unavailable"],
                                    key="rv_stationarity", persist_state="session")
    if len(dates) == 2:
        table = table[table.Maturity.dt.date.between(*dates)]
    if status:
        table = table[table.Status.isin(status)]
    if score is not None:
        table = table[table["Z-score"].abs() >= score]
    if results:
        table = table[table.Stationarity.isin(results)]
    return table


def view_issue(issue):
    state.rv_issue = issue
    state.page = "valuation_history"


def rich_cheap_table(display, visible, options):
    selected = state.rv_selected
    hidden = [i for i in selected if i not in visible]

    def select():
        # Streamlit reports original row positions even when the browser has sorted the table.
        rows = state.rv_table["selection"]["rows"]
        state.rv_selected = hidden + list(visible.take(rows))
        if state.get("rv_issue") not in state.rv_selected:
            state.pop("rv_issue", None)

    checked = np.flatnonzero(visible.isin(selected)).tolist()
    if "rv_table" not in state or state.rv_table["selection"]["rows"] != checked:
        state.rv_table = {"selection": {"rows": checked, "columns": [], "cells": []}}
    st.dataframe(display, key="rv_table", selection_mode="multi-row", on_select=select, **options)
    count = len(selected)
    action = "Compare histories" if count > 1 else "View history"
    with st.container(horizontal=True, vertical_alignment="center"):
        st.button(f"{action} ({count})", key="rv_view", disabled=not count, on_click=view_issue,
                  args=(selected[0] if count == 1 else None,))
        if count:
            st.button("Clear selection", key="rv_clear", type="tertiary", on_click=drop_keys,
                      args=("rv_selected", "rv_issue"))
        if hidden:
            st.caption(f"Hidden by filters · {len(hidden)} selected · {', '.join(hidden)}")


def coefficient_history(history, dates, clock):
    effects = history[dates[-1]]["coefficients"]
    if effects.empty or len(dates) < 2:
        return
    with st.expander("Regression coefficient history", key="rv_coefficients", on_change="rerun") as view:
        if view.open:
            field = st.selectbox("Regression coefficient", list(effects.index), key="rv_coefficient",
                                 format_func=effect_label)
            values = [history.get(d, {}).get("coefficients", {}).get(field, np.nan) for d in dates]
            line = pd.Series(values, index=dates, name=effect_label(field))
            dated_chart(line.to_frame(), curves.effect_unit(field), "rv_coefficient_line",
                        frequency=clock, selected=dates[-1])


def show_bond_value():
    source, result, day = state.curve_source, state.curve_result, valuation_date()
    history = result["history"]
    bonds = rv_bonds(history[day]["bonds"])
    clock = "Weekly" if source["weekly"] else source["frequency"]
    cache = state.setdefault("rv_analysis", {"spec": diagnostics.STATIONARITY_SPECIFICATION})
    selected = state.rv_selected = [i for i in state.get("rv_selected", []) if i in bonds.index]
    if page == "rich_cheap":
        method = method_label(result["settings"][-1], source)
        st.caption(f"{day:%d %b %Y} · {method} · {len(bonds):,} issue{'s' if len(bonds) != 1 else ''}")
        _, stats, horizon = issue_estimates(history, day, clock, cache, bonds.index, st, "rv_horizon")
        issue_table(bonds, stats, clock, horizon)
        return
    comparing = len(selected) > 1
    issue = st.selectbox("Issue ID", selected if comparing else sorted(bonds.index), index=None, key="rv_issue",
                         placeholder="Inspect one of the selected issues" if comparing else "Select an issue",
                         persist_state="session")
    requested = [issue] if issue else selected if comparing else []
    lines, stats, horizon = issue_estimates(history, day, clock, cache, requested, None, "rv_horizon")
    if issue:
        bond = bonds.loc[issue]
        coupon = f" · {bond.coupon_pct:g}%" if pd.notna(bond.coupon_pct) else ""
        st.caption(f"{issue}{coupon} · Maturity {bond.maturity_date:%Y-%m-%d} · Quote {day:%Y-%m-%d} · {bond.status}")
        line = lines.loc[lines[issue].first_valid_index():, issue].copy()
        line.attrs.update(unit="bp", frequency=clock)
        tests = cache["tests"][issue]
        issue_detail(line, stats.loc[issue], clock, horizon, "rv_history_line", bond.spread_bp)
        show_stationarity(tests["levels"], "Yield residual")
        st.caption(" · ".join(filter(None, (tests["label"], tests["reason"]))))
        if tests["label"] != "Unavailable":
            show_differences(line, tests)
    elif comparing:
        st.caption(f"{day:%d %b %Y} · {len(selected)} issues")
        comparison = lines[selected]
        dated_chart(comparison.loc[comparison.first_valid_index():], YIELD_RESIDUAL, "rv_comparison", frequency=clock)
        issue_table(bonds.loc[selected], stats, clock, horizon, compare=True)
    coefficient_history(history, lines.index, clock)
    basket = selected or requested
    if basket:
        st.caption("Trade selection · " + ", ".join(basket))
    with st.container(horizontal=True):
        st.button("Back to Rich/Cheap Analysis", key="rv_back", on_click=state.update, kwargs={"page": "rich_cheap"})
        if issue and comparing:
            st.button("Back to comparison", key="rv_compare", on_click=view_issue, args=(None,))
        if issue:
            st.button("Analyse issue", key="rv_analyse", disabled=tests["label"] != "Pass",
                      on_click=analyse_issue, args=(issue,))
        if basket:
            st.button(f"Build trade ({len(basket)})", key="rv_build", on_click=build_trade, args=(basket,))


def issue_detail(line, row, clock, horizon, key, current):
    day = line.index[-1]
    if row["count"] > 1:
        dated_chart(line.to_frame(), YIELD_RESIDUAL, key, frequency=clock, mean=row["mean"], selected=day)
        st.caption("Dashed line denotes the sample mean. Missing or mechanically fitted values leave gaps.")
    if clock == "Weekly" and day.day_of_week != 4:
        st.caption("Partial final week · Through the selected quote date.")
    details = {YIELD_RESIDUAL: current, "Mean (bp)": row["mean"], "Sample SD (bp)": row.sd,
               "Z-score": row.z, "Obs.": int(row["count"])}
    if np.isfinite(row.mu):
        details.update({"OU mean (bp)": row.mu, f"Half-life ({PERIODS[clock]})": row.half_life})
        if not issue_research:
            details[f"Expected change · {horizon} (bp)"] = row.change
    st.dataframe(pd.DataFrame([details]), hide_index=True, placeholder="—", alt="Yield residual history and estimates")
    if issue_research and horizon:
        forecast = {"Expected Δ (bp)": row.change, f"Buy Sharpe · {horizon}": row.sharpe,
                    f"Sell Sharpe · {horizon}": -row.sharpe}
        st.dataframe(pd.DataFrame([forecast]), hide_index=True, placeholder="—",
                     alt="Expected yield residual change and signed Sharpe ratios for buying and selling")
    if row["count"] == 1 and pd.notna(row.current):
        st.caption("One observation. Dispersion, Z-score and mean reversion estimates require more history.")
    elif row.reason:
        st.caption(row.reason)
    if not issue_research:
        st.caption("Repo and benchmark premiums may persist. These estimates do not establish stationarity.")


def issue_analysis(history, day, frequency, weekly, groups, directions, labels):
    """Estimate only the displayed issues. Cache a unit buy so a side reversal changes only the sign."""
    with st.expander("Compare issues", key="bond_compare", on_change="rerun") as comparison:
        if comparison.open:
            leg = st.selectbox("Compare candidates for", list(groups), format_func=labels.get,
                               key="bond_compare_leg", persist_state="session")
            table = groups[leg]
            table = table[table.independent]
            if len(table) != len(groups[leg]):
                st.caption("Mechanically fitted issues are excluded from this comparison.")
    with st.expander("Issue history", key="bond_history", on_change="rerun") as detail:
        if detail.open:
            ids = sorted({i for group in groups.values() for i in group.index})
            if not ids:
                return
            issue = st.selectbox("Inspect issue", ids, key="bond_inspect", persist_state="session")
    if not comparison.open and not detail.open:
        return
    clock = "Weekly" if weekly else frequency
    requested = list(table.index) if comparison.open else []
    if detail.open and issue not in requested:
        requested.append(issue)
    lines, stats, horizon = issue_estimates(history, day, clock, state.bond_analysis, requested,
                                           comparison if comparison.open else detail, "bond_issue_horizon")
    if comparison.open:
        with comparison:
            current = stats.reindex(table.index)
            display = table[["maturity_date", "spread_bp", "status"]].rename(columns={
                "maturity_date": "Maturity", "spread_bp": YIELD_RESIDUAL, "status": "Status"})
            if len(lines) > 1 and not display.empty:
                display["Observations"] = current["count"]
                display["Z-score"] = current["z"]
                if clock:
                    display[f"Half-life ({PERIODS[clock]})"] = current["half_life"]
                if horizon and directions[leg]:
                    display[f"Gross issue Sharpe · {horizon}"] = directions[leg] * current["sharpe"]
            st.dataframe(display.rename_axis("ID"), placeholder="—", alt="Independent issue valuations near the target",
                         column_config={"Maturity": st.column_config.DateColumn(format="YYYY-MM-DD")})
            if len(lines) > 1:
                if not directions[leg]:
                    st.caption("Choose a spread direction on Hedge Ratios for signed issue Sharpes.")
                if not clock:
                    st.caption("The issue observation frequency is unknown.")
                if not current.empty and current.reason.fillna("").ne("").any():
                    st.caption("Unavailable estimates · Inspect the issue history for the reason.")
                st.caption("Exploratory estimates can be unreliable with short histories or slopes near 0 or 1. "
                           "Gross Sharpe excludes funding, costs, outright rate risk and model uncertainty.")
    if len(lines) == 1:
        (detail if detail.open else comparison).caption("Only the entry valuation is available.")
        return
    if not detail.open:
        return
    with detail:
        issue_detail(lines[issue], stats.loc[issue], clock, horizon, "bond_history_line", stats.at[issue, "current"])


def select_issues(panel, weights, day, side, market):
    source = fitted_issues(panel, market, day)
    if source is None:
        return
    history, frequency, weekly, version = source
    current = history[day]
    entry = current["bonds"].copy()
    if "spline" in current:
        entry = entry.loc[entry.fitted_price.notna()]
    if "status" not in entry:
        entry["status"] = np.where(np.isclose(entry.spread_bp, 0), "At fitted value",
                                   np.where(entry.spread_bp > 0, "Cheap", "Rich"))
    identity = (version, market, day, panel["asof"], frequency, weekly)
    if state.get("bond_analysis", {}).get("identity") != identity:
        clear_issues()
        state.bond_analysis = dict(identity=identity)
    trade = (state.draft["identity"], side)
    if state.get("bond_choice") != trade:
        clear_issues()
        state.bond_choice = trade

    state.setdefault("bond_months", 2)
    with st.container(horizontal=True):
        months = st.number_input("Maximum distance from target (months)", min_value=0, step=1, value=None,
                                 placeholder="All maturities", key="bond_months", persist_state="session")
        with st.expander("Filters"):
            cap = st.date_input("Latest maturity date", None, format="YYYY-MM-DD", key="bond_latest",
                                min_value=day.date(), max_value=date(2199, 12, 31), persist_state="session")
    labels, groups, directions, chosen = {}, {}, {}, {}
    for leg, weight in weights.items():
        years = panel["meta"].at[leg, "Maturity"]
        target = pca.bond_target(day, years)
        if target is None:
            value = st.date_input(f"Target maturity for {leg}", None, key=f"bond_target_{leg}", min_value=day.date(),
                                  max_value=date(2199, 12, 31), format="YYYY-MM-DD", persist_state="session")
            if value is None:
                state.pop(f"bond_fit_{leg}", None)
                continue
            target = pd.Timestamp(value)
        direction = directions[leg] = pca.bond_side(weight, side)
        action = {1: "Buy", -1: "Sell", None: "Inspect"}[direction]
        labels[leg] = f"{tenor(years)} · {action}"
        candidates = groups[leg] = pca.bond_candidates(entry, target, direction, months, cap)
        key = f"bond_fit_{leg}"
        if state.get(key) not in candidates.index:
            state.pop(key, None)
        options = {}
        for ident, row in candidates.iterrows():
            coupon = f" · {row.coupon_pct:g}%" if pd.notna(row.coupon_pct) else ""
            status = row.status if row.independent else "Mechanically fitted"
            options[ident] = f"{ident} · {row.maturity_date:%Y-%m-%d}{coupon} · Yield residual {row.spread_bp:+.3f} bp · {status}"
        count = len(options)
        title = f"{labels[leg]} · {count} candidate{'s' if count != 1 else ''}"
        selected = st.selectbox(title, list(options), index=None, format_func=options.get, key=key,
                                placeholder="Select an issue" if count else "Adjust the maturity filters",
                                disabled=not count, on_change=drop_keys, args=("bond_cash", "bond_terms", "bond_date"),
                                persist_state="session")
        if selected:
            chosen[leg] = selected
            if not candidates.at[selected, "independent"]:
                st.warning(f"{selected} is mechanically fitted. Its yield residual provides no independent evidence.")
    if groups:
        issue_analysis(history, day, frequency, weekly, groups, directions, labels)
    if not side:
        st.caption("Choose Long spread or Short spread on Hedge Ratios to size the trade.")
        return
    if len(chosen) != len(weights):
        return
    if len(set(chosen.values())) < len(chosen):
        st.info("Select a different issue for each leg.")
        return
    selected = entry.set_index("issue_id").loc[list(chosen.values())]
    quotes = pd.DataFrame(dict(Curve=weights.index, ID=selected.index, Currency=selected.currency.to_numpy(),
                               Quote=selected.quote_date.to_numpy(), Maturity=selected.maturity_date.to_numpy(),
                               Spread=selected.spread_bp.to_numpy(), Use=True))
    issues = pca.bond_issues(quotes, weights.index, day, panel["currency"])
    if "spline" not in current:
        prices = ["ytm", "fitted_ytm", "dirty_price", "clean_price", "fitted_price"]
        missing = selected.settlement_date.isna()
        need = missing & selected.coupon_pct.notna() & selected[prices].notna().any(axis=1)
        if need.any():
            settlement = settlement_input("Entry settlement", day, curves.settlement_date(day, market), "bond_settlement")
            if not settlement:
                return
            selected.loc[missing, "settlement_date"] = settlement
            for ident in selected.index[need]:
                try:
                    row = curves.supplied_valuation(dict(selected.loc[ident], settlement_date=settlement), market)
                except ValueError as exc:
                    raise ValueError(f"{ident} · {day:%Y-%m-%d} · {exc}") from exc
                for key in ("bpv", "dirty_price"):
                    selected.at[ident, key] = row[key]
    return issues, selected, current.get("spline")


def position_size(weights, issues, rows, side, currency):
    st.subheader("Position size")
    # Quote all amounts per 100. Only supplied BPVs can need a face conversion here.
    issues["Face"] = 100.
    issues["BPV"] = rows.bpv.to_numpy()
    missing = issues.BPV.isna()
    if missing.any():
        blank = issues.loc[missing, ["ID"]].assign(Face=np.nan, BPV=np.nan)
        terms = bond_grid("bond_terms", tuple(issues.ID), blank, disabled=["ID"],
                          alt="Missing BPV and matching face unit by issue")
        if terms.isna().any().any():
            st.caption("Enter each missing BPV and its matching face unit.")
            return
        if not (terms[["BPV", "Face"]] > 0).all().all():
            raise ValueError("Supply positive BPVs and matching face units.")
        issues.loc[missing, "BPV"] = 100 * terms.BPV / terms.Face
    bases = {"Money per synthetic bp": None, **{f"Absolute face of {row.ID}": leg for leg, row in issues.iterrows()}}
    with st.container(horizontal=True):
        basis = st.selectbox("Sizing basis", list(bases), key="bond_scale_basis", persist_state="session")
        amount = st.number_input(f"{basis} ({currency})", value=None, format="%.8g",
                                 key=f"bond_scale_{basis}", persist_state="session")
    with st.expander("Rounding"), st.container(horizontal=True):
        lots = [st.number_input(f"Lot · {i}", value=None, key=f"bond_lot_{i}", persist_state="session")
                for i in issues.ID]
        issues["Lot"] = np.asarray(lots, dtype=float)
    if amount is None:
        return
    anchor = bases[basis]
    scale, positions = pca.bond_size(weights, issues, side, amount, anchor)
    table = pd.DataFrame({"Tenor": leg_labels(state.panel, weights.index), "Issue": positions.ID,
                          "Side": np.where(positions.Ideal > 0, "Buy", "Sell"), "BPV per 100": positions.BPV,
                          f"Signed face ({currency})": positions.Traded})
    st.dataframe(table, hide_index=True, column_config={"BPV per 100": st.column_config.NumberColumn(format="%.9f")},
                 alt="Actual signed face amounts after rounding and observed BPVs per 100")
    with st.expander("Details"):
        base = anchor if anchor is not None else weights.index[0]
        check = positions[["ID", "Ideal", "Traded", "Exposure"]].copy()
        check["Ideal ratio"] = positions.Ideal / abs(positions.at[base, "Ideal"])
        check["Target exposure"] = side * weights
        st.dataframe(check, alt="Ideal face ratios and target versus traded yield weights")
        loadings = state.basis["loadings"].loc[weights.index].T
        ideal, actual = loadings @ (side * weights), loadings @ positions.Exposure
        st.dataframe(pd.DataFrame(dict(Ideal=ideal, Traded=actual, Difference=actual-ideal)),
                     alt="Factor exposures before and after rounding")
        st.caption(f"{scale:,.8g} {currency} per synthetic bp · Ratios use the absolute ideal face of {issues.at[base, 'ID']}. "
                   "Coupon and maturity differences can leave residual risk.")
    lost = positions.ID[np.sign(positions.Ideal) != np.sign(positions.Traded)]
    if not lost.empty:
        st.warning("Rounding eliminated or reversed a leg. Check the lot size for " + ", ".join(lost))
        return
    return scale, positions


def carry_horizon(series, paths, maturity):
    start, frequency = series.index[-1], series.attrs["frequency"]
    choices = {}
    if frequency:
        unit = observation_unit(series)
        if paths:
            grid = state.get("passage_grid", False)
            stats, mean, slow = pca.carry_horizons(paths, grid)
            method = "Observation dates" if grid else "Continuous"
            st.caption(f"{method} · Portfolio equilibrium {paths['reference']:.7g} bp")
            if mean is None:
                reason = stats.get("error") or "Some paths did not reach equilibrium. Extend the horizon."
                st.caption(f"Mean hitting time unavailable · {reason}")
            else:
                choices["Mean hitting time"] = mean
            if np.isfinite(slow):
                choices["90th percentile"] = slow
            else:
                st.caption("90th percentile · Beyond the simulation horizon.")
        choices["Manual periods"] = None
    choices["Manual date"] = None
    reset = dict(on_change=drop_keys, args=("bond_cash", "bond_date"), persist_state="session")
    if state.get("bond_horizon") not in choices:
        state.pop("bond_horizon", None)
    default = None if "90th percentile" in choices and "Mean hitting time" not in choices else 0
    choice = st.selectbox("Holding horizon", list(choices), index=default, key="bond_horizon", **reset)
    if choice is None:
        return
    value = choices[choice]
    if choice == "Manual periods":
        value = st.number_input(f"Holding period ({unit})", min_value=0, step=1, value=None, key="bond_steps", **reset)
        if value is None:
            return
    steps = math.ceil(value) if value is not None else None
    if choices[choice] is not None:
        rounding = f", rounded up to {duration(steps, unit)}" if steps != value else ""
        st.caption(f"{duration(value, unit)}{rounding}")
    if steps and steps > pca.issue_horizon(start, maturity, frequency):
        raise ValueError("Choose a horizon before the earliest redemption.")
    date_value = None
    if steps is None or frequency == "Daily" and steps:
        label = "Horizon quote date" if steps is None else f"Confirm date after {duration(steps, unit)}"
        date_value = st.date_input(label, None, min_value=start.date(), max_value=maturity.date(),
                                   key="bond_date", format="YYYY-MM-DD", on_change=drop_keys, args=("bond_cash",),
                                   persist_state="session")
        if not date_value:
            return
    end = pd.Timestamp(date_value) if steps is None else pca.carry_date(start, steps, frequency, date_value)
    if end >= maturity:
        raise ValueError("Choose a horizon before the earliest redemption.")
    st.caption(f"Quote dates · {start:%Y-%m-%d} to {end:%Y-%m-%d}")
    return end, steps, choice == "Mean hitting time" and "90th percentile" in choices


def settlement_input(label, day, default, key):
    value = st.date_input(label, default, min_value=day.date(), max_value=date(2199, 12, 31), format="YYYY-MM-DD",
                          key=key, persist_state="session", on_change=drop_keys, args=("bond_cash_value_",))
    return pd.Timestamp(value) if value else None


def carry_quotes(positions, rows, end, market, spline):
    quotes = positions[["ID", "Currency", "Quote", "Face", "Traded"]].assign(
        Horizon=end, Settlement=rows.settlement_date.to_numpy(), Entry=rows.dirty_price.to_numpy(),
        Roll=np.nan, Flows=np.nan, Rate=np.nan, Funding=np.nan)
    start = quotes.Quote.iloc[0]
    with st.container(horizontal=True):
        missing = quotes.Settlement.isna()
        if missing.any():
            settlement = settlement_input("Entry settlement", start, curves.settlement_date(start, market),
                                          "bond_entry_date")
            if not settlement:
                return
            quotes.loc[missing, "Settlement"] = settlement
        default = quotes.Settlement.iloc[0] if end == start else curves.settlement_date(end, market)
        exit_date = settlement_input("Horizon settlement", end, default, "bond_cash_exit")
        if exit_date is None:
            return
        if (quotes.Settlement > exit_date).any() or exit_date >= positions.Maturity.min():
            raise ValueError("Use entry settlement ≤ horizon settlement < redemption for every issue.")
        quotes["Exit"] = exit_date
        repo = st.number_input("Repo rate (% p.a.)", value=None, key="bond_repo", format="%.6f",
                               placeholder="Shared GC scenario", persist_state="session")
        basis = st.selectbox("Financing day count", [360, 365], format_func=lambda n: f"ACT/{n}",
                             key="bond_day_count", persist_state="session")
        quotes["Basis"] = basis

    amounts = positions[["ID", "Ideal", "Traded", "Lot"]].fillna(0)
    scope = (end, exit_date, basis, tuple(quotes.Settlement), tuple(amounts.itertuples(name=None)))
    if state.get("bond_cash_scope") != scope:
        drop_keys("bond_cash_value_", "bond_cash_flat_")
        state.bond_cash_scope = scope
    currency = quotes.Currency.iloc[0]
    overrides = st.expander("Financing overrides")
    details = []
    for leg, ident in quotes.ID.items():
        row = dict(rows.loc[ident], settlement_date=quotes.at[leg, "Settlement"])
        same = row["settlement_date"] == exit_date
        imported = row.get("repo_rate_pct")
        with overrides, st.container(horizontal=True):
            method = st.selectbox(f"Funding · {ident}", ["Repo rate", "Signed funding"], key=f"bond_funding_{ident}",
                                  persist_state="session", on_change=drop_keys, args=(f"bond_cash_value_{ident}_fund",))
            if method == "Signed funding":
                quotes.at[leg, "Funding"] = st.number_input(
                    f"Net funding · {ident} ({currency})", value=None, format="%.6f",
                    key=f"bond_cash_value_{ident}_fund", persist_state="session")
            else:
                rate = st.number_input(f"Repo · {ident} (% p.a.)", value=None, format="%.6f",
                                       key=f"bond_rate_{ident}", placeholder="Use shared rate", persist_state="session")
        if method == "Repo rate":
            method = "Leg override" if rate is not None else "Shared scenario"
            rate = rate if rate is not None else repo
            if rate is None and pd.notna(imported) and not same:
                tenor = row.get("repo_tenor")
                term = tenor if pd.notna(tenor) else "unknown tenor"
                matched = pca.repo_matches(tenor, row["settlement_date"], exit_date, market)
                if matched or st.toggle(f"{ident} · Hold {imported:g}% ({term}) flat for the horizon",
                                        key=f"bond_cash_flat_{ident}"):
                    rate = imported
                    method = "Imported" if matched else "Held flat"
            if rate is not None:
                quotes.at[leg, "Rate"] = rate / 100
            else:
                method = None
        info = {}
        if spline is not None:
            try:
                info = curves.roll(row, market, spline, exit_date)
            except ValueError as exc:
                st.caption(f"{ident} · {exc}")
        if not info and same:
            info = dict(roll_price=row["dirty_price"], coupons=0.)
        if not info and pd.notna(row["coupon_pct"]):
            try:
                info = curves.coupon_flows(row, market, exit_date)
            except ValueError as exc:
                st.caption(f"{ident} · {exc}")
        quotes.at[leg, "Roll"] = info.get("roll_price", np.nan)
        quotes.at[leg, "Flows"] = info.get("coupons", np.nan)
        if not same:
            for field, name in (("Entry", "Entry dirty"), ("Roll", "Rolled dirty"), ("Flows", "Interim coupons")):
                if pd.isna(quotes.at[leg, field]):
                    quotes.at[leg, field] = st.number_input(
                        f"Supplied · {ident} · {name} per 100", value=None, format="%.9f",
                        key=f"bond_cash_value_{ident}_{field}", persist_state="session")
        provenance = {}
        if pd.notna(imported):
            provenance["Imported repo (%)"] = imported
            provenance.update({k.replace("_", " ").capitalize(): row.get(k) for k in data._REPO})
        details.append({"Issue": ident, "Entry settlement": row["settlement_date"], "Horizon settlement": exit_date,
                        "Days": (exit_date - row["settlement_date"]).days, "Entry dirty": quotes.at[leg, "Entry"],
                        "Rolled dirty": quotes.at[leg, "Roll"], "Full yield gap (bp)": info.get("gap_bp"),
                        "Coupons": quotes.at[leg, "Flows"], "Repo (%)": quotes.at[leg, "Rate"] * 100,
                        "Financing": method, "Signed funding": quotes.at[leg, "Funding"], **provenance,
                        "Receivable": info.get("receivable"),
                        **{name: ", ".join(f"{d:%Y-%m-%d}" for d in info.get(key, ()))
                           for key, name in (("coupon_dates", "Entitlement"), ("payment_dates", "Payment"))}})
    return quotes, pd.DataFrame(details)


def show_bond_carry(series, positions, rows, market, spline, side, scale, confirmed):
    st.subheader("Carry")
    fit = state.get("fit") if confirmed else None
    paths = state.get("passage_result") if fit else None
    if paths and paths.get("fit") != fit:
        paths = None
    horizon = carry_horizon(series, paths, positions.Maturity.min())
    if not horizon:
        return
    end, steps, longer = horizon
    result = carry_quotes(positions, rows, end, market, spline)
    if not result:
        return
    quotes, details = result
    parts = pca.bond_carry(positions, end, quotes, details=True)
    currency = positions.Currency.iloc[0]
    columns = ["Dirty price change", "Coupons", "Funding", "Net carry"]
    display = parts.set_axis(columns, axis=1)
    display.insert(0, "Issue", positions.ID)
    if details.Financing.isin(["Leg override", "Imported", "Held flat"]).any():
        display["Effective repo (%)"] = quotes.Rate * 100
        display["Financing"] = details.Financing.to_numpy()
    st.dataframe(display, hide_index=True, placeholder="—", alt=f"Signed carry components in {currency}",
                 column_config={name: st.column_config.NumberColumn(format="%.2f") for name in columns})
    if parts.Carry.notna().all():
        total = parts.Carry.sum()
        st.markdown(f"**Total carry · {total:+,.2f} {currency} · {end:%Y-%m-%d}**")
        if total < 0 and longer:
            st.caption("Select the 90th percentile to check the cost of a longer wait.")
    elif parts[["Price", "Coupons"]].isna().any().any():
        st.caption("Complete the missing dirty prices and interim coupons. Enter zero explicitly for no coupons.")
    else:
        gross = parts.Price.sum() + parts.Coupons.sum()
        st.caption(f"Before financing · {gross:+,.2f} {currency} · Supply a rate or signed funding for each issue.")
    with st.expander("Calculation details"):
        st.dataframe(details, hide_index=True, placeholder="—", alt="Settlement, prices per 100, coupon dates and financing")
        st.caption("Prices and coupons per 100. The entry curve and full yield gap to that curve stay fixed. "
                   "Coupons earned after entry through exit count once, including unpaid receivables. No reinvestment.")
        st.caption(f"Simple repo · ACT/{quotes.Basis.iloc[0]} · Full cash financing, no haircut or margin repricing. "
                   f"Signed funding in {currency} replaces repo for the whole leg and includes any borrowing fees.")
        if market == "US Treasury":
            st.caption("US Treasury settlement defaults to T+1 on the Fedwire calendar when available.")
    if fit and steps:
        values, _ = models.conditional_distributions(fit, series.iloc[-1], steps)
        gross = side * scale * values["change"][0]
        cost = state.get("cost")
        costs = f" Round-trip cost {2 * cost * scale:,.2f} {currency}." if cost is not None else ""
        st.caption(f"Ideal synthetic spread · Expected gross convergence at this horizon {gross:+,.2f} {currency}.{costs} "
                   "Horizon carry is separate from the annual carry assumption.")


def bond_section(panel, draft):
    series = draft["position"]
    weights = draft["weights"].loc[lambda w: w.ne(0)]
    day, currency = series.index[-1], panel["currency"]
    confirmed = state.get("confirmed")
    if day != panel["levels"].index[-1] or day > panel["asof"] or confirmed and (
            confirmed["identity"] != draft["identity"] or confirmed["series"].index[-1] != day
            or not confirmed["weights"].equals(draft["weights"])):
        st.info("Review the current position and its entry date on Hedge Ratios.")
        return
    market = next((name for name, (unit, aliases) in data._MARKETS.items()
                   if unit == currency and (panel.get("issuer") or "").lower() in aliases), None)
    if not market or not panel.get("nominal") or not panel.get("kind"):
        st.info("Bond selection requires an identified nominal US Treasury or German federal yield curve "
                "with matching currency and yield convention.")
        forward("sources")
        return
    side = SIDES.get(state.get("side"))
    tenors = "–".join(leg_labels(panel, weights.index))
    source = panel.get("method_label") or panel["origin"]
    timing = " · Retrospective" if panel.get("retrospective") else ""
    st.caption(f"{day:%Y-%m-%d} · {currency} · {tenors} · {state.get('side') or 'No direction'} · "
               f"PCA · {source} · {panel['kind']} · {panel['mode']}{timing}")
    if "zero" in panel["kind"].lower():
        st.caption("Translating zero-coupon yield exposures to coupon-bond yields to maturity is approximate.")
    st.subheader("Bond selection")
    selected = select_issues(panel, weights, day, side, market)
    if selected:
        issues, rows, spline = selected
        size = position_size(weights, issues, rows, side, currency)
        if size:
            scale, positions = size
            show_bond_carry(series, positions, rows, market, spline, side, scale, confirmed)


def show_precision(series):
    key, fit = model_key("simulation"), state[model_key("fit")]
    weights = "" if issue_research else "fixed portfolio weights, "
    st.caption(f"Refits use the fitted OU process, {weights}the original first level and sample length.")
    with st.expander("Simulation settings"), st.container(horizontal=True):
        settings: dict = dict(on_change=state.pop, args=(key, None), persist_state="session")
        count = st.number_input("Number of simulations", 1, value=10_000, key=model_key("simulations"), **settings)
        seed = st.number_input("Seed", 0, value=42, key=model_key("refit_seed"), **settings)
    if st.button("Run Monte Carlo", key="run", type="primary"):
        state.pop(key, None)
        progress = st.progress(0., text="Simulating and refitting histories…")
        try:
            state[key] = models.precision(series, fit, count, seed, progress=progress.progress)
        finally:
            progress.empty()
    if key not in state:
        return
    result = state[key]
    valid = len(result["refits"])
    st.text(f"{valid:,} valid refits · {result['attempted']:,} attempted · Seed {result['seed']}")
    if valid < result["attempted"]:
        st.warning("Invalid refits were excluded. Summaries of the remaining estimates may be biased.")
    if result["summary"] is None:
        st.info("At least two valid refits are needed to summarize precision.")
        return
    st.caption("Bootstrap SE is the sample standard deviation of the refits. Quantiles are empirical.")
    keys = result["parameters"]
    values = show_parameters(series, fit, dict(zip(keys, result["summary"])))
    samples = models.annualize(dict(zip(keys, result["refits"].T)), data.FREQUENCIES[series.attrs["frequency"]])
    labels = values.Parameter + " (" + values.Unit + ")"
    key = st.selectbox("Parameter", list(labels.index), format_func=labels.get,
                       key=model_key("parameter"), persist_state="session", width=420)
    figure = diagnostics.histogram(samples[key], values.Estimate[key], labels[key])
    st.echarts_chart(figure, height=325, theme=None, alt=f"Refitted {labels[key]} with the observed estimate marked")


def horizons(frequency, grid=False, horizon=None):
    """Report each time once, including the simulation endpoint when supplied."""
    year = data.FREQUENCIES[frequency]
    week = 5 if frequency == "Daily" else year / 52
    month = year / 12
    dates = {"1W": week, "2W": 2 * week, "1M": month, "2M": 2 * month,
             "3M": 3 * month, "6M": 6 * month, "9M": 9 * month, "1Y": year}
    if grid:
        rounded = {round(j): name for name, j in dates.items() if j >= 1}
        dates = {name: n for n, name in rounded.items()}
    if horizon is not None:
        dates = {name: n for name, n in dates.items() if n <= horizon}
        if horizon not in dates.values():
            dates[f"{horizon // year}Y" if horizon % year == 0 else f"{horizon} obs."] = horizon
    return dates


def rv_steps(series):
    clock = series.attrs["frequency"]
    if clock:
        steps = horizons(clock, grid=True).get(state.get("rv_horizon"))
        if steps and steps <= series.attrs["limit"]:
            trade = active_trade()
            if trade and intended_exit(series, steps) >= trade["legs"].maturity_date.min():
                return None
            return steps


def intended_exit(series, steps):
    day, clock = series.index[-1], series.attrs["frequency"]
    if clock == "Daily":
        calendar = curves._calendar(state.curve_source["market"])
        return pd.Timestamp(np.busday_offset(day.date(), steps, roll="backward", busdaycal=calendar))
    return pca.carry_date(day, steps, clock)


def forecast_path(series, frame, dates, pnl):
    if not issue_research and not state.panel["later"].empty:
        try:
            observed = pca.observed_path(state.panel, state.basis, state.confirmed, int(frame.index[-1]))
        except ValueError as exc:
            st.caption(f"Observed path unavailable · {exc}")
        else:
            if not observed.empty and st.checkbox("Overlay later observations", key="pc_overlay", persist_state="session",
                                                  help="Entry weights, centring and fit stay fixed. Gaps mark missing quotes."):
                frame = frame.assign(Observed=observed)
                frame.loc[0, "Observed"] = series.iloc[-1]
    clock = observation_unit(series)
    labels = None
    if not issue_research:
        labels = {n: duration(n, clock) for n in frame.index}
        labels.update({n: label for label, n in dates.items()})
    figure = diagnostics.conditional_path(series, frame, clock, state[model_key("fit")]["mu"], labels, pnl)
    st.echarts_chart(figure, height=355, theme=None, key="conditional_path",
                     alt="Historical levels, entry, long-run mean, conditional expectation and pointwise two-SD bands")


def show_distributions(series):
    frequency, unit = series.attrs["frequency"], series.attrs["unit"]
    change = diagnostics.change_unit(series)
    fit, x = state[model_key("fit")], series.iloc[-1]
    trade = active_trade() if issue_research else None
    side = trade["direction"] if trade else None
    if not issue_research:
        side = SIDES.get(state.get("side"))
    year = data.FREQUENCIES[frequency]
    limit = min(year, series.attrs.get("limit", year))
    dates = horizons(frequency, grid=issue_research, horizon=limit)
    steps = list(dates.values())
    # Include fractional horizons in the plotted curve and read the table from the same exact transitions.
    grid = np.union1d(np.arange(1, limit + 1), steps)
    forecast, variance = models.conditional_distributions(fit, x, grid)
    mean, width = forecast["mean"], 2 * forecast["sd"]
    frame = pd.DataFrame({"Mean": mean, "−2 SD": mean - width, "+2 SD": mean + width}, index=grid)
    frame.loc[0] = x
    frame = frame.sort_index()
    indices = np.searchsorted(grid, steps)
    values = {name: v[indices] for name, v in forecast.items()}
    pnl = models.trade_outcomes(fit, x, forecast, side)
    if side:
        ratios = models.trade_ratios(values, steps, year, side)

    row = st.columns(3 if side else 2)
    row[0].metric(f"Latest observation ({unit})", f"{x:+.5g}")
    row[1].metric(f"Fitted mean ({unit})", f"{fit['mu']:+.5g}")
    if trade:
        row[2].metric("Convergence at the mean (bp)", f"{pnl['at_mean']:+.5g}")
    elif side:
        row[2].metric(f"Gross P&L at the mean ({change})", f"{pnl['at_mean']:+.5g}")
    forecast_path(series, frame, dates, pnl)

    if issue_research:
        n = rv_steps(series)
        if n:
            i = steps.index(n)
            summary = {"Expected level (bp)": values["mean"][i], "Expected Δ (bp)": values["change"][i],
                       "SD (bp)": values["sd"][i]}
            if trade:
                summary["Residual Sharpe"] = ratios["sharpe"][i]
                summary[f"Convergence estimate ({trade['currency']})"] = trade["scale"] * pnl["expected"][indices[i]]
            st.caption(f"{state.rv_horizon} · {duration(n, observation_unit(series))} · "
                       f"Intended exit {intended_exit(series, n):%d %b %Y}")
            st.dataframe(pd.DataFrame([summary]), hide_index=True, alt="Selected horizon residual forecast")
        else:
            st.caption("The selected issue horizon reaches redemption. Choose a shorter horizon on Rich/Cheap Analysis.")
        if trade:
            st.caption("The cash estimate is first-order residual convergence only. Curve moves, carry, financing "
                       "and costs also affect the bond return.")
        if limit < year:
            st.caption("Forecasts stop before redemption.")
        if frequency == "Daily" and "1W" in dates:
            st.caption("One week represents five daily observations.")

    number = st.column_config.NumberColumn
    with st.expander("Conditional densities and probabilities"):
        curves = {name: models.normal_grid(m, sd) for name, m, sd in zip(dates, values["mean"], values["sd"])}
        curves["Unconditional"] = models.normal_grid(fit["mu"], math.sqrt(variance))
        st.echarts_chart(diagnostics.densities(curves, x, unit), height=405, theme=None, key="densities",
                         alt="Gaussian densities by horizon, with the current level and stationary density")

        table = pd.DataFrame(values)
        table.columns = ["Expected level", "Expected change", "Std. dev.", "P(increase)", "P(decrease)"]
        table.insert(0, "Horizon", list(dates))
        columns = {"Expected level": number(f"Expected level ({unit})", format="%.6g"),
                   "Expected change": number(f"Expected change ({change})", format="%+.6g"),
                   "Std. dev.": number(f"Std. dev. ({change})", format="%.6g"),
                   "P(increase)": number(format="percent"), "P(decrease)": number(format="percent")}
        st.dataframe(table, hide_index=True, column_config=columns,
                     alt="Exact conditional moments and terminal probabilities by horizon")
        st.caption("P(increase) and P(decrease) compare the final level with entry. "
                   "First Passage Times estimates the probability of reaching a level by that date.")
    if not side:
        return
    with st.expander("Ex ante Sharpe ratio"):
        if trade:
            table = pd.DataFrame({"Horizon": list(dates), "Residual Sharpe": ratios["sharpe"],
                                  "Annualized residual Sharpe": ratios["annualized_sharpe"]})
            st.dataframe(table, hide_index=True, placeholder="—", alt="Signed gross residual Sharpe for the confirmed trade")
            st.caption("Signed convergence gain divided by conditional SD. Annualization assumes repeatable opportunities.")
            return
        table = pd.DataFrame({"Horizon": list(dates), "Sharpe ratio": ratios["sharpe"],
                              "Annualized Sharpe ratio": ratios["annualized_sharpe"]})
        columns = {name: number(format="%.4g") for name in table.columns[1:]}
        st.dataframe(table, hide_index=True, column_config=columns, placeholder="—",
                     alt="Signed gross ex ante Sharpe ratios by holding period")
        if st.checkbox("Show Sharpe curves", key="show_sharpe", persist_state="session"):
            st.echarts_chart(diagnostics.sharpe_chart(steps, ratios, observation_unit(series)),
                             height=280, theme=None, alt="Holding-period and annualized Sharpe by observation count")


def passage_summary(results, names, horizon, clock, unit):
    st.subheader(f"Summary statistics · {clock}")
    rows = []
    for barrier, r in results.items():
        median, slow = (f"{t:.5g}" if math.isfinite(t) else f"> {duration(horizon, clock)}" for t in r["quantiles"])
        rows.append((names[barrier], barrier, r["mean"], median, slow))
    value = f"Value ({unit})"
    table = pd.DataFrame(rows, columns=["Level", value, "Mean hitting time", "Median", "90th percentile"])
    columns = {name: st.column_config.NumberColumn(format="%.6g") for name in (value, "Mean hitting time")}
    st.dataframe(table, hide_index=True, column_config=columns, placeholder="—",
                 alt=f"First hitting times in {clock} for each fixed level")
    for barrier, r in results.items():
        if r["error"]:
            st.caption(f"{names[barrier]} · {r['error']}")
    if any(r["mean"] is None and not r["error"] for r in results.values()):
        st.caption("Means are unavailable where paths remain censored. Extend the horizon.")
    elif any(not np.isfinite(r["quantiles"]).all() for r in results.values()):
        st.caption("Extend the horizon to resolve the remaining percentiles.")


def interval(rate, count):
    low, high = models.binomial_interval(round(rate * count), count)
    return f"{low:.2%} to {high:.2%}"


def passage_questions(series, paths, names, horizon, grid):
    intervals = {}
    clock = observation_unit(series)
    st.markdown("**Probability between two dates**")
    with st.container(horizontal=True):
        start, end = (0, horizon) if grid else (0., float(horizon))
        a = st.number_input(f"After ({clock})", start, end, start, key=model_key("passage_from"), persist_state="session")
        b = st.number_input(f"Through ({clock})", start, end, end, key=model_key("passage_to"), persist_state="session")
    if a >= b:
        st.info("Choose an end after the start.")
    elif paths:
        rates = []
        for barrier, r in paths["grid" if grid else "bridge"].items():
            rate = models.passage_interval(r["times"], a, b)
            intervals[barrier] = interval(rate, len(r["times"]))
            if r["analytic"]:
                lo, hi = models.equilibrium_cdf(paths["fit"], series.iloc[-1], [a, b])
                rate = hi - lo
            rates.append(f"{names[barrier]} {rate:.2%}")
        st.caption(f"P({a:g} < τ ≤ {b:g}) · " + " · ".join(rates))

    st.markdown("**Level for a given probability**")
    method = "Observation dates" if grid else "Continuous · Bridge estimate"
    st.caption(f"{method} · {duration(horizon, clock)}")
    with st.container(horizontal=True):
        side = st.segmented_control("Level location", ["Upper", "Lower"], key=model_key("passage_direction"),
                                    persist_state="session")
        p = st.number_input("Desired hit probability", 0., 1., .1, step=.01, format="%.4f",
                            key=model_key("passage_probability"), persist_state="session")
    if side is None or not paths:
        return intervals
    if not 0 < p < 1:
        st.info("Choose a probability strictly between zero and one.")
        return intervals
    extrema = paths if grid else paths["bridge_extrema"]
    level, rate = models.inverse_stop(extrema, series.iloc[-1], p, side == "Upper")
    if level is None:
        st.info(f"The quantile is at entry. At most {rate:.2%} of paths move strictly to that side.")
    else:
        st.text(f"{side} level {level:.7g} {series.attrs['unit']} · Achieved hit probability {rate:.2%}")
        if not math.isclose(rate, p):
            st.caption("The achieved probability includes ties.")
    return intervals


def passage_details(results, names, dates, clock, count, seed, resolution, intervals):
    st.subheader("Hitting probabilities")
    probabilities = pd.DataFrame({names[b]: r["probabilities"] for b, r in results.items()})
    columns = {name: st.column_config.NumberColumn(format="percent") for name in probabilities}
    probabilities.insert(0, "Horizon", dates)
    st.dataframe(probabilities, hide_index=True, column_config=columns,
                 alt="Probability of reaching each level at least once by the stated horizon")
    st.caption("Each column shows the probability of reaching that level at least once by the stated time. "
               "A path can reach more than one level.")
    with st.expander("Simulation details", key=model_key("passage_details")):
        method = f"Bridge step ≤ {duration(resolution, clock)}" if resolution else "Observation dates"
        st.caption(f"{count:,} paths · Seed {seed} · {method}")
        rows = [(names[b], r["restricted"], r["se"], 1 - r["fraction"], interval(r["fraction"], count))
                for b, r in results.items()]
        table = pd.DataFrame(rows, columns=["Level", "Restricted mean", "Restricted mean SE", "Censored",
                                           "By horizon · 95% CI"])
        if intervals:
            table["In interval · 95% CI"] = list(intervals.values())
        st.dataframe(table, hide_index=True, placeholder="—",
                     column_config={"Censored": st.column_config.NumberColumn(format="percent")},
                     alt="Simulated capped hitting times and Monte Carlo uncertainty")
        st.caption(f"Restricted mean E[min(τ, H)] in {clock}. The Monte Carlo SE applies to capped times. "
                   "Wilson intervals use simulated hits only.")


def show_event(label, rate, count):
    if rate is not None:
        st.caption(f"{label} {rate:.2%} · Wilson 95% interval {interval(rate, count)}")


def rv_cash_table(position, end, **marks):
    currency = position["currency"]
    terms = state.get("rv_cash_rates", pd.DataFrame(index=position["legs"].index,
                                                  columns=["Rate", "Basis", "Costs"], dtype=float))
    cash = pca.position_cash(position, end, terms, **marks)
    amounts = cash.drop(columns="Settlement")
    total = amounts.sum(skipna=False)
    display = cash.rename_axis("Issue ID").reset_index()
    display["Settlement"] = display.Settlement.dt.strftime("%Y-%m-%d")
    st.dataframe(display, hide_index=True, placeholder="—", alt=f"Signed cash components by issue in {currency}",
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in amounts})
    summary = [f"{label} · {total[label]:+,.2f} {currency}" for label in ("Gross cash", "Net cash")
               if pd.notna(total[label])]
    if summary:
        st.markdown("**" + " · ".join(summary) + "**")
    if "spline" in marks and cash["Dirty price change"].isna().any():
        st.caption("The unchanged curve cannot price every rolled issue.")
    if pd.isna(total["Net cash"]):
        st.caption("A dash indicates missing data. Net cash requires complete marks, financing and costs for every issue.")


def show_rv_carry(position, exit_date):
    day, legs = position["day"], position["legs"]
    market, currency = state.curve_source["market"], position["currency"]
    st.caption(f"{short_dates(day, exit_date)} · {currency} · The entry curve and each full yield gap stay fixed. "
               "The roll excludes convergence.")
    with st.container(horizontal=True):
        settlement = st.date_input("Exit settlement", curves.settlement_date(exit_date, market),
                                   min_value=exit_date.date(), max_value=date(2199, 12, 31),
                                   format="YYYY-MM-DD", key="rv_cash_settlement", persist_state="session")
        basis = st.selectbox("Financing day count", [360, 365], format_func=lambda b: f"ACT/{b}",
                             key="rv_cash_basis", persist_state="session")
    inputs = pd.DataFrame({"Issue ID": legs.index, "Entry settlement": legs.settlement_date.dt.date,
                           "Repo (%)": np.nan, "Costs": np.nan})
    edited = bond_grid("rv_cash_terms", (day, exit_date, tuple(legs.face.items())), inputs,
                       disabled=["Issue ID", "Entry settlement"], alt=f"Annual repo rates and round-trip costs in {currency}",
                       column_config={"Costs": st.column_config.NumberColumn(f"Round-trip costs ({currency})", min_value=0.)})
    if (edited.Costs < 0).any() or np.isinf(edited[["Repo (%)", "Costs"]]).any().any():
        state.pop("rv_cash_rates", None)
        raise ValueError("Check financing and enter a nonnegative round-trip cost per leg.")
    state.rv_cash_rates = pd.DataFrame(dict(Rate=edited["Repo (%)"] / 100, Basis=basis, Costs=edited.Costs))
    st.caption("Annual repo rates apply to the full dirty value until settlement. Round-trip costs stay fixed "
               "for early exits. Enter zero explicitly where applicable.")
    if not settlement:
        st.info("Enter the exit settlement date to calculate carry.")
        return
    rv_cash_table(position, exit_date, settlement=pd.Timestamp(settlement),
                  spline=state.curve_result["history"][day]["spline"])


def show_observed(position, exit_date, target, stop):
    st.subheader("Observed outcome")
    source, day = state.curve_source, position["day"]
    identity = day, exit_date, tuple(source["digests"].items())
    if state.get("rv_cash_history", (None,))[0] != identity:
        marks = pca.outcome_history(source, state.curve_result, day, exit_date)
        state.rv_cash_history = identity, marks
    history, sections = state.rv_cash_history[1]
    if len(history) == 1:
        st.caption(f"No later quotes are available through {exit_date:%Y-%m-%d}.")
        return
    path, rule = pca.observed_exit(position, history, exit_date, target, stop)
    end = path.index[-1]
    st.caption(f"{rule} · {end:%Y-%m-%d} · Indicative closing marks. A quoted crossing does not guarantee a fill "
               "at the barrier.")
    if path.iloc[1:].notna().any():
        dated_chart(path.to_frame("Observed residual"), "Residual (bp)", "rv_cash_path", frequency=position["clock"])
    if path.isna().any():
        st.caption("Missing residual marks · " + ", ".join(path.index[path.isna()].strftime("%Y-%m-%d")))
    if pd.notna(path.iloc[-1]):
        gain = position["direction"] * position["scale"] * (path.iloc[-1] - path.iloc[0])
        st.caption(f"Residual · {path.iloc[-1]:+.3f} bp · First-order convergence estimate · "
                   f"{gain:+,.2f} {position['currency']}")
    else:
        st.caption("No complete residual mark at the intended exit.")
    if end not in sections:
        st.caption("No exit prices on this date. No other quote was substituted.")
        return
    st.caption(f"Dirty-price results in {position['currency']} include earned coupons once. "
               "Net cash uses the financing and cost assumptions from Carry & Financing.")
    rv_cash_table(position, end, rows=sections[end])


def show_execution(series):
    fit, x = state.fit, series.iloc[-1]
    unit, clock = diagnostics.change_unit(series), observation_unit(series)
    side = SIDES.get(state.get("side"))
    if not side:
        st.info("Choose a direction on Hedge Ratios to evaluate a trade.")
        return
    settings: dict = dict(on_change=clear_execution, persist_state="session")
    with st.container(horizontal=True):
        target = barrier_input(series, "Target level (optional)", "execution_target")
        stop_type = st.selectbox("Stop type", execution.STOP_TYPES, index=None, key="stop_type", **settings)
        stop = barrier_input(series, "Fixed stop level", "execution_stop") if stop_type == "Fixed level" else None
    with st.container(horizontal=True):
        size_rule = st.selectbox("Size rule", execution.SIZE_RULES, index=None, key="size_rule", **settings)
        cap = None
        if size_rule == "Capped scaling":
            cap = st.number_input("Maximum size", min_value=1., value=2., key="size_cap", **settings)
        steps = horizon_input(series, "Maximum holding period")
    details = st.expander("Carry, costs, drawdown and simulation details")
    with details:
        carry, cost = trade_inputs(series)
        with st.container(horizontal=True):
            limit = st.number_input(f"Drawdown limit ({unit})", min_value=0., value=None,
                                    key="drawdown_limit", **settings)
            tolerance = st.number_input("Maximum breach probability", 0., 1., .05, key="tolerance", **settings)
        with st.container(horizontal=True):
            count, seed = path_inputs("passage", clear_passage)
        st.caption("A blank target leaves the trade without a profit target. Capped scaling starts with one unit "
                   "and follows the remaining distance to the target. "
                   "The moving stop follows the adverse two-SD band. Exits use observed levels including overshoots.")

    plan = dict(target=target, stop_type=stop_type, stop=stop, size_rule=size_rule, cap=cap)
    problem = None
    try:
        execution.validate_plan(x, steps, side, **plan)
    except ValueError as exc:
        problem = str(exc)
    if st.button("Evaluate trade", key="evaluate", type="primary", disabled=bool(problem)):
        clear_execution()
        try:
            with st.spinner("Evaluating the plan on observation dates…"):
                state.execution_result = execution.evaluate(
                    series, fit, steps, data.FREQUENCIES[series.attrs["frequency"]], side, **plan,
                    carry=carry or 0., cost=cost or 0., limit=limit, tolerance=tolerance, simulations=count, seed=seed)
        except (ValueError, ArithmeticError) as exc:
            st.warning(str(exc))
    if problem:
        st.info(problem)
        return
    if "execution_result" not in state:
        return
    result = state.execution_result
    rows = result["rows"]
    table = pd.DataFrame(rows)
    columns = {"rule": "Plan", "mean": "Mean P&L", "sd": "SD", "ratio": "Mean / SD", "loss": "P(loss)",
               "median": f"Median {clock}", "drawdown": "Mean max drawdown", "breach": "P(breach)",
               "status": "Status"}
    if limit is None:
        columns.pop("breach")
    if not any(table.status):
        columns.pop("status")
    formats = {name: st.column_config.NumberColumn(format="percent" if key in ("loss", "breach") else "%.5g")
               for key, name in columns.items() if key not in ("rule", "status")}
    st.caption(f"Monitored at observation dates · {count:,} common paths · P&L in {unit}. "
               "Hold keeps one unit on the chosen side until the horizon.")
    if limit is not None:
        st.caption(f"Estimated probability of drawdown above {limit:.6g} {unit} · Allowed {tolerance:.2%}.")
    st.dataframe(table[list(columns)].rename(columns=columns), column_config=formats, hide_index=True,
                 placeholder="—", alt="Trade outcomes at the common horizon")
    if len(rows) == 1:
        st.caption("Your plan already holds one unit to the horizon, so the benchmark shares this row.")
    st.echarts_chart(diagnostics.strategy_chart(result, rows[0], x, clock, series.attrs["unit"]),
                     theme=None, height=355, alt="Forecast mean and two-SD bands with your plan's entry and exits")
    with details:
        for row in rows:
            st.text(f"{row['rule']} · Mean turnover {row['turnover']:.5g} · Mean peak size {row['peak']:.5g} · "
                    f"Monte Carlo SE of mean P&L {row['se']:.5g}")
            for event, key in (("Target first", "target_first"), ("Stop first", "stop_first"),
                               ("Time exit", "time_exit"), ("Loss", "loss"), ("Drawdown breach", "breach")):
                show_event(event, row[key], count)
        st.caption("Intervals measure simulation uncertainty under the fitted OU process.")


def rv_execution(position, end):
    """Evaluate the declared levels before exposing any later marks."""
    series, direction = position["series"], position["direction"]
    steps = rv_steps(series)
    entry, fit = series.iloc[-1], state.rv_ou_fit
    favorable = "Lower" if direction < 0 else "Higher"
    st.caption(f"Intended exit {end:%d %b %Y} · Entry {entry:+.4f} bp · OU mean {fit['mu']:+.4f} bp · "
               f"{favorable} residuals are favourable.")
    settings = dict(value=None, format="%.8g", on_change=state.pop, args=("rv_exit_result", None),
                    persist_state="session")
    left, right = st.columns(2)
    target = left.number_input("Target (bp, optional)", key="rv_exit_target", **settings)
    stop = right.number_input("Stop (bp, optional)", key="rv_exit_stop", **settings)
    with st.expander("Simulation settings"), st.container(horizontal=True):
        count, seed = path_inputs("exit", lambda: state.pop("rv_exit_result", None))
    plan = dict(target=target, stop=stop, stop_type="No stop" if stop is None else "Fixed level", size_rule="One unit")
    try:
        execution.validate_plan(entry, steps, direction, **plan)
    except ValueError:
        st.info("Set the target below entry and the stop above it." if direction < 0 else
                "Set the target above entry and the stop below it.")
        return
    if st.button("Evaluate trade", key="rv_evaluate", type="primary"):
        state.rv_exit_result = execution.evaluate(series, fit, steps, data.FREQUENCIES[position["clock"]],
                                                  direction, **plan, simulations=count, seed=seed)
    if "rv_exit_result" not in state:
        return
    table = pd.DataFrame(state.rv_exit_result["rows"])
    if len(table) == 1:
        table.loc[0, "rule"] = "Hold to horizon"
    labels = {"rule": "Plan", "mean": "Mean gain (bp)", "sd": "SD (bp)", "loss": "P(loss)",
              "target_first": "Target first", "stop_first": "Stop first", "time_exit": "Time exit"}
    formats = {labels[k]: st.column_config.NumberColumn(format="percent")
               for k in ("loss", "target_first", "stop_first", "time_exit")}
    st.caption(f"{count:,} common OU paths · Gross residual outcomes at observation dates, including overshoots.")
    st.dataframe(table[list(labels)].rename(columns=labels), hide_index=True, column_config=formats,
                 alt="Simulated residual outcomes under the declared exit rules")
    show_observed(position, end, target, stop)


def change_monitoring():
    if not issue_research:
        drop_keys("bond_cash", "bond_date")
    key = model_key("passage_view")
    if state.get(key) != "Cumulative probability":
        state.pop(key, None)
    for field in ("passage_from", "passage_to"):
        key = model_key(field)
        if key in state:
            value = state[key]
            if state[model_key("passage_grid")] and value != int(value):
                state.pop(key)
            else:
                state[key] = int(value) if state[model_key("passage_grid")] else float(value)


def show_passage(series):
    unit, clock = series.attrs["unit"], observation_unit(series)
    frequency = series.attrs["frequency"]
    periods = data.FREQUENCIES[frequency]
    x, fit = series.iloc[-1], state[model_key("fit")]
    reference = fit["mu"]
    entry, equilibrium, waiting = st.columns(3)
    entry.metric(f"Entry ({unit})", f"{x:.7g}")
    equilibrium.metric(f"Long-run mean ({unit})", f"{reference:.7g}")
    grid = st.segmented_control(f"Monitoring · {frequency}", [False, True], default=False, required=True,
                                format_func=lambda value: "Observation dates" if value else "Continuous",
                                key=model_key("passage_grid"), on_change=change_monitoring, persist_state="session")
    with st.expander("Target and stop levels", key=model_key("passage_levels")), st.container(horizontal=True):
        target = barrier_input(series, "Target level", "passage_target")
        stop = barrier_input(series, "Stop level", "passage_stop")
    levels = [(reference, "Long-run mean"), (target, "Target"), (stop, "Stop")]
    if issue_research:
        levels.append((0., "Zero residual"))
    names = {b: " / ".join(name for value, name in levels if value == b) for b, _ in levels if b is not None}
    with st.expander("Simulation settings", key=model_key("passage_settings")), st.container(horizontal=True):
        horizon = horizon_input(series, "Maximum horizon")
        count, seed = path_inputs("passage", clear_passage)
    questions = st.expander("Additional questions", key=model_key("passage_questions"))
    reports = {"bridge": horizons(frequency, horizon=horizon), "grid": horizons(frequency, True, horizon)}
    key = model_key("passage_result")
    if key in state and state[key].get("fit") != fit:
        clear_passage()
    if st.button("Run Monte Carlo", key="run_passage", type="primary"):
        state.pop(key, None)
        with st.spinner("Simulating first passage times…"):
            paths = models.monitored_passages(series, fit, names, horizon, count, seed)
            steps = list(reports["bridge"].values())
            paths["bridge_extrema"] = {}
            times = models.first_passage_times(fit, x, names, horizon, periods, count, [seed, 7, 1],
                                               reports=steps, extrema=paths["bridge_extrema"])
            paths["bridge"] = {b: models.passage_statistics(t, horizon, steps, fit=fit, current=x, barrier=b)
                               for b, t in times.items()}
            paths["grid"] = {b: models.passage_statistics(t, horizon, list(reports["grid"].values()), discrete=True)
                             for b, t in paths["times"].items()}
            paths.update(reference=reference, fit=fit.copy())
            state[key] = paths

    paths = state.get(key)
    mode = "grid" if grid else "bridge"
    results = paths[mode] if paths else None
    mean = results[reference]["mean"] if results else None
    waiting.metric(f"Mean time to equilibrium ({clock})", f"{mean:.6g}" if mean is not None else "—")
    if frequency == "Weekly":
        days = f"{mean * 7:.2f}" if mean is not None else "—"
        waiting.caption(f"{days} calendar days")
    with questions:
        intervals = passage_questions(series, paths, names, horizon, grid)
    if not results:
        return

    left, right = st.columns(2)
    options = [*names, "All levels"] if len(names) > 1 else list(names)
    selected = left.selectbox("Level", options, key=model_key("passage_level"),
                              format_func=lambda b: names.get(b, b), persist_state="session")
    kind = "Probability mass" if grid else "Density"
    view = right.segmented_control("Distribution", [kind, "Cumulative probability"], default=kind,
                                   required=True, key=model_key("passage_view"), persist_state="session")
    curves = {names[b]: r for b, r in results.items() if selected in ("All levels", b)}
    figure = diagnostics.passage_chart(curves, horizon, clock, view == "Cumulative probability")
    if figure is not None:
        st.echarts_chart(figure, height=365, theme=None, key=model_key("passage_plot"),
                         alt=f"{view} of first passage times in {clock} for the selected levels")
    elif grid:
        st.caption("No simulated paths reached the selected levels by the horizon.")
    if x in results:
        st.caption(f"{names[x]} is reached at entry. All its probability mass is at time zero.")
    if view == "Density":
        missing = [name for name, r in curves.items() if r["density"] is None and r["cdf"][1][0] == 0]
        if missing:
            st.caption(f"{', '.join(missing)} · Too few distinct hits for a smooth density.")
    passage_summary(results, names, horizon, clock, unit)
    dates = [duration(n, clock) if grid or name.endswith("obs.") else name for name, n in reports[mode].items()]
    resolution = None if grid else models.passage_step(fit, periods)
    passage_details(results, names, dates, clock, count, seed, resolution, intervals)


def time_ready(values):
    panel = state.panel
    freq = panel["frequency"]
    return bool(freq) and (panel["equal_time"] or data.regular(values.index, freq))


def files_changed(digests):
    try:
        return any(data.sha256(data.read_local(name)).hexdigest() != digest for name, digest in digests.items())
    except (OSError, ValueError):
        return True


def load_pca(panel):
    old = state.get("panel")
    if panel is None:
        reset_panel()
        return
    if old is None or panel["identity"] != old["identity"]:
        try:
            basis = pca.fit(panel["levels"], panel["mode"] == "Changes")
        except (ValueError, ArithmeticError) as exc:
            if page == "sources":
                reset_panel()
            raise ValueError(f"{exc} Check the selected quotes, their units and the date range.") from exc
        reset_panel()
        state.basis = basis
    elif panel["equal_time"] != old["equal_time"]:
        clear_results()
        state.pop("pc_summary", None)
    state.panel = panel


def refresh_inputs():
    # A running session may still refer to a removed estimator.
    fit = state.get("curve_result")
    panel = state.get("panel", {})
    if ((fit and fit["settings"][-1] not in curves.METHODS)
            or (panel.get("origin") == "Bond curve" and panel.get("method") not in curves.METHODS)):
        clear_curves()
        drop_keys("entry_", "curve_method")
        state.page = "curves" if state.get("curve_source") else "sources"
        st.rerun()
    # Changed files must be read by the page which owns the parsing choices.
    if page == "sources":
        return
    if "curve_source" in state and "evaluation" not in state.curve_source:
        state.page = "sources"
        st.rerun()
    sources = [state.get("curve_source"), state.get("panel"), *state.get("references", {}).values()]
    if any(s and files_changed(s["digests"]) for s in sources):
        state.page = "sources"
        st.rerun()
    hedge = state.get("draft", {}).get("hedge")
    if not issue_research and hedge and page != "hedge" and files_changed(hedge["digests"]):
        state.page = "hedge"
        st.rerun()


def show_research(sample):
    if observation_unit(sample) == "observations":
        st.caption("Weekend observations present · Annualization assumes 252 observations per year.")
    views = {"diagnostics": show_diagnostics, "estimation": show_estimate, "precision": show_precision,
             "distributions": show_distributions, "passage": show_passage, "execution": show_execution}
    views[page](sample)


def render_page(sample):
    if page == "sources":
        show_sources()
        return
    if page == "curves":
        show_curves(state.get("curve_source"))
        return
    if page in RV_PAGES:
        show_bond_value()
        return
    if page == "rv_trade":
        construct_trade()
        return
    if issue_research and page in ("rv_carry", "execution"):
        end = intended_exit(sample, rv_steps(sample))
        (show_rv_carry if page == "rv_carry" else rv_execution)(state.rv_position, end)
        return
    if page == "spread":
        return
    if page in RESEARCH:
        show_research(sample)
        return
    panel = state.panel
    if page == "individual":
        show_individual(panel)
    elif page == "bonds":
        bond_section(panel, state.draft)
    else:
        b = state.basis
        if b["changes"] and page not in ("hedge", "exposure", "stability"):
            st.caption(f"{len(b['x']):,} changes between successive observations, dated by the second quote.")
        if b["tied"]:
            st.warning("Tied factors · " + ", ".join(b["tied"]) + ". Only their joint space is identified.")
        if not data.regular(panel["levels"].index, panel["frequency"]):
            st.caption("Irregular intervals · " + ("Each interval counts as one step." if panel["equal_time"]
                       else "For time calculations, check the frequency and gaps on Sources."))
        if page in ("exposure", "stability"):
            if state.draft.get("pending"):
                st.warning("Complete the external hedge on Hedge Ratios. Only the internal basket is shown.")
            if page == "exposure":
                show_exposure(panel, b, state.draft)
            else:
                hedge_details(panel, b, state.draft)
                confirm_position(panel, state.draft)
        else:
            views = {"structure": show_structure, "factors": show_factors, "external": explore_external,
                     "idea": show_idea, "maturities": show_residuals, "hedge": show_hedge}
            views[page](panel, b)


def next_page():
    if page == "sources":
        if state.get("panel", {}).get("market", "Yield curve") != "Yield curve":
            forward("individual")
        elif not locked("curves", reason):
            st.button("Continue to Yield Curves", key="next_curves", type="primary", icon=":material/arrow_forward:",
                      icon_position="right", on_click=state.update, kwargs={"page": "curves"})
    elif page == "idea":
        view = complete_view()
        if view:
            forward("hedge" if view == EXISTING else "maturities")
    elif page in ("hedge", "exposure"):
        key = "exposure" if page == "hedge" else "stability"
        forward(key, f"Continue to {title(key)}")
    elif issue_research and page == "passage":
        forward("rv_carry")
    elif page == "rv_carry":
        forward("execution")
    elif page == "passage":
        if "passage_result" in state and not locked("bonds", reason):
            forward("bonds")
        else:
            forward("execution")
    else:
        sequence = {"individual": "structure", "structure": "factors",
                    "factors": "idea", "external": "idea", "maturities": "hedge",
                    "spread": "diagnostics", "diagnostics": "estimation", "estimation": "distributions",
                    "precision": "distributions", "distributions": "passage", "bonds": "execution"}
        if page in sequence:
            forward(sequence[page])


st.set_page_config(page_title="Relative Value · PCA & Mean Reversion", layout="wide")
issue_research = state.setdefault("analysis", "PCA") == "Bond RV"
last_page = "rv_page" if issue_research else "pc_page"
entry = "rich_cheap" if issue_research else "individual"
restore = state.setdefault("page", "sources") is None
if restore:
    state.page = state.get(last_page, entry)
page = state.page
refresh_inputs()
if "rv_analysis" in state and ("fits" not in state.rv_analysis or
                               state.rv_analysis.get("spec") != diagnostics.STATIONARITY_SPECIFICATION):
    clear_rv_position()
    drop_keys("rv_analysis", "rv_ids", "rv_edit_")
    if issue_research and page not in RV_PAGES | {"sources", "curves"}:
        state.page = "valuation_history"
        st.rerun()
with st.container(width="stretch" if page == "sources" else 1050):
    header()
    context = st.container()
    if issue_research:
        sample = state.get("rv_sample")
        reason = None
    else:
        position = state.get("confirmed", {})
        sample = position.get("series")
        reason = screen(sample, position["identity"]) if sample is not None else None
    why = locked(page, reason)
    if why and (restore or not in_route(page)):
        state.page = next(k for k in (entry, "curves", "sources") if not locked(k, reason))
        st.rerun()
    if why:
        st.info(why)
    else:
        if page not in ("sources", "curves"):
            state[last_page] = page
        try:
            render_page(sample)
        except (ValueError, ArithmeticError) as exc:
            st.warning(str(exc))
        else:
            next_page()
    with context:
        context_line()
    sidebar(reason)
