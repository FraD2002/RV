"""Relative value · Principal components, position analysis and implementation."""

from datetime import date
import math

import numpy as np
import pandas as pd
import streamlit as st

import breaks
import data
import diagnostics
import execution
import models
import pca


PAGES = {
    "sources": ("Data", "Sources",
        "Choose the market, instruments and dates used to estimate the principal components. Check "
        "the units and sampling frequency before continuing."),
    "individual": ("Data", "Individual Series",
        "Inspect each series on the dates shared by the instruments. Check for gaps, unusual moves "
        "and inconsistent units."),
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
        "Choose the period for the confirmed spread. Check for changes in its mean and examine the "
        "evidence for stationarity."),
    "diagnostics": ("Mean Reversion", "Diagnostics",
        "Compare the average change and the variability of changes at different starting levels of "
        "the spread."),
    "estimation": ("Mean Reversion", "Specification & Estimation",
        "Compare the fitted model with the empirical drift and volatility. Review the parameter "
        "estimates and the evidence behind the model choice."),
    "precision": ("Mean Reversion", "Precision",
        "Examine how much the parameter estimates could vary across samples under the fitted "
        "model. The position weights are held fixed."),
    "distributions": ("Mean Reversion", "Conditional Distributions",
        "Starting at the last observed spread, compare expected changes and risk across holding "
        "periods."),
    "passage": ("Mean Reversion", "First Passage Times",
        "Estimate how long it may take to reach a chosen level and the probability of reaching it "
        "before a given date."),
    "bonds": ("Trade Implementation", "Bond Selection & Carry",
        "Select the bonds, translate the spread weights into face amounts and calculate carry over "
        "the holding period."),
    "execution": ("Trade Implementation", "Execution Strategies",
        "Evaluate the direction, size and exit rules you choose. Compare the result with holding "
        "the same side to the horizon."),
}
FIT_PAGES = {"precision", "distributions", "passage", "execution"}
RESEARCH = {"diagnostics", "estimation"} | FIT_PAGES
VIEWS = ("Observed and fitted changes", "Drift and diffusion")
PERIODS = {"Daily": "trading days", "Weekly": "weeks", "Monthly": "months", "Quarterly": "quarters", "Annual": "years"}
state = st.session_state
parse = st.cache_data(show_spinner=False)(data.parse_csv)


def change_files(key):
    state.pop(key + "_columns", None)
    if key == "pca":
        for setting in ("pca_currency", "pca_frequency", "pca_base", "pca_equal_time"):
            state.pop(setting, None)


def source_columns(key, many, files=st):
    """Keep local source selections separate for the panel and external relationships."""
    available = data.local_files()
    files_key, columns_key = key + "_files", key + "_columns"
    previous = state.get(files_key)
    if previous:
        missing = [f for f in (previous if many else [previous]) if f not in available]
        if missing:
            st.warning("No longer available · " + ", ".join(missing))
            available += missing
    options: dict = dict(key=files_key, persist_state="session", on_change=change_files, args=(key,))
    names = (files.multiselect("CSV files", available, wrap=True, **options) if many
             else st.selectbox("CSV file", available, index=None, **options))
    if not names:
        return {}
    items = []
    for name in (names if many else [names]):
        try:
            file = parse(data.read_local(name), name)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{name} · {exc}") from exc
        items.extend((file, pos, label) for pos, label in file.labels.items())
    labels = [label for _, _, label in items]
    choices = {label if labels.count(label) == 1 else f"{label} ({file.name})": (file, pos)
               for file, pos, label in items}
    old = state.get(columns_key)
    labels = list(choices)
    if old:
        labels += [c for c in (old if many else [old]) if c not in choices]
    options = dict(key=columns_key, persist_state="session")
    selected = (st.multiselect("Columns", labels, default=list(choices), **options) if many
                else st.selectbox("Column", labels, index=0 if len(labels) == 1 else None, **options))
    if not selected:
        return {}
    selection = selected if isinstance(selected, list) else [selected]
    missing = [c for c in selection if c not in choices]
    if missing:
        raise ValueError("Missing selected columns · " + ", ".join(missing))
    return {c: choices[c] for c in selection}


def quote_history(columns, units, asof, key, start):
    series, later, formats, details, identity = {}, {}, {}, [], []
    for label, (file, pos) in columns.items():
        settings = {"date_format": formats.get(file.name)}
        while True:
            try:
                quotes, future, note = data.asof_quotes(file, pos, units[label], asof, start=start, **settings)
                break
            except data.Ambiguous as exc:
                name = file.name if exc.field == "date_format" else label
                chosen = st.selectbox(f"{name} · {exc}", exc.options, index=None, persist_state="session",
                                      key=f"{key}_{name}_{exc.field}")
                if chosen is None:
                    return None
                if exc.field == "date_format":
                    formats[file.name] = chosen
                settings[exc.field] = chosen
            except ValueError as exc:
                raise ValueError(f"{label} · {exc}") from exc
        if "warning" in future.attrs:
            st.caption(future.attrs["warning"])
        series[label], later[label] = quotes, future
        details.append({"Label": label, "Quotes": len(quotes), "Excluded": quotes.attrs["excluded"],
                        "Date format": settings["date_format"] or "Detected",
                        "Decimal": settings.get("decimal", "Detected"),
                        "Publication dates": file.publication is not None, "Cleaning": note or "None"})
        identity.append((file.name, pos, file.labels[pos], label, quotes.attrs["unit"],
                         quotes.attrs["digest"], tuple(settings.items())))
    digests = {file.name: file.digest for file, _ in columns.values()}
    return series, later, pd.DataFrame(details), tuple(identity), digests


def external_series(panel, key, many=False):
    """Return external quotes on their original dates for exact-date matching by the caller."""
    try:
        columns = source_columns(key, many)
        if not columns:
            return None
        unit = st.selectbox("External quote unit", [*data.FACTORS, "index points"], index=None,
                            accept_new_options=True, placeholder="As quoted", key=key + "_unit",
                            persist_state="session")
        result = quote_history(columns, dict.fromkeys(columns, unit), panel["asof"], key, panel["levels"].index[0])
        if result is None:
            return None
        series, later, _, identity, digests = result
        units = {k: v.attrs["unit"] for k, v in series.items()}
        def combine(parts):
            values = pd.concat(parts, axis=1, sort=True) if many else next(iter(parts.values()))
            values.attrs.update(digests=digests, units=units, unit=next(iter(units.values())))
            return values
        return combine(series), combine(later), identity
    except (OSError, ValueError) as exc:
        st.warning(str(exc))


def set_source_unit(editor):
    """Apply a bulk edit once, solely to the currently selected instruments."""
    unit = state.pop("pca_unit", None)
    if unit:
        state.pca_tables[editor]["Unit"] = unit
        state.pop(editor, None)


def instrument_table(columns, market):
    rows = [{"File": f.name, "Column": f.labels[i], "Label": label,
             **data.instrument(f.labels[i], market)} for label, (f, i) in columns.items()]
    meta = pd.DataFrame(rows)
    curves = meta.pop("Curve").dropna() if "Curve" in meta else pd.Series(dtype=str)
    suggested = meta.pop("Currency").dropna() if "Currency" in meta else pd.Series(dtype=str)
    expected = suggested.iloc[0] if not suggested.empty else ""
    currency = state.get("pca_currency", expected).strip().upper() if market == "Yield curve" else ""
    settings = data.sha256(repr((market, rows)).encode()).hexdigest()[:16]
    editor = f"pca_meta_{settings}"
    tables = state.setdefault("pca_tables", {})
    previous = tables.setdefault(editor, meta)
    # Streamlit keeps cell edits only while the widget is mounted.
    if editor not in state:
        state.pca_table_source = previous.copy()
    needs_edit = curves.nunique() > 1 or (market == "Yield curve" and (not currency or expected and currency != expected))
    try:
        ordered = data.coordinates(previous.set_index("Label"), market)
        rebase = market in ("Commodities", "FX") and state.get("pca_rebase", False)
        data.analysis_unit(ordered, market, rebase)
    except ValueError:
        ordered = None
    with st.expander("Edit instruments", expanded=bool(needs_edit or ordered is None)):
        with st.container(horizontal=True):
            if market == "Yield curve":
                currency = st.text_input("Curve currency", expected, key="pca_currency",
                                         persist_state="session", width=180).strip().upper()
            st.selectbox("Set the source unit for all selected instruments",
                         [*data.FACTORS, "volatility points", "index points", "USD", "EUR"], index=None,
                         placeholder="Keep individual units", accept_new_options=True, key="pca_unit",
                         on_change=set_source_unit, args=(editor,))
        if market in ("Yield curve", "Swap forwards", "Volatility surface", "Sovereign CDS"):
            st.caption("Enter tenors in years.")
        elif market == "FX":
            st.caption("Set quote directions for a common reference currency. Enter units after inversion.")
        config = {"Direction": st.column_config.SelectboxColumn(options=["As quoted", "Reciprocal"], required=True)}
        meta = st.data_editor(state.pca_table_source, hide_index=True, disabled=["File", "Column"],
                              column_config=config, key=editor,
                              alt="Selected quotes, display labels, source units and tenor details")
    meta["Label"] = meta.Label.fillna("").str.strip()
    meta["Unit"] = meta.Unit.fillna("").str.strip()
    tables[editor] = meta.copy()
    if curves.nunique() > 1:
        raise ValueError("Choose one yield curve. Incompatible series · " + ", ".join(meta.Column[curves.index]))
    if market == "Yield curve" and (not currency or expected and currency != expected):
        raise ValueError("Check the curve currency for " + ", ".join(meta.Column) + ".")
    if ordered is None or not previous.equals(meta):
        ordered = data.coordinates(meta.set_index("Label"), market)
    return ordered, currency


def tenor(years):
    return f"{12 * years:g}M" if years < 1 else f"{years:g}Y"


def instrument_summary(meta, currency, unit):
    summary = meta.drop(columns=["File", "Column", "Base", "Scale"], errors="ignore").reset_index()
    for field in ("Maturity", "Expiry", "Underlying", "Start", "End"):
        if field in summary:
            summary[field] = summary[field].map(tenor)
    if currency:
        summary["Currency"] = currency
    summary["Source unit"] = summary.pop("Unit")
    summary["Analysis unit"] = unit
    st.dataframe(summary.rename(columns={"Label": "Instrument"}),
                 hide_index=True, row_height=28,
                 alt="Instruments in PCA order with source and analysis units")


def observation_clock(levels, frequency, identity):
    """Explicit equal-time acknowledgement applies only to the same observation schedule."""
    if not frequency:
        state.pop("pca_equal_time", None)
        st.warning("Choose a source frequency for time-based analysis.")
        return False
    dates, source = levels.index, "selected period"
    panel = state.get("panel")
    if panel and identity == panel["identity"] and "confirmed" in state and data.regular(dates, frequency):
        dates, source = state.confirmed["series"].index, "confirmed spread"
    missing = data.missing_periods(dates, frequency)
    schedule = (frequency, source, dates.asi8.tobytes()) if missing else None
    if not missing or schedule != state.get("pca_schedule"):
        state.pop("pca_equal_time", None)
    state.pca_schedule = schedule
    if not missing:
        return False
    st.warning(f"{missing:,} missing period{'s' if missing != 1 else ''} in the {source}, including any holidays. "
               "Use a regular segment or specify equal observation time.")
    return st.checkbox("Treat successive observations as equally spaced", key="pca_equal_time",
                       persist_state="session", help="Count each interval as one period, including gaps.")


def sampled_date(label, dates, key):
    if key in state and state[key] not in dates:
        del state[key]
    return st.selectbox(label, list(dates), format_func=lambda d: f"{d:%Y-%m-%d}",
                        key=key, persist_state="session", width=220)


def pca_sources():
    markets = ["Yield curve", "Swap forwards", "Volatility surface", "Sovereign CDS", "Commodities", "FX", "Other"]
    try:
        with st.container(horizontal=True):
            market = st.selectbox("Market", markets, key="pca_market", persist_state="session", width=250)
            files = st.container()
        selected = source_columns("pca", True, files)
        if len(selected) < 2:
            if selected or state.get("pca_files"):
                st.info("Select at least two comparable series for PCA.")
            return None
        summary = st.container(key="instrument_summary")
        meta, currency = instrument_table(selected, market)
        lookup = {(f.name, f.labels[i]): (f, i) for f, i in selected.values()}
        columns = {row.Index: lookup[row.File, row.Column] for row in meta.itertuples()}
        st.subheader("Analysis period")
        with st.container(horizontal=True):
            dates: dict = dict(min_value=date(1700, 1, 1), max_value=date(2200, 1, 1),
                               format="YYYY-MM-DD", persist_state="session")
            start = st.date_input("Start date", None, key="pca_start", **dates)
            cutoff = st.date_input("End date (as of)", None, key="pca_asof",
                                   help="Only observations available by this date are used.", **dates)
            mode = st.selectbox("PCA input", ["Levels", "Changes"], key="pca_mode", persist_state="session")
        if start and cutoff and start > cutoff:
            raise ValueError("Start date must be on or before End date (as of).")
        asof = pd.Timestamp(cutoff) if cutoff else None
        result = quote_history(columns, meta.Unit, asof, "pca", start)
        if result is None:
            return None
        series, future, details, identity, digests = result
        common = data.common_quotes(series)
        if common.empty:
            raise ValueError("The selected series have no common dates in this period.")
        if asof is None:
            asof = common.index[-1]
            if any(f.publication is not None or series[k].index[-1] > asof for k, (f, _) in columns.items()):
                result = quote_history(columns, meta.Unit, asof, "pca_cutoff", start)
                if result is None:
                    return None
                series, future, details, identity, digests = result
                common = data.common_quotes(series)
                if common.empty:
                    raise ValueError("No common observations were published by the cutoff.")
        schedules = {k: s.attrs["source_frequency"] for k, s in series.items()}
        observed = set(schedules.values()) - {""}
        if len(observed) > 1:
            raise ValueError("Different source frequencies · " + ", ".join(f"{k} {v}" for k, v in schedules.items()))
        frequency = next(iter(observed), "")
        if frequency:
            state.pop("pca_frequency", None)
        else:
            frequency = st.selectbox("Source frequency", list(data.FREQUENCIES), index=None,
                                     key="pca_frequency", persist_state="session") or ""
        weekly = frequency == "Daily" and st.checkbox("Weekly sampling · last common observation by Friday",
                                                     value=True, key="pca_weekly", persist_state="session")
        if frequency in data.PERIOD:
            if any(not s.index.to_period(data.PERIOD[frequency]).is_unique for s in series.values()):
                raise ValueError(f"Multiple observations per period. Check the {frequency.lower()} source frequency.")
        levels = data.common_quotes(series, True) if weekly else common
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
        with summary:
            instrument_summary(meta, currency, unit)
        duplicates = levels.columns[levels.T.duplicated(keep=False)]
        if len(duplicates):
            raise ValueError("Duplicate series · " + ", ".join(duplicates))
        sampling = "Weekly from daily quotes" if weekly else frequency or "Frequency unknown"
        cutoff_note = f" · Decision cutoff {asof:%Y-%m-%d}" if asof != levels.index[-1] else ""
        st.caption(f"{pca_period(levels, mode)} · {sampling}{cutoff_note}")
        with st.expander("Source details"):
            st.caption(f"{len(common):,} exact common dates before sampling · "
                       f"{details.Excluded.sum():,} source quotes excluded before alignment")
            details["Unmatched"] = details.Quotes - len(common)
            st.dataframe(details, hide_index=True, alt="Excluded, unmatched and retained source observations")
            if base is not None:
                st.caption(f"Base quotes on {base:%Y-%m-%d} · scale applies after quote direction.")
            st.dataframe(meta.drop(columns=["Maturity", "Expiry", "Underlying", "Start", "End"], errors="ignore"),
                         alt="Original file and column identifiers with fixed quote conversions")
        if (levels.index[-1] - levels.index[0]).days < 365:
            st.caption("The selected period covers less than a year.")
        signature = (identity, market, mode, currency, start, cutoff, asof, frequency, weekly, base,
                     tuple(meta.itertuples(name=None)))
        equal = observation_clock(levels, frequency, signature)
        if mode == "Changes" and not (frequency and (equal or data.regular(levels.index, frequency))):
            raise ValueError("Changes require a frequency and regular intervals or equal observation time.")
        return dict(levels=levels, later=later, mode=mode, market=market,
                    ordered=market in ("Yield curve", "Swap forwards"), frequency=frequency,
                    unit=unit, currency=currency, meta=meta, asof=asof, base=base, equal_time=equal,
                    identity=signature, digests=digests)
    except (OSError, ValueError) as exc:
        st.warning(str(exc))


def drop_keys(*prefixes):
    for key in list(state):
        if key.startswith(prefixes):
            del state[key]


def clear_confirmation():
    state.pop("confirmed", None)
    state.pop("side", None)
    schedule = state.get("pca_schedule")
    if schedule and schedule[1] == "confirmed spread" and page != "sources":
        state.panel["equal_time"] = False
        state.pop("pca_schedule", None)
        state.pop("pca_equal_time", None)
    drop_keys("bond_cash", "bond_scale")
    reset_source()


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


def reset_source():
    clear_results()
    for key in ("inputs", "analysis_period", "dates", "bounds",
                "splits", "periods", "detector_error", "tests"):
        state.pop(key, None)


def select_period(full):
    first, last = full.index[0].date(), full.index[-1].date()
    ranges = {"Full selected period": (first, last)}
    if state.splits:
        for row in state.periods.itertuples():
            ranges[f"{row.Start} to {row.End}"] = (row.Start, row.End)
    options = [*ranges, "Custom dates"]
    default = len(ranges) - 1  # Latest confirmed period, or full history if none.
    if page == "spread":
        selected = st.selectbox("Analysis period", options, index=default,
                                key="analysis_period", persist_state="session")
    else:
        selected = state.get("analysis_period", options[default])
    if selected == "Custom dates":
        dates = state.get("dates", ())
        if page == "spread":
            dates = st.date_input(
                "Date range (inclusive)", [], min_value=first, max_value=last, format="YYYY-MM-DD",
                key="dates", persist_state="session", quick_select_options=False, width=320,
            )
        if len(dates) != 2:
            if page == "spread":
                st.info("Select both a start and an end date.")
            return None
    else:
        dates = ranges[selected]
    sample = data.date_span(full, *dates)
    if sample.empty:
        if page == "spread":
            st.info("No spread observations in this date range.")
        return None
    return sample


def selected_tests(sample, *, differences=False):
    # The cache belongs to one source identity. Different calendar inputs can retain identical rows.
    key = (state.bounds, differences)
    if key not in state.tests:
        state.tests[key] = diagnostics.stationarity(sample)
    return state.tests[key]


def clear_execution():
    state.pop("execution_result", None)


def change_direction():
    drop_keys("bond_cash")
    state.pop("carry", None)
    state.pop("passage_direction", None)
    clear_execution()


def clear_passage():
    drop_keys("bond_cash")
    state.pop("passage_result", None)
    clear_execution()


def clear_forecast():
    state.pop("forecast", None)
    state.pop("ou_draws", None)


def clear_derived():
    drop_keys("bond_cash")
    for key in ("fit", "simulation", "simulations", "parameter", "refit_seed",
                "forecast", "forward_count", "forward_seed", "ou_draws", "detail_horizon", "use_stationary",
                "passage_result", "passage_target", "passage_stop", "passage_view", "passage_count",
                "passage_seed", "passage_steps", "passage_grid", "passage_level", "passage_direction",
                "passage_probability", "passage_from", "passage_to", "carry", "cost", "size_cap",
                "drawdown_limit", "tolerance", "execution_result", "stop_type", "size_rule", "show_sharpe"):
        state.pop(key, None)


def clear_results():
    clear_derived()
    for key in ("selection", "active_model", "view"):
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
    if key == "maturities" and not state.get("panel", {}).get("ordered", True):
        return "Asset Selection"
    return PAGES[key][1]


def header():
    _, _, help_text = PAGES[page]
    panel = state.get("panel", {})
    if panel.get("mode") == "Changes":
        if page == "idea":
            help_text = ("Choose a shock one standard deviation above or below the factor’s sample mean. "
                         "All other factors are held fixed.")
        elif page == "maturities":
            help_text = ("Compare observed changes with changes reconstructed from the retained factors. "
                         "Choose the maturities that best express your view.")
    if panel.get("market") != "Yield curve":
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
    if page == "sources" or "panel" not in state:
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
        st.caption(f"{status} · {position_label(state.draft)} · {panel['unit']} · {panel['frequency']}")
    else:
        st.caption(f"{panel['market']} · {panel['mode']} · {panel['unit']} · "
                   f"{panel['frequency'] or 'Frequency unknown'} · {period(panel['levels'], 'level')}")


def locked(key, reason):
    if key == "sources":
        return None
    if "panel" not in state:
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
    if key == "spread" or key in RESEARCH:
        if "confirmed" not in state:
            return "Confirm a spread on Hedge Stability."
        if key in RESEARCH and reason:
            return "Spread · " + reason
        if key in FIT_PAGES:
            result = state.get("selection", {})
            if result.get("winner") is None and result.get("ou") is None:
                return "Fit a model on Specification & Estimation."
    return None


def sidebar(reason):
    with st.sidebar.container(gap=None):
        section = None
        for key, (group, *_) in PAGES.items():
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
        "have not been recalibrated for prewhitening or period selection. A dash indicates an unavailable result."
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


def plot_history(series, **options):
    figure = diagnostics.history(series, **options)
    key = "full_history" if "periods" in options else "changes" if "differences" in options else "levels"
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


def show_full(full, periods, sample):
    st.subheader("Full selected period", help=(
        "The model compares a lasting change in the spread with a temporary shock. Dashed lines mark estimated "
        "level changes. Horizontal lines show sample means. Each estimated period must cover at least 15% of "
        "the observations, rounded to the nearest observation, so recent or gradual changes may go undetected. "
        "The stationarity tests apply to the selected period. "
        "Choosing dates after inspecting this history makes subsequent tests exploratory. "
        "A pass permits model research. It cannot establish a stable future equilibrium or a profitable trade."
    ))
    plot_history(full, periods=periods, sample=sample)
    if state.splits is None:
        return
    if not state.splits:
        st.caption("No level break selected")
    else:
        n = len(state.splits)
        st.caption(f"{n} estimated level break{'s' if n != 1 else ''} · "
                   f"Sample means and standard deviations ({full.attrs['unit']})")
        columns = {name: st.column_config.NumberColumn(format="%.6g") for name in ("Mean", "Std. dev.")}
        st.dataframe(periods, hide_index=True, column_config=columns,
                     alt="Observed dates, sample means and standard deviations by estimated period")


def show_sample(sample, tests, evidence, reason):
    st.text(diagnostics.summary(sample))
    show_stationarity(tests, "Levels")
    if reason:
        st.warning(reason)
    else:
        st.text("Eligible for mean reversion analysis.")
    with st.expander("First differences"):
        changes = show_changes(sample)
        differences = selected_tests(changes, differences=True)
        show_stationarity(differences, "First differences")
        support, explanation = diagnostics.joint_stationarity(*differences)
        st.caption(explanation)
        st.subheader("Order of integration")
        st.text(diagnostics.integration_order(evidence, support))


def analysis_dates(sample):
    levels = state.panel["levels"]
    estimation = pca_period(levels, state.panel["mode"])
    if sample is not None and levels.index.equals(sample.index):
        st.caption(f"PCA estimation period and Spread analysis period · {estimation}")
    else:
        left, right = st.columns(2)
        left.markdown("**PCA estimation period**")
        left.caption(estimation)
        right.markdown("**Spread analysis period**")
        right.caption(period(sample) if sample is not None else "Select a date range.")
    if sample is not None and sample.index[-1] < levels.index[-1]:
        st.warning("Retrospective analysis using later weights. For an earlier decision, change End date (as of) "
                   "on Sources and confirm the recalculated position.")


def screen():
    confirmed = state.confirmed
    full = confirmed["series"]
    read_only = page in ("factors", "idea", "maturities")
    identity = (confirmed["identity"], breaks.SPECIFICATION, diagnostics.STATIONARITY_SPECIFICATION)
    if identity != state.get("inputs"):
        if read_only:
            return None, "Review the confirmed position on Spread."
        reset_source()
        state.inputs = identity
        state.tests = {}
        try:
            state.splits = breaks.level_breaks(full)
        except ValueError as exc:
            state.splits, state.detector_error = None, str(exc)
        state.periods = diagnostics.period_stats(full, state.splits) if state.splits is not None else None

    history = st.container() if page == "spread" else None
    sample = select_period(full)
    bounds = None if sample is None else full.index.slice_locs(sample.index[0], sample.index[-1])
    if read_only:
        # Check navigation against the current clock using only existing spread results.
        tests = state.tests.get((bounds, False), (None, None))
    else:
        if bounds != state.get("bounds"):
            if "bounds" in state:
                state.pop("side", None)
            state.bounds = bounds
            clear_results()
        tests = selected_tests(sample) if sample is not None else (None, None)
    evidence, reason = diagnostics.stationarity_gate(tests, state.splits, bounds)
    if state.splits is None:
        reason = state.detector_error
        if len(full) >= breaks.MIN_OBSERVATIONS:
            reason = "AR mBIC unavailable · " + reason
    elif sample is not None and not time_ready(sample):
        reason = "Check frequency and gaps on Sources or select a regular period on Spread."
    if reason and "selection" in state and not read_only:
        clear_results()
    if history is not None:
        with history:
            show_full(full, state.periods, sample)
        analysis_dates(sample)
        st.caption("The same estimated weights apply throughout the projected history. Choosing dates and "
                   "estimating weights affects test inference. Eligibility establishes neither cointegration "
                   "nor future profitability.")
        if confirmed["external"]:
            st.caption("Ordinary ADF reference distributions on estimated residuals do not give a formal "
                       "Engle–Granger test.")
        if sample is not None:
            show_sample(sample, tests, evidence, reason)
        elif state.splits is None:
            st.warning(reason)
    return sample, reason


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


def dated_chart(values, label, key=None, *, right=None, height=310, limits=None, selected=None):
    """Leave a break in the displayed line wherever observation periods are missing."""
    dates = values.index
    frequency = state.panel["frequency"]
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
    config = {c: st.column_config.NumberColumn(format="%+.2f") for c in main}
    st.dataframe(main, placeholder="—", column_config=config, alt="Signed correlations with factors")
    st.caption(f"{chart_period(scores)} · Exact matches by variable. Dashes mean too little overlap or variation.")
    for name, last in table["Last match"].items():
        if pd.notna(last) and last < scores.index[-1]:
            st.warning(f"Stale comparison · {name} last matched on {last:%Y-%m-%d}.")
    with st.expander("Matching dates, counts and further factors"):
        details = table.drop(columns=factors[:3]).rename(columns=factor_name)
        st.dataframe(details, placeholder="—", alt="Exact matched dates, sample sizes and remaining correlations")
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
        leg_input(panel, view)

    with st.expander("Observed and reconstructed quotes", key="pc_curves", on_change="rerun") as curves:
        if curves.open:
            values = pd.DataFrame({"Observed": x.loc[date], "Reconstructed": fitted.loc[date]})
            label = "Yield" if panel["market"] == "Yield curve" else "Quote"
            if b["changes"]:
                label += " change"
            quote_unit = unit if b["changes"] else panel["unit"]
            profile_chart(panel, values, f"{label} ({quote_unit})", "pc_curve", bars=False)
            basis = "the retained factors" if k else "the sample mean"
            st.caption(f"{interval} · Reconstruction uses {basis}. Residuals are observed minus reconstructed values.")
    with st.expander("Individual residual history", key="pc_history", on_change="rerun") as history:
        if history.open:
            residual_history(residual, date, unit, tolerance)


def describe_position(series, panel):
    series.attrs.update(unit=panel["unit"], frequency=panel["frequency"], declared_frequency=True, source="PCA")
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
        side = direction_input()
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


def exposure_row(pc, name, unit, changes, comparisons, first=False):
    series = [fits[pc]["y"] for _, _, fits in comparisons.values() if "slope" in fits[pc]]
    if not series:
        return
    low, high = min(y.min() for y in series), max(y.max() for y in series)
    pad = (high - low) * .06
    x = f"{factor_name(pc)}{' change' if changes else ''}"
    y = f"{name}{' change' if changes else ''}"
    grid = st.grid(len(comparisons), min_column_width=315)
    for symbol, (label, table, fits) in comparisons.items():
        with grid.cell():
            if first:
                help_text = None
                if label == "DV01-neutral" and name == "Butterfly":
                    help_text = ("The DV01-neutral butterfly distributes the offsetting yield exposure equally across "
                                 "the two wings. A parallel shift in yields leaves its value unchanged to first order.")
                st.markdown(f"**{label}**", help=help_text)
            if "slope" not in fits[pc]:
                st.caption(table.at[pc, "Reason"])
                continue
            fit = fits[pc]
            figure = diagnostics.scatter(fit["x"], fit["y"], f"{x} ({unit})", f"{y} ({unit})",
                                         fit, (low - pad, high + pad))
            points = figure["series"][0]
            points.update(color=diagnostics.PALETTE[0 if symbol == "P" else 1], symbolSize=7)
            points.pop("markPoint")
            title, equation = f"{y} vs {x}", exposure_equation(fit)
            figure["title"] = dict(text=title, subtext=equation, left="center", itemGap=5,
                                   textStyle=dict(fontSize=13), subtextStyle=dict(fontSize=12, color=diagnostics.INK))
            figure["grid"]["top"] = 56
            pca_chart(figure, f"{label} · {title} · {equation}", 268, key=f"pc_exposure_{symbol}_{pc}")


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


def show_exposure(panel, b, draft):
    unit, factors = panel["unit"], b["factors"]
    view, local, benchmark = draft["view"], draft["local"], draft["benchmark"]
    name = "Portfolio" if view == EXISTING else trade_shape(panel, len(draft["legs"]))
    if draft["external"]:
        name = "Internal basket"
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
    shown = factors[:3]
    if view in factors[3:]:
        shown.append(view)
    change_unit = diagnostics.change_unit(draft["position"]) if b["changes"] else unit
    for pc in shown:
        exposure_row(pc, name, change_unit, b["changes"], comparisons, first=pc == shown[0])
    extra = [pc for pc in factors[3:] if pc != view]
    if extra:
        if state.get("pc_scatter") == view:
            del state.pc_scatter
        pc = st.selectbox("Further factor", extra, index=None, key="pc_scatter", format_func=factor_name,
                          persist_state="session", width=250)
        if pc:
            exposure_row(pc, name, change_unit, b["changes"], comparisons)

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


def stability_row(b, series, symbol, pc, table, fits, months, title):
    name = "Spread" if symbol == "P" else "Residual"
    unit = series.attrs["unit"]
    x, y = f"{factor_name(pc)} ({unit})", f"{name} ({unit})"
    if b["changes"]:
        x = f"{factor_name(pc)} change ({diagnostics.change_unit(series)})"
        y = diagnostics.change_label(series, name.lower())

    windows = {"Full sample": (table, fits[pc])}
    dates = []
    if months:
        recent, pairs = matched_fits(b, series, months)
        if recent.at[pc, "N"] == table.at[pc, "N"]:
            st.info("The selected window covers all matched observations.")
        else:
            dates = pairs[pc]["x"].index
            windows[title] = recent, pairs[pc]

    grid = st.grid(len(windows), min_column_width=315)
    for label, (rows, fit) in windows.items():
        with grid.cell():
            st.markdown(f"**{label}**")
            index = fit["x"].index
            reason = rows.at[pc, "Reason"]
            if len(index):
                count = "observation" if len(index) == 1 else "observations"
                st.caption(f"{short_dates(index[0], index[-1])} · {len(index):,} {count}")
                figure = diagnostics.scatter(fit["x"], fit["y"], x, y, None if reason else fit, recent=dates)
                key = "full" if label == "Full sample" else "recent"
                pca_chart(figure, f"{label} · {y} against {x} with the latest observation outlined",
                          height=255, key=f"pc_stability_{symbol}_{key}")
            if reason:
                st.caption(reason)

    columns = ["Correlation", "Slope", "R²"]
    stats = pd.DataFrame({label: rows.loc[pc, columns] for label, (rows, _) in windows.items()}).T.astype(float)
    help_text = {"Correlation": f"Signed Pearson correlation with {factor_name(pc)}.",
                 "Slope": f"Estimated {name.lower()} sensitivity to a one-unit increase in {factor_name(pc)}.",
                 "R²": "Variation explained by this regression. Recent values across factors need not add to 100%."}
    style = stats.rename_axis("Period").reset_index().style.format(
        {"Correlation": signed_stat, "Slope": signed_stat, "R²": exposure_percent}, na_rep="—")
    st.dataframe(style, hide_index=True, row_height=28, placeholder="—",
                 column_config={k: st.column_config.NumberColumn(help=v) for k, v in help_text.items()},
                 alt=f"{name} regression on {factor_name(pc)} by period")
    with st.expander("All factors"):
        correlations = pd.DataFrame({label: rows["Correlation"] for label, (rows, _) in windows.items()})
        correlations = correlations.loc[b["factors"]].rename(index=factor_name).rename_axis("Factor")
        st.dataframe(correlations.style.format(signed_stat, na_rep="—"), row_height=28,
                     placeholder="—", alt=f"{name} correlations with each original factor")


def hedge_details(panel, b, draft):
    if not b["factors"]:
        st.info("Individual factor comparisons require an identifiable factor.")
        return
    with st.container(horizontal=True):
        pc = st.selectbox("Factor to check", b["factors"], format_func=factor_name,
                          key="pc_stability_factor", persist_state="session", width=250)
        window = st.container()
    view = st.segmented_control("View", ["Spread correlations", "Eigenvectors over time"],
                                default="Spread correlations", required=True, key="pc_stability_view",
                                label_visibility="collapsed")
    if view == "Eigenvectors over time":
        block_comparison(panel, b, draft, pc)
        return
    with window:
        months = correlation_window(b["scores"].index)
    title = "Last month" if months == 1 else f"Last {months} months"
    legend = f'<span style="color:{diagnostics.ACCENT}">◆</span> {title} &nbsp; ' if months else ""
    st.caption(legend + "◯ Latest matched observation", unsafe_allow_html=True)
    if draft["external"]:
        st.markdown("**Internal basket P**")
    stability_row(b, draft["position"], "P", pc, draft["risk"], draft["fits"], months, title)
    if draft["external"]:
        st.markdown("**Final residual e**")
        table, fits = matched_fits(b, draft["series"])
        stability_row(b, draft["series"], "e", pc, table, fits, months, title)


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
    hue = 210 if r > 0 else 0
    return f"background-color: hsl({hue}, 75%, {100 - 14 * abs(r):.1f}%); color: {diagnostics.INK}"


def correlation_matrix(matrix, alt):
    st.dataframe(matrix.style.apply(lambda col: col.map(correlation_color)), row_height=28, placeholder="—",
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in matrix}, alt=alt)


def show_individual(panel):
    levels = panel["levels"]
    if panel["market"] == "Yield curve":
        st.subheader("Observed yield curve")
        date = sampled_date("Curve date", levels.index[::-1], "pc_curve_date")
        years = panel["meta"].Maturity
        yields = levels.loc[date, years.index] / 100
        curve = diagnostics.observed_curve(years, yields, years.map(tenor))
        pca_chart(curve, f"Observed yields in percent on {date:%Y-%m-%d}", 245, key="pc_observed_curve")
    name = st.selectbox("Series", list(levels), key="pc_individual", persist_state="session")
    show_history(describe_position(levels[name].copy(), panel))
    with st.expander("Correlation matrix", key="pc_correlations", on_change="rerun") as correlations:
        if correlations.open:
            correlation_matrix(state.basis["x"].corr(method="pearson"), "Pearson correlations between PCA input series")
    compare_series(panel)


MEAN_LABELS = {"linear": "Linear mean", "cubic": "Cubic with linear tails", "threshold": "Threshold",
               "smooth": "Smooth transition"}
VARIANCE_LABELS = {"constant": "Constant variance", "quadratic": "Quadratic variance",
                   "garch": "GARCH(1,1)", "combined": "GARCH(1,1) with level effect"}


def innovations(student):
    return "Student-t" if student else "Gaussian"


def model_name(fit):
    return f"{MEAN_LABELS[fit['mean']]} · {VARIANCE_LABELS[fit['variance']]} · {innovations(fit['student'])}"


def show_discrete(fit):
    mean, p = fit["mean"], fit["params"]
    st.subheader(model_name(fit))
    r = "r_0"
    if mean != "linear":
        w = {"cubic": r"\min(u^2/9,1)", "threshold": r"\mathbf{1}_{u\geq 0}",
             "smooth": r"(1-e^{-0.65u^2})"}[mean]
        r = rf"\big[r_0+(r_1-r_0){w}\big]"
    h = r"\omega"
    if "alpha" in p:
        h += r"+\alpha\varepsilon_{t-1}^2+\beta h_{t-1}"
    if "q" in p:
        h += r"+q d^2"
    st.latex(rf"x_t=m+{r}d+\varepsilon_t,\quad \varepsilon_t=\sqrt{{h_t}}\,z_t,\quad h_t={h}")
    note = "Discrete time · d is the previous level minus m. Innovations z have mean zero and variance one."
    if mean != "linear":
        note += f" u = d/s, where s is the starting-level standard deviation ({fit['scale']:.6g})."
    st.caption(note)


def show_parameters(series, fit, summary=None):
    unit, change = series.attrs["unit"], diagnostics.change_unit(series)
    periods = data.FREQUENCIES[series.attrs["frequency"]]
    if "params" not in fit:
        labels = {
            "mu": ("Long-run mean", "μ", unit),
            "k": ("Speed of mean reversion", "κ", "per year"),
            "sigma": ("Instantaneous volatility", "σ", f"{change} per √year"),
            "half_life": ("Half-life", "H", observation_unit(series)),
            "half_life_years": ("Half-life", "H", "years"),
        }
        estimates = models.annualize(fit, periods)
    else:
        mean = fit["mean"]
        slopes = {"linear": ("Persistence", ""), "threshold": ("Persistence below m", "Persistence above m"),
                  "cubic": ("Central persistence", "Tail persistence"),
                  "smooth": ("Central persistence", "Limiting persistence")}[mean]
        labels = {
            "m": (diagnostics.reference_label(fit), "m", unit),
            "r0": (slopes[0], "r₀", "per step"),
            "r1": (slopes[1], "r₁", "per step"),
            "omega": ("Variance intercept", "ω", f"({change})²"),
            "alpha": ("Past shock", "α", "dimensionless"),
            "beta": ("Past variance", "β", "dimensionless"),
            "q": ("Level effect", "q", "dimensionless"),
            "nu": ("Degrees of freedom", "ν", "dimensionless"),
            "half_life": ("Half-life", "H", "observations"),
        }
        estimates = {key: fit["params"][key] for key in labels if key in fit["params"]}
        if mean == "linear":
            estimates["half_life"] = fit["half_life"]
    values = pd.DataFrame([(*labels[key], estimate) for key, estimate in estimates.items()],
                          index=list(estimates), columns=["Parameter", "Symbol", "Unit", "Estimate"])
    if summary is not None:
        stats = summary if "params" in fit else models.annualize(summary, periods)
        values[["Bootstrap SE", "2.5% quantile", "97.5% quantile"]] = pd.DataFrame(stats).T
    numbers = {col: st.column_config.NumberColumn(format="%.6g") for col in values.columns[3:]}
    st.dataframe(values, hide_index=True, column_config=numbers, alt="Parameter estimates and reporting units")
    return values


def show_estimate(series):
    if not series.attrs["frequency"]:
        st.info("Choose Data frequency on Sources before fitting a model.")
    if st.button("Fit model", key="estimate", type="primary", disabled=not series.attrs["frequency"]):
        clear_results()
        try:
            with st.spinner("Fitting conditional models and testing linearity…"):
                state.selection = models.select_model(series)
        except ValueError as exc:
            st.warning(str(exc))
            return None, None
    if "selection" not in state:
        st.caption("Estimation starts with the exact Ornstein–Uhlenbeck (OU) benchmark.")
        return None, None

    result = state.selection
    fit = result["winner"]
    if result["warning"]:
        st.warning(result["warning"])
    if fit is None:
        return None, None
    if not models.is_ou(fit):
        show_discrete(fit)
        show_parameters(series, fit)
        return fit, None

    st.subheader("Ornstein–Uhlenbeck")
    st.latex(r"dS_t=\kappa(\mu-S_t)\,dt+\sigma\,dW_t")
    st.caption("Exact conditional maximum likelihood")
    values = show_parameters(series, result["ou"])
    note = "Half-life is the time for the expected level to move halfway toward the long-run mean."
    if observation_unit(series) == "trading days":
        note += f" The book uses calendar days. Here a year is {data.FREQUENCIES['Daily']} trading days."
    st.caption(note)
    view = st.segmented_control("Chart view", VIEWS, default=VIEWS[0], required=True, key="view",
                                label_visibility="collapsed", persist_state="session")
    return result["ou"], values.Estimate if view == VIEWS[1] else None


def show_selection(series, result):
    with st.expander("Model selection details"):
        test = result["test"]
        if test["pvalue"] is None:
            st.text("Linearity test unavailable. " + test["reason"])
        else:
            decision = "Rejected" if test["reject"] else "Not rejected"
            st.text(f"Linear one-step conditional mean · {decision} at 5% · p = {test['pvalue']:.6g}")
        statistic = "—" if test["statistic"] is None else f"{test['statistic']:.6g}"
        st.caption(f"Spline score {statistic} · {test['valid']} valid draws of 999 · Seed {test['seed']}. "
                   "The recursive wild bootstrap preserves residual magnitudes and approximates variance feedback. "
                   "High persistence, serial correlation, level effects and short samples can distort this test.")
        st.caption("Conditional likelihood uses every adjacent pair. The initial variance and squared shock are "
                   "fixed at the OU one-step innovation variance. Student-t innovations have unit variance. "
                   "A Gaussian limit uses the simpler Gaussian fit as degrees of freedom approach infinity.")
        table = pd.DataFrame([
            (r["stage"], MEAN_LABELS[r["mean"]], VARIANCE_LABELS[r["variance"]], innovations(r["student"]),
             r["k"], r["ll"], r["bic"], r["delta"], r["status"]) for r in result["rows"]
        ], columns=["Stage", "Mean", "Variance", "Innovations", "k", "Log likelihood", "BIC", "Δ BIC", "Fit status"])
        numbers = {col: st.column_config.NumberColumn(format="%.4f") for col in table.columns[5:8]}
        st.dataframe(table, hide_index=True, placeholder="—", column_config=numbers,
                     alt="Conditional likelihood, parameter count and BIC for each attempted fit")
        st.caption("Δ BIC is the gap from the lowest BIC among the fits examined on this sample. "
                   "The staged search can miss the overall minimum. Predictive performance has not been tested.")
        if result["winner"] is not None:
            fit = result["winner"]
            st.echarts_chart(diagnostics.distance_chart(series, fit), height=310, theme=None,
                             alt="Next change versus distance to the reference, with fitted expected change")
            if fit["mean"] == "linear":
                st.caption(f"The slope is 1 − r = {1 - fit['params']['r0']:.6g} per observation.")
            elif fit["mean"] == "threshold":
                st.caption("The zero-drift level need not equal the stationary mean.")


def require_fit():
    result = state.selection
    winner = result["winner"]
    if result["warning"]:
        st.warning("Specification & Estimation · " + result["warning"])
    benchmark = winner is None
    discrete = winner is not None and not models.is_ou(winner)
    if discrete:
        model = st.selectbox("Active model", ["Selected model", "OU benchmark"],
                             index=None if result["provisional"] else 0,
                             placeholder="Choose a model for exploration", key="active_model",
                             width=320, persist_state="session", on_change=clear_derived)
        if model is None:
            st.info("Explicitly choose a model to continue with exploratory calculations.")
            st.stop()
        benchmark = model == "OU benchmark"
    elif "fit" not in state and (benchmark or result["provisional"]):
        if result["ou"] is None:
            st.stop()
        if not st.button("Use OU benchmark" if benchmark else "Use provisional OU for exploration",
                         key="use_ou" if benchmark else "explore"):
            st.stop()
    state.fit = winner if discrete and not benchmark else result["ou"]
    if benchmark:
        st.subheader("OU benchmark")
    else:
        st.caption(model_name(state.fit) if "params" in state.fit else "Ornstein–Uhlenbeck · Continuous time")


def position(series):
    fit, x = state.fit, series.iloc[-1]
    reference, label = models.reference(fit), diagnostics.reference_label(fit)
    mean = state.get("forecast", {}).get("stationary", {}).get("mean")
    if fit.get("mean") == "threshold" and mean is not None and math.isfinite(mean):
        if page != "precision":
            st.checkbox(f"Use simulated stationary mean ({mean:.6g}) as reference", key="use_stationary",
                        persist_state="session", on_change=clear_passage)
        if state.get("use_stationary"):
            reference, label = mean, "Stationary mean"
    elif state.pop("use_stationary", False):
        clear_passage()

    clock = observation_unit(series)
    timing = f"Half-life {fit['half_life']:.5g} {clock}" if "half_life" in fit else f"Time in {clock}"
    unit = series.attrs["unit"]
    st.text(f"{series.index[-1]:%Y-%m-%d} · Current level {x:.7g} {unit} · {label} {reference:.7g} {unit} · {timing}")
    return reference, label, direction_input()


def direction_input():
    sides = {"Long spread": 1, "Short spread": -1}
    if page != "precision":
        placeholder = "Select direction" if page == "hedge" else "No position"
        st.selectbox("Direction", list(sides), index=None, placeholder=placeholder,
                     label_visibility="collapsed" if page == "hedge" else "visible",
                     key="side", width=265, persist_state="session", on_change=change_direction)
    return sides.get(state.get("side"))


def barrier_input(series, label, key):
    return st.number_input(f"{label} · {series.attrs['unit']}", value=None, format="%.12g",
                           key=key, persist_state="session", on_change=clear_passage)


def path_inputs(prefix, reset):
    settings: dict = dict(on_change=reset, persist_state="session")
    count = st.number_input("Paths", 2, value=10_000, key=f"{prefix}_count", **settings)
    seed = st.number_input("Seed", 0, value=42, key=f"{prefix}_seed", **settings)
    return count, seed


def horizon_input(series, label):
    return st.number_input(f"{label} ({observation_unit(series)})", 1, value=data.FREQUENCIES[series.attrs["frequency"]],
                           key="passage_steps", on_change=clear_passage, persist_state="session")


def trade_inputs(series):
    unit = diagnostics.change_unit(series)
    with st.container(horizontal=True):
        carry = st.number_input(f"Annual net carry ({unit})", value=None, key="carry", format="%.6g",
                                disabled=not state.get("side"), on_change=clear_execution, persist_state="session")
        cost = st.number_input(f"One-way cost per unit ({unit})", min_value=0., value=None, key="cost",
                               format="%.6g", on_change=clear_execution, persist_state="session")
    st.caption("Signed carry includes rolldown and pull-to-par net of financing. Blank inputs are excluded. "
               "Portfolio Sharpe also requires exposures and covariances.")
    return carry, cost


def show_diagnostics(series):
    empirical = page == "diagnostics"
    if empirical:
        st.number_input("Number of buckets", 1, 1000, 10, key="buckets", width=200, persist_state="session")
    fit, annual = (None, None) if empirical else show_estimate(series)
    try:
        table = bucket_estimates(series, state.get("buckets", 10))
    except ValueError as exc:
        st.warning(str(exc))
        return
    plots = st.container()
    steps = False
    if empirical:
        with st.expander("Bucket estimates"):
            steps = st.checkbox("Show estimates as steps", key="steps", persist_state="session")
            st.caption(f"Levels in {series.attrs['unit']} · Changes in {diagnostics.change_unit(series)} · "
                       "Shared boundaries belong to the lower interval.")
            values = table.reset_index()[["lower", "upper", "level", "count", "drift", "diffusion"]]
            values.columns = ["Lower bound", "Upper bound", "Midpoint", "Observations", "Mean change", "Std. dev."]
            st.dataframe(values, hide_index=True, placeholder="—",
                         alt="Subsequent changes by starting interval, including empty buckets")
    for figure, caption in diagnostics.estimates(series, table, fit=fit, steps=steps, annual=annual):
        plots.echarts_chart(figure, height=335, theme=None, alt=figure["yAxis"]["name"] + " by starting level")
        plots.caption(caption)
    if not empirical and "selection" in state:
        show_selection(series, state.selection)


def bond_grid(key, identity, initial, **options):
    """Streamlit stores only cell edits. Restore the last table after navigation."""
    editor = f"{key}_edit_{hash(identity)}"
    previous, base, edited = state.get(key, (None, None, None))
    if previous != identity:
        base = initial
    elif editor not in state:
        base = edited
    edited = st.data_editor(base, key=editor, hide_index=True, **options)
    state[key] = identity, base, edited
    return edited


def carry_horizon(series, paths, maturity):
    start, frequency = series.index[-1], series.attrs["frequency"]
    if not frequency:
        st.info("Specify the observation frequency on Sources to date the carry horizon.")
        return
    unit = observation_unit(series)
    choices = {}
    if paths:
        grid = "bridge" not in paths or state.get("passage_grid", False)
        stats, mean, slow = pca.carry_horizons(paths, grid)
        method = "Observation dates" if grid else "Approximate continuous monitoring"
        st.caption(f"{method} · Reference {paths['reference']:.7g} bp · H = {state.passage_steps} {unit} · "
                   f"{len(stats['times']):,} paths · Seed {state.passage_seed}")
        if mean is None:
            st.caption(f"Restricted mean {stats['mean']:.5g} {unit} · {1-stats['fraction']:.2%} censored at H.")
        else:
            choices["Mean hitting time"] = mean
        if np.isfinite(slow):
            choices["90th percentile"] = slow
        else:
            st.caption("90th percentile · Beyond H")
    else:
        st.caption("For simulated horizons, confirm this spread and run First Passage Times through the quote date.")
    settings: dict = dict(on_change=drop_keys, args=("bond_cash",), persist_state="session")
    names = {f"{label} · {n:.5g} {unit}": n for label, n in choices.items()}
    choice = st.selectbox("Carry horizon", [*names, "Manual"], key="bond_horizon", **settings) if names else "Manual"
    value = names.get(choice)
    if value is None:
        value = st.number_input(f"Manual carry horizon ({unit})", 1, value=None, key="bond_steps", **settings)
        if value is None:
            return
    steps = math.ceil(value)
    if steps != value:
        st.caption(f"Rounded up to {steps} {unit} for carry quotes.")
    date = None
    if frequency == "Daily" and steps:
        date = st.date_input(f"Confirm date after {steps} {unit}", value=None, min_value=start.date(),
                             max_value=maturity.date(), key="bond_cash_date", persist_state="session")
    end = pca.carry_date(start, steps, frequency, date)
    st.text(f"{start:%Y-%m-%d} to {end:%Y-%m-%d} · {steps} {unit} · {(end-start).days} calendar days")
    return end, steps


def show_bond_carry(series, positions, side, scale, confirmed):
    st.markdown("**Horizon carry**")
    paths = state.get("passage_result") if confirmed else None
    if paths and paths["entry_date"] != series.index[-1]:
        paths = None
    horizon = carry_horizon(series, paths, positions["Maturity"].max())
    if not horizon:
        return
    end, steps = horizon
    currency = positions["Currency"].iloc[0]
    quotes = None
    if steps and end < positions["Maturity"].min():
        st.caption(f"{currency} per Face · Entry and unchanged-curve Roll are dirty prices. Flows include coupons "
                   "and other interim receipts. Enter signed net Funding for the entire traded amount, including "
                   "borrow costs. Receipts are positive. Exclude convergence and count each cash flow once.")
        keys = ["ID", "Traded", "Face", "Quote", "Currency"]
        cash = positions[keys].assign(Horizon=end, Entry=np.nan, Roll=np.nan, Flows=np.nan, Funding=np.nan)
        identity = (tuple(cash[keys].itertuples(name=None)), end, side, scale, paths and paths["reference"],
                    state.get("passage_grid"), state.get("passage_steps"), state.get("passage_seed"))
        quotes = bond_grid("bond_cash", identity, cash, disabled=keys + ["Horizon"],
                           column_order=["ID", "Traded", "Face", "Entry", "Roll", "Flows", "Funding"],
                           alt="Dirty prices, interim receipts and signed funding for the displayed dates")
    income = pca.bond_carry(positions, end, quotes)
    st.dataframe(positions[["ID"]].assign(Carry=income), hide_index=True, alt=f"Signed carry in {currency} by issue")
    st.text(f"Total horizon carry {income.sum():+,.2f} {currency}")
    if not confirmed or "fit" not in state or state.bounds[1] != len(series):
        return
    sample = series.iloc[slice(*state.bounds)]
    fit = state.fit
    if not steps:
        change = 0.
    elif "params" in fit and fit["mean"] != "linear" and steps > 1:
        if "forecast" not in state or steps > len(state.forecast["path"][0]):
            st.caption("Simulate forecasts through this horizon on Conditional Distributions for nonlinear convergence.")
            return
        change = state.forecast["path"][0][steps-1] - sample.iloc[-1]
    else:
        change = models.forecast_moments(sample, fit, steps)[0][-1] - sample.iloc[-1]
    cost = state.get("cost")
    costs = f"Round-trip cost {2*cost*scale:,.2f}" if cost is not None else "Enter a one-way cost on Conditional Distributions"
    st.caption(f"Ideal spread at this horizon · {currency} · Expected gross convergence "
               f"{side*scale*change:+,.2f} · {costs}. "
               "Keep horizon carry separate from the annual carry assumption.")


def bond_section(series, weights, vectors, currency, *, confirmed=False):
    side = direction_input()
    if not currency:
        st.info("Supply one valuation currency on Sources.")
        return
    weights = weights[weights.ne(0)]
    legs, start = weights.index, series.index[-1]
    st.caption(f"Select one {currency} issue per curve point as of {start:%Y-%m-%d}. Use YYYY-MM-DD. "
               "Spread = observed yield less fitted issue yield in bp, independent of PCA residuals. "
               "For fixed coupons, positive means relatively cheap and negative means rich.")
    blank = pd.DataFrame(dict(Curve=legs, ID="", Quote="", Currency="", Maturity="", Spread=np.nan, Use=False))
    reset: dict = dict(on_change=drop_keys, args=("bond_cash",))
    quotes = bond_grid("bond_issues", (tuple(legs), start, currency), blank, num_rows="dynamic",
                       column_config={"Curve": st.column_config.SelectboxColumn(options=list(legs)),
                                      "Spread": st.column_config.NumberColumn("Issue spread (bp)")},
                       alt="Dated bond candidates with observed minus fitted yield", **reset)
    if quotes.empty or quotes.equals(blank):
        return
    try:
        issues = pca.bond_issues(quotes, legs, start, currency)
        st.caption(f"BPV = {currency} loss per 1 bp yield rise per stated Face at entry. Lot is optional. "
                   "The mapped constant-maturity loadings approximate actual issue sensitivities.")
        blank = issues[["ID"]].assign(Face=np.nan, BPV=np.nan, Lot=np.nan)
        terms = bond_grid("bond_terms", tuple(issues.itertuples(name=None)), blank, disabled=["ID"],
                          alt="BPV face units, BPV and optional lot increments", **reset)
        if not terms["ID"].equals(issues["ID"]):
            raise ValueError("Match each BPV to its selected issue.")
        bases = {"Money per synthetic bp": None, **{f"Absolute face of {row.ID}": leg
                                                    for leg, row in issues.iterrows()}}
        with st.container(horizontal=True):
            basis = st.selectbox("Sizing basis", list(bases), key="bond_scale_basis",
                                 persist_state="session", **reset)
            amount = st.number_input(f"{basis} ({currency})", value=None, format="%.8g",
                                     key=f"bond_scale_{basis}", persist_state="session", **reset)
        if side is None or amount is None:
            st.caption("Choose a spread direction and positive size for signed amounts.")
            return
        anchor = bases[basis]
        terms = issues.join(terms[["Face", "BPV", "Lot"]])
        scale, bonds = pca.bond_size(weights, terms, side, amount, anchor)
        leg = anchor if anchor is not None else legs[0]
        ratio = bonds["Ideal"] / abs(bonds.loc[leg, "Ideal"])
        st.caption(f"B = {scale:,.8g} {currency} per synthetic bp · Positive face means buy. "
                   f"Ratios use the absolute ideal face of {issues.loc[leg, 'ID']}.")
        st.dataframe(bonds[["ID", "Ideal", "Traded", "Exposure"]].assign(Ratio=ratio),
                     column_config={"Exposure": "Yield weight"},
                     alt="Signed theoretical and traded face amounts, yield exposures and theoretical ratios")
        if bonds["Lot"].notna().any():
            loadings = vectors.loc[legs].T
            ideal, actual = loadings @ (side * weights), loadings @ bonds["Exposure"]
            st.dataframe(pd.DataFrame(dict(Ideal=ideal, Traded=actual, Difference=actual-ideal)),
                         alt="Factor exposures before and after rounding to the nearest lot")
            if (np.sign(bonds["Ideal"]) != np.sign(bonds["Traded"])).any():
                st.warning("Rounding removed a leg or changed its sign.")
            st.caption("Rounding can leave residual factor risk. Forecasts describe the ideal spread.")
        show_bond_carry(series, bonds, side, scale, confirmed)
    except (ValueError, OverflowError) as exc:
        st.info(str(exc))


def show_precision(series):
    discrete = "params" in state.fit
    position(series)
    st.caption("Precision is conditional on the fitted family and successful refits of histories of this length.")
    details = st.expander("Simulation settings and refit status")
    with details, st.container(horizontal=True):
        settings: dict = dict(on_change=state.pop, args=("simulation", None), persist_state="session")
        count = st.number_input("Number of simulations", 1, value=500 if discrete else 10_000,
                                key="simulations", **settings)
        seed = st.number_input("Seed", 0, value=42, key="refit_seed", **settings)
    if discrete:
        st.caption("Each history requires a numerical refit. Long samples can take several minutes.")
    if st.button("Run Monte Carlo", key="run", type="primary"):
        state.pop("simulation", None)
        progress = st.progress(0., text="Simulating and refitting histories…")
        try:
            state.simulation = models.precision(series, state.fit, count, seed, initial=state.selection["ou"]["v"],
                                                progress=progress.progress)
        except (ValueError, ArithmeticError) as exc:
            st.warning(str(exc))
        finally:
            progress.empty()
    if "simulation" not in state:
        return
    result = state.simulation
    valid = len(result["refits"])
    st.text(f"{valid:,} valid refits · {result['attempted']:,} attempted · Seed {result['seed']}")
    details.caption(" · ".join(f"{key} {n:,}" for key, n in result["status"].items()))
    if valid < count or result["status"]["Gaussian limit"]:
        st.warning("Summaries use only valid parameter estimates and may be biased. "
                   "A Gaussian limit has no finite estimate of ν.")
    if result["status"]["Boundary"]:
        st.warning("Some refits reached a parameter bound. Finite boundary estimates are included.")
    if result["summary"] is None:
        st.info("At least two valid refits are needed to summarize precision.")
        return
    st.caption("Quantiles describe refitted estimates. Their sample standard deviation is the bootstrap SE.")
    if min(result["counts"]) < 500:
        st.caption("Tail quantiles can be unstable with few refits.")
    keys = result["parameters"]
    values = show_parameters(series, state.fit, dict(zip(keys, result["summary"])))
    samples = dict(zip(keys, result["refits"].T))
    if not discrete:
        samples = models.annualize(samples, data.FREQUENCIES[series.attrs["frequency"]])
    labels = values.Parameter + " (" + values.Unit + ")"
    key = st.selectbox("Parameter", list(labels.index), format_func=labels.get,
                       key="parameter", persist_state="session", width=420)
    sample = samples[key][np.isfinite(samples[key])]
    st.caption(f"{len(sample):,} valid estimates for {labels[key]}.")
    if len(sample) >= 2:
        figure = diagnostics.histogram(sample, values.Estimate[key], labels[key])
        st.echarts_chart(figure, height=325, theme=None, alt=f"Refitted {labels[key]} with the observed estimate marked")


def horizons(frequency, discrete=False, horizon=None):
    """Report each time once, including the simulation endpoint when supplied."""
    year = data.FREQUENCIES[frequency]
    week = 5 if frequency == "Daily" else year / 52
    month = year / 12
    dates = {"1W": week, "2W": 2 * week, "1M": month, "2M": 2 * month,
             "3M": 3 * month, "6M": 6 * month, "9M": 9 * month, "1Y": year}
    if discrete:
        rounded = {round(j): name for name, j in dates.items() if j >= 1}
        dates = {name: n for n, name in rounded.items()}
    if horizon is not None:
        dates = {name: n for name, n in dates.items() if n <= horizon}
        if horizon not in dates.values():
            dates[f"{horizon // year}Y" if horizon % year == 0 else f"{horizon} obs."] = horizon
    return dates


def forecast_path(series, fit):
    frequency = series.attrs["frequency"]
    n = data.FREQUENCIES[frequency]
    if "params" in fit:
        mean, sd = state.forecast["path"]
    else:
        mean, variance = models.forecast_moments(series, fit, n)
        sd = np.sqrt(variance)
    level = np.r_[series.iloc[-1], mean]
    width = np.r_[0., 2 * sd]
    frame = pd.DataFrame({"Mean": level, "−2 SD": level-width, "+2 SD": level + width})
    panel = state.panel
    st.subheader("Conditional path")
    if series.index[-1] == panel["levels"].index[-1] and not panel["later"].empty:
        try:
            observed = pca.observed_path(panel, state.basis, state.confirmed, n)
        except ValueError as exc:
            st.caption(f"Observed path unavailable · {exc}")
            observed = pd.Series(dtype=float)
        if not observed.empty and st.checkbox("Overlay later observations", key="pc_overlay", persist_state="session"):
            frame["Observed"] = observed
            frame.loc[0, "Observed"] = level[0]
            st.caption("Entry weights and model frozen. Gaps mark periods without matched quotes. "
                       "Daily steps use weekdays unless weekend observations are present.")
    figure = diagnostics.conditional_path(series, frame, observation_unit(series))
    st.echarts_chart(figure, height=355, theme=None, key="conditional_path",
                     alt="Observed history, entry, conditional mean and two standard deviation bands")
    st.caption(f"{period(series)} · {frequency} · Entry is step zero. Bands show conditional dispersion.")


def show_distributions(series):
    frequency, unit = series.attrs["frequency"], series.attrs["unit"]
    fit, x = state.fit, series.iloc[-1]
    discrete = "params" in fit
    dates = horizons(frequency, discrete)
    steps = list(dates.values())
    overview = st.container()
    if frequency == "Daily":
        st.caption("5 trading observations per week, 21 per month and 252 per year.")
    elif discrete:
        st.caption("Whole observations · " + " · ".join(f"{name} = {n}" for name, n in dates.items()))
    elif min(steps) < 1:
        st.caption("Horizons shorter than one observation interval rely on the assumed OU dynamics between observations.")
    run = discrete and st.button("Simulate forecasts", key="run_forecast", type="primary")
    output = st.container()
    details = st.expander("Simulation, density details and trade assumptions")
    with details, st.container(horizontal=True):
        count, seed = path_inputs("forward", clear_forecast)
    if run:
        clear_forecast()
        try:
            with st.spinner("Simulating all horizons and checking the stationary law…"):
                state.forecast = models.forecast(series, fit, steps, count, seed)
        except (ValueError, ArithmeticError) as exc:
            st.warning(str(exc))
    with overview:
        reference, _, side = position(series)
    with details:
        carry, cost = trade_inputs(series)
    if discrete:
        if "forecast" not in state:
            return
        forecast = state.forecast
        values = forecast["values"]
        curves = {name: curve for name, curve in zip(dates, forecast["curves"]) if curve is not None}
        stationary = forecast["stationary"]
        if len(curves) < len(dates):
            output.warning("Some density curves are unavailable due to sparse draws or insufficient dispersion.")
        if stationary.get("curve") is not None:
            curves["Stationary"] = stationary["curve"]
        else:
            output.caption("Stationary density unavailable. " + (stationary["reason"] or "Insufficient dispersion."))
        method = "Exact linear moments" if fit["mean"] == "linear" else "Simulated multi-step moments"
        if max(steps) > 1:
            output.caption(f"{method} · {count:,} paths for multi-step distributions.")
        if 1 in steps:
            output.caption("The one-step distribution is exact.")
        samples = forecast["samples"]
        with details:
            length = stationary["window"]
            st.caption("64 chains from two groups must agree across groups and two late windows after burn-in. "
                       "Mean, SD and 10th, 50th and 90th percentiles must agree within 0.2 pooled SD. "
                       "Linear means and SDs also face an exact check. The window limit is 32,768 steps."
                       + (f" Requested {length:,} steps." if length else ""))
            uncertainty = {"Horizon": list(dates), "MC SE of simulated mean": forecast["se"]}
            for name, event in (("Increase", samples > x), ("Decrease", samples < x)):
                low, high = models.binomial_interval(event.sum(axis=0), count)
                uncertainty[name + " · 95%"] = [f"{a:.2%} – {b:.2%}" for a, b in zip(low, high)]
            st.dataframe(pd.DataFrame(uncertainty), hide_index=True,
                         alt="Monte Carlo uncertainty for simulated means and event rates")
            st.caption("Wilson intervals describe simulated event rates. Simulation error is separate from "
                       "predictive spread volatility and parameter uncertainty.")
    else:
        try:
            values, variance = models.conditional_distributions(fit, x, steps)
        except ValueError as exc:
            st.warning(str(exc))
            return
        curves = {name: models.normal_grid(m, sd) for name, m, sd in zip(dates, values["mean"], values["sd"])}
        curves["Unconditional"] = models.normal_grid(reference, math.sqrt(variance))
        output.caption("Exact Gaussian transitions and stationary law.")
        if details.button("Draw terminal samples", key="draw_ou"):
            try:
                state.ou_draws = models.terminal_draws(values, count, seed)
            except ValueError as exc:
                output.warning(str(exc))
        samples = state.get("ou_draws")

    ratios = models.trade_ratios(values, steps, data.FREQUENCIES[frequency], side, carry, cost) if side else {}
    with output:
        forecast_path(series, fit)
        st.subheader("Unconditional and conditional densities")
        if curves:
            try:
                figure = diagnostics.densities(curves, x, unit)
                st.echarts_chart(figure, height=405, theme=None, key="densities",
                                 alt="Conditional densities by horizon, current level and available stationary law")
            except ValueError as exc:
                st.warning(str(exc))
        st.caption("Curves show a finite range. Terminal probabilities use the exact law or all simulated draws, "
                   "including the tails.")
        st.subheader("Conditional expectations")
        table = pd.DataFrame(values | ratios)
        labels = ["Expected level", "Expected change", "Std. dev.", "P(increase)", "P(decrease)",
                  "Sharpe ratio", "Annualized Sharpe ratio", "Adjusted Sharpe", "Adjusted annualized"]
        table.columns = labels[:len(table.columns)]
        table.insert(0, "Horizon", list(dates))
        change = diagnostics.change_unit(series)
        number = st.column_config.NumberColumn
        columns = {"Expected level": number(f"Expected level ({unit})", format="%.6g"),
                   "Expected change": number(f"Expected change ({change})", format="%+.6g"),
                   "Std. dev.": number(f"Std. dev. ({change})", format="%.6g")}
        for key in table.columns[4:]:
            columns[key] = number(format="percent" if key.startswith("P(") else "%.3f")
        st.dataframe(table, hide_index=True, column_config=columns, placeholder="—",
                     alt="Conditional moments and terminal probabilities by horizon")
        if side:
            st.caption("Signed Sharpe excludes carry and costs unless adjusted. Annualization assumes repeatable "
                       "opportunities and square-root time scaling. A dash indicates undefined risk.")
    with details:
        if side is not None and st.checkbox("Show Sharpe curves", key="show_sharpe"):
            st.echarts_chart(diagnostics.sharpe_chart(steps, ratios, observation_unit(series)),
                             height=280, theme=None, alt="Holding-period and annualized Sharpe by observation count")
        if samples is not None:
            with st.container(horizontal=True):
                name = st.selectbox("Density detail", list(dates), key="detail_horizon", persist_state="session")
                width = st.selectbox("Bandwidth multiplier", [0.5, 1., 2.], index=1)
            i = list(dates).index(name)
            draws = samples[:, i]
            simulated = discrete and steps[i] > 1
            kde = curves.get(name) if simulated and width == 1 else models.kernel_density(draws, width)
            if kde is None:
                st.info("A smoothed density needs at least 20 draws and positive dispersion.")
            else:
                curve = None if simulated else curves[name]
                chart = diagnostics.terminal_chart(draws, curve, kde, unit)
                st.echarts_chart(chart, height=295, theme=None, alt="Normalized terminal histogram and densities")
                st.caption("The KDE smooths terminal draws for display. Bandwidth leaves the forecast unchanged.")


def passage_summary(results, names, horizon, clock, unit, method):
    cap = f"{horizon} {clock.removesuffix('s') if horizon == 1 else clock}"
    st.subheader(f"Summary statistics · {clock}", help=(
        "The central 70% prediction interval uses the 15th and 85th percentiles. "
        "Half-life describes an expected level. First passage times describe individual paths."
    ))
    st.caption(method)
    rows = []
    for barrier, r in results.items():
        low, median, high = (f"{t:.5g}" if math.isfinite(t) else f"> {cap}" for t in r["quantiles"])
        interval = f"Both > {cap}" if not math.isfinite(r["quantiles"][0]) else f"{low} to {high}"
        hit = r["fraction"]
        rows.append((names[barrier], barrier, r["mean"] if hit == 1 else None, r["mean"] if hit < 1 else None,
                     median, r["mode"], r["sd"], interval, hit))
    table = pd.DataFrame(rows, columns=["Level", "Value", "Mean hitting time", "Restricted mean through H",
                                        "Median", "Mode", "Std. dev.", "Central 70% interval", "Hit by H"])
    number = st.column_config.NumberColumn
    columns = {name: number(format="%.5g") for name in ("Mean hitting time", "Restricted mean through H",
                                                        "Mode", "Std. dev.")}
    columns["Value"] = number(f"Value ({unit})", format="%.7g")
    columns["Hit by H"] = number(f"Hit by {cap}", format="percent")
    st.dataframe(table, hide_index=True, column_config=columns, placeholder="—",
                 alt="First hit times and the fraction reaching each level by the simulation horizon")
    if any(r["fraction"] < 1 for r in results.values()):
        st.caption(f"Restricted means cap waiting times at {cap}. Where some paths remain unobserved, "
                   "the unrestricted mean, mode and standard deviation are unavailable.")


def interval(rate, count):
    low, high = models.binomial_interval(round(rate * count), count)
    return f"{low:.2%} to {high:.2%}"


def passage_details(series, paths, results, names, horizon, count, order, direction, method):
    st.subheader("First hits in a time interval")
    st.caption(method)
    with st.container(horizontal=True):
        a = st.number_input("After observation", 0, horizon - 1, 0, key="passage_from")
        b = st.number_input("Through observation", 1, horizon, horizon, key="passage_to")
    if a >= b:
        st.info("Choose an end after the start.")
    else:
        rows = []
        for barrier, r in results.items():
            rate = models.passage_interval(r["times"], a, b)
            rows.append((names[barrier], rate, interval(rate, count), interval(r["fraction"], count), r["se"]))
        table = pd.DataFrame(rows, columns=["Level", f"P({a} < τ ≤ {b})", "Interval hit · 95% CI", "Hit by H · 95% CI",
                                            "Mean · MC SE"])
        st.dataframe(table, hide_index=True, placeholder="—",
                     column_config={table.columns[1]: st.column_config.NumberColumn(format="percent")},
                     alt="First hits in the chosen interval and simulation uncertainty per level")
        st.caption("Wilson intervals measure simulation uncertainty at fixed levels. Standard errors apply "
                   "to the reported mean, restricted when censored. Parameters are fixed.")
    if order is not None:
        st.caption("Exit order at observation dates by H · 95% Wilson intervals · " + " · ".join(
            f"{name} {interval(rate, count)}" for name, rate in order.iloc[-1].items()))

    st.subheader("Level for a given hit probability")
    st.caption("Observation dates including entry, ignoring other barriers. This estimate never sets a trade level.")
    with st.container(horizontal=True):
        side = st.segmented_control("Level location", ["Upper", "Lower"], key="passage_direction",
                                    default={1: "Lower", -1: "Upper"}.get(direction))
        p = st.number_input("Desired hit probability", min_value=0., max_value=1., value=.1,
                            step=.01, format="%.4f", key="passage_probability")
    if side is None or not 0 < p < 1:
        st.info("Select a location and a probability strictly between zero and one.")
        return
    level, rate = models.inverse_stop(paths, series.iloc[-1], p, side == "Upper")
    if level is None:
        st.info(f"The quantile is at entry. At most {rate:.2%} of paths move strictly to that side.")
    else:
        st.text(f"{side} level {level:.7g} {series.attrs['unit']} · Achieved hit probability {rate:.2%}")
        if not math.isclose(rate, p):
            st.caption("Finite samples and tied extremes can prevent an exact match. The rate includes ties.")


def show_event(label, rate, count):
    if rate is not None:
        st.caption(f"{label} {rate:.2%} · Wilson 95% interval {interval(rate, count)}")


def show_execution(series):
    fit, x = state.fit, series.iloc[-1]
    unit, clock = diagnostics.change_unit(series), observation_unit(series)
    _, _, side = position(series)
    settings: dict = dict(on_change=clear_execution, persist_state="session")
    with st.container(horizontal=True):
        target = barrier_input(series, "Target level (optional)", "passage_target")
        stop_type = st.selectbox("Stop type", execution.STOP_TYPES, index=None, key="stop_type", **settings)
        stop = barrier_input(series, "Fixed stop level", "passage_stop") if stop_type == "Fixed level" else None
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
        st.caption("Intervals measure simulation uncertainty under the fitted model. "
                   "Nonlinear multi-step bands use an independent pilot. Repeated comparisons are exploratory.")


def show_passage(series):
    unit, clock = series.attrs["unit"], observation_unit(series)
    frequency = series.attrs["frequency"]
    periods = data.FREQUENCIES[frequency]
    x, fit = series.iloc[-1], state.fit
    reference, label, side = position(series)
    with st.container(horizontal=True):
        target = barrier_input(series, "Level 1 (optional)", "passage_target")
        stop = barrier_input(series, "Level 2 (optional)", "passage_stop")
    st.caption(f"Halfway to the reference · {x + .5 * (reference - x):.7g} {unit}. "
               "Execution Strategies keeps the order of the two inputs.")
    run = st.button("Run Monte Carlo", key="run_passage", type="primary")
    profit = side and target is not None and side * (target - x) > 0
    loss = side and stop is not None and side * (stop - x) < 0
    levels = [(reference, label), (target, "Profit target" if profit else f"Level {target}"),
              (stop, "Stop loss" if loss else f"Level {stop}")]
    names = {b: " / ".join(name for value, name in levels if value == b) for b, _ in levels if b is not None}
    output = st.container()
    details = st.expander("Simulation settings and details")
    with details, st.container(horizontal=True):
        horizon = horizon_input(series, "Maximum horizon")
        count, seed = path_inputs("passage", clear_passage)
    reports = {"grid": horizons(frequency, True, horizon)}
    if "params" not in fit:
        reports["bridge"] = horizons(frequency, False, horizon)

    if run:
        state.pop("passage_result", None)
        drop_keys("bond_cash")
        with st.spinner("Simulating first passage times…"):
            try:
                paths = models.monitored_passages(series, fit, names, horizon, count, seed)
                for mode, dates in reports.items():
                    steps = list(dates.values())
                    times = paths["times"] if mode == "grid" else models.first_passage_times(
                        fit, x, names, horizon, periods, count, [seed, 7, 1], reports=steps)
                    paths[mode] = {b: models.passage_statistics(t, horizon, steps, discrete=mode == "grid")
                                   for b, t in times.items()}
                paths.update(reference=reference, entry_date=series.index[-1])
                state.passage_result = paths
            except ValueError as exc:
                st.warning(str(exc))
    if "passage_result" not in state:
        return

    paths = state.passage_result
    with output:
        grid = "bridge" not in reports or st.toggle("Monitor marginal hits at observation dates",
                                                   key="passage_grid", persist_state="session",
                                                   on_change=drop_keys, args=("bond_cash",))
        mode = "grid" if grid else "bridge"
        results, dates = paths[mode], reports[mode]
        method = "Monitored at observation dates" if grid else (
            "OU bridge approximation · Hits recorded at interval ends, "
            f"at most {models.passage_step(fit, periods):.5g} {clock} apart")
        st.caption(f"{method} · {count:,} paths · H = {horizon} {clock}")
        if frequency == "Weekly":
            st.caption(" · ".join(f"{key} = {n:.4g} weeks" for key, n in dates.items()))
        with st.container(horizontal=True):
            kind = "Probability mass" if grid else "Density"
            view = st.segmented_control("First passage distribution", [kind, "Cumulative probability"],
                                        default=kind, required=True, key="passage_view", persist_state="session")
            selected = st.selectbox("Show barrier", [*names, "All levels"], key="passage_level",
                                    format_func=lambda b: names.get(b, b), persist_state="session")
        curves = {names[b]: stats for b, stats in results.items() if selected in ("All levels", b)}
        figure = diagnostics.passage_chart(curves, horizon, clock, view == "Cumulative probability")
        if figure is not None:
            st.echarts_chart(figure, height=365, theme=None, key="passage_plot",
                             alt=f"{view} of first passage times in {clock} for the selected levels")
        if x in results:
            st.caption(f"{names[x]} is reached at entry. All its probability mass is at time zero.")
        if view == "Density":
            missing = [name for name, r in curves.items() if r["density"] is None and r["cdf"][1][0] == 0]
            if missing:
                st.caption(f"{', '.join(missing)} · Too few distinct hits for a smooth density.")
            if len(curves) > 1:
                st.caption("Select a single barrier to see its histogram.")
        if not any(r["fraction"] for r in curves.values()):
            st.caption("No simulated path reached the selected levels by H.")

        passage_summary(results, names, horizon, clock, unit, method)
        st.subheader("Hitting probabilities by horizon")
        st.caption(f"{method} · Each level is monitored separately, even after another level is reached.")
        probabilities = pd.DataFrame({names[b]: r["probabilities"] for b, r in results.items()})
        number = st.column_config.NumberColumn
        columns = {name: number(f"{name} ({b:.7g} {unit})", format="percent") for b, name in names.items()}
        probabilities.insert(0, "Horizon", list(dates))
        st.dataframe(probabilities, hide_index=True, column_config=columns, placeholder="—",
                     alt="Probability of reaching each level at least once by the stated horizon")
        order = None
        pair = (target, stop) if target is not None and stop is not None else tuple(names)
        if len(pair) == 2 and min(pair) < x < max(pair):
            st.subheader("Which level is reached first?")
            st.caption(f"Monitored at observation dates · Upper {max(pair):.7g} · Lower {min(pair):.7g}. "
                       "A hit at the horizon counts.")
            hits, observed = paths["times"], reports["grid"]
            first, second = pair if profit and loss else (max(pair), min(pair))
            labels = ["Target first", "Stop first"] if profit and loss else ["Upper first", "Lower first"]
            rates = models.exit_order(hits[first], hits[second], list(observed.values()))
            order = pd.DataFrame(rates, index=pd.Index(observed, name="Horizon"), columns=[*labels, "Neither"])
            st.dataframe(order, column_config={key: number(format="percent") for key in order.columns},
                         alt="First exit through either barrier or neither by the stated date")
        elif len(pair) == 2:
            st.info("Exit order requires levels on opposite sides of the current level.")
    with details:
        passage_details(series, paths, results, names, horizon, count, order, side, method)


def time_ready(values):
    panel = state.panel
    freq = panel["frequency"]
    return bool(freq) and (panel["equal_time"] or data.regular(values.index, freq))


def files_changed(digests):
    try:
        return any(data.sha256(data.read_local(name)).hexdigest() != digest for name, digest in digests.items())
    except (OSError, ValueError):
        return True


def load_pca():
    panel = pca_sources()
    old = state.get("panel")
    if panel is None or old is None or panel["identity"] != old["identity"]:
        reset_panel()
        if panel is None:
            return
        try:
            state.basis = pca.fit(panel["levels"], panel["mode"] == "Changes")
        except (ValueError, ArithmeticError) as exc:
            raise ValueError(f"{exc} Check the selected quotes, their units and the date range.") from exc
    elif panel["equal_time"] != old["equal_time"]:
        clear_results()
        state.pop("pc_summary", None)
    state.panel = panel


def refresh_inputs():
    # Changed files must be read by the page which owns the parsing choices.
    if page == "sources":
        return
    if "panel" in state and files_changed(state.panel["digests"]):
        state.page = "sources"
        st.rerun()
    hedge = state.get("draft", {}).get("hedge")
    if hedge and page != "hedge" and files_changed(hedge["digests"]):
        state.page = "hedge"
        st.rerun()


def show_research(sample):
    analysis_dates(sample)
    if observation_unit(sample) == "observations":
        st.caption("Weekend observations present · Annualization assumes 252 observations per year.")
    if page in FIT_PAGES:
        require_fit()
    if page == "precision":
        st.caption("Precision holds the position fixed. It excludes PCA and leg selection uncertainty.")
    views = {"diagnostics": show_diagnostics, "estimation": show_diagnostics, "precision": show_precision,
             "distributions": show_distributions, "passage": show_passage, "execution": show_execution}
    views[page](sample)


def render_page(sample):
    if page == "sources":
        load_pca()
        return
    panel = state.panel
    if page == "individual":
        show_individual(panel)
    elif page in RESEARCH:
        show_research(sample)
    elif page == "bonds":
        draft = state.draft
        bond_section(draft["position"], draft["weights"], state.basis["loadings"], panel["currency"],
                     confirmed="confirmed" in state)
    elif page != "spread":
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
    if page == "idea":
        view = complete_view()
        if view:
            forward("hedge" if view == EXISTING else "maturities")
    elif page in ("hedge", "exposure"):
        key = "exposure" if page == "hedge" else "stability"
        forward(key, f"Continue to {title(key)}")
    elif page == "passage":
        if ("passage_result" in state and not locked("bonds", reason)
                and state.passage_result["entry_date"] == state.panel["levels"].index[-1]):
            forward("bonds")
        else:
            forward("execution")
    else:
        sequence = {"sources": "structure", "individual": "structure", "structure": "factors",
                    "factors": "idea", "external": "idea", "maturities": "hedge",
                    "spread": "diagnostics", "diagnostics": "estimation", "estimation": "precision",
                    "precision": "distributions", "distributions": "passage", "bonds": "execution"}
        if page in sequence:
            forward(sequence[page])


st.set_page_config(page_title="Relative Value · PCA & Mean Reversion", layout="wide")
page = state.setdefault("page", "sources")
refresh_inputs()
with st.container(width=1050):
    header()
    context = st.container()
    sample, reason = screen() if "confirmed" in state else (None, None)
    why = locked(page, reason)
    if page in FIT_PAGES:
        with context:
            context_line()
        sidebar(reason)  # A provisional model can pause rendering for an explicit choice.
    if why:
        st.info(why)
    else:
        try:
            render_page(sample)
        except (ValueError, ArithmeticError) as exc:
            st.warning(str(exc))
        else:
            next_page()
    if page not in FIT_PAGES:
        with context:
            context_line()
        sidebar(reason)
