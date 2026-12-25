"""Relative value · Direct and PCA positions, mean reversion and execution."""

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
    "sources": "01 Sources",
    "individual": "02 Individual Series",
    "spread": "03 Spread",
    "diagnostics": "04 Diagnostics for Model Selection",
    "estimation": "05 Model Specification & Estimation",
    "precision": "06 Precision of the Estimates",
    "distributions": "07 Conditional Distributions",
    "passage": "08 First Passage Times",
    "execution": "09 Execution Strategies",
}
PCA_PAGES = {"factors": "Factors", "maturities": "Maturity Selection", "hedge": "Hedge Ratios & Exposure"}
FIT_PAGES = {"precision", "distributions", "passage", "execution"}
RESEARCH = {"diagnostics", "estimation"} | FIT_PAGES
FIT_REQUIRED = "Fit a model on page 05 first."
VIEWS = ("Observed and fitted changes", "Drift and diffusion")
PERIODS = {"Daily": "trading days", "Weekly": "weeks", "Monthly": "months", "Quarterly": "quarters", "Annual": "years"}
state = st.session_state
parse = st.cache_data(show_spinner=False)(data.parse_csv)


def change_files(key):
    state.pop(key + "_columns", None)
    if key == "pca":
        for setting in ("pca_currency", "pca_frequency", "pca_base"):
            state.pop(setting, None)


def source_columns(key, many):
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
    names = (st.multiselect("CSV files", available, **options) if many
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


def quote_history(columns, units, asof, key):
    series, later, formats, details, identity = {}, {}, {}, [], []
    for label, (file, pos) in columns.items():
        settings = {"date_format": formats.get(file.name)}
        while True:
            try:
                quotes, future, note = data.asof_quotes(file, pos, units[label], asof, **settings)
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
                        "Publication dates": file.publication is not None, "Cleaning": note})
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
        result = quote_history(columns, dict.fromkeys(columns, unit), panel["asof"], key)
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


def instrument_table(columns, market, unit):
    rows = [{"File": f.name, "Column": f.labels[i], "Label": label,
             **data.instrument(f.labels[i], market)} for label, (f, i) in columns.items()]
    meta = pd.DataFrame(rows)
    currency = ""
    if market == "Yield curve":
        curves = set(meta.pop("Curve").dropna()) if "Curve" in meta else set()
        currencies = set(meta.pop("Currency").dropna()) if "Currency" in meta else set()
        if len(curves) > 1:
            raise ValueError("Use one yield curve and currency · " + ", ".join(sorted(curves)))
        currency = st.text_input("Curve currency", next(iter(currencies), ""), key="pca_currency",
                                 persist_state="session", width=180).strip().upper()
        st.caption("Use one market and quote convention, preferably constant maturities. Enter tenors in years.")
        if not currency or (currencies and currency not in currencies):
            raise ValueError("Specify the common currency of the selected yield curve.")
    elif market in ("Swap forwards", "Volatility surface", "Sovereign CDS"):
        st.caption("Enter tenors in years.")
    elif market == "FX":
        st.caption("Set quote directions for a common reference currency. Enter units after inversion.")
    if unit:
        meta["Unit"] = unit
    config = {"Direction": st.column_config.SelectboxColumn(options=["As quoted", "Reciprocal"], required=True)}
    settings = data.sha256(repr((market, unit, rows)).encode()).hexdigest()[:16]
    # Data editors have no persist_state option. Restore the last edits on returning to Sources.
    editor = f"pca_meta_{settings}"
    if editor not in state:
        state.pca_table_source = state.get("pca_tables", {}).get(editor, meta)
    meta = st.data_editor(state.pca_table_source, hide_index=True, disabled=["File", "Column"], column_config=config,
                          key=editor,
                          alt="Selected quotes, display labels, units and tenor details")
    state.setdefault("pca_tables", {})[editor] = meta.copy()
    meta["Label"] = meta.Label.fillna("").str.strip()
    meta["Unit"] = meta.Unit.fillna("").str.strip()
    return data.coordinates(meta.set_index("Label"), market), currency


def pca_sources():
    markets = ["Yield curve", "Swap forwards", "Volatility surface", "Sovereign CDS", "Commodities", "FX", "Other"]
    try:
        with st.container(horizontal=True):
            market = st.selectbox("Market", markets, key="pca_market", persist_state="session",
                                  on_change=state.pop, args=("pca_unit", None))
            unit = st.selectbox("Quote unit", [*data.FACTORS, "volatility points", "index points", "USD", "EUR"],
                                index=None, accept_new_options=True, placeholder="Set by series below",
                                key="pca_unit", persist_state="session")
            mode = st.selectbox("PCA input", ["Levels", "Changes"], key="pca_mode", persist_state="session")
        selected = source_columns("pca", True)
        if len(selected) < 2:
            st.info("Select at least two comparable series. Use Direct for a precomputed spread.")
            return None
        meta, currency = instrument_table(selected, market, unit)
        lookup = {(f.name, f.labels[i]): (f, i) for f, i in selected.values()}
        columns = {row.Index: lookup[row.File, row.Column] for row in meta.itertuples()}
        with st.container(horizontal=True):
            cutoff = st.date_input("As of", None, key="pca_asof", persist_state="session",
                                   min_value=date(1700, 1, 1), max_value=date(2200, 1, 1),
                                   help="Leave empty for the last common date.")
            start = st.date_input("PCA start", None, key="pca_start", persist_state="session",
                                  min_value=date(1700, 1, 1), max_value=date(2200, 1, 1),
                                  help="Leave empty for the full eligible history.")
            clock = st.empty()
        asof = pd.Timestamp(cutoff) if cutoff else None
        result = quote_history(columns, meta.Unit, asof, "pca")
        if result is None:
            return None
        series, future, details, identity, digests = result
        common = data.common_quotes(series)
        if common.empty:
            raise ValueError("The selected series have no common dates by the cutoff.")
        if asof is None:
            asof = common.index[-1]
            if any(f.publication is not None or series[k].index[-1] > asof for k, (f, _) in columns.items()):
                result = quote_history(columns, meta.Unit, asof, "pca_cutoff")
                if result is None:
                    return None
                series, future, details, identity, digests = result
                common = data.common_quotes(series)
                if common.empty:
                    raise ValueError("No common observations were published by the cutoff.")
        schedules = {k: data.source_frequency(s.index) for k, s in series.items()}
        observed = set(schedules.values()) - {""}
        if len(observed) > 1:
            raise ValueError("Different source frequencies · " + ", ".join(f"{k} {v}" for k, v in schedules.items()))
        frequencies = list(data.FREQUENCIES)
        inferred = next(iter(observed), "")
        frequency = clock.selectbox("Source frequency", frequencies, key="pca_frequency", persist_state="session",
                                    index=frequencies.index(inferred) if inferred else None) or ""
        if inferred and frequency != inferred:
            raise ValueError(f"The source observations appear {inferred.lower()}. Check the source frequency.")
        weekly = frequency == "Daily" and st.checkbox("Weekly sampling · last common observation by Friday",
                                                     value=True, key="pca_weekly", persist_state="session")
        if frequency in data.PERIOD:
            if any(not s.index.to_period(data.PERIOD[frequency]).is_unique for s in series.values()):
                raise ValueError(f"Multiple observations per period. Check the {frequency.lower()} source frequency.")
        levels = data.common_quotes(series, True) if weekly else common
        later = data.common_quotes(future, weekly)
        if weekly:
            frequency = "Weekly"
            end_week = levels.index[-1].to_period("W-FRI")
            later = later[later.index.to_period("W-FRI") > end_week]
            if levels.index[-1].day_of_week != 4 and pd.Period(asof, freq="W-FRI") == end_week:
                st.caption("Partial final week · only common observations through the cutoff are included.")
        base = None
        if market in ("Commodities", "FX") and st.checkbox("Rebase to one", key="pca_rebase", persist_state="session"):
            base = pd.Timestamp(st.date_input("Common base date", levels.index[0].date(),
                                min_value=levels.index[0].date(), max_value=levels.index[-1].date(),
                                key="pca_base", persist_state="session"))
        levels, later, meta, unit = data.transform(levels, later, meta, market, base)
        window = levels.loc[pd.Timestamp(start):] if start else levels
        if len(window) < 2 + (mode == "Changes"):
            raise ValueError("Choose a window with at least two usable PCA observations.")
        duplicates = window.columns[window.T.duplicated(keep=False)]
        if len(duplicates):
            raise ValueError("Duplicate series · " + ", ".join(duplicates))
        st.caption(f"Full history · {levels.index[0]:%Y-%m-%d} to {levels.index[-1]:%Y-%m-%d} · "
                   f"{len(common):,} common dates · {len(levels):,} {frequency.lower()} observations · {unit}")
        count = len(window) - (mode == "Changes")
        st.caption(f"PCA window · {window.index[0]:%Y-%m-%d} to {window.index[-1]:%Y-%m-%d} · "
                   f"{count:,} {mode.lower()} · {details.Excluded.sum():,} source quotes excluded before alignment")
        with st.expander("Source details"):
            details["Unmatched"] = details.Quotes - len(common)
            st.dataframe(details, hide_index=True, alt="Excluded, unmatched and retained source observations")
            if base is not None:
                st.caption(f"Base quotes on {base:%Y-%m-%d} · scale applies after quote direction.")
                st.dataframe(meta[["Direction", "Base", "Scale"]], alt="Frozen quote transformations")
        if (window.index[-1] - window.index[0]).days < 365:
            st.caption("The PCA window covers less than a year.")
        if not frequency:
            st.warning("Choose a source frequency for time-based analysis.")
        elif missing := data.missing_periods(levels.index, frequency):
            st.warning(f"{missing:,} missing periods in the full history, including any holidays. "
                       "Use a regular segment or specify equal observation time.")
        equal = st.checkbox("Treat successive observations as equally spaced", key="pca_equal_time",
                            persist_state="session", help="Count each interval as one period, including gaps.")
        if mode == "Changes" and not (frequency and (equal or data.regular(window.index, frequency))):
            raise ValueError("Changes require a frequency and a regular window or equal observation time.")
        signature = (identity, market, mode, currency, asof, start, frequency, weekly, base,
                     tuple(meta.itertuples(name=None)))
        return dict(levels=levels, window=window, later=later, mode=mode, market=market,
                    ordered=market in ("Yield curve", "Swap forwards"), frequency=frequency,
                    unit=unit, currency=currency, meta=meta, asof=asof, base=base, equal_time=equal,
                    identity=signature, digests=digests)
    except (OSError, ValueError) as exc:
        st.warning(str(exc))


def selected_files():
    available = data.local_files()
    selected = [state.get(key) for key in ("file_x", "file_y")]
    missing = [name for name in selected if name and name not in available]
    if missing:
        st.warning("No longer available · " + ", ".join(missing))
        state.file_x = None
        state.file_y = None
    if not available:
        st.info("No CSV files in data/raw.")
        stop()
    with st.container(horizontal=True):
        first = choice("CSV file", available, "file_x", placeholder="Choose a local CSV",
                       on_change=state.pop, args=("file_y", None))
        if not first:
            if not on_sources:
                st.info("Select a CSV on Sources.")
            stop()
        others = [name for name in available if name != first]
        second = None
        if others:
            second = choice("Second CSV (optional)", others, "file_y", placeholder="Use only the first file",
                            help="With two files, the first supplies X and the second supplies Y.")
    return [first, second] if second else [first]


def choice(label, options, key, **kwargs):
    if not on_sources:
        return state.get(key)
    return st.selectbox(label, options, index=None, key=key, persist_state="session", **kwargs)


def select_series(side, file, date_formats, exclude=None):
    columns = {label: pos for pos, label in file.labels.items() if label != exclude}
    source = f"{file.name}:{file.digest}"
    with st.container(horizontal=True):
        if len(file.labels) == 1:
            selected = next(iter(columns))
            unit_label = f"Unit {side} · {selected}"
        else:
            selected = choice(f"Series {side} · {file.name}", list(columns), f"{side}:{source}:{exclude}",
                              placeholder="Optional" if exclude else "Choose a column")
            if not selected:
                if not exclude and not on_sources:
                    st.info(f"Select Series {side} on Sources.")
                return None
            unit_label = f"Unit {side}"
        pos = columns[selected]
        key = f"{side}:{source}:{pos}"
        unit = choice(unit_label, ["%", "bp", "decimal"], key + ":unit", width=220,
                      accept_new_options=True, placeholder="As quoted",
                      help="Optional for a single series. For rates use %, bp or decimal. Otherwise type the common unit.")

    settings = {}
    while True:
        try:
            values, note = data.clean(file, pos, unit, **settings)
            inputs.append((key, unit, settings))
            if on_sources and note:
                st.caption(f"{side} · {values.name} · Full CSV · {note}")
            return values
        except data.Ambiguous as exc:
            if exc.field == "date_format":
                if file.name not in date_formats:
                    date_key = f"{source}:date"
                    date_formats[file.name] = choice(f"{file.name} · {exc}", exc.options, date_key)
                value = date_formats[file.name]
            else:
                value = choice(f"Series {side} · {exc}", exc.options, key + ":decimal")
            if value is None:
                if not on_sources:
                    st.info(f"Clarify the format of {file.name} on Sources.")
                stop()
            settings[exc.field] = value


def load_series():
    names = selected_files()
    date_formats = {}
    series = []
    valid = True
    for side, name in zip(("X", "Y"), names):
        try:
            file = parse(data.read_local(name), name)
            values = select_series(side, file, date_formats)
            if values is None:
                valid = False
                continue
            series.append(values)
            if len(names) == 1 and len(file.labels) > 1:
                second = select_series("Y", file, date_formats, exclude=values.name)
                if second is not None:
                    series.append(second)
        except (OSError, ValueError) as exc:
            st.error(f"{name} · {exc}")
            valid = False
    if not series:
        stop()
    if valid:
        if len(series) == 1:
            return series, series[0]
        try:
            return series, data.spread(*series)
        except ValueError as exc:
            st.warning(str(exc))
    return series, None


def drop_keys(*prefixes):
    for key in list(state):
        if key.startswith(prefixes):
            del state[key]


def revoke():
    state.pop("confirmed", None)
    drop_keys("bond_cash", "bond_scale")
    reset_source()


def reset_panel():
    revoke()
    drop_keys("pc_", "bond_", "explore_")
    for key in ("panel", "basis", "open_bonds"):
        state.pop(key, None)


def reset_legs():
    revoke()
    drop_keys("pc_anchor", "pc_weight", "pc_external", "pc_residual", "pc_restrict", "pc_size")


def reset_view():
    reset_legs()
    state.pop("pc_legs", None)


def reset_source():
    clear_results()
    for key in ("inputs", "analysis_period", "dates", "bounds", "frequency", "selected_leg",
                "splits", "periods", "detector_error", "tests"):
        state.pop(key, None)


def select_period(full):
    first, last = full.index[0].date(), full.index[-1].date()
    ranges = {"Full history": (first, last)}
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
    if "confirmed" not in state:
        state.pop("side", None)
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


def select_frequency(series):
    if not series.attrs["frequency"]:
        series.attrs["frequency"] = choice("Data frequency", list(data.FREQUENCIES), "frequency",
                                           placeholder="Choose a frequency", width=250,
                                           on_change=clear_results) or ""
        if on_sources:
            st.caption("The schedule is unclear. The model treats successive observations as equally spaced.")
    if on_sources and data.has_gaps(series.index, series.attrs["frequency"]):
        st.caption("Some periods have no observations. Holidays may explain gaps. No quotes were added.")


def observation_unit(series):
    frequency = series.attrs["frequency"]
    if frequency == "Daily" and series.index.day_of_week.max() >= 5:
        return "observations"
    return PERIODS[frequency]


def stop():
    reset_source()
    if page in RESEARCH:
        state.page = "sources"
        st.rerun()
    sidebar(None, locked=True)
    st.stop()


def period(series):
    dates = f"{series.index[0]:%Y-%m-%d} to {series.index[-1]:%Y-%m-%d}"
    return f"{dates} · {len(series):,} observation{'s' if len(series) != 1 else ''}"


def pca_title(key):
    if key == "maturities" and not state.get("panel", {}).get("ordered", True):
        return "Asset Selection"
    return PCA_PAGES[key]


def sidebar(series, locked):
    short = {"diagnostics": "04 Diagnostics", "estimation": "05 Specification & Estimation",
             "precision": "06 Precision"}
    with st.sidebar:
        st.subheader("Data")
        for key, title in PAGES.items():
            if key == "spread" and is_pca:
                st.subheader("Principal Component Analysis")
                for name in PCA_PAGES:
                    st.button(pca_title(name), key=name, width="stretch", type="primary" if page == name else "tertiary",
                              on_click=state.update, kwargs={"page": name})
            if key == "spread":
                st.subheader("Mean Reversion")
            disabled = locked and key in RESEARCH
            st.button(short.get(key, title), key=key, width="stretch", disabled=disabled,
                      type="primary" if page == key else "tertiary",
                      help="Choose a period that passes the checks on 03 Spread." if disabled else None,
                      on_click=state.update, kwargs={"page": key})
        if series is not None:
            st.divider()
            st.text(f"{series.name} ({series.attrs['unit']})")
            if page != "spread":
                st.caption(period(series))
            frequency = series.attrs["frequency"]
            if frequency:
                count = data.FREQUENCIES[frequency]
                clock = f"{frequency} · {count} observation{'s' if count != 1 else ''} per year"
                if observation_unit(series) == "observations":
                    clock += " assumed · Weekend dates present"
                st.caption(clock)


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


def show_period(series):
    description = period(series)
    if len(series) > 1:
        gaps = series.index.to_series().diff().dt.days
        description += f" · Days between observations · Min {gaps.min():g}   Max {gaps.max():g}"
    st.caption(description)


def plot_history(series, **options):
    figure = diagnostics.history(series, **options)
    st.echarts_chart(figure, height=315, theme=None, alt=figure["yAxis"]["name"] + " by date")


def show_history(series):
    st.subheader(series.name)
    show_period(series)
    plot_history(series)
    st.text(diagnostics.summary(series))
    show_changes(series)


def show_changes(series):
    changes = diagnostics.changes(series)
    plot_history(series, differences=changes)
    st.text(diagnostics.summary(changes))
    return changes


def show_full(full, periods, sample):
    st.subheader("Full history", help=(
        "The model compares a lasting change in the spread with a temporary shock. Dashed lines mark estimated "
        "level changes. Horizontal lines show sample means. Each estimated period must cover at least 15% of "
        "the observations, rounded to the nearest observation, so recent or gradual changes may go undetected. "
        "The stationarity tests apply to the selected period. "
        "Choosing dates after inspecting this history makes subsequent tests exploratory. "
        "A pass permits model research. It cannot establish a stable future equilibrium or a profitable trade."
    ))
    plot_history(full, periods=periods, sample=sample)
    if state.splits is None:
        st.caption(f"Level break analysis unavailable · {state.detector_error}")
    elif not state.splits:
        st.caption("No level break selected")
    else:
        n = len(state.splits)
        st.caption(f"{n} estimated level break{'s' if n != 1 else ''} · "
                   f"Sample means and standard deviations ({full.attrs['unit']})")
        columns = {name: st.column_config.NumberColumn(format="%.6g") for name in ("Mean", "Std. dev.")}
        st.dataframe(periods, hide_index=True, column_config=columns,
                     alt="Observed dates, sample means and standard deviations by estimated period")


def show_sample(series, sample, tests, evidence, reason):
    show_period(sample)
    st.text(diagnostics.summary(sample))
    show_stationarity(tests, "Levels")
    blocked = "Locked" if is_pca else "FAIL"
    st.text(f"{blocked} · {reason}" if reason else "PASS · Continue to Diagnostics")
    with st.expander("First differences"):
        changes = show_changes(sample)
        differences = selected_tests(changes, differences=True)
        show_stationarity(differences, "First differences")
        support, explanation = diagnostics.joint_stationarity(*differences)
        st.caption(explanation)
        st.subheader("Order of integration")
        st.text(diagnostics.integration_order(evidence, support))
    if not is_pca and len(series) == 2:
        with st.expander("Aligned series and correlation"):
            show_correlation(sample, *series)


def screen(series, full):
    identity = (inputs, breaks.SPECIFICATION, diagnostics.STATIONARITY_SPECIFICATION)
    if identity != state.get("inputs"):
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
    changed = bounds != state.get("bounds")
    if changed:
        if "bounds" in state:
            state.pop("side", None)
        state.pop("frequency", None)
        state.bounds = bounds
    tests = (None, None)
    if sample is not None:
        if not is_pca:
            select_frequency(sample)
        tests = selected_tests(sample)
    evidence, reason = diagnostics.stationarity_gate(tests, state.splits, bounds)
    if is_pca and sample is not None and not time_ready(sample):
        reason = ((reason or "") + " Check the frequency or gaps on Sources, or choose a regular period.").strip()
    if changed or (reason and (not is_pca or "selection" in state)):
        clear_results()
    if history is not None:
        with history:
            show_full(full, state.periods, sample)
        if sample is not None:
            show_sample(series, sample, tests, evidence, reason)
    return sample, reason


EXISTING = "Existing portfolio"
DIRECTIONAL = "Directional bond selection"
CONDOR = "Residual after three factors"


def pca_chart(figure, alt, height=290):
    st.echarts_chart(figure, height=height, theme=None, alt=alt)


def history_chart(series, unit, height=235):
    st.caption(f"{series.name} · {series.index[-1]:%Y-%m-%d} · {series.iloc[-1]:+.6g} {unit}"
               if pd.notna(series.iloc[-1]) else f"{series.name} · Latest value unavailable")
    pca_chart(diagnostics.timeline(series, unit), f"{series.name} by date in {unit}", height)


def profile_chart(panel, values, label, bars=False):
    axis = "Instrument"
    if panel["market"] == "Yield curve":
        axis = "Maturity"
    elif panel["market"] == "Swap forwards":
        axis = "Forward interval (years)"
        values = values.set_axis([f"{a:g}–{b:g}" for a, b in zip(panel["meta"].Start, panel["meta"].End)])
    elif panel["market"] == "Sovereign CDS":
        axis = "Issuer"
    pca_chart(diagnostics.profile(values, axis, label, bars), f"{label} by {axis.lower()}")


def relationship(fit, x, y):
    st.caption(f"{period(fit['x'])} · Slope {fit['slope']:+.6g} · Intercept {fit['intercept']:.6g} · "
               f"Correlation {fit['corr']:+.4f} · R² {fit['r2']:.3%} · Red marks the last pair")
    pca_chart(diagnostics.scatter(fit["x"], fit["y"], x, y, fit), f"{y} regressed on {x}")


def rolling_chart(y, x, key):
    count = len(y.index.intersection(x.index))
    if count < 3:
        st.info("Rolling correlation requires three matched observations.")
        return
    window = st.number_input("Rolling window (matched observations)", 3, count, min(count, 26), key=key)
    history_chart(pca.rolling(y, x, window).rename(f"{y.name} vs {x.name}"), "correlation")


def pair_inputs(names, key):
    with st.container(horizontal=True):
        x = st.selectbox("Horizontal axis", names, key=key + "_x")
        y = st.selectbox("Vertical axis", [i for i in names if i != x], key=key + "_y")
    return x, y


def regression_start(series, key, **options):
    return st.date_input("Regression start", None, min_value=series.index[0].date(),
                         max_value=series.index[-1].date(), key=key, persist_state="session", **options)


def explore_external(panel, b):
    selected = external_series(panel, "explore", many=True)
    if not selected:
        st.info("Choose one or more explanatory columns for exact-date comparisons.")
        return
    quotes, _, _ = selected
    start = regression_start(b["scores"], "explore_start")
    scores = b["scores"][b["factors"]]
    aligned = quotes.reindex(b["levels"].index)
    if b["changes"]:
        aligned = aligned.diff().iloc[1:]
        st.caption("Changes use quotes at both factor interval endpoints.")
    rows = []
    for name, x in aligned.items():
        matches = x.dropna()
        row = {"Series": name, "N": len(matches), "Last match": matches.index.max()}
        for factor, y in scores.items():
            try:
                row[factor] = pca.regress(y, x)["corr"]
            except ValueError:
                row[factor] = np.nan
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, placeholder="—",
                 alt="Full-window pairwise correlations and matched counts by external quote")
    st.caption("Full PCA window · Dashes indicate insufficient overlap or variation. "
               "Trending levels and searches across relationships can produce misleading correlations.")
    with st.container(horizontal=True):
        factor = st.selectbox("Factor", b["factors"], key="explore_factor")
        name = st.selectbox("Explanatory series", list(quotes), key="explore_series")
    fit = pca.regress(scores[factor], aligned[name], start)
    if fit["x"].index[-1] < scores.index[-1]:
        st.warning(f"Stale comparison · Last exact match {fit['x'].index[-1]:%Y-%m-%d}.")
    unit, external_unit = panel["unit"], quotes.attrs["units"][name]
    y, x = fit["y"].rename(factor), fit["x"].rename(name)
    history_chart(y, unit)
    history_chart(x, external_unit)
    relationship(fit, f"{name} ({external_unit})", f"{factor} ({unit})")
    history_chart(fit["residual"], unit)
    rolling_chart(y, x, "explore_roll")


def factor_details(panel, b):
    factors, v, unit = b["factors"], b["loadings"], panel["unit"]
    options = ["Numerical checks"]
    if factors:
        options += ["One SD moves", "External relationships"]
        if panel["market"] == "Volatility surface":
            options.append("Loading surface")
        if len(factors) > 1:
            options.append("Loading pairs")
    if len(b["x"].columns) > 1:
        options.append("Quote pairs")
    detail = st.selectbox("Factor details", options, index=None, key="pc_detail", persist_state="session")
    if detail == "Numerical checks":
        values = b["values"]
        st.dataframe(pd.DataFrame({"Eigenvalue": values, "Share": b["shares"],
                                  "Cumulative": b["shares"].cumsum()}), alt="Eigenvalues and variance fractions")
        st.caption(f"Sample covariance ({unit}²) · Largest absolute loading positive, ties broken by label.")
        st.dataframe(b["cov"], alt="Sample covariance of the PCA inputs")
        st.caption("Maximum numerical errors · " + " · ".join(f"{k} {v:.3g}" for k, v in b["checks"].items()))
    elif detail == "One SD moves":
        st.dataframe(v[factors].mul(np.sqrt(b["values"][factors])), alt=f"One SD factor shocks in {unit}")
    elif detail == "External relationships":
        explore_external(panel, b)
    elif detail == "Loading surface":
        pc = st.selectbox("Loading", factors)
        grid = pca.surface(v[pc], panel["meta"].Expiry, panel["meta"].Underlying)
        st.caption("Expiry by underlying tenor (years) · Missing coordinates are blank.")
        st.dataframe(grid.rename(columns=lambda t: f"{t:g}Y"), placeholder="", alt=f"{pc} loading surface")
    elif detail == "Loading pairs":
        x, y = pair_inputs(factors, "pc_loadings")
        pca_chart(diagnostics.scatter(v[x], v[y], f"{x} loading", f"{y} loading"), "Instrument sensitivities")
    elif detail == "Quote pairs":
        x, y = pair_inputs(list(b["x"]), "pc_quotes")
        fit = pca.regress(b["x"][y], b["x"][x])
        relationship(fit, f"{x} ({unit})", f"{y} ({unit})")


def view_input(panel, b):
    options = list(b["factors"])
    if panel["market"] == "Yield curve" and "PC1" in options:
        options.append(DIRECTIONAL)
    if b["rank"] > 3 and all(f in options for f in ("PC1", "PC2", "PC3")):
        options.append(CONDOR)
    return st.selectbox("View", [*options, EXISTING], index=None, key="pc_view", persist_state="session",
                        placeholder="Choose a factor or portfolio", on_change=reset_view)


def show_factors(panel, b):
    factors, unit = b["factors"], panel["unit"]
    st.caption(f"Effective rank {b['rank']} of {len(b['values'])} · Share of total variance beside each factor")
    shown = factors[:3]
    if len(factors) > 3:
        extra = st.selectbox("Additional factor", factors[3:], index=None, key="pc_extra")
        if extra:
            shown.append(extra)
    for name in shown:
        history_chart(b["scores"][name].rename(f"{name} · {b['shares'][name]:.2%}"), unit, 186)
    if shown:
        profile_chart(panel, b["loadings"][shown], "Loading per factor unit")
        if panel["market"] == "Yield curve":
            st.caption("Similar signs can suggest a level shift. One sign change can suggest slope, "
                       "and two can suggest curvature.")
    view = view_input(panel, b)
    if view:
        target = "hedge" if view == EXISTING else "maturities"
        st.button(pca_title(target), key="pc_continue", on_click=state.update, kwargs={"page": target})
    if not b["changes"] and factors and time_ready(b["levels"]):
        st.subheader("Factor monitoring")
        clock = PERIODS[panel["frequency"]]
        with st.container(horizontal=True):
            horizon = st.number_input(f"Horizon ({clock})", 1, value=1, key="pc_horizon", persist_state="session")
            threshold = st.number_input("Inspect if |expected change / SD| ≥", 0., value=None, key="pc_threshold",
                                        persist_state="session", placeholder="Optional")
        table = pca.monitor(b, horizon, threshold)
        reasons = table.pop("Reason")
        st.dataframe(table, placeholder="—", alt="Current factor scores and individual OU forecasts")
        for pc, error in reasons[reasons != ""].items():
            st.caption(f"{pc} · {error}")
        st.caption(f"Half-life in {clock} · Z measures distance from the historical mean (zero). "
                   "The OU equilibrium is fitted freely. These forecasts are exploratory, not unit-root tests.")
    elif b["changes"]:
        st.caption("Level OU monitoring requires a levels PCA.")
    factor_details(panel, b)


def leg_input(panel, view):
    n = 0 if view == EXISTING else 4 if view == CONDOR else 1 if view == DIRECTIONAL else int(view[2:])
    names = list(panel["levels"])
    selected = st.multiselect("Instruments" + (f" · select {n}" if n else ""), names, max_selections=n or None,
                              key="pc_legs", persist_state="session", on_change=reset_legs)
    if not selected or (n and len(selected) != n):
        return []
    return [name for name in names if name in selected]


def show_residuals(panel, b):
    view = view_input(panel, b)
    if view == EXISTING:
        st.caption("Enter the signed position on Hedge Ratios & Exposure.")
    else:
        if not view:
            choices = [k for k in range(b["rank"] + 1) if k not in b["tied_splits"]]
            k = st.selectbox("Retained factors for inspection", choices, index=int(1 in choices), key="pc_retain")
        elif view == DIRECTIONAL:
            k = 1
            st.caption("Compare maturities after PC1. The selected bond retains directional risk.")
        else:
            k = 3 if view == CONDOR else int(view[2:]) - 1
        fitted, residual = pca.reconstruct(b, k)
        x, unit = b["x"], panel["unit"]
        if k == 0:
            st.caption("PC1 view · Deviations from each quote's sample mean.")
        date = st.selectbox("Display date", list(x.index[::-1]), format_func=lambda d: f"{d:%Y-%m-%d}",
                            key="pc_display_date")
        st.caption(f"Observed less projection on {k} factors · Research cutoff {x.index[-1]:%Y-%m-%d}")
        profile_chart(panel, pd.DataFrame({"Observed": x.loc[date], "Reconstructed": fitted.loc[date]}),
                      f"{panel['mode']} ({unit})")
        profile_chart(panel, residual.loc[date].to_frame("Residual"), f"Residual ({unit})", True)
        if b["changes"]:
            previous = b["levels"].index[x.index.get_loc(date)]
            st.caption(f"Residuals measure unusual moves from {previous:%Y-%m-%d} to {date:%Y-%m-%d}.")
        elif panel["market"] == "Yield curve":
            st.caption("For comparable fixed-coupon bonds, positive yield residuals suggest relative cheapness "
                       "and negative ones relative richness, conditional on the retained factors.")
        name = st.selectbox("Residual history", list(x), key="pc_residual_history")
        history_chart(residual[name], unit)
        st.text(diagnostics.summary(residual[name]))
    if view and leg_input(panel, view):
        st.button("Hedge Ratios & Exposure", key="pc_hedge", on_click=state.update, kwargs={"page": "hedge"})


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


def candidate_weights(panel, b, view, legs):
    if view == EXISTING:
        return manual_weights(panel, b, legs), None, None
    n = len(legs)
    if panel["ordered"] and n in (2, 3):
        anchor = legs[1]
        sign = 1 if n == 2 else -1
    elif n == 1:
        anchor, sign = legs[0], 1
    else:
        anchor = st.selectbox("Anchor", legs, index=None, key="pc_anchor", persist_state="session", on_change=revoke)
        if anchor is None:
            return None, None, None
        sign = None
    with st.container(horizontal=True):
        size = st.number_input(f"{anchor} · {'Anchor scale' if sign else 'Signed coefficient'}", value=1.,
                               format="%.12g", key="pc_size", persist_state="session", on_change=revoke)
        if sign and size <= 0:
            raise ValueError("Use a positive scale for the reference position.")
        coefficient = (sign or 1) * size
        restricted = n > 1 and n < len(b["center"]) and st.checkbox(
            "Refit PCA on selected legs", key="pc_restrict", persist_state="session", on_change=revoke)
    basis = pca.fit(b["levels"][legs], b["changes"]) if restricted else b
    target = view if view.startswith("PC") else None
    w = pca.hedge(basis, legs, anchor, coefficient, target)
    local = pca.exposures(basis, w) if restricted else None
    w = pca.weights(b, w)
    if restricted and target and abs(w @ b["loadings"][target]) <= np.sqrt(np.finfo(float).eps) * abs(w).sum():
        raise ValueError("This restricted hedge has negligible exposure to the intended broad factor.")
    st.caption(f"{'Restricted' if restricted else 'Broad'} PCA · {anchor} {coefficient:+.7g} · "
               f"{n-1} leading factors hedged · Reference signs leave trade direction open.")
    if n in (2, 3) and (w[legs].drop(anchor) * coefficient >= 0).any():
        st.warning("At least one other coefficient does not have the opposite sign to the anchor.")
    benchmark = pca.benchmark(legs, anchor, coefficient) if n > 1 else None
    return w, benchmark, local


def show_position(panel, b, position, weights, benchmark):
    w = weights[weights.ne(0)]
    center = b["center"][w.index]
    formula = " ".join(f"{weight:+.7g} × ({name} − {center[name]:.7g})" for name, weight in w.items())
    st.text("P = " + formula)
    st.caption(f"Fixed level weights · {period(position)} · Gross {abs(w).sum():.6g} · "
               f"Largest |weight| {abs(w).max():.6g} · This is a retrospective projection of quotes.")
    with st.expander("Quote coefficients and level origins"):
        table = pd.DataFrame({"Centre": b["center"], "Isolated +1 move": weights})
        if benchmark is not None:
            table["Parallel neutral"] = pca.weights(b, benchmark)
        st.dataframe(table, column_config={key: st.column_config.NumberColumn(format="%.15g") for key in table},
                     alt="Fixed centre and effect of each isolated one-unit quote rise")
    history_chart(position, panel["unit"])
    if panel["market"] in ("FX", "Commodities", "Volatility surface"):
        st.caption("Quote exposure only. Contract sizes, vega and currency P&L require instrument terms.")


def show_exposure(panel, b, position, weights, benchmark, local):
    risk = pca.exposures(b, weights)
    st.subheader("Internal position P · Broad factors")
    if benchmark is not None:
        try:
            conventional = pca.exposures(b, benchmark)
            risk["Parallel R²"] = conventional["R²"]
        except ValueError as exc:
            st.caption(f"Parallel comparison unavailable · {exc}")
        st.caption("Parallel R² uses the same legs and anchor, splitting the offset equally. "
                   "This sets the sum of weights to zero. PCA neutrality sets factor exposures to zero.")
    if local is not None:
        risk["Local exposure"] = local["Exposure"]
        risk["Local R²"] = local["R²"]
        st.caption("Local columns use the restricted refit. All other columns use the original broad basis.")
    if benchmark is not None and len(benchmark) == 3 and (local is not None or len(weights) == 3):
        st.caption("Eliminating two independent factors in three quotes mechanically leaves only local PC3 "
                   "when variance remains. Use a broader panel to measure other risks.")
    st.caption(f"{panel['mode']} · {period(b['x'])} · Fixed sensitivities and separate regressions with intercept. "
               f"1 SD moves in {panel['unit']}. R² measures historical variance explained.")
    rates = {c: st.column_config.NumberColumn(format="percent") for c in risk if "R²" in c or c == "Share"}
    st.dataframe(risk.drop(columns="Reason") if not risk.Reason.any() else risk, column_config=rates,
                 placeholder="—", alt="Exposures and full calibration regressions by factor")
    st.subheader("Recent exposure · Last six calendar months")
    recent = pca.regressions(b, position, recent=True)
    st.dataframe(recent, placeholder="—", alt="Recent regressions on the unchanged broad scores")
    st.caption("The basis, centre and weights stay fixed. Recent R² values need not sum to one.")
    if b["factors"]:
        pc = st.selectbox("Scatter against", b["factors"], key="pc_scatter", persist_state="session")
        y = position.reindex(b["levels"].index)
        if b["changes"]:
            y = y.diff()
        try:
            fit = pca.regress(y, b["scores"][pc])
            relationship(fit, f"{pc} ({panel['unit']})", f"{'ΔP' if b['changes'] else 'P'} ({panel['unit']})")
        except ValueError as exc:
            st.info(str(exc))


def block_comparison(panel, b, weights):
    years = st.radio("Block length (years)", [1, 5], horizontal=True)
    table, profiles = pca.stability(b, weights, years)
    st.caption("Original weights on sign-aligned loadings. Alignment is the cosine with the full-window loading. "
               "Nearby eigenvalues can rotate. Compare adjacent factors' joint SD with the original joint SD.")
    st.dataframe(table.drop(columns=["Start", "End"]), placeholder="—",
                 alt="Block dates, loading alignment and fixed-position risk")
    if profiles and b["factors"]:
        pc = st.selectbox("Compare loading", b["factors"])
        shapes = {"Full window": b["loadings"][pc]}
        shapes.update({k: profile[pc] for k, profile in profiles.items() if pc in profile})
        profile_chart(panel, pd.DataFrame(shapes), f"{pc} loading")


def show_scenario(panel, b, weights):
    st.caption("Conditional quote moves with no assigned probability. Yield changes give neither futures prices "
               "nor contract sizes.")
    kind = st.radio("Assumption", ["One factor", "Leading factors", "External shock"], horizontal=True)
    unit = panel["unit"]
    hedge = None
    if kind == "External shock":
        selected = external_series(panel, "explore_shock")
        if not selected:
            st.info("Supply an explanatory quote and a change in its units.")
            return
        index = selected[0]
        start = regression_start(b["scores"], "explore_shock_start")
        shock = st.number_input(f"Change in {index.name} ({index.attrs['unit']})", value=None)
        if shock is None:
            return
        moves, slopes = pca.external_shock(b, index, shock, start)
        st.caption("Each identifiable factor change is its fitted slope times the shock. Both endpoints must match.")
        st.dataframe(slopes.rename("Change slope"), alt="Matched change sensitivities")
    else:
        single = kind == "One factor"
        if single:
            factors = [st.selectbox("Moving factor", b["factors"])]
        else:
            k = st.number_input("Leading factor count", 1, int(b["rank"]), value=1)
            factors = list(b["scores"])[:k]
        instruments = list(b["levels"])
        known = st.multiselect("Known quote moves", instruments, max_selections=len(factors))
        if len(known) != len(factors):
            st.caption(f"Supply exactly {len(factors)} known moves.")
            return
        changes = {name: st.number_input(f"Move in {name} ({unit})", value=None) for name in known}
        if None in changes.values():
            return
        moves = pca.scenario(b, changes, factors)
        if not single and len(known) < len(instruments):
            other = st.selectbox("Hedge another quote", [i for i in instruments if i not in known], index=None)
            if other:
                hedge = pca.hedge(b, known + [other], other)
    st.text(f"Implied change in P · {weights @ moves:+.7g} {unit}")
    table = moves.to_frame(f"Move ({unit})")
    if hedge is not None:
        table["Unit hedge"] = hedge
    st.dataframe(table, alt="Factor-implied moves across the panel")


def hedge_details(panel, b, weights):
    options = ["Changing sensitivities"]
    if len(b["factors"]) >= 2:
        options.append("Rolling factor correlations")
    if b["factors"]:
        options.append("Scenarios")
    detail = st.selectbox("Additional checks", options, index=None, key="pc_checks", persist_state="session")
    try:
        if detail == "Rolling factor correlations":
            x, y = pair_inputs(b["factors"], "pc_rolling")
            rolling_chart(b["scores"][y], b["scores"][x], "pc_roll_window")
        elif detail == "Changing sensitivities":
            block_comparison(panel, b, weights)
        elif detail == "Scenarios":
            show_scenario(panel, b, weights)
    except ValueError as exc:
        st.info(str(exc))


def hedge_external(panel, b, position):
    selected = external_series(panel, "pc_external")
    if not selected:
        raise ValueError("Choose an external series with a quote at the position cutoff.")
    index, later, identity = selected
    start = regression_start(position, "pc_external_start", on_change=revoke)
    result = pca.external_hedge(position, index, start)
    a, beta = result["intercept"], result["slope"]
    residual = result["series"]
    st.caption(f"P on {index.name} · {period(result['x'])} · R² {result['r2']:.3%} · "
               f"Slope in {panel['unit']} per {index.attrs['unit']} · Fixed across all common dates.")
    formula = f"e = P − ({a:.8g} {beta:+.8g} × {index.name})"
    st.text(formula)
    history_chart(residual, panel["unit"])
    st.caption("Residual e · Matched regressions on broad factors. External hedging can restore exposure.")
    st.dataframe(pca.regressions(b, residual), placeholder="—", alt="External residual exposures")
    external = dict(identity=(identity, start, a, beta), digests=index.attrs["digests"], later=later,
                    intercept=a, slope=beta, formula=formula)
    return residual, external


def confirm_position(panel, b, position, w, view, legs, restricted):
    external = None
    use_hedge = st.checkbox("Hedge against external series", key="pc_external_on", persist_state="session",
                            on_change=revoke)
    if use_hedge:
        try:
            residual, external = hedge_external(panel, b, position)
        except ValueError as exc:
            if "confirmed" in state:
                revoke()
                st.rerun()
            st.info(str(exc))
            return
        if not st.checkbox("Use this residual", key="pc_residual", persist_state="session", on_change=revoke):
            st.caption("Select the residual to confirm it, or turn off the external hedge to use P.")
            return
        position = residual
    # Covariance fixes the basis up to sign and rotations in tied eigenspaces.
    identity = (panel["identity"], tuple(b["center"]), b["cov"].to_numpy().tobytes(), view, tuple(legs),
                restricted, state.get("pc_anchor"), tuple(w), external and external["identity"])
    confirmed = state.get("confirmed")
    if confirmed and confirmed["identity"] != identity:
        revoke()
        st.rerun()
    if confirmed:
        confirmed["external"] = external  # Later rows may have changed without changing the construction.
    if st.button("Use this spread", key="pc_confirm", type="primary"):
        if not confirmed:
            label = " · ".join(f"{name} {w[name]:+.5g}" for name in legs)
            summary = (f"{view} · {'Restricted' if restricted else 'Broad'} {panel['mode'].lower()} PCA · "
                       f"{period(b['levels'])} · {panel['unit']} · {label}")
            if external:
                summary += " · " + external["formula"]
            state.confirmed = dict(series=describe_position(position, panel), identity=identity, summary=summary,
                                   external=external, weights=w.copy())
        state.page = "spread"
        st.rerun()
    if panel["market"] == "Yield curve" and not use_hedge:
        bond_section(describe_position(position, panel), w, b["loadings"], panel["currency"],
                     confirmed=bool(confirmed))


def show_hedge(panel, b):
    view = view_input(panel, b)
    if not view:
        return
    if panel["market"] == "Swap forwards":
        st.caption("For a spanning swap supply valuation weights under Existing portfolio.")
    legs = leg_input(panel, view)
    if not legs:
        return
    w, benchmark, local = candidate_weights(panel, b, view, legs)
    if w is None:
        return
    position = pca.project(panel["levels"], b["center"], w)
    show_position(panel, b, position, w, benchmark)
    show_exposure(panel, b, position, w, benchmark, local)
    hedge_details(panel, b, w)
    confirm_position(panel, b, position, w, view, legs, local is not None)


def show_individual(series):
    if len(series) == 1:
        show_history(series[0])
        return
    tabs = st.tabs(["X", "Y"], key="leg", default=state.get("selected_leg", "X"), on_change="rerun")
    state.selected_leg = state.leg
    for tab, values in zip(tabs, series):
        if tab.open:
            with tab:
                show_history(values)


def show_correlation(series, x, y):
    x, y = x.loc[series.index], y.loc[series.index]
    r = x.corr(y) if x.nunique() > 1 and y.nunique() > 1 else None
    correlation = "—" if pd.isna(r) else f"{r:.4f}"
    st.text(f"Pearson correlation of X and Y levels on common dates · {correlation}")
    if series.attrs["unit"] == "bp":
        x, y = x * data.FACTORS[x.attrs["unit"]], y * data.FACTORS[y.attrs["unit"]]
    st.echarts_chart(diagnostics.aligned_legs(x, y, series.attrs["unit"]), height=300, theme=None,
                     alt="Both legs on the selected common dates in spread units")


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
    if "selection" not in state:
        st.info(FIT_REQUIRED)
        st.stop()
    result = state.selection
    winner = result["winner"]
    if result["warning"]:
        st.warning("Page 05 · " + result["warning"])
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
        st.selectbox("Direction", list(sides), index=None, placeholder="No position",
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


def show_diagnostics(series, paired):
    empirical = page == "diagnostics"
    if empirical:
        st.number_input("Number of buckets", 1, 1000, 10, key="buckets", width=200, persist_state="session")
    fit, annual = (None, None) if empirical else show_estimate(series)
    try:
        table = diagnostics.buckets(series, state.get("buckets", 10))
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
    for figure, caption in diagnostics.estimates(series, table, paired, fit=fit, steps=steps, annual=annual):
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
        st.caption(f"08 · {method} · Reference {paths['reference']:.7g} bp · H = {state.passage_steps} {unit} · "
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
        st.caption("For simulated horizons, confirm this spread and run 08 through the quote date.")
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
            st.caption("Nonlinear convergence requires a simulated forecast covering this horizon on 07.")
            return
        change = state.forecast["path"][0][steps-1] - sample.iloc[-1]
    else:
        change = models.forecast_moments(sample, fit, steps)[0][-1] - sample.iloc[-1]
    cost = state.get("cost")
    costs = f"Round-trip cost {2*cost*scale:,.2f}" if cost is not None else "Enter a one-way cost on 07"
    st.caption(f"Ideal spread at this horizon · {currency} · Expected gross convergence "
               f"{side*scale*change:+,.2f} · {costs}. "
               "Carry is separate from the annual input on 07 and 09.")


def bond_section(series, weights, vectors, currency, *, confirmed=False):
    with st.expander("Bond Selection & Carry", state.get("bond_open", False),
                     key="open_bonds", on_change="rerun") as panel:
        state.bond_open = panel.open
        if not panel.open:
            return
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
    frame = pd.DataFrame({"Mean": level, "−2 SD": level - width, "+2 SD": level + width})
    panel = state.panel
    st.subheader("Conditional path")
    if series.index[-1] == panel["levels"].index[-1] and not panel["later"].empty:
        try:
            observed = pca.observed_path(panel, state.basis, state.confirmed, n)
        except ValueError as exc:
            st.caption(f"Observed path unavailable · {exc}")
            observed = pd.Series(dtype=float)
        if not observed.empty and st.checkbox("Overlay later observations", key="pc_overlay"):
            frame["Observed"] = observed
            frame.loc[0, "Observed"] = level[0]
            st.caption("Entry weights and model frozen. Gaps mark periods without matched quotes. "
                       "Daily steps use weekdays unless weekend observations are present.")
    figure = diagnostics.conditional_path(frame, observation_unit(series), series.attrs["unit"])
    pca_chart(figure, "Conditional mean and two standard deviation bands from the selected sample end", 335)
    st.caption("Bands show conditional dispersion at each horizon. A move to equilibrium, the expected "
               "change by a date and a strategy with exits are different quantities.")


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
                details.warning(str(exc))
        samples = state.get("ou_draws")

    ratios = models.trade_ratios(values, steps, data.FREQUENCIES[frequency], side, carry, cost) if side else {}
    with output:
        if is_pca:
            forecast_path(series, fit)
        st.subheader("Unconditional and conditional densities")
        if curves:
            try:
                figure = diagnostics.densities(curves, x, unit)
                st.echarts_chart(figure, height=405, theme=None,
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
               "Page 09 keeps the order of the two inputs.")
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
            selected = st.selectbox("Show barrier", ["All levels", *names], key="passage_level",
                                    format_func=lambda b: names.get(b, b), persist_state="session")
        curves = {names[b]: stats for b, stats in results.items() if selected in ("All levels", b)}
        figure = diagnostics.passage_chart(curves, horizon, clock, view == "Cumulative probability")
        if figure is not None:
            st.echarts_chart(figure, height=365, theme=None,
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
    if (is_pca and state.panel["market"] == "Yield curve" and not state.confirmed["external"]
            and series.index[-1] == state.panel["levels"].index[-1]):
        st.button("Bond Selection & Carry", on_click=state.update, kwargs={"page": "hedge", "open_bonds": True})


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
    if on_sources:
        panel = pca_sources()
        if panel is None or panel["identity"] != state.get("panel", {}).get("identity"):
            reset_panel()
            if panel is not None:
                try:
                    state.basis = pca.fit(panel["window"], panel["mode"] == "Changes")
                except ValueError as exc:
                    st.warning(str(exc))
                    return None
        if panel is not None:
            state.panel = panel
            st.button("Inspect factors", on_click=state.update, kwargs={"page": "factors"})
    elif "panel" in state and files_changed(state.panel["digests"]):
        state.page = "sources"
        st.rerun()
    if "confirmed" in state:
        confirmed = state.confirmed
        external = confirmed["external"]
        if external and page != "hedge" and files_changed(external["digests"]):
            state.page = "hedge"
            st.rerun()
        inputs.append(("PCA", confirmed["identity"]))
        if page == "spread" or page in RESEARCH:
            st.caption(confirmed["summary"])
        return confirmed["series"]
    return None


def construction_notes(sample):
    if sample is not None and sample.index[-1] < state.panel["levels"].index[-1]:
        st.warning("Retrospective analysis using later weights. For an earlier decision, change As of "
                   "on Sources and confirm the recalculated position.")
    if page == "spread":
        st.caption("Choosing dates and estimating weights on these data affects test inference. "
                   "Eligibility establishes neither cointegration nor future profitability.")
        if state.confirmed["external"]:
            st.caption("Ordinary ADF reference distributions on estimated residuals do not give a formal "
                       "Engle–Granger test.")
    elif page == "precision":
        st.caption("Conditional on the fixed position and selected sample. PCA and leg selection uncertainty "
                   "are excluded.")


def show_panel(panel):
    if not panel:
        st.info("Select a common panel on Sources.")
        return
    levels = panel["levels"]
    if page == "individual":
        name = st.selectbox("Series", list(levels), key="pc_individual", persist_state="session")
        show_history(describe_position(levels[name].copy(), panel))
    elif page == "spread":
        st.info("Choose a position on Hedge Ratios & Exposure and confirm it with Use this spread.")
    else:
        basis = state.basis
        st.caption(f"{panel['market']} · {panel['mode']} · {panel['unit']} · {panel['frequency'] or 'Frequency unknown'} "
                   f"· PCA window {period(panel['window'])}")
        if basis["changes"]:
            st.caption(f"{len(basis['x']):,} changes between successive observations, dated by the second quote.")
        if basis["tied"]:
            st.warning("Tied factors · " + ", ".join(basis["tied"]) + ". Only their joint space is identified.")
        if not data.regular(panel["window"].index, panel["frequency"]):
            st.caption("Irregular intervals · " + ("Each interval counts as one step." if panel["equal_time"]
                       else "For time calculations, check the frequency and gaps on Sources."))
        try:
            {"factors": show_factors, "maturities": show_residuals, "hedge": show_hedge}[page](panel, basis)
        except ValueError as exc:
            st.warning(str(exc))


st.set_page_config(page_title="Relative Value · PCA & Mean Reversion", layout="wide")
page = state.setdefault("page", "sources")
on_sources = page == "sources"
is_pca = state.get("construction") == "PCA"
with st.container(width=1050):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.title(PAGES[page][3:] if page in PAGES else pca_title(page))
        if on_sources:
            st.button("Refresh files", icon=":material/refresh:")
    if on_sources:
        st.radio("Construction", ["Direct", "PCA"], horizontal=True, key="construction",
                 persist_state="session", on_change=reset_panel)
    inputs = []
    if is_pca:
        full = load_pca()
        series = [full]
    else:
        try:
            series, full = load_series()
        except (OSError, ValueError) as exc:
            st.error(str(exc))
            stop()

    if full is None:
        if not is_pca:
            reset_source()
        sample, reason = None, "Select a valid spread."
    else:
        sample, reason = screen(series, full)
        if is_pca and (page == "spread" or page in RESEARCH):
            construction_notes(sample)
    if page in RESEARCH and reason:
        state.page = "sources" if full is None else "spread"
        st.rerun()
    sidebar(sample, locked=reason is not None)

    if is_pca and (page in PCA_PAGES or page == "individual" or (page == "spread" and full is None)):
        show_panel(state.get("panel"))
    elif page == "individual":
        show_individual(series)
    elif page in ("diagnostics", "estimation"):
        show_diagnostics(sample, not is_pca and len(series) == 2)
    elif page in FIT_PAGES:
        require_fit()
        views = {"precision": show_precision, "distributions": show_distributions,
                 "passage": show_passage, "execution": show_execution}
        views[page](sample)
