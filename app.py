"""Chapter 2 · From local observations to precision of the estimates."""

import pandas as pd
import streamlit as st

import data
import diagnostics
import models


PAGES = {
    "sources": "Sources & Dates",
    "individual": "Individual Series",
    "spread": "Spread",
    "diagnostics": "Diagnostics for Model Selection",
    "estimation": "Model Specification & Estimation",
    "precision": "Precision of the Estimates",
}
OU = "Ornstein–Uhlenbeck"
NONPARAMETRIC = "Nonparametric"
PARAMETER_LABELS = ("Long-run mean", "Speed of mean reversion", "Instantaneous volatility", "Half-life")
state = st.session_state
parse = st.cache_data(show_spinner=False)(data.parse_csv)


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
                st.info("Select a CSV on Sources & Dates.")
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
                    st.info(f"Select Series {side} on Sources & Dates.")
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
                    st.info(f"Clarify the format of {file.name} on Sources & Dates.")
                stop()
            settings[exc.field] = value


def select_dates(series):
    """Apply the same calendar bounds to both histories before aligning or differencing."""
    first = min(s.index[0] for s in series).date()
    last = max(s.index[-1] for s in series).date()
    sources = [(s.attrs["source"], s.name) for s in series]
    key = f"dates:{sources}:{first}:{last}"
    if on_sources:
        dates = st.date_input(
            "Date range (optional)", [], min_value=first, max_value=last, format="YYYY-MM-DD",
            key=key, persist_state="session", width=320, quick_select_options=False,
            help=f"Both dates are included. Clear the range to use the full history from {first} to {last}.",
        )
    else:
        dates = state.get(key, ())
    inputs.append(dates)
    if not dates:
        return series
    if len(dates) < 2:
        st.info("Select an end date on Sources & Dates or clear the range for the full history.")
        stop()

    return [data.date_span(s, *dates) for s in series]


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
    series = select_dates(series)
    missing = [s.name for s in series if s.empty]
    if missing:
        st.info(f"No observations for {' and '.join(missing)} in this date range.")
    elif valid:
        if len(series) == 1:
            return series, series[0]
        try:
            return series, data.spread(*series)
        except ValueError as exc:
            st.warning(str(exc))
    return series, None


def clear_fit():
    state.pop("fit", None)
    state.pop("simulation", None)


def stop():
    clear_fit()
    sidebar(None, False)
    st.stop()


def period(series):
    dates = f"{series.index[0]:%Y-%m-%d} to {series.index[-1]:%Y-%m-%d}"
    return f"{dates} · {len(series):,} observation{'s' if len(series) != 1 else ''}"


def sidebar(series, paired):
    short = {"diagnostics": "Diagnostics", "estimation": "Specification & Estimation", "precision": "Precision"}
    with st.sidebar:
        for i, (key, title) in enumerate(PAGES.items(), 1):
            if key == "sources":
                st.subheader("Data")
            if key == "diagnostics":
                st.subheader("Mean Reversion")
            st.button(f"{i:02} {short.get(key, title)}", key=key, width="stretch",
                      type="primary" if page == key else "tertiary", disabled=key == "spread" and not paired,
                      on_click=state.update, kwargs={"page": key})
        if series is not None:
            st.divider()
            st.text(f"{series.name} ({series.attrs['unit']})")
            st.caption(period(series))
            st.caption("Observation time assumes one step per retained observation, regardless of calendar gaps.")


def show_history(series):
    if series.empty:
        return
    st.subheader(series.name)
    description = period(series)
    if len(series) > 1:
        gaps = series.index.to_series().diff().dt.days
        description += f" · Days between observations · Min {gaps.min():g}   Max {gaps.max():g}"
    st.caption(description)
    for figure, line in diagnostics.history(series):
        st.echarts_chart(figure, height=315, theme=None, alt=figure["yAxis"]["name"] + " by date")
        st.text(line)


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


def show_spread(series, x, y):
    x, y = x.loc[series.index], y.loc[series.index]
    r = x.corr(y) if x.nunique() > 1 and y.nunique() > 1 else None
    correlation = "—" if pd.isna(r) else f"{r:.4f}"
    st.text(f"Pearson correlation of X and Y levels on common dates · {correlation}")
    show_history(series)


def show_parameters(series, summary=None):
    unit = series.attrs["unit"]
    values = pd.DataFrame({
        "Parameter": PARAMETER_LABELS,
        "Symbol": ["μ", "k", "σ", "t½"],
        "Unit": [unit, "per observation", f"{diagnostics.change_unit(series)} per √observation", "observations"],
        "Estimate": [state.fit[key] for key in models.PARAMETERS],
    })
    if summary is not None:
        values[["Bootstrap SE", "2.5% quantile", "97.5% quantile"]] = summary
    numbers = {col: st.column_config.NumberColumn(format="%.6g") for col in values.columns[3:]}
    st.dataframe(values, hide_index=True, column_config=numbers, alt="OU estimates in observation time")
    return values


def select_model():
    with st.container(horizontal=True, vertical_alignment="bottom"):
        model = st.selectbox("Select model", [OU, NONPARAMETRIC], index=None, key="model", width=320,
                             persist_state="session", on_change=clear_fit)
        estimate = st.button("Estimate", key="estimate", disabled=model is None)
    if model == OU:
        st.latex(r"dS_t=k(\mu-S_t)\,dt+\sigma\,dW_t")
    elif model == NONPARAMETRIC:
        st.latex(r"f(x)\approx\overline{d}_i,\qquad g(x)\approx s_i,\qquad x\in\mathrm{bucket}\ i")
    return model if estimate else None


def show_estimate(series, requested):
    if requested is not None:
        clear_fit()
        try:
            state.fit = models.fit_ou(series) if requested == OU else NONPARAMETRIC
        except ValueError as exc:
            st.warning(str(exc))
    if "fit" not in state:
        return
    if state.fit == NONPARAMETRIC:
        st.caption("Segments and diamonds use the same observations. "
                   "Their agreement gives no independent evidence of fit.")
    else:
        show_parameters(series)
        st.caption("Exact conditional maximum likelihood. Blue lines show one-step moments at each starting level. "
                   "Diamonds summarize changes within each interval.")
    return state.fit


def show_diagnostics(series, paired):
    model = select_model() if page == "estimation" else None
    if page == "diagnostics":
        st.number_input("Number of buckets", 1, 1000, 10, key="buckets", width=200, persist_state="session")
    try:
        table = diagnostics.buckets(series, state.get("buckets", 10))
    except ValueError as exc:
        st.warning(str(exc))
        return
    overlay = show_estimate(series, model) if page == "estimation" else None
    for figure, caption in diagnostics.estimates(series, table, paired, overlay):
        st.echarts_chart(figure, height=335, theme=None, alt=figure["yAxis"]["name"] + " by starting level")
        st.caption(caption)
    if page == "diagnostics" or overlay == NONPARAMETRIC:
        with st.expander("Bucket estimates"):
            st.caption(f"Levels in {series.attrs['unit']} · Changes in {diagnostics.change_unit(series)} · "
                       "Shared boundaries belong to the lower interval.")
            values = table.reset_index()[["lower", "upper", "level", "count", "drift", "diffusion"]]
            values.columns = ["Lower bound", "Upper bound", "Midpoint", "Observations", "Mean change", "Std. dev."]
            st.dataframe(values, hide_index=True, placeholder="—",
                         alt="Subsequent changes by starting interval, including empty buckets")


def show_precision(series):
    if not isinstance(state.get("fit"), dict):
        st.info("Precision requires a valid Ornstein–Uhlenbeck estimate on page 05.")
        return
    with st.container(horizontal=True, vertical_alignment="bottom"):
        count = st.number_input("Number of simulations", min_value=1, value=10_000, key="simulations",
                                width=220, persist_state="session", on_change=state.pop, args=("simulation", None))
        run = st.button("Run Monte Carlo", key="run")
    st.caption("This measures estimation uncertainty assuming the fitted OU process. "
               "It does not measure forecast risk or test the model.")
    if run:
        with st.spinner("Simulating and refitting OU histories…"):
            state.simulation = models.precision(series, state.fit, count)
    if "simulation" not in state:
        return
    result = state.simulation
    valid = len(result["refits"])
    st.text(f"{valid:,} valid refits · {result['attempted']:,} attempted · Seed {result['seed']}")
    if valid < result["attempted"]:
        st.warning("Some fits failed. Summaries condition on valid refits and may be biased.")
    if result["summary"] is None:
        st.info("At least two valid refits are needed to summarize precision.")
        return
    st.caption("Bootstrap SE and quantiles describe the refitted estimates. SE is their sample standard deviation.")
    values = show_parameters(series, result["summary"])
    label = st.selectbox("Parameter", PARAMETER_LABELS, key="parameter", persist_state="session", width=320)
    i = PARAMETER_LABELS.index(label)
    axis = f"{label} ({values.Unit[i]})"
    figure = diagnostics.histogram(result["refits"][:, i], values.Estimate[i], axis)
    st.echarts_chart(figure, height=325, theme=None, alt=f"Refitted {label.lower()} with the observed estimate marked")


st.set_page_config(page_title="Chapter 2 · Mean Reversion", layout="wide")
page = state.setdefault("page", "sources")
on_sources = page == "sources"
with st.container(width=1050):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.title(PAGES[page])
        if on_sources:
            st.button("Refresh files", icon=":material/refresh:")
    inputs = []  # Ordered file digests, columns, units, parsing choices and date bounds.
    try:
        series, active = load_series()
    except (OSError, ValueError) as exc:
        st.error(str(exc))
        stop()
    if inputs != state.get("inputs"):
        state.pop("selected_leg", None)
        clear_fit()
        state.inputs = inputs
    elif active is None:
        clear_fit()
    paired = len(series) == 2
    sidebar(active, paired)

    if page == "individual":
        show_individual(series)
    elif active is None:
        st.stop()
    elif page == "spread" and paired:
        show_spread(active, *series)
    elif page in ("diagnostics", "estimation"):
        show_diagnostics(active, paired)
    elif page == "precision":
        show_precision(active)
