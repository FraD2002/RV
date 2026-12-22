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
NONPARAMETRIC = "Nonparametric"
MODELS = {
    1: "1 · Linear drift, constant variance (Ornstein–Uhlenbeck)",
    2: "2 · Linear drift, quadratic variance",
    3: "3 · Cubic drift, constant variance",
    4: "4 · Cubic drift, quadratic variance",
    NONPARAMETRIC: NONPARAMETRIC,
}
PERIODS = {"Daily": "trading days", "Weekly": "weeks", "Monthly": "months", "Quarterly": "quarters", "Annual": "years"}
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


def clear_results():
    state.pop("results", None)
    state.pop("simulation", None)


def select_frequency(series):
    inferred = series.attrs["frequency"] or None
    if on_sources:
        st.selectbox("Data frequency", list(data.FREQUENCIES), index=None, key="frequency",
                     persist_state="session", placeholder="Choose a frequency", width=250,
                     on_change=clear_results, help="Applies to the retained series or aligned spread.")
        if not inferred:
            st.info("The schedule is unclear. Treating irregular observations as equally spaced is an assumption.")
        if data.has_gaps(series.index, state.frequency):
            st.caption("Some periods have no observations. Holidays may explain gaps. No quotes were added.")
    series.attrs["frequency"] = state.frequency or ""


def stop():
    clear_results()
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
            if state.frequency:
                steps = data.FREQUENCIES[state.frequency]
                st.caption(f"{state.frequency} · {steps} step{'s' if steps != 1 else ''} per year")
            st.caption("Each retained transition counts as one step, regardless of calendar gaps.")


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


def show_parameters(series, fit, summary=None):
    unit, change = series.attrs["unit"], diagnostics.change_unit(series)
    cubic, quadratic = "a" in fit, fit.get("q", 0) > 0
    labels = {
        "mu": ("Drift equilibrium" if cubic else "Long-run mean", "μ", unit),
        "k": ("Linear drift coefficient" if cubic else "Speed of mean reversion", "k", "per year"),
        "a": ("Cubic drift coefficient", "a", f"1/({unit}² · year)"),
        "sigma": ("Minimum diffusion" if quadratic else "Instantaneous volatility",
                  "σ₀" if quadratic else "σ", f"{change} per √year"),
        "q": ("Quadratic variance coefficient", "q", "per year"),
        "c": ("Location of minimum variance", "c", unit),
        "half_life": ("Half-life", "t½", PERIODS[state.frequency]),
        "half_life_years": ("Half-life", "t½", "years"),
    }
    periods = data.FREQUENCIES[state.frequency]
    estimates = models.annualize(fit, periods)
    values = pd.DataFrame([(*labels[key], estimate) for key, estimate in estimates.items()],
                          index=list(estimates), columns=["Parameter", "Symbol", "Unit", "Estimate"])
    if summary is not None:
        stats = models.annualize(dict(zip(models.PARAMETERS, summary)), periods)
        values[["Bootstrap SE", "2.5% quantile", "97.5% quantile"]] = pd.DataFrame(stats).T
    numbers = {col: st.column_config.NumberColumn(format="%.6g") for col in values.columns[3:]}
    st.dataframe(values, hide_index=True, column_config=numbers, alt="Annualized model estimates and units")
    return values


def select_model(series):
    with st.container(horizontal=True, vertical_alignment="bottom"):
        if st.button("Estimate parametric models", key="estimate", type="primary", disabled=not state.frequency):
            clear_results()
            with st.spinner("Estimating four specifications…"):
                state.results = models.fit_all(series)
        fits, errors = state.get("results", ({}, {}))
        model = st.selectbox("Select model", list(MODELS), index=None, key="model", persist_state="session",
                             format_func=lambda key: MODELS[key] + (" · Failed" if key in errors else ""))
    if not state.frequency:
        st.info("Choose Data frequency on Sources & Dates before estimating annualized models.")
    if errors:
        st.caption("  \n".join(f"Model {key} failed · {reason}" for key, reason in errors.items()))
    if model is not None:
        show_estimate(series, model, fits.get(model))
    return model, fits


def show_estimate(series, model, fit):
    if model == NONPARAMETRIC:
        st.latex(r"f(x)\approx\overline{d}_i,\qquad g(x)\approx s_i,\qquad x\in\mathrm{bucket}\ i")
        st.caption("Segments and diamonds use the same observations. Their agreement gives no independent evidence of fit.")
        return
    cubic = model in (3, 4) and (fit is None or fit["a"] > 0)
    quadratic = model in (2, 4) and (fit is None or fit["q"] > 0)
    drift = r"(kz+az^3)" if cubic else "kz"
    diffusion = r"\sqrt{\sigma_0^2+q(S_t-c)^2}" if quadratic else r"\sigma"
    st.latex(rf"dS_t={drift}\,dt+{diffusion}\,dW_t,\qquad z=\mu-S_t")
    if model == 1:
        st.caption("Exact conditional maximum likelihood with exact one-step moments.")
    else:
        st.caption("Gaussian PMLE uses a short-step approximation. Coarse observations or rapidly varying "
                   "coefficients can reduce accuracy.")
    if fit is None:
        return
    if fit.get("a") == 0:
        st.caption("The fitted drift is linear (a = 0).")
    if fit.get("q") == 0:
        st.caption("The fitted diffusion is constant (q = 0). Its minimum location is unidentified.")
    if model == 2 and 2 * fit["k"] <= fit["q"]:
        st.warning("The fitted process has no finite stationary variance because 2k ≤ q.")
    st.subheader("Model Summary")
    show_parameters(series, fit)
    st.caption("Curves condition on a starting level. Diamonds summarize changes within each interval. "
               "Annualized instantaneous volatility differs from the standard deviation of a one-year change.")


def show_diagnostics(series, paired):
    model, fits = None, {}
    if page == "diagnostics":
        st.number_input("Number of buckets", 1, 1000, 10, key="buckets", width=200, persist_state="session")
    else:
        model, fits = select_model(series)
    try:
        table = diagnostics.buckets(series, state.get("buckets", 10))
    except ValueError as exc:
        st.warning(str(exc))
        return
    for figure, caption in diagnostics.estimates(series, table, paired, model, fits):
        st.echarts_chart(figure, height=335, theme=None, alt=figure["yAxis"]["name"] + " by starting level")
        st.caption(caption)
    if page == "diagnostics" or model == NONPARAMETRIC:
        with st.expander("Bucket estimates"):
            st.caption(f"Levels in {series.attrs['unit']} · Changes in {diagnostics.change_unit(series)} · "
                       "Shared boundaries belong to the lower interval.")
            values = table.reset_index()[["lower", "upper", "level", "count", "drift", "diffusion"]]
            values.columns = ["Lower bound", "Upper bound", "Midpoint", "Observations", "Mean change", "Std. dev."]
            st.dataframe(values, hide_index=True, placeholder="—",
                         alt="Subsequent changes by starting interval, including empty buckets")


def show_precision(series):
    fits, _ = state.get("results", ({}, {}))
    if state.get("model") != 1 or 1 not in fits:
        st.info("Estimate the parametric models and select a valid Ornstein–Uhlenbeck fit on page 05.")
        return
    with st.container(horizontal=True, vertical_alignment="bottom"):
        count = st.number_input("Number of simulations", min_value=1, value=10_000, key="simulations",
                                width=220, persist_state="session", on_change=state.pop, args=("simulation", None))
        run = st.button("Run Monte Carlo", key="run")
    st.caption("This measures estimation uncertainty assuming the fitted OU process. "
               "It does not measure forecast risk or test the model.")
    if run:
        with st.spinner("Simulating and refitting OU histories…"):
            state.simulation = models.precision(series, fits[1], count)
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
    values = show_parameters(series, fits[1], result["summary"])
    samples = models.annualize(dict(zip(models.PARAMETERS, result["refits"].T)), data.FREQUENCIES[state.frequency])
    labels = values.Parameter + " (" + values.Unit + ")"
    key = st.selectbox("Parameter", list(labels.index), format_func=labels.get,
                       key="parameter", persist_state="session", width=420)
    figure = diagnostics.histogram(samples[key], values.Estimate[key], labels[key])
    st.echarts_chart(figure, height=325, theme=None, alt=f"Refitted {labels[key]} with the observed estimate marked")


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
    if active is None or inputs != state.get("inputs"):
        clear_results()
        state.inputs = inputs if active is not None else None
        if active is not None:
            state.pop("selected_leg", None)
            state.frequency = active.attrs["frequency"] or None
    if active is not None:
        select_frequency(active)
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
