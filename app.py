"""Chapter 2 · From local observations to execution strategies."""

import math

import numpy as np

import pandas as pd
import streamlit as st

import breaks
import data
import diagnostics
import execution
import models


PAGES = {
    "sources": "Sources",
    "individual": "Individual Series",
    "spread": "Spread",
    "diagnostics": "Diagnostics for Model Selection",
    "estimation": "Model Specification & Estimation",
    "precision": "Precision of the Estimates",
    "distributions": "Conditional Distributions",
    "passage": "First Passage Times",
    "execution": "Execution Strategies",
}
RESEARCH = set(PAGES) - {"sources", "individual", "spread"}
FIT_REQUIRED = "Fit a model on page 05 first."
VIEWS = ("Observed and fitted changes", "Drift and diffusion")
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
    state.pop("inspect_rule", None)


def clear_passage():
    state.pop("passage_result", None)
    clear_execution()


def reset_reference():
    state.pop("passage_target", None)
    clear_passage()


def clear_forecast():
    state.pop("forecast", None)
    state.pop("ou_draws", None)
    if state.pop("use_stationary", False):
        reset_reference()


def clear_derived():
    for key in ("fit", "benchmark", "simulation", "simulations", "parameter", "refit_seed",
                "forecast", "forward_count", "forward_seed", "ou_draws", "detail_horizon", "use_stationary",
                "passage_result", "passage_target", "passage_stop", "passage_view", "passage_count",
                "passage_seed", "passage_steps", "passage_grid", "passage_level", "passage_direction",
                "passage_probability", "passage_from", "passage_to", "side", "carry", "cost", "size_cap",
                "drawdown_limit", "tolerance", "execution_result", "inspect_rule"):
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


def sidebar(series, locked):
    short = {"diagnostics": "Diagnostics", "estimation": "Specification & Estimation", "precision": "Precision"}
    with st.sidebar:
        for i, (key, title) in enumerate(PAGES.items(), 1):
            if key == "sources":
                st.subheader("Data")
            if key == "diagnostics":
                st.subheader("Mean Reversion")
            disabled = locked and key in RESEARCH
            st.button(f"{i:02} {short.get(key, title)}", key=key, width="stretch", disabled=disabled,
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
    st.text(f"FAIL · {reason}" if reason else "PASS · Continue to Diagnostics")
    with st.expander("First differences"):
        changes = show_changes(sample)
        differences = selected_tests(changes, differences=True)
        show_stationarity(differences, "First differences")
        support, explanation = diagnostics.joint_stationarity(*differences)
        st.caption(explanation)
        st.subheader("Order of integration")
        st.text(diagnostics.integration_order(evidence, support))
    if len(series) == 2:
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
        state.pop("frequency", None)
        state.bounds = bounds
    tests = (None, None)
    if sample is not None:
        select_frequency(sample)
        tests = selected_tests(sample)
    evidence, reason = diagnostics.stationarity_gate(tests, state.splits, bounds)
    if changed or reason:
        clear_results()
    if history is not None:
        with history:
            show_full(full, state.periods, sample)
        if sample is not None:
            show_sample(series, sample, tests, evidence, reason)
    return sample, reason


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
            "m": ("Long-run mean" if mean == "linear" else "Zero-drift level", "m", unit),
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
        result = state.selection
        if not result["provisional"] and result["winner"] is not None:
            state.fit = result["ou"] if models.is_ou(result["winner"]) else result["winner"]
    if "selection" not in state:
        st.caption("Estimation starts with the exact Ornstein–Uhlenbeck (OU) benchmark.")
        return None, None

    result = state.selection
    fit = result["winner"]
    if fit is None:
        st.warning(result["warning"])
        return None, None
    if models.is_ou(fit):
        st.subheader("Ornstein–Uhlenbeck")
        st.latex(r"dS_t=\kappa(\mu-S_t)\,dt+\sigma\,dW_t")
        st.caption("Exact conditional maximum likelihood")
    else:
        show_discrete(fit)
    if result["warning"]:
        st.warning(result["warning"])
    if not models.is_ou(fit):
        show_parameters(series, fit)
        return fit, None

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
        if result["variance_notes"]:
            st.caption(" ".join(result["variance_notes"]) + " Negative changes favour the added terms for the "
                       "selected mean and innovations. The comparisons use GARCH versus constant variance, "
                       "then GARCH with a level effect versus GARCH alone.")
        st.caption("Lower BIC ranks higher in sample. Δ BIC measures the gap from the best comparable fit. "
                   "The staged search can miss the overall minimum. Boundary estimates and nonlinear terms "
                   "complicate interpretation. Predictive performance has not been tested.")
        if result["winner"] is not None:
            fit = result["winner"]
            st.echarts_chart(diagnostics.distance_chart(series, fit), height=310, theme=None,
                             alt="Next change versus distance to the reference, with fitted expected change")
            if fit["mean"] == "linear":
                st.caption(f"The slope is 1 − r = {1 - fit['params']['r0']:.6g} per observation.")
            else:
                st.caption("The zero-drift level need not equal the stationary mean.")


def require_fit():
    if "selection" not in state:
        st.info(FIT_REQUIRED)
        st.stop()
    result = state.selection
    winner = result["winner"]
    if result["warning"]:
        st.warning("Page 05 · " + result["warning"])
    if winner is None:
        if result["ou"] is None:
            st.stop()
        if "fit" not in state and not st.button("Use OU benchmark", key="use_ou"):
            st.stop()
        state.benchmark = True
    elif not models.is_ou(winner):
        model = st.selectbox("Active model", ["Selected model", "OU benchmark"],
                             index=None if result["provisional"] else 0,
                             placeholder="Choose a model for exploration", key="active_model",
                             width=320, persist_state="session", on_change=clear_derived)
        if model is None:
            st.info("Explicitly choose a model to continue with exploratory calculations.")
            st.stop()
        if model == "OU benchmark":
            state.benchmark = True
    elif result["provisional"] and "fit" not in state:
        if not st.button("Use provisional OU for exploration", key="explore"):
            st.stop()
    if state.get("benchmark"):
        state.fit = result["ou"]
        st.subheader("OU benchmark")
    else:
        if "fit" not in state:
            state.fit = result["ou"] if models.is_ou(winner) else winner
        if "params" in state.fit:
            st.caption("Discrete time · " + model_name(state.fit))
        else:
            st.caption("Ornstein–Uhlenbeck · Continuous time")


def reference_input():
    m = models.reference(state.fit)
    stationary = state.get("forecast", {}).get("stationary", {}).get("mean")
    if state.fit.get("mean", "linear") != "linear" and stationary is not None:
        if st.checkbox(f"Use simulated stationary mean ({stationary:.6g}) as reference", key="use_stationary",
                       persist_state="session", on_change=reset_reference):
            return stationary
    return m


def barrier_inputs(series, reference):
    unit, x = series.attrs["unit"], series.iloc[-1]
    settings: dict = dict(format="%.12g", persist_state="session", on_change=clear_passage)
    with st.container(horizontal=True):
        target = st.number_input(f"Target level ({unit})", value=float(x + .5 * (reference - x)),
                                 key="passage_target", **settings)
        stop = st.number_input(f"Stop loss (optional) · {unit}", value=None, key="passage_stop", **settings)
    return target, stop


def monitoring_inputs(series):
    year = data.FREQUENCIES[series.attrs["frequency"]]
    with st.container(horizontal=True):
        steps = st.number_input(f"Maximum horizon ({observation_unit(series)})", 1, value=year,
                                key="passage_steps", on_change=clear_passage, persist_state="session")
        count = st.number_input("Paths", 2, value=10_000, key="passage_count",
                                on_change=clear_passage, persist_state="session")
        seed = st.number_input("Seed", 0, value=42, key="passage_seed",
                               on_change=clear_passage, persist_state="session")
    return steps, count, seed


def trade_direction(series):
    if state.get("side"):
        return 1 if state.side == "Long" else -1
    gap = models.reference(state.fit) - series.iloc[-1]
    return (1 if gap > 0 else -1) if gap else None


def reset_side():
    state.pop("carry", None)
    state.pop("cost", None)
    clear_execution()


def trade_inputs(series):
    unit = diagnostics.change_unit(series)
    with st.container(horizontal=True):
        st.selectbox("Direction", ["Long", "Short"], index=None, placeholder="Toward the reference",
                     key="side", on_change=reset_side, persist_state="session")
        carry = st.number_input(f"Annual net carry ({unit})", value=None, key="carry", format="%.6g",
                                on_change=clear_execution, persist_state="session")
        cost = st.number_input(f"One-way cost per unit ({unit})", min_value=0., value=None, key="cost",
                               format="%.6g", on_change=clear_execution, persist_state="session")
    st.caption("Enter signed carry for the chosen side including rolldown and pull-to-par net of financing. "
               "Blank inputs are excluded. Results are in spread units. Portfolio Sharpe requires exposures "
               "and covariances.")
    return trade_direction(series), carry, cost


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


def show_precision(series):
    discrete = "params" in state.fit
    st.caption("How much would estimates vary across new histories of the same length and fitted family?")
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


def horizons(frequency, discrete=False):
    """Omit shorter-than-one-step dates and deduplicate rounded discrete horizons."""
    year = data.FREQUENCIES[frequency]
    week = 5 if frequency == "Daily" else year / 52
    month = year / 12
    dates = {"1W": week, "2W": 2 * week, "1M": month, "2M": 2 * month,
             "3M": 3 * month, "6M": 6 * month, "9M": 9 * month, "1Y": year}
    if not discrete:
        return dates
    rounded = {round(j): name for name, j in dates.items() if j >= 1}
    return {name: n for n, name in rounded.items()}


def show_distributions(series):
    frequency, unit = series.attrs["frequency"], series.attrs["unit"]
    fit, x = state.fit, series.iloc[-1]
    discrete = "params" in fit
    dates = horizons(frequency, discrete)
    steps = list(dates.values())
    m = models.reference(fit)
    reference = "Long-run mean" if fit.get("mean", "linear") == "linear" else "Zero-drift level"
    suffix = "%" if unit == "%" else f" {unit}"
    status = "OU benchmark" if state.get("benchmark") else (
        "Provisional" if state.selection["provisional"] else "Selected model")
    st.text(f"{series.index[-1]:%Y-%m-%d} · Current {x:.6g}{suffix} · {reference} {m:.6g}{suffix} · {status}")
    if frequency == "Daily":
        st.caption("Daily convention · 5 observations per week, 21 per month and 252 per year.")
    elif discrete:
        st.caption("Whole observations · " + " · ".join(f"{name} = {n}" for name, n in dates.items()))
    elif min(steps) < 1:
        st.caption("Horizons shorter than one observation interval rely on the assumed OU dynamics between observations.")
    run = discrete and st.button("Simulate forecasts", key="run_forecast", type="primary")
    output = st.container()
    details = st.expander("Simulation, density details and trade assumptions")
    with details:
        side, carry, cost = trade_inputs(series)
        with st.container(horizontal=True):
            count = st.number_input("Paths", 2, value=10_000, key="forward_count",
                                    persist_state="session", on_change=clear_forecast)
            seed = st.number_input("Seed", 0, value=42, key="forward_seed",
                                   persist_state="session", on_change=clear_forecast)
    if run:
        clear_forecast()
        try:
            with st.spinner("Simulating all horizons and checking the stationary law…"):
                state.forecast = models.forecast(series, fit, steps, count, seed)
        except (ValueError, ArithmeticError) as exc:
            st.warning(str(exc))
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
            output.caption(f"Simulated stationary mean {stationary['mean']:.6g}{suffix}.")
        else:
            output.caption("Stationary density unavailable. " + (stationary["reason"] or "Insufficient dispersion."))
        method = "Exact linear moments" if fit["mean"] == "linear" else "Simulated multi-step moments"
        output.caption(f"{method} · {count:,} paths · Exact one-step law and simulated multi-step laws.")
        samples = forecast["samples"]
        with details:
            length = stationary["window"]
            budget = f"Requested window length {length:,} steps." if length else ""
            st.caption("The stationary check uses 64 independent chains started in two groups. After one burn-in "
                       "window it compares two late windows and both groups. "
                       "Mean, SD and 10th, 50th and 90th percentiles must agree within 0.2 pooled SD. "
                       f"Linear means and SDs also face an exact check. The limit is 32,768 steps per window. {budget}")
            uncertainty = {"Horizon": list(dates), "MC SE of simulated mean": forecast["se"]}
            for name, event in (("Increase", samples > x), ("Decrease", samples < x)):
                low, high = models.binomial_interval(event.sum(axis=0), count)
                uncertainty[name + " · 95%"] = [f"{a:.2%} – {b:.2%}" for a, b in zip(low, high)]
            st.dataframe(pd.DataFrame(uncertainty), hide_index=True,
                         alt="Monte Carlo uncertainty for simulated means and event rates")
            st.caption("Wilson intervals describe simulated event rates. Simulation error is separate from predictive "
                       "spread volatility and parameter uncertainty. One-step table values are exact.")
    else:
        try:
            values, variance = models.conditional_distributions(fit, x, steps)
        except ValueError as exc:
            st.warning(str(exc))
            return
        curves = dict(zip(dates, zip(values["mean"], values["sd"])))
        curves["Unconditional"] = (m, math.sqrt(variance))
        output.caption("Exact Gaussian transitions and stationary law.")
        if details.button("Draw terminal samples", key="draw_ou"):
            try:
                state.ou_draws = models.terminal_draws(values, count, seed)
            except ValueError as exc:
                details.warning(str(exc))
        samples = state.get("ou_draws")

    ratios = models.trade_ratios(values, steps, data.FREQUENCIES[frequency], side, carry, cost)
    with output:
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
        if x == m:
            st.text(f"Current level equals the estimated {reference.lower()}. No convergence signal.")
        if side is not None:
            label = "Long" if side == 1 else "Short"
            note = "toward the reference" if side * (m-x) > 0 else "chosen direction"
            st.text(f"{label} spread · {note}.")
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
                     alt="Conditional moments, terminal probabilities and signed unit-spread Sharpe ratios")
        st.caption("Convergence ratios exclude carry and costs. Annualization assumes comparable, repeatable "
                   "opportunities and square-root time scaling. A dash indicates no side or undefined risk.")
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
            kde = models.kernel_density(draws, width)
            if kde is None:
                st.info("A smoothed density needs at least 20 draws and positive dispersion.")
            else:
                curve = curves.get(name)
                if not discrete and curve is not None:
                    curve = models.normal_grid(*curve)
                chart = diagnostics.terminal_chart(draws, curve, kde, unit)
                st.echarts_chart(chart, height=295, theme=None, alt="Normalized terminal histogram and densities")
                st.caption("The KDE smooths terminal draws for display. Bandwidth leaves the forecast unchanged.")


def passage_summary(results, names, horizon, clock, unit):
    cap = f"{horizon} {clock.removesuffix('s') if horizon == 1 else clock}"
    st.subheader(f"Summary statistics · {clock}", help=(
        "The central 70% prediction interval uses the 15th and 85th percentiles. "
        "Half-life describes an expected level. First passage times describe individual paths."
    ))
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


def passage_details(series, paths, results, names, horizon, count, order):
    def interval(rate):
        low, high = models.binomial_interval(round(rate * count), count)
        return f"{low:.2%} to {high:.2%}"

    st.subheader("First hits in a time interval")
    with st.container(horizontal=True):
        a = st.number_input("After observation", 0, horizon - 1, 0, key="passage_from")
        b = st.number_input("Through observation", 1, horizon, horizon, key="passage_to")
    if a >= b:
        st.info("Choose an end after the start.")
    else:
        rows = []
        for barrier, r in results.items():
            rate = models.passage_interval(r["times"], a, b)
            rows.append((names[barrier], rate, interval(rate), interval(r["fraction"]), r["se"]))
        table = pd.DataFrame(rows, columns=["Level", f"P({a} < τ ≤ {b})", "Interval hit · 95% CI", "Hit by H · 95% CI",
                                            "Mean · MC SE"])
        st.dataframe(table, hide_index=True, placeholder="—",
                     column_config={table.columns[1]: st.column_config.NumberColumn(format="percent")},
                     alt="First hits in the chosen interval and simulation uncertainty per level")
        st.caption("Wilson intervals measure simulation uncertainty at fixed levels. Standard errors apply "
                   "to the reported mean, restricted when censored. Parameters are fixed.")
    if order is not None:
        st.caption("Exit order by H · 95% Wilson intervals · " + " · ".join(
            f"{name} {interval(rate)}" for name, rate in order.iloc[-1].items()))

    st.subheader("Stop reached by H, ignoring the target")
    st.caption("Monitored at observation dates. This calculation includes the entry level in each path's extremes.")
    direction = trade_direction(series)
    with st.container(horizontal=True):
        side = st.segmented_control("Stop location", ["Upper", "Lower"], key="passage_direction",
                                    default={1: "Lower", -1: "Upper"}.get(direction))
        p = st.number_input("Desired hit probability", min_value=0., max_value=1., value=.1,
                            step=.01, format="%.4f", key="passage_probability")
    if side is None or not 0 < p < 1:
        st.info("Select a stop location and a probability strictly between zero and one.")
        return
    level, rate = models.inverse_stop(paths, series.iloc[-1], p, side == "Upper")
    if level is None:
        st.info(f"The quantile is at entry. A strictly adverse level can be reached by at most {rate:.2%} of paths.")
    else:
        st.text(f"{side} stop {level:.7g} {series.attrs['unit']} · Achieved hit probability {rate:.2%}")
        if not math.isclose(rate, p):
            st.caption("Finite samples and tied extremes can prevent an exact match. The rate includes ties.")


def show_execution(series):
    fit, x = state.fit, series.iloc[-1]
    unit, clock = diagnostics.change_unit(series), observation_unit(series)
    periods = data.FREQUENCIES[series.attrs["frequency"]]
    overview = st.container()
    run = st.button("Compare strategies", key="compare", type="primary")
    output = st.container()
    details = st.expander("Scenarios, risk limits and simulation details")
    with details:
        side, carry, cost = trade_inputs(series)
        reference = reference_input()
        target, stop = barrier_inputs(series, reference)
        with st.container(horizontal=True):
            settings: dict = dict(on_change=clear_execution, persist_state="session")
            cap = st.number_input("Maximum size", min_value=1., value=2., key="size_cap", **settings)
            limit = st.number_input(f"Drawdown limit ({unit})", min_value=0., value=None,
                                    key="drawdown_limit", **settings)
            tolerance = st.number_input("Maximum breach probability", 0., 1., .05, key="tolerance", **settings)
        steps, count, seed = monitoring_inputs(series)
        st.caption("Start with one unit. Scaled positions follow remaining distance to the target, up to the cap. "
                   "The moving stop follows the adverse two-SD band and can lock in profit. "
                   "All rules close at observed levels, including overshoots.")
    label = "Long-run mean"
    if fit.get("mean", "linear") != "linear":
        label = "Stationary mean" if state.get("use_stationary") else "Zero-drift level"
    direction = {1: "Long", -1: "Short", None: "No convergence signal"}[side]
    overview.text(f"Entry {x:.7g} {series.attrs['unit']} · {direction} · {label} {reference:.7g} · "
                  f"Maximum holding period {steps} {clock}")
    carry_label = "excluded" if carry is None else f"{carry:+.5g} per year"
    cost_label = "excluded" if cost is None else f"{cost:.5g} per unit each way"
    overview.caption(f"Monitored at observation dates · {count:,} common paths · P&L in {unit} · "
                     f"Carry {carry_label} · Cost {cost_label}. The ratio uses the same horizon for every rule. "
                     "Risk limits are simulation estimates.")
    if side is None:
        overview.info("Choose a direction in the scenario settings to compare trades at equilibrium.")
        return
    if side * (target - x) <= 0:
        overview.caption("The supplied target is not favourable for this side and is excluded.")
    if stop is not None and side * (stop - x) >= 0:
        overview.caption("The supplied stop is not adverse for this side and is excluded.")
    if run:
        clear_execution()
        try:
            with st.spinner("Comparing rules and confirming on fresh paths…"):
                state.execution_result = execution.compare(
                    series, fit, steps, periods, side, reference=reference, target=target, stop=stop, cap=cap,
                    carry=carry or 0., cost=cost or 0., limit=limit, tolerance=tolerance, simulations=count, seed=seed)
        except (ValueError, ArithmeticError) as exc:
            st.warning(str(exc))
    if "execution_result" not in state:
        return
    result = state.execution_result
    rows = {r["rule"]: r for r in result["rows"]}
    table = pd.DataFrame(result["rows"])
    columns = {"rule": "Rule", "mean": "Mean P&L", "sd": "SD", "ratio": "Mean / SD", "loss": "P(loss)",
               "median": f"Median {clock}", "drawdown": "Mean max drawdown", "breach": "P(breach)",
               "status": "Status"}
    if limit is None:
        columns.pop("breach")
    formats = {name: st.column_config.NumberColumn(format="percent" if key in ("loss", "breach") else "%.5g")
               for key, name in columns.items() if key not in ("rule", "status")}
    with output:
        st.dataframe(table[list(columns)].rename(columns=columns), column_config=formats, hide_index=True,
                     placeholder="—", alt="Execution rules ranked by feasible common-horizon return per unit risk")
        check = result["confirmation"]
        if check is None:
            st.warning("No rule qualifies. Review the risk limit and the reported exclusions.")
        else:
            st.text(f"Best among tested feasible rules under this model · {check['rule']}")
            note = f"Fresh paired paths · {check['status']}"
            if check["difference"] is not None:
                note += f" Difference in ratio versus hold {check['difference']:+.4g}."
            if check["low"] is not None:
                note += f" Paired 95% interval [{check['low']:.4g}, {check['high']:.4g}]."
            else:
                note += " Paired interval unavailable."
            st.caption(note)
        name = st.selectbox("Inspect rule", list(rows), key="inspect_rule", persist_state="session")
        row = rows[name]
        st.echarts_chart(diagnostics.strategy_chart(result, row, x, clock, series.attrs["unit"]),
                         theme=None, height=355, alt="Forecast mean and two-SD bands with entry and exit levels")
    with details:
        if row["se"] is not None:
            st.text(f"{name} · Mean turnover {row['turnover']:.5g} · Mean peak size {row['peak']:.5g} · "
                    f"Monte Carlo SE of mean P&L {row['se']:.5g}")
            for event, key in (("Target first", "target_first"), ("Stop first", "stop_first"),
                               ("Time exit", "time_exit"), ("Loss", "loss"), ("Drawdown breach", "breach")):
                rate = row[key]
                if rate is not None:
                    low, high = models.binomial_interval(round(rate * count), count)
                    st.caption(f"{event} {rate:.2%} · Wilson 95% interval [{low:.2%}, {high:.2%}]")
        if check and check["breach"] is not None:
            st.caption(f"Confirmation breach rate {check['breach']:.2%}.")
        st.caption("The comparison uses identical paths across rules and 499 paired resamples for the "
                   "confirmation interval. Nonlinear multi-step bands use an independent pilot sample. "
                   "Results depend on the assumed model and do not establish historical profitability.")


def show_passage(series):
    unit, clock = series.attrs["unit"], observation_unit(series)
    frequency = series.attrs["frequency"]
    periods = data.FREQUENCIES[frequency]
    x, fit = series.iloc[-1], state.fit
    reference = reference_input()
    label = "Long-run mean"
    if fit.get("mean", "linear") != "linear":
        label = "Zero-drift level" if reference == models.reference(fit) else "Stationary mean"
    suffix = "%" if unit == "%" else f" {unit}"
    note = f"Current level {x:.7g}{suffix} · {label} {reference:.7g}{suffix}"
    if "half_life" in fit:
        note += f" · Half-life {fit['half_life']:.5g} {clock}"
    st.text(note)
    target, stop_loss = barrier_inputs(series, reference)
    run = st.button("Run Monte Carlo", key="run_passage", type="primary")
    levels = {"Target": target, label: reference}
    if stop_loss is not None:
        levels["Stop loss"] = stop_loss
    names = {b: " / ".join(name for name, value in levels.items() if value == b) for b in levels.values()}
    output = st.container()
    details = st.expander("Simulation settings and details")
    with details:
        horizon, count, seed = monitoring_inputs(series)

    def reports(grid):
        dates = horizons(frequency, discrete=grid)
        if horizon not in dates.values():
            dates[f"{horizon // periods}Y" if horizon % periods == 0 else f"{horizon} obs."] = horizon
        return dict(sorted(dates.items(), key=lambda item: item[1]))

    if run:
        state.pop("passage_result", None)
        with st.spinner("Simulating first passage times…"):
            try:
                paths = models.monitored_passages(series, fit, names, horizon, count, seed)
                steps = list(reports(True).values())
                paths["grid"] = {b: models.passage_statistics(t, horizon, steps, discrete=True)
                                 for b, t in paths["times"].items()}
                if "params" not in fit:
                    steps = list(reports(False).values())
                    times = models.first_passage_times(fit, x, names, horizon, periods, count, [seed, 7, 1],
                                                       reports=steps)
                    paths["bridge"] = {b: models.passage_statistics(t, horizon, steps) for b, t in times.items()}
                state.passage_result = paths
            except ValueError as exc:
                st.warning(str(exc))
    if "passage_result" not in state:
        return

    paths = state.passage_result
    with output:
        grid = "bridge" not in paths or st.toggle("Monitor marginal hits at observation dates", key="passage_grid",
                                                   persist_state="session")
        results = paths["grid" if grid else "bridge"]
        method = "Monitored at observation dates" if grid else (
            "OU bridge approximation · Hits recorded at interval ends, "
            f"at most {models.passage_step(fit, periods):.5g} {clock} apart")
        st.caption(f"{method} · {count:,} paths · H = {horizon} {clock}")
        if frequency == "Weekly":
            st.caption("Observation dates · " + " · ".join(f"{key} = {n} weeks" for key, n in reports(True).items()))
        with st.container(horizontal=True):
            kind = "Probability mass" if grid else "Density"
            view = st.segmented_control("First passage distribution", [kind, "Cumulative probability"],
                                        default=kind, required=True, key="passage_view", persist_state="session")
            selected = st.selectbox("Show barrier", ["All levels", *names.values()], key="passage_level",
                                    persist_state="session")
        curves = {names[b]: stats for b, stats in results.items() if selected in ("All levels", names[b])}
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

        passage_summary(results, names, horizon, clock, unit)
        st.subheader("Hitting probabilities by horizon")
        probabilities = pd.DataFrame({names[b]: r["probabilities"] for b, r in results.items()})
        number = st.column_config.NumberColumn
        columns = {name: number(f"{name} ({b:.7g}{suffix})", format="percent") for b, name in names.items()}
        probabilities.insert(0, "Horizon", list(reports(grid)))
        st.dataframe(probabilities, hide_index=True, column_config=columns, placeholder="—",
                     alt="Probability of reaching each level at least once by the stated horizon")
        st.caption("Each level is monitored separately, even after another level is reached.")
        order = None
        if stop_loss is not None:
            if min(target, stop_loss) < x < max(target, stop_loss):
                st.subheader("Which level is reached first?")
                st.caption("Monitored at observation dates. An exit at the horizon counts.")
                dates = {key: t for key, t in reports(True).items() if t <= horizon}
                hits = paths["times"]
                rates = models.exit_order(hits[target], hits[stop_loss], list(dates.values()))
                order = pd.DataFrame(rates, index=pd.Index(dates, name="Horizon"),
                                     columns=["Target first", "Stop first", "Neither"])
                st.dataframe(order, column_config={key: number(format="percent") for key in order.columns},
                             alt="First exit through the target or stop, or neither by the stated date")
            else:
                st.info("Exit order requires a target and stop on opposite sides of entry.")
    with details:
        passage_details(series, paths, results, names, horizon, count, order)


st.set_page_config(page_title="Chapter 2 · Mean Reversion", layout="wide")
page = state.setdefault("page", "sources")
on_sources = page == "sources"
with st.container(width=1050):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.title(PAGES[page])
        if on_sources:
            st.button("Refresh files", icon=":material/refresh:")
    inputs = []  # Ordered file digests, columns, units and parsing choices.
    try:
        series, full = load_series()
    except (OSError, ValueError) as exc:
        st.error(str(exc))
        stop()

    if full is None:
        reset_source()
        sample, reason = None, "Select a valid spread."
    else:
        sample, reason = screen(series, full)
    if page in RESEARCH and reason:
        state.page = "sources" if full is None else "spread"
        st.rerun()
    sidebar(sample, locked=reason is not None)

    if page == "individual":
        show_individual(series)
    elif page in ("diagnostics", "estimation"):
        show_diagnostics(sample, len(series) == 2)
    elif page in ("precision", "distributions", "passage", "execution"):
        require_fit()
        if page == "precision":
            show_precision(sample)
        elif page == "distributions":
            show_distributions(sample)
        elif page == "passage":
            show_passage(sample)
        else:
            show_execution(sample)
