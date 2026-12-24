"""Chapter 2 · From local observations to first passage times."""

import math

import pandas as pd
import streamlit as st

import breaks
import data
import diagnostics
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


def clear_results():
    for key in ("selection", "benchmark", "fit", "view", "simulation", "simulations", "parameter",
                "passage_result", "passage_target", "passage_stop", "passage_view", "passage_count", "passage_years"):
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
    if len(series) == 2:
        show_correlation(sample, *series)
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


MEAN_LABELS = {"linear": "Linear mean", "cubic": "Cubic with linear tails", "threshold": "Threshold",
               "smooth": "Smooth transition"}
VARIANCE_LABELS = {"constant": "Constant variance", "quadratic": "Quadratic variance",
                   "garch": "GARCH(1,1)", "combined": "GARCH(1,1) with level effect"}


def innovations(student):
    return "Student-t" if student else "Gaussian"


def show_discrete(fit):
    mean, variance, p = fit["mean"], fit["variance"], fit["params"]
    st.subheader(f"{MEAN_LABELS[mean]} · {VARIANCE_LABELS[variance]} · {innovations(fit['student'])}")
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
        stats = models.annualize(dict(zip(models.PARAMETERS, summary)), periods)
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
        if not result["provisional"] and models.is_ou(result["winner"]):
            state.fit = result["ou"]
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


def show_selection(result):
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


def require_ou():
    if "fit" not in state:
        if "selection" not in state or state.selection["ou"] is None:
            st.info(FIT_REQUIRED)
        else:
            st.info("Pages 06–08 require OU. The selection on page 05 will stay unchanged.")
            st.button("Use OU benchmark", key="use_ou", on_click=state.update,
                      kwargs=dict(fit=state.selection["ou"], benchmark=True))
        st.stop()
    if state.get("benchmark"):
        st.subheader("OU benchmark")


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
        show_selection(state.selection)


def show_precision(series):
    with st.container(horizontal=True, vertical_alignment="bottom"):
        count = st.number_input("Number of simulations", min_value=1, value=10_000, key="simulations",
                                width=220, persist_state="session", on_change=state.pop, args=("simulation", None))
        run = st.button("Run Monte Carlo", key="run")
    st.caption("These results show how much the estimates vary if the fitted OU model generates the data.")
    if run:
        with st.spinner("Simulating and refitting OU histories…"):
            state.simulation = models.precision(series, state.fit, count)
    if "simulation" not in state:
        return
    result = state.simulation
    valid = len(result["refits"])
    st.text(f"{valid:,} valid refits · {result['attempted']:,} attempted · Seed {result['seed']}")
    if valid < result["attempted"]:
        st.warning("Some refits failed. The summary uses only valid refits and may be biased.")
    if result["summary"] is None:
        st.info("At least two valid refits are needed to summarize precision.")
        return
    st.caption("The table shows quantiles of the refitted estimates. "
               "Their sample standard deviation is the bootstrap standard error.")
    values = show_parameters(series, state.fit, result["summary"])
    refits = dict(zip(models.PARAMETERS, result["refits"].T))
    samples = models.annualize(refits, data.FREQUENCIES[series.attrs["frequency"]])
    labels = values.Parameter + " (" + values.Unit + ")"
    key = st.selectbox("Parameter", list(labels.index), format_func=labels.get,
                       key="parameter", persist_state="session", width=420)
    figure = diagnostics.histogram(samples[key], values.Estimate[key], labels[key])
    st.echarts_chart(figure, height=325, theme=None, alt=f"Refitted {labels[key]} with the observed estimate marked")


def horizons(frequency):
    """Time to each horizon in units of the fitted observation interval."""
    year = data.FREQUENCIES[frequency]
    week = 5 if frequency == "Daily" else year / 52
    month = year / 12
    return {"1W": week, "2W": 2 * week, "1M": month, "2M": 2 * month,
            "3M": 3 * month, "6M": 6 * month, "9M": 9 * month, "1Y": year}


def show_distributions(series):
    frequency, unit = series.attrs["frequency"], series.attrs["unit"]
    steps = horizons(frequency)
    x, mu = series.iloc[-1], state.fit["mu"]
    try:
        result, variance = models.conditional_distributions(state.fit, x, list(steps.values()), periods=steps["1Y"])
    except ValueError as exc:
        st.warning(str(exc))
        return

    suffix = "%" if unit == "%" else f" {unit}"
    st.text(f"{series.index[-1]:%Y-%m-%d} · Current {x:.6g}{suffix} · Long-run mean {mu:.6g}{suffix}")
    st.subheader("Unconditional and conditional densities")
    if frequency == "Daily":
        st.caption(f"Daily convention · {steps['1W']} observations per week, "
                   f"{steps['1M']:g} per month and {steps['1Y']} per year.")
    elif min(steps.values()) < 1:
        st.caption("Horizons shorter than one observation interval rely on the assumed OU dynamics between observations.")
    curves = dict(zip(steps, zip(result["mean"], result["sd"])))
    curves["Unconditional"] = (mu, math.sqrt(variance))
    try:
        figure = diagnostics.densities(curves, x, unit)
    except ValueError as exc:
        st.warning(str(exc))
    else:
        st.echarts_chart(figure, height=405, theme=None,
                         alt="Conditional OU densities by horizon, stationary density and current level")
        st.caption("Each curve shows the distribution of the level at a future date. "
                   "The area to the right of the current level gives the probability of an increase.")

    st.subheader("Conditional expectations")
    if x == mu:
        st.text("Current level equals the estimated long-run mean.")
    else:
        side = "Short" if x > mu else "Long"
        st.text(f"{side} spread — expected convergence toward the mean.")

    table = pd.DataFrame(result)
    table.columns = ["Expected level", "Expected change", "Std. dev.", "P(increase)", "P(decrease)",
                     "Sharpe ratio", "Annualized Sharpe ratio"]
    table.insert(0, "Horizon", list(steps))
    change = diagnostics.change_unit(series)
    number = st.column_config.NumberColumn
    probability = number(format="percent", help="Probabilities refer to the level at the end of each horizon "
                                               "and assume the fitted parameters are fixed.")
    columns = {
        "Expected level": number(f"Expected level ({unit})", format="%.6g"),
        "Expected change": number(f"Expected change ({change})", format="%+.6g"),
        "Std. dev.": number(f"Std. dev. ({change})", format="%.6g"),
        "P(increase)": probability,
        "P(decrease)": probability,
        "Sharpe ratio": number(format="%.3f", help="Expected change for the unit convergence position divided "
                                                   "by the conditional standard deviation over the same horizon."),
        "Annualized Sharpe ratio": number(format="%.3f", help=(
            "The Sharpe ratio is multiplied by the square root of the number of holding periods per year. "
            "This assumes comparable opportunities recur and risk scales with the square root of time.")),
    }
    st.dataframe(table, hide_index=True, column_config=columns,
                 alt="OU conditional expectations, terminal probabilities and convergence Sharpe ratios")
    st.caption("Sharpe ratios reflect expected convergence under the fitted OU model. "
               "Carry, financing and transaction costs are excluded.")


def show_passage(series):
    unit, clock = series.attrs["unit"], observation_unit(series)
    frequency = series.attrs["frequency"]
    periods = data.FREQUENCIES[frequency]
    x, mu = series.iloc[-1], state.fit["mu"]
    suffix = "%" if unit == "%" else f" {unit}"
    st.text(f"Current level {x:.7g}{suffix} · Long-run mean {mu:.7g}{suffix} · "
            f"Half-life {state.fit['half_life']:.5g} {clock}")

    settings: dict = dict(persist_state="session", on_change=state.pop, args=("passage_result", None))
    with st.container(horizontal=True, vertical_alignment="bottom"):
        target = st.number_input(f"Target level ({unit})", value=float(x + .5 * (mu - x)), format="%.12g",
                                 key="passage_target", **settings)
        stop_loss = st.number_input(f"Stop loss (optional) · {unit}", value=None, format="%.12g",
                                    key="passage_stop", **settings)
        run = st.button("Run Monte Carlo", key="run_passage", type="primary")
    with st.expander("Simulation settings"):
        with st.container(horizontal=True):
            count = st.number_input("Number of simulations", min_value=1, value=10_000,
                                    key="passage_count", **settings)
            years = st.number_input("Maximum horizon (model years)", min_value=0., value=1., step=.25,
                                    format="%.8g", key="passage_years", **settings)
    if not math.isfinite(years) or years <= 0:
        st.info("Choose a positive simulation horizon.")
        return
    levels = {"Target": target, "Long-run mean": mu}
    if stop_loss is not None:
        levels["Stop loss"] = stop_loss
        if (x > mu and stop_loss <= x) or (x < mu and stop_loss >= x):
            side = "above" if x > mu else "below"
            st.caption(f"An adverse stop would be {side} the current level. The entered level is still analyzed separately.")

    horizon = periods * years
    reports = horizons(frequency)
    if years > 1:
        reports[f"{years:.12g}Y"] = horizon
    if run:
        state.pop("passage_result", None)
        with st.spinner("Simulating first passage times…"):
            try:
                steps = list(reports.values())
                times = models.first_passage_times(state.fit, x, levels.values(), horizon, periods, count, reports=steps)
                state.passage_result = {b: models.passage_statistics(t, horizon, steps) for b, t in times.items()}
            except ValueError as exc:
                st.warning(str(exc))
    if "passage_result" not in state:
        return

    results = state.passage_result
    names = {b: " / ".join(name for name, value in levels.items() if value == b) for b in results}
    curves = {names[b]: stats for b, stats in results.items()}
    view = st.segmented_control("First passage distribution", ["Density", "Cumulative probability"],
                                default="Density", required=True, key="passage_view", persist_state="session",
                                label_visibility="collapsed")
    cumulative = view == "Cumulative probability"
    figure = diagnostics.passage_chart(curves, horizon, clock, cumulative)
    if figure is not None:
        st.echarts_chart(figure, height=365, theme=None,
                         alt=f"{view} of first passage times in {clock} for the selected levels")
    if not cumulative:
        if x in results:
            st.caption(f"{names[x]} is reached at entry. All probability mass is at time zero.")
        missing = [names[b] for b, r in results.items() if b != x and r["density"] is None]
        if missing:
            st.caption(f"{', '.join(missing)} · Too few hits or distinct hitting times to estimate a smooth density.")

    cap = f"{horizon:.8g} {clock.removesuffix('s') if horizon == 1 else clock}"
    st.subheader(f"Summary statistics · {clock}", help=(
        "Simulated crossings include a short-interval bridge approximation. Hits are recorded at interval ends, "
        f"at most {models.passage_step(state.fit, periods):.5g} {clock} apart. "
        "The central 70% prediction interval runs from the 15th to the 85th percentile."
    ))

    def quantile(t):
        return f"{t:.5g}" if math.isfinite(t) else f"> {cap}"

    rows = []
    for b, r in results.items():
        low, median, high = map(quantile, r["quantiles"])
        mean = f"{r['mean']:.5g}" + (" (restricted)" if r["fraction"] < 1 else "")
        interval = f"Both > {cap}" if not math.isfinite(r["quantiles"][0]) else f"{low} to {high}"
        rows.append((names[b], b, mean, median, r["mode"], r["sd"], interval, r["fraction"]))
    table = pd.DataFrame(rows, columns=["Level", "Value", "Mean", "Median", "Mode", "Std. dev.",
                                        "Central 70% interval", "Hit by H"])
    number = st.column_config.NumberColumn
    columns = {
        "Value": number(f"Value ({unit})", format="%.7g"),
        "Mean": "Mean hitting time",
        "Mode": number(format="%.4g", help="Approximate interior peak of the smoothed density. "
                                           "Smoothing requires at least 20 hits at three or more distinct times."),
        "Std. dev.": number(format="%.4g"),
        "Hit by H": number(f"Hit by {cap}", format="percent"),
    }
    st.dataframe(table, hide_index=True, column_config=columns, placeholder="—",
                 alt="First passage times and probability of reaching each distinct level")
    if any(r["fraction"] < 1 for r in results.values()):
        st.caption(f"Restricted means cap waiting times at {cap}. For these levels, the unrestricted mean and "
                   "standard deviation are unavailable. Extend the horizon to observe more hits.")

    st.subheader("Hitting probabilities by horizon")
    probabilities = pd.DataFrame({name: results[b]["probabilities"] for name, b in levels.items()})
    probabilities.insert(0, "Horizon", list(reports))
    columns = {name: number(f"{name} ({b:.7g}{suffix})", format="percent") for name, b in levels.items()}
    st.dataframe(probabilities, hide_index=True, column_config=columns, placeholder="—",
                 alt="Cumulative probabilities of reaching each level by horizon")
    note = "Probability of reaching each level at least once within the stated horizon."
    if stop_loss is not None:
        note += " Each level is considered separately, even after another level is reached."
    st.caption(note)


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
    elif page in ("precision", "distributions", "passage"):
        require_ou()
        if page == "precision":
            show_precision(sample)
        elif page == "distributions":
            show_distributions(sample)
        else:
            show_passage(sample)
