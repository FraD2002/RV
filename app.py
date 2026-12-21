"""Single-page interface to the Chapter 2 workflow."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import main


state = st.session_state
STAGES = ("screen", "fitted", "output")
ERRORS = (ValueError, KeyError, TypeError, IndexError, ArithmeticError, RuntimeError, np.linalg.LinAlgError)


def clear_from(stage):
    for key in STAGES[STAGES.index(stage):]:
        state.pop(key, None)


def action(stage, inputs, clicked, function, *args, **kwargs):
    """Keep only results produced for the current inputs, including after a failed retry."""
    if clicked or state.get(stage, {}).get("inputs") != inputs:
        clear_from(stage)
    if clicked:
        with st.spinner("Calculating…"):
            result = function(*args, **kwargs)
            state[stage] = dict(result, inputs=inputs)
    return state.get(stage)


def configure():
    st.subheader("Market data")
    upload = st.file_uploader("Series CSV", type="csv", key="series_csv")
    if upload is None:
        return None
    content = upload.getvalue()
    raw = pd.read_csv(BytesIO(content), index_col="date", parse_dates=["date"])
    if raw.empty or raw.shape[1] < 2:
        raise ValueError("Provide two series and at least one dated row.")
    if not isinstance(raw.index, pd.DatetimeIndex) or raw.index.hasnans:
        raise ValueError("Use valid dates in the date column, preferably YYYY-MM-DD.")

    units = ["bp", "percent", "decimal"]
    with st.container(horizontal=True):
        x = st.selectbox("Series X", list(raw), key="x")
        ux = st.selectbox("X unit", units)
    with st.container(horizontal=True):
        y = st.selectbox("Series Y", [c for c in raw if c != x])
        uy = st.selectbox("Y unit", units)
    dates = st.date_input("Date range (optional)", value=[], min_value=min(raw.index.date),
                          max_value=max(raw.index.date), format="YYYY-MM-DD")
    calendar = st.file_uploader("Session calendar CSV (optional)", type="csv", key="calendar_csv")
    sessions = pd.read_csv(BytesIO(calendar.getvalue()))["date"] if calendar else None
    st.caption("Use an ordered date column for holidays or other frequencies. Default is Monday to Friday.")

    st.subheader("Spread")
    estimate = st.checkbox("Estimate β")
    beta = None if estimate else st.number_input("Fixed β", value=1., format="%.8g")
    with st.container(horizontal=True):
        bins = st.number_input("Buckets", min_value=1, value=12)
        dt = st.number_input("Δt per observation", value=1., format="%.8g")
    with st.expander("Tests and charts"):
        terms = {"Constant": "c", "Constant and trend": "ct"}
        regression = tuple(terms[st.selectbox(f"{leg} deterministic terms", list(terms))] for leg in "XY")
        level = st.number_input("Significance (%)", 1., 10., 5., .5) / 100
        breaks = st.multiselect("Suspected breaks", [x, y])
        spread_break = st.checkbox("Suspected spread break")
        window = st.number_input("Rolling window", 2, value=126)
        lags = st.number_input("Chart lags", 1, value=30)
        st.caption("Short samples use smaller windows and lag counts. Test lags are selected separately.")
    if len(dates) == 1:
        raise ValueError("Select an end date or clear the date range.")
    if beta == 0 or dt <= 0:
        raise ValueError("Use a nonzero fixed β and a positive time step.")
    start, end = dates or (None, None)
    settings = dict(x=x, y=y, unit={x: ux, y: uy}, start=start, end=end, beta=beta,
                    bins=bins, dt=dt, regression=regression, level=level, breaks=breaks,
                    check_spread_break=spread_break)
    identity = (sha256(content).digest(), sha256(calendar.getvalue()).digest() if calendar else None,
                settings, window, lags)
    clicked = st.button("Run diagnostics", type="primary", width="stretch")
    screen = action("screen", identity, clicked, main.run_diagnostics, raw, sessions=sessions, **settings)
    if screen is not None and "charts" not in screen and not screen["pair"].attrs["incomplete"]:
        screen["charts"] = main.screening_charts(screen, window, lags)
        # Detach charts in closed expanders from pyplot while keeping their handles.
        for name, fig in screen["charts"][0].items():
            if name != "correlations":
                plt.close(fig)
    return screen


def figure(fig, alt):
    try:
        st.pyplot(fig, alt=alt)
    except Exception as exc:
        st.warning(f"Could not display {alt}. {exc}")
    finally:
        plt.close(fig)


def show_screen(screen):
    pair = screen["pair"]
    x, y = pair.columns
    beta = screen["beta"]
    weight = "β" if beta is None else f"({beta:g})"
    dates = f"{pair.index[0]:%d %b %Y} to {pair.index[-1]:%d %b %Y}" if len(pair) else "No complete rows"
    st.subheader(f"{x} − {weight} × {y}  (bp)")
    st.caption(f"{dates} · {len(pair)} observations · {screen['calendar']} · {screen['method']} weight")
    alert = {"Proceed": st.success, "Review": st.warning, "Reject": st.error}
    alert[screen["decision"]](screen["reason"], title=screen["decision"])
    checks = [(check, len(dates), ", ".join(str(d.date()) for d in dates))
              for check, dates in screen["report"].items() if dates]
    with st.expander(f"Cleaning report · {len(checks)} flagged checks", expanded=pair.attrs["incomplete"]):
        if checks:
            st.dataframe(pd.DataFrame(checks, columns=["Check", "Count", "Dates"]),
                         hide_index=True, alt="Flagged observations and exclusions by date")
        else:
            st.caption("No exclusions or warnings.")
    if pair.attrs["incomplete"]:
        st.info("Correct missing quotes or upload the expected sessions. Gaps are never filled.")
        return

    show_evidence(screen)
    if "diagnostic_error" in screen:
        st.error(f"Check buckets and time step. {screen['diagnostic_error']}")
    if screen["empirical"] is not None:
        st.subheader("Empirical drift and diffusion")
        st.caption("Local estimates use the starting spread. Inspect the drift zero crossing, curvature "
                   "and dispersion. Give sparse buckets less weight. Error bars show one standard error.")
        figure(screen["figure"], "Local drift, diffusion, uncertainty and counts by starting spread")
        with st.expander("Bucket estimates"):
            st.dataframe(screen["empirical"], alt="Drift and diffusion estimates and standard errors")


def show_evidence(screen):
    charts, errors = screen["charts"]
    x, y = screen["pair"].columns
    for leg, name in zip("XY", (x, y)):
        result = screen["diagnostics"][name]
        with st.expander(f"{leg} · {name} · {result['order']}", on_change="rerun") as panel:
            st.write(result["reason"])
            if not result["tests"].empty:
                st.dataframe(result["tests"], hide_index=True, alt=f"Stationarity evidence for {name}")
            if leg in charts and panel.open:
                figure(charts[leg], f"Levels, changes, persistence and distribution of {name}")
    with st.expander("Pair correlations", on_change="rerun") as panel:
        st.caption("Level correlations can be spurious. Compare first differences.")
        if "pair" in charts:
            st.dataframe(charts["correlations"].to_frame("Correlation"), alt="Level and change correlations")
            if panel.open:
                figure(charts["pair"], "Rolling correlation and joint changes of the two legs")
    for name, error in errors.items():
        st.warning(f"Skipped {name} chart. {error}")
    if screen["alpha"] is not None:
        st.write(f"Engle–Granger intercept retained in the spread · {screen['alpha']:.6g} bp")
    if isinstance(screen["cointegration"], dict):
        st.dataframe(pd.DataFrame([screen["cointegration"]]), hide_index=True,
                     alt="Engle–Granger test against no cointegration")
    if not screen["tests"].empty:
        st.dataframe(screen["tests"], hide_index=True, alt="Spread stationarity tests")
    if screen["stability"] is not None:
        st.dataframe(screen["stability"], alt="Spread mean, volatility and weight by subperiod")
    if "spread" in charts:
        figure(charts["spread"], "Spread and its rolling moments and persistence")


def review_fit(screen):
    model = main.build_model(screen["dt"])
    if model is None:
        clear_from("fitted")
        st.info("Diagnostics are complete. To fit a model, define drift and diffusion in "
                "`build_model(dt)` in `main.py` and return your SDE.")
        return
    st.subheader("Model specification")
    st.write(model.description or "Analyst-defined drift and diffusion in main.build_model(dt).")
    st.caption("Exact conditional likelihood." if model.transition is not None else
               "Gaussian PMLE approximates each short step using local drift and diffusion.")
    params = {}
    with st.container(horizontal=True):
        for name, value in model.params.items():
            low, high = (model.bounds or {}).get(name, (None, None))
            if not np.isfinite(value) or (low is not None and value < low) or (high is not None and value > high):
                raise ValueError(f"Provide a finite initial value within the bounds for {name}.")
            limits = f" [{low if low is not None else '−∞'}, {high if high is not None else '∞'}]"
            params[name] = st.number_input(f"Initial {name}{limits}", value=float(value),
                                           min_value=None if low is None else float(low),
                                           max_value=None if high is None else float(high), format="%.8g")
    functions = (main.build_model, model.drift, model.diffusion, model.transition)
    code = tuple(getattr(f, "__code__", f) for f in functions)
    identity = (code, model.description, model.params, model.bounds, model.dt, params)
    clicked = st.button("Fit model", type="primary")
    fitted = action("fitted", identity, clicked, main.fit_model, screen, replace(model, params=params))
    if not fitted:
        return
    st.subheader("Analyst review")
    st.write(fitted["method"])
    st.dataframe(pd.DataFrame({"Initial": params, "Estimate": fitted["model"].params}),
                 alt="Initial and estimated parameters")
    figure(fitted["figure"], "Fitted drift and diffusion against empirical estimates and counts")
    st.caption("Check equilibrium, tail behavior and systematic discrepancies in populated buckets. "
               "Convergence alone does not establish adequacy.")
    with st.container(horizontal=True):
        if st.button("Accept fit", type="primary", disabled=fitted["accepted"]):
            fitted["accepted"] = True
        if st.button("Return to diagnostics"):
            clear_from("fitted")
            st.rerun()
    if fitted["accepted"]:
        analysis_panel(fitted)


@st.fragment
def model_panel(screen):
    try:
        review_fit(screen)
    except ERRORS as exc:
        clear_from("fitted")
        st.error(f"Check the specification, parameter bounds and time step. {exc}")


def execution_rules():
    st.caption("Enter positive sizes. Entry, stop and scaling distances are in bp. "
               "The target is a fraction of the distance from the fill toward equilibrium. "
               "Leave stop or scale blank to omit it.")
    defaults = pd.DataFrame([dict(entry=0., fraction=.5, stop=np.nan, quantity=1., scale=np.nan)])
    edited = st.data_editor(defaults, num_rows="dynamic", hide_index=True,
                            alt="Execution rules to compare on the same simulated paths")
    rules = {}
    for i, row in enumerate(edited.to_dict("records"), 1):
        rules[f"Rule {i}"] = {k: v for k, v in row.items() if pd.notna(v)}
    if not rules or any(not {"entry", "fraction", "quantity"} <= row.keys() for row in rules.values()):
        raise ValueError("Provide entry, fraction and quantity for every rule.")
    return rules


def analysis_settings(kind, fitted):
    model = fitted["model"]
    opts = {}
    if kind == "bootstrap":
        steps = len(fitted["spread"]) - 1
        st.caption("Refit paths from the first observed level to estimate parameter uncertainty.")
    elif kind in ("forecast", "risk"):
        text = st.text_input("Horizons in observations, separated by commas", "1, 5, 10")
        try:
            opts["horizons"] = [int(h) for h in text.split(",")]
        except ValueError as exc:
            raise ValueError("Separate positive integer horizons with commas.") from exc
        if min(opts["horizons"]) < 1:
            raise ValueError("Use positive integer horizons.")
        steps = max(opts["horizons"])
    else:
        steps = st.number_input("Deadline in observations", 1, value=20)
        opts["steps"] = steps
    st.caption(f"{steps} observations span {steps*model.dt:g} model time units. Δt = {model.dt:g}.")
    if kind == "forecast":
        st.caption("Conditional mean, standard deviation and 2.5% and 97.5% quantiles are in bp.")
    if kind == "passage":
        opts["level"] = st.number_input("Barrier (bp)", value=None, step=.1)
        st.caption("Crossings are monitored at observations. Mean time includes hits only.")
    if kind in ("rules", "risk"):
        st.caption("Trade size is separate from β. Net P&L and risk use spread units (bp). "
                   "Monetary results require instrument sensitivities.")
        with st.container(horizontal=True):
            opts["cost"] = st.number_input("Cost per unit traded (bp)", min_value=0.)
            opts["carry"] = st.number_input("Carry per long unit per time (bp)", value=0.)
        if kind == "risk":
            opts["quantity"] = st.number_input("Signed quantity", value=1.)
            st.caption("Immediate entry and liquidation at each horizon. Sharpe is conditional.")
        else:
            opts["equilibrium"] = st.number_input("Equilibrium (bp)", value=None, step=.1)
            opts["delay"] = st.number_input("Fill delay in observations", 0, steps-1, min(1, steps-1))
            opts["rules"] = execution_rules()
            st.caption("Common paths and deadline. Holding time is conditional on entry, in model time.")
    if model.transition is not None and kind in ("forecast", "risk"):
        st.caption("Using the exact conditional distribution.")
    else:
        with st.container(horizontal=True):
            opts["count"] = st.number_input("Paths", 2, value=200 if kind == "bootstrap" else 10000)
            opts["seed"] = st.number_input("Random seed", 0, value=42)
            if model.transition is None:
                opts["substeps"] = st.number_input("Euler substeps", 1, value=1)
    return opts


@st.fragment
def analysis_panel(fitted):
    st.subheader("Conditional analysis")
    choices = {"Forecast": "forecast", "Parameter uncertainty": "bootstrap", "First passage": "passage",
               "Horizon risk": "risk", "Execution rules": "rules"}
    label = st.selectbox("Calculation", list(choices))
    kind = choices[label]
    if kind != "bootstrap":
        st.caption(f"Starting from the last spread of {fitted['spread'].iloc[-1]:.6g} bp.")
    try:
        options = analysis_settings(kind, fitted)
        clicked = st.button("Run analysis", type="primary")
        output = action("output", (kind, options), clicked, main.run_analysis, fitted, kind, **options)
    except ERRORS as exc:
        clear_from("output")
        st.error(f"Check the calculation settings and model domain. {exc}")
        return
    if output:
        if "failed" in output:
            st.write(f"Failed refits · {output['failed']} of {options['count']}")
        st.dataframe(output["table"], alt=f"{label} for the accepted specification")
        if output.get("figure") is not None:
            figure(output["figure"], "Conditional spread densities at the selected horizons")


st.set_page_config(page_title="Chapter 2 · Spread research", layout="wide")
st.title("Spread research")
st.caption("Chapter 2 · Mean reversion")
try:
    with st.sidebar:
        screen = configure()
    if state.series_csv is None:
        clear_from("screen")
        st.info("Upload a CSV with a `date` column and two numeric series. "
                "Choose X and Y in the sidebar to study the spread X − βY.")
        st.stop()
except ERRORS as exc:
    clear_from("screen")
    st.error(f"Check the series CSV, dates, session calendar and settings. {exc}")
    st.stop()

if screen is None:
    st.info("Choose the input units and run diagnostics to inspect the spread.")
    st.stop()
show_screen(screen)
if screen["empirical"] is not None:
    model_panel(screen)
