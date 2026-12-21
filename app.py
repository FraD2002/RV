"""Single-page interface to the Chapter 2 workflow."""

from dataclasses import replace
from hashlib import sha256

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import data
import main


state = st.session_state
STAGES = ("prepared", "screen", "fitted", "output")
ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError, RuntimeError, np.linalg.LinAlgError)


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


def local_inputs():
    refresh = st.button("Refresh data")
    if refresh or "available" not in state:
        files = data.local_files()
        removed = set(state.get("available", [])) - set(files)
        if removed:
            st.warning("No longer available: " + ", ".join(sorted(removed)))
            state.library = [name for name in state.get("library", []) if name in files]
        state.available = files
    if not state.available:
        st.info(f"Place CSV exports in {data.RAW_DIR} and refresh, or choose Upload files.")
    names = st.multiselect("Local CSV files", state.available, key="library")
    cached = state.get("local", {})
    selected = {}
    for name in names:
        try:
            selected[name] = data.read_local(name) if refresh or name not in cached else cached[name]
        except (OSError, ValueError) as exc:
            st.warning(f"Cannot read {name}. Check access and refresh. {exc}")
    state.local = selected
    return list(selected.items())


def source_controls():
    with st.sidebar:
        st.subheader("Market data")
        mode = st.radio("Source", ["Local data", "Upload files"], key="mode")
        if mode == "Local data":
            files = local_inputs()
        else:
            uploads = st.file_uploader("Series CSVs", type="csv", accept_multiple_files=True, key="uploads")
            files = [(f.name, f.getvalue()) for f in uploads]
            st.caption("Uploads stay in this session.")
        calendar = st.file_uploader("Session calendar CSV (optional)", type="csv", key="calendar_csv")
    return mode, files, calendar


@st.cache_data(scope="session", show_spinner=False)
def parse(content, name, options):
    return data.parse_csv(content, name, **options)


def import_file(name, content, key, calendar=False):
    """Show the controls even when the current settings cannot parse the file."""
    def choice(label, options):
        selected = st.selectbox(label, list(options), key=f"{key}:{label}")
        return options[selected]

    with st.expander(f"{name} · Preview and import settings"):
        with st.container(horizontal=True):
            sep = choice("Delimiter", {"Auto": None, "Comma": ",", "Semicolon": ";", "Tab": "\t", "Pipe": "|"})
            header = choice("Header", {"Auto": None, "Present": True, "Absent": False})
            skip = st.number_input("Skip rows", 0, key=f"{key}:skip")
            encoding = choice("Encoding", {"UTF-8 / BOM": "utf-8-sig", "Windows-1252": "cp1252", "Latin-1": "latin1"})
        with st.container(horizontal=True):
            pos = st.number_input("Date column (0 for auto)", 0, key=f"{key}:date")
            fmt = choice("Date format", {"Auto": None, "ISO": "ISO", "Day first": "Day first",
                                         "Month first": "Month first"})
            decimal = thousands = None
            if not calendar:
                decimal = choice("Decimal", {"Auto": None, "Point": ".", "Comma": ","})
                thousands = choice("Thousands", {"Auto": None, "None": "", "Space": " ", "Comma": ",",
                                                 "Point": ".", "Apostrophe": "'"})
        options = dict(delimiter=sep, header=header, skip=skip, encoding=encoding,
                       date_column=pos-1 if pos else None, date_format=fmt, decimal=decimal, thousands=thousands)
        try:
            file = parse(content, name, options)
        except ValueError as exc:
            st.code(content[:500].decode(encoding, errors="replace"), language=None)
            raise ValueError(f"{name} · Check encoding, header and delimiter. {exc}") from exc
        settings = file.settings
        st.caption(f"Delimiter {settings['delimiter']!r} · Header {settings['header']} · "
                   f"Date column {settings['date_column']+1} · {settings['date_format']}")
        st.dataframe(file.raw.head(), alt=f"Original rows from {name}")
        preview = file.dates.rename("Date").to_frame()
        if not calendar:
            with st.container(horizontal=True):
                for i, label in file.labels.items():
                    mark = settings["decimals"][i]
                    alias = st.text_input(f"Column {i+1} · decimal {mark!r}", label, key=f"{key}:label:{i}")
                    file.labels[i] = alias.strip() or label
                    preview[f"{i+1} · {file.labels[i]}"] = file.values[i]
        st.dataframe(preview.head(), alt=f"Parsed observations from {name}")
    return file


def catalog(files):
    table = st.empty()
    rows, seen, series, names = [], {}, {}, set()
    for name, content in files:
        digest = sha256(content).hexdigest()
        label = f"{name} [{digest[:6]}]" if name in names else name
        names.add(name)
        row = {"File": label, "Status": "Ready"}
        rows.append(row)
        if digest in seen:
            row["Status"] = f"Identical to {seen[digest]} · skipped"
            continue
        seen[digest] = label
        key = f"{name}:{digest}"
        try:
            file = import_file(label, content, key)
        except ValueError as exc:
            row["Status"] = "Import failed"
            st.warning(str(exc))
            continue
        if file.dates.isna().any() or file.issues or not file.labels:
            row["Status"] = "Check settings"
        if not file.dates.count() or not file.labels:
            st.warning(f"{label} needs dates and a value column. Check delimiter, date column and date format.")
        for pos, issue in file.issues.items():
            st.warning(f"{label} · column {pos+1}. {issue}")
        row.update(From=file.dates.min(), To=file.dates.max(), Rows=len(file.raw),
                   Series=", ".join(file.labels.values()))
        if file.settings["date_column"] in file.issues or not file.dates.count():
            continue
        for pos, alias in file.labels.items():
            if pos not in file.issues:
                suffix = f" (column {pos+1})" if list(file.labels.values()).count(alias) > 1 else ""
                source_id = name if state.mode == "Local data" else key
                series[f"{source_id}:{pos}"] = (file, pos, f"{label} · {alias}{suffix}")
    table.dataframe(pd.DataFrame(rows), hide_index=True, alt="Import status, date coverage and available series")
    return series


def select_pair(series):
    ids, units = [], []
    for side in "XY":
        with st.container(horizontal=True):
            options = [k for k in series if k not in ids]
            key = f"leg_{side}"
            if state.get(key) not in options:
                state.pop(key, None)
            selected = st.selectbox(f"Series {side}", options, format_func=lambda k: series[k][2], key=key)
            ids.append(selected)
            units.append(st.selectbox(f"{side} unit", list(data.FACTORS)))
    return [series[k] for k in ids], units


def prepare(mode, series, calendar):
    sessions = calendar_id = None
    if calendar is not None:
        content = calendar.getvalue()
        file = import_file(calendar.name, content, "calendar:" + sha256(content).hexdigest(), calendar=True)
        sessions = data.read_calendar(file)
        calendar_id = (file.digest, file.settings)
    with st.sidebar:
        selected, units = select_pair(series)
        first, last = (f.dates for f, _, _ in selected)
        dates = st.date_input("Narrow date range", value=[], min_value=min(first.min(), last.min()).date(),
                              max_value=max(first.max(), last.max()).date(), format="YYYY-MM-DD")
        if len(dates) == 1:
            raise ValueError("Select an end date or clear the range.")
        basis = st.radio("Time basis", ["Expected sessions", "Common observations"])
        clock = "session" if basis == "Expected sessions" else "common"
        st.caption("The default calendar is Monday to Friday. Supply actual sessions for holidays or other frequencies.")
    identity = (mode, state.leg_X, state.leg_Y, [(f.digest, pos, f.settings, f.labels[pos]) for f, pos, _ in selected],
                units, dates, clock, calendar_id)
    confirm_key = "confirm:" + sha256(repr(identity).encode()).hexdigest()
    confirmed = state.get(confirm_key, False)
    identity = (identity, confirmed)
    if state.get("prepared", {}).get("inputs") != identity:
        clear_from("prepared")
        (left, x, _), (right, y, _) = selected
        start, end = dates or (None, None)
        pair, report = data.load_pair(left, x, y, units, sessions, y_source=right, start=start, end=end,
                                     clock=clock, confirmed=confirmed, return_report=True)
        state.prepared = dict(inputs=identity, pair=pair, report=report)
    pair, report = state.prepared["pair"], state.prepared["report"]
    show_cleaning(pair, report)
    if clock == "common":
        st.warning("Only complete joint observations are used. Calendar time between observations can vary.")
        st.checkbox("I confirm that one step means one successive joint observation.", key=confirm_key)
    return pair, report


def show_cleaning(pair, report):
    st.subheader("Pair and cleaning report")
    st.dataframe(report["examples"], hide_index=True, alt="Original quotes and conversions to basis points")
    if report["interval"]:
        start, end = report["interval"]
        if start <= end:
            basis = "Common observations" if pair.attrs["clock"] == "common" else report["calendar"]
            st.caption(f"{start:%Y-%m-%d} to {end:%Y-%m-%d} · {basis} · "
                       f"{len(pair.attrs['sessions'])} grid dates · {len(pair)} complete pairs")
            dx, dy = report["spacing"]
            if dx and dy:
                st.caption(f"Median days between valid quotes · X {dx:g} · Y {dy:g}. "
                           f"Calendar checks use {report['calendar']}.")
            st.dataframe(pd.DataFrame([report["counts"]], index=["Before calendar"]),
                         alt="Dates with both, one or neither quote before calendar exclusions")
    counts = [(k, len(v)) for k, v in report.items() if isinstance(v, list) and v and k != "issues"]
    if counts:
        st.dataframe(pd.DataFrame(counts, columns=["Check", "Dates"]), hide_index=True,
                     alt="Exclusions, missing dates and quote warnings by reason")
    with st.expander("Cleaned observations and row details"):
        st.dataframe(pd.DataFrame(pair), alt="Paired quotes in basis points on the selected grid")
        if not report["details"].empty:
            st.dataframe(report["details"], hide_index=True, alt="Original row numbers, values and suggested fixes")
        for check, _ in counts:
            st.text(f"{check} · " + ", ".join(str(d.date()) for d in report[check]))
        if not report["gaps"].empty:
            st.dataframe(report["gaps"], alt="Elapsed calendar days between joint observations")
    if report["issues"]:
        st.warning(" ".join(report["issues"]), title="Review")


def configure(pair, report):
    x, y = pair.columns
    common = pair.attrs["clock"] == "common"
    st.subheader("Spread")
    estimate = st.checkbox("Estimate β")
    beta = None if estimate else st.number_input("Fixed β", value=1., format="%.8g")
    st.caption(f"{x} − {beta if beta is not None else 'β'} × {y} (bp)")
    with st.container(horizontal=True):
        bins = st.number_input("Buckets", min_value=1, value=12)
        dt = st.number_input("Δt per joint observation" if common else "Δt per session", value=1., format="%.8g")
    with st.expander("Tests and charts"):
        terms = {"Constant": "c", "Constant and trend": "ct"}
        regression = tuple(terms[st.selectbox(f"{leg} deterministic terms", list(terms))] for leg in "XY")
        level = st.number_input("Significance (%)", 1., 10., 5., .5) / 100
        breaks = st.multiselect("Suspected breaks", [x, y])
        spread_break = st.checkbox("Suspected spread break")
        window = st.number_input("Rolling window", 2, value=126)
        lags = st.number_input("Chart lags", 1, value=30)
        st.caption("Short samples use smaller windows and lag counts. Test lags are selected separately.")
    if beta == 0 or dt <= 0:
        raise ValueError("Use a nonzero fixed β and a positive time step.")
    settings = dict(beta=beta, bins=bins, dt=dt, regression=regression, level=level,
                    breaks=breaks, check_spread_break=spread_break)
    identity = (settings, window, lags)
    clicked = st.button("Run diagnostics", type="primary", width="stretch", disabled=bool(report["issues"]))
    screen = action("screen", identity, clicked, main.screen_pair, pair, report, **settings)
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
    if fitted["spread"].attrs["clock"] == "common":
        st.caption("Horizons count joint observations. Elapsed and first-passage times use Δt per joint observation.")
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
    mode, files, calendar = source_controls()
    if not files:
        clear_from("prepared")
        st.info("Select local CSVs or upload exports with a date column and one or more value columns.")
        st.stop()
    series = catalog(files)
    if len(series) < 2:
        clear_from("prepared")
        st.info("Provide two distinct series. Check date and number settings or add another file.")
        st.stop()
    pair, report = prepare(mode, series, calendar)
    with st.sidebar:
        screen = configure(pair, report)
except ERRORS as exc:
    clear_from("prepared")
    st.error(f"Check the selected files, dates, session calendar and settings. {exc}")
    st.stop()

if screen is not None:
    show_screen(screen)
    if screen["empirical"] is not None:
        model_panel(screen)
