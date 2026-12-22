"""An interactive Chapter 2 report for one curve spread or supplied series."""

from hashlib import sha256

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import data
import main
import mean_reversion as mr
from models import CHOICES, CUBIC, EMPIRICAL, OU, QUADRATIC
from spread import history, latest
from strategy import execution, horizon_risk


state = st.session_state
parse = st.cache_data(scope="session", show_spinner=False)(data.parse_csv)
ERRORS = (OSError, KeyError, TypeError, IndexError, RuntimeError, *mr.FIT_ERRORS)


def clear_results():
    for key in ("direction", "target", "reference", "stop", "deadline", "window", "cost", "carry", "horizons"):
        state.pop(key, None)


def reset():
    clear_results()
    for key in ("study", "prepared", "model", "bins"):
        state.pop(key, None)


def change_source():
    reset()
    for key in ("leg_0", "leg_1", "unit_0", "unit_1", "dates", "annual", "clock", "calendar_csv"):
        state.pop(key, None)


def local_files():
    refresh = st.button("Refresh data")
    available = data.local_files()
    missing = set(state.get("library", [])) - set(available)
    if missing:
        st.warning("No longer available · " + ", ".join(sorted(missing)))
        state.library = [name for name in state.library if name not in missing]
    names = st.multiselect("Local CSV files", available, key="library", persist_state="session",
                           help=f"Add CSV files to {data.RAW_DIR} and refresh.")
    cached = {} if refresh else state.get("local", {})
    state.local = {}
    for name in names:
        try:
            state.local[name] = cached[name] if name in cached else data.read_local(name)
        except (OSError, ValueError) as exc:
            st.warning(f"Cannot read {name}. Check access and refresh. {exc}")
    return list(state.local.items())


def import_file(name, content, key, calendar=False):
    def choice(label, options):
        selected = st.selectbox(label, list(options), key=f"{key}:{label}", persist_state="session")
        return options[selected]

    with st.expander(f"{name} · Preview and import settings", on_change="rerun") as panel:
        with st.container(horizontal=True):
            sep = choice("Delimiter", {"Auto": None, "Comma": ",", "Semicolon": ";", "Tab": "\t", "Pipe": "|"})
            header = choice("Header", {"Auto": None, "Present": True, "Absent": False})
            skip = st.number_input("Skip rows", 0, key=f"{key}:skip", persist_state="session")
            encoding = choice("Encoding", {"UTF-8 / BOM": "utf-8-sig", "Windows-1252": "cp1252", "Latin-1": "latin1"})
        with st.container(horizontal=True):
            pos = st.number_input("Date column (0 for auto)", 0, key=f"{key}:date", persist_state="session")
            fmt = choice("Date format", {"Auto": None, "ISO": "ISO", "Day first": "Day first", "Month first": "Month first"})
            decimal = thousands = None
            if not calendar:
                decimal = choice("Decimal", {"Auto": None, "Point": ".", "Comma": ","})
                thousands = choice("Thousands", {"Auto": None, "None": "", "Space": " ", "Comma": ",",
                                                 "Point": ".", "Apostrophe": "'"})
        try:
            file = parse(content, name, parse_values=False, delimiter=sep, header=header, skip=skip, encoding=encoding,
                         date_column=pos-1 if pos else None, date_format=fmt, decimal=decimal, thousands=thousands)
        except ValueError as exc:
            st.code(content[:500].decode(encoding, errors="replace"), language=None)
            raise ValueError(f"{name} · Check import settings. {exc}") from exc
        if panel.open:
            settings = file.settings
            st.caption(f"Delimiter {settings['delimiter']!r} · Header {settings['header']} · "
                       f"Date column {settings['date_column']+1} · {settings['date_format']}")
            st.dataframe(file.raw.head(), alt=f"Original rows from {name}")
            st.dataframe(file.dates.head().rename("Date"), alt=f"Parsed dates from {name}")
        if not calendar:
            for i, label in file.labels.items():
                alias = f"{key}:label:{i}"
                if panel.open:
                    st.text_input(f"Column {i+1} name", label, key=alias, persist_state="session")
                file.labels[i] = state.get(alias, label).strip() or label
    return file


def catalog(files):
    seen, names, series = {}, set(), {}
    for name, content in files:
        digest = sha256(content).hexdigest()
        if digest in seen:
            st.caption(f"{name} duplicates {seen[digest]} and was skipped.")
            continue
        label = f"{name} [{digest[:6]}]" if name in names else name
        names.add(name)
        seen[digest] = label
        key = f"{name}:{digest}"
        try:
            file = import_file(label, content, key)
        except ValueError as exc:
            st.warning(str(exc))
            continue
        for pos, issue in file.issues.items():
            st.warning(f"{label} · column {pos+1}. {issue}")
        if not file.dates.count() or not file.labels:
            st.warning(f"Check the dates, delimiter and value columns in {label}.")
            continue
        for pos, alias in file.labels.items():
            if pos not in file.issues and file.settings["date_column"] not in file.issues:
                suffix = f" ({pos+1})" if list(file.labels.values()).count(alias) > 1 else ""
                series[f"{key}:{pos}"] = (file, pos, f"{label} · {alias}{suffix}")
    return series


def data_view():
    with st.container(horizontal=True):
        idea = st.radio("Input", ["Curve spread", "Supplied series"], horizontal=True, key="input", on_change=change_source)
        mode = st.radio("Source", ["Local data", "Upload files"], horizontal=True, key="mode", on_change=change_source)
    pair = idea == "Curve spread"
    if pair:
        st.caption("Use comparable yields from one curve. The longer tenor comes first.")
    if mode == "Local data":
        files = local_files()
    else:
        uploaded = st.file_uploader("Series CSVs", type="csv", accept_multiple_files=True, key="uploads")
        files = [(f.name, f.getvalue()) for f in uploaded]
    series = catalog(files)
    roles = ["Longer tenor yield", "Shorter tenor yield"] if pair else ["Supplied series"]
    selected, units = [], []
    for i, role in enumerate(roles):
        options = [k for k in series if i == 0 or k != state.leg_0]
        if state.get(f"leg_{i}") not in options:
            state.pop(f"leg_{i}", None)
        with st.container(horizontal=True):
            key = st.selectbox(role, options, index=None, format_func=lambda k: series[k][2], key=f"leg_{i}")
            unit = st.selectbox(f"Unit for {role.lower()}", list(data.FACTORS), index=None, key=f"unit_{i}",
                                accept_new_options=not pair, width=210,
                                placeholder="Choose a unit" if pair else "Choose or type a unit")
        if key and unit:
            selected.append(series[key])
            units.append(unit)
    if len(selected) != len(roles):
        reset()
        st.info("Choose a column and unit for each input.")
        return
    to_bp = not pair and units[0] in ("percent", "decimal") and st.checkbox("Convert this rate to bp")
    annual = st.selectbox("Time scale", list(main.CLOCKS), format_func=lambda n: main.CLOCKS[n], key="annual",
                          help="Use observation steps unless a year convention is justified. "
                               "Trading days count a weekend gap as one step.")
    sessions = calendar_id = None
    with st.expander("Details · dates and calendar"):
        dates = st.date_input("Date range", [], min_value=min(f.dates.min() for f, _, _ in selected).date(),
                              max_value=max(f.dates.max() for f, _, _ in selected).date(),
                              key="dates", format="YYYY-MM-DD")
        clock = st.radio("Calendar", ["common", "session"], key="clock",
                         format_func=lambda k: "Observed dates" if k == "common" else "Supplied calendar")
        if clock == "session":
            calendar = st.file_uploader("Expected observation dates", type="csv", key="calendar_csv")
            if not calendar:
                reset()
                st.info("Supply the expected dates in order.")
                return
            content = calendar.getvalue()
            file = import_file(calendar.name, content, "calendar:" + sha256(content).hexdigest(), calendar=True)
            sessions = data.read_calendar(file)
            calendar_id = (file.digest, file.settings)
    if len(dates) == 1:
        raise ValueError("Select an end date or clear the range.")
    inputs = (idea, mode, [(f.digest, pos, f.settings, label) for f, pos, label in selected],
              units, to_bp, dates, clock, calendar_id, annual)
    if state.get("prepared", {}).get("inputs") != inputs:
        reset()
        left, x, _ = selected[0]
        right, y, _ = selected[1] if pair else (None, None, None)
        start, end = dates or (None, None)
        sample = main.load_variable(left, x, y, units, sessions, idea="curve" if pair else "series", to_bp=to_bp,
                                    y_source=right, start=start, end=end, clock=clock)
        state.prepared = dict(inputs=inputs, sample=sample)
    quotes, report, s = state.prepared["sample"]
    cleaning(quotes, report)
    if report["issues"]:
        st.warning(" ".join(report["issues"]))
        return
    main.time_step(s.index, annual)
    st.text(latest(quotes, s))
    if "study" not in state:
        if not st.button("Analyze", type="primary", key="analyze"):
            return
        state.study = main.diagnostics(s, annual=annual)
    return state.study, quotes


def cleaning(quotes, report):
    st.write(main.sample_summary(quotes, report))
    st.caption("One step per retained observation. Calendar gaps can vary. No missing quotes are filled.")
    if report.get("warning"):
        st.warning(report["warning"])
    checks = data.date_checks(report)
    if checks:
        st.caption(" · ".join(f"{name} ({len(dates)})" for name, dates in checks.items()))
    with st.expander("Conversions, exclusions and cleaned data", on_change="rerun") as panel:
        if panel.open:
            st.dataframe(report["examples"], hide_index=True, alt="Original quotes and normalized values")
            st.dataframe(pd.DataFrame([report["counts"]]), hide_index=True, alt="Quote availability before exclusions")
            if report.get("spacing"):
                st.caption(f"Median calendar days between valid quotes · {report['spacing']}")
            for check, dates in checks.items():
                st.text(f"{check} · " + ", ".join(str(d.date()) for d in dates))
            if not report["details"].empty:
                st.dataframe(report["details"], hide_index=True, alt="Excluded rows and suggested fixes")
            if not report["gaps"].empty:
                st.dataframe(report["gaps"], alt="Elapsed calendar days between retained observations")
            st.dataframe(quotes, alt="Cleaned quotes in their normalized units")


def figure(source, alt):
    """Build optional plots on demand and keep display errors local."""
    fig = None
    try:
        fig = source() if callable(source) else source
        st.pyplot(fig, alt=alt, width="stretch")
    except ERRORS as exc:
        st.warning(f"Chart unavailable. {exc}")
    finally:
        if fig is not None:
            plt.close(fig)


def panel(title, fig, caption):
    st.subheader(title)
    figure(fig, f"{title}. {caption}")
    st.caption(caption)


def model_view(study):
    s, dt = study["spread"], study["dt"]
    st.header("2. Model")
    if len(s) < 2:
        st.info("At least two observations are needed to measure changes.")
        return
    graphs = st.container()
    with st.expander("Details · intervals and estimates"):
        bins = st.number_input("Equal-width intervals", 3, 100, 10, key="bins")
        details = st.container()
    kind = st.selectbox("Choose a model", list(CHOICES), index=None, key="model",
                        help="\n\n".join(f"**{name}** · {guide}" for name, guide in CHOICES.items()),
                        placeholder="Leave blank to stop with the empirical evidence")
    if bins != study["bins"]:
        if study["kind"] == EMPIRICAL:
            clear_results()
        main.regroup(study, bins)
    if kind != study["kind"]:
        clear_results()
        main.fit_model(study, kind)
    table = study["empirical"]
    with graphs:
        st.caption(f"{len(table)} intervals · {len(s)-1:,} changes · {main.CLOCKS[study['annual']]} · "
                   "First-order estimates with approximate standard errors. Shading marks the current interval.")
        for item in mr.diagnostic_figure(table, s, dt):
            panel(*item)
    details.dataframe(table, alt="Starting ranges, counts, coefficient estimates and standard errors")
    if not kind:
        return
    st.caption(CHOICES[kind])
    if study["error"]:
        st.warning(study["error"])
        return
    fit = study["fit"]
    model = fit["model"]
    for warning in model.warnings:
        st.warning(warning)
    if kind == EMPIRICAL:
        st.write(f"Used {len(table)} of {bins} requested intervals, requiring at least 30 changes in each. "
                 "The match is mechanical. Independent Gaussian shocks use the current interval once per step. "
                 "Outside the observed starting range, paths move freely using the nearest outer coefficients.")
        st.caption("The count rule cannot guarantee reliable estimates. Current interval sensitivity follows.")
        if "sensitivity" not in fit:
            fit["sensitivity"] = mr.sensitivity(s, table, dt)
        st.dataframe(fit["sensitivity"], hide_index=True, alt="Local mean and count across interval choices")
    else:
        method = "Exact conditional MLE" if kind == OU else "Approximate Gaussian PMLE"
        st.write(f"{method} · All {len(s)-1:,} transitions")
    check = fit["check"]
    if isinstance(check, str):
        st.warning(check)
    else:
        errors = check["errors"]
        st.write(f"Final {len(errors):,} changes · Forecast RMSE {check['rmse']:.4g} vs "
                 f"{check['baseline']:.4g} {s.attrs['unit']} for zero change. "
                 f"Standardized errors have mean {errors.mean():.3f} and SD {errors.std():.3f}.")
        st.caption("The first 80% of changes determined the frozen forecast model. Repeated inspection "
                   "limits the independence of this check.")
    with st.expander("Fit details", on_change="rerun") as details:
        if details.open:
            formulas = {OU: "f = −κ(x − μ), g = σ", QUADRATIC: "f = −κ(x − μ), g² = σ₀² + q(x − m)²",
                        CUBIC: "f = −κ(x − μ) − c(x − μ)³, g = σ",
                        EMPIRICAL: "Next level = x + h fⱼ + √h gⱼ Z, with Z standard normal"}
            st.write(formulas[kind])
            if kind != EMPIRICAL:
                st.caption(f"Parameters in {s.attrs['unit']} and {'steps' if dt == 1 else 'years'} · "
                           f"Log likelihood {fit['likelihood']:.3f}")
                st.text("  ·  ".join(f"{k} = {v:.6g}" for k, v in model.params.items()))
            if isinstance(check, dict):
                st.caption(f"{check['outside']} prediction starts outside the training range.")
                figure(mr.error_plot(check["errors"]), "Held-out standardized errors and autocorrelations of errors and squares")
    if not fit["approved"] and st.button("Use this model", type="primary", key="accept"):
        main.accept(study)
    return fit["approved"]


def forecast_view(study):
    st.header("3. Forecast and risk")
    s, annual, fit = study["spread"], study["annual"], study["fit"]
    start, unit, model = s.iloc[-1], s.attrs["unit"], fit["model"]
    default = main.horizons(annual)
    with st.expander("Details · horizons, costs and carry"):
        raw = st.text_input("Horizons in observation steps", ", ".join(map(str, default.values())), key="horizons")
        steps = [int(x) for x in raw.split(",")]
        horizons = default if steps == list(default.values()) else main.horizons(annual, steps)
        cost = st.number_input(f"Cost per side ({unit})", min_value=0., key="cost", format="%.6f")
        carry = st.number_input(f"Carry per long unit per step ({unit})", value=0., key="carry", format="%.6f")
    deadline = annual or max(steps)
    paths = main.scenarios(study, max(deadline, max(steps)))
    mean = fit["mean"]
    st.write(f"Current {start:.6g} {unit} · {main.CLOCKS[annual]} · {len(paths):,} common paths")
    if mean is not None:
        st.write(f"Model long-run mean {mean:.6g} {unit}")
    if model.kind in (OU, QUADRATIC):
        life = np.log(2)/model.params["kappa"]
        time = f"{life:.5g} years · " if annual else ""
        st.write(f"Expected-gap half-life · {time}{life/model.dt:.2f} observations")
    if model.kind == OU:
        st.write(f"Stationary SD {fit['reference'].std():.5g} {unit}")
    st.caption(fit["note"])
    initial = None if mean is None or start == mean else int(start > mean)
    side = st.radio("Direction", ["Long spread", "Short spread"], index=initial, horizontal=True, key="direction")
    direction = None if side is None else 1 if side == "Long spread" else -1
    st.subheader("2.22 · Conditional densities")
    figure(lambda: mr.forecasts(model, paths, horizons, fit["reference"], unit),
           f"Conditional densities around the current level of {start:.6g} {unit}. {fit['note']}")
    table = horizon_risk(model, paths, horizons, direction, annual, cost, carry)
    st.dataframe(table, alt=f"Forecast levels and horizon risk per spread unit in {unit}")
    st.caption(f"One unit · Levels, SD and net changes in {unit}. P(above) compares the ending level with today. "
               "Probability SEs measure Monte Carlo error. Forecasts hold parameters fixed. "
               "Bond positions require separate sizing, hedging and financing.")
    if model.kind == EMPIRICAL:
        st.caption("P(left range) counts paths ever outside the observed starting range, including today.")
    if annual and direction:
        st.caption("Annualized Sharpe is a hypothetical comparison assuming independent repeated opportunities.")
    with st.expander("Estimation uncertainty", on_change="rerun") as panel:
        if panel.open:
            if "refits" not in fit:
                with st.spinner("Refitting 100 histories from the first observation…"):
                    fit["refits"] = mr.bootstrap(s, model)
            summary, failed = fit["refits"]
            st.caption(f"{failed} of 100 refits failed. Summaries require 40 valid estimates per row. "
                       "Each simulation uses the original length and clock.")
            if model.kind == EMPIRICAL:
                st.caption("Fixed intervals have open tails. Each point needs 30 changes and positive volatility.")
            st.dataframe(summary, alt="Refit bias, standard errors, empirical quantiles and supported counts")
    passage_view(study, direction, deadline, cost, carry)


@st.fragment
def passage_view(study, direction, initial_deadline, cost, carry):
    st.header("4. First passage and execution")
    s, fit = study["spread"], study["fit"]
    start, unit, mean = float(s.iloc[-1]), s.attrs["unit"], fit["mean"]
    with st.container(horizontal=True):
        target = st.number_input(f"Target ({unit})", value=None if mean is None else float((mean+start)/2),
                                 key="target", format="%.6f")
        stop = st.number_input(f"Adverse stop ({unit}, optional)", value=None, key="stop", format="%.6f")
        deadline = st.number_input("Deadline in steps", 1, main.MAX_STEPS, initial_deadline, key="deadline")
    reference = mean if mean is not None else st.number_input(
        f"User reference ({unit}, optional)", value=None, key="reference", format="%.6f")
    paths = main.scenarios(study, deadline)[:, :deadline+1]
    if "refinement" in fit:
        st.caption(fit["refinement"])
    st.caption(f"Monitored once per observation · {main.CLOCKS[study['annual']]}. Unhit paths are censored at "
               f"step {deadline} and remain in probability denominators. A mean among hits depends on this deadline.")
    hits = {}
    label = "Mean" if mean is not None else "User reference"
    for number, name, level in [("2.23", "Target", target), ("2.24", label, reference)]:
        if level is None:
            st.info(f"{number} · Enter a {name.lower()} to see first passage. No stable model mean is available.")
            continue
        hits[name] = mr.passage(paths, level)
        title = f"{number} · {name} at {level:.6g} {unit}"
        panel(title, *mr.passage_figure(hits[name], deadline, name))
    if stop is not None:
        if (direction and direction*(stop-start) >= 0) or (target is not None and
                (stop-start)*(target-start) > 0) or stop == start:
            st.warning("Place an adverse stop opposite the target and against the chosen exposure.")
        else:
            hits["Stop"] = mr.passage(paths, stop)
    if not hits:
        return
    window = (0, 1)
    if deadline > 1:
        window = st.slider("Window in steps · exclude the start, include the end", 0, deadline,
                           (5, 10) if deadline >= 10 else (0, deadline), key="window")
    st.caption("Cumulative probabilities of ever crossing each level differ from terminal probabilities. "
               "The last row subtracts the two cumulative probabilities. The exit race uses the same paths.")
    table = mr.passage_table(hits, deadline, window)
    st.dataframe(table, alt="Marginal crossings by deadline, selected window and competing exits when a stop is set")
    st.caption(f"Maximum Monte Carlo SE per probability {0.5/np.sqrt(len(paths)):.2%}.")
    if not direction:
        st.caption("Choose a direction above for execution comparisons.")
        return
    with st.expander("Execution comparisons", on_change="rerun") as panel_view:
        if panel_view.open:
            rules = {name: times for name, times in hits.items() if name != "Stop"}
            if "Target" in hits and "Stop" in hits:
                rules["Target or stop"] = np.minimum(hits["Target"], hits["Stop"])
            if rules:
                st.caption(f"Enter immediately. Exit at the first observed crossing or close at step {deadline}. "
                           f"Net changes in {unit} include carry and both costs.")
                settings = (direction, target, reference, stop, deadline, cost, carry)
                if fit.get("exits") != settings:
                    fit["execution"] = execution(paths, direction, rules, cost, carry)
                    fit["exits"] = settings
                st.dataframe(fit["execution"], alt=f"Net results in {unit} for exit rules on common paths")
            else:
                st.info("Enter a target or reference to compare rules.")


st.set_page_config(page_title="Curve spread research · Chapter 2")
st.title("Curve spread research")
st.header("1. History")
try:
    prepared = data_view()
except ERRORS as exc:
    reset()
    st.error(str(exc))
    prepared = None
if prepared:
    study, quotes = prepared
    for item in history(study["spread"], quotes):
        panel(*item)
    try:
        if model_view(study):
            forecast_view(study)
    except ERRORS as exc:
        st.error(str(exc))
