"""Chapter 2 · One economic variable, with the current sample kept in session memory."""

from dataclasses import replace
from hashlib import sha256

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import data
import main
import models
from mean_reversion import diagnostic_figure, error_plot, validation
from mean_reversion import MIN_BOOTSTRAP
from spread import IDEAS, UNAVAILABLE, history, latest, rolling


state = st.session_state
parse = st.cache_data(scope="session", show_spinner=False)(data.parse_csv)
ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError, RuntimeError, np.linalg.LinAlgError)


def reset(stage):
    """Invalidate only this stage and its dependents. Navigation never calls reset."""
    if "study" in state:
        state.study.update(approval=None, current=None)
    stages = {"fit": ("fitted", "outputs", "risk_review", "fit_error", "preview"),
              "editor": ("draft", "saved", *(key for key in state if key.startswith("draft:"))),
              "time": ("history", "next_fit", "compare_ids", "rule_table"),
              "data": ("study", "prepared")}
    for name, keys in stages.items():
        for key in keys:
            state.pop(key, None)
        if name == stage:
            break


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


def uploads(key, label, multiple=False):
    """Keep earlier uploads when the widget remounts. Re-uploading a name replaces that file."""
    saved, prior = key + "_files", key + "_prior"
    if key not in state:
        state[prior] = state.get(saved, [])
    current = st.file_uploader(label, type="csv", accept_multiple_files=multiple, key=key)
    batch = [(f.name, f.getvalue()) for f in (current if multiple else [current]) if f]
    names = {name for name, _ in batch}
    kept = [(n, b) for n, b in state.get(prior, []) if n not in names] if multiple or not batch else []
    if kept:
        st.caption("In this session · " + ", ".join(name for name, _ in kept))
        st.button("Clear previous " + label, on_click=state.pop, args=(prior, None))
    state[prior], state[saved] = kept, kept + batch
    return state[saved]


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
            file = parse(content, name, delimiter=sep, header=header, skip=skip, encoding=encoding,
                         date_column=pos-1 if pos else None, date_format=fmt, decimal=decimal, thousands=thousands)
        except ValueError as exc:
            st.code(content[:500].decode(encoding, errors="replace"), language=None)
            raise ValueError(f"{name} · Check import settings. {exc}") from exc
        if panel.open:
            settings = file.settings
            st.caption(f"Delimiter {settings['delimiter']!r} · Header {settings['header']} · "
                       f"Date column {settings['date_column']+1} · {settings['date_format']}")
            st.dataframe(file.raw.head(), alt=f"Original rows from {name}")
            preview = file.dates.head().rename("Date").to_frame()
            if not calendar:
                preview = preview.join(file.values.head().rename(columns=lambda i: f"Column {i+1}"))
            st.dataframe(preview, alt=f"Parsed observations from {name}")
        if not calendar:
            for i, label in file.labels.items():
                alias = f"{key}:label:{i}"
                if panel.open:
                    st.text_input(f"Column {i+1} · decimal {settings['decimals'][i]!r}", label, key=alias, persist_state="session")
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

def choose(idea):
    if state.get("idea") != idea:
        reset("data")
        for key in ("leg_0", "leg_1", "unit_0", "unit_1", "reverse", "note", "clock", "dates",
                    "calendar_csv_files", "calendar_csv_prior"):
            state.pop(key, None)
    state.update(idea=idea, step="Data")


def trade_menu():
    st.title("What would you like to study?")
    st.caption("Choose a relationship, then supply your quotes. Equal tenor does not imply equal duration. "
               "The subtraction order defines the series. Position size and direction come later.")

    def option(key):
        name, example, roles, _ = IDEAS[key]
        with st.container(border=True):
            st.button(name, width="stretch", on_click=choose, args=(key,))
            st.write(example)
            st.caption(" minus ".join(roles))

    keys = list(IDEAS)
    for row in (keys[:2], keys[2:4]):
        for column, key in zip(st.columns(2), row):
            with column:
                option(key)
    with st.expander("More comparisons"):
        for key in keys[4:-1]:
            option(key)
    st.button(IDEAS["series"][0], type="tertiary", on_click=choose, args=("series",))
    st.subheader("Unavailable with current inputs")
    first = st.container()
    rest = st.expander("Other unavailable constructions")
    for i, (name, reason) in enumerate(UNAVAILABLE.items()):
        with (first if i < 3 else rest).container(horizontal=True, vertical_alignment="center"):
            st.button(name, disabled=True, help=reason)
            st.caption(reason)


def data_view():
    name, _, roles, guidance = IDEAS[state.idea]
    st.subheader(name)
    st.caption(guidance)
    st.text_input("Research note (optional)", key="note", persist_state="session",
                  placeholder="Why might this converge? What would invalidate the idea?")
    with st.container(horizontal=True, vertical_alignment="bottom"):
        mode = st.radio("Source", ["Local data", "Upload files"], horizontal=True, key="mode", persist_state="session")
        files = local_files() if mode == "Local data" else uploads("uploads", "Series CSVs", True)
    series = catalog(files)
    choices = data.VOL_FACTORS if state.idea == "swaption" else data.FACTORS
    if state.idea == "series":
        choices = data.FACTORS | data.VOL_FACTORS
    selected, units = [], []
    for i, role in enumerate(roles):
        options = [k for k in series if i == 0 or k != state.leg_0]
        if state.get(f"leg_{i}") not in options:
            state.pop(f"leg_{i}", None)
        with st.container(horizontal=True):
            key = st.selectbox(role, options, index=None, format_func=lambda k: series[k][2],
                               key=f"leg_{i}", persist_state="session")
            unit = st.selectbox(f"Unit for {role.lower()}", choices, index=None, key=f"unit_{i}",
                                persist_state="session", width=210)
        if key and unit:
            selected.append(series[key])
            units.append(unit)
    if len(selected) != len(roles):
        reset("data")
        st.info("Choose the source column and unit for each quote. Add CSV files if needed.")
        return
    reverse = state.idea not in ("series", "breakeven") and st.checkbox(
        "Reverse the subtraction", key="reverse", persist_state="session")
    sessions = calendar_id = None
    with st.expander("Details · dates and calendar"):
        dates = st.date_input("Date range", [], min_value=min(f.dates.min() for f, _, _ in selected).date(),
                              max_value=max(f.dates.max() for f, _, _ in selected).date(),
                              key="dates", persist_state="session", format="YYYY-MM-DD")
        common = "Use common observation dates" if len(roles) == 2 else "Use recorded observation dates"
        clock = st.radio("Time basis", ["common", "session"], key="clock", persist_state="session",
                         format_func=lambda k: common if k == "common" else "Use a supplied calendar")
        if clock == "session":
            calendar = uploads("calendar_csv", "Expected observation dates")
            if not calendar:
                reset("data")
                st.info("Supply the expected dates in order.")
                return
            name, content = calendar[0]
            file = import_file(name, content, "calendar:" + sha256(content).hexdigest(), calendar=True)
            sessions = data.read_calendar(file)
            calendar_id = (file.digest, file.settings)
    if len(dates) == 1:
        raise ValueError("Select an end date or clear the range.")
    inputs = (state.idea, mode, [(f.digest, pos, f.settings, label) for f, pos, label in selected],
              units, dates, clock, calendar_id, reverse)
    if state.get("prepared", {}).get("inputs") != inputs:
        reset("data")
        left, x, _ = selected[0]
        right, y, _ = selected[1] if len(selected) == 2 else (None, None, None)
        start, end = dates or (None, None)
        sample = main.load_variable(left, x, y, units, sessions, idea=state.idea, reverse=reverse,
                                    y_source=right, start=start, end=end, clock=clock)
        state.prepared = dict(inputs=inputs, sample=sample)
    quotes, report, s = state.prepared["sample"]
    cleaning(quotes, report)
    if report["issues"]:
        st.warning(" ".join(report["issues"]))
        return
    st.text(latest(quotes, s))
    if len(s) > 1:
        change = s.iloc[-1] - s.iloc[-2]
        move = "Change" if len(roles) == 1 else "Widened" if change > 0 else "Narrowed" if change < 0 else "Unchanged"
        st.caption(f"{move} · {change:+.6g} {s.attrs['unit']} since the previous observation")
    if st.button("Analyze", type="primary"):
        if "study" not in state:
            state.study = main.diagnostics(s, plot=False)
        state.step = "Diagnostics"
        st.rerun()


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
        st.pyplot(fig, alt=alt)
    except ERRORS as exc:
        st.warning(f"Chart unavailable. {exc}")
    finally:
        if fig is not None:
            plt.close(fig)


def intervals(study):
    with st.container(horizontal=True):
        bins = st.number_input("Intervals", 1, value=study["bins"], width=140)
        dt = st.number_input("Time per observation", value=study["dt"], format="%.10g", width=190,
                             help="Leave at 1 for observation time. Change only with a justified equal-time mapping.")
    if (bins, dt) != (study["bins"], study["dt"]):
        number = state.get("fitted", {}).get("id")
        reset("time" if dt != study["dt"] else "fit")
        study["dt"] = dt
        main.regroup(study, bins, plot=False)
        if study["empirical"] is not None and number in state.get("history", {}):
            state.fitted = main.restore_fit(study, state.history[number])
    if study["empirical"] is None:
        st.warning(study["diagnostic_error"])
        return False
    return True


def diagnostics_view(study):
    s = study["spread"]
    figure(lambda: history(s), "Levels and changes between successive observations")
    if not intervals(study):
        return
    table = study["empirical"]
    figure(lambda: diagnostic_figure(table, study["dt"], unit=s.attrs["unit"]),
           "Drift, diffusion, approximate standard errors and counts by starting level")
    st.caption("A downward drift crossing suggests an equilibrium. Higher diffusion in the tails suggests changing risk. "
               "Sparse intervals are uncertain. These plots cannot establish stationarity.")
    with st.expander("Details · intervals and rolling statistics", on_change="rerun") as panel:
        if panel.open:
            st.dataframe(table.style.format(precision=5, na_rep=""), alt="Interval estimates and approximate standard errors")
            quotes = state.prepared["sample"][0]
            if len(quotes.columns) == 2 and len(quotes) > 2:
                x, y = quotes.columns
                with np.errstate(invalid="ignore", divide="ignore"):
                    correlations = [q[x].corr(q[y]) for q in (quotes, quotes.diff())]
                levels, changes = [f"{r:.3f}" if np.isfinite(r) else "unavailable" for r in correlations]
                st.caption(f"Descriptive correlation · levels {levels} · changes {changes}")
            window = st.number_input("Rolling window", 2, value=max(2, min(126, len(s)//2)))
            figure(lambda: rolling(s, window, quotes), "Source levels and rolling statistics")
    if s.nunique() == 1:
        st.info("A constant series cannot identify a diffusion. Choose a sample with variation to estimate a model.")
    elif st.button("Review model" if "fitted" in state else "Specify model", type="primary"):
        state.step = "Model"
        st.rerun()


def equation(spec, components):
    drift, diffusion = components
    st.latex(rf"dS_t = {drift.latex}\,dt + {diffusion.latex}\,dW_t")
    method = models.MLE if spec.forms in models.EXACT else models.PMLE
    domain = "Positive spreads" if spec.space == "positive" else "Real line"
    unit = state.study["spread"].attrs["unit"]
    st.caption(f"{method} · {domain} · Δt = {spec.dt:g} · S in {unit} · drift in {unit}/time · diffusion in {unit}/√time")
    if method == models.PMLE:
        st.caption("Gaussian PMLE assumes local normality. Long steps or rapidly changing coefficients can bias estimates.")


def checks(result):
    st.caption(" ".join(result["facts"]))
    for messages, show in ((result["blocks"], st.error), (result["warnings"], st.warning)):
        if messages:
            show(" ".join(messages))


def manage_fit(record, action="Revise model"):
    if action == "Delete":
        state.history.pop(record["id"])
        state.pop("compare_ids", None)
        if state.get("fitted", {}).get("id") != record["id"]:
            return
    reset("editor")
    if action == "Restore fit":
        state.fitted = main.restore_fit(state.study, record)
    elif action != "Delete":
        state.draft = record["spec"]


def edit_model(study):
    old = state.get("draft", models.Specification(dt=study["dt"]))
    forms: dict = {}
    hint = (f"Use x in {study['spread'].attrs['unit']}, names, + − * / ** (powers from −12 to 12), sqrt, exp, log, abs or tanh. "
            "Shared names denote one parameter. Example drift kappa * (mu - x) and diffusion " + models.EXAMPLE)
    for col, kind, choices in zip(st.columns(2), ("drift", "diffusion"), (models.DRIFTS, models.DIFFUSIONS)):
        key = "draft:"+kind
        state.setdefault(key, getattr(old, kind))
        forms[kind] = col.selectbox(kind.title()+" function", list(choices), index=None, key=key)
        if forms[kind] == "Custom":
            forms[kind+"_formula"] = col.text_input(kind.title()+" formula", getattr(old, kind+"_formula"),
                                                    key=key+"_formula", help=hint)
    if "Custom" in forms.values():
        forms["domain"] = st.radio("Custom domain", ["real", "positive"], horizontal=True,
                                   index=int(old.domain == "positive"), key="draft:domain")
    spec = models.Specification(**forms, dt=study["dt"])
    errors = []
    parts = spec.components(errors)
    if errors:
        st.error(" ".join(errors))
    if all(parts):
        equation(spec, parts)
    names = models.parameter_names(parts)
    initial, bounds = (old.initial.copy(), old.bounds.copy()) if errors else ({}, {})
    if names:
        # A proportional scale and a constant volatility have different units.
        new_scale = old.diffusion != spec.diffusion and "Custom" not in (old.diffusion, spec.diffusion)
        if new_scale:
            for field in ("initial", "Lower", "Upper"):
                state.pop(f"draft:{field}:sigma", None)
        controls = st.container(horizontal=True)
        controls.button("Reset", on_click=reset, args=("editor",))
        if not errors and controls.button("Suggest initial values"):
            starts, notes = models.suggest(replace(spec, initial=old.initial), study["spread"], study["empirical"], parts[0])
            for name, value in starts.items():
                state["draft:initial:"+name] = float(value)
            st.caption(" ".join(notes) or "Check the proposed starts before fitting.")
        starts = st.container(horizontal=True)
        limits = st.expander("Bounds")
        limits.caption("Blank means unrestricted within the model domain. Positive parameters have a floor of 1e−10.")
        for name in names:
            keep = not (new_scale and name == "sigma")
            key = f"draft:initial:{name}"
            state.setdefault(key, old.initial.get(name) if keep else None)
            initial[name] = starts.number_input(f"Initial {name}", value=None, key=key, format="%.12g", step=.01, width=160)
            low, high = old.bounds[name] if keep and name in old.bounds else spec.limits(name)
            bounds[name] = tuple(col.number_input(f"{side} {name}", value=v, step=.01, format="%.12g",
                                                  key=f"draft:{side}:{name}") for col, side, v in
                                 zip(limits.columns(2), ("Lower", "Upper"), (low, high)))
    spec = replace(spec, initial=initial, bounds=bounds)
    if old != spec:
        reset("fit")
    state.draft = spec
    if not any(parts):
        return []
    if "preview" not in state:
        state.preview = main.preview(study, spec, parts)
    draft = state.preview
    if draft["errors"]:
        st.warning(" ".join(draft["errors"]))
    if draft["checks"]:
        checks(draft["checks"])
        if not names:
            st.caption("No free parameters to estimate.")
    if not draft["checks"] or not names:
        return [draft["curve"]]
    label = st.text_input("Fit label (optional)", max_chars=50)
    if st.button("Fit model", type="primary"):
        reset("fit")
        number = state.get("next_fit", 1)
        try:
            fitted = main.fit_model(study, spec, fit_id=number)
            state.history[number] = main.save_fit(fitted, label)
            state.update(fitted=fitted, next_fit=number+1)
            st.rerun()
        except ERRORS as exc:
            state.fit_error = str(exc)
    if "fit_error" in state:
        st.error(f"{state.fit_error} Check starts, bounds and domain.")
    return [draft["curve"]]


def parameter_units(model, unit):
    """Use the units implied by each built-in term. Custom parameters follow the analyst's equation."""
    scale = {"Constant": unit, "Square root": f"√({unit})", "Proportional": "1", "Power": f"({unit})^(1−γ)"}
    units = {"mu": unit, "m": unit, "kappa": "1/time", "a0": f"{unit}/time", "a1": "1/time",
             "a2": f"1/({unit})/time", "a3": f"1/({unit})²/time", "q": "1/time", "gamma": "dimensionless",
             "sigma0": f"{unit}/√time", "sigma": f"{scale.get(model.forms[1], unit)}/√time"}
    custom = {name for part, form in zip((model.drift, model.diffusion), model.forms)
              if form == "Custom" for name in part.names}
    return ["From formula" if name in custom else units[name] for name in model.params]


def fit_details(record, model):
    spec = record["spec"]
    equation(spec, (model.drift, model.diffusion))
    table = pd.Series(model.params, name="Estimate").to_frame()
    table["Unit"] = parameter_units(model, state.study["spread"].attrs["unit"])
    st.dataframe(table, alt="Estimated parameters and units")
    checks(record["checks"])
    with st.expander("Starts, bounds and likelihood", on_change="rerun") as panel:
        if panel.open:
            st.caption(f"In-sample conditional log likelihood · {record['loglike']:.6g}")
            table = pd.DataFrame.from_dict(model.bounds, orient="index", columns=["Lower", "Upper"])
            st.dataframe(table.assign(Initial=pd.Series(spec.initial)), alt="Starting values and effective bounds")


def saved_fits(history, active):
    rows = []
    for i, record in history.items():
        spec = record["spec"]
        status = "Fitted" if active.get("id") != i else "Accepted" if active["accepted"] else "Under review"
        rows.append({"Fit": f"{i} {record['label']}".strip(), "Drift": spec.drift, "Diffusion": spec.diffusion,
                     "Parameters": len(record["params"]), "Method": "Exact MLE" if record["method"] == models.MLE else "Gaussian PMLE",
                     "Error mean": record["mean"], "Error SD": record["sd"], "Status": status})
    st.dataframe(pd.DataFrame(rows), hide_index=True, alt="In-sample summaries of saved fits")
    ids = list(history)
    if len(ids) > 1:
        ids = st.multiselect("View one fit or compare several", ids, default=ids[:1], key="compare_ids")
    if len(ids) == 1:
        with st.container(horizontal=True):
            for action in ("Restore fit", "Edit a copy", "Delete"):
                st.button(action, on_click=manage_fit, args=(history[ids[0]], action))
    return ids


def model_view(study):
    if not intervals(study):
        return
    history = state.setdefault("history", {})
    saved = history and st.toggle(f"Saved fits ({len(history)})", key="saved")
    plot = st.container()
    table = study["empirical"]
    curves, roots, label = [], [], None
    try:
        fitted = state.get("fitted", {})
        ids = saved_fits(history, fitted) if saved else [fitted["id"]] if fitted else []
        if ids:
            grid = np.linspace(study["spread"].min(), study["spread"].max(), 401)
        elif not saved:
            curves = edit_model(study)
        for i in ids:
            record = history[i]
            active = i == fitted.get("id")
            model = fitted["model"] if active else main.stored_model(study, record)
            curves.append((f"Fit {i}" if saved else "Fitted", grid, *model.coefficients(grid)))
            if len(ids) > 1:
                continue
            fit_details(record, model)
            roots = record["checks"]["roots"]
            label = "Exact one-step" if model.transition else "Approximate one-step"
            table, errors = (fitted["table"], fitted["errors"]) if active else validation(study["spread"], model, table)
            st.write(f"In-sample standardized errors · mean {record['mean']:.4g} · SD {record['sd']:.4g}")
            with st.expander("Observed and predicted interval moments"):
                columns = ["size", "drift", "step_drift", "diffusion", "step_diffusion"]
                st.dataframe(table[columns].style.format(precision=5, na_rep=""), alt="Same-step interval comparison")
            if st.checkbox("Show initial curves", key=f"initial_{i}"):
                curves.append(("Initial", grid, *models.build_model(record["spec"]).coefficients(grid)))
            with st.expander("Prediction errors and autocorrelation", on_change="rerun") as panel:
                if panel.open:
                    figure(lambda: error_plot(errors), "Errors by observation date and autocorrelation of errors and squares")
        if fitted and not saved:
            issues = fitted["checks"]
            st.caption("Check for changes in volatility and equilibrium. Acceptance enables conditional research only.")
            reviewed = fitted["accepted"] or st.checkbox(
                "I reviewed the fit, domain and warnings and have no unresolved concerns.", key="risk_review")
            with st.container(horizontal=True):
                st.button("Revise model", on_click=manage_fit, args=(history[fitted["id"]],))
                action = "Analysis" if fitted["accepted"] else "Accept for analysis"
                if st.button(action, type="primary", disabled=bool(issues["blocks"]) or not reviewed):
                    if not fitted["accepted"]:
                        main.accept_fit(fitted, reviewed=reviewed)
                    state.step = "Analysis"
                    st.rerun()
    except ERRORS as exc:
        st.error(f"Check the equation and its domain. {exc}")
    with plot:
        figure(lambda: diagnostic_figure(table, study["dt"], curves, roots, label, unit=study["spread"].attrs["unit"]),
               "Drift, diffusion, approximate standard errors and observation counts by starting spread")


def execution_rules(unit):
    st.caption(f"Enter long below equilibrium or short above it. Entry, stop and scale are distances in {unit}. "
               "Fraction sets the target share of the gap. A scale reduces size by half inside that distance. "
               "Leave stop or scale blank to omit it. All rules share simulated paths.")
    defaults = pd.DataFrame([dict(entry=0., fraction=.5, stop=np.nan, quantity=1., scale=np.nan)])
    edited = st.data_editor(state.get("rule_table", defaults), num_rows="dynamic", hide_index=True,
                            alt="Execution rules to compare on the same simulated paths")
    state.rule_table = edited
    rules = {f"Rule {i}": {key: value for key, value in row.items() if pd.notna(value)}
             for i, row in enumerate(edited.to_dict("records"), 1)}
    if not rules or any(not {"entry", "fraction", "quantity"} <= row.keys() for row in rules.values()):
        raise ValueError("Provide entry, fraction and quantity for every rule.")
    return rules


def analysis_view(fitted):
    model = fitted["model"]
    unit = fitted["spread"].attrs["unit"]
    with st.expander("Accepted fit details", on_change="rerun") as panel:
        if panel.open:
            fit_details(state.history[fitted["id"]], model)
    choices = {"Forecast": "forecast", "Parameter uncertainty": "bootstrap", "First passage": "passage",
               "Horizon risk": "risk", "Execution rules": "rules"}
    label = st.selectbox("Calculation", list(choices), key="calculation", persist_state="session")
    kind = choices[label]
    outputs = state.setdefault("outputs", {})
    try:
        options = analysis_settings(kind, fitted)
        if st.button("Run analysis", type="primary"):
            with st.spinner("Calculating…"):
                outputs[kind] = dict(main.run_analysis(fitted, kind, **options), inputs=options)
        elif outputs.get(kind, {}).get("inputs") != options:
            outputs.pop(kind, None)
    except ERRORS as exc:
        outputs.pop(kind, None)
        st.error(f"Check the calculation settings and model domain. {exc}")
    if kind in outputs:
        output = outputs[kind]
        if "failed" in output:
            st.write(f"Failed refits · {output['failed']} of {options['count']}")
            if "se" not in output["table"]:
                st.warning(f"Uncertainty withheld. At least {MIN_BOOTSTRAP} successful refits are needed for the 2.5% tails.")
        if "half_life" in output:
            half = output["half_life"]
            st.write(f"OU half-life · {half:.6g} model time units ({half/model.dt:.2f} observations) · "
                     f"Stationary SD {output['stationary_sd']:.6g} {unit}")
        labels = {"net": f"Expected net change ({unit})", "sd": f"SD ({unit})", "mean": f"Mean ({unit})",
                  "p_loss": "Probability of loss", "sharpe": "Horizon Sharpe", "p_hit": "Cumulative hit probability",
                  "mean_time_given_hit": "Mean time among hits", "censored": "Unhit paths", "barrier": f"Barrier ({unit})"}
        table = output["table"].rename(columns=labels)
        if kind == "bootstrap":
            table["Unit"] = parameter_units(model, unit)
        st.dataframe(table, alt=f"{label} for the accepted fit")
        if output.get("figure") is not None:
            figure(output["figure"], "Conditional densities at the selected horizons")
        if output["accuracy"] is not None:
            with st.expander("Euler step refinement"):
                st.caption("Both moments agreed within approximate simultaneous 99% Monte Carlo bands "
                           "at every observation date. Results use the finer step.")
                st.dataframe(output["accuracy"], hide_index=True, alt="Step refinement at the last observation")


def analysis_settings(kind, fitted):
    model, spread = fitted["model"], fitted["spread"]
    opts: dict = {}

    def number(name, label, *args, **kwargs):
        opts[name] = st.number_input(label, *args, key=f"{kind}_{name}", persist_state="session", **kwargs)

    unit = spread.attrs["unit"]
    st.caption(f"Current level {spread.iloc[-1]:.6g} {unit} · Δt = {model.dt:g} per observation")
    if kind == "bootstrap":
        st.caption("Simulate and refit the same specification from the first observed level.")
    elif kind == "forecast":
        st.caption("Conditional on the fitted parameters. The intervals exclude parameter uncertainty.")
    if kind in ("forecast", "risk"):
        text = st.text_input("Horizons in observations", "1, 5, 10", key=kind+"_horizons", persist_state="session")
        opts["horizons"] = [int(h) for h in text.split(",")]
        if min(opts["horizons"]) < 1:
            raise ValueError("Separate positive integer horizons with commas.")
    if kind in ("rules", "passage"):
        number("steps", "Deadline in observations", 1, value=20)
    if kind == "passage":
        number("level", f"Barrier ({unit})", value=None, step=.1)
        st.caption("Monitor once per observation. Unhit paths count in the denominator. "
                   "A crossing before the deadline can occur even if the final level is back on the starting side.")
    if kind in ("rules", "risk"):
        with st.container(horizontal=True):
            number("cost", f"Cost per side ({unit})", 0.)
            number("carry", f"Carry per long unit per model time ({unit})", value=0.)
        st.caption(f"Round trip {2*opts['cost']:g} {unit} per unit. Results describe quote exposure before funding or hedging.")
        if kind == "risk":
            side = st.radio("Exposure", ["Long", "Short"], horizontal=True, key="side", persist_state="session")
            number("quantity", "Exposure size", 0., value=1.)
            if side == "Short":
                opts["quantity"] *= -1
        else:
            number("equilibrium", f"Equilibrium ({unit})", value=None, step=.1)
            number("delay", "Fill delay (observations)", 0, opts["steps"]-1, min(1, opts["steps"]-1))
            opts["rules"] = execution_rules(unit)
    if model.transition is None or kind not in ("forecast", "risk"):
        with st.expander("Simulation settings"):
            number("count", "Paths", 2, value=main.PATHS.get(kind, main.PATHS["default"]))
            number("seed", "Random seed", 0, value=main.SEED)
            if model.transition is None:
                number("substeps", "Euler substeps", 1, help="Step refinement doubles this count for simulation only.")
    return opts


st.set_page_config(page_title="Chapter 2 · Relative value", layout="centered")
step = state.setdefault("step", "Trade idea")
try:
    if step == "Trade idea":
        trade_menu()
    else:
        st.title(step)
        with st.container(horizontal=True):
            st.button("Trade ideas", on_click=state.update, kwargs={"step": "Trade idea"})
            if step != "Data":
                st.button("Edit inputs", on_click=state.update, kwargs={"step": "Data"})
            if step == "Model":
                st.button("Return to diagnostics", on_click=state.update, kwargs={"step": "Diagnostics"})
            if step == "Analysis":
                st.button("Review model", on_click=state.update, kwargs={"step": "Model"})
        if step == "Data":
            data_view()
        else:
            study = state.study
            s = study["spread"]
            st.caption(f"{s.name} ({s.attrs['unit']}) · {s.index[0]:%Y-%m-%d} to {s.index[-1]:%Y-%m-%d} · {len(s):,} observations")
            if state.get("note"):
                st.text(state.note)
            if step == "Diagnostics":
                diagnostics_view(study)
            elif step == "Model":
                model_view(study)
            else:
                analysis_view(state.fitted)
except ERRORS as exc:
    if step == "Data":
        reset("data")
    st.error(f"Check the {step.lower()} settings. {exc}")
