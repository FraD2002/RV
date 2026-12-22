"""Chapter 2 · One decision per view, with the current sample kept in session memory."""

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
from spread import TERMS, plot_details, plot_inputs, series_table, spread_table, test_details


state = st.session_state
parse = st.cache_data(scope="session", show_spinner=False)(data.parse_csv)
ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError, RuntimeError, np.linalg.LinAlgError)


def reset(stage):
    """Invalidate only this stage and its dependents. Navigation never calls reset."""
    if "screen" in state:
        state.screen["approval"] = None
    keys = {"fitted", "outputs", "risk_review", "fit_error", "preview"}
    if stage != "fit":
        keys.update(("draft", "saved", "equilibrium_review", "positive_review"))
        keys.update(k for k in state if k.startswith("draft:"))
    if stage in ("data", "screen", "time"):
        keys.update(("history", "next_fit", "compare_ids", "rule_table"))
    if stage in ("data", "screen"):
        keys.add("screen")
    if stage == "data":
        keys.add("prepared")
    for key in keys:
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


def uploads(key, label, multiple=False):
    """File widgets disappear on navigation. Keep their bytes separately until replaced or cleared."""
    saved = key + "_files"
    current = st.file_uploader(label, type="csv", accept_multiple_files=multiple, key=key,
                               on_change=state.pop, args=(saved, None))
    if current:
        state[saved] = [(f.name, f.getvalue()) for f in (current if multiple else [current])]
    elif state.get(saved):
        st.caption("In this session · " + ", ".join(name for name, _ in state[saved]))
        st.button("Clear " + label, on_click=state.pop, args=(saved,))
    return state.get(saved, [])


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
        options = dict(delimiter=sep, header=header, skip=skip, encoding=encoding,
                       date_column=pos-1 if pos else None, date_format=fmt, decimal=decimal, thousands=thousands)
        try:
            file = parse(content, name, **options)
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


def prepare(series):
    selected, units = [], []
    for side in "XY":
        with st.container(horizontal=True):
            options = [k for k in series if side == "X" or k != state.leg_X]
            key = f"leg_{side}"
            if state.get(key) not in options:
                state.pop(key, None)
            choice = st.selectbox(f"Series {side}", options, format_func=lambda k: series[k][2],
                                  key=key, persist_state="session")
            selected.append(series[choice])
            units.append(st.selectbox(f"{side} unit", data.FACTORS, key=f"unit_{side}", persist_state="session"))
    with st.container(horizontal=True):
        dates = st.date_input("Date range", [], min_value=min(f.dates.min() for f, _, _ in selected).date(),
                              max_value=max(f.dates.max() for f, _, _ in selected).date(),
                              key="dates", persist_state="session", format="YYYY-MM-DD")
        clock = st.radio("Time basis", ["session", "common"], key="clock", persist_state="session",
                         format_func=lambda k: "Use a calendar" if k == "session" else "Use dates with both values")
    if len(dates) == 1:
        raise ValueError("Select an end date or clear the range.")
    sessions = calendar_id = None
    with st.expander("Observation calendar · optional CSV"):
        st.caption("The default includes every weekday. Supply expected dates in order to use another calendar.")
        for name, content in uploads("calendar_csv", "Expected observation dates"):
            file = import_file(name, content, "calendar:" + sha256(content).hexdigest(), calendar=True)
            sessions = data.read_calendar(file)
            calendar_id = (file.digest, file.settings)
    identity = (state.mode, [(f.digest, pos, f.settings, label) for f, pos, label in selected],
                units, dates, clock, calendar_id)
    confirmed = False
    if clock == "common":
        confirmed = st.checkbox("I checked the gaps. Calendar days between observations can vary.",
                                key="confirm:" + sha256(repr(identity).encode()).hexdigest(), persist_state="session")
    identity = (identity, confirmed)
    if state.get("prepared", {}).get("inputs") != identity:
        reset("data")
        (left, x, _), (right, y, _) = selected
        start, end = dates or (None, None)
        pair, report = data.load_pair(left, x, y, units, sessions, y_source=right, start=start, end=end,
                                     clock=clock, confirmed=confirmed, return_report=True)
        state.prepared = dict(inputs=identity, pair=pair, report=report)
    return state.prepared["pair"], state.prepared["report"]


def cleaning(pair, report):
    if len(pair):
        st.write(f"{len(pair):,} observations · {pair.index[0]:%Y-%m-%d} to {pair.index[-1]:%Y-%m-%d} · "
                 f"{report['calendar']} ({report['expected_count']:,} expected dates)")
        step = "the next date with both values" if pair.attrs["clock"] == "common" else "the next scheduled observation"
        st.caption(f"One step advances to {step}. Elapsed calendar days can vary.")
    if report.get("warning"):
        st.warning(report["warning"])
    checks = data.date_checks(report)
    if checks:
        st.caption(" · ".join(f"{name} ({len(dates)})" for name, dates in checks.items()))
    with st.expander("Conversions, exclusions and cleaned data", on_change="rerun") as panel:
        if panel.open:
            st.dataframe(report["examples"], hide_index=True, alt="Original quotes and conversions to bp")
            st.dataframe(pd.DataFrame([report["counts"]]), hide_index=True, alt="Quote availability before exclusions")
            if report.get("spacing"):
                st.caption(f"Median calendar days between valid quotes for X and Y · {report['spacing']}")
            for check, dates in checks.items():
                st.text(f"{check} · " + ", ".join(str(d.date()) for d in dates))
            if not report["details"].empty:
                st.dataframe(report["details"], hide_index=True, alt="Excluded rows and suggested fixes")
            if not report["gaps"].empty:
                st.dataframe(report["gaps"], alt="Elapsed calendar days between retained observations")
            st.dataframe(pd.DataFrame(pair), alt="Cleaned paired quotes in bp")


def data_view():
    with st.container(horizontal=True, vertical_alignment="bottom"):
        mode = st.radio("Source", ["Local data", "Upload files"], horizontal=True, key="mode", persist_state="session")
        files = local_files() if mode == "Local data" else uploads("uploads", "Series CSVs", True)
    series = catalog(files)
    if len(series) < 2:
        reset("data")
        st.info("Choose CSV files with a date column and at least two distinct series.")
        return
    pair, report = prepare(series)
    cleaning(pair, report)
    if report["issues"]:
        st.warning(" ".join(report["issues"]))
        return
    try:
        if "levels" not in state.prepared:
            state.prepared["levels"] = plot_inputs(pair)
        figure(state.prepared["levels"], "Aligned X and Y levels and first differences in basis points")
    except ERRORS as exc:
        st.warning(f"Input chart unavailable. {exc}")
    st.caption("First differences measure changes between consecutive observations. ΔXₜ = Xₜ − Xₜ₋₁ and ΔYₜ = Yₜ − Yₜ₋₁.")
    st.write("Leave β blank to use X − Y for comparable I(0) series or estimate β by OLS and test "
             "cointegration for two I(1) series.")
    with st.container(horizontal=True, vertical_alignment="bottom"):
        beta = st.number_input("Fixed β override", value=None, placeholder="Use the standard rule",
                               format="%.8g", key="beta", persist_state="session")
        comparable = st.checkbox("A simple difference makes economic sense in bp", value=True,
                                 key="comparable", persist_state="session")
    justification = "" if comparable else st.text_input("Economic justification for β", key="basis", persist_state="session")
    prespecified = beta is None or not st.checkbox("I chose β after inspecting these data", key="after", persist_state="session")
    with st.expander("Test settings and suspected breaks"):
        st.caption("Choose a trend only if justified beforehand. ADF and KPSS use the same terms for each series.")
        with st.container(horizontal=True):
            regression = tuple(st.selectbox(f"Series {side} terms", list(TERMS), format_func=TERMS.__getitem__,
                                            key=f"terms_{side}", persist_state="session") for side in "XY")
            level = st.number_input("Significance (%)", 1., 10., 5., .5, key="level", persist_state="session") / 100
        breaks = st.multiselect("Suspected break in a series", list(pair.columns), key="breaks", persist_state="session")
        spread_break = st.checkbox("Suspected break in the spread", key="spread_break", persist_state="session",
                                   help="Flag a possible lasting change in the relationship. One extreme observation is insufficient.")
    settings = dict(beta=beta, regression=regression, level=level, breaks=breaks, check_spread_break=spread_break,
                    prespecified=prespecified, comparable=comparable, justification=justification)
    if "screen" in state and state.screen["inputs"] != settings:
        reset("screen")
    if st.button("Run diagnostics", type="primary"):
        if "screen" not in state:
            screen = main.screen_pair(pair, report, _previous=state.prepared.get("diagnostics"), **settings)
            state.prepared["diagnostics"] = screen["diagnostics"]
            state.screen = dict(screen, inputs=settings)
        state.step = "Spread"
        st.rerun()


def figure(fig, alt):
    try:
        st.pyplot(fig, alt=alt)
    except ERRORS as exc:
        st.warning(f"Chart unavailable. {exc}")
    finally:
        plt.close(fig)


def model_inputs(screen):
    bins = st.number_input("Intervals", 1, value=screen["bins"], width=140)
    dt = st.number_input("Time per observation", value=screen["dt"], key="dt", format="%.8g", width=190)
    return bins, dt


def inspect_model(screen):
    if screen["empirical"] is None:
        main.regroup(screen, screen["bins"], plot=False)
    if screen["empirical"] is not None:
        state.step = "Model"


def spread_view(screen):
    pair, spread = screen["pair"], screen["spread"]
    st.subheader("A. Individual series")
    st.caption(f"{screen['level']:.2%} significance · Δ denotes first differences · A dash means the test was skipped.")
    st.dataframe(series_table(screen["diagnostics"]), hide_index=True, alt="Level and first-difference tests for X and Y")
    groups = {side: (pair[name], d) for side, (name, d) in zip("XY", screen["diagnostics"].items())}
    st.subheader("B. Spread")
    if spread is not None:
        groups["Spread"] = (spread, screen)
        st.text(f"S = {spread.name} (bp)")
        st.caption(main.weight_description(screen))
        st.dataframe(spread_table(screen["tests"]), hide_index=True, alt="Evidence for the selected spread")
    alert = st.success if screen["decision"] == "Proceed" else st.warning
    alert(screen["reason"], title=main.decision_label(screen))
    limited = [side for side, (_, d) in groups.items() if "at_limit" in d["tests"] and d["tests"].at_limit.any()]
    if limited:
        st.warning(f"ADF reached the maximum lag for {', '.join(limited)}. Inspect residual autocorrelation in Details.")
    if spread is not None:
        show_chart(screen, "spread")
    if st.toggle("Details", key="details"):
        show_details(screen, groups)
    if screen["decision"] == "Proceed":
        if "diagnostic_error" in screen:
            st.error(f"Chapter 2 diagnostics failed. {screen['diagnostic_error']} Check settings and retry.")
            with st.container(horizontal=True):
                screen["bins"], screen["dt"] = model_inputs(screen)
        st.button("Inspect model", type="primary", on_click=inspect_model, args=(screen,))


def show_chart(screen, chart):
    charts, errors = main.screening_charts(screen, state.get("window", 126), requested=[chart])
    if errors:
        st.warning(f"Check the chart window. {errors[chart]}")
    if "correlations" in charts:
        st.caption("Level correlations can be spurious. Compare first differences.")
        st.dataframe(charts["correlations"].to_frame("Correlation"), alt="Correlations of levels and changes")
    if chart in charts:
        figure(charts[chart], f"{chart} and rolling statistics")


def show_details(screen, groups):
    with st.container(horizontal=True):
        group = st.selectbox("More evidence", [*groups, "Correlations"])
        st.number_input("Rolling window", 2, value=126, key="window", persist_state="session")
    if group == "Correlations":
        show_chart(screen, "pair")
        return
    values, evidence = groups[group]
    st.dataframe(test_details(evidence["tests"]), hide_index=True, alt=f"{group} hypotheses, tests and critical values")
    if group == "Spread":
        st.dataframe(main.stability_table(screen), alt="Spread stability at the full-sample weight")
        st.caption("All moments use the same spread. Similar halves alone cannot establish stability.")
    if evidence.get("cointegration") is None:
        st.caption("AIC balances fit against parameter count and can select zero lagged changes. These lags account "
                   "for serial dependence in ADF. KPSS selects its own bandwidth for the long-run variance.")
    else:
        st.caption("Engle–Granger uses MacKinnon p-values and cointegration critical values because OLS estimated β.")
    if st.checkbox("Autocorrelation", key=f"acf_{group}"):
        with st.container(horizontal=True):
            lags = st.number_input("Lags", 1, value=30)
            pacf = st.checkbox("Partial autocorrelation")
            distribution = st.checkbox("Histogram and normal Q–Q plot of changes")
        try:
            figure(plot_details(values, evidence["residuals"], lags, pacf=pacf, distribution=distribution),
                   "Dependence in levels, changes and available ADF residuals")
        except ERRORS as exc:
            st.warning(f"Autocorrelation chart unavailable. {exc}")
    elif group != "Spread" and st.checkbox("Rolling series chart"):
        show_chart(screen, group)


def equation(spec, components):
    drift, diffusion = components
    st.latex(rf"dS_t = {drift.latex}\,dt + {diffusion.latex}\,dW_t")
    method = models.MLE if spec.forms in models.EXACT else models.PMLE
    domain = "Positive spreads" if spec.space == "positive" else "Real line"
    st.caption(f"{method} · {domain} · Δt = {spec.dt:g} · drift in bp/time · diffusion in bp/√time")


def checks(result):
    st.caption(" ".join(result["facts"]))
    for messages, show in ((result["blocks"], st.error), (result["warnings"], st.warning)):
        if messages:
            show(" ".join(messages))


def open_fit(record, restore=False):
    reset("editor")
    state.draft = record["spec"]
    if restore:
        state.fitted = main.restore_fit(state.screen, record)


def delete_fit(number):
    if state.get("fitted", {}).get("id") == number:
        reset("editor")
    state.history.pop(number)
    state.pop("compare_ids", None)


def edit_model(screen):
    old = state.get("draft", models.Specification(dt=screen["dt"]))
    forms: dict = {}
    hint = ("Use x in bp, names, + − * / ** (powers from −12 to 12), sqrt, exp, log, abs or tanh. "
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
    spec = models.Specification(**forms, dt=screen["dt"])
    parts = []
    for kind, selected in zip(("Drift", "Diffusion"), spec.forms):
        try:
            parts.append(spec.component(kind) if selected else None)
        except ValueError as exc:
            st.error(f"{kind} · {exc}")
            parts.append(None)
    if all(parts):
        equation(spec, parts)
    names = list(dict.fromkeys(n for part in parts if part for n in part.names))
    invalid = any(form and not part for form, part in zip(spec.forms, parts))
    initial = old.initial.copy() if invalid else {}
    bounds = old.bounds.copy() if invalid else {}
    if names:
        # A proportional scale and a constant volatility have different units.
        new_scale = old.diffusion != spec.diffusion and "Custom" not in (old.diffusion, spec.diffusion)
        if new_scale:
            for field in ("initial", "Lower", "Upper"):
                state.pop(f"draft:{field}:sigma", None)
        controls = st.container(horizontal=True)
        controls.button("Reset", on_click=reset, args=("editor",))
        if not invalid and controls.button("Suggest initial values"):
            starts, notes = models.suggest(replace(spec, initial=old.initial), screen["spread"], screen["empirical"], parts[0])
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
        for key in ("equilibrium_review", "positive_review"):
            state.pop(key, None)
    state.draft = spec
    if not any(parts):
        return []
    if "preview" not in state:
        state.preview = main.preview(screen, spec, parts)
    draft = state.preview
    if draft["errors"]:
        st.warning(" ".join(draft["errors"]))
    if draft["checks"]:
        checks(draft["checks"])
        if not names:
            st.caption("No free parameters to estimate.")
    if not draft["checks"] or not names:
        return [draft["curve"]]
    justified = spec.space != "positive" or st.checkbox(
        "I can justify a positive domain beyond these observations.", key="positive_review")
    reviewed = st.checkbox("I reviewed equilibrium stability and resolved outstanding concerns.",
                           key="equilibrium_review")
    label = st.text_input("Fit label (optional)", max_chars=50)
    if st.button("Fit model", type="primary", disabled=not (reviewed and justified)):
        reset("fit")
        number = state.get("next_fit", 1)
        try:
            fitted = main.fit_model(screen, spec, reviewed=reviewed and justified, fit_id=number)
            state.history[number] = main.save_fit(fitted, label)
            state.fitted = fitted
            state.next_fit = number+1
            st.rerun()
        except ERRORS as exc:
            state.fit_error = str(exc)
    if "fit_error" in state:
        st.error(f"{state.fit_error} Check starts, bounds and domain.")
    return [draft["curve"]]


def fit_details(record, model):
    spec = record["spec"]
    equation(spec, (model.drift, model.diffusion))
    st.dataframe(pd.Series(model.params, name="Estimate"), alt="Estimated parameters")
    checks(record["checks"])
    with st.expander("Starts, bounds and likelihood", on_change="rerun") as panel:
        if panel.open:
            st.caption(f"In-sample conditional log likelihood · {record['loglike']:.6g}")
            table = pd.DataFrame.from_dict(model.bounds, orient="index", columns=["Lower", "Upper"])
            st.dataframe(table.assign(Initial=pd.Series(spec.initial)), alt="Starting values and effective bounds")


def saved_fits(history):
    rows = []
    active = state.get("fitted", {})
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
        record = history[ids[0]]
        with st.container(horizontal=True):
            st.button("Restore fit", on_click=open_fit, args=(record, True))
            st.button("Edit a copy", on_click=open_fit, args=(record,))
            st.button("Delete", on_click=delete_fit, args=(ids[0],))
    return ids


def model_view(screen):
    controls = st.container(horizontal=True)
    with controls:
        bins, dt = model_inputs(screen)
    if (bins, dt) != (screen["bins"], screen["dt"]):
        number = state.get("fitted", {}).get("id")
        reset("time" if dt != screen["dt"] else "fit")
        screen["dt"] = dt
        main.regroup(screen, bins, plot=False)
        if screen["empirical"] is None:
            state.step = "Spread"
            st.rerun()
        if number in state.get("history", {}):
            state.fitted = main.restore_fit(screen, state.history[number])
    history = state.setdefault("history", {})
    saved = history and controls.toggle(f"Saved fits ({len(history)})", key="saved")
    plot = st.container()
    table = screen["empirical"]
    with st.expander("Interval estimates and help", on_change="rerun") as panel:
        if panel.open:
            st.caption("A downward zero crossing suggests reversion. Flat diffusion suggests constant volatility. "
                       "Sparse intervals and dependence can weaken the evidence. SE means approximate standard error.")
            st.dataframe(table.rename(columns={"size": "Count", "start_mean": "Mean start"}), alt="Empirical coefficients by interval")
    curves, roots, label = [], [], None
    try:
        fitted = state.get("fitted", {})
        ids = saved_fits(history) if saved else [fitted["id"]] if fitted else []
        if not saved and not fitted:
            curves = edit_model(screen)
        if ids:
            grid = np.linspace(screen["spread"].min(), screen["spread"].max(), 401)
        for i in ids:
            record = history[i]
            model = main.stored_model(screen, record) if saved else fitted["model"]
            curves.append((f"Fit {i}" if saved else "Fitted", grid, *model.coefficients(grid)))
            if len(ids) > 1:
                continue
            fit_details(record, model)
            roots = record["checks"]["roots"]
            label = "Exact one-step" if model.transition else "Approximate one-step"
            table, errors = validation(screen["spread"], model, table) if saved else (fitted["table"], fitted["errors"])
            st.write(f"In-sample standardized errors · mean {errors.mean():.4g} · SD {errors.std():.4g}")
            if st.checkbox("Show initial curves", key=f"initial_{i}"):
                curves.append(("Initial", grid, *models.build_model(record["spec"]).coefficients(grid)))
            with st.expander("Prediction errors and autocorrelation", on_change="rerun") as panel:
                if panel.open:
                    figure(error_plot(errors), "Errors by observation date and autocorrelation of errors and squares")
        if fitted and not saved:
            issues = fitted["checks"]
            reviewed = not issues["warnings"] or fitted["accepted"] or st.checkbox(
                "I have addressed the unresolved warnings.", key="risk_review")
            with st.container(horizontal=True):
                st.button("Modify", on_click=open_fit, args=(history[fitted["id"]],))
                action = "Analysis" if fitted["accepted"] else "Accept fit"
                if st.button(action, type="primary", disabled=bool(issues["blocks"]) or not reviewed):
                    if not fitted["accepted"]:
                        main.accept_fit(fitted, reviewed=reviewed)
                    state.step = "Analysis"
                    st.rerun()
    except ERRORS as exc:
        st.error(f"Check the equation and its domain. {exc}")
    with plot:
        figure(diagnostic_figure(table, screen["dt"], curves, roots, label),
               "Drift, diffusion, approximate standard errors and observation counts by starting spread")


def execution_rules():
    st.caption("Entry, stop and scale are distances in bp. Fraction is the share of the gap to close.")
    defaults = pd.DataFrame([dict(entry=0., fraction=.5, stop=np.nan, quantity=1., scale=np.nan)])
    edited = st.data_editor(state.get("rule_table", defaults), num_rows="dynamic", hide_index=True,
                            alt="Execution rules to compare on the same simulated paths")
    state.rule_table = edited
    rules = {}
    for i, row in enumerate(edited.to_dict("records"), 1):
        rules[f"Rule {i}"] = {k: v for k, v in row.items() if pd.notna(v)}
    if not rules or any(not {"entry", "fraction", "quantity"} <= row.keys() for row in rules.values()):
        raise ValueError("Provide entry, fraction and quantity for every rule.")
    return rules


def analysis_view(fitted):
    model = fitted["model"]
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
        clicked = st.button("Run analysis", type="primary")
        if clicked or outputs.get(kind, {}).get("inputs") != options:
            outputs.pop(kind, None)
        if clicked:
            with st.spinner("Calculating…"):
                outputs[kind] = dict(main.run_analysis(fitted, kind, **options), inputs=options)
    except ERRORS as exc:
        outputs.pop(kind, None)
        st.error(f"Check the calculation settings and model domain. {exc}")
    if kind in outputs:
        output = outputs[kind]
        if "failed" in output:
            st.write(f"Failed refits · {output['failed']} of {options['count']}")
        st.dataframe(output["table"], alt=f"{label} for the accepted fit")
        if output.get("figure") is not None:
            figure(output["figure"], "Conditional spread densities at the selected horizons")
        if output["accuracy"] is not None:
            with st.expander("Euler step refinement"):
                st.caption("Both moments agreed within approximate simultaneous 99% Monte Carlo bands "
                           "at every observation date. Results use the finer step.")
                st.dataframe(output["accuracy"], hide_index=True, alt="Step refinement at the last observation")


def analysis_settings(kind, fitted):
    model, spread = fitted["model"], fitted["spread"]
    opts: dict = {}
    st.caption(f"Last spread {spread.iloc[-1]:.6g} bp · Δt = {model.dt:g} per retained observation" if kind != "bootstrap"
               else "Refit paths from the first observed level to estimate parameter uncertainty.")
    if kind in ("forecast", "risk"):
        text = st.text_input("Horizons in observations", "1, 5, 10", key=kind+"_horizons", persist_state="session")
        opts["horizons"] = [int(h) for h in text.split(",")]
        if min(opts["horizons"]) < 1:
            raise ValueError("Separate positive integer horizons with commas.")
    if kind in ("rules", "passage"):
        opts["steps"] = st.number_input("Deadline in observations", 1, value=20, key=kind+"_steps", persist_state="session")
    if kind == "passage":
        opts["level"] = st.number_input("Barrier (bp)", value=None, step=.1, key="barrier", persist_state="session")
        st.caption("Crossings are monitored at observation dates. Mean time includes hits only.")
    if kind in ("rules", "risk"):
        with st.container(horizontal=True):
            opts["cost"] = st.number_input("Cost per unit traded (bp)", 0., key=kind+"_cost", persist_state="session")
            opts["carry"] = st.number_input("Carry per long unit per time (bp)", value=0., key=kind+"_carry", persist_state="session")
        if kind == "risk":
            opts["quantity"] = st.number_input("Signed quantity", value=1., key="quantity", persist_state="session")
        else:
            opts["equilibrium"] = st.number_input("Equilibrium (bp)", value=None, step=.1, key="equilibrium", persist_state="session")
            opts["delay"] = st.number_input("Fill delay", 0, opts["steps"]-1, min(1, opts["steps"]-1), key="delay", persist_state="session")
            opts["rules"] = execution_rules()
    if model.transition is None or kind not in ("forecast", "risk"):
        with st.expander("Simulation settings"):
            opts["count"] = st.number_input("Paths", 2, value=200 if kind == "bootstrap" else 10000,
                                            key=kind+"_count", persist_state="session")
            opts["seed"] = st.number_input("Random seed", 0, value=42, key=kind+"_seed", persist_state="session")
            if model.transition is None:
                opts["substeps"] = st.number_input("Euler substeps", 1, key=kind+"_substeps", persist_state="session",
                                                   help="Step refinement doubles this count for simulation only.")
    return opts


st.set_page_config(page_title="Chapter 2 · Spread research", layout="centered")
step = state.setdefault("step", "Data")
st.title(step)
try:
    if step == "Data":
        data_view()
    else:
        screen = state.screen
        pair = screen["pair"]
        spread = screen["spread"]
        name = " and ".join(pair.columns) if step == "Spread" else spread.name
        active = f" · Active fit {state.fitted['id']}" if "fitted" in state else ""
        st.caption(f"{name} (bp) · {pair.index[0]:%Y-%m-%d} to {pair.index[-1]:%Y-%m-%d} · {len(pair):,} observations{active}")
        with st.container(horizontal=True):
            st.button("Edit inputs", on_click=state.update, kwargs={"step": "Data"})
            if step == "Model":
                st.button("Return to diagnostics", on_click=state.update, kwargs={"step": "Spread"})
            if step == "Analysis":
                st.button("Review model", on_click=state.update, kwargs={"step": "Model"})
        if step == "Analysis":
            analysis_view(state.fitted)
        elif step == "Spread":
            spread_view(screen)
        else:
            model_view(screen)
except ERRORS as exc:
    if step == "Data":
        reset("data")
    st.error(f"Check the {step.lower()} settings. {exc}")
