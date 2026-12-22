"""Chapter 2 workflow shared by the command line and the dashboard."""

import argparse
import sys
from copy import deepcopy
from dataclasses import replace
from io import TextIOWrapper
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import check_grid, date_checks, load_pair, read_calendar
import models
from mean_reversion import SDE, bootstrap, buckets, diagnose, fit, forecasts, passage, refinement, simulate, validation
from spread import (analyze_pair, analyze_series, construct_spread, normalize_beta, plot_spread,
                    series_table, spread_table, test_details)
from strategy import compare_rules, horizon_risk


SEED = 42
PATHS = {"bootstrap": 200, "default": 10000}


def run_diagnostics(source, x, y, unit="bp", sessions=None, *, beta, start=None, end=None,
                    y_source=None, clock="session", confirmed=False, dt=1., bins=12, plot=True, **settings):
    """Supply beta=1.0 for X minus Y or beta="estimate" for Engle–Granger."""
    pair, report = load_pair(source, x, y, unit, sessions, start=start, end=end, y_source=y_source,
                             clock=clock, confirmed=confirmed, return_report=True)
    screen = screen_pair(pair, report, beta=beta, **settings)
    if screen["decision"] == "Proceed":
        screen["dt"] = dt
        regroup(screen, bins, plot=plot)
    return screen


def screen_pair(pair, report, *, beta, level=.05, **settings):
    """End at the spread decision. The dashboard requests Chapter 2 separately."""
    if report["issues"]:
        screen = dict(decision="Review", reason=" ".join(report["issues"]), beta=normalize_beta(beta),
                      method="pending", spread=None, orders={}, diagnostics={}, tests=pd.DataFrame())
    else:
        screen = construct_spread(pair, beta, level=level, **settings)
    return dict(screen, pair=pair, report=report, level=level, sample=uuid4().hex,
                bins=12, dt=1., empirical=None, figure=None, approval=None)


def screening_charts(screen, window=126, *, requested=None):
    """Keep optional plots independent of the screening decision."""
    pair = screen["pair"]
    x, y = pair.columns
    charts, errors = {}, {}
    for name in ("X", "Y", "pair", "spread"):
        if requested is not None and name not in requested:
            continue
        try:
            if name in ("X", "Y"):
                charts[name] = analyze_series(pair[x if name == "X" else y], window)
            elif name == "pair":
                charts["correlations"], charts[name] = analyze_pair(pair, window, return_figure=True)
            elif screen["spread"] is not None:
                charts[name] = plot_spread(screen["spread"], window)
        except Exception as exc:
            errors[name] = str(exc)
    return charts, errors


def regroup(screen, bins, *, plot=True):
    """Changing interval boundaries affects the displays and review, never the likelihood."""
    screen.update(bins=bins, empirical=None, figure=None, approval=None)
    screen.pop("diagnostic_error", None)
    if screen["decision"] != "Proceed":
        return
    try:
        if plot:
            screen["empirical"], screen["figure"] = diagnose(screen["spread"], bins, dt=screen["dt"])
        else:
            screen["empirical"] = buckets(screen["spread"], bins, screen["dt"])
    except (ValueError, TypeError, ArithmeticError, RuntimeError, IndexError) as exc:
        screen["diagnostic_error"] = str(exc)


def require_diagnostics(screen, dt):
    if (not screen or screen["decision"] != "Proceed" or screen["empirical"] is None
            or screen.get("report", {}).get("issues")):
        raise ValueError("Complete the spread screen and diagnostics before fitting.")
    if dt != screen["dt"]:
        raise ValueError("Use the same time step as the diagnostics.")
    check_grid(screen["spread"])


def preview(screen, spec, components=None):
    """Return each valid initial curve even when the other side is incomplete."""
    require_diagnostics(screen, spec.dt)
    spread = screen["spread"]
    grid, wider = models.grids(spread, spec.space)
    curves, errors, extended = [None, None], [], []
    parts = components or spec.components(errors)
    for i, (kind, function) in enumerate(zip(("Drift", "Diffusion"), parts)):
        if function is None:
            continue
        try:
            params, _ = spec.parameters(function.names)
            models.coefficient(function, spread.to_numpy(), params, kind)
            curves[i] = models.coefficient(function, grid, params, kind)
            extended.append(models.coefficient(function, wider, params, kind))
        except (ValueError, ArithmeticError) as exc:
            errors.append(f"{kind} · {exc}")
    checks = None
    if len(extended) == 2:
        checks = models.assess_drift(models.build_model(spec, parts), grid, wider, extended[0])
    return dict(curve=("Initial", grid, *curves), errors=errors, checks=checks)


def _identity(fitted):
    model, screen = fitted["model"], fitted["screen"]
    return (fitted["id"], repr(fitted["spec"]), model.drift, model.diffusion, model.transition, model.dt, model.domain,
            model.forms, tuple(model.params.items()), tuple((model.bounds or {}).items()),
            screen["beta"], screen["bins"], screen["dt"], fitted["spread"].name,
            screen["sample"], fitted["spread"].to_numpy().tobytes())


def _review(screen, model, record):
    """Only the active review needs observations, grouped predictions and errors."""
    spread = screen["spread"]
    table, errors = validation(spread, model, screen["empirical"])
    record.update(mean=errors.mean(), sd=errors.std())
    fitted = dict(record, screen=screen, model=model, spread=spread.copy(), table=table, errors=errors, accepted=False)
    fitted["identity"] = _identity(fitted)
    return fitted


def fit_model(screen, model, *, reviewed=False, fit_id=None):
    """Estimate once after stability review. Keep trusted Python SDEs usable directly."""
    if not isinstance(model, (models.Specification, SDE)):
        raise ValueError("Supply a model specification or an SDE.")
    require_diagnostics(screen, model.dt)
    screen["approval"] = None
    if not reviewed:
        raise ValueError("Resolve data and equilibrium stability concerns before estimating.")
    spec = deepcopy(model) if isinstance(model, models.Specification) else None
    initial = models.build_model(spec) if spec is not None else deepcopy(model)
    spread = screen["spread"]
    models.assess(initial, spread)
    fitted = fit(spread, initial)
    values = spread.to_numpy()
    loglike = float(np.sum(fitted.conditional(values[:-1]).logpdf(values[1:])))
    if not np.isfinite(loglike):
        raise ValueError("Nonfinite fitted likelihood. Check the equation and bounds.")
    checks = models.assess(fitted, spread)
    checks["warnings"].extend(models.estimation_warnings(fitted, spread))
    record = dict(id=fit_id, spec=spec, sample=screen["sample"], params=fitted.params.copy(), checks=checks,
                  loglike=loglike, method=models.MLE if fitted.transition is not None else models.PMLE)
    return _review(screen, fitted, record)


def save_fit(fitted, label=""):
    """History stores definitions and numerical results, never widgets, charts or paths."""
    fields = ("id", "sample", "spec", "params", "checks", "loglike", "method", "mean", "sd")
    return deepcopy({key: fitted[key] for key in fields} | {"label": label})


def stored_model(screen, record):
    require_diagnostics(screen, record["spec"].dt)
    if screen["sample"] != record["sample"]:
        raise ValueError("This fit belongs to another analysis.")
    return replace(models.build_model(record["spec"]), params=record["params"].copy())


def restore_fit(screen, record):
    screen["approval"] = None
    return _review(screen, stored_model(screen, record), deepcopy(record))


def _check_fit(fitted):
    screen, model = fitted["screen"], fitted["model"]
    require_diagnostics(screen, model.dt)
    if (fitted["identity"] != _identity(fitted) or not fitted["spread"].equals(screen["spread"])
            or fitted["spread"].attrs != screen["spread"].attrs):
        raise ValueError("The sample, intervals or fit changed. Review the current fit again.")
    checks = models.assess(model, fitted["spread"])
    if checks["blocks"]:
        raise ValueError(" ".join(checks["blocks"]))


def accept_fit(fitted, *, reviewed=False):
    """Only one reviewed fit per analysis can authorize conditional calculations."""
    _check_fit(fitted)
    if fitted["checks"]["warnings"] and not reviewed:
        raise ValueError("Review the unresolved mathematical and numerical warnings before acceptance.")
    fitted["screen"]["approval"] = fitted["identity"]
    fitted["accepted"] = True


def run_analysis(fitted, analysis, *, horizons=None, steps=None, level=None, **options):
    if (not fitted or not fitted.get("accepted")
            or fitted["screen"].get("approval") != fitted["identity"]):
        raise ValueError("Review and accept the current fit before running an analysis.")
    _check_fit(fitted)
    model, spread = fitted["model"], fitted["spread"]
    accuracy = None
    start = spread.iloc[0 if analysis == "bootstrap" else -1]
    if model.transition is None:
        n = len(spread)-1 if analysis == "bootstrap" else max(horizons) if horizons is not None else steps
        substeps = options.get("substeps", 1)
        if options.get("seed") is None:
            options["seed"] = SEED
        count = options.get("count", PATHS.get(analysis, PATHS["default"]))
        accuracy = refinement(model, start, n, count, options["seed"], substeps)
        options["substeps"] = 2*substeps
    result = dict(accuracy=accuracy, fit_id=fitted["id"])
    if analysis == "bootstrap":
        table, failed = bootstrap(spread, model, **options)
        return dict(result, table=table, failed=failed)
    if analysis == "passage":
        if level is None or not np.isfinite(level):
            raise ValueError("Enter a finite barrier in basis points.")
        paths = simulate(model, start, steps, **options)
        times = passage(paths, level, dt=model.dt)
        hits = times[np.isfinite(times)]
        summary = dict(observations=steps, time=steps*model.dt, barrier=level,
                       p_hit=len(hits)/len(times), censored=len(times)-len(hits),
                       mean_time_given_hit=hits.mean() if len(hits) else np.nan)
        return dict(result, table=pd.DataFrame([summary]))
    if analysis == "rules":
        equilibrium = options.get("equilibrium")
        if not options.get("rules") or equilibrium is None or not np.isfinite(equilibrium):
            raise ValueError("Supply an equilibrium and at least one execution rule.")
        return dict(result, table=compare_rules(model, start, steps=steps, **options))
    fig = None
    if analysis == "risk":
        table = horizon_risk(model, start, horizons, **options)
    elif analysis == "forecast":
        fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
        try:
            table = forecasts(model, start, horizons, ax=ax, **options)
            ax.set_xlabel("Spread (bp)")
        except Exception:
            plt.close(fig)
            raise
    else:
        raise ValueError("Choose forecast, risk, bootstrap, passage or rules.")
    table.insert(0, "observations", horizons)
    return dict(result, table=table, figure=fig)


def sample_summary(pair, report):
    dates = f"{pair.index[0]:%Y-%m-%d} to {pair.index[-1]:%Y-%m-%d} · " if len(pair) else ""
    step = "date with both values" if pair.attrs["clock"] == "common" else "scheduled observation"
    return (f"{len(pair):,} observations · {dates}{report['calendar']} ({report['expected_count']:,} expected dates). "
            f"One step advances to the next {step}. Elapsed calendar days can vary.")


def evidence_groups(screen):
    groups = {side: (screen["pair"][name], d) for side, (name, d) in zip("XY", screen["diagnostics"].items())}
    if screen["spread"] is not None:
        groups["Spread"] = (screen["spread"], screen)
    limited = [side for side, (_, d) in groups.items() if "at_limit" in d["tests"] and d["tests"].at_limit.any()]
    warning = f"ADF reached the maximum lag for {', '.join(limited)}. Inspect residual autocorrelation in Details."
    return groups, warning if limited else ""


def decision_label(screen):
    return "Stop" if screen["decision"] == "Reject" else screen["decision"]


def screening_tables(screen):
    """Present only the evidence collected for the selected method."""
    if screen["diagnostics"]:
        yield "Individual series · Δ means first differences · — means skipped", series_table(screen["diagnostics"])
    if screen["spread"] is not None:
        if screen["alpha"] is None:
            weight = "Prespecified fixed weight" if screen["prespecified"] else "Exploratory fixed weight"
        else:
            weight = f"OLS · The spread retains the intercept of {screen['alpha']:.6g} bp"
        yield f"S = {screen['spread'].name} (bp) · {weight}", spread_table(screen["tests"])


def stability_table(screen):
    return screen["stability"].rename(columns={
        "n": "Observations", "mean": "Mean (bp)", "sd": "Sample SD (bp)",
        "beta": "β estimated in this period", "reason": "Reason unavailable",
    })


def print_screen(screen):
    pair, report = screen["pair"], screen["report"]
    x, y = pair.columns
    print(f"X = {x}, Y = {y} (bp).", sample_summary(pair, report))
    for key in ("examples", "details"):
        if not report[key].empty:
            print(report[key].to_string(index=False))
    for check, dates in date_checks(report).items():
        print(check, len(dates))
    if report.get("warning"):
        print(report["warning"])
    if pair.attrs["clock"] == "common" and not report["gaps"].empty:
        print(report["gaps"].value_counts().sort_index().to_string())
    groups, warning = evidence_groups(screen)
    for title, table in screening_tables(screen):
        print(title)
        print(table.to_string(index=False))
    print(decision_label(screen), f"at {screen['level']:.2%} significance.", screen["reason"])
    if warning:
        print(warning)
    for name, (series, result) in groups.items():
        print(f"Details · {name} · {series.name}")
        print(test_details(result["tests"]).to_string(index=False, na_rep=""))
    if screen["spread"] is not None:
        if screen["justification"]:
            print("Economic justification for β", screen["justification"])
        print(stability_table(screen).to_string(na_rep=""))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Screen a dated CSV and plot empirical spread diagnostics.")
    parser.add_argument("source", metavar="csv", help="CSV with dates and at least two yield columns")
    parser.add_argument("x")
    parser.add_argument("y")
    parser.add_argument("--unit", choices=["bp", "percent", "decimal"], default="bp")
    parser.add_argument("--beta", required=True, help="Finite nonzero fixed weight or 'estimate' for Engle–Granger.")
    parser.add_argument("--not-comparable", metavar="REASON", nargs="?", const="",
                        help="If X and Y cannot be directly subtracted, explain the economic basis for --beta.")
    parser.add_argument("--after-inspection", dest="prespecified", action="store_false",
                        help="Disclose choices made after inspecting the sample. Results are exploratory only.")
    parser.add_argument("--use-both-values", dest="confirmed", action="store_true",
                        help="Confirm one step per date with both values, even when calendar gaps vary")
    parser.add_argument("--bins", type=int, default=12, help="Number of intervals for the starting spread")
    parser.add_argument("--dt", type=float, default=1., help="Time per observation for the SDE only (default 1)")
    parser.add_argument("--calendar", help="Optional CSV listing expected observation dates in order. Default is every weekday.")
    args = vars(parser.parse_args(argv))
    calendar, reason = args.pop("calendar"), args.pop("not_comparable")
    try:
        screen = run_diagnostics(**args, sessions=read_calendar(calendar) if calendar else None,
                                 clock="common" if args["confirmed"] else "session",
                                 comparable=reason is None, justification=reason or "")
    except (OSError, KeyError, ValueError, ArithmeticError) as exc:
        parser.error(f"Check the input data and spread settings. {exc}")
    print_screen(screen)
    if "diagnostic_error" in screen:
        parser.error(screen["diagnostic_error"])
    if screen["figure"] is not None:
        print(screen["empirical"].to_string())
        try:
            plt.show()
        finally:
            plt.close(screen["figure"])


if __name__ == "__main__":
    # Windows pipes can default to a code page without Δ and β.
    if sys.platform == "win32" and isinstance(sys.stdout, TextIOWrapper) and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    main()
