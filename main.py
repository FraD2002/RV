"""Chapter 2 workflow shared by the command line and the dashboard."""

import argparse
from copy import deepcopy
from dataclasses import replace
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import check_grid, date_checks, load_pair, read_calendar
import models
from mean_reversion import SDE, bootstrap, buckets, diagnose, fit, forecasts, passage, refinement, simulate, validation
from spread import analyze_pair, analyze_series, construct_spread, plot_spread, test_tables
from strategy import compare_rules, horizon_risk


def run_diagnostics(source, x, y, unit="bp", sessions=None, *, start=None, end=None,
                    y_source=None, clock="session", confirmed=False, **settings):
    pair, report = load_pair(source, x, y, unit, sessions, start=start, end=end, y_source=y_source,
                             clock=clock, confirmed=confirmed, return_report=True)
    return screen_pair(pair, report, **settings)


def screen_pair(pair, report, *, beta=1., bins=12, dt=1., regression=("c", "c"), level=.05,
                breaks=(), check_spread_break=False, sensitivity=False, prespecified=True, plot=True):
    """Screen exactly the reviewed data. Never run tests on an unresolved clock or grid."""
    calendar = "Dates with both values" if pair.attrs["clock"] == "common" else report["calendar"]
    try:
        check_grid(pair)
    except ValueError as exc:
        screen = dict(decision="Review", reason=" ".join(report["issues"]) or str(exc),
                      beta=beta, method="pending" if beta is None else "fixed", spread=None,
                      diagnostics={}, tests=pd.DataFrame())
    else:
        screen = construct_spread(pair, beta, regression, level, breaks, check_spread_break,
                                  sensitivity=sensitivity, prespecified=prespecified)
    screen.update(pair=pair, report=report, dt=dt, calendar=calendar, level=level, sample=uuid4().hex)
    regroup(screen, bins, plot=plot)
    return screen


def screening_charts(screen, window=126, lags=30, *, requested=None):
    """Keep optional plots independent of the screening decision."""
    pair = screen["pair"]
    x, y = pair.columns
    charts, errors = {}, {}
    plots = {"X": lambda: analyze_series(pair[x], window, lags),
             "Y": lambda: analyze_series(pair[y], window, lags),
             "pair": lambda: analyze_pair(pair, window, return_figure=True)}
    if screen["spread"] is not None:
        plots["spread"] = lambda: plot_spread(screen["spread"], window, lags)
    for name, plot in plots.items():
        if requested is not None and name not in requested:
            continue
        try:
            result = plot()
            if name == "pair":
                charts["correlations"], result = result
            charts[name] = result
        except Exception as exc:
            # A plotting failure must never override the statistical decision.
            errors[name] = str(exc)
    return charts, errors


def regroup(screen, bins, *, plot=True):
    """Changing interval boundaries affects the displays and review, never the likelihood."""
    screen.update(bins=bins, empirical=None, figure=None, approval=None)
    screen.pop("diagnostic_error", None)
    if screen["decision"] == "Proceed":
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
    curves, errors, pair, extended = [None, None], [], [], []
    for i, kind in enumerate(("Drift", "Diffusion")):
        if not spec.forms[i]:
            continue
        try:
            function = spec.component(kind) if components is None else components[i]
            if function is None:
                continue
            params, _ = spec.parameters(function.names)
            models.coefficient(function, spread.to_numpy(), params, kind)
            curves[i] = models.coefficient(function, grid, params, kind)
            extended.append(models.coefficient(function, wider, params, kind))
            pair.append(function)
        except (ValueError, ArithmeticError) as exc:
            errors.append(f"{kind} · {exc}")
    checks = None
    if len(pair) == 2:
        model = models.build_model(spec, pair)
        checks = models.assess_drift(model, grid, wider, extended[0])
    return dict(curve=("Initial", grid, *curves), errors=errors, checks=checks)


def _identity(fitted):
    model, screen = fitted["model"], fitted["screen"]
    return (fitted["id"], repr(fitted["spec"]), model.drift, model.diffusion, model.transition, model.dt, model.domain,
            model.forms, tuple(model.params.items()), tuple((model.bounds or {}).items()),
            screen["beta"], screen["bins"], screen["dt"], fitted["spread"].name,
            screen["sample"], fitted["spread"].to_numpy().tobytes())


def _review(screen, model, fit_id, spec, loglike, checks):
    spread = screen["spread"]
    table, errors = validation(spread, model, screen["empirical"])
    method = models.MLE if model.transition is not None else models.PMLE
    fitted = dict(id=fit_id, screen=screen, model=model, spec=spec, spread=spread.copy(), method=method,
                  loglike=loglike, checks=checks, table=table, errors=errors, accepted=False)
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
    return _review(screen, fitted, fit_id, spec, loglike, checks)


def save_fit(fitted, label=""):
    """History stores definitions and numerical results, never widgets, charts or paths."""
    errors = fitted["errors"]
    return deepcopy(dict(id=fitted["id"], label=label, spec=fitted["spec"], method=fitted["method"],
                         params=fitted["model"].params, loglike=fitted["loglike"],
                         mean=errors.mean(), sd=errors.std(), checks=fitted["checks"],
                         sample=fitted["screen"]["sample"]))


def stored_model(screen, record):
    require_diagnostics(screen, record["spec"].dt)
    if screen["sample"] != record["sample"]:
        raise ValueError("This fit belongs to another analysis.")
    return replace(models.build_model(record["spec"]), params=record["params"].copy())


def restore_fit(screen, record):
    # Only the grouping can change within a sample. Recompute the interval display.
    record = deepcopy(record)
    screen["approval"] = None
    return _review(screen, stored_model(screen, record), record["id"], record["spec"], record["loglike"], record["checks"])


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
    if model.transition is None:
        n = len(spread)-1 if analysis == "bootstrap" else max(horizons) if horizons is not None else steps
        start = spread.iloc[0] if analysis == "bootstrap" else spread.iloc[-1]
        substeps = options.get("substeps", 1)
        if options.get("seed") is None:
            options["seed"] = 42
        accuracy = refinement(model, start, n, options.get("count", 200 if analysis == "bootstrap" else 10000),
                              options["seed"], substeps)
        options["substeps"] = 2*substeps
    output = _calculate(model, spread, analysis, horizons, steps, level, options)
    return dict(output, accuracy=accuracy, fit_id=fitted["id"])


def _calculate(model, spread, analysis, horizons, steps, level, options):
    start = spread.iloc[-1]
    if analysis == "bootstrap":
        table, failed = bootstrap(spread, model, **options)
        return dict(table=table, failed=failed)
    if analysis == "passage":
        if level is None or not np.isfinite(level):
            raise ValueError("Enter a finite barrier in basis points.")
        paths = simulate(model, start, steps, **options)
        times = passage(paths, level, dt=model.dt)
        hits = times[np.isfinite(times)]
        summary = dict(observations=steps, time=steps*model.dt, barrier=level,
                       p_hit=len(hits)/len(times), censored=len(times)-len(hits),
                       mean_time_given_hit=hits.mean() if len(hits) else np.nan)
        return dict(table=pd.DataFrame([summary]))
    if analysis == "rules":
        equilibrium = options.get("equilibrium")
        if not options.get("rules") or equilibrium is None or not np.isfinite(equilibrium):
            raise ValueError("Supply an equilibrium and at least one execution rule.")
        return dict(table=compare_rules(model, start, steps=steps, **options))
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
    return dict(table=table, figure=fig)


METHODS = {"fixed": "Fixed weight", "pending": "Weight not estimated",
           "minimum variance": "Minimum variance of changes", "Engle-Granger": "Engle–Granger with an intercept"}


def weight_description(screen):
    method = screen["method"]
    if method == "Engle-Granger":
        return (f"The regression intercept is {screen['alpha']:.5g} bp. The spread equals this intercept "
                "plus the residual. Inference uses the test of no cointegration.")
    if method == "minimum variance":
        return ("The weight minimizes the sample variance of changes. Spread tests are descriptive "
                "because the same data determined the weight. Check joint stability.")
    if method == "fixed" and screen.get("prespecified", True):
        return "The spread tests assume the weight was specified before examining these data."
    return ""


def stability_table(screen):
    return screen["stability"].rename(columns={
        "n": "Observations", "mean": "Mean (bp)", "sd": "Standard deviation (bp)",
        "beta": "Spread weight", "comparison_beta": "Weight re-estimated in each half",
    })


def _print_tests(tests):
    if tests.empty:
        return
    summary, details = test_tables(tests)
    print(summary.to_string(index=False))
    print(details.to_string(index=False, na_rep=""))
    if tests.get("at_limit", pd.Series(dtype=bool)).eq(True).any():
        print("ADF selected the maximum lag. Inspect residual autocorrelation in the dashboard.")


def print_screen(screen):
    pair, report = screen["pair"], screen["report"]
    x, y = pair.columns
    print(screen["reason"])
    print(f"X = {x}, Y = {y}. Spread = X - beta * Y (bp). {METHODS[screen['method']]}.")
    if len(pair):
        print(f"{pair.index[0]:%Y-%m-%d} to {pair.index[-1]:%Y-%m-%d}. {screen['calendar']}.")
    print(f"{report['calendar']}: {report['expected_count']} expected dates. "
          f"{len(pair)} retained dates with both values.")
    print(report["examples"].to_string(index=False))
    for check, dates in date_checks(report).items():
        print(check, len(dates))
    if "warning" in report:
        print(report["warning"])
    if not report["details"].empty:
        print(report["details"].to_string(index=False))
    if pair.attrs["clock"] == "common":
        print("One step is one observation. Elapsed calendar days can vary.")
        if not report["gaps"].empty:
            print(report["gaps"].value_counts().sort_index().to_string())
    if not screen["diagnostics"]:
        return
    print(f"Significance level {screen['level']:.2%}. ADF lags use AIC. The main KPSS test uses an automatic bandwidth.")
    for name, result in screen["diagnostics"].items():
        print(name, result["reason"])
        _print_tests(result["tests"])
    if screen["spread"] is not None:
        print(screen["spread"].name, f"(bp), beta = {screen['beta']:.8g}")
        print(weight_description(screen))
        _print_tests(screen["tests"])
        print(stability_table(screen).to_string(na_rep=""))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Screen a dated CSV and plot empirical spread diagnostics.")
    parser.add_argument("csv", help="CSV with dates and at least two yield columns")
    parser.add_argument("x")
    parser.add_argument("y")
    parser.add_argument("--unit", choices=["bp", "percent", "decimal"], default="bp")
    parser.add_argument("--beta", type=float, default=1., help="Fixed weight (default 1)")
    parser.add_argument("--after-inspection", action="store_true",
                        help="Disclose a fixed weight chosen after inspecting the data. Use descriptive tests only.")
    parser.add_argument("--estimate-beta", action="store_true", help="Estimate a weight only for compatible integration orders")
    parser.add_argument("--use-both-values", action="store_true",
                        help="Confirm one step per date with both values, even when calendar gaps vary")
    parser.add_argument("--sensitivity", action="store_true",
                        help="Also report KPSS with the legacy bandwidth when both tests reject")
    parser.add_argument("--bins", type=int, default=12, help="Number of intervals for the starting spread")
    parser.add_argument("--dt", type=float, default=1., help="Time per observation for the SDE only (default 1)")
    parser.add_argument("--calendar", help="Optional CSV listing expected observation dates in order. Default is every weekday.")
    args = parser.parse_args(argv)
    if args.after_inspection and args.estimate_beta:
        parser.error("--after-inspection applies only to a fixed weight.")
    try:
        calendar = read_calendar(args.calendar) if args.calendar else None
        screen = run_diagnostics(args.csv, args.x, args.y, args.unit, calendar,
                                 beta=None if args.estimate_beta else args.beta, bins=args.bins, dt=args.dt,
                                 clock="common" if args.use_both_values else "session",
                                 confirmed=args.use_both_values, sensitivity=args.sensitivity,
                                 prespecified=not args.after_inspection)
    except (OSError, KeyError, ValueError, ArithmeticError) as exc:
        parser.error(f"Check the CSV columns, dates and calendar. {exc}")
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
    main()
