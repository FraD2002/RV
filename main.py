"""Chapter 2 workflow shared by the command line and the dashboard."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import check_grid, date_checks, load_pair, read_calendar
from mean_reversion import SDE, bootstrap, diagnose, fit, forecasts, passage, simulate
from spread import analyze_pair, analyze_series, construct_spread, plot_spread, test_tables
from strategy import compare_rules, horizon_risk


def build_model(dt) -> SDE | None:
    """Analyst specification. Replace None with one SDE after reviewing diagnostics.

    Supply drift(x, params), diffusion(x, params), initial params, dt and a description.
    Include bounds and an exact transition(x, h, params) when available.
    """
    return None


def run_diagnostics(source, x, y, unit="bp", sessions=None, *, start=None, end=None,
                    y_source=None, clock="session", confirmed=False, **settings):
    pair, report = load_pair(source, x, y, unit, sessions, start=start, end=end, y_source=y_source,
                             clock=clock, confirmed=confirmed, return_report=True)
    return screen_pair(pair, report, **settings)


def screen_pair(pair, report, *, beta=1., bins=12, dt=1., regression=("c", "c"), level=.05,
                breaks=(), check_spread_break=False, sensitivity=False, prespecified=True):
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
    screen.update(pair=pair, report=report, bins=bins, dt=dt, empirical=None, figure=None,
                  calendar=calendar, level=level)
    if screen["decision"] == "Proceed":
        try:
            screen["empirical"], screen["figure"] = diagnose(screen["spread"], bins, dt=dt)
        except (ValueError, TypeError, ArithmeticError, RuntimeError, IndexError) as exc:
            screen["diagnostic_error"] = str(exc)
    return screen


def screening_charts(screen, window=126, lags=30):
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
        try:
            result = plot()
            if name == "pair":
                charts["correlations"], result = result
            charts[name] = result
        except Exception as exc:
            # A plotting failure must never override the statistical decision.
            errors[name] = str(exc)
    return charts, errors


def fit_model(screen, model):
    """A completed fit still needs analyst approval."""
    if not screen or screen["decision"] != "Proceed" or screen["empirical"] is None:
        raise ValueError("Complete the spread screen and diagnostics before fitting.")
    if not isinstance(model, SDE) or model.dt != screen["dt"]:
        raise ValueError("Supply an SDE with the same time step as the diagnostics.")
    spread = screen["spread"]
    fitted = fit(spread, model)
    fitted.coefficients(spread.to_numpy())
    table, figure = diagnose(spread, screen["bins"], dt=screen["dt"], model=fitted)
    method = "Exact conditional MLE" if fitted.transition is not None else "Short-step Gaussian PMLE"
    return dict(model=fitted, method=method, spread=spread, table=table, figure=figure, accepted=False)


def run_analysis(fitted, analysis, *, horizons=None, steps=None, level=None, **options):
    """Set fitted['accepted'] to True only after reviewing this fit's overlays."""
    if not fitted or not fitted.get("accepted"):
        raise ValueError("Review and accept the current fit before running an analysis.")
    model, spread = fitted["model"], fitted["spread"]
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
    parser.add_argument("--bins", type=int, default=12, help="Number of intervals for the initial spread level")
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
