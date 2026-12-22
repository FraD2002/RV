"""Chapter 2 workflow shared by the command line and the dashboard."""

import argparse
import sys
from copy import deepcopy
from dataclasses import replace
from io import TextIOWrapper

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import check_grid, date_checks, load_pair, read_calendar, series_key
import models
from mean_reversion import (SDE, bootstrap, buckets, diagnostic_figure, fit, forecasts, passage_table,
                            refinement, simulate, stationary_law, validation)
from spread import IDEAS, construct_spread, history, latest
from strategy import compare_rules, horizon_risk


SEED = 42
PATHS = {"bootstrap": 200, "default": 10000}


def load_variable(source, x, y=None, unit=None, sessions=None, *, idea, reverse=False,
                  y_source=None, start=None, end=None, clock=None, confirmed=True):
    """Clean just the active quotes. Retain the report even when a correction is needed."""
    if idea not in IDEAS or (idea == "series") != (y is None):
        raise ValueError("Supply one column for an existing series or two for a quoted difference.")
    quotes, report = load_pair(source, x, y, unit, sessions, y_source=y_source, start=start, end=end,
                               clock=clock, confirmed=confirmed, return_report=True)
    s = None if report["issues"] else construct_spread(quotes, idea, reverse=reverse)
    return quotes, report, s


def run_diagnostics(source, x, y=None, unit=None, sessions=None, *, idea, dt=1., bins=12, plot=True, **inputs):
    """Choose a trade and explicit quote units. Each retained observation advances one step."""
    quotes, report, s = load_variable(source, x, y, unit, sessions, idea=idea, **inputs)
    if s is None:
        raise ValueError(" ".join(report["issues"]))
    return dict(diagnostics(s, bins, dt, plot=plot), report=report, latest=latest(quotes, s))


def diagnostics(s, bins=12, dt=1., *, plot=True):
    check_grid(s)
    if s.empty or not s.attrs.get("unit"):
        raise ValueError("Provide a nonempty series with its quote unit.")
    study = dict(spread=s, sample=series_key(s), dt=dt)
    regroup(study, bins, plot=plot)
    return study


def regroup(study, bins, *, plot=True):
    """Regrouping changes the display and requires a fresh review, never a new estimate."""
    study.update(bins=bins, empirical=None, figure=None, approval=None, current=None)
    study.pop("diagnostic_error", None)
    if len(study["spread"]) < 2:
        study["diagnostic_error"] = "At least two observations are needed to measure changes."
        return
    try:
        table = buckets(study["spread"], bins, study["dt"])
        table.attrs["dt"] = study["dt"]
        study["empirical"] = table
        if plot:
            study["figure"] = diagnostic_figure(table, study["dt"], unit=study["spread"].attrs["unit"])
    except (ValueError, TypeError, ArithmeticError, RuntimeError, IndexError) as exc:
        study["diagnostic_error"] = str(exc)


def require_diagnostics(study, dt):
    if not study or study["empirical"] is None or study["sample"] != series_key(study["spread"]):
        raise ValueError("Run diagnostics on the current data before fitting.")
    if dt != study["dt"] or dt != study["empirical"].attrs["dt"]:
        raise ValueError("Use the same time step as the diagnostics.")
    check_grid(study["spread"])


def preview(study, spec, components=None):
    """Return each valid initial curve even when the other side is incomplete."""
    require_diagnostics(study, spec.dt)
    spread = study["spread"]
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
        checks = models.assess_drift(models.build_model(spec, parts), grid, wider, extended[0], spread.attrs["unit"])
    return dict(curve=("Initial", grid, *curves), errors=errors, checks=checks)


def _identity(fitted):
    model, study = fitted["model"], fitted["study"]
    return (fitted["id"], repr(fitted["spec"]), model.drift, model.diffusion, model.transition, model.dt, model.domain,
            model.forms, tuple(model.params.items()), tuple((model.bounds or {}).items()),
            study["bins"], study["dt"], study["sample"])


def _review(study, model, record):
    """Only the active review needs observations, grouped predictions and errors."""
    spread = study["spread"]
    table, errors = validation(spread, model, study["empirical"])
    record.update(mean=errors.mean(), sd=errors.std())
    fitted = dict(record, study=study, model=model, spread=spread.copy(), table=table, errors=errors, accepted=False)
    study["current"] = fitted["identity"] = _identity(fitted)
    return fitted


def fit_model(study, model, *, fit_id=None):
    """Each attempt revokes the old approval, even when estimation fails."""
    study.update(approval=None, current=None)
    if not isinstance(model, (models.Specification, SDE)):
        raise ValueError("Supply a model specification or an SDE.")
    require_diagnostics(study, model.dt)
    spec = deepcopy(model) if isinstance(model, models.Specification) else None
    initial = models.build_model(spec) if spec is not None else deepcopy(model)
    spread = study["spread"]
    models.assess(initial, spread)
    fitted = fit(spread, initial)
    values = spread.to_numpy()
    loglike = float(np.sum(fitted.conditional(values[:-1]).logpdf(values[1:])))
    if not np.isfinite(loglike):
        raise ValueError("Nonfinite fitted likelihood. Check the equation and bounds.")
    checks = models.assess(fitted, spread)
    checks["warnings"].extend(models.estimation_warnings(fitted, spread))
    record = dict(id=fit_id, spec=spec, sample=study["sample"], params=fitted.params.copy(), checks=checks,
                  loglike=loglike, method=models.MLE if fitted.transition is not None else models.PMLE)
    return _review(study, fitted, record)


def save_fit(fitted, label=""):
    """History stores definitions and numerical results, never widgets, charts or paths."""
    fields = ("id", "sample", "spec", "params", "checks", "loglike", "method", "mean", "sd")
    return deepcopy({key: fitted[key] for key in fields} | {"label": label})


def stored_model(study, record):
    require_diagnostics(study, record["spec"].dt)
    if study["sample"] != record["sample"]:
        raise ValueError("This fit belongs to another analysis.")
    return replace(models.build_model(record["spec"]), params=record["params"].copy())


def restore_fit(study, record):
    study.update(approval=None, current=None)
    return _review(study, stored_model(study, record), deepcopy(record))


def _check_fit(fitted):
    study, model = fitted["study"], fitted["model"]
    require_diagnostics(study, model.dt)
    if (fitted["identity"] != _identity(fitted) or study["current"] != fitted["identity"]
            or series_key(fitted["spread"]) != study["sample"]):
        raise ValueError("The sample, intervals or fit changed. Review the current fit again.")
    checks = models.assess(model, fitted["spread"])
    if checks["blocks"]:
        raise ValueError(" ".join(checks["blocks"]))


def accept_fit(fitted, *, reviewed=False):
    """Only one reviewed fit per analysis can authorize conditional calculations."""
    _check_fit(fitted)
    if fitted["checks"]["warnings"] and not reviewed:
        raise ValueError("Review the unresolved mathematical and numerical warnings before acceptance.")
    fitted["study"]["approval"] = fitted["identity"]
    fitted["accepted"] = True


def run_analysis(fitted, analysis, *, horizons=None, steps=None, level=None, **options):
    if (not fitted or not fitted.get("accepted")
            or fitted["study"].get("approval") != fitted["identity"]):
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
            raise ValueError("Enter a finite barrier in the variable's units.")
        paths = simulate(model, start, steps, **options)
        return dict(result, table=passage_table(paths, level, model.dt))
    if analysis == "rules":
        equilibrium = options.get("equilibrium")
        if not options.get("rules") or equilibrium is None or not np.isfinite(equilibrium):
            raise ValueError("Supply an equilibrium and at least one execution rule.")
        return dict(result, table=compare_rules(model, start, steps=steps, **options))
    if analysis == "risk":
        table = horizon_risk(model, start, horizons, **options)
        table.insert(0, "observations", horizons)
        return dict(result, table=table)
    if analysis == "forecast":
        return result | forecast_result(model, start, horizons, spread.attrs["unit"], **options)
    raise ValueError("Choose forecast, risk, bootstrap, passage or rules.")


def forecast_result(model, start, horizons, unit, **options):
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    try:
        table = forecasts(model, start, horizons, ax=ax, **options)
        table.insert(0, "observations", horizons)
        ax.set_xlabel(f"Level ({unit})")
        result = dict(table=table, figure=fig)
        if model.transition is models.ou:
            result.update(half_life=np.log(2)/model.params["kappa"], stationary_sd=stationary_law(model).std())
        return result
    except Exception:
        plt.close(fig)
        raise


def sample_summary(quotes, report):
    dates = f"{quotes.index[0]:%Y-%m-%d} to {quotes.index[-1]:%Y-%m-%d} · " if len(quotes) else ""
    gaps = report["gaps"]
    gap = f" · {len(gaps):,} gaps longer than one day (maximum {gaps.max()} days)" if len(gaps) else ""
    return f"{dates}{len(quotes):,} observations · {report['calendar']}{gap}"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Study one series or a difference of two comparable quotes.")
    parser.add_argument("source", metavar="csv")
    parser.add_argument("x", help="First quote or supplied series")
    parser.add_argument("y", nargs="?", help="Quote to subtract")
    parser.add_argument("--idea", choices=IDEAS, required=True)
    parser.add_argument("--unit", required=True, help="bp, percent or decimal. Add /√year for normal volatility.")
    parser.add_argument("--y-unit", help="Second unit if different")
    parser.add_argument("--y-source", help="Optional second CSV")
    parser.add_argument("--reverse", action="store_true", help="Reverse a permitted subtraction")
    parser.add_argument("--calendar", help="Expected dates CSV. Default to common observation dates.")
    parser.add_argument("--bins", type=int, default=12)
    parser.add_argument("--dt", type=float, default=1., help="Model time per observation")
    args = vars(parser.parse_args(argv))
    calendar, second = args.pop("calendar"), args.pop("y_unit")
    if second:
        if not args["y"]:
            parser.error("Choose a second quote before specifying its unit.")
        args["unit"] = (args["unit"], second)
    try:
        study = run_diagnostics(**args, sessions=read_calendar(calendar) if calendar else None)
    except (OSError, KeyError, ValueError, ArithmeticError) as exc:
        parser.error(str(exc))
    s, report = study["spread"], study["report"]
    print(study["latest"])
    print(sample_summary(s, report), "One step per retained observation.")
    print(report["examples"].to_string(index=False))
    for label, dates in date_checks(report).items():
        print(label, len(dates))
    if report.get("warning"):
        print(report["warning"])
    if "diagnostic_error" in study:
        print(study["diagnostic_error"])
    if study["empirical"] is not None:
        print(study["empirical"].to_string(na_rep=""))
    figure = history(s)
    try:
        plt.show()
    finally:
        plt.close(figure)
        if study["figure"] is not None:
            plt.close(study["figure"])


if __name__ == "__main__":
    # Windows pipes may use a code page without mathematical symbols.
    if sys.platform == "win32" and isinstance(sys.stdout, TextIOWrapper) and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    main()
