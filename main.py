"""One curve study, from aligned observations through a reviewed model and common paths."""

import argparse
import sys
from io import TextIOWrapper

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import check_grid, date_checks, load_pair, read_calendar, series_key
import mean_reversion as mr
from models import EMPIRICAL, OU, log_likelihood
from spread import construct_spread, history, latest


CLOCKS = {None: "Observations", 252: "Trading days · 252/year", 365: "Calendar days · 365/year",
          52: "Weekly · 52/year", 12: "Monthly · 12/year", 4: "Quarterly · 4/year"}
MAX_STEPS = 2000


def horizons(annual=None, steps=None):
    if steps is None and annual in (252, 365):
        counts = [5, 10, 21, 42, 63, 126, 189, 252] if annual == 252 else [7, 14, 30, 61, 91, 183, 274, 365]
        return dict(zip("1W 2W 1M 2M 3M 6M 9M 1Y".split(), counts))
    if steps is None:
        steps = {4: [1, 2, 3, 4], 12: [1, 2, 3, 6, 9, 12], 52: [1, 2, 4, 9, 13, 26, 39, 52]}.get(
            annual, [1, 5, 10, 21, 42, 63, 126, 252])
    if (not steps or np.asarray(steps).dtype.kind not in "iu" or min(steps) < 1
            or max(steps) > MAX_STEPS or len(set(steps)) != len(steps)):
        raise ValueError(f"Enter distinct whole horizons between 1 and {MAX_STEPS} observations.")
    return {f"{n} step" if n == 1 else f"{n} steps": n for n in sorted(steps)}


def time_step(index, annual):
    if annual is None:
        return 1.
    if annual not in CLOCKS or not isinstance(index, pd.DatetimeIndex):
        raise ValueError("Choose an available dated frequency or use observations.")
    gaps = index.to_series().diff().dropna().dt.days
    if annual in (12, 4, 52):
        periods = index.to_period({12: "M", 4: "Q", 52: "W"}[annual])
        valid = (np.diff(periods.asi8) == 1).all()
    elif annual == 365:
        valid = (gaps == 1).all()
    else:
        dates = index.to_numpy(dtype="datetime64[D]")
        valid = gaps.median() == 1 or (np.busday_count(dates[:-1], dates[1:]) == 1).all()
    if len(gaps) and not valid:
        raise ValueError("The dates do not support this frequency. Check the calendar or use observations.")
    return 1/annual


def load_variable(source, x, y=None, unit=None, sessions=None, *, idea, **inputs):
    if (idea, y is None) not in (("curve", False), ("series", True)):
        raise ValueError("Choose two yields for a curve or one supplied series.")
    quotes, report = load_pair(source, x, y, unit, sessions, return_report=True, **inputs)
    return quotes, report, None if report["issues"] else construct_spread(quotes, idea)


def run_diagnostics(source, x, y=None, unit=None, sessions=None, *, idea, annual=None, bins=10, **inputs):
    quotes, report, s = load_variable(source, x, y, unit, sessions, idea=idea, **inputs)
    if s is None:
        raise ValueError(" ".join(report["issues"]))
    return dict(diagnostics(s, bins, annual), report=report, quotes=quotes, latest=latest(quotes, s))


def diagnostics(s, bins=10, annual=None):
    check_grid(s)
    if s.empty or not s.attrs.get("unit"):
        raise ValueError("Provide a nonempty series with its unit.")
    study = dict(spread=s, sample=(series_key(s), annual), annual=annual, dt=time_step(s.index, annual), kind=None)
    regroup(study, bins)
    return study


def _current(study):
    s = study["spread"]
    if (series_key(s), study["annual"]) != study["sample"] or time_step(s.index, study["annual"]) != study["dt"]:
        raise ValueError("The data or time scale changed. Analyze the current sample again.")
    return s


def regroup(study, bins):
    """Chart intervals affect estimation only for a model defined by those intervals."""
    s = _current(study)
    study.update(bins=bins, empirical=mr.buckets(s, bins, study["dt"]) if len(s) > 1 else None)
    if study["kind"] == EMPIRICAL:
        fit_model(study, EMPIRICAL)
    elif study.get("fit"):
        study["empirical"] = mr.validation(s, study["fit"]["model"], study["empirical"])


def fit_model(study, kind):
    """Clear approval and every derived result before attempting a replacement fit."""
    study.update(kind=kind, fit=None, error=None)
    s, bins, dt = _current(study), study["bins"], study["dt"]
    if len(s) < 2:
        study["error"] = "At least two levels are needed to measure changes."
        return
    table = study["empirical"]
    if len(table) != bins:
        table = mr.buckets(s, bins, dt)
    study["empirical"] = table = table.drop(columns=["step_drift", "step_diffusion"], errors="ignore")
    if kind is None:
        return
    try:
        if kind == EMPIRICAL:
            table = mr.partition(s, bins, dt, table)
            model = mr.empirical_model(table, s.iloc[-1], dt)
        else:
            model = mr.fit(s, kind, dt)
        matched = mr.validation(s, model, table)
        likelihood = None if kind == EMPIRICAL else log_likelihood(s, model)
        if likelihood is not None and not np.isfinite(likelihood):
            raise ValueError("The fitted likelihood is undefined.")
    except mr.FIT_ERRORS as exc:
        study["error"] = str(exc)
        return
    try:
        check = mr.chronological(s, kind, dt, bins)
    except mr.FIT_ERRORS as exc:
        check = f"Chronological check unavailable. {exc}"
    study.update(empirical=matched, fit=dict(model=model, check=check, likelihood=likelihood,
                                            definition=_definition(study, model), approved=False))


def _definition(study, model):
    partition = ()
    if model.kind == EMPIRICAL:
        partition = (study["bins"], model.edges.tobytes(), model.drift.tobytes(), model.diffusion.tobytes())
    return study["sample"], model.kind, model.dt, tuple(model.params.items()), partition


def _current_fit(study):
    _current(study)
    fit = study.get("fit")
    if (not fit or study["kind"] != fit["model"].kind or fit["definition"] != _definition(study, fit["model"])):
        raise ValueError("Review a valid fit on the current sample before continuing.")
    return fit


def accept(study):
    _current_fit(study)["approved"] = True


def scenarios(study, steps):
    """Extend the existing simulation only when a later date is needed."""
    s, fit = study["spread"], _current_fit(study)
    if not fit["approved"]:
        raise ValueError("Choose and approve the current model first.")
    if not 1 <= steps <= MAX_STEPS:
        raise ValueError(f"Choose a deadline of 1 to {MAX_STEPS} steps.")
    model = fit["model"]
    if "paths" not in fit:
        rng = np.random.default_rng(42)
        paths = mr.simulate(model, s.iloc[-1], steps, seed=rng)
        try:
            reference, note = mr.stationary(model, s)
        except mr.FIT_ERRORS as exc:
            reference, note = None, f"Stationary simulation unavailable. {exc}"
        mean = model.params.get("mu")
        if model.kind == EMPIRICAL and reference is not None:
            mean = reference.mean()
        fit.update(paths=paths, rng=rng, reference=reference, note=note, mean=mean)
    elif steps >= fit["paths"].shape[1]:
        paths = fit["paths"]
        extra = mr.simulate(model, paths[:, -1], steps+1-paths.shape[1], seed=fit["rng"])
        fit["paths"] = np.concatenate((paths, extra[:, 1:]), axis=1)
    if model.kind not in (OU, EMPIRICAL) and fit.get("checked") != fit["paths"].shape[1]:
        fit["refinement"] = mr.refinement(model, fit["paths"])
        fit["checked"] = fit["paths"].shape[1]
    return fit["paths"]


def sample_summary(quotes, report):
    dates = f"{quotes.index[0]:%Y-%m-%d} to {quotes.index[-1]:%Y-%m-%d} · " if len(quotes) else ""
    gaps = report["gaps"]
    gap = f" · {len(gaps):,} gaps longer than one day (maximum {gaps.max()} days)" if len(gaps) else ""
    return f"{dates}{len(quotes):,} observations · {report['calendar']}{gap}"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Inspect one supplied series or a long minus short curve spread.")
    parser.add_argument("source", metavar="csv")
    parser.add_argument("x", help="Longer yield or supplied series")
    parser.add_argument("y", nargs="?", help="Shorter yield")
    parser.add_argument("--idea", choices=["curve", "series"], required=True)
    parser.add_argument("--unit", required=True, help="bp, percent or decimal for yields, declared unit for a series")
    parser.add_argument("--to-bp", action="store_true", help="Convert a supplied rate to bp")
    parser.add_argument("--y-unit", help="Second unit if different")
    parser.add_argument("--y-source", help="Optional second CSV")
    parser.add_argument("--calendar", help="Expected dates CSV")
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--annual", type=int, choices=[n for n in CLOCKS if n])
    args = vars(parser.parse_args(argv))
    calendar, second = args.pop("calendar"), args.pop("y_unit")
    if second:
        args["unit"] = (args["unit"], second)
    try:
        study = run_diagnostics(**args, sessions=read_calendar(calendar) if calendar else None)
    except (OSError, KeyError, ValueError, ArithmeticError) as exc:
        parser.error(str(exc))
    s, quotes, report = study["spread"], study["quotes"], study["report"]
    print(study["latest"])
    print(sample_summary(quotes, report), CLOCKS[study["annual"]])
    print(report["examples"].to_string(index=False))
    for label, dates in date_checks(report).items():
        print(label, len(dates))
    if report.get("warning"):
        print(report["warning"])
    figures = list(history(s, quotes))
    if study["empirical"] is not None:
        print(study["empirical"].to_string(na_rep=""))
        figures.extend(mr.diagnostic_figure(study["empirical"], s, study["dt"]))
    for title, fig, caption in figures:
        fig.suptitle(title)
        print(title, caption)
    try:
        plt.show()
    finally:
        for _, fig, _ in figures:
            plt.close(fig)


if __name__ == "__main__":
    # Windows pipes may use a code page without mathematical symbols.
    if sys.platform == "win32" and isinstance(sys.stdout, TextIOWrapper) and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    main()
