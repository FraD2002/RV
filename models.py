"""Conditional model selection and exact Ornstein–Uhlenbeck calculations in observation time."""

import math

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln
from scipy.stats import gaussian_kde, norm, t


PARAMETERS = ("mu", "k", "sigma", "half_life")


def _estimate(levels):
    """Fit one or more histories along the last axis, conditioning on the first level."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # Shift first so rounding the mean of a constant series cannot create variation.
        x = levels[..., :-1] - levels[..., :1]
        y = levels[..., 1:] - levels[..., :1]
        x_mean = x.mean(axis=-1)
        x -= x_mean[..., None]
        y -= y.mean(axis=-1, keepdims=True)
        ss = (x * x).sum(axis=-1)
        b = (x * y).sum(axis=-1) / ss
        residuals = y - b[..., None] * x
        v = (residuals * residuals).mean(axis=-1)

        # The mean change telescopes. Avoid subtracting two nearly equal means.
        change = (levels[..., -1] - levels[..., 0]) / x.shape[-1]
        gap = 1 - b
        mu = levels[..., 0] + x_mean + change / gap
        k = -np.log(b)
        sigma = np.sqrt(v) * np.sqrt((2 * k / gap) / (1 + b))
        half_life = np.log(2) / k

    fit = dict(mu=mu, k=k, sigma=sigma, half_life=half_life, b=b, v=v)
    # Allow for a few rounding errors from centering, regression and subtraction.
    roundoff = 8 * np.finfo(float).eps
    tolerance = roundoff * np.max(np.abs(levels), axis=-1)
    checks = (
        (ss > 0, "Starting levels must vary."),
        ((b > roundoff) & (gap > roundoff),
         "The fitted slope must lie strictly between zero and one."),
        (np.sqrt(v) > tolerance, "Residual variance is zero or numerically negligible."),
        (np.isfinite(list(fit.values())).all(axis=0), "OU estimates must be finite."),
    )
    valid = True
    for ok, message in checks:
        if levels.ndim == 1 and not ok:
            raise ValueError(message)
        valid = valid & ok
    return fit, valid


def fit_ou(series):
    """Estimate OU parameters by exact Gaussian conditional maximum likelihood."""
    levels = np.asarray(series, dtype=float)
    if levels.ndim != 1 or len(levels) < 4:
        raise ValueError("OU estimation requires at least four levels.")
    if not np.isfinite(levels).all():
        raise ValueError("OU estimation requires finite levels.")
    return _estimate(levels)[0]


def moments(fit, x):
    """Conditional mean and standard deviation of the next change at each level."""
    x = np.asarray(x, dtype=float)
    return (1 - fit["b"]) * (fit["mu"] - x), np.full_like(x, np.sqrt(fit["v"]))


MEANS = ("linear", "cubic", "threshold", "smooth")
VARIANCES = {
    "constant": (),
    "quadratic": ("q",),
    "garch": ("alpha", "beta"),
    "combined": ("alpha", "beta", "q"),
}


def is_ou(fit):
    return fit["mean"] == "linear" and fit["variance"] == "constant" and not fit["student"]


def _weight(u, mean):
    if mean == "cubic":
        return np.minimum(u**2 / 9, 1)
    if mean == "threshold":
        return u >= 0
    return -np.expm1(-.65 * u**2)


def expected_change(x, mean, p, scale):
    """One-step conditional mean change at the supplied starting levels."""
    d = np.asarray(x) - p["m"]
    r = p["r0"]
    if mean != "linear":
        r = r + (p["r1"] - r) * _weight(d / scale, mean)
    return (r - 1) * d


def _filter(x, mean, p, initial, scale=1.):
    change = expected_change(x[:-1], mean, p, scale)
    e = np.diff(x) - change
    h = np.full_like(e, p["omega"])
    if "q" in p:
        h += p["q"] * (x[:-1] - p["m"])**2
    if "alpha" in p:
        # h[0] forecasts the first move. Only lagged innovations enter this recursion.
        h[0] += (p["alpha"] + p["beta"]) * initial
        h[1:] += p["alpha"] * e[:-1]**2
        h = lfilter([1.], [1., -p["beta"]], h)
    return change, e, h


def _log_likelihood(e, h, nu=None):
    if nu is None:
        return -.5 * (np.log(2 * np.pi) * len(e) + np.log(h).sum() + (e**2 / h).sum())
    normalizer = gammaln((nu + 1) / 2) - gammaln(nu / 2) - .5 * np.log((nu - 2) * np.pi)
    return (len(e) * normalizer - .5 * np.log(h).sum()
            - .5 * (nu + 1) * np.log1p(e**2 / ((nu - 2) * h)).sum())


def _q_limit(p):
    r = max(p["r0"], p.get("r1", 0.))
    return (1 - r**2) * (1 - (p.get("alpha", 0.) + p.get("beta", 0.)))


def _admissible(p):
    return (all(map(math.isfinite, p.values())) and p["omega"] > 0 and p.get("nu", 3) > 2
            and 0 < p["r0"] < 1 and 0 < p.get("r1", .5) < 1
            and min(p.get("alpha", 0), p.get("beta", 0)) >= 0
            and 0 <= p.get("q", 0) < _q_limit(p))


def _evaluate(x, initial, mean, p, scale=1.):
    if not _admissible(p):
        raise ValueError("Inadmissible parameters")
    change, e, h = _filter(x, mean, p, initial, scale)
    ll = _log_likelihood(e, h, p.get("nu"))
    if not np.isfinite(ll) or np.any(h <= 0):
        raise ValueError("Undefined conditional likelihood")
    return dict(params=p, change=change, h=h, ll=ll)


class _Unidentified(ValueError):
    """A fixed family needs more independent variation in this sample."""


def _check_design(starts, mean, p):
    d = starts - p["m"]
    if mean != "linear":
        if mean == "threshold" and not d.min() < 0 < d.max():
            raise _Unidentified("Threshold lacks observations on both sides")
        slopes = np.column_stack((np.ones_like(d), d, d * _weight(d, mean)))
        if np.linalg.matrix_rank(slopes, tol=1e-8 * np.linalg.norm(d)) < 3:
            raise _Unidentified("Two slopes are not identified")
    if "q" in p and np.ptp(d**2) <= 1e-10:
        raise _Unidentified("Level effect is not identified")


def _check_variance_design(x, initial, fit):
    """Lagged shocks, variances and any level effect must supply distinct information."""
    p, h = fit["params"], fit["h"]
    e = np.diff(x) - fit["change"]
    terms = [np.ones_like(h), np.r_[initial, e[:-1]**2], np.r_[initial, h[:-1]]]
    if "q" in p:
        terms.append((x[:-1] - p["m"])**2)
    design = np.column_stack(terms)
    if np.linalg.matrix_rank(design, tol=1e-8 * np.linalg.norm(design)) < len(terms):
        raise _Unidentified("Variance terms are not separately identified")


# Fit log correction fractions, log variance intercept and log excess degrees of freedom.
# Fractions of the remaining variance budget allow exact zero effects at nested fits.
_MAX_NU = 10002.
_BOUNDS = dict(m=(None, None), r0=(-30., -1e-12), r1=(-30., -1e-12), omega=(-32., 16.),
               alpha=(0., 1 - 1e-9), beta=(0., 1 - 1e-9), q=(0., 1 - 1e-9), nu=(-9., math.log(_MAX_NU - 2)))


def _encode(p, initial):
    t = p.copy()
    for key in ("r0", "r1"):
        if key in p:
            t[key] = math.log1p(-p[key])
    t["omega"] = math.log(p["omega"] / initial)
    if "alpha" in p:
        t["alpha"] /= 1 - p["beta"]
    if "q" in p:
        t["q"] /= _q_limit(p)
    if "nu" in p:
        t["nu"] = math.log(p["nu"] - 2)
    return t


def _decode(t, initial):
    p = t.copy()
    for key in ("r0", "r1"):
        if key in t:
            p[key] = -math.expm1(t[key])
    p["omega"] = initial * math.exp(t["omega"])
    if "alpha" in t:
        p["alpha"] *= 1 - p["beta"]
    if "q" in t:
        p["q"] *= _q_limit(p)
    if "nu" in t:
        p["nu"] = 2 + math.exp(t["nu"])
    return p


def _starts(keys, p, initial):
    start = dict(r1=p["r0"], alpha=0., beta=0., q=0., nu=8.) | p
    base = _encode({key: start[key] for key in keys}, initial)
    yield base
    # Try persistent volatility away from the zero-shock boundary and both sides of the centre.
    for sign in (-1, 1) if "r1" in keys else (1,):
        trial = base.copy()
        if "alpha" in keys:
            trial.update(alpha=.5, beta=.84, omega=math.log(.08))
        if "q" in keys:
            trial["q"] = .15
        if "nu" in keys:
            trial["nu"] = math.log(20)
        if "r1" in keys:
            trial.update(m=sign * .4, r1=base["r0"] - sign * .7)
        yield trial


def _maximize(x, initial, mean, keys, starts):
    """Fit one family by conditional MLE in centered, unit-SD coordinates."""
    bounds = [_BOUNDS[key] for key in keys]

    def evaluate(theta):
        p = _decode(dict(zip(keys, theta)), initial)
        return _evaluate(x, initial, mean, p)

    def loss(theta):
        try:
            return -evaluate(theta)["ll"] / (len(x) - 1)
        except (ValueError, ArithmeticError):
            return 1e50

    best = None
    reason = ValueError("Optimizer did not converge")
    for start in starts:
        try:
            result = minimize(loss, [start[key] for key in keys], method="L-BFGS-B", bounds=bounds,
                              options=dict(ftol=1e-13, gtol=1e-8, maxls=40))
            if not result.success or not np.isfinite(result.fun):
                continue
            fit = evaluate(result.x)
            if not math.isclose(fit["ll"], -(len(x) - 1) * result.fun, abs_tol=1e-7):
                raise ValueError("Likelihood check failed")
            _check_design(x[:-1], mean, fit["params"])
            if best is None or fit["ll"] > best["ll"]:
                best = fit
                best["bounds"] = [key for key, value, (low, high) in zip(keys, result.x, bounds)
                                  if high is not None and (high - value < 1e-7 or (low and value - low < 1e-7))]
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            reason = exc if isinstance(exc, _Unidentified) else ValueError(str(exc))
    if best is None:
        raise reason
    hits = best.pop("bounds")
    if best["params"].get("nu", 0) >= _MAX_NU - 1:
        best["status"] = "Effectively Gaussian"
    elif hits:
        labels = {"alpha": "α + β", "beta": "β", "q": "q", "r0": "r₀", "r1": "r₁", "omega": "ω", "nu": "ν"}
        best["status"] = "Numerical bound on " + ", ".join(labels[key] for key in hits)
    return best


def _optimize(x, initial, mean, keys, nested):
    """Use nested alternatives for starting values and comparisons during selection only."""
    student = "nu" in keys
    same = [f for f in nested if f["student"] == student]
    warm = max(same or nested, key=lambda f: f["ll"])
    gaussian = next((f for f in nested if student and not f["student"] and f["k"] == len(keys) - 1), None)
    starts = list(_starts(keys, warm["params"], initial))
    if gaussian:
        # Seed the Gaussian limit as well as the best finite-ν nested fit.
        starts.append(_encode(dict(gaussian["params"], nu=_MAX_NU), initial))
    best = _maximize(x, initial, mean, keys, starts)
    if same and best["ll"] < warm["ll"] - 1e-5:
        raise ValueError("Worse likelihood than a nested fit")
    if gaussian and best["ll"] <= gaussian["ll"]:
        boundary = _evaluate(x, initial, mean, dict(gaussian["params"], nu=_MAX_NU))
        if best["ll"] < boundary["ll"] - 1e-5:
            raise ValueError("Worse likelihood than the Gaussian limit")
        return dict(ll=gaussian["ll"], status="Gaussian limit")
    if any(abs(f["ll"] - best["ll"]) < 1e-6 and np.allclose(f["change"], best["change"])
           and np.allclose(f["h"], best["h"]) for f in same):
        best["status"] = "Equivalent to simpler fit"
        return best
    if "alpha" in keys:
        _check_variance_design(x, initial, best)
    return best


def _best(fits):
    minimum = min(f["bic"] for f in fits)
    tied = (f for f in fits if f["bic"] <= minimum + 1e-7)
    return min(tied, key=lambda f: (f["k"], MEANS.index(f["mean"]),
                                    tuple(VARIANCES).index(f["variance"]), f["student"]))


def _variance_notes(rows, winner):
    scores = {r["variance"]: r["bic"] for r in rows if r["mean"] == winner["mean"]
              and r["student"] == winner["student"] and r["bic"] is not None}
    for label, base, extra in (("Past shocks", "constant", "garch"), ("Additional level effect", "garch", "combined")):
        if base in scores and extra in scores:
            diff = scores[extra] - scores[base]
            yield f"{label} · BIC change {diff:+.3g}."


def _sample(series):
    """Recompute the shape scale and the fixed OU initialization for this history."""
    index = getattr(series, "index", None)
    if hasattr(index, "is_monotonic_increasing") and (not index.is_monotonic_increasing or not index.is_unique):
        raise ValueError("Observations must be in strictly increasing date order.")
    ou = fit_ou(series)
    levels = np.asarray(series, dtype=float)
    center, scale = levels[:-1].mean(), levels[:-1].std()
    if not np.isfinite(scale) or scale <= 8 * np.finfo(float).eps * np.max(abs(levels[:-1])):
        raise ValueError("Starting levels have negligible variation.")
    return levels, ou, center, scale, (levels - center) / scale, ou["v"] / scale**2


def _keys(mean, variance, student):
    keys = ("m", "r0", "omega") + (("r1",) if mean != "linear" else ()) + VARIANCES[variance]
    return keys + ("nu",) if student else keys


def _original_fit(fit, levels, ou, center, scale):
    """Restore units, repeat the likelihood check and compute per-fit derived values."""
    p = fit["params"].copy()
    p.update(m=center + scale * p["m"], omega=scale**2 * p["omega"])
    if is_ou(fit):
        p.update(m=ou["mu"], omega=ou["v"])
    checked = _evaluate(levels, ou["v"], fit["mean"], p, scale)
    if not math.isclose(checked["ll"], fit["ll"] - (len(levels) - 1) * math.log(scale), abs_tol=1e-6):
        raise ValueError("The likelihood check failed")
    result = dict(fit, **checked, scale=scale)
    if fit["mean"] == "linear":
        result["half_life"] = math.log(.5) / math.log(p["r0"])
    return result


def refit(series, fit):
    """Re-estimate only the given family on one new history, without model selection."""
    if "params" not in fit or is_ou(fit):
        return fit_ou(series)
    levels, ou, center, scale, x, initial = _sample(series)
    mean, variance, student = fit["mean"], fit["variance"], fit["student"]
    keys = _keys(mean, variance, student)
    if len(levels) - 1 <= len(keys):
        raise _Unidentified("Too few transitions")
    p = fit["params"].copy()
    p.update(m=(p["m"] - center) / scale, omega=p["omega"] / scale**2)
    candidate = _maximize(x, initial, mean, keys, _starts(keys, p, initial))
    # If the infinite-ν limit improves the objective, retry close to that boundary.
    # Every optimization still estimates all parameters of the Student-t family.
    if student and candidate["ll"] <= _log_likelihood(np.diff(x) - candidate["change"], candidate["h"]):
        start = _encode(dict(candidate["params"], nu=_MAX_NU), initial)
        candidate = _maximize(x, initial, mean, keys, [start])
    if "alpha" in keys:
        _check_variance_design(x, initial, candidate)
    candidate.update(mean=mean, variance=variance, student=student)
    result = _original_fit(candidate, levels, ou, center, scale)
    if student and (result.get("status") == "Effectively Gaussian" or
                    result["ll"] <= _log_likelihood(np.diff(levels) - result["change"], result["h"])):
        result["status"] = "Gaussian limit"
        result["params"]["nu"] = np.nan
    elif "status" in result or any(result["params"][key] == 0 for key in VARIANCES[variance]):
        result["status"] = "Boundary"
    else:
        result["status"] = "Fitted"
    return result


def select_model(series):
    """Compare volatility first, test linearity once, then revisit volatility only for a new mean."""
    levels, ou, center, scale, x, initial = _sample(series)
    n = len(levels) - 1
    benchmark = dict(m=(ou["mu"] - center) / scale, r0=ou["b"], omega=initial)
    fits, rows = {}, []

    def attempt(stage, mean, variance, student):
        key = (mean, variance, student)
        if key in fits:
            return
        keys = _keys(mean, variance, student)
        k = len(keys)
        row = dict(stage=stage, mean=mean, variance=variance, student=student, k=k,
                   ll=None, bic=None, delta=None, status="Fitted")
        rows.append(row)
        try:
            if n <= k:
                raise ValueError("Too few transitions")
            if is_ou(row):
                fit = _evaluate(x, initial, mean, benchmark)
            else:
                nested = [f for f in fits.values() if f["mean"] in ("linear", mean) and f["params"].keys() <= set(keys)]
                fit = _optimize(x, initial, mean, keys, nested)
                row["status"] = fit.get("status", "Fitted")
            row["ll"] = fit["ll"] - n * math.log(scale)
            row["bic"] = -2 * row["ll"] + k * math.log(n)
            if "params" in fit:
                fits[key] = dict(row, **fit)
        except (ValueError, ArithmeticError) as exc:
            if is_ou(row) and n > k:
                raise
            row["status"] = str(exc)

    def volatility(mean, stage):
        for variance in VARIANCES:
            for student in (False, True):
                attempt(stage, mean, variance, student)

    volatility("linear", "Volatility")
    test = linearity_test(series)
    test["reject"] = None if test["pvalue"] is None else test["pvalue"] < .05

    def report(warning, winner=None, provisional=True):
        scored = [row for row in rows if row["bic"] is not None]
        if scored:
            minimum = min(row["bic"] for row in scored)
            for row in scored:
                row["delta"] = row["bic"] - minimum
        notes = list(_variance_notes(rows, winner)) if winner else []
        return dict(ou=ou, test=test, rows=rows, winner=winner, provisional=provisional,
                    warning=warning, variance_notes=notes)

    if len(fits) <= 1:
        return report("Model selection unavailable. No alternative could be compared with OU.")

    linear = winner = _best(fits.values())
    warnings = []
    if test["reject"] is None:
        warnings.append("Linearity test unavailable. " + test["reason"])
    elif test["reject"]:
        for mean in MEANS[1:]:
            attempt("Mean", mean, linear["variance"], linear["student"])
        alternatives = [f for f in fits.values() if f["mean"] != "linear"]
        if not alternatives:
            return report("Model selection unavailable. Linearity was rejected but no alternative "
                          "mean could be estimated.")
        winner = _best([linear, *alternatives])
        if winner is linear:
            warnings.append("Linearity rejected. BIC still favours the linear model. Drift specification is uncertain.")
        else:
            volatility(winner["mean"], "Recheck")
            winner = _best([linear, *(f for f in fits.values() if f["mean"] == winner["mean"])])

    if any(row["bic"] is None for row in rows):
        warnings.append("Some comparisons were unavailable. See the fit status in the details.")
    if winner["status"] != "Fitted":
        warnings.append(winner["status"] + ".")
    provisional = bool(warnings)
    if provisional:
        warnings.insert(0, "Provisional selection.")

    try:
        winner = _original_fit(winner, levels, ou, center, scale)
    except ValueError as exc:
        return report(f"Model selection unavailable. {exc} in the original units.")
    winner["delta"] = 0.
    p = winner["params"]
    if max(p["r0"], p.get("r1", 0)) > .995:
        level = "long-run mean" if winner["mean"] == "linear" else "zero-drift level"
        warnings.append(f"Persistence is close to one. The {level} may be poorly identified.")
    return report(" ".join(warnings), winner, provisional)


def _transition(fit, dt):
    """Fraction of the gap closed, innovation SD and limiting variance in observation time."""
    k = fit["k"]
    stationary = fit["v"] / -np.expm1(-2 * k)
    return -np.expm1(-k * dt), np.sqrt(stationary * -np.expm1(-2 * k * dt)), stationary


def reference(fit):
    return fit["params"]["m"] if "params" in fit else fit["mu"]


def binomial_interval(count, n):
    """95% Wilson interval, including samples with no events or all events."""
    z = 1.959963984540054
    p = np.asarray(count) / n
    center = (np.asarray(count) + z*z/2) / (n + z*z)
    half = z * np.sqrt(n*p*(1-p) + z*z/4) / (n + z*z)
    return np.where(p == 0, 0., center-half), np.where(p == 1, 1., center+half)


def _last_state(series, fit):
    x = np.asarray(series, dtype=float)
    return x[-1], (x[-1] - x[-2] - fit["change"][-1])**2, fit["h"][-1]


def _step(fit, x, e2, h):
    """One-step mean change and variance, conditional on the previous shock."""
    p = fit["params"]
    variance = (p["omega"] + p.get("alpha", 0.) * e2 + p.get("beta", 0.) * h
                + p.get("q", 0.) * (x - p["m"])**2)
    return expected_change(x, fit["mean"], p, fit["scale"]), variance


def _advance(fit, x, e2, h, z):
    change, variance = _step(fit, x, e2, h)
    shock = np.sqrt(variance) * z
    return x + change + shock, shock**2, variance


def _innovations(rng, size, nu):
    if nu is None:
        return rng.standard_normal(size)
    return rng.standard_t(nu, size) * math.sqrt((nu - 2) / nu)


def path_batches(series, fit, steps, simulations=10_000, seed=42, *, stream=0, initial=None):
    """Whole observation paths including entry. Streams 0–4 separate market, pilot,
    confirmation, historical refits and stationary simulations.
    """
    if (not np.isfinite([steps, simulations]).all() or steps < 1 or steps != int(steps)
            or simulations < 1 or simulations != int(simulations)):
        raise ValueError("Choose positive whole observation and path counts.")
    steps, simulations = int(steps), int(simulations)
    rng = np.random.default_rng([seed, stream, 1])
    levels = np.asarray(series, dtype=float)
    discrete = "params" in fit
    start = levels[-1] if initial is None else levels[0]
    if discrete:
        if initial is None:
            _, last_e2, last_h = _last_state(levels, fit)
        else:
            last_e2 = last_h = initial
    else:
        pull, sd, _ = _transition(fit, 1)
    batch = max(1, 1_000_000 // (steps + 1))
    for offset in range(0, simulations, batch):
        size = min(batch, simulations - offset)
        paths = np.empty((steps + 1, size))
        paths[0] = start
        with np.errstate(over="ignore", invalid="ignore"):
            if discrete:
                e2, h = last_e2, last_h
                for j in range(steps):
                    z = _innovations(rng, size, fit["params"].get("nu"))
                    paths[j+1], e2, h = _advance(fit, paths[j], e2, h, z)
            else:
                paths[1:] = sd * rng.standard_normal((steps, size))
                for prev, current in zip(paths, paths[1:]):
                    current += prev + pull * (fit["mu"] - prev)
        if not np.isfinite(paths).all():
            raise ValueError("Simulation produced a nonfinite path. No paths were discarded.")
        yield paths.T


def forecast_moments(series, fit, steps):
    """Exact mean and variance through each observation date for a linear mean."""
    x = np.asarray(series, dtype=float)[-1]
    dates = np.arange(1, steps + 1)
    if "params" not in fit:
        pull, sd, _ = _transition(fit, dates)
        return x + pull * (fit["mu"] - x), sd**2
    if fit["mean"] != "linear":
        if steps == 1:
            change, h = _step(fit, *_last_state(series, fit))
            return np.array([x + change]), np.array([h])
        raise ValueError("A nonlinear mean requires simulated multi-step moments.")
    p = fit["params"]
    r, m = p["r0"], p["m"]
    gap = r**dates * (x - m)
    _, h = _step(fit, *_last_state(series, fit))
    v = 0.
    variance = np.empty(steps)
    for i, d in enumerate(gap):
        v = variance[i] = r*r*v + h
        h = p["omega"] + (p.get("alpha", 0.) + p.get("beta", 0.))*h + p.get("q", 0.)*(v + d*d)
    if not np.isfinite([gap, variance]).all() or np.any(variance <= 0):
        raise ValueError("Conditional moments are outside numerical precision.")
    return m + gap, variance


def conditional_distributions(fit, x, steps, periods=None):
    """Return OU forecasts and stationary variance. Supply observations per year for convergence Sharpe ratios."""
    mu, k, v = fit["mu"], fit["k"], fit["v"]
    n = np.array(steps, dtype=float, ndmin=1)
    if n.ndim != 1 or not n.size or not np.isfinite(n).all() or np.any(n <= 0):
        raise ValueError("Horizons must be finite and positive.")
    if not np.isfinite([x, mu]).all():
        raise ValueError("The current level and long-run mean must be finite.")
    if not np.isfinite([k, v]).all() or k <= 0 or v <= 0:
        raise ValueError("The OU speed and innovation variance must be finite and positive.")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        pull, sd, stationary_variance = _transition(fit, n)
        change = (mu - x) * pull
        mean = x + change
        z = change / sd
    if not np.isfinite(stationary_variance) or not np.isfinite([mean, change, sd, z]).all() or np.any(sd <= 0):
        raise ValueError("The OU distribution requires finite moments and a positive standard deviation.")

    # Evaluate each tail directly to preserve small probabilities.
    def cdf(values):
        return np.array([0.5 * math.erfc(-value / math.sqrt(2)) for value in values])

    result = dict(mean=mean, change=change, sd=sd, increase=cdf(z), decrease=cdf(-z))
    if periods is not None:
        if not np.isfinite(periods) or periods <= 0:
            raise ValueError("Observations per year must be finite and positive.")
        result.update(trade_ratios(result, n, periods, np.sign(mu - x)))
    return result, stationary_variance


def stationary_sample(fit, seed=42, max_window=32_768):
    """Compare two late windows and two groups of independently shocked chains."""
    p = fit["params"]
    r = max(p["r0"], p.get("r1", 0))
    ab, q = p.get("alpha", 0.) + p.get("beta", 0.), p.get("q", 0.)
    # Slowest decay of the linear second-moment recursion (an upper bound for nonlinear means).
    trace = r*r + ab + q
    rho = (trace + math.sqrt(max(0., trace**2 - 4*r*r*ab))) / 2
    length = max(512, math.ceil(8 / max(1e-16, 1 - max(r, rho))))
    out: dict = dict(mean=None, samples=None, window=length, reason="Persistence exceeds the simulation budget.")
    if length > max_window:
        return out
    rng = np.random.default_rng([seed, 4, 1])
    group = np.repeat([-1., 1.], 32)
    x = p["m"] + group * 2 * fit["scale"]
    e2 = h = fit["h"][-1] * np.where(group < 0, .25, 4.)
    windows = []
    with np.errstate(over="raise", invalid="raise"):
        for i in range(3):
            draws = []
            for j in range(length):
                z = _innovations(rng, len(x), p.get("nu"))
                x, e2, h = _advance(fit, x, e2, h, z)
                if i and j % math.ceil(length / 256) == 0:
                    draws.append(x)
            if i:
                windows.append(np.array(draws))
    sample = np.vstack(windows)
    if not np.isfinite(sample).all():
        raise ValueError("Nonfinite stationary simulation.")

    def stats(a):
        return np.array([a.mean(), a.std(), *np.quantile(a, [.1, .5, .9])])

    mean, sd = sample.mean(), sample.std()
    out["reason"] = "Late windows or independent chain groups disagree."
    if sd <= 0 or any(np.max(abs(stats(a) - stats(b))) > .2*sd
                      for a, b in (windows, np.hsplit(sample, 2))):
        return out
    if fit["mean"] == "linear":
        target_sd = math.sqrt(p["omega"] / (_q_limit(p) - q))
        if max(abs(mean - p["m"]), abs(sd - target_sd)) > .2*target_sd:
            out["reason"] = "The simulated mean or SD disagrees with the exact stationary moments."
            return out
    out.update(samples=sample.ravel(), mean=mean, reason="")
    return out


def terminal_draws(values, count, seed):
    """Marginal OU draws for density illustrations only."""
    rng = np.random.default_rng([seed, 6, 1])
    samples = rng.normal(values["mean"], values["sd"], (count, len(values["mean"])))
    if not np.isfinite(samples).all():
        raise ValueError("The terminal sample is outside numerical precision.")
    return samples


def normal_grid(mean, sd):
    z = np.linspace(-4, 4, 321)
    return mean + sd*z, np.exp(-z**2 / 2) / (sd * np.sqrt(2*np.pi))


def kernel_density(samples, bandwidth=1.):
    """Gaussian KDE over the sample range extended by five kernel widths."""
    if len(samples) < 20 or np.ptp(samples) == 0:
        return None
    try:
        kernel = gaussian_kde(samples, bw_method=bandwidth * len(samples)**(-.2))
    except np.linalg.LinAlgError:
        return None
    pad = 5 * math.sqrt(kernel.covariance[0, 0])
    grid = np.linspace(min(samples) - pad, max(samples) + pad, 513)
    y = kernel(grid)
    area = trapezoid(y, grid)
    if not np.isfinite(area) or area <= 0:
        return None
    return grid, y / area


def _one_step_law(fit, mean, sd, current):
    nu = fit["params"].get("nu")
    law = norm(mean, sd) if nu is None else t(nu, loc=mean, scale=sd * math.sqrt((nu-2)/nu))
    # Nonuniform spacing resolves the peak even for very heavy tails.
    width = np.arcsinh((law.isf(.0001) - mean) / sd)
    grid = mean + sd*np.sinh(np.linspace(-width, width, 513))
    return law.sf(current), law.cdf(current), (grid, law.pdf(grid))


def forecast(series, fit, steps, simulations=10_000, seed=42):
    """One set of terminal draws, with exact conditional laws or moments where available."""
    n = np.asarray(steps)
    x = np.asarray(series, dtype=float)[-1]
    if n.ndim != 1 or not n.size or not np.isfinite(n).all() or np.any(n < 1) or np.any(n != n.astype(int)):
        raise ValueError("Discrete forecasts require positive whole steps.")
    if simulations < 2:
        raise ValueError("At least two paths are required.")
    n = n.astype(int)
    samples = np.concatenate([paths[:, n] for paths in path_batches(series, fit, max(n), simulations, seed)])
    sd = samples.std(axis=0, ddof=1)
    se = sd / np.sqrt(simulations)
    if fit["mean"] == "linear":
        levels, variance = forecast_moments(series, fit, max(n))
        mean, sd = levels[n-1], np.sqrt(variance[n-1])
    else:
        mean = samples.mean(axis=0)
        if 1 in n:
            change, h = _step(fit, *_last_state(series, fit))
            mean[n == 1], sd[n == 1] = x + change, np.sqrt(h)
    if not np.isfinite([mean, sd, se]).all():
        raise ValueError("Forecast moments are outside numerical precision. No paths were discarded.")
    increase, decrease = (samples > x).mean(axis=0), (samples < x).mean(axis=0)
    curves = []
    for i, j in enumerate(n):
        if j == 1:
            increase[i], decrease[i], curve = _one_step_law(fit, mean[i], sd[i], x)
        else:
            curve = kernel_density(samples[:, i])
        curves.append(curve)
    try:
        stationary = stationary_sample(fit, seed)
    except (ValueError, ArithmeticError):
        stationary = dict(mean=None, samples=None, window=None,
                          reason="The stationary simulation exceeded numerical precision.")
    if stationary["samples"] is not None:
        stationary["curve"] = kernel_density(stationary.pop("samples"))
    values = dict(mean=mean, change=mean-x, sd=sd, increase=increase, decrease=decrease)
    return dict(values=values, samples=samples, curves=curves, stationary=stationary,
                se=se, count=simulations, seed=seed)


def trade_ratios(values, steps, periods, direction, carry=None, cost=None):
    """Signed unit-spread ratios. Adjustments accrue for the full holding period."""
    years = np.asarray(steps, dtype=float) / periods
    gain = values["change"] * (np.nan if direction is None else direction)
    sd = values["sd"]

    def ratio(pnl):
        return np.divide(pnl, sd, out=np.full_like(years, np.nan), where=sd > 0)

    raw = ratio(gain)
    ratios = dict(sharpe=raw, annualized_sharpe=raw / np.sqrt(years))
    if carry is not None or cost is not None:
        adjusted = ratio(gain + (carry or 0.) * years - 2 * (cost or 0.))
        ratios.update(adjusted=adjusted, adjusted_annual=adjusted / np.sqrt(years))
    return ratios


def annualize(values, periods):
    """Use the same reporting scale for estimates, refits and precision summaries."""
    result = dict(mu=values["mu"], k=periods * values["k"], sigma=np.sqrt(periods) * values["sigma"],
                  half_life=values["half_life"])
    if periods != 1:
        result["half_life_years"] = values["half_life"] / periods
    return result


def coefficients(annual, x):
    """Instantaneous drift and diffusion in model years."""
    x = np.asarray(x, dtype=float)
    return annual["k"] * (annual["mu"] - x), np.full_like(x, annual["sigma"])


def _ou_refits(levels, fit, simulations, seed, progress):
    """Simulate exact OU histories and keep valid refits in PARAMETERS order."""
    rng = np.random.default_rng(seed)
    mu, b, sd = fit["mu"], fit["b"], np.sqrt(fit["v"])
    batch = max(1, 2_000_000 // len(levels))
    estimates = []
    for start in range(0, simulations, batch):
        size = min(batch, simulations - start)
        # Contiguous histories keep the reductions identical to a single fit.
        paths = np.empty((len(levels), size), order="F")
        paths[0] = levels[0]
        paths[1:] = mu * (1 - b) + sd * rng.standard_normal((size, len(levels) - 1)).T
        for previous, current in zip(paths, paths[1:]):
            current += b * previous
        params, valid = _estimate(paths.T)
        estimates.append(np.column_stack([params[key][valid] for key in PARAMETERS]))
        if progress:
            progress((start + size) / simulations)
    return np.concatenate(estimates)


def precision(series, fit, simulations=None, seed=42, *, initial=None, progress=None):
    """Parametric bootstrap conditional on the first observation and the fitted family."""
    levels = np.asarray(series, dtype=float)
    if "params" in fit and is_ou(fit):
        p = fit["params"]
        fit = dict(mu=p["m"], b=p["r0"], v=p["omega"])
    discrete = "params" in fit
    if simulations is None:
        simulations = 500 if discrete else 10_000
    if simulations < 1:
        raise ValueError("Choose a positive number of refits.")
    status = dict.fromkeys(("Fitted", "Boundary", "Gaussian limit", "Unidentified", "Failed"), 0)
    if discrete:
        if initial is None:
            initial = fit_ou(levels)["v"]
        keys = _keys(fit["mean"], fit["variance"], fit["student"])
        if fit["mean"] == "linear":
            keys += ("half_life",)
        paths = path_batches(levels, fit, len(levels) - 1, simulations, seed, stream=3, initial=initial)
        rows = []
        histories = (path for batch in paths for path in batch)
        stride = math.ceil(simulations / 100)
        for i, path in enumerate(histories, 1):
            try:
                estimate = refit(path, fit)
            except _Unidentified:
                status["Unidentified"] += 1
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                status["Failed"] += 1
            else:
                status[estimate["status"]] += 1
                rows.append([estimate["params"].get(key, estimate.get(key)) for key in keys])
            if progress and (i % stride == 0 or i == simulations):
                progress(i / simulations)
        refits = np.asarray(rows, dtype=float).reshape(-1, len(keys))
    else:
        keys = PARAMETERS
        refits = _ou_refits(levels, fit, simulations, seed, progress)
        status.update(Fitted=len(refits), Failed=simulations - len(refits))

    counts = np.isfinite(refits).sum(axis=0)
    summary = None
    if len(refits) >= 2:
        summary = np.full((len(keys), 3), np.nan)
        for j in np.flatnonzero(counts >= 2):
            values = refits[:, j]
            values = values[np.isfinite(values)]
            summary[j] = values.std(ddof=1), *np.quantile(values, [.025, .975])
    return dict(refits=refits, attempted=simulations, seed=seed, summary=summary,
                parameters=keys, counts=counts, status=status)


def passage_step(fit, periods):
    """Maximum interval for monitoring crossings, in observation steps."""
    return min(periods / 1008, .05 / fit["k"])


def first_passage_times(fit, current, barriers, horizon, periods, simulations=10_000, seed=42,
                        *, reports=(), max_step=None):
    """Simulate marginal first hits in observation intervals. Infinite times are right-censored."""
    mu, k, v = fit["mu"], fit["k"], fit["v"]
    levels = dict.fromkeys(barriers)
    if not levels or not np.isfinite([current, mu, *levels]).all():
        raise ValueError("Provide finite starting and barrier levels.")
    if not np.isfinite([k, v, horizon, periods]).all() or min(k, v, horizon, periods, simulations) <= 0:
        raise ValueError("OU speed, innovation variance, horizon, frequency and path count must be positive.")

    times = {b: np.full(simulations, 0. if b == current else np.inf) for b in levels}
    sides = [[b for b in levels if b < current], [b for b in levels if b > current]]
    sides = [group for group in sides if group]
    if not sides:
        return times

    rng = np.random.default_rng(seed)
    active = np.arange(simulations)
    y = np.full(simulations, current, dtype=float)
    limit = passage_step(fit, periods)
    if max_step is not None:
        if not np.isfinite(max_step) or max_step <= 0:
            raise ValueError("The simulation step must be finite and positive.")
        limit = min(limit, max_step)

    start = 0.
    for end in sorted({t for t in reports if 0 < t < horizon} | {horizon}):
        count = math.ceil((end - start) / limit)
        dt = (end - start) / count
        pull, sd, _ = _transition(fit, dt)
        scale = sd**2 / (2 * np.exp(-k * dt))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("The transition variance is outside numerical precision.")
        for i in range(1, count + 1):
            t = end if i == count else start + i * dt
            following = y + pull * (mu - y) + sd * rng.standard_normal(y.size)
            if not np.isfinite(following).all():
                raise ValueError("A simulated OU level is nonfinite.")
            waiting = np.zeros(y.size, dtype=bool)
            for group in sides:
                # Log form of the bridge test. Share a uniform across nested barriers.
                threshold = -scale * np.log1p(-rng.random(y.size))
                for b in group:
                    pending = np.isinf(times[b][active])
                    # An endpoint crossing gives a nonpositive product and always counts.
                    with np.errstate(over="ignore"):
                        crossed = (y - b) * (following - b) <= threshold
                    times[b][active[pending & crossed]] = t
                    waiting |= pending & ~crossed
            active, y = active[waiting], following[waiting]
            if not active.size:
                return times
        start = end
    return times


def monitored_passages(series, fit, barriers, steps, simulations=10_000, seed=42):
    """First hits on the same observation grid used for execution. Keep monitoring after hits."""
    x = float(np.asarray(series)[-1])
    times = {b: np.full(simulations, np.inf) for b in barriers}
    if not times or not np.isfinite([x, *times]).all():
        raise ValueError("Provide finite starting and barrier levels.")
    minimum, maximum = np.empty(simulations), np.empty(simulations)
    start = 0
    for paths in path_batches(series, fit, steps, simulations, seed):
        rows = slice(start, start + len(paths))
        minimum[rows], maximum[rows] = paths.min(axis=1), paths.max(axis=1)
        for b, t in times.items():
            hits = paths >= b if b >= x else paths <= b
            t[rows] = np.where(hits.any(axis=1), hits.argmax(axis=1), np.inf)
        start += len(paths)
    if start != simulations:
        raise ValueError("Incomplete simulation batch.")
    return dict(times=times, minimum=minimum, maximum=maximum)


def exit_order(target_times, stop_times, reports):
    """Probabilities of target first, stop first and neither at each observation horizon."""
    target, stop = np.asarray(target_times), np.asarray(stop_times)
    if np.any((target == stop) & np.isfinite(target)):
        raise ValueError("Competing levels must be on opposite sides of entry.")
    first = np.minimum(target, stop)
    return np.array([[((first <= h) & (target < stop)).mean(), ((first <= h) & (stop < target)).mean(),
                      (first > h).mean()] for h in reports])


def inverse_stop(paths, entry, probability, upper):
    """Propose an adverse stop from extrema and count ties in the achieved rate."""
    if not 0 < probability < 1:
        raise ValueError("The desired probability must be strictly between zero and one.")
    extrema = paths["maximum" if upper else "minimum"]
    level = np.quantile(extrema, 1 - probability if upper else probability)
    if level == entry:
        return None, (extrema != entry).mean()
    return level, (extrema >= level if upper else extrema <= level).mean()


def passage_interval(times, start, end):
    """Empirical probability of the first hit in (start, end], including censored paths."""
    times = np.asarray(times)
    return ((times > start) & (times <= end)).mean()


def _passage_density(hits, horizon, fraction):
    """Reflect the Gaussian KDE at the boundaries and retain only the observed probability mass."""
    if len(hits) < 20 or np.unique(hits).size < 3:
        return None, None
    try:
        kernel = gaussian_kde(hits)
    except np.linalg.LinAlgError:
        return None, None
    # Resolve the observed support even when it occupies a small part of the horizon.
    margin = 8 * math.sqrt(kernel.covariance[0, 0])
    interior = np.linspace(max(0., hits[0] - margin), min(horizon, hits[-1] + margin), 513)
    grid = np.unique(np.r_[0., interior, horizon])
    density = kernel(grid) + kernel(-grid) + kernel(2 * horizon - grid)
    area = trapezoid(density, grid)
    if not np.isfinite(area) or area <= 0:
        return None, None
    density *= fraction / area
    peak = density.argmax()
    mode = grid[peak] if 0 < peak < len(grid) - 1 else None
    return (grid, density), mode


def passage_statistics(times, horizon, reports, *, discrete=False):
    """Use all paths for the empirical CDF, inverse CDF and mean capped at the horizon."""
    times = np.asarray(times, dtype=float)
    if not times.size or np.isnan(times).any() or np.any(times < 0):
        raise ValueError("Invalid first passage times.")
    hits = np.sort(times[np.isfinite(times)])
    fraction = len(hits) / len(times)
    grid = np.unique(np.r_[0., hits, horizon])
    cdf = np.searchsorted(hits, grid, side="right") / len(times)
    reports = np.asarray(reports, dtype=float)
    probabilities = np.searchsorted(hits, reports, side="right") / len(times)
    probabilities[reports > horizon] = np.nan
    quantiles = np.quantile(times, [.15, .50, .85], method="inverted_cdf")
    mass = density = mode = None
    if discrete:
        dates, counts = np.unique(hits, return_counts=True)
        mass = dates, counts / len(times)
        if counts.size and np.count_nonzero(counts == counts.max()) == 1:
            mode = dates[counts.argmax()]
    else:
        density, mode = _passage_density(hits, horizon, fraction)
    capped = np.minimum(times, horizon)
    sd = capped.std(ddof=1) if len(times) > 1 else None
    se = sd / np.sqrt(len(times)) if sd is not None else None
    if fraction < 1:
        mode = sd = None
    elif hits[-1] == 0:
        mode = 0.
    return dict(times=times, cdf=(grid, cdf), probabilities=probabilities, fraction=fraction,
                mean=capped.mean(), se=se, sd=sd, quantiles=quantiles, density=density, mass=mass, mode=mode)


def _spline_scores(paths):
    """Refit the OLS null and compute one heteroskedasticity-robust score per path."""
    x = paths[:, :-1]
    center, sd = x.mean(axis=1), x.std(axis=1)
    z = (x - center[:, None]) / sd[:, None]
    # The intercept and z are orthogonal. Project changes and both hinges together.
    columns = np.stack((np.diff(paths), np.maximum(0, -.75 - z), np.maximum(0, z - .75)), axis=1)
    means = columns.mean(axis=2)
    columns -= means[:, :, None]
    slopes = (columns * z[:, None]).mean(axis=2)
    columns -= slopes[:, :, None] * z[:, None]
    e = columns[:, 0]
    g = columns[:, 1:] * e[:, None]
    gram = g @ g.transpose(0, 2, 1)
    # Missing tails and redundant hinges give a rank-deficient score matrix.
    gram[~np.isfinite(gram).all(axis=(1, 2))] = 0
    low, high = np.linalg.eigvalsh(gram).T
    eps = np.finfo(float).eps
    valid = low > 2 * eps * np.maximum(high, (e**2).sum(axis=1))
    valid &= np.max(np.abs(e), axis=1) > 8 * eps * sd
    u = g[valid].sum(axis=2, keepdims=True)
    scores = np.full(len(paths), np.nan)
    scores[valid] = (u * np.linalg.solve(gram[valid], u)).sum(axis=(1, 2))
    return scores, e, 1 + slopes[:, 0] / sd


def linearity_test(series):
    """Recursive wild bootstrap for linearity of the one-step conditional mean."""
    levels = np.asarray(series, dtype=float)
    result: dict = dict(statistic=None, pvalue=None, seed=42, valid=0,
                        reason="The spline score is singular or a tail lacks support.")
    if levels.ndim != 1 or len(levels) < 5 or not np.isfinite(levels).all():
        return result

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        levels = levels - levels[0]
        scores, e, rho = _spline_scores(levels[None, :])
        if not np.isfinite(scores[0]):
            return result
        result["statistic"] = float(scores[0])
        rng = np.random.default_rng(result["seed"])
        batch = max(1, 500_000 // len(levels))
        count = valid = 0
        for start in range(0, 999, batch):
            paths = np.tile(levels, (min(batch, 999 - start), 1))
            signs = rng.choice([-1., 1.], size=paths[:, 1:].shape)
            # With x*₀ = x₀, x* - x follows the fitted recursion with shocks (sign - 1)e.
            paths[:, 1:] += lfilter([1.], [1., -rho[0]], (signs - 1) * e)
            draws = _spline_scores(paths)[0]
            draws = draws[np.isfinite(draws)]
            count += np.count_nonzero(draws >= scores[0])
            valid += len(draws)
    result["valid"] = valid
    if valid < 950:
        result["reason"] = "Fewer than 950 bootstrap draws were valid."
    else:
        result.update(pvalue=float(1 + count) / (1 + valid), reason="")
    return result
