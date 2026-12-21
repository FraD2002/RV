import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import ndtr, ndtri
from scipy.stats import binom, jarque_bera, norm, probplot
from statsmodels.api import OLS
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

from data import check_grid


def family(model):
    return "Sinh" if "width" in model else "OU"


def _latent(distance, width):
    return distance if width is None else width*np.arcsinh(distance/width)


def _distance(latent, width):
    return latent if width is None else width*np.sinh(latent/width)


def _check_model(mu, kappa, sigma, width=None):
    if not np.isfinite([mu, kappa, sigma]).all() or min(kappa, sigma) <= 0:
        raise ValueError("A finite equilibrium and positive speed and volatility are required.")
    # Ito's correction weakens restoring drift most near the equilibrium.
    if width is not None and (not np.isfinite(width) or width <= 0 or sigma**2 >= 2*kappa*width**2):
        raise ValueError("Sinh requires positive width and restoring drift on both sides of the mean.")


def _sinh_fit(values):
    """Profile the exact conditional likelihood of S = mu + width*sinh(Z/width)."""
    center, scale = values.mean(), values.std()
    scaled = (values-center)/scale

    def profile(theta):
        offset, log_width = theta
        width = np.exp(log_width)
        z = _latent(scaled-offset, width)
        x, y = z[:-1], z[1:]
        phi = (x @ y)/(x @ x)
        mse = np.mean((y-phi*x)**2)
        # |dZ/dS| at each observed endpoint, excluding the initial condition.
        jacobian = np.log1p(((scaled[1:]-offset)/width)**2)
        return .5*(np.log(mse) + jacobian.mean()), phi, mse

    optimum = minimize(lambda theta: profile(theta)[0], [0., 0.], method="BFGS")
    if not optimum.success:
        raise ValueError(f"Sinh likelihood failed. {optimum.message}")
    offset, log_width = optimum.x
    _, phi, mse = profile(optimum.x)
    return center + scale*offset, scale*np.exp(log_width), phi, scale**2*mse


def fit(s, candidate="OU"):
    """Exact conditional MLE. The latent deviation has a zero-mean OU transition."""
    if isinstance(s, pd.Series):
        check_grid(s)
    values = np.asarray(s, float)
    x, y = values[:-1], values[1:]
    if len(x) < 3 or not np.isfinite(values).all() or np.ptp(x) == 0:
        raise ValueError("Insufficient variation for estimation.")
    if candidate == "OU":
        dx = x - x.mean()
        phi = dx @ (y-y.mean()) / (dx @ dx)
        mse = np.mean((y-y.mean()-phi*dx)**2)
    elif candidate == "Sinh":
        mu, width, phi, mse = _sinh_fit(values)
    else:
        raise ValueError(f"Unknown candidate {candidate}.")
    if not 0 < phi < 1:
        raise ValueError("Transition coefficient outside (0, 1).")
    kappa = -np.log(phi)
    sigma = np.sqrt(mse * 2*kappa / (1-phi**2))
    if sigma <= np.finfo(float).eps * np.max(abs(values)) or np.log(2)/kappa > len(x):
        raise ValueError("Zero volatility or decay time longer than the sample.")
    if candidate == "OU":
        mu = x.mean() + (y.mean()-x.mean())/(1-phi)
    model = dict(mu=mu, kappa=kappa, sigma=sigma)
    if candidate == "Sinh":
        model["width"] = width
    _check_model(**model)
    return model


def transition(start, horizon, mu, kappa, sigma, width=None):
    """Conditional Gaussian location and scale before mapping to the spread."""
    _check_model(mu, kappa, sigma, width)
    h = np.asarray(horizon)
    if np.any(h < 0):
        raise ValueError("Negative horizon.")
    location = _latent(start-mu, width)*np.exp(-kappa*h)
    sd = sigma*np.sqrt(-np.expm1(-2*kappa*h)/(2*kappa))
    return location, sd


def moments(start, horizon, mu, kappa, sigma, width=None):
    loc, sd = transition(start, horizon, mu, kappa, sigma, width)
    if width is None:
        return mu + loc, sd**2
    v = (sd/width)**2
    mean = mu + np.exp(.5*v)*_distance(loc, width)
    var = .5*width**2*np.expm1(v)*(np.exp(v)*np.cosh(2*loc/width)+1)
    return mean, var


def describe(model, current):
    mu = model["mu"]
    sd = np.sqrt(moments(mu, np.inf, **model)[1])
    half = np.log(2)/model["kappa"]
    if "width" in model:
        # Half of the conditional mean displacement at this starting level.
        distance = abs(current-mu)
        if distance == 0:
            half = np.nan
        else:
            def remaining(h):
                return abs(moments(current, h, **model)[0]-mu) - .5*distance
            half = brentq(remaining, 0., 2*half)
    return dict(**model, half_life=half, stationary_sd=sd, z=(current-mu)/sd)


def simulate(model, start, steps, count, seed, dt=1.):
    if dt <= 0:
        raise ValueError("The time step must be positive.")
    rng = np.random.default_rng(seed)
    paths = np.empty((count, steps+1))
    paths[:, 0] = start
    for i in range(steps):
        loc, sd = transition(paths[:, i], dt, **model)
        paths[:, i+1] = model["mu"] + _distance(loc + sd*rng.standard_normal(count), model.get("width"))
    return paths


def quantile(model, start, horizon, probability):
    loc, sd = transition(start, horizon, **model)
    return model["mu"] + _distance(loc + sd*ndtri(probability), model.get("width"))


def standardize(model, start, horizon, observed):
    loc, sd = transition(start, horizon, **model)
    return (_latent(observed-model["mu"], model.get("width")) - loc)/sd


def partial_mean(loc, sd, width, z):
    """E[(S-mu) 1{innovation <= z}] from the truncated Gaussian exponential moment."""
    if width is None:
        return loc*ndtr(z) - sd*norm.pdf(z)
    m, s = loc/width, sd/width
    return .5*width*np.exp(.5*s**2)*(np.exp(m)*ndtr(z-s) - np.exp(-m)*ndtr(z+s))


def crps(model, start, actual):
    """Exact E|S-y| - E|S-S'|/2 for independent draws from the one-step law."""
    width = model.get("width")
    loc, sd = transition(start, 1, **model)
    z = standardize(model, start, 1, actual)
    error = moments(start, 1, **model)[0] - actual
    absolute = error + 2*((actual-model["mu"])*ndtr(z) - partial_mean(loc, sd, width, z))
    if width is None:
        dispersion = sd/np.sqrt(np.pi)
    else:
        s = sd/width
        dispersion = width*np.exp(.5*s**2)*np.cosh(loc/width)*(2*ndtr(s/np.sqrt(2))-1)
    return absolute - dispersion


def buckets(s, bins=12, model=None):
    check_grid(s)
    frame = pd.DataFrame({"start": s, "change": s.shift(-1)-s}).dropna()
    if model is not None:
        mean, var = moments(frame.start.to_numpy(), 1, **model)
        frame["change"] = mean-frame.start
        frame["variance"] = var
    groups = frame.groupby(pd.cut(frame.start, bins, include_lowest=True), observed=True)
    if model is not None:
        # Wide buckets mix different conditional means and variances.
        fitted = pd.DataFrame({"drift": groups.change.mean(),
                               "diffusion": np.sqrt(groups.variance.mean()+groups.change.var(ddof=0))})
        fitted.index = groups.start.mean()
        return fitted
    stats = groups.change.agg(["size", "mean", "std", "sem"])
    stats.index = groups.start.mean()
    stats["diffusion_se"] = stats["std"] / np.sqrt(2 * (stats["size"] - 1))
    return stats.rename(columns={"mean": "drift", "std": "diffusion", "sem": "drift_se"})


def _dispersion_score(b, center):
    # Approximate SE of log(sample SD) is 1/sqrt(2*(n-1)).
    x = (b.index.to_numpy()-center)**2
    w = 2*(b["size"].to_numpy()-1)
    x -= np.average(x, weights=w)
    return (w*x @ np.log(b.diffusion))/np.sqrt(w @ x**2)


def diagnose(s):
    """Use only the fit sample. Pool extreme tails into open-ended buckets."""
    mid = len(s)//2
    parts = {"fit": s, "first half": s.iloc[:mid], "second half": s.iloc[mid:]}
    edges = np.r_[-np.inf, np.linspace(*s.quantile([.025, .975]), 11), np.inf]
    tables = {name: buckets(part, edges) for name, part in parts.items()}
    center = s.mean()
    scores = {}
    for name, table in tables.items():
        dense = table[table["size"] >= 30]
        if (len(dense) < 4 or not dense.index.min() < center < dense.index.max()
                or (dense.diffusion <= 0).any()):
            return dict(buckets=tables, candidates=[], dispersion=pd.Series(scores, dtype=float),
                        evidence=f"Too few informative buckets around the mean in {name}.")
        scores[name] = _dispersion_score(dense, center)
    b = tables["fit"]
    b = b[b["size"] >= 30]
    x = b.index.to_numpy()-center
    slope, offset = np.polyfit(x, b.drift, 1, w=np.sqrt(b["size"]))
    restoring = slope < 0 and abs(offset/slope) < .5*s.std()
    linear = ((b.drift - slope*x - offset).abs() <= 3.5*b.drift_se).all()
    flat = ((b.diffusion - s.diff().std()).abs() <= 3.5*b.diffusion_se).all()
    rising = scores["fit"] >= 2 and min(scores.values()) > 0
    candidates = []
    if restoring and linear and flat and abs(scores["fit"]) <= 3.5:
        candidates.append("OU")
    if restoring and rising:
        candidates.append("Sinh")
    if not restoring:
        reason = "Drift lacks a stable restoring direction. Recheck spread equilibrium."
    elif not candidates:
        reason = "Unsupported drift curvature." if not linear else "Unsupported diffusion pattern."
    else:
        reason = "Supported by fit-period buckets: " + ", ".join(candidates) + "."
    return dict(buckets=tables, edges=edges, candidates=candidates, evidence=reason,
                dispersion=pd.Series(scores, name="dispersion slope / SE"))


def _check_fit(s, candidate, diagnostics):
    model = fit(s, candidate)
    table = diagnostics["buckets"]["fit"]
    mid = len(s)//2
    params = pd.DataFrame([describe(p, s.iloc[-1]) for p in
                           (model, fit(s.iloc[:mid], candidate), fit(s.iloc[mid:], candidate))],
                          index=["fit", "first half", "second half"])
    fitted = buckets(s, diagnostics["edges"], model)
    issues = []
    for metric in ("drift", "diffusion"):
        mismatch = (table[metric]-fitted[metric]).abs() > 3.5*table[metric+"_se"]
        if (mismatch & (table["size"] >= 30)).any():
            issues.append(f"Revisit {metric}. One-step moments miss dense buckets.")
    halves = params.iloc[1:]
    if halves.mu.max()-halves.mu.min() > .75*params.stationary_sd.iloc[0]:
        issues.append("Equilibrium shifted. Return to spread validation.")
    for key, limit in [("kappa", 3), ("sigma", 1.5), ("width", 3)]:
        if key in halves and halves[key].max() > limit*halves[key].min():
            issues.append(f"Unstable {key} across fit halves.")
    if len(s) < 10*params.half_life.iloc[0]:
        issues.append("Fewer than ten half-lives in the fit window.")
    return model, params, fitted, issues


def _innovation_tests(shocks, level, lags=10):
    lb = acorr_ljungbox(shocks, lags=[lags]).iloc[0]
    arch = het_arch(shocks, nlags=lags, result_object=False)
    jb = jarque_bera(shocks)
    tests = pd.DataFrame([
        ["Ljung-Box", "no autocorrelation", lb.lb_stat, lb.lb_pvalue],
        ["ARCH-LM", "no ARCH effects", arch[0], arch[1]],
        ["Jarque-Bera", "Gaussian skewness and kurtosis", jb.statistic, jb.pvalue],
    ], columns=["test", "H0", "statistic", "p_value"]).set_index("test")
    tests["lags"] = [lags, lags, None]
    tests["n"] = len(shocks)
    tests["reject"] = tests.p_value < level
    return tests


def validate(train, holdout, model, level=.05):
    """Score each observation using only the preceding close and frozen parameters."""
    actual = holdout.to_numpy()
    previous = np.r_[train.iloc[-1], actual[:-1]]
    forecast, _ = moments(previous, 1, **model)
    shocks = standardize(model, previous, 1, actual)
    scores = pd.Series(crps(model, previous, actual), index=holdout.index, name="CRPS")
    covered = np.count_nonzero(abs(shocks) <= ndtri(.975))
    metrics = dict(CRPS=scores.mean(), RMSE=np.sqrt(np.mean((actual-forecast)**2)),
                   walk_RMSE=np.sqrt(np.mean((actual-previous)**2)), coverage=covered/len(actual))
    tests = _innovation_tests(shocks, level)
    issues = []
    if not np.isfinite(scores).all() or not np.isfinite(tests.p_value).all():
        issues.append("Non-finite score or innovation test.")
    for name in tests.index[tests.reject]:
        issues.append(f"{name} rejects H0. Revisit " + {
            "Ljung-Box": "drift.", "ARCH-LM": "diffusion.", "Jarque-Bera": "the transition law."
        }[name])
    low, high = binom.interval(.99, len(actual), .95)
    if not low <= covered <= high:
        issues.append("Coverage outside the 99% binomial interval. Revisit dispersion.")
    if metrics["RMSE"] > 1.05*metrics["walk_RMSE"]:
        issues.append("RMSE exceeds the random walk benchmark by more than 5%.")
    if abs(shocks.mean()) * np.sqrt(len(shocks)) > 3.5:
        issues.append("Persistent forecast bias. Recheck spread equilibrium.")
    return dict(metrics=metrics, scores=scores, tests=tests, shocks=shocks, issues=issues)


def choose(scores):
    """Compare eligible candidates using paired daily CRPS and a HAC standard error."""
    if len(scores) == 1:
        return next(iter(scores)), "Only one candidate passed the comparison checks."
    delta = (scores["OU"] - scores["Sinh"]).to_numpy()
    se = OLS(delta, np.ones(len(delta))).fit(
        cov_type="HAC", cov_kwds={"maxlags": int(len(delta)**(1/3))}).bse[0]
    gap = delta.mean()
    detail = f"Mean OU minus Sinh CRPS {gap:.4g} bp, paired HAC SE {se:.4g} bp."
    if abs(gap) <= se:
        return "OU", detail + " Within one SE, prefer three parameters over four."
    return ("Sinh" if gap > 0 else "OU"), detail + " Lower mean CRPS wins."


def _join(earlier, later, sessions):
    check_grid(later)
    for key in ("legs", "beta", "unit", "clock"):
        if earlier.attrs.get(key) != later.attrs.get(key):
            raise ValueError(f"Spread {key} must stay fixed across windows.")
    combined = pd.concat([earlier, later])
    combined.attrs = {k: v for k, v in earlier.attrs.items() if k != "sessions"}
    if sessions is not None:
        combined.attrs["sessions"] = tuple(t for t in sessions if combined.index[0] <= t <= combined.index[-1])
    check_grid(combined)
    return combined


def assess(result, comparison, validation=None, level=.05, sessions=None):
    """Screen on fit dates, rank on comparison dates, then validate one refit."""
    if result["decision"] != "Proceed":
        return dict(decision=result["decision"], reason=result["reason"])
    s = result["spread"]
    output = dict(decision="Review", details={})
    try:
        if len(s) < 120 or comparison is None or len(comparison) < 40:
            raise ValueError("Insufficient fit or comparison observations.")
        check_grid(s)
        estimation = _join(s, comparison, sessions)
        output.update(diagnose(s))
        if not output["candidates"]:
            return dict(output, reason=output["evidence"])
        rows, eligible = {}, {}
        for candidate in output["candidates"]:
            row = dict(CRPS=np.nan, RMSE=np.nan, walk_RMSE=np.nan, coverage=np.nan, decision="Review")
            rows[candidate] = row
            try:
                model, params, fitted, issues = _check_fit(s, candidate, output)
                evaluation = validate(s, comparison, model, level)
                output["details"][candidate] = dict(evaluation, parameters=params, fitted=fitted)
                issues.extend(evaluation["issues"])
                row.update(evaluation["metrics"], reason=" ".join(issues))
                if not issues:
                    eligible[candidate] = evaluation["scores"]
                    row.update(decision="Pass", reason="Passed comparison checks.")
            except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
                row["reason"] = f"Fit or scoring failed. {exc}"
        output["comparison"] = pd.DataFrame.from_dict(rows, orient="index")
        if not eligible:
            failures = " ".join(f"{name}: {row['reason']}" for name, row in rows.items())
            return dict(output, reason="All candidates failed. " + failures)
        winner, explanation = choose(eligible)
        output.update(selected=winner, selection_reason=explanation, estimation=estimation)
        if validation is None or len(validation) < 40:
            return dict(output, reason="Fresh independent validation data are required.")
        try:
            model = fit(estimation, winner)
        except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
            return dict(output, reason=f"{winner} refit failed. {exc}")
        _join(estimation, validation, sessions)
        current = validation.iloc[-1]
        params = describe(model, current)
        evaluation = validate(estimation, validation, model, level)
        output.update(current=current, as_of=validation.index[-1], parameters=pd.Series(params),
                      scores=pd.Series(evaluation["metrics"]), tests=evaluation["tests"],
                      shocks=evaluation["shocks"])
        if evaluation["issues"]:
            return dict(output, reason="Independent validation failed. " + " ".join(evaluation["issues"])
                        + " Any revision needs a fresh validation window.")
        return dict(output, decision="Proceed", model=model,
                    reason=f"{winner} passed independent validation after refitting on all estimation dates.")
    except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
        return dict(output, reason=str(exc))


def plot_diagnostics(output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), layout="constrained")
    for ax, metric, title in zip(axes, ["drift", "diffusion"], ["Mean", "Standard deviation"]):
        for name, b in output["buckets"].items():
            ax.errorbar(b.index, b[metric], yerr=b[metric+"_se"], fmt=".", label=name)
        for name, detail in output["details"].items():
            fitted = detail["fitted"]
            ax.plot(fitted.index, fitted[metric], label=f"One-session {name}")
        ax.set(xlabel="Starting level (bp)", ylabel=title + " of changes (bp)")
        ax.legend(fontsize=8)
    return fig


def plot_innovations(shocks):
    fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
    probplot(shocks, plot=ax)
    ax.set(title="Innovation Q–Q plot", xlabel="Normal quantiles", ylabel="Standardized innovations")
    return fig


def bootstrap(s, model, count=300, seed=42, current=None):
    check_grid(s)
    if current is None:
        current = s.iloc[-1]
    estimates = []
    for path in simulate(model, s.iloc[0], len(s)-1, count, seed):
        try:
            estimates.append(describe(fit(path, family(model)), current))
        except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError):
            continue
    if not estimates:
        raise ValueError("No admissible bootstrap fits.")
    samples = pd.DataFrame(estimates).drop(columns="z")
    base = pd.Series(describe(model, current))[samples.columns]
    return pd.DataFrame({"fit": base, "bias": samples.mean()-base, "se": samples.std(),
                         "p025": samples.quantile(.025), "p975": samples.quantile(.975)}), count-len(samples)


def forecasts(model, start, horizons):
    h = np.asarray(horizons)
    mean, var = moments(start, h, **model)
    mu = model["mu"]
    distance = abs(start-mu)
    return pd.DataFrame({"mean": mean, "variance": var, "p025": quantile(model, start, h, .025),
                         "p975": quantile(model, start, h, .975),
                         "p_closer": ndtr(standardize(model, start, h, mu+distance))
                                     - ndtr(standardize(model, start, h, mu-distance))},
                        index=horizons)


def passage(paths, mu, target, stop):
    start = paths[0, 0]
    if not np.all(paths[:, 0] == start):
        raise ValueError("All paths must start at the same level.")
    sign = np.sign(mu-start)
    if not (sign*(start-stop) > 0 and 0 < sign*(target-start) <= abs(mu-start)):
        raise ValueError("Check the order of the stop, starting level, target and mean.")
    move = sign*(paths[:, 1:]-start)
    hits = {}
    for name, mask in {"mean": move >= abs(mu-start), "target": move >= sign*(target-start),
                       "stop": move <= sign*(stop-start)}.items():
        hits[name] = np.where(mask.any(axis=1), mask.argmax(axis=1)+1, np.inf)
    times = pd.DataFrame(hits)
    for goal in ["target", "mean"]:
        times[goal+"_first"] = np.select(
            [times[goal] < times.stop, times.stop < times[goal]], [goal, "stop"], default="neither")
    return times


def forecast_comparison(model, paths, horizons):
    start = paths[0, 0]
    analytical = forecasts(model, start, horizons)
    values = paths[:, horizons]
    closer = abs(values - model["mu"]) < abs(start - model["mu"])
    mc = pd.DataFrame(dict(mean=values.mean(axis=0), variance=values.var(axis=0),
                           p025=np.quantile(values, .025, axis=0),
                           p975=np.quantile(values, .975, axis=0),
                           p_closer=closer.mean(axis=0)), index=horizons)
    return pd.concat({family(model): analytical, "MC": mc}, axis=1)


def plot_densities(model, start, horizons):
    mu = model["mu"]
    sd = describe(model, start)["stationary_sd"]
    grid = np.linspace(min(mu-4*sd, start-2*sd), max(mu+4*sd, start+2*sd), 400)
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    width = model.get("width")
    jacobian = 1 if width is None else 1/np.hypot(1, (grid-mu)/width)
    for h in [*horizons, np.inf]:
        loc, scale = transition(start, h, **model)
        density = norm.pdf(_latent(grid-mu, width), loc, scale)*jacobian
        if np.isinf(h):
            ax.plot(grid, density, "k--", label="Stationary")
        else:
            ax.plot(grid, density, label=f"h = {h}")
    ax.axvline(start, color="grey", label="Today")
    ax.set(xlabel="Spread (bp)", ylabel="Density")
    ax.legend()
    return fig


def passage_summary(hits, horizons):
    rows = []
    for h in horizons:
        row = dict(h=h)
        for name in ("target", "stop", "mean"):
            reached = hits[name] <= h
            row["p_"+name] = reached.mean()
            row["time_given_"+name] = hits.loc[reached, name].mean()
        for goal in ("target", "mean"):
            first = (hits[goal] <= h) & (hits[goal] < hits.stop)
            stopped = (hits.stop <= h) & (hits.stop < hits[goal])
            row[goal+"_first"] = first.mean()
            row["stop_before_"+goal] = stopped.mean()
            row["neither_"+goal] = (~(first | stopped)).mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("h")


def plot_passage(hits, steps):
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    for name in ["target", "mean", "stop"]:
        frequencies = hits[name].value_counts().reindex(range(1, steps+1), fill_value=0)
        ax.step(frequencies.index, frequencies / len(hits), where="mid", label=name)
    ax.set(xlabel="First passage session", ylabel="Fraction of all paths")
    ax.legend()
    return fig
