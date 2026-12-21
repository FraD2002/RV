import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binom, jarque_bera, norm, probplot
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

from data import check_grid


def fit(s):
    """MLE condizionale esatta, un passo per seduta."""
    if isinstance(s, pd.Series):
        check_grid(s)
    values = np.asarray(s, float)
    x, y = values[:-1], values[1:]
    if len(x) < 3 or not np.isfinite(values).all() or np.ptp(x) == 0:
        raise ValueError("Variabilità insufficiente per la stima OU.")
    dx = x - x.mean()
    phi = dx @ (y - y.mean()) / (dx @ dx)
    if not 0 < phi < 1:
        raise ValueError("Coefficiente fuori dall’intervallo (0, 1).")
    kappa = -np.log(phi)
    mu = x.mean() + (y.mean() - x.mean()) / (1 - phi)
    residual = y - y.mean() - phi * dx
    sigma = np.sqrt(np.mean(residual**2) * 2*kappa / (1-phi**2))
    if sigma <= np.finfo(float).eps * np.max(abs(values)) or np.log(2)/kappa > len(x):
        raise ValueError("Volatilità nulla o emivita superiore al campione.")
    return dict(mu=mu, kappa=kappa, sigma=sigma)


def describe(model, current):
    sd = model["sigma"] / np.sqrt(2 * model["kappa"])
    return dict(**model, half_life=np.log(2)/model["kappa"], stationary_sd=sd,
                z=(current-model["mu"])/sd)


def moments(start, horizon, mu, kappa, sigma):
    if kappa <= 0 or sigma <= 0 or np.any(np.asarray(horizon) < 0):
        raise ValueError("Parametri o orizzonte non validi.")
    decay = np.exp(-kappa * horizon)
    return mu + (start-mu)*decay, sigma**2 * -np.expm1(-2*kappa*horizon)/(2*kappa)


def simulate(model, start, steps, count, seed, dt=1.):
    if dt <= 0:
        raise ValueError("Passo temporale non positivo.")
    rng = np.random.default_rng(seed)
    paths = np.empty((count, steps+1))
    paths[:, 0] = start
    for i in range(steps):
        mean, var = moments(paths[:, i], dt, **model)
        paths[:, i+1] = mean + np.sqrt(var)*rng.standard_normal(count)
    return paths


def buckets(s, bins=12):
    check_grid(s)
    frame = pd.DataFrame({"start": s, "change": s.shift(-1)-s}).dropna()
    groups = frame.groupby(pd.cut(frame.start, bins, include_lowest=True), observed=True)
    stats = groups.change.agg(["size", "mean", "std", "sem"])
    stats.index = groups.start.mean()
    stats["diffusion_se"] = stats["std"] / np.sqrt(2 * (stats["size"] - 1))
    return stats.rename(columns={"mean": "drift", "std": "diffusion", "sem": "drift_se"})


def validate(train, validation, model, lags=10):
    levels = train.to_numpy()
    mean, var = moments(levels[:-1], 1, **model)
    shocks = (levels[1:]-mean)/np.sqrt(var)
    actual = validation.to_numpy()
    previous = np.r_[levels[-1], actual[:-1]]
    forecast, var = moments(previous, 1, **model)
    errors = actual-forecast
    lb = acorr_ljungbox(shocks, lags=[lags]).iloc[0]
    arch = het_arch(shocks, nlags=lags, ddof=2, result_object=False)
    jb = jarque_bera(shocks)
    tests = pd.DataFrame([
        ["Ljung-Box", "assenza di autocorrelazione", lb.lb_stat, lb.lb_pvalue],
        ["ARCH-LM", "assenza di effetti ARCH", arch[0], arch[1]],
        ["Jarque-Bera", "asimmetria e curtosi gaussiane", jb.statistic, jb.pvalue],
    ], columns=["test", "H0", "statistic", "p_value"]).set_index("test")
    tests["lags"] = [lags, lags, None]
    tests["n"] = len(shocks)
    scores = pd.Series({
        "RMSE OU (bp)": np.sqrt(np.mean(errors**2)),
        "RMSE random walk (bp)": np.sqrt(np.mean((actual-previous)**2)),
        "copertura 95%": np.mean(abs(errors) <= norm.ppf(.975)*np.sqrt(var)),
    })
    return shocks, tests, scores


def _shape_issues(b, model):
    dense = b[b["size"] >= 30]
    mu = model["mu"]
    if len(dense) < 4 or not dense.index.min() < mu < dense.index.max():
        return ["Poche classi informative ai due lati della media."]
    # La retta sulle classi serve solo a controllare forma e punto di equilibrio.
    slope, offset = np.polyfit(dense.index - mu, dense.drift, 1, w=np.sqrt(dense["size"]))
    reasons = []
    if slope >= 0 or abs(offset/slope) > .5*describe(model, mu)["stationary_sd"]:
        reasons.append("La deriva non scende attraverso lo zero vicino alla media.")
    if ((dense.drift - dense.fitted_drift).abs() > 3.5*dense.drift_se).any():
        reasons.append("Deriva empirica incompatibile con la transizione lineare.")
    if ((dense.diffusion - dense.fitted_diffusion).abs() > 3.5*dense.diffusion_se).any():
        reasons.append("Diffusione dipendente dal livello.")
    return reasons


def assess(result, validation, level=.05, sessions=None):
    """Il peso è già fissato. La validazione serve solo a verificare il modello."""
    if result["decision"] != "Proceed":
        return dict(decision=result["decision"], reason=result["reason"])
    s = result["spread"]
    output = dict(decision="Review")
    try:
        if len(s) < 120 or len(validation) < 40:
            raise ValueError("Campione insufficiente per sottoperiodi o validazione.")
        check_grid(s)
        check_grid(validation)
        joined = pd.concat([s, validation])
        joined.attrs = {} if sessions is None else {"sessions": tuple(sessions)}
        check_grid(joined)
        mid = len(s)//2
        parts = {"intero": s, "prima metà": s.iloc[:mid], "seconda metà": s.iloc[mid:]}
        edges = np.linspace(s.min(), s.max(), 13)
        diagnostics = {name: buckets(part, edges) for name, part in parts.items()}
        output["buckets"] = diagnostics
        current = validation.iloc[-1]
        fits = {name: fit(part) for name, part in parts.items()}
        model = fits["intero"]
        estimates = {name: describe(params, current) for name, params in fits.items()}
        params = pd.DataFrame(estimates).T
        output.update(parameters=params, current=current, as_of=validation.index[-1])
        b = diagnostics["intero"]
        mean, var = moments(b.index, 1, **model)
        b["fitted_drift"] = mean - b.index
        b["fitted_diffusion"] = np.sqrt(var)
        reasons = _shape_issues(b, model)
        halves = params.iloc[1:]
        if (halves.kappa.max() > 3*halves.kappa.min() or
                halves.sigma.max() > 1.5*halves.sigma.min() or
                halves.mu.max()-halves.mu.min() > .75*params.stationary_sd.iloc[0]):
            reasons.append("Parametri instabili nelle due metà.")
        if len(s) < 10*params.half_life.iloc[0]:
            reasons.append("La stima copre meno di dieci emivite.")
        shocks, tests, scores = validate(s, validation, model)
        tests["reject"] = tests.p_value < level
        output.update(shocks=shocks, tests=tests, scores=scores)
        for test in tests.index[tests.reject]:
            reasons.append(f"{test} rifiuta H0. Verificare le innovazioni.")
        low, high = binom.interval(.99, len(validation), .95)
        if not low <= round(scores.iloc[2]*len(validation)) <= high:
            reasons.append("Copertura fuori dalla fascia binomiale al 99%.")
        if scores.iloc[0] > 1.05*scores.iloc[1]:
            reasons.append("RMSE superiore di oltre il 5% al random walk.")
        if reasons:
            return dict(output, reason=" ".join(reasons))
        return dict(output, decision="Proceed", model=model,
                    reason="Dinamica OU compatibile con le verifiche di stima e validazione.")
    except (ValueError, np.linalg.LinAlgError) as exc:
        return dict(output, reason=str(exc))


def plot_diagnostics(output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), layout="constrained")
    for ax, metric, title in zip(axes, ["drift", "diffusion"], ["Media", "Deviazione standard"]):
        for name, b in output["buckets"].items():
            ax.errorbar(b.index, b[metric], yerr=b[metric+"_se"], fmt=".", label=name)
        full = output["buckets"]["intero"]
        if "fitted_"+metric in full:
            ax.plot(full.index, full["fitted_"+metric], color="black", label="OU a una seduta")
        ax.set(xlabel="Livello iniziale (bp)", ylabel=title + " della variazione (bp)")
        ax.legend(fontsize=8)
    return fig


def plot_innovations(shocks):
    fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
    probplot(shocks, plot=ax)
    ax.set(title="Q–Q delle innovazioni", xlabel="Quantili normali", ylabel="Innovazioni standardizzate")
    return fig


def bootstrap(s, model, count=300, seed=42):
    check_grid(s)
    estimates = []
    for path in simulate(model, s.iloc[0], len(s)-1, count, seed):
        try:
            estimates.append(describe(fit(path), path[-1]))
        except ValueError:
            continue
    if not estimates:
        raise ValueError("Nessuna replica ammissibile.")
    samples = pd.DataFrame(estimates).drop(columns="z")
    base = pd.Series(describe(model, s.iloc[-1]))[samples.columns]
    return pd.DataFrame({"fit": base, "bias": samples.mean()-base, "se": samples.std(),
                         "p025": samples.quantile(.025), "p975": samples.quantile(.975)}), count-len(samples)


def forecasts(model, start, horizons):
    mean, var = moments(start, np.asarray(horizons), **model)
    dist = norm(mean, np.sqrt(var))
    mu = model["mu"]
    distance = abs(start-mu)
    return pd.DataFrame({"mean": mean, "variance": var, "p025": dist.ppf(.025),
                         "p975": dist.ppf(.975),
                         "p_closer": dist.cdf(mu+distance)-dist.cdf(mu-distance)},
                        index=horizons)


def passage(paths, mu, target, stop):
    start = paths[0, 0]
    if not np.all(paths[:, 0] == start):
        raise ValueError("Serve un livello iniziale comune.")
    sign = np.sign(mu-start)
    if not (sign*(start-stop) > 0 and 0 < sign*(target-start) <= abs(mu-start)):
        raise ValueError("Controllare l’ordine di stop, livello iniziale, obiettivo e media.")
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
    return pd.concat({"OU": analytical, "MC": mc}, axis=1)


def plot_densities(model, start, horizons):
    mu = model["mu"]
    sd = describe(model, start)["stationary_sd"]
    grid = np.linspace(min(mu-4*sd, start-2*sd), max(mu+4*sd, start+2*sd), 400)
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    for h in horizons:
        m, v = moments(start, h, **model)
        ax.plot(grid, norm.pdf(grid, m, np.sqrt(v)), label=f"h = {h}")
    ax.plot(grid, norm.pdf(grid, mu, sd), "k--", label="Stazionaria")
    ax.axvline(start, color="grey", label="Oggi")
    ax.set(xlabel="Spread (bp)", ylabel="Densità")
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
    ax.set(xlabel="Seduta del primo passaggio", ylabel="Quota di tutti i percorsi")
    ax.legend()
    return fig
