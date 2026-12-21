import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch


def fit(s):
    """Conditional Gaussian MLE, one trading session per step."""
    x, y = np.asarray(s[:-1], float), np.asarray(s[1:], float)
    dx = x - x.mean()
    if len(x) < 3 or dx @ dx == 0:
        raise ValueError("Insufficient variation for OU estimation")
    phi = dx @ (y - y.mean()) / (dx @ dx)
    if not 0 < phi < 1:
        raise ValueError("No stationary OU transition")
    kappa = -np.log(phi)
    mu = x.mean() + (y.mean() - x.mean()) / (1 - phi)
    residual = y - y.mean() - phi * dx
    sigma = np.sqrt(np.mean(residual**2) * 2*kappa / (1-phi**2))
    if not sigma > 0 or np.log(2)/kappa > len(x):
        raise ValueError("Degenerate volatility or half-life longer than sample")
    return dict(mu=mu, kappa=kappa, sigma=sigma)


def describe(model, current):
    sd = model["sigma"] / np.sqrt(2 * model["kappa"])
    return dict(**model, half_life=np.log(2)/model["kappa"], stationary_sd=sd,
                z=(current-model["mu"])/sd)


def moments(start, horizon, mu, kappa, sigma):
    decay = np.exp(-kappa * horizon)
    return mu + (start-mu)*decay, sigma**2 * -np.expm1(-2*kappa*horizon)/(2*kappa)


def simulate(model, start, steps, count, seed):
    rng = np.random.default_rng(seed)
    paths = np.empty((count, steps+1))
    paths[:, 0] = start
    for i in range(steps):
        mean, var = moments(paths[:, i], 1, **model)
        paths[:, i+1] = mean + np.sqrt(var)*rng.standard_normal(count)
    return paths


def buckets(s, bins=12):
    frame = pd.DataFrame({"start": s, "change": s.shift(-1)-s}).dropna()
    groups = frame.groupby(pd.cut(frame.start, bins), observed=True)
    stats = groups.change.agg(["size", "mean", "std", "sem"])
    stats.index = groups.start.mean()
    return stats.rename(columns={"mean": "drift", "std": "diffusion", "sem": "drift_se"})


def validate(train, validation, model):
    levels = train.to_numpy()
    mean, var = moments(levels[:-1], 1, **model)
    shocks = (levels[1:]-mean)/np.sqrt(var)
    previous = np.r_[levels[-1], validation.to_numpy()[:-1]]
    forecast, var = moments(previous, 1, **model)
    errors = validation.to_numpy()-forecast
    return shocks, pd.Series({
        "Ljung-Box p (10)": acorr_ljungbox(shocks, lags=[10]).lb_pvalue.iloc[0],
        "ARCH LM p (10)": het_arch(shocks, nlags=10, ddof=2)[1],
        "OU RMSE bp": np.sqrt(np.mean(errors**2)),
        "Walk RMSE bp": np.sqrt(np.mean((validation.to_numpy()-previous)**2)),
        "95% coverage": np.mean(abs(errors) <= norm.ppf(.975)*np.sqrt(var)),
    })


def bootstrap(s, model, count=300, seed=42):
    estimates = []
    for path in simulate(model, s.iloc[0], len(s)-1, count, seed):
        try:
            estimates.append(describe(fit(path), path[-1]))
        except ValueError:
            continue
    if not estimates:
        raise ValueError("No admissible bootstrap fits")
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
    sign = np.sign(mu-start)
    if not (sign*(start-stop) > 0 and 0 < sign*(target-start) <= abs(mu-start)):
        raise ValueError("Expected stop, start, target, mean in trade direction")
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
