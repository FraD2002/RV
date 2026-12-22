"""Curve-spread dynamics fitted in observation time and reported in model time."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

OU = "Ornstein–Uhlenbeck"
QUADRATIC = "Linear drift + quadratic variance"
CUBIC = "Cubic drift + constant volatility"
EMPIRICAL = "Nonparametric"
CHOICES = {
    OU: "Look for roughly linear restoring drift and nearly flat volatility.",
    QUADRATIC: "Look for linear restoring drift and higher volatility at the extremes.",
    CUBIC: "Look for stronger reversion far from the centre and nearly flat volatility.",
    EMPIRICAL: "Consider other persistent shapes when every interval has enough observations.",
}


@dataclass(frozen=True)
class Model:
    kind: str
    dt: float
    params: dict
    edges: np.ndarray | None = None
    drift: np.ndarray | None = None
    diffusion: np.ndarray | None = None
    warnings: tuple = ()

    def __post_init__(self):
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("Time per observation must be positive and finite.")
        if self.kind == EMPIRICAL:
            if (self.edges is None or self.drift is None or self.diffusion is None
                    or self.edges.ndim != 1 or self.drift.ndim != 1 or not self.drift.size
                    or not np.all(np.diff(self.edges) > 0) or len(self.edges) != len(self.drift)+1
                    or self.drift.shape != self.diffusion.shape or not np.all(self.diffusion > 0)
                    or not np.isfinite(np.r_[self.edges, self.drift, self.diffusion]).all()):
                raise ValueError("Provide ordered boundaries, finite drifts and positive volatility in each interval.")
            return
        p = self.params
        k = p.get("kappa", -1)
        c = p.get("c", -1) if self.kind == CUBIC else 0
        if (self.kind not in (OU, QUADRATIC, CUBIC) or "mu" not in p or k < 0 or c < 0 or k+c <= 0
                or p.get("sigma0" if self.kind == QUADRATIC else "sigma", 0) <= 0
                or (self.kind == QUADRATIC and (p.get("q", -1) < 0 or (p["q"] > 0 and "m" not in p)))
                or not np.isfinite(list(p.values())).all()):
            raise ValueError("The model requires finite parameters, restoring drift and positive volatility.")


def interval(edges, x):
    """Right-closed intervals with open tails, including every starting level."""
    return np.searchsorted(edges[1:-1], x, side="left")


def _ou_variance(k, h):
    """Variance per unit of squared volatility, including the zero-speed limit."""
    return -np.expm1(-2*k*h)/(2*k) if k else h


def _moments(model, x, h):
    p = model.params
    if model.kind == EMPIRICAL:
        if np.any(h != model.dt):
            raise ValueError("Use one full observation for the interval model.")
        j = interval(model.edges, x)
        return x + h*model.drift[j], h*model.diffusion[j]**2
    z, k = x-p["mu"], p["kappa"]
    if model.kind == OU:
        return x + z*np.expm1(-k*h), p["sigma"]**2 * _ou_variance(k, h)
    if model.kind == QUADRATIC:
        return x - h*k*z, h*(p["sigma0"]**2 + p["q"]*(x-p.get("m", 0))**2)
    return x - h*z*(k+p["c"]*z**2), h*p["sigma"]**2


def moments(model, x, steps=1):
    """Conditional level mean and variance for the likelihood and forecast check."""
    steps = np.asarray(steps)
    if (steps.dtype.kind not in "iu" or np.any(steps < 1)
            or (model.kind != OU and np.any(steps != 1))):
        raise ValueError("Only OU has a multi-step transition law. Use positive observation counts.")
    mean, variance = np.broadcast_arrays(*_moments(model, np.asarray(x, dtype=float), steps*model.dt))
    if not np.isfinite([mean, variance]).all() or np.any(variance <= 0):
        raise ValueError("The conditional mean or variance is invalid.")
    return mean, variance


def advance(model, x, noise, h):
    """Advance with standard normal shocks. Split cubic drift around a linear Gaussian step."""
    if model.kind != CUBIC:
        mean, var = _moments(model, x, h)
        return mean + np.sqrt(var)*noise
    p = model.params
    k, mu, half = p["kappa"], p["mu"], np.sqrt(p["c"]*h)
    z = x-mu
    z = np.exp(-k*h)*z/np.hypot(1., half*z) + p["sigma"]*np.sqrt(_ou_variance(k, h))*noise
    return mu + z/np.hypot(1., half*z)


def log_likelihood(values, model):
    values = np.asarray(values, dtype=float)
    mean, var = moments(model, values[:-1])
    return -.5*np.sum(np.log(2*np.pi*var) + (values[1:]-mean)**2/var)


def _fit_ou(x, y, h):
    """Conditional AR(1) MLE with an intercept and positive innovation variance."""
    u, v = x-x[0], y-y[0]
    center = u.mean()
    u -= center
    v -= v.mean()
    if np.linalg.matrix_rank(np.column_stack((u, v))) < 2:
        raise ValueError("OU estimation needs varying starting levels and nonzero innovation variance.")
    slope = (u @ v) / (u @ u)
    if not 0 < slope < 1:
        raise ValueError(f"No interior OU estimate. The AR(1) slope {slope:g} must lie strictly between 0 and 1.")
    k = -np.log(slope)/h
    mu = x[0] + (center + (y-x).mean()/(1-slope))
    variance = np.mean((v-slope*u)**2)
    return dict(kappa=k, mu=mu, sigma=np.sqrt(variance/_ou_variance(k, h)))


def _optimum(objective, starts, bounds):
    """Require convergence at the best short-step likelihood found across starts."""
    results = [minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
                        options={"ftol": 1e-13, "gtol": 1e-9, "maxls": 40}) for start in starts]
    best = min(results, key=lambda r: r.fun if np.isfinite(r.fun) else np.inf)
    if not best.success or not np.isfinite(best.fun) or not np.isfinite(best.jac).all():
        raise ValueError("The approximate likelihood did not converge.")
    # A small change in loss can also signal a flat or ill-conditioned search.
    projected = [min(0., g) if x == lo else g for x, g, (lo, _) in zip(best.x, best.jac, bounds)]
    if np.max(np.abs(projected)) >= 1e-5:
        raise ValueError("The approximate likelihood did not converge to a stable estimate.")
    return best.x


def _pmle(levels, changes, kind, h, warnings):
    """Scale starting levels and changes separately. Fit one observed step, then undo both scales."""
    center, scale, move = levels.mean(), levels.std(), changes.std()
    x, y = (levels-center)/scale, changes/move
    slope = max(0., -np.mean(x*y))
    quartiles = np.quantile(x, [.25, .75])
    positive, free = (0., None), (None, None)
    if kind == CUBIC:
        # Profiling out constant variance reduces Gaussian PMLE to nonlinear least squares.
        def cubic(theta):
            a, b, u = theta
            z = x-u
            residual = y + z*(a+b*z**2)
            grad = [residual*z, residual*z*z*z, -residual*(a+3*b*z**2)]
            return .5*np.mean(residual**2), np.mean(grad, axis=1)

        starts = [(slope, 0., y.mean()/slope if slope else 0.)] + [(0., .1, u) for u in quartiles]
        a, b, u = _optimum(cubic, starts, [positive, positive, free])
        z = x-u
        variance = np.mean((y + z*(a+b*z**2))**2)
        if variance <= np.finfo(float).eps:
            raise ValueError("The cubic residual variance is indistinguishable from zero.")
        jac = np.column_stack((z, z**3, a+3*b*z**2))
        if a == 0 or b == 0:
            warnings.append("Boundary estimate. " + ("κ is zero." if a == 0 else "c is zero. Consider OU."))
        params = dict(kappa=a*move/(scale*h), mu=center+u*scale,
                      c=b*move/(scale**3*h), sigma=move*np.sqrt(variance/h))
    else:
        # Fit an intercept independently of the volatility minimum.
        def quadratic(theta):
            intercept, a, v, b, u = theta
            z = x-u
            residual = y-intercept+a*x
            variance = v+b*z**2
            score = residual/variance
            dv = .5*(1/variance-score**2)
            grad = [-score, score*x, dv, dv*z**2, -2*b*z*dv]
            return .5*np.mean(np.log(variance) + residual*score), np.mean(grad, axis=1)

        base = y.mean(), slope
        variance = np.var(y+slope*x)
        floor = np.finfo(float).eps
        if variance <= floor:
            raise ValueError("The linear residual variance is indistinguishable from zero.")
        starts = [(*base, variance, 0., 0.)] + [(*base, .8*variance, .2*variance, u) for u in quartiles]
        intercept, a, v, b, u = _optimum(quadratic, starts, [free, positive, (floor, None), positive, free])
        if a <= 0 or v <= floor:
            raise ValueError("No interior estimate of positive linear reversion and minimum volatility.")
        params = dict(kappa=a*move/(scale*h), mu=center+scale*intercept/a,
                      sigma0=move*np.sqrt(v/h), q=b*(move/scale)**2/h)
        if b == 0:
            warnings.append("Constant-volatility limit. The minimum location m is unidentified. Consider OU.")
            return params
        params["m"] = center+u*scale
        jac = np.column_stack((np.ones_like(x), (x-u)**2, -2*b*(x-u)))
        if params["q"] >= 2*params["kappa"]:
            warnings.append("Stationary variance is infinite because 2κ ≤ q.")
        if not x.min() <= u <= x.max():
            warnings.append("The estimated volatility minimum is outside the observed starting range.")
    if np.linalg.matrix_rank(jac, rtol=np.sqrt(np.finfo(float).eps)) < 3:
        warnings.append("Weak identification. The sample barely distinguishes some parameter changes.")
    return params


def fit_parametric(values, kind, dt):
    values = np.asarray(values, dtype=float)
    required = {OU: 3, QUADRATIC: 5, CUBIC: 4}.get(kind)
    if not required or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Choose a parametric model and a positive time step.")
    if values.ndim != 1 or len(values) <= required or not np.isfinite(values).all():
        raise ValueError(f"Provide at least {required} consecutive finite changes.")
    x, y = values[:-1], values[1:]
    warnings = []
    if kind == OU:
        params = _fit_ou(x, y, dt)
    else:
        if np.unique(x).size < 3 or np.ptp(y-x) == 0:
            raise ValueError("Estimation needs three distinct starting levels and varying changes.")
        warnings.append("Gaussian short-step PMLE is approximate and can be biased with coarse sampling.")
        params = _pmle(x, y-x, kind, dt, warnings)
    if not x.min() <= params["mu"] <= x.max():
        warnings.append("The estimated long-run mean is outside the observed starting range.")
    return Model(kind, dt, params, warnings=tuple(warnings))
