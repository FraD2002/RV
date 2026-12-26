"""Adaptive Student-t AR(1) level shifts with a separate shock comparison."""

from itertools import combinations
from math import lgamma, log, pi
from operator import itemgetter

import numpy as np


SPECIFICATION = "AR(1) adaptive Student-t mBIC 2.75 D>2 v2"
MIN_OBSERVATIONS = 150
LIMIT = .99999


def _ar1(x, weights=None):
    """Fit an intercept and a bounded slope, recomputing the intercept after clipping."""
    lag, y = x[:-1], x[1:]
    centered = lag - np.average(lag, weights=weights)
    weighted = centered if weights is None else centered * weights
    denominator = weighted @ centered
    if denominator <= 0 or lag.min() == lag.max():
        raise ValueError("the AR(1) slope is undefined")
    rho = np.clip(weighted @ (y - np.average(y, weights=weights)) / denominator, -LIMIT, LIMIT)
    residual = y - rho * lag
    residual -= np.average(residual, weights=weights)
    if np.linalg.norm(residual) <= len(y) * np.finfo(float).eps * np.linalg.norm(centered):
        raise ValueError("the AR(1) innovation variance is zero within numerical precision")
    return rho, residual


def _peaks(t, scores, gap, limit):
    """Select the earliest positive maximum and suppress strictly closer neighbours."""
    if not np.isfinite(scores).all():
        raise ValueError("a candidate score is undefined")
    remaining = np.flatnonzero(scores > 0)
    peaks = set()
    while remaining.size and len(peaks) < limit:
        i = remaining[scores[remaining].argmax()]
        peaks.add(int(t[i]))
        remaining = remaining[np.abs(t[remaining] - t[i]) >= gap]
    return peaks


def _windows(prefix, center, width):
    return prefix[center] - prefix[center-width], prefix[center+width] - prefix[center]


def _capped_squares(residual):
    mid = len(residual) // 2
    absolute = np.abs(residual)
    cap = 5 * np.partition(absolute, mid)[mid] / .6744897501960817
    if cap <= 0 or not np.isfinite(cap):
        raise ValueError("the innovation scale is undefined")
    return np.minimum(absolute, cap)**2


def _counts(n, cuts):
    """A cut starts a new level interval and owns the transition ending at the cut."""
    return np.diff((1, *cuts, n))


def _weights(residual, h):
    z = _capped_squares(residual)
    n = len(z) + 1
    t = np.arange(h, n-h+1)
    prefix = np.r_[0., z.cumsum()]
    candidates = set()
    for width in (h-1, h//2):
        left, right = _windows(prefix, t-1, width)
        total = left + right
        score = np.divide(abs(right - left), total, out=np.zeros_like(total), where=total > 0)
        candidates.update(_peaks(t, score, h//2, 8))

    def cost(a, b):
        start = np.maximum(1, a)
        count = b - start
        variance = (prefix[b-1] - prefix[start-1]) / count
        if np.any(variance <= 0) or not np.isfinite(variance).all():
            raise ValueError("a variance segment has zero or undefined innovation variance")
        return count * np.log(variance)

    # Best penalized prefix ending at each candidate. The spacing permits at most five cuts.
    penalty = 2 * log(n - 1)
    best = {0: (0., ())}
    for b in [*sorted(candidates), n]:
        best[b] = min((score + cost(a, b) + (penalty if a else 0), cuts + ((a,) if a else ()))
                      for a, (score, cuts) in best.items() if b-a >= h)

    edges = [0, *best[n][1], n]
    for _ in range(2):
        moved = False
        for i in range(1, len(edges)-1):
            a, cut, b = edges[i-1:i+2]
            grid = np.arange(a+h, b-h+1)
            scores = cost(a, grid) + cost(grid, b)
            j = scores.argmin()
            if scores[j] < scores[cut-a-h]:
                edges[i] = int(grid[j])
                moved = True
        if not moved:
            break

    if len(edges) == 2:
        return np.ones(n-1)
    counts = _counts(n, edges[1:-1])
    variance = np.diff(prefix[np.maximum(1, edges) - 1]) / counts
    weights = z.mean() / variance
    if np.any(weights <= 0) or not np.isfinite(weights).all():
        raise ValueError("the innovation weights are undefined")
    return np.repeat(weights, counts)


def _candidates(x, residual, h):
    t = np.arange(h, len(x)-h+1)
    dates = _peaks(t, np.abs(np.diff(x)[t-1]), max(1, h//8), 6)
    for values, center, width in ((x, t, h), (residual, t-1, h-1)):
        left, right = _windows(np.r_[0., values.cumsum()], center, width)
        dates.update(_peaks(t, np.abs(right - left), h//2, 6))
    return sorted(dates)


def _partitions(n, dates, h):
    """Enumerate in tie-breaking order, with at least h levels in each segment."""
    for m in range(1, 6):
        for cuts in combinations(dates, m):
            if all(b-a >= h for a, b in zip((0, *cuts), (*cuts, n))):
                yield cuts


def _prefix(x, w):
    """Weighted moments of the lag and change for the within-period transitions."""
    lag, change = x[:-1], np.diff(x)
    terms = np.array([w, w*lag, w*change, w*lag**2, w*lag*change, w*change**2])
    return np.column_stack((np.zeros(6), terms.cumsum(axis=1)))


def _fit(x, w, cuts, rho, *, broad=True, fixed=False, omit=None, prefix=None):
    """Profile segment means at each trial slope. Return rho, means and weighted RSS."""
    if omit is not None:
        w = w.copy()
        w[omit-1] = 0
        prefix = None
    if not cuts and not fixed:
        rho, e = _ar1(x, w)
        mean = np.average(x[1:] - rho*x[:-1], weights=w) / (1 - rho)
        rss = w @ e**2
        if not np.isfinite(rss) or rss <= 0:
            raise ValueError("the weighted innovation variance is zero or undefined")
        return rho, np.array([mean]), rss

    # Collapse the interior rows to weighted averages. Preserve each boundary as a separate row.
    if prefix is None:
        prefix = _prefix(x, w)
    edges = np.array((0, *cuts, len(x)))
    mass, sx, sd, xx, xd, dd = prefix[:, edges[1:]-1] - prefix[:, edges[:-1]]
    if np.any(mass <= 0):
        raise ValueError("a level period has no usable transitions")
    lag, change = sx / mass, sd / mass
    var = (xx - lag*sx).sum()
    cov = (xd - lag*sd).sum()
    delta = (dd - change*sd).sum()
    if var <= len(x) * np.finfo(float).eps * xx.sum():
        raise ValueError("the within-period slope is undefined")

    rows = edges[1:-1] - 1
    root = np.sqrt(np.r_[mass, w[rows]])
    lag = root * np.r_[lag, x[rows]]
    change = root * np.r_[change, x[rows+1] - x[rows]]
    eye = np.eye(len(mass))
    before = root[:, None] * np.vstack((eye, eye[:-1]))
    after = root[:, None] * np.vstack((eye, eye[1:]))

    def profile(b):
        design = after - (1 - b) * before
        y = change + b * lag
        means, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        if rank != len(mass):
            raise ValueError("the weighted level regression is singular")
        error = y - design @ means
        rss = error @ error + delta + b * (2 * cov + b * var)
        if not np.isfinite(rss) or rss <= 0:
            raise ValueError("the weighted residual variance is zero or undefined")
        return rss, b, means

    if fixed:
        rss, b, means = profile(1 - rho)
        return rho, means, rss

    trials = [max(.00001, 1 - rho), np.clip(-cov / var, .00001, 1.99999), .00001]
    if broad:
        trials.extend((.00025, .001, .004, .015, .05, .18, .5, 1., 1.5, 1.99999))
    best = min(map(profile, trials), key=itemgetter(0))
    # Local golden-section search, retaining the best trial including either bound.
    left = max(.00001, .25 * best[1])
    right = min(1.99999, max(.00045, 3 * best[1]))
    ratio = (5**.5 - 1) / 2
    low = profile(right - ratio * (right - left))
    high = profile(left + ratio * (right - left))
    for _ in range(21 if broad else 15):
        if low[0] <= high[0]:
            right, high = high[1], low
            low = profile(right - ratio * (right - left))
        else:
            left, low = low[1], high
            high = profile(left + ratio * (right - left))
    rss, b, means = min(best, low, high, key=itemgetter(0))
    return 1 - b, means, rss


def _residuals(x, cuts, fit, omit=None):
    rho, means, _ = fit
    if cuts:
        u = x - np.repeat(means, np.diff((0, *cuts, len(x))))
        e = u[1:] - rho * u[:-1]
    else:
        e = x[1:] - rho*x[:-1] - (1 - rho)*means[0]
    if omit is not None:
        e[omit-1] = 0  # Profile the pulse. x[omit] is still the following transition's lag.
    return e


def _loss(u, nu):
    return (nu + 1) * np.log1p(u / nu)


def _refine(x, w, cuts, fit, nu, scale, omit=None):
    """Student-t IRLS at the frozen squared scale. Count the starting objective as evaluation one."""
    best = np.inf
    for i in range(11):
        e = _residuals(x, cuts, fit, omit)
        u = w * e**2 / scale
        loss = _loss(u, nu).sum()
        if not np.isfinite(loss) or loss <= 0:
            raise ValueError("the Student-t loss is undefined")
        improvement = best - loss
        best = min(best, loss)
        if improvement < 1e-6 or i == 10:
            break
        working = w * (nu + 1) / (nu + u)
        fit = _fit(x, working, cuts, fit[0], broad=i == 0, omit=omit)
    return best


def _deviance(loss, size, nu, scale):
    """Negative twice log-likelihood apart from the common minus sum of log weights."""
    return loss + size * (log(pi * nu * scale) + 2 * lgamma(nu/2) - 2 * lgamma((nu+1)/2))


def _distribution(x, w, initial_scale):
    """Choose one innovation distribution for all partitions, retaining the update-12 pilot."""
    if initial_scale <= 0 or not np.isfinite(initial_scale):
        raise ValueError("the initial Student-t scale is undefined")
    initial = _fit(x, w, (), 0.)
    best = np.inf
    for nu in (3, 4, 5, 6, 8, 10, 15, 30):
        fit, scale = initial, initial_scale
        for _ in range(12):
            squared = w * _residuals(x, (), fit)**2
            r = (nu + 1) / (nu + squared / scale)
            scale = max(.05 * initial_scale, np.mean(r * squared))
            fit = _fit(x, w * r, (), fit[0])
        loss = _refine(x, w, (), fit, nu, scale)
        objective = _deviance(loss, len(w), nu, scale)
        if not np.isfinite(objective):
            raise ValueError("the Student-t likelihood is undefined")
        if objective < best:
            best, winner = objective, (nu, scale, fit, loss)
    return winner


def _shortlist(x, w, dates, h, rho, nu, scale, pooled):
    """Screen admissible nonempty partitions. The empty model is always scored separately."""
    a = _residuals(x, (), pooled)
    u = w * a**2 / scale
    q = w * (nu + 1) / (nu + u)
    correction = q * a**2 / scale - _loss(u, nu)
    base, robust = _prefix(x, w), _prefix(x, q)
    gaussian, adjusted, starts = {}, {}, {}
    n = len(w)
    for cuts in _partitions(len(x), dates, h):
        g = _fit(x, w, cuts, rho, prefix=base)
        # Only interior sums use q. The boundary rows of this partition retain w.
        f = _fit(x, w, cuts, pooled[0], prefix=robust)
        rows = np.array(cuts) - 1
        v = w[rows] * _residuals(x, cuts, f)[rows]**2 / scale
        adjustment = np.log(_counts(len(x), cuts) / n).sum()
        penalty = 3 * len(cuts) * log(n) + adjustment
        gaussian[cuts] = n * log(g[2] / n) + penalty
        adjusted[cuts] = f[2] / scale + penalty + (correction[rows] + _loss(v, nu) - v).sum()
        starts[cuts] = f, g, adjustment

    if not starts:
        return
    keep = set(sorted(adjusted, key=adjusted.__getitem__)[:3])
    best = min(gaussian.values())
    for m in range(1, 6):
        group = [c for c in starts if len(c) == m]
        if not group:
            break
        keep.add(min(group, key=adjusted.__getitem__))
        winner = min(group, key=gaussian.__getitem__)
        if gaussian[winner] < best + 6:
            keep.add(winner)
    for cuts in sorted(keep, key=lambda c: (len(c), c)):
        yield cuts, *starts[cuts]


def _search(x, w, dates, h, rho, distribution):
    nu, scale, pooled, best = distribution
    selected = ()
    for cuts, f, g, adjustment in _shortlist(x, w, dates, h, rho, nu, scale, pooled):
        loss = _refine(x, w, cuts, f, nu, scale)
        if abs(f[0] - g[0]) > .001:
            loss = min(loss, _refine(x, w, cuts, g, nu, scale))
        score = loss + 2.75 * len(cuts) * log(len(w)) + adjustment
        if score < best:
            best, selected = score, cuts
    return selected


def _comparison_loss(x, w, cuts, rho, nu, scale, omit=None):
    """Refit both the slope and means from the same two starts for either explanation."""
    starts = (_fit(x, w, cuts, rho, omit=omit), _fit(x, w, cuts, .999, fixed=True, omit=omit))
    return min(_refine(x, w, cuts, fit, nu, scale, omit) for fit in starts)


def _confirm(x, w, cuts, rho, nu, scale):
    if not cuts:
        return ()
    baseline = _comparison_loss(x, w, cuts, rho, nu, scale)
    confirmed = []
    for i, cut in enumerate(cuts):
        remaining = cuts[:i] + cuts[i+1:]
        difference = _comparison_loss(x, w, remaining, rho, nu, scale, omit=cut) - baseline
        if not np.isfinite(difference):
            raise ValueError("the shock comparison is undefined")
        if difference > 2:
            confirmed.append(cut)
    return tuple(confirmed)


def level_breaks(full):
    """Return only the selected level cuts as zero-based positions in the full history."""
    x = np.asarray(full, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("a finite one-dimensional series is required")
    if len(x) < MIN_OBSERVATIONS:
        raise ValueError(f"AR mBIC requires {MIN_OBSERVATIONS} spread observations. "
                         f"The selected period contains {len(x)}.")
    h = (3 * len(x) + 10) // 20
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            rho, residual = _ar1(x)
            weights = _weights(residual, h)
            dates = _candidates(x, residual, h)
            x = x - x.mean()
            distribution = _distribution(x, weights, _capped_squares(residual).mean())
            cuts = _search(x, weights, dates, h, rho, distribution)
            return _confirm(x, weights, cuts, rho, *distribution[:2])
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ValueError("the weighted AR(1) calculation is numerically undefined") from exc
