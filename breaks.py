"""Two-stage AR(1) level shift search with fixed innovation weights and an mBIC penalty."""

from itertools import combinations
from math import log

import numpy as np


SPECIFICATION = "AR(1) two-stage J_mBIC v1"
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


def _design(x, weights, dates):
    """Compress all weighted regressions once. Orthogonal QR preserves norms and inner products."""
    t = np.arange(1, len(x))[:, None]
    ends = np.array([*dates, len(x)])
    # Cumulative indicators for the lag and current level differ on the boundary transition.
    centered = x - x.mean()
    basis = np.column_stack((centered[:-1], centered[1:], t <= ends, t < ends))
    r = np.linalg.qr(np.sqrt(weights[:, None]) * basis, mode="r")
    previous, current = np.hsplit(r[:, 2:], 2)
    return r[:, 0], r[:, 1], previous, current


def _wrss(design, indices, rho):
    lag, y, previous, current = design
    columns = [*indices, -1]
    before = np.diff(previous[:, columns], axis=1, prepend=0.)
    after = np.diff(current[:, columns], axis=1, prepend=0.)
    # Reject exact fits obscured by roundoff in the compressed system.
    roundoff = (len(y) * np.finfo(float).eps)**2 * (lag @ lag + y @ y)
    best = np.inf
    for _ in range(15):
        means, _, rank, _ = np.linalg.lstsq(after - rho * before, y - rho * lag, rcond=None)
        if rank < len(columns):
            raise ValueError("the weighted level regression is singular")
        u, v = lag - before @ means, y - after @ means
        denominator = u @ u
        if denominator <= roundoff:
            raise ValueError("the weighted AR(1) slope is undefined")
        updated = np.clip((u @ v) / denominator, -LIMIT, LIMIT)
        residual = v - updated * u
        score = residual @ residual
        if score <= roundoff or not np.isfinite(score):
            raise ValueError("the weighted residual variance is zero or undefined")
        if score >= best * (1 + 1e-12):
            break
        best = min(best, score)
        if abs(updated - rho) < 1e-9:
            break
        rho = updated
    return best


def _search(x, weights, dates, h, rho):
    n = len(x)
    transitions = n - 1
    _, residual = _ar1(x, weights)
    wrss = weights @ residual**2
    if wrss <= 0 or not np.isfinite(wrss):
        raise ValueError("the weighted residual variance is zero or undefined")
    best, selected = transitions * log(wrss / transitions), ()
    design = _design(x, weights, dates)
    for m in range(1, 6):
        for indices in combinations(range(len(dates)), m):
            cuts = tuple(dates[i] for i in indices)
            if any(b-a < h for a, b in zip(cuts, cuts[1:])):
                continue
            wrss = _wrss(design, indices, rho)
            penalty = 3 * m * log(transitions) + np.log(_counts(n, cuts) / transitions).sum()
            score = transitions * log(wrss / transitions) + penalty
            if score < best:
                best, selected = score, cuts
    return selected


def level_breaks(full):
    """Return only the selected level cuts as zero-based positions in the full history."""
    x = np.asarray(full, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("a finite one-dimensional series is required")
    if len(x) < 150:
        raise ValueError("fewer than 150 observations in the full history")
    h = (3 * len(x) + 10) // 20
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            rho, residual = _ar1(x)
            weights = _weights(residual, h)
            dates = _candidates(x, residual, h)
            return _search(x, weights, dates, h, rho)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ValueError("the weighted AR(1) calculation is numerically undefined") from exc
