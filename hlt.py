"""Harvey, Leybourne and Taylor (2010), non-trending adjusted union test for level breaks."""

import numpy as np


# Tables 1 and 4, nominal 5%, m = 0.15. Columns are 1/T, cv1, cv0 and kappa.
CALIBRATION = (
    (0.,     .679, 18.550, 1.018),
    (1/1200, .687, 18.210, 1.017),
    (1/600,  .692, 17.937, 1.025),
    (1/300,  .697, 17.930, 1.031),
    (1/150,  .712, 17.851, 1.063),
)
SPECIFICATION = ("HLT U, no trend, 5%, 15% window and trim, common-row BIC", CALIBRATION)


def critical_values(n):
    if n < 150:
        raise ValueError("fewer than 150 observations in the full history")
    # RV approximation between published sizes, including the asymptotic row at 1/T = 0.
    inverse, *columns = zip(*CALIBRATION)
    return tuple(np.interp(1/n, inverse, column) for column in columns)


def _windows(n):
    return 3 * n // 20, 17 * n // 20, 3 * n // 40, 3 * n // 20


def _select(t, scores, distance, threshold=-np.inf):
    """Date the strongest remaining score, taking the earliest tie. Exactly d apart is allowed."""
    remaining = np.arange(len(t))
    selected = []
    while remaining.size:
        i = remaining[scores[remaining].argmax()]
        if scores[i] <= threshold:
            break
        selected.append(int(t[i]))
        remaining = remaining[np.abs(t[remaining] - t[i]) >= distance]
    return tuple(sorted(selected))


def _long_run(z, max_lag, pulses=()):
    """Compare BIC on common rows starting at max_lag, then refit (7) or (9) starting at k."""
    dz = np.diff(z)

    def regress(k, first):
        t = np.arange(first, len(z))
        columns = [z[t-1]]
        columns.extend(dz[t-1-j] for j in range(1, k))
        columns.extend(t == split + j for split in pulses for j in range(k))
        x = np.column_stack(columns)
        y = dz[first-1:]
        coef, rss, rank, _ = np.linalg.lstsq(x, y, rcond=None)
        n, p = x.shape
        if rank < p or n <= p or coef[0] == 0 or not np.isfinite(coef[0]):
            return np.inf, np.nan
        # A perfect fit up to rounding error cannot estimate a positive variance.
        if not np.isfinite(rss[0]) or rss[0] <= (n * np.finfo(float).eps)**2 * (y @ y):
            return np.inf, np.nan
        # Count every fitted coefficient, including each pulse lag, with no intercept.
        bic = n * np.log(rss[0] / n) + p * np.log(n)
        # n - p is T - 2k - 1 in (7) and T - (2 + n_bar)k in (9).
        omega = np.sqrt(rss[0] / (n - p)) / abs(coef[0])
        return bic, omega

    scores = [regress(k, max_lag)[0] for k in range(1, max_lag + 1)]
    order = int(np.argmin(scores)) + 1
    _, omega = regress(order, order)
    if not np.isfinite(scores[order-1]) or not np.isfinite(omega) or omega <= 0:
        raise ValueError("singular regression or undefined long-run variance")
    return order, omega


def _scales(y, preliminary):
    kmax = int(4 * (len(y) / 100)**.25)
    # (6) Remove pulses without deleting observations. (8) Remove the piecewise intercept.
    epsilon = np.diff(y)
    epsilon[np.asarray(preliminary) - 1] = 0
    u = y.copy()
    for part in np.split(u, preliminary):
        part -= part.mean()
    return _long_run(epsilon, kmax), _long_run(u, kmax, preliminary)


def breaks(series):
    """Return first indices of new periods, () for no breaks, or raise if U is unavailable."""
    y = np.asarray(series, dtype=float)
    n = len(y)
    cv1, cv0, kappa = critical_values(n)
    if y.ndim != 1 or not np.isfinite(y).all() or y.min() == y.max():
        raise ValueError("a finite, nonconstant series is required")
    lo, hi, h, d = _windows(n)
    t = np.arange(lo, hi + 1)
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            preliminary = _select(t, np.abs(y[t] - y[t-1]), d)
            (_, omega1), (_, omega0) = _scales(y, preliminary)
            # (4) Keep the full-history moving means and both scales fixed throughout dating.
            sums = np.r_[0., np.cumsum(y - y[0])]
            magnitude = np.abs((sums[t+h] - sums[t]) - (sums[t] - sums[t-h])) / h
            root = np.sqrt(n)
            s1 = magnitude / (omega1 * root)
            s0 = magnitude * root / omega0
            return _select(t, np.maximum(s1 / cv1, s0 / cv0), d, kappa)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ValueError("the long-run variance or break scores could not be estimated") from exc
