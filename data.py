import numpy as np
import pandas as pd
from scipy.signal import lfilter


def synthetic_pair(seed=42, *, continuation_seed=None):
    """Synthetic Monday–Friday sessions with no holidays."""
    rng = np.random.default_rng(seed)
    changes = rng.normal(size=(2, 4000))
    if continuation_seed is not None:
        # Keep the original development sample. Branch before the old test period.
        fresh = np.random.default_rng(continuation_seed).normal(size=(2, 1000))
        changes = np.column_stack([changes[:, :3500], fresh])
    dates = pd.bdate_range("2010-01-01", periods=changes.shape[1])
    short = 200 + changes[0].cumsum()
    slope = 50 + lfilter([2], [1, -.92], changes[1])
    return pd.DataFrame({"10Y": short + slope, "2Y": short}, index=dates)


def check_grid(series):
    """One step represents one session on the agreed calendar."""
    index = series.index
    if series.attrs.get("incomplete"):
        raise ValueError("Incomplete series for the requested period.")
    if not index.is_monotonic_increasing or not index.is_unique:
        raise ValueError("Dates are duplicated or out of order.")
    if pd.api.types.is_numeric_dtype(index) and not np.all(np.diff(index) == 1):
        raise ValueError("Irregular observation intervals.")
    if isinstance(index, pd.DatetimeIndex) and len(index):
        if "sessions" in series.attrs:
            sessions = pd.DatetimeIndex(series.attrs["sessions"])
            expected = sessions[(sessions >= index[0]) & (sessions <= index[-1])]
        else:
            expected = pd.bdate_range(index[0], index[-1])
        if not index.equals(expected):
            raise ValueError("Missing or unexpected sessions. Check the calendar.")
    if not np.isfinite(series.to_numpy(dtype=float)).all():
        raise ValueError("Missing or non-finite values.")


def load_pair(source, x="10Y", y="2Y", unit="bp", sessions=None, *,
              start=None, end=None, return_report=False):
    """Daily dates. Keep the last row in the file for each duplicate date."""
    if not isinstance(source, pd.DataFrame):
        source = pd.read_csv(source, index_col="date")
    if x == y:
        raise ValueError("Two distinct series are required.")
    pair = source[[x, y]].copy()
    pair.index = pd.to_datetime(pair.index, errors="raise")
    if pair.index.hasnans or not pair.index.equals(pair.index.normalize()):
        raise ValueError("Valid daily dates are required.")
    pair = pair.sort_index(kind="stable").loc[start:end]
    if sessions is None:
        if pair.empty:
            raise ValueError("Empty period.")
        calendar = pd.bdate_range(start or pair.index[0], end or pair.index[-1])
    else:
        calendar = pd.DatetimeIndex(sessions)
        if not calendar.is_monotonic_increasing or not calendar.is_unique:
            raise ValueError("Calendar dates must be sorted and unique.")
        calendar = calendar[calendar.slice_indexer(start, end)]
    if not len(calendar):
        raise ValueError("Empty calendar.")

    duplicates = pair.index.duplicated(keep="last")
    report = {
        "duplicates excluded": list(pair.index[duplicates]),
        "off-calendar dates excluded": list(pair.index.difference(calendar)),
        "missing sessions": list(calendar.difference(pair.index)),
    }
    pair = pair.loc[~duplicates].reindex(calendar)
    units = {c: unit for c in pair} if isinstance(unit, str) else unit
    factors = {"bp": 1, "percent": 100, "decimal": 10000}
    for c in pair:
        raw = pair[c]
        values = pd.to_numeric(raw, errors="coerce").astype(float) * factors[units[c]]
        report[c + " missing"] = list(calendar[raw.isna()])
        report[c + " invalid"] = list(calendar[raw.notna() & ~np.isfinite(values)])
        values = values.where(np.isfinite(values))
        stale = values.diff().eq(0).rolling(5).sum().eq(5)
        report[c + " unchanged for 5 sessions"] = list(calendar[stale])
        reference = values.abs().shift().rolling(20, min_periods=5).median()
        ratio = values.abs() / reference.clip(lower=1)
        suspect = (values.abs() > 5000) | (ratio > 20) | ((reference >= 20) & (ratio < .05))
        report[c + " possible scale errors"] = list(calendar[suspect])
        pair[c] = values
    report["incomplete rows excluded"] = list(calendar[pair.isna().any(axis=1)])
    pair = pair.dropna()
    pair.attrs = dict(unit="bp", input_units={c: units[c] for c in pair},
                      clock="session", sessions=tuple(calendar), incomplete=len(pair) != len(calendar))
    if return_report:
        return pair, report
    if len(pair) != len(calendar) or report["off-calendar dates excluded"]:
        raise ValueError(f"Incomplete calendar or data: {report}")
    return pair


def split(pair, validation_start, test_start, *, comparison_start=None):
    boundaries = [validation_start, test_start]
    if comparison_start is not None:
        boundaries.insert(0, comparison_start)
    dates = pd.to_datetime(boundaries)
    calendar = pd.DatetimeIndex(pair.attrs.get("sessions", pair.index))
    cuts = np.r_[0, pair.index.searchsorted(dates), len(pair)]
    session_cuts = np.r_[0, calendar.searchsorted(dates), len(calendar)]
    if np.any(np.diff(cuts) <= 0):
        raise ValueError("Each chronological window needs observations.")
    periods = []
    for i in range(len(cuts)-1):
        period = pair.iloc[cuts[i]:cuts[i+1]]
        sessions = calendar[session_cuts[i]:session_cuts[i+1]]
        period.attrs.update(sessions=tuple(sessions), incomplete=not period.index.equals(sessions))
        periods.append(period)
    return tuple(periods)
