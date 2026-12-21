import numpy as np
import pandas as pd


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
        if calendar.hasnans or not calendar.equals(calendar.normalize()):
            raise ValueError("The session calendar needs valid dates without times.")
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
