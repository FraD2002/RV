import numpy as np
import pandas as pd


def load_pair(source, x="10Y", y="2Y", unit="bp", sessions=None):
    """Daily observations indexed by date. Supply actual sessions for holiday calendars."""
    if not isinstance(source, pd.DataFrame):
        source = pd.read_csv(source, index_col="date")
    pair = source[[x, y]].copy()
    pair.index = pd.to_datetime(pair.index, errors="raise")
    if pair.index.hasnans or not pair.index.equals(pair.index.normalize()):
        raise ValueError("Expected daily dates")
    pair = pair.sort_index(kind="stable")
    duplicates = pair.index.duplicated(keep="last")
    pair = pair.loc[~duplicates].apply(pd.to_numeric)
    pair = pair * {"bp": 1, "percent": 100, "decimal": 10000}[unit]
    if len(pair) < 3 or not np.isfinite(pair.to_numpy()).all():
        raise ValueError("Need aligned finite yields for every session")
    expected = (pd.bdate_range(pair.index[0], pair.index[-1]) if sessions is None
                else pd.DatetimeIndex(sessions))
    if not pair.index.equals(expected):
        raise ValueError("Missing or unexpected sessions. Check the trading calendar.")
    stale = pair.diff().eq(0).rolling(5).sum().eq(5)
    pair.attrs.update(unit="bp", clock="session", duplicates=int(duplicates.sum()),
                      stale_end_dates={c: list(pair.index[stale[c]]) for c in pair})
    return pair


def split(pair, validation_start, test_start):
    i, j = pair.index.searchsorted(pd.to_datetime([validation_start, test_start]))
    if not 0 < i < j < len(pair):
        raise ValueError("Require three nonempty chronological periods")
    return pair.iloc[:i], pair.iloc[i:j], pair.iloc[j:]
