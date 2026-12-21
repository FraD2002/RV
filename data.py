import numpy as np
import pandas as pd
from scipy.signal import lfilter


def synthetic_pair(seed=42):
    """Esempio sintetico su sedute lun-ven, senza festività."""
    dates = pd.bdate_range("2010-01-01", periods=4000)
    rng = np.random.default_rng(seed)
    short = 200 + rng.normal(size=len(dates)).cumsum()
    slope = 50 + lfilter([2], [1, -.92], rng.normal(size=len(dates)))
    return pd.DataFrame({"10Y": short + slope, "2Y": short}, index=dates)


def check_grid(series):
    """Un passo equivale a una seduta del calendario concordato."""
    index = series.index
    if series.attrs.get("incomplete"):
        raise ValueError("Serie incompleta nel periodo richiesto.")
    if not index.is_monotonic_increasing or not index.is_unique:
        raise ValueError("Date duplicate o fuori ordine.")
    if pd.api.types.is_numeric_dtype(index) and not np.all(np.diff(index) == 1):
        raise ValueError("Intervalli irregolari.")
    if isinstance(index, pd.DatetimeIndex) and len(index):
        if "sessions" in series.attrs:
            sessions = pd.DatetimeIndex(series.attrs["sessions"])
            expected = sessions[(sessions >= index[0]) & (sessions <= index[-1])]
        else:
            expected = pd.bdate_range(index[0], index[-1])
        if not index.equals(expected):
            raise ValueError("Sedute mancanti o inattese. Controllare il calendario.")
    if not np.isfinite(series.to_numpy(dtype=float)).all():
        raise ValueError("Valori mancanti o non finiti.")


def load_pair(source, x="10Y", y="2Y", unit="bp", sessions=None, *,
              start=None, end=None, return_report=False):
    """Date giornaliere. In caso di duplicati prevale l'ultima riga del file."""
    if not isinstance(source, pd.DataFrame):
        source = pd.read_csv(source, index_col="date")
    if x == y:
        raise ValueError("Servono due serie distinte.")
    pair = source[[x, y]].copy()
    pair.index = pd.to_datetime(pair.index, errors="raise")
    if pair.index.hasnans or not pair.index.equals(pair.index.normalize()):
        raise ValueError("Servono date giornaliere valide.")
    pair = pair.sort_index(kind="stable").loc[start:end]
    if sessions is None:
        if pair.empty:
            raise ValueError("Periodo vuoto.")
        calendar = pd.bdate_range(start or pair.index[0], end or pair.index[-1])
    else:
        calendar = pd.DatetimeIndex(sessions)
        if not calendar.is_monotonic_increasing or not calendar.is_unique:
            raise ValueError("Calendario non ordinato o con duplicati.")
        calendar = calendar[calendar.slice_indexer(start, end)]
    if not len(calendar):
        raise ValueError("Calendario vuoto.")

    duplicates = pair.index.duplicated(keep="last")
    report = {
        "duplicati esclusi": list(pair.index[duplicates]),
        "fuori calendario esclusi": list(pair.index.difference(calendar)),
        "sedute assenti": list(calendar.difference(pair.index)),
    }
    pair = pair.loc[~duplicates].reindex(calendar)
    units = {c: unit for c in pair} if isinstance(unit, str) else unit
    factors = {"bp": 1, "percent": 100, "decimal": 10000}
    for c in pair:
        raw = pair[c]
        values = pd.to_numeric(raw, errors="coerce").astype(float) * factors[units[c]]
        report[c + " mancanti"] = list(calendar[raw.isna()])
        report[c + " non validi"] = list(calendar[raw.notna() & ~np.isfinite(values)])
        values = values.where(np.isfinite(values))
        stale = values.diff().eq(0).rolling(5).sum().eq(5)
        report[c + " invariati per 5 sedute"] = list(calendar[stale])
        reference = values.abs().shift().rolling(20, min_periods=5).median()
        ratio = values.abs() / reference.clip(lower=1)
        suspect = (values.abs() > 5000) | (ratio > 20) | ((reference >= 20) & (ratio < .05))
        report[c + " scala da verificare"] = list(calendar[suspect])
        pair[c] = values
    report["righe incomplete escluse"] = list(calendar[pair.isna().any(axis=1)])
    pair = pair.dropna()
    pair.attrs = dict(unit="bp", input_units={c: units[c] for c in pair},
                      clock="session", sessions=tuple(calendar), incomplete=len(pair) != len(calendar))
    if return_report:
        return pair, report
    if len(pair) != len(calendar) or report["fuori calendario esclusi"]:
        raise ValueError(f"Calendario o dati incompleti: {report}")
    return pair


def split(pair, validation_start, test_start):
    i, j = pair.index.searchsorted(pd.to_datetime([validation_start, test_start]))
    if not 0 < i < j < len(pair):
        raise ValueError("Servono tre periodi consecutivi non vuoti.")
    periods = pair.iloc[:i], pair.iloc[i:j], pair.iloc[j:]
    if "sessions" in pair.attrs:
        calendar = pd.DatetimeIndex(pair.attrs["sessions"])
        a, b = calendar.searchsorted(pd.to_datetime([validation_start, test_start]))
        for period, sessions in zip(periods, (calendar[:a], calendar[a:b], calendar[b:])):
            period.attrs.update(sessions=tuple(sessions), incomplete=not period.index.equals(sessions))
    return periods
