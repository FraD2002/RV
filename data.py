"""Read local CSVs in place, align observations and convert comparable quotes."""

import csv
from dataclasses import dataclass, replace
from decimal import Decimal
from hashlib import sha256
from io import StringIO
from pathlib import Path
import re

import numpy as np
import pandas as pd


RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
AS_QUOTED = "as quoted"
FACTORS = {"bp": 1, "%": 100, "decimal": 10000}
FREQUENCIES = {"Daily": 252, "Weekly": 52, "Monthly": 12, "Quarterly": 4, "Annual": 1}
PERIOD = {"Weekly": "W-FRI", "Monthly": "M", "Quarterly": "Q", "Annual": "Y"}
MISSING = {"", "na", "n/a", "#n/a", "nan", "null", "none", "-", "--", "."}
DATE = re.compile(r"(?:\d{1,4}[-./]\d{1,2}[-./]\d{1,4}|\d{8})")


def local_files():
    files = RAW_DIR.iterdir() if RAW_DIR.is_dir() else ()
    return sorted((p.name for p in files if p.suffix.lower() == ".csv"
                   and p.is_file() and not p.is_symlink()), key=str.casefold)


def read_local(name):
    path = RAW_DIR / name
    if path.name != name or path.suffix.lower() != ".csv" or path.is_symlink():
        raise ValueError("Choose a CSV directly inside data/raw.")
    return path.read_bytes()


@dataclass
class CSVFile:
    name: str
    digest: str
    raw: pd.DataFrame
    labels: dict[int, str]
    date: int
    blanks: int
    publication: int | None = None


class Ambiguous(ValueError):
    def __init__(self, field, options, message):
        super().__init__(message)
        self.field = field
        self.options = options


def _decode(content):
    if content.startswith((b"\xff\xfe\0\0", b"\0\0\xfe\xff")):
        return content.decode("utf-32")
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        return content.decode("utf-16")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("cp1252")


def _delimiter(sample):
    """Prefer a consistent split that isolates dates, including beside decimal commas."""
    def score(sep):
        rows = [r for r in csv.reader(sample, delimiter=sep, skipinitialspace=True) if r]
        dates = sum(any(DATE.fullmatch(v.strip()) for v in row) for row in rows)
        widths = {len(row) for row in rows}
        return dates, len(widths) == 1, min(widths, default=0)

    return max(",;\t|", key=score)


def parse_csv(content, name):
    """Identify numeric columns without imposing a decimal convention on the file."""
    text = re.sub(r'" +(?=[,;|\t\r\n]|$)', '"', _decode(content))
    sep = _delimiter(text[:4096].splitlines())
    reader = csv.reader(StringIO(text, newline=""), delimiter=sep, skipinitialspace=True, strict=True)
    records = {}
    number, blanks = 1, 0
    try:
        for record in reader:
            row = [value.strip() for value in record]
            if any(row):
                records[number] = row
            else:
                blanks += 1
            number = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"Check quotes at row {reader.line_num}.") from exc
    if not records or len(next(iter(records.values()))) < 2:
        raise ValueError("A date column and at least one value column are required.")
    first = next(iter(records.values()))
    for number, row in records.items():
        if len(row) != len(first):
            raise ValueError(f"Row {number} has {len(row)} fields, expected {len(first)}.")
    raw = pd.DataFrame.from_dict(records, orient="index")
    fields = [re.sub("[^a-z]", "", label.lower()) for label in first]
    publication = next((i for i, field in enumerate(fields) if field in (
        "publicationdate", "publication", "published", "publisheddate", "publishedat",
        "releasedate", "availabilitydate", "availableat", "availabledate")), None)
    date = next((i for i, field in enumerate(fields) if field in ("date", "observationdate")), None)
    if date is None:
        counts = raw.head(100).apply(lambda col: col.str.fullmatch(DATE.pattern).sum())
        if publication is not None:
            counts[publication] = 0
        if not counts.max() or counts.eq(counts.max()).sum() > 1:
            raise ValueError("Identify one date column with a Date header.")
        date = int(counts.idxmax())
    headings = [""] * len(first)
    if not DATE.fullmatch(first[date]):
        headings, raw = first, raw.iloc[1:]
    if raw.empty:
        raise ValueError("No data rows.")
    names = [heading or f"Column {i+1}" for i, heading in enumerate(headings)]
    labels = {}
    for i, label in enumerate(names):
        if i in (date, publication):
            continue
        text = raw[i].str.removesuffix("%").str.strip()
        if any(np.isfinite(_numbers(text, mark)).any() for mark in (".", ",")):
            labels[i] = label if names.count(label) == 1 else f"{label} (column {i+1})"
    if not labels:
        raise ValueError("No numeric series found.")
    return CSVFile(name, sha256(content).hexdigest(), raw, labels, date, blanks, publication)


def _choose(a, b, field, options, message):
    """Require a choice when interpretations disagree and neither fits strictly more rows."""
    if a.equals(b):
        return a
    only_a = (a.notna() & b.isna()).any()
    only_b = (b.notna() & a.isna()).any()
    if only_a == only_b:
        raise Ambiguous(field, options, message)
    return a if only_a else b


def _dates(text, date_format, asof=None):
    text = text.str.replace(r"[./]", "-", regex=True)
    iso = pd.to_datetime(text.where(text.str.fullmatch(DATE.pattern)), format="ISO8601", errors="coerce")
    if iso.notna().all():
        return iso
    formats = {"Day first": "%d-%m-", "Month first": "%m-%d-"}

    def parse(order):
        result = iso.fillna(pd.to_datetime(text, format=formats[order] + "%Y", errors="coerce"))
        if text.str.fullmatch(r"\d{1,2}-\d{1,2}-\d{2}").any():
            result = result.fillna(pd.to_datetime(text, format=formats[order] + "%y", errors="coerce"))
        return result

    if date_format:
        return parse(date_format)
    day, month = parse("Day first"), parse("Month first")
    eligible = (day <= asof) | (month <= asof) if asof is not None else slice(None)
    parsed = _choose(day[eligible], month[eligible], "date_format", tuple(formats),
                     "Ambiguous dates. Choose the date format.")
    return day if parsed.equals(day[eligible]) else month


def _numbers(text, decimal):
    text = text.str.replace(r"[\u00a0\u202f]", " ", regex=True)

    def parse(mark):
        other = "," if mark == "." else "."
        grouped = rf"[1-9]\d{{0,2}}([{other} '])\d{{3}}(?:\1\d{{3}})*"
        number = rf"[+-]?(?:(?:\d+|{grouped})(?:[{mark}]\d*)?|[{mark}]\d+)(?:[Ee][+-]?\d+)?"
        valid = text.where(text.str.fullmatch(number))
        plain = valid.str.replace(f"[{other} ']", "", regex=True)
        return plain.str.replace(mark, ".", regex=False).astype(float)

    if decimal:
        return parse(decimal)
    return _choose(parse("."), parse(","), "decimal", (".", ","),
                   "Ambiguous numbers. Choose the decimal separator.")


def _frequency(index):
    if len(index) < 3:
        return ""
    gaps = index.to_series().diff().dt.days.dropna()
    if gaps.eq(1).all() or pd.DatetimeIndex(index, freq="infer").freq == pd.offsets.BusinessDay():
        return "Daily"
    # Daily market schedules also skip holidays, often next to a weekend.
    if index.day_of_week.max() < 5 and gaps.median() == 1 and gaps.max() <= 5 and gaps.sum() >= 7:
        return "Daily"
    if gaps.eq(7).all():
        return "Weekly"
    months = np.diff(index.to_period("M").asi8)
    if (months == months[0]).all() and (index.is_month_end.all() or index.day.nunique() == 1):
        return {1: "Monthly", 3: "Quarterly", 12: "Annual"}.get(months[0], "")
    return ""


def missing_periods(index, frequency):
    """Flag intervening weekdays or empty calendar periods without assuming a holiday calendar."""
    if not frequency:
        return 0
    if frequency == "Daily":
        days = index.to_numpy(dtype="datetime64[D]")
        skipped = np.busday_count(days[:-1] + np.timedelta64(1, "D"), days[1:])
        return int(skipped.sum())
    return int(np.maximum(np.diff(index.to_period(PERIOD[frequency]).asi8) - 1, 0).sum())


def has_gaps(index, frequency):
    return missing_periods(index, frequency) > 0


def clean(file, pos, unit=None, date_format=None, decimal=None):
    """Drop invalid rows before comparing duplicates, so a blank can never replace a quote."""
    unit = (unit or "").strip()
    unit = {"percent": "%", "bp": "bp", "bps": "bp", "decimal": "decimal"}.get(unit.lower(), unit)
    dates = _dates(file.raw[file.date], date_format)
    text = file.raw[pos]
    values = _numbers(text.str.removesuffix("%").str.strip(), decimal)
    missing = text.str.lower().isin(MISSING)
    valid = dates.notna() & np.isfinite(values)
    percent = text[valid].str.endswith("%")
    if percent.any():
        if not unit and not percent.all():
            raise ValueError("Only some quotes have a percent sign. Confirm the unit of this series.")
        if unit and unit != "%":
            raise ValueError("Percent signs require the % unit.")
        unit = "%"
    rows = pd.DataFrame({"date": dates[valid], "value": values[valid]})
    name = file.labels[pos]
    if rows.empty:
        raise ValueError(f"{file.name} · {name} has no finite quotes with valid dates.")
    conflict = rows.groupby("date").value.transform("nunique").gt(1)
    if conflict.any():
        day = rows.date[conflict].iloc[0]
        numbers = ", ".join(map(str, rows.index[rows.date == day]))
        raise ValueError(f"{file.name} · {name}. Conflicting values on {day:%Y-%m-%d} in rows "
                         f"{numbers}. Resolve them in the source.")
    quotes = rows.drop_duplicates("date").set_index("date").value.sort_index().rename(name)
    quotes.attrs.update(unit=unit or AS_QUOTED, frequency=_frequency(quotes.index), source=file.name)
    counts = {"blank rows": file.blanks, "invalid dates": dates.isna().sum(),
              "missing quotes": (dates.notna() & missing).sum(),
              "invalid numbers": (dates.notna() & ~missing & ~valid).sum(),
              "identical duplicates": len(rows) - len(quotes)}
    excluded = " · ".join(f"{reason} {n}" for reason, n in counts.items() if n)
    return quotes, f"Excluded · {excluded}" if excluded else ""


def date_span(series, start, end):
    """Keep both endpoints and the original quotes, without filling gaps."""
    selected = series.loc[pd.Timestamp(start):pd.Timestamp(end)]
    selected.attrs.setdefault("source_frequency", series.attrs["frequency"])
    if not series.attrs.get("declared_frequency"):
        selected.attrs["frequency"] = _frequency(selected.index)
    return selected


def asof_quotes(file, pos, unit, asof, date_format=None, decimal=None):
    """Partition rows before interpreting numbers or resolving duplicate observations."""
    if pos not in file.labels:
        raise ValueError(f"{file.name} · missing column {pos}.")
    dates = _dates(file.raw[file.date], date_format, asof)
    published = dates if file.publication is None else _dates(file.raw[file.publication], date_format, asof)
    known = dates.notna() & published.notna()
    before = known if asof is None else known & (dates <= asof) & (published <= asof)
    history = replace(file, raw=file.raw.loc[before])
    quotes, note = clean(history, pos, unit, date_format, decimal)
    columns = [file.date, pos] + ([] if file.publication is None else [file.publication])
    quotes.attrs["digest"] = sha256(history.raw[columns].to_csv(index=False).encode()).hexdigest()
    quotes.attrs["excluded"] = len(history.raw) + file.blanks + (~known).sum() - len(quotes)
    later = quotes.iloc[:0]
    if asof is not None and (after := known & (dates > asof)).any():
        try:
            later, _ = clean(replace(file, raw=file.raw.loc[after]), pos, unit, date_format, decimal)
        except ValueError as exc:
            later.attrs["warning"] = f"Later observations unavailable · {file.name} · {exc}"
    return quotes, later, note


def source_frequency(index):
    """Suggest the source schedule while keeping holiday and missing-period checks separate."""
    frequency = _frequency(index)
    if frequency or len(index) < 3:
        return frequency
    median = index.to_series().diff().dt.days.median()
    if median == 1:
        return "Daily"
    if median == 7 and index.to_period("W-FRI").is_unique:
        return "Weekly"
    return ""


def regular(index, frequency):
    if not frequency or len(index) < 2:
        return False
    if frequency == "Daily":
        return not has_gaps(index, frequency)
    return bool((np.diff(index.to_period(PERIOD[frequency]).asi8) == 1).all())


def instrument(label, market):
    """Suggest metadata from explicit tenors and standard rate series identifiers."""
    name = label.upper()
    rate = re.fullmatch(r"(DGS|DFII|ECB)(\d+)(MO|Y)?A?", name)
    tenors = [float(t) / (12 if u == "M" else 1)
              for t, u in re.findall(r"(\d+(?:\.\d+)?)\s*([MY])", name)]
    result = {"Unit": "%" if rate else ""}
    if market in ("Yield curve", "Sovereign CDS"):
        years = tenors[-1] if len(tenors) == 1 else np.nan
        if rate:
            years = float(rate[2]) / (12 if rate[3] == "MO" else 1)
        result["Maturity"] = years
        if market == "Yield curve" and rate:
            result["Currency"] = "EUR" if rate[1] == "ECB" else "USD"
            result["Curve"] = rate[1]
    elif market == "Volatility surface":
        result["Expiry"], result["Underlying"] = tenors if len(tenors) == 2 else (np.nan, np.nan)
    elif market == "Swap forwards":
        result["Start"], result["End"] = np.nan, np.nan
    elif market in ("FX", "Commodities"):
        result["Direction"] = "As quoted"
    return result


def coordinates(meta, market):
    """Validate labels, comparability and a one-to-one mapping to ordered coordinates."""
    if len(meta) < 2 or not meta.index.is_unique or not all(meta.index):
        raise ValueError("Select at least two instruments with distinct nonempty labels.")
    if meta.duplicated(["File", "Column"]).any():
        raise ValueError("Each source column may appear only once.")
    missing = meta.index[meta.Unit.fillna("").str.strip().eq("")]
    if len(missing):
        raise ValueError("Specify the quote unit for " + ", ".join(missing) + ".")
    if market == "Sovereign CDS":
        if meta.Maturity.nunique() != 1 or not np.isfinite(meta.Maturity).all() or meta.Maturity.min() <= 0:
            raise ValueError("Specify one common positive CDS maturity in years.")
        return meta
    axes = {"Yield curve": ["Maturity"], "Swap forwards": ["Start", "End"],
            "Volatility surface": ["Expiry", "Underlying"]}.get(market)
    if not axes:
        return meta
    invalid = (~np.isfinite(meta[axes]) | (meta[axes] < 0)).any(axis=1) | meta.duplicated(axes, keep=False)
    if market == "Swap forwards":
        invalid |= meta.End <= meta.Start
    if invalid.any():
        raise ValueError("Check missing, invalid or duplicate coordinates for " + ", ".join(meta.index[invalid]) + ".")
    meta = meta.sort_values(axes)
    if market == "Swap forwards" and not np.allclose(meta.Start.iloc[1:], meta.End.iloc[:-1]):
        raise ValueError("Supply consecutive forward intervals with matching end and start tenors.")
    return meta


def common_quotes(quotes, weekly=False):
    """Intersect first, then select actual common dates, never synthetic week-end labels."""
    frame = pd.concat(quotes, axis=1, join="inner").sort_index()
    if weekly:
        frame = frame.loc[~pd.DatetimeIndex(frame.index).to_period("W-FRI").duplicated(keep="last")]
    return frame


def transform(levels, later, meta, market, base=None):
    """Fit quote scales on the eligible history and freeze them for later dates."""
    meta = meta.copy()
    if levels.empty:
        raise ValueError("The selected series have no common dates by the cutoff.")
    if market in ("Yield curve", "Swap forwards", "Sovereign CDS"):
        bad = meta.index[~meta.Unit.isin(FACTORS)]
        if len(bad):
            raise ValueError("Use %, bp or decimal for " + ", ".join(bad) + ".")
        scale, unit = meta.Unit.map(FACTORS), "bp"
    else:
        scale, unit = pd.Series(1., index=meta.index), meta.Unit.iloc[0]
        if base is None and meta.Unit.nunique() != 1:
            raise ValueError("Incompatible quote units · " + ", ".join(meta.index + " (" + meta.Unit + ")"))
    if "Direction" in meta:
        inverted = meta.index[meta.Direction.eq("Reciprocal")]
        required = meta.index if base is not None else inverted
        bad = levels[required].min() <= 0
        if bad.any():
            raise ValueError("Positive quotes required for " + ", ".join(bad.index[bad]) + ".")
        later = later.loc[later[required].gt(0).all(axis=1)].copy()
        levels = levels.copy()
        if base is not None:
            if base not in levels.index:
                raise ValueError("Choose a common sampled observation for the base date.")
            meta["Base"] = levels.loc[base]
        for frame in (levels, later):
            frame[inverted] = 1 / frame[inverted]
        if base is not None:
            scale, unit = 1 / levels.loc[base], "dimensionless"
    meta["Scale"] = scale
    if unit == "bp":
        def convert(frame):
            return pd.DataFrame({k: frame[k].map(lambda v: float(Decimal(str(v)) * int(f)))
                                 for k, f in scale.items()}, index=frame.index, dtype=float)
        return convert(levels), convert(later), meta, unit
    return levels.mul(scale), later.mul(scale), meta, unit


def spread(x, y):
    """Subtract comparable quotes on common dates without shortening either history."""
    a, b = x.attrs["unit"], y.attrs["unit"]
    if AS_QUOTED in (a, b):
        raise ValueError("Declare the units for X and Y before subtracting.")
    rates = a in FACTORS and b in FACTORS
    if not rates and a != b:
        raise ValueError("Choose two rates or two series in the same unit.")
    # A short window can obscure a known conflict between the original schedules.
    fx, fy = (s.attrs["frequency"] or s.attrs.get("source_frequency") for s in (x, y))
    if fx and fy and fx != fy:
        raise ValueError(f"Incompatible frequencies. X is {fx.lower()} and Y is {fy.lower()}.")
    left, right = x.name, y.name
    if left == right:
        if x.attrs["source"] == y.attrs["source"]:
            raise ValueError("Choose two distinct series.")
        left, right = (f"{s.name} ({s.attrs['source']})" for s in (x, y))
    dates = x.index.intersection(y.index)
    if dates.empty:
        raise ValueError("The selected series have no common dates.")
    # Convert quoted decimals before subtraction to preserve exact equal moves in bp.
    mx, my = FACTORS.get(a, 1), FACTORS.get(b, 1)
    values = [float(Decimal(str(u)) * mx - Decimal(str(v)) * my)
              for u, v in zip(x.loc[dates], y.loc[dates])]
    if not np.isfinite(values).all():
        raise ValueError("The spread exceeds the numeric range. Check the quotes and units.")
    result = pd.Series(values, index=dates, name=f"{left} − {right} spread")
    result.attrs.update(unit="bp" if rates else a, frequency=_frequency(dates))
    return result
