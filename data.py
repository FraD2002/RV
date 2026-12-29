"""Read local time series and bond cross-sections, align dates and convert quotes."""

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


def _csv_rows(content):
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
    return pd.DataFrame.from_dict(records, orient="index"), first, blanks


def parse_csv(content, name):
    """Identify numeric columns without imposing a decimal convention on the file."""
    raw, first, blanks = _csv_rows(content)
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


BOND_REQUIRED = ("quote_date", "issue_id", "settlement_date", "maturity_date", "coupon_pct", "frequency")
_BOND_FLAGS = ("inflation_linked", "floating_rate", "callable", "stripped", "amortising")
_BOND_ALIASES = {
    "quote_date": "date trade_date observation_date valuation_date pricing_date as_of",
    "issue_id": "id isin cusip security_id bond_id identifier",
    "settlement_date": "settlement settle_date settle",
    "maturity_date": "maturity redemption_date mat_date",
    "coupon_pct": "coupon coupon_rate coupon_percent annual_coupon_pct cpn",
    "frequency": "coupon_frequency payments_per_year coupons_per_year freq",
    "price": "market_price px_last", "dirty_price": "dirty full_price price_dirty",
    "clean_price": "clean price_clean flat_price", "accrued": "accrued_interest ai",
    "issuer": "issuer_name", "currency": "ccy", "market": "market_convention convention",
    "available_date": "availability_date publication_date release_date published",
    "issue_date": "original_issue_date issuance_date",
    "amount_outstanding_bn": "outstanding_bn amount_outstanding_billions",
    "price_variance": "relative_price_variance", "quote_precision": "price_precision",
    "instrument_type": "type bond_type security_type", "dated_date": "accrual_start_date",
    "first_coupon_date": "first_coupon", "last_coupon_date": "penultimate_coupon_date",
    "ex_coupon_date": "ex_date", "day_count": "day_count_convention",
    "payment_adjustment": "payment_convention", "inflation_linked": "index_linked tips",
    "floating_rate": "floating floater", "callable": "is_callable", "stripped": "strip",
    "amortising": "amortizing",
}


def bond_csv(content):
    """Read the long table as text so identifiers and repeated quote dates survive."""
    rows, header, _ = _csv_rows(content)
    names = [re.sub(r"[^a-z0-9]+", "_", s.lower().replace("%", "_pct")).strip("_") for s in header]
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("Provide distinct, nonempty bond column names.")
    if len(rows) == 1:
        raise ValueError("No bond quotes below the header.")
    return rows.iloc[1:].set_axis(names, axis=1)


def bond_fields(columns):
    """Return all plausible matches so the analyst can resolve ambiguous columns."""
    aliases = {name.replace("_", ""): key for key, names in _BOND_ALIASES.items()
               for name in (key, *names.split())}
    fields = {}
    for column in columns:
        key = column if column.startswith("deliverable_") else aliases.get(column.replace("_", ""))
        if key:
            fields.setdefault(key, []).append(column)
    return fields


def bond_dates(values, required=True):
    dates = pd.to_datetime(values, format="%Y-%m-%d", errors="coerce")
    invalid = dates.isna() & (required | values.notna())
    if invalid.any():
        raise ValueError(f"Supply ISO dates (YYYY-MM-DD) for {values.name}. Check row {values[invalid].index[0]}.")
    return dates


def bond_market(rows, issuer, currency, market):
    """Validate a single market across all included dates, before splitting by date."""
    def single(field, default):
        if field not in rows:
            return default
        values = rows[field].str.upper()
        if values.nunique(dropna=False) != 1 or values.str.lower().isin(MISSING).any() or values.isna().any():
            raise ValueError(f"Provide one common {field} for the selected bonds.")
        return rows[field].iloc[0]

    issuer = single("issuer", issuer)
    currency = (single("currency", currency) or "").upper()
    convention = (single("market", market) or "").lower()
    markets = {"US Treasury": ("USD", ("us treasury", "us", "usa", "ust", "us treasuries")),
               "German federal": ("EUR", ("german federal", "germany", "german", "de", "bund"))}
    if market is None:
        market = next((name for name, (_, aliases) in markets.items() if convention in aliases), None)
    if market in markets:
        issuer = issuer or market
        currency = currency or markets[market][0]
    if market not in markets or convention not in markets[market][1] or currency != markets[market][0]:
        raise ValueError("Check the market convention and currency. Use USD for US Treasury or EUR for German federal.")
    return issuer, currency, market


def normalize_bonds(frame, mapping, issuer, currency, market):
    """Normalize mapped point-in-time quotes. No inferred price basis or settlement dates."""
    mapping = {key: column for key, column in mapping.items() if column}
    missing = [key for key in BOND_REQUIRED if key not in mapping]
    if missing:
        raise ValueError("Specify the bond fields " + ", ".join(missing) + ".")
    if not {"dirty_price", "clean_price"}.intersection(mapping):
        raise ValueError("Specify whether the quoted price is clean or dirty.")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Map each bond column only once.")
    rows = frame[list(mapping.values())].set_axis(list(mapping), axis=1).copy()
    rows["issuer"], rows["currency"], rows["market"] = bond_market(rows, issuer, currency, market)
    if rows.issue_id.isna().any() or rows.issue_id.str.lower().isin(MISSING).any():
        raise ValueError("Supply an identifier for every bond.")
    for key in rows:
        if key in ("issue_id", "market", "issuer", "currency"):
            continue
        values = rows[key].mask(rows[key].str.lower().isin(MISSING))
        if key.endswith("_date"):
            rows[key] = bond_dates(values, key in ("quote_date", "available_date"))
            continue
        if key in ("instrument_type", "day_count", "payment_adjustment"):
            rows[key] = values
            continue
        if key in _BOND_FLAGS or key.startswith("deliverable_"):
            values = values.str.lower().replace("unknown", np.nan)
            numbers = values.map({"1": 1, "1.0": 1, "true": 1, "yes": 1, "y": 1,
                                  "0": 0, "0.0": 0, "false": 0, "no": 0, "n": 0})
        else:
            if key == "coupon_pct":
                values = values.str.removesuffix("%")
            numbers = pd.to_numeric(values.str.replace(",", ".", regex=False), errors="coerce")
        invalid = values.notna() & ~np.isfinite(numbers)
        if invalid.any():
            raise ValueError(f"Check {key} for issue {rows.issue_id[invalid].iloc[0]}.")
        rows[key] = numbers
    if "available_date" not in rows:
        rows["available_date"] = rows.quote_date
    elif (rows.available_date < rows.quote_date).any():
        raise ValueError("A quote cannot be available before its quote date.")
    rows = rows.drop_duplicates()
    conflicts = rows.duplicated(["quote_date", "issue_id"])
    if conflicts.any():
        row = rows[conflicts].iloc[0]
        raise ValueError(f"Conflicting quotes or terms for {row.issue_id} on {row.quote_date:%Y-%m-%d}.")
    return rows.reset_index(drop=True)


def bond_history(frame, mapping, issuer, currency, market, start=None, asof=None):
    """Split before inspecting terms or prices. A later release cannot revise the entry sample."""
    dates = bond_dates(frame[mapping["quote_date"]])
    eligible = dates <= asof if asof is not None else dates.notna()
    if start:
        eligible &= dates >= pd.Timestamp(start)
    if "available_date" in mapping:
        published = bond_dates(frame.loc[eligible, mapping["available_date"]])
        if asof is not None:
            eligible.loc[eligible] = published <= asof
        elif not published.empty:
            asof = max(dates.max(), published.max())
    if asof is None:
        asof = dates.max()
    if not eligible.any():
        raise ValueError("No bond quotes available in the selected period.")
    raw = frame.loc[eligible, list(mapping.values())].set_axis(list(mapping), axis=1)
    # A basket first published after the cutoff cannot change the historical specification.
    raw = raw.drop(columns=[key for key in raw if key.startswith("deliverable_")
                            and raw[key].str.lower().isin(MISSING).all()])
    terms = bond_market(raw, issuer, currency, market)
    digest = sha256(raw.to_csv(index=False).encode()).hexdigest()

    def sections(mask):
        if not mask.any():
            return {}
        subset = frame.loc[mask]
        try:
            rows = normalize_bonds(subset, mapping, *terms)
            if not rows.issuer.str.casefold().eq(terms[0].casefold()).all():
                raise ValueError("Check the issuer.")
            return dict(iter(rows.groupby("quote_date")))
        except ValueError:
            # Isolate a bad date without rejecting the rest of the history.
            result = {}
            for day, group in subset.groupby(dates[mask]):
                try:
                    rows = normalize_bonds(group, mapping, *terms)
                    if rows.issuer.iloc[0].casefold() != terms[0].casefold():
                        raise ValueError("The issuer differs from the original market.")
                    result[day] = rows
                except ValueError as exc:
                    result[day] = str(exc)
            return result

    return dict(history=sections(eligible), future=sections(dates > asof), asof=asof, digest=digest,
                fields=list(raw), issuer=terms[0], currency=terms[1], market=terms[2])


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


def asof_quotes(file, pos, unit, asof, date_format=None, decimal=None, *, start=None):
    """Partition rows before interpreting numbers or resolving duplicate observations."""
    if pos not in file.labels:
        raise ValueError(f"{file.name} · missing column {pos}.")
    dates = _dates(file.raw[file.date], date_format, asof)
    published = dates if file.publication is None else _dates(file.raw[file.publication], date_format, asof)
    known = dates.notna() & published.notna()
    available = known if asof is None else known & (dates <= asof) & (published <= asof)
    eligible = available if start is None else available & (dates >= pd.Timestamp(start))
    if not eligible.any():
        raise ValueError("No quotes available in the selected period.")
    history = replace(file, raw=file.raw.loc[eligible])
    quotes, note = clean(history, pos, unit, date_format, decimal)
    # A short interval can obscure the source cadence. Use only its available calendar as a fallback.
    frequency = source_frequency(quotes.index)
    if not frequency and start is not None:
        calendar = dates[available & ~file.raw[pos].str.lower().isin(MISSING)]
        frequency = source_frequency(pd.DatetimeIndex(calendar.unique()).sort_values())
    quotes.attrs["source_frequency"] = frequency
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
    if len(meta) < 2:
        raise ValueError("Select at least two comparable series for PCA.")
    invalid = meta.index.duplicated(keep=False) | (meta.index == "")
    if invalid.any():
        raise ValueError("Use distinct nonempty labels for " + ", ".join(meta.Column[invalid]) + ".")
    if meta.duplicated(["File", "Column"]).any():
        raise ValueError("Each source column may appear only once.")
    missing = meta.index[meta.Unit.fillna("").str.strip().eq("")]
    if len(missing):
        raise ValueError("Specify the quote unit for " + ", ".join(missing) + ".")
    if market == "Sovereign CDS":
        if meta.Maturity.nunique() != 1 or not np.isfinite(meta.Maturity).all() or meta.Maturity.min() <= 0:
            raise ValueError("Specify a common positive CDS maturity in years for " + ", ".join(meta.index) + ".")
        return meta
    if "Direction" in meta:
        bad = meta.index[~meta.Direction.isin(["As quoted", "Reciprocal"])]
        if len(bad):
            raise ValueError("Check the quote direction for " + ", ".join(bad) + ".")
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
        raise ValueError("Supply consecutive forward intervals for " + ", ".join(meta.index) + ".")
    return meta


def common_quotes(quotes, weekly=False):
    """Intersect first, then select actual common dates, never synthetic week-end labels."""
    frame = pd.concat(quotes, axis=1, join="inner").sort_index()
    if weekly:
        frame = frame.loc[~pd.DatetimeIndex(frame.index).to_period("W-FRI").duplicated(keep="last")]
    return frame


def analysis_unit(meta, market, rebase=False):
    """Check comparable quote units before asking for dates or computing scales."""
    if market in ("Yield curve", "Swap forwards", "Sovereign CDS"):
        bad = meta.index[~meta.Unit.isin(FACTORS)]
        if len(bad):
            raise ValueError("Use %, bp or decimal for " + ", ".join(bad) + ".")
        return "bp"
    if rebase:
        return "dimensionless"
    if meta.Unit.nunique() != 1:
        raise ValueError("Incompatible quote units · " + ", ".join(meta.index + " (" + meta.Unit + ")"))
    return meta.Unit.iloc[0]


def transform(levels, later, meta, market, base=None):
    """Fit quote scales on the eligible history and freeze them for later dates."""
    meta = meta.copy()
    if levels.empty:
        raise ValueError("The selected series have no common dates by the cutoff.")
    unit = analysis_unit(meta, market, base is not None)
    scale = meta.Unit.map(FACTORS) if unit == "bp" else pd.Series(1., index=meta.index)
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
            scale = 1 / levels.loc[base]
    meta["Scale"] = scale
    if unit == "bp":
        def convert(frame):
            return pd.DataFrame({k: frame[k].map(lambda v: float(Decimal(str(v)) * int(f)))
                                 for k, f in scale.items()}, index=frame.index, dtype=float)
        return convert(levels), convert(later), meta, unit
    return levels.mul(scale), later.mul(scale), meta, unit
