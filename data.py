"""Read raw exports without changing them. Align only the selected quotes."""

import csv
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
import re
from typing import cast

import numpy as np
import pandas as pd
from pandas.util import hash_pandas_object


RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
FACTORS = {"bp": 1, "percent": 100, "decimal": 10000}
MISSING = {"", "na", "n/a", "#n/a", "nan", "null", "none", "-", "--", "."}
DATE = re.compile(r"(?:\d{1,4}[-./]\d{1,2}[-./]\d{1,4}|\d{8})")


def local_files():
    files = RAW_DIR.iterdir() if RAW_DIR.is_dir() else ()
    return sorted((p.name for p in files if p.suffix.lower() == ".csv"
                   and p.is_file() and not p.is_symlink()), key=str.casefold)


def read_local(name):
    path = RAW_DIR / name
    if (path.name != name or path.suffix.lower() != ".csv" or path.is_symlink()
            or path.resolve().parent != RAW_DIR.resolve()):
        raise ValueError(f"Choose a CSV directly inside {RAW_DIR}.")
    return path.read_bytes()


@dataclass
class CSVFile:
    """Raw row numbers and zero-based column positions survive parsing and renaming."""
    name: str
    digest: str
    raw: pd.DataFrame
    dates: pd.Series
    values: pd.DataFrame
    labels: dict
    settings: dict
    issues: dict

    def position(self, column):
        if isinstance(column, int) and column in self.labels:
            return column
        matches = [pos for pos, label in self.labels.items() if label == column]
        if len(matches) == 1:
            return matches[0]
        raise ValueError(f"Choose a unique column in {self.name} by position or name from {list(self.labels.values())}.")


def _delimiter(sample):
    """Prefer a consistent split that isolates dates, including beside decimal commas."""
    def score(sep):
        rows = [r for r in csv.reader(sample, delimiter=sep) if r]
        dates = sum(any(DATE.fullmatch(v.strip()) for v in row) for row in rows)
        widths = {len(row) for row in rows}
        return dates, len(widths) == 1, min(widths, default=0)

    return max(",;\t|", key=score)


def _records(text, delimiter, skip):
    stream = StringIO(text, newline="")
    for _ in range(skip):
        stream.readline()
    if not delimiter:
        offset = stream.tell()
        delimiter = _delimiter(stream.readlines(4096))
        stream.seek(offset)
    reader = csv.reader(stream, delimiter=delimiter, strict=True)
    records = {}
    number = skip + 1
    try:
        for row in reader:
            if row and any(v.strip() for v in row):
                records[number] = row
            number = skip + reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"Check quotes at row {skip + reader.line_num}. {exc}") from exc
    if not records:
        raise ValueError("No rows found. Check the file and skipped lines.")
    width = len(next(iter(records.values())))
    for number, row in records.items():
        if len(row) != width:
            raise ValueError(f"Row {number} has {len(row)} fields, expected {width}. "
                             "Check delimiter, quotes and skipped metadata.")
    return pd.DataFrame.from_dict(records, orient="index").rename_axis("Row"), delimiter


def _dates(column, choice):
    text = column.str.strip().str.replace(r"[./]", "-", regex=True)
    iso = "%Y%m%d" if text.str.fullmatch(r"\d{8}").any() else "%Y-%m-%d"
    formats = {"ISO": iso, "Day first": "%d-%m-%Y", "Month first": "%m-%d-%Y"}
    if choice:
        return pd.to_datetime(text, format=formats[choice], errors="coerce"), choice, ""
    parsed = {k: pd.to_datetime(text, format=f, errors="coerce") for k, f in formats.items()}
    best = max(parsed, key=lambda k: parsed[k].count())
    day, month = parsed["Day first"], parsed["Month first"]
    issue = ""
    if best != "ISO" and day.count() == month.count() and not day.equals(month):
        issue = "Ambiguous dates. Preview uses day first. Select a date format to confirm."
    return parsed[best], best, issue


def _numbers(column, decimal, thousands):
    text = column.str.strip()
    issue = ""
    if decimal is None:
        # A single group of three digits may be either a fraction or a thousands group.
        evidence = text.str.extract(r"([.,])\d+(?:[Ee][+-]?\d+)?$", expand=False).dropna()
        grouped = text.str.fullmatch(r"[+-]?[1-9]\d{0,2}[.,]\d{3}")
        strong = set(evidence[~grouped.loc[evidence.index]])
        if thousands is None:
            marks = text.str.extract(r"^[+-]?\d{1,3}([.,])\d{3}(?:\1\d{3})+$", expand=False)
            thousands = next((mark for mark in ",." if marks.eq(mark).any()), None)
        if thousands in (",", "."):
            decimal = "." if thousands == "," else ","
        elif len(strong) == 1:
            decimal = strong.pop()
        else:
            decimal = "," if set(evidence) == {","} else "."
            if len(evidence):
                issue = f"Ambiguous numbers. Preview uses decimal {decimal!r}. Select separators to confirm."
    if thousands == decimal:
        raise ValueError("Decimal and thousands separators must differ.")
    other = "," if decimal == "." else "."
    if thousands is None and (text.str.contains(other, regex=False) & text.str.contains(decimal, regex=False)).any():
        thousands = other
    if thousands:
        pattern = rf"[+-]?\d{{1,3}}(?:{re.escape(thousands)}\d{{3}})+(?:{re.escape(decimal)}\d+)?"
        grouped = text.str.fullmatch(pattern)
        text = text.mask(grouped, text.str.replace(thousands, "", regex=False))
    if decimal == ",":
        text = text.mask(text.str.contains(".", regex=False)).str.replace(",", ".", regex=False)
    return pd.to_numeric(text, errors="coerce").astype(float), issue


def parse_csv(source, name=None, *, delimiter=None, header=None, date_column=None, date_format=None,
              decimal=None, thousands=None, skip=0, encoding="utf-8-sig", parse_values=True):
    """Keep raw fields for selection. A full numerical preview can include ambiguous values."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        name, source = name or path.name, path.read_bytes()
    if isinstance(source, (BytesIO, StringIO)):
        name = name or getattr(source, "name", None)
        source = source.getvalue()
    if isinstance(source, str):
        source = source.encode(encoding)
    raw, sep = _records(source.decode(encoding), delimiter, skip)
    if date_column is None:
        date_column = raw.apply(lambda column: column.str.strip().str.fullmatch(DATE.pattern).sum()).idxmax()
    if date_column not in raw:
        raise ValueError("Select an existing date column.")
    if header is None:
        header = not bool(re.fullmatch(r"[\d./-]+", raw.iloc[0, date_column].strip()))
    headings = raw.iloc[0].str.strip() if header else {}
    if header:
        raw = raw.iloc[1:]
    if raw.empty:
        raise ValueError("No data rows. Check header and skipped lines.")
    dates, fmt, warning = _dates(raw[date_column], date_format)
    issues = {date_column: warning} if warning else {}
    labels, values = {}, {}
    for i, pos in enumerate(raw.columns.drop(date_column), 1):
        label = headings.get(pos) or f"Series {i}"
        labels[pos] = label if label not in labels.values() else f"{label} ({i})"
        if parse_values:
            values[pos], warning = _numbers(raw[pos], decimal, thousands)
            if warning:
                issues[pos] = warning
    settings = dict(delimiter=sep, header=header, date_column=date_column, date_format=fmt,
                    decimal=decimal, skip=skip, encoding=encoding, thousands=thousands)
    return CSVFile(name or "CSV", sha256(source).hexdigest(), raw, dates, pd.DataFrame(values),
                   labels, settings, issues)


def read_calendar(source):
    parsed = source if isinstance(source, CSVFile) else parse_csv(source, parse_values=False)
    pos = parsed.settings["date_column"]
    if pos in parsed.issues:
        raise ValueError(parsed.issues[pos])
    return _calendar(parsed.dates)


def _calendar(sessions):
    dates = pd.DatetimeIndex(sessions)
    if dates.empty or dates.hasnans or not dates.equals(dates.normalize()):
        raise ValueError("Use a nonempty calendar with valid dates and no times.")
    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("Calendar dates must be sorted and unique.")
    return dates


def check_grid(series):
    """One step advances to the next agreed observation date."""
    index = series.index
    if series.attrs.get("incomplete"):
        raise ValueError("Incomplete series for the requested period.")
    if not index.is_monotonic_increasing or not index.is_unique:
        raise ValueError("Dates are duplicated or out of order.")
    if pd.api.types.is_numeric_dtype(index) and not np.all(np.diff(index) == 1):
        raise ValueError("Irregular observation intervals.")
    if isinstance(index, pd.DatetimeIndex) and len(index) and "sessions" in series.attrs:
        sessions = pd.DatetimeIndex(series.attrs["sessions"])
        expected = sessions[(sessions >= index[0]) & (sessions <= index[-1])]
        if not index.equals(expected):
            raise ValueError("Check for missing or unexpected observation dates.")
    if not np.isfinite(series.to_numpy(dtype=float)).all():
        raise ValueError("Missing or non-finite values.")


def series_key(series):
    """Bind results to the selected values, dates and quote definition."""
    hashes = cast(Callable, hash_pandas_object)(series)
    digest = sha256(hashes.to_numpy().tobytes())
    digest.update(repr((series.name, series.attrs)).encode())
    return digest.hexdigest()


def _leg(source, column):
    if isinstance(source, pd.DataFrame):
        quote = source.get(column)
        if not isinstance(quote, pd.Series):
            raise ValueError(f"Select an existing, unique DataFrame column. Check {column!r}.")
        dates = pd.to_datetime(source.index, errors="coerce")
        if not dates.equals(dates.normalize()):
            raise ValueError("Daily dates without times are required.")
        raw = quote.astype("string").fillna("").to_numpy()
        values = pd.to_numeric(quote, errors="coerce").to_numpy(dtype=float)
        leg = pd.DataFrame(dict(date=dates, raw=raw, value=values, original_date=source.index))
        leg.index += 1
        identity = (series_key(quote), source.columns.get_loc(column))
        return leg, str(column), str(source.attrs.get("source") or "DataFrame"), identity
    pos = source.position(column)
    date_pos = source.settings["date_column"]
    for key in (date_pos, pos):
        if key in source.issues:
            raise ValueError(f"{source.name} · column {key+1}. {source.issues[key]}")
    if pos not in source.values:
        values, issue = _numbers(source.raw[pos], source.settings["decimal"], source.settings["thousands"])
        if issue:
            raise ValueError(f"{source.name} · column {pos+1}. {issue}")
    else:
        values = source.values[pos]
    leg = pd.DataFrame(dict(date=source.dates, raw=source.raw[pos], value=values,
                            original_date=source.raw[date_pos]))
    return leg, source.labels[pos], source.name, (source.digest, pos)


def _clean(leg, name, file, factor, details):
    def flag(mask, reason, fix, field="raw"):
        rows = leg.loc[mask]
        if len(rows):
            details.append(pd.DataFrame({"File": file, "Column": name, "Row": rows.index,
                                         "Date": rows.date, "Value": rows[field].astype(str),
                                         "Reason": reason, "Action": fix}))

    flag(leg.date.isna(), "Invalid date", "Correct date or format", "original_date")
    missing = leg.raw.str.strip().str.lower().isin(MISSING)
    flag(missing, "Missing quote", "Check the source")
    flag(~missing & leg.value.isna(), "Malformed quote", "Check the number separators")
    leg["value"] *= factor
    flag(np.isinf(leg.value), "Infinite quote", "Supply a finite value")
    leg.loc[~np.isfinite(leg.value), "value"] = np.nan
    duplicate = leg.date.notna() & leg.date.duplicated(keep="last")
    conflicts = leg.groupby("date").value.transform("nunique", dropna=False) > 1
    flag(duplicate & conflicts, "Conflicting duplicate", "Last original row kept")
    flag(duplicate & ~conflicts, "Duplicate", "Last original row kept")
    return leg.loc[~duplicate & leg.date.notna()].sort_values("date").set_index("date")


def _flags(series):
    stale = series.diff().eq(0).rolling(5).sum().eq(5)
    reference = series.abs().shift().rolling(20, min_periods=5).median()
    ratio = series.abs() / reference.clip(lower=1)
    suspect = (series.abs() > 5000) | (ratio > 20) | ((reference >= 20) & (ratio < .05))
    return list(series.index[stale]), list(series.index[suspect])


def _frequency(offset):
    """Match equivalent schedules, including quarter starts and quarter ends."""
    code = offset.rule_code.split("-")[0]
    if code in ("D", "B"):
        return ("days", offset.n)
    if code.startswith(("M", "BM", "Q", "BQ", "Y", "BY")):
        months = 12 if "Y" in code else 3 if "Q" in code else 1
        return ("months", offset.n * months)
    return (code, offset.n)


def _check_frequency(dates, report, calendar=None):
    gaps = [d.to_series().diff().dt.days.dropna() for d in dates]
    spacing = report["spacing"] = tuple(g.median() if len(g) >= 2 else None for g in gaps)
    observed = [gap for gap in spacing if gap is not None]
    if len(observed) == 2 and max(observed) >= 2 * min(observed):
        report["warning"] = "Typical date gaps differ. Check the original sampling frequencies."

    # Compare regular schedules and check for entirely disjoint ranges of elapsed days.
    schedules = dates if calendar is None else [*dates, calendar]
    regular = [pd.DatetimeIndex(d, freq="infer").freq for d in schedules if len(d) >= 3]
    frequencies = {_frequency(freq) for freq in regular if freq}
    disjoint = (all(len(g) >= 3 for g in gaps)
                and max(g.min() for g in gaps) > min(g.max() for g in gaps))
    if len(frequencies) > 1 or disjoint:
        report["issues"].append("Incompatible sampling frequencies. Choose series and expected dates at the same frequency.")


def _overlap(legs, start, end, report):
    first = max(s.first_valid_index() for s in legs)
    last = min(s.last_valid_index() for s in legs)
    first = max(first, pd.Timestamp(start)) if start is not None else first
    last = min(last, pd.Timestamp(end)) if end is not None else last
    report["interval"] = (first, last)
    aligned = pd.concat(dict(zip("XY", legs)), axis=1, sort=True)
    dates = pd.DatetimeIndex(aligned.index)
    report["earlier rows excluded"] = list(dates[dates < first])
    report["later rows excluded"] = list(dates[dates > last])
    if first > last:
        report["issues"].append("No overlap. Select series and dates with a shared history.")
    aligned = aligned.loc[first:last]
    if len(legs) == 1:
        report["counts"] = {"available": int(aligned.X.count()), "missing": int(aligned.X.isna().sum())}
    else:
        a, b = aligned.X.notna(), aligned.Y.notna()
        report["counts"] = {"both": int((a & b).sum()), "only X": int((a & ~b).sum()),
                            "only Y": int((~a & b).sum()), "neither": int((~a & ~b).sum())}
    report["incomplete rows excluded"] = list(aligned.index[aligned.isna().any(axis=1)])
    return aligned


def _align(legs, sessions, start, end, clock, confirmed, report):
    issues = report["issues"]
    if any(s.count() == 0 for s in legs):
        issues.append("Each series needs dated numeric quotes. Check the import settings and missing values.")
        return pd.DataFrame(columns=list("XY"[:len(legs)]), index=pd.DatetimeIndex([]), dtype=float), pd.DatetimeIndex([])
    aligned = _overlap(legs, start, end, report)
    first, last = report["interval"]
    joint = aligned.dropna()
    if sessions is not None:
        expected = _calendar(sessions)
        expected = expected[(expected >= first) & (expected <= last)]
    else:
        expected = aligned.index
    report["expected_count"] = len(expected)
    absent = "absent from both" if len(legs) == 2 else "Expected dates absent from the source"
    report[absent] = list(expected.difference(aligned.index))
    off_calendar = "off-calendar dates excluded" if clock == "session" else "off-calendar dates"
    report[off_calendar] = list(aligned.index.difference(expected))
    report["missing sessions"] = list(expected.difference(joint.index))
    for side, s in zip("XY", legs):
        report[f"{side} absent rows"] = list(aligned.index.difference(s.index))
        report[f"Series {side} missing values on recorded dates"] = list(expected.intersection(s.index[s.isna()]))
    dates = [s.dropna().index for _, s in aligned.items()]
    if clock == "session":
        if report["missing sessions"]:
            issues.append("Quotes are missing on expected dates. Check the data, supply an observation "
                          "calendar or choose a shorter complete period.")
        joint = joint.loc[joint.index.isin(expected)]
    elif clock == "common":
        expected = joint.index
        if not confirmed:
            issues.append("Inspect the gaps and confirm that each retained date represents one observation.")
    else:
        raise ValueError("Choose a calendar or use common observation dates.")
    gaps = joint.index.to_series().diff().dt.days
    report["gaps"] = gaps[gaps > 1].astype(int).rename("Calendar days since the previous observation")
    _check_frequency(dates, report, expected if clock == "session" else None)
    if joint.empty and not issues:
        issues.append("No complete observations. Check the selected dates and quotes.")
    return joint, expected


def load_pair(source, x, y=None, unit="bp", sessions=None, *, y_source=None, to_bp=False,
              start=None, end=None, clock=None, confirmed=True, return_report=False):
    """Normalize curve yields to bp. Preserve a supplied series unless conversion is requested."""
    def read(raw):
        return raw if isinstance(raw, (CSVFile, pd.DataFrame)) else parse_csv(raw, parse_values=False)

    if clock is None:
        clock = "common" if sessions is None else "session"
    if clock == "session" and sessions is None:
        raise ValueError("Supply the expected dates or use common observation dates.")
    if y is None and y_source is not None:
        raise ValueError("Select a second quote for the second file.")
    left = read(source)
    selected = [_leg(left, x)]
    if y is not None:
        selected.append(_leg(left if y_source is None else read(y_source), y))
        if selected[0][3] == selected[1][3]:
            raise ValueError("Choose two distinct series, including across identical files.")
    sides = "XY"[:len(selected)]
    names = [s[1] for s in selected]
    if len(set(names)) < len(names):
        names = [f"{side} · {name}" for side, name in zip(sides, names)]
    if isinstance(unit, str):
        unit = (unit,) * len(selected)
    elif isinstance(unit, dict):
        unit = tuple(unit.get(column) for column in (x, y) if column is not None)
    if (not isinstance(unit, (tuple, list)) or len(unit) != len(selected)
            or not all(isinstance(u, str) and u.strip() for u in unit)):
        raise ValueError("Specify a unit for each selected quote.")
    convert = y is not None or to_bp
    if convert and not all(u in FACTORS for u in unit):
        raise ValueError("To convert yields to bp, choose bp, percent or decimal for each yield.")
    output = "bp" if convert else unit[0]
    invalid = dict.fromkeys(file for raw, _, file, _ in selected if raw.date.isna().any())
    issues = [f"{file} has invalid dates. Check the row details." for file in invalid]
    details, legs, examples = [], [], []
    calendar = "Recorded observation dates" if clock == "common" else "Supplied observation dates"
    report: dict = dict(issues=issues, counts={}, interval=None, gaps=pd.Series(dtype=int), expected_count=0,
                        calendar=calendar)
    for side, (raw, _, file, _), name, scale in zip(sides, selected, names, unit):
        leg = _clean(raw, name, file, FACTORS[scale] if convert else 1, details)
        legs.append(leg)
        stale, suspect = _flags(leg.value)
        report[f"Series {side} unchanged for 5 observations"] = stale
        if output == "bp":
            report[f"{side} possible scale errors"] = suspect
    pair, expected = _align([leg.value for leg in legs], sessions, start, end, clock, confirmed, report)
    pair.columns = names
    for side, leg, (_, _, file, _), name, scale in zip(sides, legs, selected, names, unit):
        day = pair.index[0] if len(pair) else leg.value.first_valid_index()
        examples.append(dict(Series=f"Series {side}", File=file, Column=name, Unit=scale,
                             Date=day, Original=leg.at[day, "raw"] if day is not None else None,
                             normalized=leg.at[day, "value"] if day is not None else None))
    report["examples"] = pd.DataFrame(examples).rename(columns={"normalized": f"Value ({output})"})
    rows = pd.concat(details, ignore_index=True) if details else pd.DataFrame(columns=["Reason", "File", "Row", "Date"])
    report["details"] = rows
    duplicates = rows[rows.Reason.isin(["Conflicting duplicate", "Duplicate"])]
    report["duplicates excluded"] = list(duplicates.drop_duplicates(["File", "Row"]).Date)
    sources = tuple((file, *identity, label) for _, label, file, identity in selected)
    pair.attrs = dict(unit=output, input_units=dict(zip(names, unit)), sources=sources, clock=clock,
                      sessions=tuple(expected), incomplete=bool(issues))
    if return_report:
        return pair, report
    if issues or report.get("off-calendar dates excluded"):
        raise ValueError(" ".join(issues) or "Dates outside the calendar were excluded. Check the expected dates.")
    return pair


def date_checks(report):
    """Nonempty date lists with distinct meanings, for both interfaces."""
    labels = {"absent from both": "Expected dates absent from both sources",
              "off-calendar dates": "Dates outside the reference calendar",
              "off-calendar dates excluded": "Dates outside the calendar excluded"}
    return {labels.get(key, key): dates for key, dates in report.items()
            if key not in ("issues", "missing sessions") and isinstance(dates, list) and dates}
