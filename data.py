"""Read raw exports without changing them. Align only the two selected series."""

import csv
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
import re

import numpy as np
import pandas as pd


RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
FACTORS = {"bp": 1, "percent": 100, "decimal": 10000}
MISSING = {"", "na", "n/a", "#n/a", "nan", "null", "none", "-", "--", "."}
DATE = re.compile(r"(?:\d{1,4}[-./]\d{1,2}[-./]\d{1,4}|\d{8})")


def local_files():
    if not RAW_DIR.is_dir():
        return []
    return sorted((p.name for p in RAW_DIR.iterdir() if p.suffix.lower() == ".csv"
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
        for pos, label in self.labels.items():
            if label == column:
                return pos
        raise ValueError(f"Choose a column in {self.name} from {list(self.labels.values())}.")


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
    formats = {"ISO": "%Y-%m-%d", "Day first": "%d-%m-%Y", "Month first": "%m-%d-%Y"}
    if text.str.fullmatch(r"\d{8}").any():
        formats["ISO"] = "%Y%m%d"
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
        if thousands is None and text.str.fullmatch(r"[+-]?\d{1,3}(,\d{3}){2,}").any():
            thousands = ","
        if thousands is None and text.str.fullmatch(r"[+-]?\d{1,3}(\.\d{3}){2,}").any():
            thousands = "."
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
    return pd.to_numeric(text, errors="coerce").astype(float), decimal, issue


def parse_csv(source, name=None, *, delimiter=None, header=None, date_column=None, date_format=None,
              decimal=None, thousands=None, skip=0, encoding="utf-8-sig"):
    """Read paths or in-memory bytes. An ambiguous interpretation is for preview only."""
    if isinstance(source, (str, Path)):
        name = name or Path(source).name
        source = Path(source).read_bytes()
    if isinstance(source, (BytesIO, StringIO)):
        name = name or getattr(source, "name", None)
        source = source.getvalue()
    if isinstance(source, str):
        source = source.encode(encoding)
    raw, sep = _records(source.decode(encoding), delimiter, skip)
    if date_column is None:
        scores = [col.str.strip().str.fullmatch(DATE.pattern).sum()
                  for _, col in raw.items()]
        date_column = int(np.argmax(scores))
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
    labels, values, marks = {}, {}, {}
    for i, pos in enumerate(raw.columns.drop(date_column), 1):
        label = headings.get(pos) or f"Series {i}"
        labels[pos] = label if label not in labels.values() else f"{label} ({i})"
        values[pos], marks[pos], warning = _numbers(raw[pos], decimal, thousands)
        if warning:
            issues[pos] = warning
    settings = dict(delimiter=sep, header=header, date_column=date_column, date_format=fmt,
                    decimals=marks, skip=skip, encoding=encoding, thousands=thousands)
    return CSVFile(name or "CSV", sha256(source).hexdigest(), raw, dates, pd.DataFrame(values),
                   labels, settings, issues)


def read_calendar(source):
    parsed = source if isinstance(source, CSVFile) else parse_csv(source)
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
    if isinstance(index, pd.DatetimeIndex) and len(index):
        if "sessions" in series.attrs:
            sessions = pd.DatetimeIndex(series.attrs["sessions"])
            expected = sessions[(sessions >= index[0]) & (sessions <= index[-1])]
        else:
            expected = pd.bdate_range(index[0], index[-1])
        if not index.equals(expected):
            raise ValueError("Check for missing or unexpected observation dates.")
    if not np.isfinite(series.to_numpy(dtype=float)).all():
        raise ValueError("Missing or non-finite values.")


def _leg(source, column):
    if isinstance(source, pd.DataFrame):
        quote = source[column]
        if not isinstance(quote, pd.Series):
            raise ValueError("Select a unique DataFrame column.")
        dates = pd.to_datetime(source.index, errors="coerce")
        if not dates.equals(dates.normalize()):
            raise ValueError("Daily dates without times are required.")
        raw = quote.astype("string").fillna("").to_numpy()
        values = pd.to_numeric(quote, errors="coerce").to_numpy(dtype=float)
        leg = pd.DataFrame(dict(date=dates, raw=raw, value=values, original_date=source.index))
        leg.index += 1
        return leg, str(column), "DataFrame", (id(source), column)
    pos = source.position(column)
    date_pos = source.settings["date_column"]
    for key in (date_pos, pos):
        if key in source.issues:
            raise ValueError(f"{source.name} · column {key+1}. {source.issues[key]}")
    leg = pd.DataFrame(dict(date=source.dates, raw=source.raw[pos], value=source.values[pos],
                            original_date=source.raw[date_pos]))
    return leg, source.labels[pos], source.name, (source.digest, pos)


def _clean(leg, name, file, unit, details):
    def flag(mask, reason, fix, field="raw"):
        rows = leg.loc[mask]
        if len(rows):
            details.append(pd.DataFrame({"File": file, "Column": name, "Row": rows.index,
                                         "Date": rows.date, "Value": rows[field].astype(str),
                                         "Reason": reason, "Action": fix}))

    if unit not in FACTORS:
        raise ValueError("Choose bp, percent or decimal for each series.")
    flag(leg.date.isna(), "Invalid date", "Correct date or format", "original_date")
    missing = leg.raw.str.strip().str.lower().isin(MISSING)
    flag(missing, "Missing quote", "Check the source")
    flag(~missing & leg.value.isna(), "Malformed quote", "Check the number separators")
    leg["value"] *= FACTORS[unit]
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


def _check_frequency(dates, report):
    gaps = [d.to_series().diff().dt.days.dropna() for d in dates[:2]]
    dx, dy = report["spacing"] = tuple(g.median() if len(g) >= 2 else None for g in gaps)
    if dx and dy and max(dx, dy) >= 2 * min(dx, dy):
        report["warning"] = "Typical date gaps differ. Check the original sampling frequencies."

    # Compare regular schedules and check for entirely disjoint ranges of elapsed days.
    regular = [pd.DatetimeIndex(d, freq="infer").freq for d in dates if len(d) >= 3]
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
    union = legs[0].index.union(legs[1].index).sort_values()
    report["earlier rows excluded"] = list(union[union < first])
    report["later rows excluded"] = list(union[union > last])
    if first > last:
        report["issues"].append("No overlap. Select series and dates with a shared history.")
    union = union[(union >= first) & (union <= last)]
    aligned = pd.DataFrame(dict(zip("XY", legs)), index=union)
    a, b = aligned.X.notna(), aligned.Y.notna()
    report["counts"] = {"both": int((a & b).sum()), "only X": int((a & ~b).sum()),
                        "only Y": int((~a & b).sum()), "neither": int((~a & ~b).sum())}
    report["incomplete rows excluded"] = list(union[~(a & b)])
    for side, s in zip("XY", legs):
        report[f"{side} absent rows"] = list(union.difference(s.index))
    return aligned


def _align(legs, sessions, start, end, clock, confirmed, report):
    issues = report["issues"]
    if any(s.count() == 0 for s in legs):
        issues.append("Each series needs dated numeric quotes. Check the import settings and missing values.")
        return pd.DataFrame(columns=["X", "Y"], index=pd.DatetimeIndex([]), dtype=float), pd.DatetimeIndex([])
    aligned = _overlap(legs, start, end, report)
    first, last = report["interval"]
    joint = aligned.dropna()
    if sessions is None:
        expected = pd.bdate_range(first, last)
    else:
        expected = _calendar(sessions)
        expected = expected[(expected >= first) & (expected <= last)]
    report["expected_count"] = len(expected)
    report["absent from both"] = list(expected.difference(aligned.index))
    off_calendar = "off-calendar dates excluded" if clock == "session" else "off-calendar dates"
    report[off_calendar] = list(aligned.index.difference(expected))
    report["missing sessions"] = list(expected.difference(joint.index))
    for side, s in zip("XY", legs):
        report[f"Series {side} missing values on recorded dates"] = list(expected.intersection(s.index[s.isna()]))
    dates = [aligned[side].dropna().index for side in "XY"]
    if clock == "session":
        dates.append(expected)
        if report["missing sessions"]:
            issues.append("Expected dates lack one or both values. Check the data, provide the expected "
                          "observation dates or choose a shorter complete period.")
        joint = joint.loc[joint.index.isin(expected)]
    elif clock == "common":
        expected = joint.index
        if not confirmed:
            issues.append("Inspect the gaps and confirm that each retained date represents one observation.")
    else:
        raise ValueError("Choose a calendar or use dates with both values.")
    gaps = joint.index.to_series().diff().dt.days
    report["gaps"] = gaps[gaps > 1].astype(int).rename("Calendar days since the previous observation")
    _check_frequency(dates, report)
    if len(joint) < 4:
        issues.append("Too few observations for a constant-term ADF test. Extend the shared interval.")
    return joint, expected


def load_pair(source, x="10Y", y="2Y", unit="bp", sessions=None, *, y_source=None,
              start=None, end=None, clock="session", confirmed=False, return_report=False):
    """Align the selected columns by date. Inputs can be exports, parsed files or indexed frames."""
    if not isinstance(source, (CSVFile, pd.DataFrame)):
        source = parse_csv(source)
    if y_source is None:
        y_source = source
    elif not isinstance(y_source, (CSVFile, pd.DataFrame)):
        y_source = parse_csv(y_source)
    selected = [_leg(source, x), _leg(y_source, y)]
    if selected[0][3] == selected[1][3]:
        raise ValueError("Choose two distinct series, including across identical files.")
    names = [s[1] for s in selected]
    if names[0] == names[1]:
        names = [f"{side} · {name}" for side, name in zip("XY", names)]
    if isinstance(unit, str):
        unit = (unit, unit)
    elif isinstance(unit, dict):
        unit = (unit[x], unit[y])
    issues, details, legs, examples = [], [], [], []
    report: dict = dict(issues=issues, counts={}, interval=None, gaps=pd.Series(dtype=int), expected_count=0,
                        calendar="Every weekday" if sessions is None else "Supplied observation dates")
    for side, (raw, _, file, _), name, scale in zip("XY", selected, names, unit, strict=True):
        if raw.date.isna().any():
            issues.append(f"{file} has invalid dates. Check the row details.")
        leg = _clean(raw, name, file, scale, details)
        legs.append(leg)
        stale, suspect = _flags(leg.value)
        report[f"Series {side} unchanged for 5 observations"] = stale
        report[f"{side} possible scale errors"] = suspect
    pair, expected = _align([leg.value for leg in legs], sessions, start, end, clock, confirmed, report)
    pair.columns = names
    for side, leg, (_, _, file, _), name, scale in zip("XY", legs, selected, names, unit):
        day = pair.index[0] if len(pair) else leg.value.first_valid_index()
        examples.append(dict(Series=f"Series {side}", File=file, Column=name, Unit=scale,
                             Date=day, Original=leg.at[day, "raw"] if day is not None else None,
                             bp=leg.at[day, "value"] if day is not None else None))
    report["examples"] = pd.DataFrame(examples)
    rows = pd.concat(details, ignore_index=True) if details else pd.DataFrame(columns=["Reason", "File", "Row", "Date"])
    report["details"] = rows
    duplicates = rows[rows.Reason.isin(["Conflicting duplicate", "Duplicate"])]
    report["duplicates excluded"] = list(duplicates.drop_duplicates(["File", "Row"]).Date)
    pair.attrs = dict(unit="bp", input_units=dict(zip(names, unit)), clock=clock,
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
