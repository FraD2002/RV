"""Read local market files, align dated observations and convert comparable quotes."""

import csv
from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from hashlib import sha256
from io import BytesIO, StringIO
import os
from pathlib import Path
import re
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook


RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
EXTENSIONS = {".csv", ".txt", ".tsv", ".xlsx"}
UNCACHED = "Formula without a cached value"
AS_QUOTED = "as quoted"
FACTORS = {"bp": 1, "%": 100, "decimal": 10000}
FREQUENCIES = {"Daily": 252, "Weekly": 52, "Monthly": 12, "Quarterly": 4, "Annual": 1}
PERIOD = {"Weekly": "W-FRI", "Monthly": "M", "Quarterly": "Q", "Annual": "Y"}
MISSING = {"", "na", "n/a", "#n/a", "nan", "null", "none", "-", "--", "."}
DATE = re.compile(r"(?:\d{1,4}[-./]\d{1,2}[-./]\d{1,4}|\d{8})")


def local_files(folder="market_series"):
    """List the route's files first, followed by legacy files shared by both routes."""
    names = []
    for root, dirs, files in os.walk(RAW_DIR):
        directory = Path(root)
        dirs[:] = [d for d in dirs if (directory != RAW_DIR or d == folder)
                   and (directory / d).resolve() == directory / d]
        for name in files:
            path = directory / name
            if path.suffix.lower() in EXTENSIONS and not path.is_symlink() and path.is_file():
                names.append(path.relative_to(RAW_DIR).as_posix())
    return sorted(names, key=lambda name: ("/" not in name, name.casefold()))


def read_local(name):
    relative = Path(name)
    path = RAW_DIR / relative
    if (relative.anchor or ":" in name or ".." in relative.parts
            or path.suffix.lower() not in EXTENSIONS or path.resolve() != path):
        raise ValueError("Choose a supported file inside data/raw.")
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
    series: int | None = None
    quote: int | None = None
    defaults: list[int] | None = None
    tenor_unit: str | None = None
    available: pd.Series | None = None

    def column(self, pos):
        return self.raw.columns[self.quote if self.quote is not None else pos]

    def rows(self, pos):
        if pos not in self.labels:
            raise ValueError(f"{self.name} · missing column {pos}.")
        if self.series is None:
            return pd.Series(True, index=self.raw.index)
        return self.raw.iloc[:, self.series].eq(self.labels[pos])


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
        rows = [r for r in csv.reader(sample, delimiter=sep, skipinitialspace=True) if len(r) > 1]
        dates = sum(any(DATE.fullmatch(v.strip()) for v in row) for row in rows)
        widths = [len(row) for row in rows]
        return dates, len(rows), -len(set(widths)), min(widths, default=0)

    return max(",;\t|", key=score)


def _csv_rows(content, delimiter):
    text = re.sub(r'" +(?=[,;|\t\r\n]|$)', '"', _decode(content))
    sep = delimiter or _delimiter(text[:4096].splitlines())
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
    return records, blanks, sep


@contextmanager
def _workbook(content, cached=False):
    try:
        with closing(load_workbook(BytesIO(content), read_only=True, keep_links=False, data_only=cached)) as book:
            yield book
    except (BadZipFile, ParseError, KeyError, IndexError, OSError, TypeError) as exc:
        raise ValueError("Cannot read this Excel workbook or sheet.") from exc


def sheet_names(content):
    with _workbook(content) as book:
        return [ws.title for ws in book.worksheets]


def _excel_rows(content, sheet):
    records, numeric, percent = {}, {}, {}
    with _workbook(content) as book, _workbook(content, cached=True) as stored:
        ws = book[sheet] if sheet else book.worksheets[0]
        # Ignore dimensions inflated by formatting outside the table.
        ws.reset_dimensions()
        stored[ws.title].reset_dimensions()
        cached = stored[ws.title].rows
        last = 0
        for number, cells in enumerate(ws.rows, 1):
            row = []
            for i, cell in enumerate(cells):
                if cell.data_type == "f":
                    # Read only the saved result, never the expression or its linked source.
                    while last < number:
                        values = next(cached)
                        last += 1
                    cell = values[i]
                    if cell.value in (None, "") or cell.data_type == "e":
                        row.append(UNCACHED)
                        continue
                value = cell.value
                if isinstance(value, date):
                    value = value.strftime("%Y-%m-%d")
                elif value is not None and cell.data_type == "n":
                    numeric[i] = number
                    fmt = cell.number_format
                    if "%" in re.sub(r'"[^"]*"|\\.', "", fmt):
                        percent[i] = number
                    elif re.fullmatch("00+", fmt):
                        value = str(value).zfill(len(fmt))
                row.append("" if value is None else str(value).strip())
            while row and not row[-1]:
                row.pop()
            if row:
                records[number] = row
    return records, ws.title, numeric, percent


def _headings(records):
    """Find the heading immediately above the observations, including split headings."""
    headings = []
    for number, row in records.items():
        fields = [v for v in row if v]
        first = row[0].lower()
        if headings and first and records[headings[-1]][0].lower() in {"date", "observation_date", "quote_date"}:
            break
        if len(fields) == 1 and (first or not headings) and fields[0].lower() != "date":
            continue
        if not headings and len(fields) == 2 and DATE.fullmatch(fields[1]):
            continue
        if not first.endswith("date") and any(
                DATE.fullmatch(v) or re.fullmatch(r"[+-]?\d+([.,]\d+)?%?", v) for v in fields):
            break
        headings.append(number)
    if len(headings) < 2:
        return headings
    upper, lower = (records[n] for n in headings[-2:])
    split = (not lower[0] or not upper[0] or "" in upper or
             lower[0].lower() in {"date", "id"} and upper[0].lower() in {"quote", "issue", "observation"})
    return headings[-2:] if split and not any(DATE.fullmatch(v) for v in upper) else headings[-1:]


def read_table(content, name, sheet=None, header=None, delimiter=None):
    """Keep raw strings, source row numbers and Excel number conventions for both routes."""
    excel = Path(name).suffix.lower() == ".xlsx"
    if excel:
        records, sheet, numeric, percent = _excel_rows(content, sheet)
        blanks = max(records, default=0) - len(records)
        delimiter = None
    else:
        records, blanks, delimiter = _csv_rows(content, delimiter)
        numeric, percent = {}, {}
    if not records:
        raise ValueError("No data rows.")
    footer = 0
    while records:
        fields = [v for v in records[next(reversed(records))] if v]
        if not (re.match(r"[*†‡]|\d+\)", fields[0]) or len(fields) == 1 and
                re.match(r"(?:sources?|notes?|footnotes?|quelle|hinweis)\b", fields[0], re.I)):
            break
        records.popitem()
        footer += 1
    headings = _headings(records) if header is None else [header] if header else []
    header = headings[-1] if headings else 0
    if header and header not in records:
        raise ValueError(f"Header row {header} is missing or empty.")
    titles = [row for n, row in records.items() if n < header and n not in headings]
    rows = {n: row for n, row in records.items() if n > header}
    if not rows:
        raise ValueError("No data rows.")
    width = max((len(records[n]) for n in headings), default=0)
    if excel or not headings:
        width = max(width, max(map(len, rows.values())))
    if width < 2:
        raise ValueError("Check the header and delimiter. At least two columns are required.")
    for number, row in rows.items():
        if excel:
            row.extend([""] * (width - len(row)))
        elif len(row) != width:
            raise ValueError(f"Row {number} has {len(row)} fields, expected {width}.")
    labels = []
    for i in range(width):
        parts = [records[n][i] for n in headings if i < len(records[n]) and records[n][i]]
        labels.append(" ".join(dict.fromkeys(parts)) or f"Column {i+1}")
    counts = Counter(labels)
    names = [v if counts[v] == 1 else f"{v} (column {i+1})" for i, v in enumerate(labels)]
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=names)
    title = " ".join(v for row in titles for v in row if v)
    metadata = {}
    for row in titles:
        field = row[0].lower()
        if field in {"title", "description", "units"}:
            for label, value in zip(names[1:], row[1:]):
                metadata.setdefault(label, {})[field] = value
    frame.attrs.update(header=header, title=title, metadata=metadata, sheet=sheet, delimiter=delimiter, blanks=blanks,
                       footer=footer, numeric=[v for i, v in enumerate(names) if numeric.get(i, 0) > header],
                       percent=[v for i, v in enumerate(names) if percent.get(i, 0) > header])
    return frame


_IDENTIFIER = r"(?:series|instrument|security|issue)(?:id|identifier|name|code)?|id|identifier|ticker|symbol|isin|cusip"
_TENOR = r"(?:tenor|maturity|term)(?:in)?(months?|mos?|m|years?|yrs?|y)?"
_QUOTE = r"(?:quote|value|yield|rate|price|close|pxlast|bid|ask|mid)(?:pct|percent|bps?|decimal)?"


def _field(label):
    return re.sub("[^a-z0-9]", "", label.lower())


def series_fields(frame):
    """Suggest editable source columns, retaining the original header spelling."""
    def match(pattern):
        names = [c for c in frame if re.fullmatch(pattern, _field(c))]
        return names[0] if len(names) == 1 else None

    publication = match(r"publication(?:date)?|published(?:date|at)?|releasedate|availabilitydate|available(?:at|date)")
    date = match(r"date|observationdate|quotedate|tradedate|asofdate|timestamp")
    if date is None:
        counts = frame.head(100).apply(lambda col: col.str.fullmatch(DATE.pattern).sum())
        if publication is not None:
            counts[publication] = 0
        if counts.max() and counts.eq(counts.max()).sum() == 1:
            date = counts.idxmax()
    series = match(_TENOR) or match(_IDENTIFIER)
    if series == date or not any(re.fullmatch(_QUOTE, _field(c)) for c in frame):
        series = None
    return dict(date=date, publication=publication, series=series, quote=match(_QUOTE) if series else None)


def series_file(frame, name, digest, date, publication=None, series=None, quote=None, *, asof=None, date_format=None):
    """Map a wide or long table without pivoting away duplicates, revisions or source rows."""
    frame.attrs.setdefault("file", name)
    if date is None:
        raise ValueError(f"{name} · Choose the observation date column.")
    if (series is None) != (quote is None):
        raise ValueError(f"{name} · Choose both a series identifier and a quote column for long data.")
    columns = [c for c in (date, publication, series, quote) if c is not None]
    if len(set(columns)) != len(columns) or not set(columns) <= set(frame):
        raise ValueError(f"{name} · Map each source column only once.")
    available = None
    if asof is not None:
        published = _dates(frame[publication], date_format, asof) <= asof if publication else None
        available = _dates(frame[date], date_format, asof, published) <= asof
        if published is not None:
            available &= published
    tenor_unit = None
    if series is not None:
        ids = frame[series]
        missing = ids.str.lower().isin(MISSING) | ids.eq(UNCACHED)
        invalid = missing if available is None else missing & available
        if invalid.any():
            row = invalid.idxmax()
            problem = UNCACHED if ids.at[row] == UNCACHED else "Missing series identifier"
            raise ValueError(f"{name} · {series} · row {row} · {problem}.")
        labels = dict(enumerate(ids[~missing].unique(), len(frame.columns)))
        defaults = list(labels)
        tenor = re.fullmatch(_TENOR, _field(series))
        if tenor and tenor[1]:
            tenor_unit = "Months" if tenor[1].startswith("m") else "Years"
    else:
        labels, defaults = {}, []
        metadata = (_IDENTIFIER + "|" + _TENOR + r"|.*(?:date|volume|flag|count)|timestamp|status|frequency"
                    r"|currency|code|revision|rowid|rownumber|metadata|publication|published|publishedat|availableat")
        for i, label in enumerate(frame):
            if label in columns:
                continue
            text = frame[label].str.removesuffix("%").str.strip()
            if text.eq(UNCACHED).any() or any(np.isfinite(_numbers(text, mark)).any() for mark in (".", ",")):
                labels[i] = label
                if not re.fullmatch(metadata, _field(label)):
                    defaults.append(i)
    if not labels:
        raise ValueError(f"{name} · No numeric series found.")
    date, publication, series, quote = (frame.columns.get_loc(c) if c is not None else None
                                        for c in (date, publication, series, quote))
    return CSVFile(name, digest, frame, labels, date, frame.attrs.get("blanks", 0), publication,
                   series, quote, defaults, tenor_unit, available)


def parse_csv(content, name):
    frame = read_table(content, name)
    return series_file(frame, name, sha256(content).hexdigest(), **series_fields(frame))


BOND_REQUIRED = ("quote_date", "issue_id", "settlement_date", "maturity_date", "coupon_pct", "frequency")
_BOND_FLAGS = ("inflation_linked", "floating_rate", "callable", "stripped", "amortising")
_BOND_ALIASES = {
    "quote_date": "date trade_date observation_date valuation_date pricing_date as_of as_of_date datum",
    "issue_id": "id isin cusip security_id bond_id identifier",
    "settlement_date": "settlement settle_date settle",
    "maturity_date": "maturity redemption_date mat_date faelligkeit faellig_am",
    "coupon_pct": "coupon coupon_rate coupon_percent annual_coupon_pct cpn kupon kupon_pct zinssatz interest_rate",
    "frequency": "coupon_frequency payments_per_year coupons_per_year freq",
    "price": "market_price px_last bid ask buy sell eod bid_price ask_price end_of_day end_of_day_price closing_price",
    "dirty_price": "dirty full_price price_dirty", "clean_price": "clean price_clean flat_price",
    "accrued": "accrued_interest ai stueckzinsen",
    "issuer": "issuer_name", "currency": "ccy", "market": "market_convention convention",
    "available_date": "availability_date publication_date release_date published",
    "issue_date": "original_issue_date issuance_date", "effective_date": "effective_from valid_from",
    "amount_outstanding_bn": "outstanding_bn amount_outstanding_billions",
    "amount_outstanding_mn": "outstanding_mn amount_outstanding_millions",
    "issue_volume_bn": "issue_volume_billions", "issue_volume_mn": "issue_volume_millions",
    "price_variance": "relative_price_variance", "quote_precision": "price_precision",
    "instrument_type": "type bond_type security_type typ gattung", "dated_date": "accrual_start_date",
    "first_coupon_date": "first_coupon first_interest_payment_date", "last_coupon_date": "penultimate_coupon_date",
    "ex_coupon_date": "ex_date", "day_count": "day_count_convention",
    "payment_adjustment": "payment_convention", "inflation_linked": "index_linked tips",
    "floating_rate": "floating floater", "callable": "is_callable", "stripped": "strip",
    "amortising": "amortizing",
}
BOND_LABELS = {"": "Ignore", **{k: k.replace("_", " ").capitalize() for k in _BOND_ALIASES},
               "issue_id": "Issue ID", "issue_part": "ISIN part", "coupon_pct": "Annual coupon",
               "frequency": "Payments per year", "price": "Price", "wide_price": "Price by issue ID",
               "amount_outstanding_bn": "Amount outstanding (bn)", "amount_outstanding_mn": "Amount outstanding (mn)",
               "accrued": "Accrued interest", "available_date": "Publication date"}


def _bond_name(column):
    text = column.casefold().replace("ä", "ae").replace("ü", "ue").replace("%", "_pct")
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def bond_csv(content):
    """Read the long table as text so identifiers and repeated quote dates survive."""
    return read_table(content, "bonds.csv", header=1).rename(columns=_bond_name)


def bond_fields(columns):
    """Return all plausible matches so the analyst can resolve ambiguous columns."""
    aliases = {name.replace("_", ""): key for key, names in _BOND_ALIASES.items()
               for name in (key, *names.split())}
    fields = {}
    for column in columns:
        name = _bond_name(column)
        key = name if name.startswith("deliverable_") else aliases.get(name.replace("_", ""))
        if key:
            fields.setdefault(key, []).append(column)
    return fields


def bond_layout(frame, terms=False):
    """Suggest editable assignments from headings and recognised vendor layouts."""
    fields = bond_fields(frame)
    names = {col: key for key, columns in fields.items() for col in columns}
    mapping = {col: names.get(col, "") for col in frame}
    layout = dict(mapping=mapping, source="", market=None, coupon_unit=None,
                  date_format=None, decimal=None, prices=[])
    cols = list(frame)
    headers = [_bond_name(c) for c in cols]
    if set(BOND_REQUIRED).issubset(cols) and frame.attrs.get("delimiter") == ",":
        # The standard RV price file uses a point even when all quotes have three decimals.
        layout["decimal"] = "."
    fed = ["cusip", "security_type", "rate", "maturity_date", "buy", "sell", "end_of_day"]
    if not terms and len(cols) == 7:
        sample = frame.head(10)
        if headers == fed or (not frame.attrs.get("header", 1)
                and sample.iloc[:, 0].str.fullmatch(r"[0-9A-Z]{9}").all()
                and sample.iloc[:, 1].str.contains(r"note|bill|bond|tips|frn|inflation", case=False).any()
                and sample.iloc[:, 3].str.fullmatch(DATE.pattern).all()):
            mapping.update(zip(cols, ["issue_id", "instrument_type", "coupon_pct", "maturity_date"]))
            mapping.update(dict.fromkeys(cols[4:], ""))
            layout.update(source="FedInvest", market="US Treasury", decimal=".", date_format="Month first",
                          coupon_unit="Decimal", prices=cols[4:])
            return layout
    title = frame.attrs.get("title", "")
    sample = frame.head(10)
    split = next((i for i, c in enumerate(cols[:-2]) if sample[c].str.fullmatch(r"DE[0-9A-Z]{0,8}").any()
                  and sample.iloc[:, i+2].str.fullmatch(r"\d").any()), None)
    if not terms and (split is not None or re.search("bundesbank|bundeswertpapiere", title, re.I) or
                      "faellig" in " ".join(headers) and any("kupon" in s or "kurs" in s for s in headers)):
        layout.update(source="Bundesbank", market="German federal", date_format="Day first", coupon_unit="Percent")
        if split is not None:
            mapping.update(dict.fromkeys(cols[split:split+3], "issue_part"))
        for column, field in zip(cols, headers):
            if field.startswith(("kupon", "zinssatz")):
                mapping[column] = "coupon_pct"
            elif field.startswith("faellig"):
                mapping[column] = "maturity_date"
            elif "dirty_price" in field or "kurs_mit_stueckzinsen" in field:
                mapping[column] = "dirty_price"
            elif field.startswith(("kurs", "clean_price")) and not re.search("rendite|aenderung|veraenderung", field):
                mapping[column] = "clean_price"
            elif "volumen" in field or "issue_volume" in field:
                if re.search(r"mrd|billion|_bn", field):
                    mapping[column] = "issue_volume_bn"
                elif re.search(r"mio|million|_mn", field):
                    mapping[column] = "issue_volume_mn"
    for column in (c for c in cols if mapping[c] == "coupon_pct"):
        if column in frame.attrs.get("percent", ()):
            layout["coupon_unit"] = "Decimal"
        elif (re.search("pct|percent", _bond_name(column))
              or frame[column].str.endswith("%").any()):
            layout["coupon_unit"] = "Percent"
    if terms:
        # A reopening date is not the original issue date.
        auction = any(c.replace("_", "") in ("originalissuedate", "reopening", "auctiondate") for c in headers)
        for column, key in mapping.items():
            if key == "quote_date" or (auction and _bond_name(column).replace("_", "") == "issuedate"):
                mapping[column] = "effective_date"
            elif key in ("price", "clean_price", "dirty_price"):
                mapping[column] = ""
    elif "issue_id" not in fields and "quote_date" in fields:
        for col in cols:
            if not mapping[col] and re.fullmatch(r"(?:[A-Z]{2}[A-Z0-9]{9}\d|[A-Z0-9]{8}\d|\d+)", col):
                mapping[col] = "wide_price"
    elif len(fields.get("price", [])) > 1:
        layout["prices"] = fields["price"]
        mapping.update(dict.fromkeys(fields["price"], ""))
    return layout


def bond_quote_dates(frame, mapping, quote_date=None, date_format=None, asof=None):
    columns = [c for c, key in mapping.items() if key == "quote_date"]
    if not columns:
        if quote_date is None:
            raise ValueError("Map the quote date or supply a snapshot date.")
        return pd.Series(pd.Timestamp(quote_date), index=frame.index)
    if len(columns) != 1:
        raise ValueError("Map only one quote date.")
    column = columns[0]
    release = next((c for c, key in mapping.items() if key == "available_date"), None)
    published = None
    if release is not None and asof is not None:
        published = ~(_dates(frame[release], date_format, asof) > asof)
    dates = _dates(frame[column], date_format, asof, published)
    invalid = dates.isna() if published is None else dates.isna() & published
    if invalid.any():
        i = invalid.idxmax()
        raise ValueError(f"Check {column}, row {i}. Expected a quote date, found {frame.at[i, column]!r}.")
    return dates


def snapshot_date(frame, name="", sheet="", date_format=None):
    """Only use a snapshot date when the independent sources agree."""
    origins = []
    for label, text in (("title", frame.attrs.get("title", "")), ("sheet", sheet),
                        ("header", " ".join(frame)), ("filename", Path(name).stem)):
        for token in re.findall(rf"(?<!\d){DATE.pattern}(?!\d)", text or ""):
            day = _dates(pd.Series([token]), date_format).iloc[0]
            if pd.notna(day):
                origins.append((label, day))
    if len({v for _, v in origins}) > 1:
        raise ValueError("Conflicting quote dates. " + ", ".join(f"{k} {v:%Y-%m-%d}" for k, v in origins))
    return (origins[0][1] if origins else None), ", ".join(dict(origins))


def bond_interpretation(field, example, coupon_unit=None, date_format=None, decimal=None):
    if field.endswith("_date"):
        if re.fullmatch(r"\d{8}", str(example)):
            return "YYYYMMDD"
        pattern = ("YYYY/MM/DD" if re.match(r"\d{4}", str(example)) else
                   {"Day first": "DD/MM/YYYY", "Month first": "MM/DD/YYYY"}.get(date_format, "Date"))
        mark = re.search(r"[./-]", str(example))
        return pattern.replace("/", mark[0]) if mark else pattern
    if field in ("clean_price", "dirty_price", "price", "wide_price", "accrued", "quote_precision"):
        return "Per 100"
    if field.startswith("deliverable_") or field in _BOND_FLAGS:
        return "Yes / No"
    return {"": "", "coupon_pct": coupon_unit or "Select unit", "frequency": "Per year",
            "amount_outstanding_bn": "Billions", "amount_outstanding_mn": "Millions",
            "issue_volume_bn": "Billions", "issue_volume_mn": "Millions",
            "price_variance": "Relative variance"}.get(field, "Text")


def _bond_values(values, parse, choice, eligible):
    """Later releases cannot decide the convention of a historical field."""
    if choice or eligible.all():
        return parse(values, choice)
    current = parse(values[eligible], None)
    options = (".", ",") if parse is _numbers else ("Day first", "Month first")
    candidates = [parse(values, option) for option in options]
    matches = [c for c in candidates if c[eligible].equals(current)]
    if not matches:
        return current.reindex(values.index)
    if len(matches) == 1:
        return matches[0]
    try:
        return parse(values, None)
    except Ambiguous:
        return matches[0].where(matches[0] == matches[1])


def map_bonds(frame, mapping, *, source="", quote_date=None, coupon_unit=None, date_format=None,
              decimal=None, terms=False, price_basis=None, asof=None):
    """Convert one editable source to the same fields as a standard long bond CSV."""
    rows = pd.DataFrame(index=frame.index)
    rows["_source"] = source
    rows["_location"] = [f"{source}, row {i}" if source else f"row {i}" for i in frame.index]
    eligible = pd.Series(True, index=frame.index)
    if not terms:
        dates = bond_quote_dates(frame, mapping, quote_date, date_format, asof)
        rows["quote_date"] = dates.dt.strftime("%Y-%m-%d")
        if asof is not None:
            eligible &= dates <= pd.Timestamp(asof)
    parts = [col for col in frame if mapping.get(col) == "issue_part"]
    if parts:
        if len(parts) != 3:
            raise ValueError("Select the three ISIN parts in source order.")
        first, middle, last = (frame[c].str.strip() for c in parts)
        rows["issue_id"] = first + middle + last
        pad = first.str.startswith("DE") & last.str.fullmatch(r"\d") & middle.str.isdigit()
        rows.loc[pad, "issue_id"] = [f"{a}{b.zfill(11-len(a))}{c}" for a, b, c in zip(first[pad], middle[pad], last[pad])]
        bad = ~rows.issue_id.str.fullmatch(r"[A-Z]{2}[A-Z0-9]{9}\d")
        if bad.any():
            rows.loc[bad, "_error"] = "Check the split ISIN at " + rows._location[bad]
    wide = []
    for column in sorted(frame, key=lambda c: mapping.get(c) not in ("available_date", "effective_date")):
        key = mapping.get(column)
        if not key or key == "issue_part" or key == "quote_date" and not terms:
            continue
        if key == "quote_date":
            key = "effective_date"
        if key in ("price", "wide_price", "dirty_price", "clean_price") and re.search(
                r"yield|rendite|fitted|spread|redemption", column, re.I):
            raise ValueError(f"{column} is not an observed bond price.")
        if key in ("price", "wide_price"):
            if price_basis not in ("clean_price", "dirty_price"):
                raise ValueError(f"Specify whether {column} is a clean or dirty price per 100.")
            if key == "wide_price":
                wide.append(column)
                key = column
            else:
                key = price_basis
        if key.endswith("_mn"):
            key = key[:-3] + "_bn"
        if key in rows:
            raise ValueError(f"Choose one column for {BOND_LABELS.get(key, key)}.")
        raw = frame[column].str.strip()
        values = raw.mask(raw.str.lower().isin(MISSING))
        invalid = values.eq(UNCACHED)
        if key.endswith("_date"):
            dates = _bond_values(values, _dates, date_format, eligible)
            invalid |= values.notna() & dates.isna()
            if key in ("available_date", "effective_date"):
                if key == "available_date":
                    invalid |= values.isna()
                if terms and (invalid & eligible).any():
                    i = invalid[invalid & eligible].index[0]
                    raise ValueError(f"Check {column} at {rows.at[i, '_location']}. Found {raw[i]!r}.")
                if asof is not None:
                    eligible &= dates.isna() | (dates <= pd.Timestamp(asof))
            rows[key] = dates.dt.strftime("%Y-%m-%d")
        elif (key in ("issue_id", "market", "issuer", "currency", "instrument_type", "day_count",
                      "payment_adjustment", *_BOND_FLAGS) or key.startswith("deliverable_")):
            if key == "instrument_type":
                values = values.replace({"Bundesanleihe": "Bund", "Bundesobligation": "Bobl",
                                         "Bundesschatzanweisung": "Schatz", "Treasury Notes": "Note",
                                         "Treasury Bonds": "Bond"})
            rows[key] = values
        else:
            if key == "frequency":
                values = values.str.lower().replace({"annual": "1", "semiannual": "2", "semi-annual": "2"})
            if key == "coupon_pct":
                if coupon_unit not in ("Decimal", "Percent"):
                    raise ValueError(f"Specify percent or decimal units for {column}.")
                if column in frame.attrs.get("percent", ()) and coupon_unit != "Decimal":
                    raise ValueError(f"{column} is stored as a decimal with Excel percentage formatting.")
                if coupon_unit == "Decimal" and (values.str.endswith("%") & eligible).any():
                    raise ValueError(f"{column} contains % signs. Choose Percent.")
                values = values.str.removesuffix("%").str.strip()
            mark = "." if column in frame.attrs.get("numeric", ()) else decimal
            numbers = _bond_values(values, _numbers, mark, eligible)
            if key == "coupon_pct" and coupon_unit == "Decimal":
                numbers = numbers.map(lambda x: float(Decimal(str(x)) * 100), na_action="ignore")
            if mapping[column].endswith("_mn"):
                numbers /= 1000
            invalid |= values.notna() & ~np.isfinite(numbers)
            rows[key] = numbers.astype("str")
        if invalid.any():
            rows.loc[invalid, "_error"] = (rows._location[invalid] + f", {column}. Check " + raw[invalid] + ".")
    if wide:
        if any(c in rows for c in ("issue_id", "clean_price", "dirty_price")):
            raise ValueError("Use either price columns named by issue ID or one row per issue.")
        rows = rows.melt(rows.columns.difference(wide, sort=False), wide, "issue_id", price_basis)
    if "issue_id" not in rows:
        raise ValueError("Map an issue ID such as ISIN or CUSIP.")
    if not terms and not {"dirty_price", "clean_price"}.intersection(rows):
        raise ValueError("Map one observed clean or dirty price per 100, or both.")
    if terms:
        rows = rows.loc[eligible | rows.issue_id.notna()]
    else:
        rows = rows.loc[rows.quote_date.notna()]
    return rows.reset_index(drop=True)


def _join_terms(prices, terms):
    """Keep the latest effective terms already published on each quote date."""
    updates = terms.reset_index(drop=True).copy()
    keys = ["issue_id", "effective_date", "available_date"]
    for key in keys[1:]:
        if key not in updates:
            updates[key] = ""
        updates[key] = updates[key].fillna("")
    if updates.issue_id.isna().any():
        raise ValueError(f"Missing issue ID at {updates._location[updates.issue_id.isna()].iloc[0]}.")
    dates = updates.filter(items=["effective_date", "available_date", "issue_date"]).fillna("").max(axis=1)
    updates["_from"] = pd.to_datetime(dates.replace("", "1900-01-01"))
    updates = updates.drop_duplicates(subset=updates.columns.difference(["_source", "_location"]))
    conflict = updates.duplicated(keys, keep=False)
    if conflict.any():
        updates.loc[conflict, "_error"] = "Conflicting terms at " + updates._location[conflict]

    # A late release of an older version must not supersede a newer effective date.
    updates = updates.sort_values(keys).reset_index(drop=True)
    updates["_rank"] = updates.index
    updates = updates.sort_values(["_from", "_rank"])
    updates = updates[updates._rank == updates.groupby("issue_id")._rank.cummax()]
    values = updates.drop(columns=["effective_date", "available_date", "_rank"])
    left = prices[["issue_id"]].assign(_from=pd.to_datetime(prices.quote_date), _order=prices.index)
    matched = pd.merge_asof(left.sort_values("_from"), values, by="issue_id", on="_from")
    matched = matched.set_index("_order").sort_index()
    needed = prices.reindex(columns=["maturity_date", "coupon_pct"]).isna().any(axis=1)
    quoted = prices.filter(items=["clean_price", "dirty_price"]).notna().any(axis=1)
    problems = pd.Series(index=prices.index, dtype="str")
    problems[needed & quoted & matched._location.isna()] = "Missing applicable terms"
    if "_error" in matched:
        problems = problems.fillna(matched._error)
    for key in matched:
        if key.startswith("_") or key == "issue_id":
            continue
        if key in prices:
            conflict = prices[key].notna() & matched[key].notna() & prices[key].ne(matched[key])
            problems[conflict] = f"Conflicting {key} at " + matched._location[conflict]
            prices[key] = prices[key].fillna(matched[key])
        else:
            prices[key] = matched[key]
    if problems.notna().any():
        failed = problems.notna()
        prices.loc[failed, "_error"] = (problems + " for " + prices.issue_id + " at " + prices._location)[failed]
    return prices


def prepare_bonds(prices, market, settlement_date=None, terms=None):
    """Apply shared conventions only after every input has been mapped."""
    from curves import FREQUENCY

    rows = prices.reset_index(drop=True)
    missing = rows.issue_id.isna()
    if missing.any():
        rows.loc[missing, "_error"] = "Missing issue ID at " + rows._location[missing]
    if terms is not None:
        rows = _join_terms(rows, terms)
    if settlement_date is not None:
        if rows.quote_date.nunique() != 1:
            raise ValueError("Supply dated settlements for a price history.")
        if "settlement_date" not in rows:
            rows["settlement_date"] = pd.Series(index=rows.index, dtype="str")
        rows["settlement_date"] = rows.settlement_date.fillna(pd.Timestamp(settlement_date).date().isoformat())
    if "settlement_date" not in rows:
        raise ValueError("Supply a settlement date for each quote date.")
    if "maturity_date" not in rows or "coupon_pct" not in rows:
        raise ValueError("Map the maturity date and annual coupon or supply Bond terms.")
    if "frequency" not in rows:
        rows["frequency"] = pd.Series(index=rows.index, dtype="str")
    if not market and "market" in rows:
        market = bond_market(rows, None, None, None)[2]
    if market in FREQUENCY:
        rows["frequency"] = rows.frequency.fillna(str(FREQUENCY[market]))
    if "available_date" in rows:
        rows["available_date"] = rows.available_date.fillna(rows.quote_date)
    return rows


def bond_dates(values, required=True):
    dates = pd.to_datetime(values, format="%Y-%m-%d", errors="coerce")
    invalid = dates.isna() & (required | values.notna())
    if invalid.any():
        raise ValueError(f"Supply ISO dates (YYYY-MM-DD) for {values.name}. Check row {values[invalid].index[0]}.")
    return dates


def bond_market(rows, issuer, currency, market):
    """Validate a single market across all included dates, before splitting by date."""
    markets = {"US Treasury": ("USD", ("us treasury", "us", "usa", "ust", "us treasuries")),
               "German federal": ("EUR", ("german federal", "germany", "german", "de", "bund"))}

    def single(field, default):
        if field not in rows:
            return default
        values = rows[field].dropna()
        values = values[~values.str.lower().isin(MISSING)]
        if values.empty:
            return default
        if field == "market":
            values = values.str.lower().replace({a: k for k, (_, aliases) in markets.items() for a in aliases})
        if values.str.upper().nunique() > 1:
            raise ValueError(f"Provide one common {field} for the selected bonds.")
        return values.iloc[0]

    issuer = single("issuer", issuer)
    currency = (single("currency", currency) or "").upper()
    convention = single("market", market)
    market = market or convention
    if market in markets:
        issuer = issuer or market
        currency = currency or markets[market][0]
    if market not in markets or convention != market or currency != markets[market][0]:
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
    if "_error" in frame and frame._error.notna().any():
        raise ValueError(frame._error.dropna().iloc[0])
    mapping = {k: v for k, v in mapping.items() if not k.startswith("_")}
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


def bond_sample(frame, start, asof, mapping=None):
    """Use the same calendar and publication cutoff for market detection, summaries and calibration."""
    if mapping is None:
        mapping = {key: key for key in frame}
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
    return dates, eligible, asof


def bond_history(frame, mapping, issuer, currency, market, start=None, asof=None):
    """Split before inspecting terms or prices. A later release cannot revise the entry sample."""
    dates, eligible, asof = bond_sample(frame, start, asof, mapping)
    raw = frame.loc[eligible, list(mapping.values())].set_axis(list(mapping), axis=1)
    # A field first supplied after the cutoff cannot change the historical specification.
    raw = raw.drop(columns=[key for key in raw if key in ("_location", "_source") or
                            key not in BOND_REQUIRED and raw[key].fillna("").str.lower().isin(MISSING).all()])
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

    return dict(history=sections(eligible), future=sections(dates > asof), asof=asof, digest=digest, sample=raw.index,
                fields=[k for k in raw if not k.startswith("_")], issuer=terms[0], currency=terms[1], market=terms[2])


def _choose(a, b, field, options, message):
    """Require a choice when interpretations disagree and neither fits strictly more rows."""
    if a.equals(b):
        return a
    only_a = (a.notna() & b.isna()).any()
    only_b = (b.notna() & a.isna()).any()
    if only_a == only_b:
        raise Ambiguous(field, options, message)
    return a if only_a else b


def _dates(text, date_format, asof=None, available=None):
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
    if available is not None:
        eligible &= available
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


def _check_cached(file, text):
    missing = text.eq(UNCACHED)
    if missing.any():
        raise ValueError(f"{file.name} · {text.name} · row {missing.idxmax()} · {UNCACHED}.")


def _quotes(file, pos, selected, dates, unit, decimal, eligible):
    """Infer a convention across the eligible field, then check duplicates within one series."""
    unit = (unit or "").strip()
    unit = {"percent": "%", "bp": "bp", "bps": "bp", "decimal": "decimal"}.get(unit.lower(), unit)
    column = file.column(pos)
    if column in file.raw.attrs.get("percent", ()):
        if unit and unit != "decimal":
            raise ValueError(f"{file.name} · {column} · Excel percentages are stored as decimals. Choose decimal.")
        unit = "decimal"
    if not decimal and column in file.raw.attrs.get("numeric", ()):
        decimal = "."
    text = file.raw.loc[eligible, column]
    index = text.index[selected.loc[text.index]]
    _check_cached(file, text.loc[index])
    values = _numbers(text.str.removesuffix("%").str.strip(), decimal)
    text, values, dates = text.loc[index], values.loc[index], dates.loc[index]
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
    source = f"{file.name} · {column}" + (f" · {name}" if file.series is not None else "")
    if rows.empty:
        raise ValueError(f"{source} has no finite quotes with valid dates.")
    conflict = rows.groupby("date").value.transform("nunique").gt(1)
    if conflict.any():
        day = rows.date[conflict].iloc[0]
        numbers = ", ".join(map(str, rows.index[rows.date == day]))
        raise ValueError(f"{source}. Conflicting values on {day:%Y-%m-%d} in rows "
                         f"{numbers}. Resolve them in the source.")
    quotes = rows.drop_duplicates("date").set_index("date").value.sort_index().rename(name)
    quotes.attrs.update(unit=unit or AS_QUOTED, frequency=_frequency(quotes.index), source=file.name)
    counts = {"blank rows": file.blanks, "missing quotes": (dates.notna() & missing).sum(),
              "identical duplicates": len(rows) - len(quotes)}
    details = [f"{reason} {n}" for reason, n in counts.items() if n]
    for reason, mask in (("invalid dates", dates.isna()), ("invalid numbers", dates.notna() & ~missing & ~valid)):
        if mask.any():
            details.append(f"{reason} {mask.sum()} (first at row {mask.idxmax()})")
    excluded = " · ".join(details)
    return quotes, f"Excluded · {excluded}" if excluded else ""


def clean(file, pos, unit=None, date_format=None, decimal=None):
    selected = file.rows(pos)
    dates = file.raw.iloc[:, file.date]
    _check_cached(file, dates[selected])
    return _quotes(file, pos, selected, _dates(dates, date_format), unit, decimal, slice(None))


def asof_quotes(file, pos, unit, asof, date_format=None, decimal=None, *, start=None):
    """Partition rows before interpreting numbers or resolving duplicate observations."""
    selected = file.rows(pos)
    raw = file.raw
    observation = raw.iloc[:, file.date]
    if file.publication is None:
        _check_cached(file, observation[selected])
        published = dates = _dates(observation, date_format, asof)
    else:
        release = raw.iloc[:, file.publication]
        published = _dates(release, date_format, asof)
        released = None if asof is None else published <= asof
        _check_cached(file, observation[selected if released is None else selected & released])
        dates = _dates(observation, date_format, asof, released)
        _check_cached(file, release[selected if asof is None else selected & (dates <= asof)])
    known = dates.notna() & published.notna()
    available = known if asof is None else known & (dates <= asof) & (published <= asof)
    eligible = available if start is None else available & (dates >= pd.Timestamp(start))
    if not (selected & eligible).any():
        raise ValueError(f"{file.name} · {file.labels[pos]} · No quotes available in the selected period.")
    quotes, note = _quotes(file, pos, selected, dates, unit, decimal, eligible)
    # A short interval can obscure the source cadence. Use only its available calendar as a fallback.
    frequency = source_frequency(quotes.index)
    if not frequency and start is not None:
        calendar = dates[selected & available & ~raw[file.column(pos)].str.lower().isin(MISSING)]
        frequency = source_frequency(pd.DatetimeIndex(calendar.unique()).sort_values())
    quotes.attrs["source_frequency"] = frequency
    columns = [raw.columns[c] for c in (file.date, file.publication, file.series) if c is not None]
    history = raw.loc[selected & eligible, columns + [file.column(pos)]]
    quotes.attrs["digest"] = sha256(history.to_csv(index=False).encode()).hexdigest()
    unknown = selected & ~known
    quotes.attrs["excluded"] = len(history) + file.blanks + unknown.sum() - len(quotes)
    if unknown.any():
        problem = f"invalid dates {unknown.sum()} (first at row {unknown.idxmax()})"
        note = f"{note} · {problem}" if note else f"Excluded · {problem}"
    later = quotes.iloc[:0]
    after = known & (dates > asof) if asof is not None else False
    if (selected & after).any():
        try:
            later, _ = _quotes(file, pos, selected, dates, unit, decimal, after)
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


def _tenors(name):
    pattern = r"(\d+(?:[.,]\d+)?)[\s_-]*(MONTHS?|MOS?|M|YEARS?|YRS?|Y)(?![A-Z])"
    return [float(t.replace(",", ".")) / (12 if u.startswith("M") else 1)
            for t, u in re.findall(pattern, name.upper())]


def instrument(label, market, tenor_unit=None):
    """Suggest metadata from explicit tenors and standard rate series identifiers."""
    name = label.upper()
    rate = re.fullmatch(r"(DGS|DFII|ECB)(\d+)(MO|Y)?A?", name)
    tenors = _tenors(name)
    result = {"Unit": "%" if rate else ""}
    if market in ("Yield curve", "Sovereign CDS"):
        years = tenors[-1] if len(tenors) == 1 else np.nan
        if rate:
            years = float(rate[2]) / (12 if rate[3] == "MO" else 1)
        elif tenor_unit in ("Months", "Years") and re.fullmatch(r"\d+(?:[.,]\d+)?", name):
            years = float(name.replace(",", ".")) / (12 if tenor_unit == "Months" else 1)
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


def series_instrument(file, pos, market, tenor_unit=None):
    result = instrument(file.labels[pos], market, tenor_unit or file.tenor_unit)
    column = file.column(pos)
    metadata = file.raw.attrs.get("metadata", {}).get(column, {})
    description = metadata.get("description", "").lower()
    if (market == "Yield curve" and description.startswith("yields on australian government")
            and "interpolated" in description):
        years = _tenors(description)
        if len(years) == 1:
            result["Maturity"] = years[0]
        result["Curve"] = "Australian indexed" if "indexed" in description else "Australian nominal"
    field = (column + " " + metadata.get("units", "")).lower().replace("_", " ")
    if column in file.raw.attrs.get("percent", ()) or re.search(r"\bdecimal\b", field):
        result["Unit"] = "decimal"
    elif re.search(r"\b(?:bps?|basis points?)\b", field):
        result["Unit"] = "bp"
    elif "%" in field or re.search(r"\b(?:per ?cent|pct)\b", field):
        result["Unit"] = "%"
    elif not result["Unit"]:
        selected = file.rows(pos)
        if file.available is not None:
            selected &= file.available
        values = file.raw.loc[selected, column]
        text = values[~values.str.lower().isin(MISSING)]
        if not text.empty and text.str.endswith("%").all():
            result["Unit"] = "%"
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
    if market == "Yield curve" and any(len(_tenors(c)) > 1 for c in meta.Column):
        raise ValueError("A series containing multiple tenors cannot represent one constant maturity.")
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
