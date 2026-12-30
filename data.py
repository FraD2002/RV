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


def _data_dir(repo):
    """Prefer the configured root, then local data, then a shared sibling directory."""
    if configured := os.getenv("RV_DATA_DIR"):
        return Path(configured).expanduser()
    local, shared = repo / "data", repo.parent / "data"
    if not (local / "raw").is_dir() and (shared / "raw").is_dir():
        return shared
    return local


DATA_DIR = _data_dir(Path(__file__).resolve().parent).resolve()
RAW_DIR = DATA_DIR / "raw"
EXTENSIONS = {".csv", ".txt", ".tsv", ".xlsx"}
UNCACHED = "Formula without a cached value"
AS_QUOTED = "as quoted"
FACTORS = {"bp": 1, "%": 100, "decimal": 10000}
FREQUENCIES = {"Daily": 252, "Weekly": 52, "Monthly": 12, "Quarterly": 4, "Annual": 1}
PERIOD = {"Weekly": "W-FRI", "Monthly": "M", "Quarterly": "Q", "Annual": "Y"}
MISSING = {"", "na", "n/a", "#n/a", "nan", "null", "none", "-", "--", "."}
DATE = re.compile(r"(?:\d{1,4}[-./]\d{1,2}[-./]\d{1,4}|\d{8})")


def local_files(folder="market_series"):
    """List files from the selected directory first, followed by legacy files in data/raw."""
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


def _csv_rows(content, delimiter, last):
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
            if last is not None and number > last:
                break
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


def _excel_rows(content, sheet, last):
    records, numeric, percent = {}, {}, {}
    with _workbook(content) as book, _workbook(content, cached=True) as stored:
        ws = book[sheet] if sheet else book.worksheets[0]
        # Ignore dimensions inflated by formatting outside the table.
        ws.reset_dimensions()
        stored[ws.title].reset_dimensions()
        cached = stored[ws.title].rows
        cached_row = 0
        for number, cells in enumerate(ws.iter_rows(max_row=last), 1):
            row = []
            for i, cell in enumerate(cells):
                if cell.data_type == "f":
                    # Read only the saved result, never the expression or its linked source.
                    while cached_row < number:
                        values = next(cached)
                        cached_row += 1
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


def read_table(content, name, sheet=None, header=None, delimiter=None, first=None, last=None):
    """Keep raw strings, source row numbers and Excel number conventions for both routes."""
    if (first is not None and first <= (header or 0)) or (last is not None and last < (first or 1)):
        raise ValueError("Check the header and data rows. Use one-based row numbers in order.")
    excel = Path(name).suffix.lower() == ".xlsx"
    if excel:
        records, sheet, numeric, percent = _excel_rows(content, sheet, last)
        blanks = max(records, default=0) - len(records)
        delimiter = None
    else:
        records, blanks, delimiter = _csv_rows(content, delimiter, last)
        numeric, percent = {}, {}
    if not records:
        raise ValueError("No data rows.")
    footer = 0
    while records and last is None:
        fields = [v for v in records[next(reversed(records))] if v]
        if not (re.match(r"[*†‡]|\d+\)", fields[0]) or len(fields) == 1 and
                re.match(r"(?:sources?|notes?|footnotes?|quelle|hinweis)\b", fields[0], re.I)):
            break
        records.popitem()
        footer += 1
    if header is None:
        headings = _headings({n: r for n, r in records.items() if n < first} if first else records)
    else:
        headings = [header] if header else []
    header = headings[-1] if headings else 0
    if header and header not in records:
        raise ValueError(f"Header row {header} is missing or empty.")
    first = first or header + 1
    titles = [row for n, row in records.items() if n < first and n not in headings]
    rows = {n: row for n, row in records.items() if n >= first}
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
                       footer=footer, numeric=[v for i, v in enumerate(names) if numeric.get(i, 0) >= first],
                       percent=[v for i, v in enumerate(names) if percent.get(i, 0) >= first])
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


def series_availability(frame, date, publication, date_format, start, asof):
    """Keep only observation and release dates inside the information set for field inference."""
    published = _releases(frame[publication], date_format, asof).dt.normalize() <= asof if publication else None
    dates = _dates(frame[date], date_format, asof, published)
    available = dates <= asof
    if start:
        available &= dates >= pd.Timestamp(start)
    if published is not None:
        available &= published
    return available


def common_cutoff(columns):
    """Find the last shared observation date before checking releases and resolving revisions."""
    common = None
    for file, pos in columns.values():
        frame = file.raw
        formats = frame.attrs["formats"]
        rows = frame.loc[file.rows(pos)]
        dates = _dates(rows.iloc[:, file.date], formats["date_format"])
        text = rows[file.column(pos)].str.removesuffix("%").str.strip()
        valid = np.isfinite(_numbers(text, formats["decimal"] or "."))
        if not formats["decimal"] and text.str.contains(",").any():
            valid |= np.isfinite(_numbers(text, ","))
        index = pd.DatetimeIndex(dates[valid].dropna().unique())
        common = index if common is None else common.intersection(index)
    if common is None or common.empty:
        raise ValueError("The selected series have no common observation dates.")
    return common.max()


def series_file(frame, name, digest, date, publication=None, series=None, quote=None, *, asof=None, start=None,
                date_format=None):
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
        available = series_availability(frame, date, publication, date_format, start, asof)
        if not available.any():
            raise ValueError(f"{name} · No quotes available in the selected period.")
    sample = frame if available is None else frame.loc[available]
    tenor_unit = None
    if series is not None:
        ids = sample[series]
        missing = ids.str.lower().isin(MISSING) | ids.eq(UNCACHED)
        if missing.any():
            row = missing.idxmax()
            problem = UNCACHED if ids.at[row] == UNCACHED else "Missing series identifier"
            raise ValueError(f"{name} · {series} · row {row} · {problem}.")
        labels = dict(enumerate(ids[~missing].unique(), len(frame.columns)))
        defaults = list(labels)
        tenor = re.fullmatch(_TENOR, _field(series))
        if tenor and tenor[1]:
            tenor_unit = "Months" if tenor[1].startswith("m") else "Years"
    else:
        labels, defaults = {}, []
        metadata = (_IDENTIFIER + "|" + _TENOR + r"|.*(?:date|volume|flag|count|identifier|code)|timestamp|status"
                    r"|frequency|currency|revision|(?:source)?vintage|rowid|rownumber|metadata|publication|published|publishedat|availableat")
        for i, label in enumerate(frame):
            if label in columns:
                continue
            text = sample[label].str.removesuffix("%").str.strip()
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
_STATUS = ("benchmark", "on_the_run", "first_off_the_run")
_AUCTION = ("issue_date", "original_tenor", "offered_tenor", "auction_date", "reopening")
BILL_FIELDS = ("bill_discount", "bill_bey", "bill_discount_pct", "bill_bey_pct")
_BASKETS = ("deliverable", "current_ctd", "recent_ctd", "expected_ctd")
BASKET_PREFIXES = tuple(key + "_" for key in _BASKETS)
_DAILY = ("repo_specialness_bp", "repo_rate_pct", "bid_ask_price", "net_flow_bn", "price_variance", *_STATUS)
_REPO = ("repo_tenor", "repo_currency", "repo_date", "repo_source")
_DETAILS = ("contract", "product_id", "exchange", "expiry_date", "forecast_date", "ctd_lookback_days",
            *_REPO, "gc_rate_bp", "specific_rate_bp", "flow_horizon",
            "bid_price", "ask_price", "bid_timestamp", "ask_timestamp", "valid_to_date", *_BASKETS)
_PROVENANCE = ("quote_source", "quote_side", "quote_timestamp", "available_timestamp", "time_zone", "vintage")
_MARKETS = {"US Treasury": ("USD", ("us treasury", "us", "usa", "ust", "us treasuries")),
            "German federal": ("EUR", ("german federal", "germany", "german", "de", "bund"))}
_BOND_ALIASES = {
    **dict.fromkeys((*_DETAILS, *_PROVENANCE, *_DAILY), ""),
    "quote_date": "date trade_date observation_date valuation_date pricing_date as_of as_of_date datum",
    "issue_id": "id isin cusip security_id bond_id identifier",
    "settlement_date": "settlement settle_date settle",
    "maturity_date": "maturity redemption_date mat_date faelligkeit faellig_am",
    "coupon_pct": "coupon coupon_rate coupon_percent annual_coupon annual_coupon_pct coupon_decimal "
                  "annual_coupon_decimal cpn kupon kupon_pct zinssatz interest_rate",
    "frequency": "coupon_frequency payments_per_year coupons_per_year freq",
    "price": "market_price px_last bid ask buy sell eod end_of_day end_of_day_price closing_price kurs",
    "dirty_price": "dirty full_price price_dirty kurs_mit_stueckzinsen", "clean_price": "clean price_clean flat_price",
    "accrued": "accrued_interest ai stueckzinsen",
    "issuer": "issuer_name", "currency": "ccy", "market": "market_convention convention",
    "available_date": "availability_date publication_date release_date published",
    "issue_date": "original_issue_date issuance_date", "effective_date": "effective_from valid_from",
    "auction_date": "auction_day", "reopening": "is_reopening reopened",
    "original_tenor": "original_term original_tenor_years original_term_years original_security_term",
    "offered_tenor": "security_term offered_term offering_term",
    "issuance_complete": "issuance_history_complete complete_issuance_history",
    "bill_discount": "bill_discount_decimal bank_discount_decimal bank_discount_rate_decimal",
    "bill_discount_pct": "bill_discount_percent bank_discount_pct bank_discount_rate_pct discount_rate_pct",
    "bill_bey": "bill_bey_decimal bond_equivalent_yield_decimal coupon_equivalent_decimal",
    "bill_bey_pct": "bill_bey_percent bond_equivalent_yield_pct coupon_equivalent_pct coupon_equivalent_yield_pct",
    "amount_outstanding_bn": "outstanding_bn amount_outstanding_billions",
    "amount_outstanding_mn": "outstanding_mn amount_outstanding_millions",
    "net_flow_bn": "market_flow_bn flow_bn net_flow_billions", "net_flow_mn": "market_flow_mn flow_mn",
    "flow_horizon": "flow_window flow_period", "repo_specialness_bp": "specialness_bp repo_specialness_bps",
    "repo_rate_pct": "repo_rate_percent repo_rate_pct_p_a", "gc_rate_bp": "gc_repo_bp gc_repo_rate_bp",
    "specific_rate_bp": "specific_repo_bp specific_repo_rate_bp",
    "gc_rate_pct": "gc_repo_pct gc_repo_rate_pct", "specific_rate_pct": "specific_repo_pct specific_repo_rate_pct",
    "gc_rate_decimal": "gc_repo_decimal", "specific_rate_decimal": "specific_repo_decimal",
    "bid_ask_price": "bid_ask_price_width price_bid_ask_spread bid_ask_spread_price",
    "contract": "contract_id futures_contract", "exchange": "venue", "product_id": "futures_product",
    "expiry_date": "expiry contract_expiry contract_expiry_date", "valid_to_date": "valid_to valid_until",
    "deliverable": "eligible basket_membership deliverable_flag", "ctd_lookback_days": "lookback_days",
    "current_ctd": "ctd is_ctd", "recent_ctd": "prior_ctd", "expected_ctd": "ctd_probability",
    "benchmark": "is_benchmark", "benchmark_id": "benchmark_cusip benchmark_isin",
    "on_the_run": "otr", "first_off_the_run": "first_off_run",
    "available_timestamp": "published_at available_at publication_timestamp",
    "quote_timestamp": "observed_at observation_timestamp", "time_zone": "timezone", "vintage": "source_vintage",
    "issue_volume_bn": "issue_volume_billions volumen_mrd_eur", "issue_volume_mn": "issue_volume_millions volumen_mio_eur",
    "price_variance": "relative_price_variance", "quote_precision": "price_precision",
    "instrument_type": "type bond_type security_type typ gattung", "dated_date": "accrual_start_date",
    "first_coupon_date": "first_coupon first_interest_payment_date", "last_coupon_date": "penultimate_coupon_date",
    "ex_coupon_date": "ex_date", "day_count": "day_count_convention",
    "payment_adjustment": "payment_convention", "inflation_linked": "index_linked tips",
    "floating_rate": "floating floater", "callable": "is_callable", "stripped": "strip",
    "amortising": "amortizing",
}
BOND_LABELS = {"": "Ignore", **{k: k.replace("_", " ").capitalize() for k in _BOND_ALIASES},
               "issue_id": "Issue ID", **{f"issue_part_{i}": f"Issue ID part {i}" for i in (1, 2, 3)},
               "coupon_pct": "Annual coupon",
               "original_tenor": "Original tenor (years or term)",
               "offered_tenor": "Offered tenor (years or term)",
               "bill_discount": "Bill bank discount (decimal)", "bill_discount_pct": "Bill bank discount (%)",
               "bill_bey": "Bond-equivalent yield (decimal)", "bill_bey_pct": "Bond-equivalent yield (%)",
               "frequency": "Payments per year", "price": "Price", "wide_price": "Price by issue ID",
               "amount_outstanding_bn": "Amount outstanding (bn)", "amount_outstanding_mn": "Amount outstanding (mn)",
               "bid_ask_price": "Bid–ask price width", "repo_specialness_bp": "Repo specialness (bp)",
                "repo_rate_pct": "Repo rate (% p.a.)",
               "gc_rate_bp": "GC repo rate (bp)", "specific_rate_bp": "Specific repo rate (bp)",
               "net_flow_bn": "Net flow (bn)", "net_flow_mn": "Net flow (mn)",
               "current_ctd": "Current CTD", "recent_ctd": "Recent CTD", "expected_ctd": "Expected CTD",
               "ctd_lookback_days": "CTD lookback (days)", "product_id": "Product ID",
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
    both_sides = {"bid_price", "ask_price"}.issubset({_bond_name(c) for c in columns})
    for column in columns:
        name = _bond_name(column)
        key = aliases.get(name.replace("_", ""))
        if not key and name.startswith(BASKET_PREFIXES):
            key = name
        if key in ("bid_price", "ask_price") and not both_sides:
            key = "price"
        if key:
            fields.setdefault(key, []).append(column)
    return fields


def coupon_unit(frame, column):
    """Use only the mapped field's explicit units and stored Excel representation."""
    name = _bond_name(column)
    if column in frame.attrs.get("percent", ()) or "decimal" in name:
        return "Decimal"
    if re.search("pct|percent", name) or frame[column].str.endswith("%").any():
        return "Percent"


def bill_mask(rows):
    """Keep bill inputs separate from coupon issues."""
    mask = rows.filter(items=BILL_FIELDS).replace("", np.nan).notna().any(axis=1)
    if "instrument_type" in rows:
        mask |= rows.instrument_type.astype("str").str.contains(r"\bt?bills?\b", case=False, na=False)
    return mask


def _tenor_years(values):
    """Original and offered terms may be numeric, 13-Week or 9-Year 11-Month."""
    term = values.str.extract(r"(?i)^([\d.,]+)\s*-?\s*(week|wk|w|month|mo|m|year|yr|y)?s?"
                              r"(?:\s+(\d+)\s*-?\s*(?:month|mo|m)s?)?$")
    years = pd.to_numeric(term[0].str.replace(",", "."), errors="coerce")
    divisor = term[1].str.lower().str[0].map({"w": 52, "m": 12, "y": 1}).fillna(1)
    result = years / divisor + pd.to_numeric(term[2]).fillna(0) / 12
    return result.where(result > 0)


def bond_layout(frame, terms=False):
    """Suggest roles from headings alone. The analyst can override every field."""
    fields = bond_fields(frame)
    names = {col: key for key, columns in fields.items() for col in columns}
    mapping = {col: names.get(col, "") for col in frame}
    standard = set(BOND_REQUIRED).issubset(frame) and frame.attrs.get("delimiter") == ","
    prices = []
    # On a reopening, the issue date of this auction can differ from the original issue date.
    for column, key in mapping.items():
        name = _bond_name(column).replace("_", "")
        if name == "issuedate" and len(fields.get("issue_date", [])) > 1:
            mapping[column] = "effective_date" if terms and not {"auction_date", "quote_date"} & fields.keys() else ""
        if key == "issuance_complete" and not terms:
            mapping[column] = ""
        if terms and key == "quote_date":
            mapping[column] = "effective_date"
        elif terms and key in ("price", "clean_price", "dirty_price", *BILL_FIELDS):
            mapping[column] = ""
    if not terms and "issue_id" not in fields and "quote_date" in fields:
        for col in frame:
            if not mapping[col] and re.fullmatch(r"(?:[A-Z]{2}[A-Z0-9]{9}\d|[A-Z0-9]{8}\d|\d+)", col):
                mapping[col] = "wide_price"
    elif not terms and len(fields.get("price", [])) > 1:
        prices = fields["price"]
        mapping.update(dict.fromkeys(prices, ""))
    return dict(mapping=mapping, decimal="." if standard else None, prices=prices)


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
    if field == "expected_ctd" or field.startswith("expected_ctd_"):
        return "Probability, 0 to 1"
    if field.startswith(BASKET_PREFIXES) or field in (*_BOND_FLAGS, *_STATUS, *_BASKETS, "reopening", "issuance_complete"):
        return "Yes / No"
    if field.endswith("_bp"):
        return "Basis points"
    if field.endswith(("_rate_pct", "_rate_decimal")) or field in BILL_FIELDS:
        return "Percent" if field.endswith("_pct") else "Decimal"
    if field in ("bid_price", "ask_price", "bid_ask_price"):
        return "Per 100"
    return {"": "", "coupon_pct": coupon_unit or "Select unit", "frequency": "Per year",
            "amount_outstanding_bn": "Billions", "amount_outstanding_mn": "Millions",
            "net_flow_bn": "Signed billions", "net_flow_mn": "Signed millions", "ctd_lookback_days": "Days",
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


def _valid_issue_id(value):
    """Validate a split ISIN or CUSIP, including its check digit."""
    if not re.fullmatch(r"(?:[A-Z]{2}[A-Z0-9]{9}|[A-Z0-9]{8})\d", value):
        return False
    digits = [int(c, 36) for c in value]
    if len(value) == 12:  # ISIN expands letters to two digits before applying the weights.
        digits = list(map(int, "".join(map(str, digits))))
    return sum(sum(divmod(n * (1 + i % 2), 10)) for i, n in enumerate(reversed(digits))) % 10 == 0


def _optional(key):
    return (key in (*_DETAILS, *_DAILY, "amount_outstanding_bn", *_AUCTION)
            or key.startswith(BASKET_PREFIXES))


def map_bonds(frame, mapping, *, source="", quote_date=None, coupon_unit=None, date_format=None,
              decimal=None, terms=False, price_basis=None, asof=None, start=None, classifications=None):
    """Convert one editable source to the same fields as a standard long bond CSV."""
    rows = pd.DataFrame(index=frame.index)
    rows["_source"] = source
    rows["_row"] = frame.index
    rows["_location"] = [f"{source}, row {i}" if source else f"row {i}" for i in frame.index]
    eligible = pd.Series(True, index=frame.index)
    if not terms:
        dates = bond_quote_dates(frame, mapping, quote_date, date_format, asof)
        rows["quote_date"] = dates.dt.strftime("%Y-%m-%d")
        if start:
            eligible &= dates >= pd.Timestamp(start)
        if asof is not None:
            eligible &= dates <= pd.Timestamp(asof)
    if asof is not None and "available_timestamp" in mapping.values():
        fields = {col: key for col, key in mapping.items() if key in ("available_timestamp", "time_zone")}
        release = _instant(frame[list(fields)].rename(columns=fields), "available_timestamp")
        eligible &= release.isna() | release.dt.normalize().le(asof)
    parts = sorted((key, col) for col, key in mapping.items() if key.startswith("issue_part_"))
    if parts:
        if "issue_id" in mapping.values() or len(parts) < 2 or any(
                key != f"issue_part_{i}" for i, (key, _) in enumerate(parts, 1)):
            raise ValueError("Map one complete issue ID or consecutive ID parts starting at 1.")
        values = frame[[col for _, col in parts]]
        rows["issue_id"] = values.agg("".join, axis=1)
        bad = values.eq("").any(axis=1) | ~rows.issue_id.map(_valid_issue_id)
        if bad.any():
            rows.loc[bad, "_error"] = "Check the assembled ISIN or CUSIP at " + rows._location[bad]
    wide = []
    for column in sorted(frame, key=lambda c: mapping.get(c) not in ("available_date", "effective_date")):
        key = mapping.get(column)
        if not key or key.startswith("issue_part_") or key == "quote_date" and not terms:
            continue
        if key == "quote_date":
            key = "effective_date"
        if key in ("price", "wide_price", "dirty_price", "clean_price") and re.search(
                r"yield|rendite|ytm|fitted|spread|redemption", column, re.I):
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
        if key in BILL_FIELDS:
            key = key.removesuffix("_pct")
        if key.endswith(("_rate_pct", "_rate_decimal")) and key != "repo_rate_pct":
            key = key.rsplit("_", 1)[0] + "_bp"
        if key in rows:
            raise ValueError(f"Choose one column for {BOND_LABELS.get(key, key)}.")
        raw = frame[column].str.strip()
        values = raw.mask(raw.str.lower().isin(MISSING))
        if key in ("bid_price", "ask_price", "bid_ask_price") and re.search(r"yield|ytm|rendite|bps?\b|%", column, re.I):
            raise ValueError(f"{column} is not a price per 100.")
        if mapping[column].endswith("_bp") and re.search(r"percent|decimal|pct|%", column, re.I):
            raise ValueError(f"{column} requires an explicit conversion to basis points.")
        invalid = values.eq(UNCACHED)
        if key.endswith("_date"):
            try:
                dates = _bond_values(values, _dates, date_format, eligible)
            except Ambiguous:
                if not _optional(key):
                    raise
                dates = pd.Series(pd.NaT, index=values.index)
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
        elif key in ("original_tenor", "offered_tenor"):
            rows[key] = _tenor_years(values).astype("str")
        elif key == "issuance_complete":
            if terms:
                rows[key] = values
        elif key == "instrument_type":
            rows[key] = values.replace(classifications or {})
            if values.isna().any():
                rows["_missing_type"] = values.isna()
        elif (key in ("issue_id", "benchmark_id", "market", "issuer", "currency", "day_count", "payment_adjustment",
                      "contract", "product_id", "exchange", *_REPO, "flow_horizon",
                      "bid_timestamp", "ask_timestamp", "reopening", *_PROVENANCE, *_BOND_FLAGS, *_STATUS, *_BASKETS)
              or key.startswith(BASKET_PREFIXES)):
            rows[key] = values
        else:
            if key == "frequency":
                values = values.str.lower().replace({"annual": "1", "semiannual": "2", "semi-annual": "2"})
            if key == "coupon_pct" and values.notna().any():
                if coupon_unit not in ("Decimal", "Percent"):
                    raise ValueError(f"Specify percent or decimal units for {column}.")
                if column in frame.attrs.get("percent", ()) and coupon_unit != "Decimal":
                    raise ValueError(f"{column} is stored as a decimal with Excel percentage formatting.")
                if coupon_unit == "Decimal" and (values.str.endswith("%") & eligible).any():
                    raise ValueError(f"{column} contains % signs. Choose Percent.")
                values = values.str.removesuffix("%").str.strip()
            if key in BILL_FIELDS and mapping[column] == key and (values.str.endswith("%") & eligible).any():
                raise ValueError(f"{column} contains % signs. Map the corresponding percent field.")
            if mapping[column].endswith("_rate_pct") or key in BILL_FIELDS:
                values = values.str.removesuffix("%")
            mark = "." if column in frame.attrs.get("numeric", ()) else decimal
            try:
                numbers = _bond_values(values, _numbers, mark, eligible)
            except Ambiguous:
                if not _optional(key):
                    raise
                numbers = pd.Series(np.nan, index=values.index)
            if key == "coupon_pct" and coupon_unit == "Decimal":
                numbers = numbers.map(lambda x: float(Decimal(str(x)) * 100), na_action="ignore")
            if key in BILL_FIELDS and mapping[column].endswith("_pct") and column not in frame.attrs.get("percent", ()):
                numbers /= 100
            if mapping[column].endswith("_mn"):
                numbers /= 1000
            if key == "repo_rate_pct" and column in frame.attrs.get("percent", ()):
                numbers *= 100
            if key.endswith("_rate_bp"):
                if column in frame.attrs.get("percent", ()) or mapping[column].endswith("_decimal"):
                    numbers *= 10000
                elif mapping[column].endswith("_pct"):
                    numbers *= 100
            invalid |= values.notna() & ~np.isfinite(numbers)
            rows[key] = numbers.astype("str")
        if invalid.any() and not _optional(key):
            rows.loc[invalid, "_error"] = (rows._location[invalid] + f", {column}. Check " + raw[invalid] + ".")
    if "reopening" in rows:
        # A reopening's issue date need not describe the original note.
        reopened = rows.reopening.str.lower().isin(["yes", "y", "true", "1", "1.0"])
        for column, key in mapping.items():
            if key == "issue_date" and _bond_name(column).replace("_", "") == "issuedate":
                rows.loc[reopened, key] = np.nan
    if "benchmark_id" in rows:
        identifiers = rows.pop("benchmark_id")
        if "benchmark" in rows:
            raise ValueError("Use either benchmark IDs or a benchmark flag.")
        if "issue_id" not in rows:
            rows["issue_id"] = identifiers
        rows["benchmark"] = rows.issue_id.eq(identifiers).astype("str").where(identifiers.notna())
    if "available_timestamp" in rows:
        release = _instant(rows, "available_timestamp").dt.strftime("%Y-%m-%d")
        if not terms:
            invalid = rows.available_timestamp.notna() & release.isna()
            rows.loc[invalid, "_error"] = "Invalid availability timestamp or missing time zone at " + rows._location[invalid]
        if "available_date" in rows:
            release = pd.concat([release, rows.available_date], axis=1).fillna("").max(axis=1).replace("", np.nan)
        rows["available_date"] = release
    if wide:
        if any(c in rows for c in ("issue_id", "clean_price", "dirty_price")):
            raise ValueError("Use either price columns named by issue ID or one row per issue.")
        rows = rows.melt(rows.columns.difference(wide, sort=False), sorted(wide), "issue_id", price_basis)
    if "issue_id" not in rows:
        raise ValueError("Map an issue ID such as ISIN or CUSIP.")
    if not terms and not {"dirty_price", "clean_price", *BILL_FIELDS}.intersection(rows):
        raise ValueError("Map an observed clean or dirty price per 100, or a Treasury bill rate with its units.")
    if terms:
        rows = rows.loc[eligible | rows.issue_id.notna()]
    else:
        rows = rows.loc[rows.quote_date.notna()]
    return rows.sort_index(axis=1).reset_index(drop=True)


def _instant(rows, field):
    """Compare timestamped records only on clocks with an offset or an explicit source zone."""
    text = rows[field]
    offset = text.str.contains(r"(?:Z|[+-]\d\d:?\d\d)$", na=False)
    times = pd.to_datetime(text.where(offset), format="mixed", utc=True, errors="coerce")
    if "time_zone" in rows:
        for zone, block in rows[~offset].groupby("time_zone"):
            local = pd.to_datetime(block[field], format="mixed", errors="coerce")
            try:
                times.loc[block.index] = local.dt.tz_localize(zone, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
            except (KeyError, ValueError):
                continue
    return times.dt.tz_localize(None)


def _cutoff(rows, date, timestamp):
    """Date-only availability means close of day. A later stated publication date still binds."""
    day = pd.to_datetime(date, errors="coerce")
    end = day + pd.Timedelta(days=1, nanoseconds=-1)
    if timestamp not in rows:
        return end
    instant = _instant(rows, timestamp)
    later = day.gt(instant.dt.normalize()) if timestamp == "available_timestamp" else False
    return end.where(rows[timestamp].isna() | later, instant)


def _expiry(key):
    match = re.search(r"_(\d{4})_?(\d\d)_?(\d\d)$", key)
    return "-".join(match.groups()) if match else None


def _valid_on(rows, key, day):
    """Stocks and auction information persist unless explicitly superseded or expired."""
    start = rows.effective_date
    valid = start.eq(day)
    if key in ("amount_outstanding_bn", *_AUCTION):
        valid = start.le(day)
    elif key in _STATUS or key.startswith("deliverable_"):
        valid |= start.ne("") & start.le(day) & day.le(rows.valid_to_date)
        if key.startswith("deliverable_"):
            valid &= day.le(_expiry(key) or "")
    return valid & (rows.valid_to_date.eq("") | day.le(rows.valid_to_date))


def _issue_data(rows, day, market):
    """Build dated features before joining. Never infer membership from a bond's maturity."""
    def value(key):
        return rows[key] if key in rows else pd.Series(index=rows.index, dtype="str")

    if "quote_date" in rows and "auction_date" in rows:
        future = rows.auction_date.gt(day)
        rows.loc[future, rows.columns.intersection(("reopening", *_STATUS))] = np.nan
    if {"gc_rate_bp", "specific_rate_bp"} <= set(rows):
        spread = pd.to_numeric(rows.gc_rate_bp) - pd.to_numeric(rows.specific_rate_bp)
        rows["repo_specialness_bp"] = value("repo_specialness_bp").fillna(
            spread.where(value("repo_tenor").notna()).astype("str"))
    if "specific_rate_bp" in rows:
        specific = pd.to_numeric(rows.specific_rate_bp) / 100
        rows["repo_rate_pct"] = value("repo_rate_pct").fillna(specific.astype("str"))
    rates = [k for k in ("repo_specialness_bp", "repo_rate_pct") if k in rows]
    if rates:
        stale = value("repo_date").notna() & value("repo_date").ne(day)
        foreign = value("repo_currency").notna() & value("repo_currency").str.upper().ne(_MARKETS[market][0])
        rows.loc[stale | foreign, rates] = np.nan

    if {"bid_price", "ask_price"} <= set(rows):
        width = pd.to_numeric(rows.ask_price) - pd.to_numeric(rows.bid_price)
        sides = value("bid_timestamp").notna() | value("ask_timestamp").notna()
        same = ~sides & value("quote_timestamp").str[:10].eq(day)
        if "bid_timestamp" in rows and "ask_timestamp" in rows:
            bid = _instant(rows, "bid_timestamp")
            paired = bid.eq(_instant(rows, "ask_timestamp")) & rows.bid_timestamp.str[:10].eq(day)
            if "quote_timestamp" in rows:
                paired &= rows.quote_timestamp.isna() | bid.le(_instant(rows, "quote_timestamp"))
            same |= paired
            if "quote_date" not in rows:
                rows["_width_at"] = bid.where(paired & value("bid_ask_price").isna())
        rows["bid_ask_price"] = value("bid_ask_price").fillna(width.where(same & width.ge(0)).astype("str"))

    # A long basket becomes one column per actual contract and expiry. Rows keep their source identity.
    expiry = value("expiry_date")
    for field in [c for c in rows if c.startswith(BASKET_PREFIXES) and not _expiry(c)]:
        # Keep the active expiry explicit even when the vendor rolls a single column.
        flags = rows.pop(field)
        for end, block in flags.groupby(expiry):
            rows.loc[block.index, field + "_" + end.replace("-", "_")] = block
    if "contract" in rows and "expiry_date" in rows:
        venue = value("exchange").fillna("") + "_" + value("product_id").fillna("")
        key = (venue.str.strip("_").replace("", np.nan) + "_" + rows.contract + "_" + expiry)
        for label, block in rows.groupby(key):
            for field in _BASKETS:
                if field in block and block[field].notna().any():
                    rows.loc[block.index, field + "_" + _bond_name(label)] = block[field]

    for field in [c for c in rows if c.startswith(BASKET_PREFIXES)]:
        # A wide input must identify a product and an expiry, in the label or an explicit column.
        end = pd.to_datetime(_expiry(field), errors="coerce")
        observation = pd.to_datetime(day, errors="coerce")
        if field.startswith("recent_ctd_"):
            elapsed = (observation - end).dt.days
            valid = elapsed.between(1, pd.to_numeric(value("ctd_lookback_days"), errors="coerce"))
        elif field.startswith("expected_ctd_"):
            valid = observation.lt(end) & value("forecast_date").eq(day)
        else:
            valid = observation.le(end)
        rows[field] = rows[field].where(valid)
    if "quote_date" in rows and {"effective_date", "available_date", "valid_to_date"}.intersection(rows):
        rows["effective_date"] = value("effective_date").fillna(day)
        rows["valid_to_date"] = value("valid_to_date").fillna("")
        known = _cutoff(rows, value("available_date").fillna("1900-01-01"), "available_timestamp")
        known = known.le(_cutoff(rows, day, "quote_timestamp"))
        for key in rows:
            if key in (*_DAILY, "amount_outstanding_bn", *_AUCTION) or key.startswith(BASKET_PREFIXES):
                rows[key] = rows[key].where(known & _valid_on(rows, key, day))
        rows = rows.drop(columns="effective_date")
    if "repo_rate_pct" in rows:
        supplied = rows.repo_rate_pct.notna()
        rows["repo_date"] = value("repo_date").fillna(day).where(supplied)
        rows["repo_currency"] = value("repo_currency").str.upper().fillna(_MARKETS[market][0]).where(supplied)
        origin = value("quote_source").fillna(value("_source"))
        rows["repo_source"] = value("repo_source").fillna(origin).where(supplied)
    keep = ("valid_to_date", *_REPO, "flow_horizon")
    return rows.drop(columns=[c for c in _DETAILS if c not in keep], errors="ignore")


def _match_updates(prices, updates):
    """Select the latest effective record known at the valuation cutoff, including intraday revisions."""
    keys = ["issue_id", "effective_date", "_release"]
    updates = updates.drop_duplicates(subset=updates.columns.difference(["_source", "_location", "_row"]))
    conflict = updates.duplicated(keys, keep=False)
    if conflict.any():
        updates.loc[conflict, "_error"] = "Conflicting terms at " + updates._location[conflict]

    # A late release of an older version must not supersede a newer effective date.
    updates = updates.sort_values(keys).reset_index(drop=True)
    updates["_rank"] = updates.index
    updates = updates.sort_values(["_from", "_rank"])
    updates = updates[updates._rank == updates.groupby("issue_id")._rank.cummax()]
    left = prices[["issue_id"]].assign(_from=prices._cutoff, _order=prices.index)
    left = left.dropna(subset="_from").sort_values("_from")
    matched = pd.merge_asof(left, updates, by="issue_id", on="_from")
    return matched.set_index("_order").reindex(prices.index)


def _issuance_ranks(prices, updates, market):
    """Rank a declared complete, dated Treasury universe before matching its issues to prices."""
    declared = updates.pop("issuance_complete").str.lower().isin(["yes", "y", "true", "1", "1.0"])
    if market != "US Treasury" or not {"original_tenor", "issue_date"} <= set(updates):
        return
    for (day, tenor), ledger in updates.groupby(["effective_date", "original_tenor"]):
        if (not day or not declared.loc[ledger.index].all() or ledger.issue_date.isna().any()
                or ledger.issue_date.gt(day).any() or float(tenor) <= 1):
            continue
        issues = ledger[["issue_id", "issue_date"]].drop_duplicates()
        if len(issues) < 2 or issues.issue_id.duplicated().any() or issues.issue_date.duplicated().any():
            continue
        ordered = issues.sort_values("issue_date", ascending=False).issue_id.to_list()
        use = prices.quote_date.eq(day) & prices.original_tenor.eq(tenor) & prices._cutoff.ge(ledger._from.max())
        if not use.any() or not prices.loc[use, "issue_id"].isin(ordered).all():
            continue
        for field, issue in zip(("on_the_run", "first_off_the_run"), ordered):
            if field not in prices:
                prices[field] = pd.Series(index=prices.index, dtype="str")
            fill = use & prices[field].isna()
            prices.loc[fill, field] = prices.loc[fill, "issue_id"].eq(issue).astype("str")
        if ledger._unknown.any():
            prices["_undated"] = prices.get("_undated", "") + use.map({True: "terms ", False: ""})


def _join_terms(prices, terms, market):
    """Keep contracts and stocks until changed. Match dated market observations separately."""
    def mark_undated(mask, field):
        if mask.any():
            prices["_undated"] = prices.get("_undated", "") + mask.map({True: field + " ", False: ""})

    updates = terms.reset_index(drop=True).copy()
    currency, aliases = _MARKETS[market]
    if "market" in updates:
        updates = updates[updates.market.isna() | updates.market.str.lower().isin(aliases)].copy()
    if "currency" in updates:
        updates = updates[updates.currency.isna() | updates.currency.str.upper().eq(currency)].copy()
    if updates.issue_id.isna().any():
        raise ValueError(f"Missing issue ID at {updates._location[updates.issue_id.isna()].iloc[0]}.")
    for key in ("effective_date", "available_date", "valid_to_date"):
        if key not in updates:
            updates[key] = ""
        updates[key] = updates[key].fillna("")
    prices["_cutoff"] = _cutoff(prices, prices.quote_date, "quote_timestamp")
    updates["_release"] = _cutoff(updates, updates.available_date.replace("", "1900-01-01"), "available_timestamp")
    if "quote_timestamp" in updates:
        observed = _instant(updates, "quote_timestamp")
        updates.loc[updates.quote_timestamp.notna() & observed.isna(), "_release"] = pd.NaT
        updates["_release"] = updates._release.mask(observed.gt(updates._release), observed)
    updates = updates.dropna(subset="_release")
    updates["_unknown"] = updates.available_date.eq("")
    if "auction_date" in updates:
        # When-issued terms may be available from the auction, before first settlement.
        updates["effective_date"] = updates[["effective_date", "auction_date"]].fillna("").max(axis=1)
    dates = updates.effective_date
    if "issue_date" in updates:
        dated = updates.get("auction_date", updates.issue_date).fillna(updates.issue_date)
        dates = pd.concat([dates, dated], axis=1).fillna("").max(axis=1)
    effective = pd.to_datetime(dates.replace("", "1900-01-01"))
    updates["_from"] = updates._release.where(updates._release >= effective, effective)
    updates = _issue_data(updates, updates.effective_date, market)
    attrs = [c for c in updates if c in (*_DAILY, "amount_outstanding_bn", *_AUCTION, "flow_horizon")
             or c.startswith(BASKET_PREFIXES)]
    for key in attrs:
        cols = ["issue_id", "effective_date", "valid_to_date", "_location", "_release", "_from", "_unknown", key]
        if key in ("repo_rate_pct", "repo_specialness_bp"):
            cols.extend(k for k in _REPO if k in updates)
        supplied = updates[key].notna()
        if key == "amount_outstanding_bn":
            supplied &= updates.effective_date.ne("") | updates.available_date.ne("")
        subset = updates.loc[supplied, cols]
        if key == "bid_ask_price" and "_width_at" in updates:
            # The side quotes can arrive later than the other terms on the same row.
            at = updates.loc[supplied, "_width_at"]
            for name in ("_release", "_from"):
                subset[name] = subset[name].mask(at.gt(subset[name]), at)
        matched = _match_updates(prices, subset)
        values = matched[key].where(_valid_on(matched, key, prices.quote_date))
        if "_error" in matched:
            values = values.where(matched._error.isna())
        used = values.notna() & (prices[key].isna() if key in prices else True)
        if key in ("repo_rate_pct", "repo_specialness_bp"):
            # Keep the term and provenance of the same dated revision as the rate.
            copy = used
            if key == "repo_specialness_bp" and "repo_rate_pct" in prices:
                copy = used & prices.repo_rate_pct.isna()
            for field in _REPO if key == "repo_rate_pct" else ("repo_tenor",):
                if field in matched:
                    prices.loc[copy, field] = matched.loc[copy, field]
        mark_undated(used & matched._unknown.eq(True), key)
        if key in prices:
            conflict = prices[key].notna() & values.notna() & prices[key].ne(values)
            values = prices[key].fillna(values).mask(conflict)
        prices[key] = values
    if "issuance_complete" in updates:
        _issuance_ranks(prices, updates, market)
    inherited = updates.drop(columns=[*attrs, "market", "currency", "available_date", "_width_at", *_DETAILS, *_PROVENANCE],
                             errors="ignore")
    terms = [c for c in inherited if c == "_error" or c not in ("issue_id", "effective_date") and not c.startswith("_")]
    inherited = inherited[inherited[terms].notna().any(axis=1)]
    matched = _match_updates(prices, inherited).drop(columns="effective_date")
    prices = prices.drop(columns="_cutoff")
    if "_missing_type" in matched:
        prices["_missing_type"] = matched._missing_type.fillna(False) | prices.get("_missing_type", False)
    needed = prices.reindex(columns=["maturity_date", "coupon_pct"]).isna().any(axis=1) & ~bill_mask(prices)
    quoted = prices.filter(items=["clean_price", "dirty_price"]).notna().any(axis=1)
    problems = pd.Series(index=prices.index, dtype="str")
    problems[needed & quoted & matched._location.isna()] = "Missing applicable terms"
    mark_undated((matched[terms].notna() & prices.reindex(columns=terms).isna()).any(axis=1)
                 & matched._unknown.eq(True), "terms")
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
    if not market and "market" in rows:
        market = bond_market(rows, None, None, None)[2]
    if market not in FREQUENCY:
        raise ValueError("Choose a supported market convention.")
    rows = _issue_data(rows, rows.quote_date, market)
    rows = rows.drop(columns=["expiry_date", "valid_to_date"], errors="ignore")
    if any(c.startswith(BASKET_PREFIXES) for c in rows) and rows.duplicated(["issue_id", "quote_date"]).any():
        # Collapse contracts only when their underlying price and terms agree.
        basket = [c for c in rows if c.startswith(BASKET_PREFIXES)]
        keys = rows.columns.difference([*basket, "_row", "_source", "_location"]).tolist()
        groups = rows.groupby(keys, dropna=False, sort=False)[basket]
        rows[basket] = groups.transform("first").mask(groups.transform("nunique").gt(1))
        rows = rows.drop_duplicates(keys).reset_index(drop=True)
    if terms is not None:
        rows = _join_terms(rows, terms, market)
    for field, term in (("net_flow_bn", "flow_horizon"), ("repo_specialness_bp", "repo_tenor")):
        if field in rows:
            units = rows.get(term, pd.Series(index=rows.index, dtype="str")).where(rows[field].notna()).str.casefold()
            invalid = units.groupby(rows.quote_date).transform("nunique").gt(1)
            if field == "net_flow_bn":
                invalid |= units.isna()
            rows.loc[invalid, field] = np.nan
    if "_missing_type" in rows:
        rows.loc[rows.pop("_missing_type").eq(True) & rows.instrument_type.isna(), "instrument_type"] = "Unknown"
    if settlement_date is not None:
        if rows.quote_date.nunique() != 1:
            raise ValueError("Supply dated settlements for a price history.")
        if "settlement_date" not in rows:
            rows["settlement_date"] = pd.Series(index=rows.index, dtype="str")
        rows["settlement_date"] = rows.settlement_date.fillna(pd.Timestamp(settlement_date).date().isoformat())
    if "settlement_date" not in rows:
        raise ValueError("Supply a settlement date for each quote date.")
    if "coupon_pct" not in rows and bill_mask(rows).all():
        rows["coupon_pct"] = pd.Series(index=rows.index, dtype="str")
    if "maturity_date" not in rows or "coupon_pct" not in rows:
        raise ValueError("Map the maturity date and annual coupon or supply Bond terms.")
    if "frequency" not in rows:
        rows["frequency"] = pd.Series(index=rows.index, dtype="str")
    if market in FREQUENCY:
        rows["frequency"] = rows.frequency.fillna(str(FREQUENCY[market]))
    return rows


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
        values = rows[field].dropna()
        values = values[~values.str.lower().isin(MISSING)]
        if values.empty:
            return default
        if field == "market":
            values = values.str.lower().replace({a: k for k, (_, aliases) in _MARKETS.items() for a in aliases})
        if values.str.upper().nunique() > 1:
            raise ValueError(f"Provide one common {field} for the selected bonds.")
        return values.iloc[0]

    issuer = single("issuer", issuer)
    currency = (single("currency", currency) or "").upper()
    convention = single("market", market)
    market = market or convention
    if market in _MARKETS:
        issuer = issuer or market
        currency = currency or _MARKETS[market][0]
    if market not in _MARKETS or convention != market or currency != _MARKETS[market][0]:
        raise ValueError("Check the market convention and currency. Use USD for US Treasury or EUR for German federal.")
    return issuer, currency, market


def normalize_bonds(frame, mapping, issuer, currency, market):
    """Normalize mapped point-in-time quotes. No inferred price basis or settlement dates."""
    mapping = {key: column for key, column in mapping.items() if column}
    missing = [key for key in BOND_REQUIRED if key not in mapping]
    if missing and bill_mask(frame.rename(columns={v: k for k, v in mapping.items()})).all():
        missing = [key for key in missing if key not in ("coupon_pct", "frequency")]
    if missing:
        raise ValueError("Specify the bond fields " + ", ".join(missing) + ".")
    if not {"dirty_price", "clean_price", *BILL_FIELDS}.intersection(mapping):
        raise ValueError("Specify whether the quoted price is clean or dirty.")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Map each bond column only once.")
    if "_error" in frame and frame._error.notna().any():
        raise ValueError(frame._error.dropna().iloc[0])
    mapping = {k: v for k, v in mapping.items() if not k.startswith("_") or k == "_undated"}
    rows = frame[list(mapping.values())].set_axis(list(mapping), axis=1).copy()
    rows["issuer"], rows["currency"], rows["market"] = bond_market(rows, issuer, currency, market)
    if rows.issue_id.isna().any() or rows.issue_id.str.lower().isin(MISSING).any():
        raise ValueError("Supply an identifier for every bond.")
    for key in rows:
        if key in ("issue_id", "market", "issuer", "currency"):
            continue
        values = rows[key].mask(rows[key].str.lower().isin(MISSING))
        if key.endswith("_date"):
            rows[key] = bond_dates(values, key == "quote_date")
            continue
        if key in ("instrument_type", "day_count", "payment_adjustment", *_REPO, "flow_horizon", "_undated", *_PROVENANCE):
            rows[key] = values
            continue
        if key in ("original_tenor", "offered_tenor"):
            rows[key] = _tenor_years(values)
            continue
        if key in (*_BOND_FLAGS, *_STATUS, "reopening", "independent") or key.startswith(BASKET_PREFIXES):
            values = values.str.lower().replace("unknown", np.nan)
            numbers = values.map({"1": 1, "1.0": 1, "true": 1, "yes": 1, "y": 1,
                                  "0": 0, "0.0": 0, "false": 0, "no": 0, "n": 0})
            if key.startswith("expected_ctd_"):
                numbers = numbers.fillna(pd.to_numeric(values.str.replace(",", ".", regex=False), errors="coerce"))
        else:
            if key == "coupon_pct" or key in BILL_FIELDS and key.endswith("_pct"):
                values = values.str.removesuffix("%")
            numbers = pd.to_numeric(values.str.replace(",", ".", regex=False), errors="coerce")
        invalid = values.notna() & ~np.isfinite(numbers)
        if invalid.any() and not _optional(key):
            raise ValueError(f"Check {key} for issue {rows.issue_id[invalid].iloc[0]}.")
        rows[key] = numbers
    for key in ("bill_discount_pct", "bill_bey_pct"):
        if key in rows:
            target = key.removesuffix("_pct")
            if target in rows:
                raise ValueError(f"Choose one unit for {target}.")
            rows[target] = rows.pop(key) / 100
    if "available_date" not in rows:
        rows["available_date"] = pd.NaT
    elif (rows.available_date < rows.quote_date).any():
        raise ValueError("A quote cannot be available before its quote date.")
    rows = rows.drop_duplicates(subset=rows.columns.difference(["repo_source"]))
    conflicts = rows.duplicated(["quote_date", "issue_id"])
    if conflicts.any():
        row = rows[conflicts].iloc[0]
        raise ValueError(f"Conflicting quotes or terms for {row.issue_id} on {row.quote_date:%Y-%m-%d}.")
    return rows.reset_index(drop=True)


def valuation_timing(rows, asof, effects=()):
    """Check every issue used in the fit, including terms inherited from separate files."""
    day = pd.to_datetime(rows.quote_date)
    if pd.isna(asof) or day.isna().any() or day.gt(pd.Timestamp(asof)).any():
        raise ValueError("Check the valuation dates against the active PCA cutoff.")
    release = pd.to_datetime(rows.get("available_date", pd.Series(pd.NaT, index=rows.index)))
    if "available_timestamp" in rows:
        stamp = _instant(rows, "available_timestamp")
        if (rows.available_timestamp.notna() & stamp.isna()).any():
            raise ValueError("Check the publication timestamps and time zones.")
        release = pd.concat([release, stamp.dt.normalize()], axis=1).max(axis=1)
    if release.gt(pd.Timestamp(asof)).any():
        raise ValueError("Some valuation inputs were published after the active PCA cutoff.")
    if release.gt(day).any():
        return "Retrospective valuations · Some inputs were published or revised after the quote date."
    if "quote_timestamp" in rows:
        quoted = _instant(rows, "quote_timestamp")
        known = _cutoff(rows, release, "available_timestamp")
        if (rows.quote_timestamp.notna() & ~known.le(quoted)).any():
            return "Retrospective valuations · Publication by the quote time is unconfirmed."
    used = {"terms", *effects}
    undated = "_undated" in rows and any(used.intersection(s.split()) for s in rows._undated.dropna())
    if release.isna().any() or undated:
        return "Retrospective valuations · Publication times are unknown for some inputs."
    return ""


def _valuation_sheet(frame, unit, source):
    """Convert each sheet to decimal yields and percentage coupons and repo before combining."""
    factor = {"Percent": 100, "Decimal": 1, "bp": 10000}.get(unit)
    if not factor:
        raise ValueError("State observed and fitted yield units as Percent, Decimal or bp.")
    aliases = {"quote": "quote_date", "spread": "spread_bp", "issue_spread": "spread_bp",
               "issue_spread_bp": "spread_bp", "observed_yield": "ytm", "observed_ytm": "ytm",
               "fitted_yield": "fitted_ytm", "observed_dirty": "dirty_price", "fitted_dirty": "fitted_price",
               "face_unit": "face", "valuation_basis": "basis", "real": "inflation_linked"}
    roles = {col: key for key, columns in bond_fields(frame).items() for col in columns}
    factors = {"ytm": 1 / factor, "fitted_ytm": 1 / factor}
    for col in frame:
        name = _bond_name(col)
        stem, _, suffix = name.rpartition("_")
        if aliases.get(stem, stem) in ("ytm", "fitted_ytm") and suffix in ("pct", "decimal", "bp"):
            if {"pct": "Percent", "decimal": "Decimal", "bp": "bp"}[suffix] != unit:
                raise ValueError(f"Check the selected yield unit against {col}.")
            name = stem
        key = roles[col] = aliases.get(name, roles.get(col, name))
        if col in frame.attrs.get("percent", ()) or key == "coupon_pct" and "decimal" in name:
            if key in ("coupon_pct", "repo_rate_pct", "ytm", "fitted_ytm"):
                factors[key] = 100 if key.endswith("_pct") else 1
    required = ("issue_id", "issuer", "currency", "quote_date", "maturity_date")
    optional = ("settlement_date", "coupon_pct", "dirty_price", "clean_price", "fitted_price", "frequency",
                "ytm", "fitted_ytm", "spread_bp", "bpv", "face", "available_date", "independent", "repo_rate_pct")
    allowed = (*required, *optional, *_BOND_FLAGS, *_PROVENANCE, "market", "basis", "nominal", "instrument_type",
               "accrued", "quote_precision", "issue_date", "dated_date", "first_coupon_date", "last_coupon_date",
               "ex_coupon_date", "day_count", "payment_adjustment", *_REPO)
    rows = frame.rename(columns=roles)
    rows = rows.loc[:, rows.columns.isin(allowed)].astype("str").apply(lambda c: c.str.strip())
    if rows.columns.has_duplicates or not set(required).issubset(rows):
        raise ValueError("Provide ID, Issuer, Currency, Quote and Maturity once each.")
    rows = rows.mask(rows.apply(lambda c: c.str.lower().isin(MISSING))).dropna(how="all")
    rows = rows.reindex(columns=[*rows, *(key for key in optional if key not in rows)]).astype("str")
    for key in ("coupon_pct", "repo_rate_pct", "ytm", "fitted_ytm"):
        if key.endswith("_pct") or unit == "Percent":
            rows[key] = rows[key].str.removesuffix("%")
        if (scale := factors.get(key, 1)) != 1:
            values = pd.to_numeric(rows[key].str.replace(",", "."), errors="coerce")
            # Keep malformed values for validation after release and revision filtering.
            scaled = values.map(lambda x: str(Decimal(str(x)) * Decimal(str(scale))), na_action="ignore")
            rows[key] = scaled.fillna(rows[key])
    return rows.assign(_source=source)


def issue_valuations(frame, market, day, asof, basis="Issue-adjusted", unit="Percent", *, start=None):
    """Validate all normalized sheets together, including revisions across files."""
    from curves import FREQUENCY, supplied_valuation

    if market not in _MARKETS or basis not in ("Issue-adjusted", "Curve-only"):
        raise ValueError("Choose a supported issuer and one valuation basis.")
    tables = frame if isinstance(frame, dict) else {frame.attrs.get("file", "Supplied"): frame}
    rows = pd.concat([_valuation_sheet(table, unit, name) for name, table in tables.items()], ignore_index=True)
    day, asof = pd.Timestamp(day), pd.Timestamp(asof)
    dates = bond_dates(rows.quote_date)
    rows = rows.loc[dates.between(pd.Timestamp(start) if start else dates.min(), day)].copy()
    released = bond_dates(rows.available_date, required=False)
    if "available_timestamp" in rows:
        stamp = _instant(rows, "available_timestamp")
        if (rows.available_timestamp.notna() & stamp.isna()).any():
            raise ValueError("Supply the publication timestamp with its time zone.")
        released = pd.concat([released, stamp.dt.normalize()], axis=1).max(axis=1)
        rows["available_date"] = released.dt.strftime("%Y-%m-%d")
    when = _cutoff(rows, rows.available_date, "available_timestamp")
    latest = when.where(released.le(asof)).groupby([rows.issue_id, rows.quote_date]).transform("max")
    rows = rows.loc[released.isna() | when.eq(latest)].copy()
    if not rows.quote_date.eq(day.date().isoformat()).any() or day > asof:
        raise ValueError(f"Supply valuations dated {day:%Y-%m-%d} available by the PCA cutoff.")
    currency, issuers = _MARKETS[market]
    if not rows.issuer.str.lower().isin(issuers).all() or not rows.currency.str.upper().isin([currency]).all():
        raise ValueError(f"Use {market} issues quoted in {currency}.")
    rows["issuer"] = market
    if "basis" in rows and not rows.pop("basis").fillna(basis).str.casefold().eq(basis.lower()).all():
        raise ValueError("Use one valuation basis throughout the issue history.")
    if "nominal" in rows and not rows.pop("nominal").str.lower().isin(["yes", "true", "1", "nominal"]).all():
        raise ValueError("Only nominal fixed-rate bullet issues are supported.")
    rows["frequency"] = rows.frequency.fillna(str(FREQUENCY[market]))
    rows["independent"] = rows.independent.fillna("1")
    rows = _issue_data(rows, rows.quote_date, market).drop(columns=["valid_to_date", "_source"])
    rows = normalize_bonds(rows, {k: k for k in rows}, market, currency, market)
    if not rows.maturity_date.gt(rows.quote_date).all():
        raise ValueError("Each contractual maturity must follow its quote date.")
    if rows.groupby("issue_id")[["maturity_date", "coupon_pct"]].nunique().gt(1).any().any():
        raise ValueError("Check maturity and coupon consistency for each issue ID.")
    if (rows.bpv.notna() & ~rows.face.gt(0)).any():
        raise ValueError("Supply a positive face unit for each BPV.")
    rows["bpv"] = rows.bpv * 100 / rows.pop("face")
    rows["independent"] = rows.independent.eq(1)
    rows["basis"] = basis
    result = []
    for row in rows.to_dict("records"):
        if row["quote_date"] < day and all(pd.isna(row[k]) for k in ("spread_bp", "ytm", "fitted_ytm", "fitted_price")):
            result.append(row)
            continue
        try:
            result.append(supplied_valuation(row, market))
        except ValueError as exc:
            raise ValueError(f"{row['issue_id']} · {row['quote_date']:%Y-%m-%d} · {exc}") from exc
    return pd.DataFrame(result).sort_values(["quote_date", "issue_id"]).reset_index(drop=True)


def bond_sample(frame, start, asof, mapping=None):
    """Use the same calendar and publication cutoff for market detection, summaries and calibration."""
    if mapping is None:
        mapping = {key: key for key in frame}
    dates = bond_dates(frame[mapping["quote_date"]])
    if asof is None:
        asof = dates.max()
    eligible = dates <= asof
    if start:
        eligible &= dates >= pd.Timestamp(start)
    if "available_date" in mapping or "available_timestamp" in mapping:
        fields = {v: k for k, v in mapping.items() if k in
                  ("issue_id", "available_date", "available_timestamp", "time_zone")}
        rows = frame.loc[eligible, list(fields)].rename(columns=fields)
        published = (bond_dates(rows.available_date, required=False) if "available_date" in rows
                     else pd.Series(pd.NaT, index=rows.index))
        released = _cutoff(rows, published, "available_timestamp")
        applicable = released.isna() | released.dt.normalize().le(asof)
        if "issue_id" in rows:
            latest = released.where(applicable).groupby([dates, rows.issue_id]).transform("max")
            applicable &= released.isna() | released.eq(latest)
        eligible.loc[eligible] = applicable
    if not eligible.any():
        raise ValueError("No bond quotes available in the selected period.")
    return dates, eligible, asof


def bond_history(frame, mapping, issuer, currency, market, start=None, asof=None):
    """Split before inspecting terms or prices. A later release cannot revise the entry sample."""
    dates, eligible, asof = bond_sample(frame, start, asof, mapping)
    raw = frame.loc[eligible, list(mapping.values())].set_axis(list(mapping), axis=1)
    # A field first supplied after the cutoff cannot change the historical specification.
    raw = raw.drop(columns=[key for key in raw if key in ("_location", "_source", "_row") or
                            key not in BOND_REQUIRED and raw[key].fillna("").str.lower().isin(MISSING).all()])
    if raw.duplicated(["quote_date", "issue_id"]).any():
        raw = raw.drop_duplicates()
        eligible &= frame.index.isin(raw.index)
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

    history = sections(eligible)
    # A later reuse of an identifier cannot revise its earlier observations.
    valid = [group for group in history.values() if isinstance(group, pd.DataFrame)]
    if len(valid) > 1:
        keys = ["maturity_date", "coupon_pct"]
        contracts = pd.concat(valid, ignore_index=True)
        contracts = contracts.loc[~bill_mask(contracts)].reindex(columns=["quote_date", "issue_id", *keys])
        first = contracts.groupby("issue_id")[keys].transform("first")
        changed = (contracts[keys].notna() & contracts[keys].ne(first)).any(axis=1)
        for day, issue in contracts.loc[changed, ["quote_date", "issue_id"]].itertuples(index=False):
            history[day] = f"Inconsistent maturity or coupon for issue {issue}."
    return dict(history=history, future=sections(dates > asof), asof=asof, digest=digest, sample=raw.index,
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


def _releases(text, date_format, asof):
    """Preserve the release order within a day. Apply date cutoffs at the end of the UTC day."""
    timed = text.str.contains(r"[T ]\d{1,2}:\d{2}", na=False)
    dates = _dates(text.mask(timed), date_format, asof)
    if timed.any():
        times = pd.to_datetime(text[timed], format="mixed", utc=True, errors="coerce",
                               dayfirst=date_format == "Day first")
        dates = dates.fillna(times.dt.tz_localize(None))
    return dates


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
        times = _releases(release, date_format, asof)
        published = times.dt.normalize()
        released = None if asof is None else published <= asof
        _check_cached(file, observation[selected if released is None else selected & released])
        dates = _dates(observation, date_format, asof, released)
        _check_cached(file, release[selected if asof is None else selected & (dates <= asof)])
    known = dates.notna() & published.notna()
    available = known if asof is None else known & (dates <= asof) & (published <= asof)
    eligible = available if start is None else available & (dates >= pd.Timestamp(start))
    vintage = next((c for c in raw if _field(c) in ("vintage", "sourcevintage")), None)
    if file.publication is not None and vintage:
        mask = eligible & selected & ~raw[file.column(pos)].str.lower().isin(MISSING)
        revisions = times[mask]
        versions = raw.loc[mask, vintage]
        if not versions.str.lower().isin(MISSING).any():
            groups = raw.loc[mask, file.column(pos)].groupby([dates[mask], versions])
            if groups.nunique().gt(1).any():
                raise ValueError(f"{file.name} · Conflicting values within one source vintage.")
            latest = revisions.groupby(dates[mask]).transform("max")
            eligible.loc[mask] = revisions.eq(latest)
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
    if vintage:
        columns.append(vintage)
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
    rate = re.fullmatch(r"(DGS|DFII|TIPSY|ECB|SVENPY|SVENY|DE)_?(\d+)(MO|Y)?A?", name)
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
            result["Currency"] = "EUR" if rate[1] in ("ECB", "DE") else "USD"
            result["Curve"] = {"DFII": "Indexed", "TIPSY": "Indexed", "DE": "German zero", "SVENY": "GSW zero",
                               "SVENPY": "GSW par"}.get(rate[1], "Nominal")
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
    if market == "Yield curve":
        description = " ".join(metadata.get(k, "") for k in ("title", "description")).lower()
        years = set(_tenors(description))
        if len(years) == 1 and pd.isna(result["Maturity"]) and not _tenors(file.labels[pos]):
            result["Maturity"] = years.pop()
        identity = " ".join((file.labels[pos], column, description)).replace("_", " ")
        if re.search(r"\b(?:real|indexed|inflation[- ]linked|tips|(?:tipsy|dfii)\s*\d+)\b", identity, re.I):
            result["Curve"] = "Indexed"
        elif "bond" in description:
            result.setdefault("Curve", "Nominal")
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


def coordinates(meta, market, *, minimum=2):
    """Validate labels, comparability and a one-to-one mapping to ordered coordinates."""
    if len(meta) < minimum:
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
