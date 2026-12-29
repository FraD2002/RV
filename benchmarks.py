"""Institutional observations, reported parameters and aligned comparison in basis points."""

import re

import numpy as np
import pandas as pd

import curves
import data


KINDS = ("Par", "Continuous zero", "Annual zero")
PARAMS = ("BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2")
GSW, CMT = "Fed GSW", "US Treasury CMT"


def method(provider, day):
    day = pd.Timestamp(day)
    if provider == CMT:
        return "Quasi-cubic Hermite" if day < pd.Timestamp("2021-12-06") else "Monotone convex"
    if provider == GSW:
        return "Nelson–Siegel" if day.year < 1980 else "Svensson"
    return "Supplied observations"


def reconstruction(provider, day):
    """No verified institutional input feed or documented exact Treasury solver is installed."""
    day = pd.Timestamp(day)
    label = f"{method(provider, day)} · {day:%d %b %Y}"
    if provider == CMT:
        details = [f"{label} · Treasury does not disclose its exact calculation.",
                   "Missing inputs · Dated auction and reopening records, bill terms, cash flows and settlement.",
                   "Missing verified New York Fed bids around 3:30 pm New York time, including when-issued status. "
                   "Bills need bank-discount rates and actual days. Notes and bonds need prices per 100."]
        for since, term in (("2018-10-16", 8), ("2022-10-19", 17), ("2025-02-18", 6)):
            if day >= pd.Timestamp(since):
                details.append(f"Verify the {term}-week bill in the dated basket (introduced {since}).")
        if pd.Timestamp("1993-10-01") <= day < pd.Timestamp("2020-05-20"):
            details.append("The historical 20Y composite of off-the-run issues is required.")
        if pd.Timestamp("2007-12-03") <= day < pd.Timestamp("2008-11-10"):
            details.append("The historical 3Y composite is required in place of a new 3Y note.")
        return "Method unavailable", details
    if provider == GSW:
        return "Missing inputs", [f"{label} · Original Fed coupon quotes per 100 and contractual terms are unverified.",
                                  "Dated issuance and reopening records must establish on-the-run and first-off exclusions.",
                                  "Method unavailable · Verify duration, weighting and 20Y rules for this vintage."]
    return "Method unavailable", ["No verified independent procedure for this reference."]


def describe(meta, currency, *, issuer=None, kind=None):
    """Suggest conventions from original identifiers. No filename or analyst input confers provenance."""
    ids = tuple(meta.Column)
    groups = [
        (r"DGS\d+(?:MO)?", CMT, "US Treasury", "USD", "Par", True),
        (r"DFII\d+", "Treasury real CMT", "US Treasury", "USD", "Par", False),
        (r"SVENPY_?\d+Y?", GSW, "US Treasury", "USD", "Par", True),
        (r"SVENY_?\d+Y?", GSW, "US Treasury", "USD", "Continuous zero", True),
        (r"TIPSY_?\d+Y?", "Fed TIPS", "US Treasury", "USD", "Continuous zero", False),
        (r"ECB\d+Y", "ECB", "Euro area AAA", "EUR", "Continuous zero", True),
        (r"ECB\d+YA", "ECB", "Euro area aggregate", "EUR", "Continuous zero", True),
        (r"DE_\d+Y", "German series", "German federal", "EUR", "Annual zero", True),
    ]
    info = {next((tuple(g) for pattern, *g in groups if re.fullmatch(pattern, c, re.I)), None) for c in ids}
    if len(info) != 1:
        raise ValueError("Select one compatible reference universe and yield convention.")
    known = info.pop()
    basis = meta.attrs.get("nominal")
    provider, market, unit, quote, nominal = known or ("External", issuer or "", currency, kind or "", basis)
    if known and basis is not None and nominal != basis:
        raise ValueError("Check the nominal or inflation-linked classification of the reference series.")
    if (currency and unit != currency) or (issuer and issuer != market) or (kind and kind != quote):
        raise ValueError("Issuer, currency or yield convention conflicts with the selected reference.")
    return dict(provider=provider, issuer=market, currency=unit, nominal=nominal, kind=quote,
                source=", ".join(dict.fromkeys(meta.File)), series=ids)


def _publisher_table(raw, provider):
    """Require publisher metadata and original series identifiers, never file or display names."""
    title = raw.attrs.get("title", "").casefold()
    fields = {c.upper() for c in raw}
    if provider == CMT:
        return "board of governors" in title and "federal reserve" in title and "constant maturity" in title
    return (provider == GSW and "federal reserve" in title and "svenpyxx" in title and "svenyxx" in title
            and set(PARAMS).issubset(fields)
            and all(f"{base}{n:02}" in fields for base in ("SVENY", "SVENPY") for n in range(1, 31)))


def _cutoff(asof):
    cutoff = pd.Timestamp(asof)
    if cutoff.tz is not None:
        return cutoff.tz_convert(None)
    if cutoff == cutoff.normalize():
        return cutoff + pd.Timedelta(days=1) - pd.Timedelta(1, "ns")
    return cutoff


def _sample(values, availability, asof, date_format=None):
    """Keep the last available revision per observation date, rejecting simultaneous conflicts."""
    frame = values.copy()
    frame.index = pd.DatetimeIndex(frame.index)
    if frame.index.hasnans:
        raise ValueError("Check reference observation dates.")
    cutoff = _cutoff(asof) if asof is not None else None
    if availability is not None:
        raw = pd.Series(availability).astype(str)
        release = data._releases(raw, date_format, cutoff)
        if cutoff is not None and cutoff != _cutoff(cutoff.normalize()):
            # A date alone cannot establish that a release preceded an intraday decision.
            unknown_time = raw.str.fullmatch(data.DATE.pattern) & release.eq(cutoff.normalize())
            release = release.mask(unknown_time, _cutoff(cutoff.normalize()))
        frame["_release"] = release.to_numpy()
    if cutoff is not None:
        frame = frame.loc[frame.index <= cutoff]
        if availability is not None:
            frame = frame.loc[~(frame._release > cutoff)]
    if frame.empty:
        raise ValueError("No reference observations available by the cutoff.")
    if availability is not None:
        if frame._release.isna().any() or (frame._release < frame.index).any():
            raise ValueError("Supply valid release times on or after the reference observation date.")
        if frame.index.has_duplicates:
            keys = [frame.index]
            if "_vintage" in frame and not frame._vintage.astype(str).str.strip().str.lower().isin(data.MISSING).any():
                keys.append("_vintage")
            if frame.drop(columns="_release").groupby(keys).nunique(dropna=False).gt(1).any().any():
                raise ValueError("Conflicting reference records. Supply explicit revision vintages.")
            frame = frame[frame._release == frame.groupby(level=0)._release.transform("max")]
    if frame.index.has_duplicates:
        if frame.groupby(level=0).nunique(dropna=False).gt(1).any().any():
            raise ValueError("Conflicting reference records at the same release time.")
        frame = frame[~frame.index.duplicated()]
    frame = frame.sort_index()
    release = frame.pop("_release") if availability is not None else None
    return frame, release


def _metadata(columns, index, asof):
    """Keep only the metadata that belongs to the retained quotes."""
    releases, vintages = {}, {}
    for label, (file, i) in columns.items():
        raw = file.raw
        vintage = next((c for c in raw if data._field(c) in ("vintage", "sourcevintage")), None)
        if file.publication is None and not vintage:
            continue
        fmt = raw.attrs.get("formats", {}).get("date_format")
        dates = data._dates(raw.iloc[:, file.date], fmt, asof)
        keep = dates.isin(index) & file.rows(i) & ~raw[file.column(i)].str.lower().isin(data.MISSING)
        values = raw.loc[keep, [file.column(i)]].copy()
        if vintage:
            values["_vintage"] = raw.loc[keep, vintage]
        values.index = dates[keep]
        published = raw.loc[keep].iloc[:, file.publication] if file.publication is not None else None
        rows, release = _sample(values, published, asof, fmt)
        if release is not None:
            releases[label] = release
        if vintage:
            vintages[label] = rows._vintage
    return pd.DataFrame(releases, index=index), pd.DataFrame(vintages, index=index) if vintages else None


def _record(info, levels, release, vintage, status, asof, version, **diagnostics):
    digest = data.sha256()
    for frame in (levels, release, vintage):
        digest.update((frame.to_csv() if hasattr(frame, "to_csv") else str(frame)).encode())
    identity = (tuple(info.items()), status, version, asof, digest.hexdigest())
    compounding = info["kind"].removesuffix(" zero")
    if info["kind"] == "Par":
        compounding = "Semiannual" if info["issuer"] == "US Treasury" else "Annual"
    return dict(info, levels=levels, availability=release, vintage=vintage, status=status, compounding=compounding,
                retrospective=release is None, identity=identity, **diagnostics)


def reference(levels, meta, currency, *, issuer=None, kind=None, availability=None, vintage=None,
              asof=None, columns=None):
    """Attach conventions to the existing, already unit-normalized, unsampled bp panel."""
    info = describe(meta, currency, issuer=issuer, kind=kind)
    rates = levels.loc[:, meta.index].copy()
    rates.columns = pd.Index(meta.Maturity, dtype=float, name="Years")
    if rates.columns.has_duplicates or not np.isfinite(rates.columns).all() or rates.columns.min() <= 0:
        raise ValueError("Check the reference maturities.")
    versions = tuple(f.digest for f, _ in columns.values()) if columns else ()
    def original(k, f, i):
        code = f.column(i)
        if not _publisher_table(f.raw, info["provider"]) or f.series is not None or code != meta.at[k, "Column"]:
            return False
        if info["provider"] == GSW and not re.fullmatch(r"SVENP?Y\d{2}", code):
            return False
        years = float(code[-2:]) if info["provider"] == GSW else data.instrument(code, "Yield curve")["Maturity"]
        return years == meta.at[k, "Maturity"]

    verified = columns and meta.Unit.eq("%").all() and all(original(k, *columns[k]) for k in meta.index)
    releases = None
    if columns:
        releases, supplied = _metadata(columns, levels.index, asof)
        if availability is None and not releases.empty:
            dated = releases.rename(columns=meta.Maturity)
            rates[dated.columns] = rates[dated.columns].where(dated.notna())
            rates = rates.dropna(how="all")
            if len(releases.columns) == len(meta):
                availability = releases.loc[rates.index].max(axis=1)
    rates, release = _sample(rates, availability, asof)
    if columns:
        releases = releases.reindex(rates.index)
        if supplied is not None:
            vintage = supplied.reindex(rates.index)
    version = (versions, tuple(meta.Unit))
    return _record(info, rates, release, vintage, "✓ Published" if verified else "Imported", asof, version,
                   errors={}, releases=releases, units=tuple(meta.Unit))


def gsw_zero(years, beta, tau):
    """Continuous zero yield in decimals, with time in years and decimal betas."""
    t = np.asarray(years, dtype=float)
    a, b, c, d = np.asarray(beta, dtype=float)
    r, s = np.asarray(tau, dtype=float)
    if np.any(t < 0) or np.any(r <= 0) or np.any(s <= 0) or not all(np.isfinite(v).all() for v in (t, beta, tau)):
        raise ValueError("Check GSW parameters and positive decay times.")

    def load(x):
        return np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x != 0)

    x, y = t / r, t / s
    first = load(x)
    return a + b * first + c * (first - np.exp(-x)) + d * (load(y) - np.exp(-y))


def parameters(frame, years, kind="Par", *, start=None, asof=None, beta_unit="%", date=None,
               publication=None, source="", date_format=None, decimal=None):
    """Evaluate the Fed's reported parameters, keeping any supplied points and their discrepancies."""
    years = np.asarray(years, float)
    if not years.size or not np.isfinite(years).all() or years.min() <= 0 or len(set(years)) != len(years):
        raise ValueError("Choose distinct positive maturities in years.")
    if kind not in KINDS[:2] or beta_unit not in data.FACTORS:
        raise ValueError("Specify the beta units and a par or continuous zero yield.")
    if kind == "Par" and np.any(years * 2 % 1):
        raise ValueError("GSW par maturities must be whole half-years.")
    names = {data._field(c).upper(): c for c in frame}
    date = date or names.get("DATE")
    publication = publication or data.series_fields(frame)["publication"]
    if date not in frame or not set(PARAMS).issubset(names):
        raise ValueError("Supply the observation date, BETA0 through BETA3, TAU1 and TAU2.")
    dates = data._dates(frame[date].astype(str), date_format, _cutoff(asof) if asof is not None else None)
    prefix = "SVENPY" if kind == "Par" else "SVENY"
    quoted = {float(m[1]): c for name, c in names.items()
              if (m := re.fullmatch(prefix + r"(\d+)Y?", name)) and float(m[1]) in years}
    cols = {key: names[key] for key in PARAMS} | quoted
    raw = frame[list(cols.values())].set_axis(list(cols), axis=1).set_axis(dates)
    publication_times = frame[publication] if publication else None
    vintage_col = names.get("VINTAGE") or names.get("SOURCEVINTAGE")
    if vintage_col:
        raw["_vintage"] = frame[vintage_col].to_numpy()
    if start is not None:
        selected = dates >= pd.Timestamp(start)
        raw = raw.loc[selected.to_numpy()]
        if publication:
            publication_times = publication_times[selected]
    rows, release = _sample(raw, publication_times, asof, date_format)
    vintage = rows.pop("_vintage") if vintage_col else frame.attrs.get("vintage")
    values = rows.apply(lambda s: data._numbers(s.astype(str), decimal or "."))
    errors = {}
    derived = pd.DataFrame(np.nan, index=rows.index, columns=years)
    invalid = ~np.isfinite(values[list(PARAMS)]).all(axis=1) | (values[["TAU1", "TAU2"]] <= 0).any(axis=1)
    errors.update(dict.fromkeys(rows.index[invalid], "Missing or invalid GSW coefficients or decay times."))
    errors.update(dict.fromkeys(rows.index[rows.index.year < 1980], "Pre-1980 Nelson–Siegel parameters are unsupported."))
    valid = values.loc[~values.index.isin(errors)]
    if not valid.empty:
        beta = valid[list(PARAMS[:4])].to_numpy().T[:, :, None] * (data.FACTORS[beta_unit] / 10000)
        tau = valid[list(PARAMS[4:])].to_numpy().T[:, :, None]
        times = np.arange(1, 2 * years.max() + 1) / 2 if kind == "Par" else years
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            rates = gsw_zero(times, beta, tau)
            if kind == "Par":
                log_d = -times * rates
                discount = np.exp(log_d)
                discount[discount == 0] = np.nan
                rates = (-2 * np.expm1(log_d) / np.cumsum(discount, axis=1))[:, (2 * years).astype(int) - 1]
            rates *= 10000
        failed = ~np.isfinite(rates).all(axis=1)
        errors.update(dict.fromkeys(valid.index[failed], "Nonfinite GSW yield."))
        derived.loc[valid.index[~failed]] = rates[~failed]

    # Never substitute a derived point on a date with a missing published observation.
    levels = derived.copy()
    direct = values[list(quoted)] * 100
    levels[list(quoted)] = direct
    discrepancy = derived[list(quoted)] - direct
    status = "Imported"
    if _publisher_table(frame, GSW) and beta_unit == "%" and date.upper() == "DATE":
        status = "✓ Published" if len(quoted) == len(years) else "✓ From published parameters"
    info = dict(provider=GSW, issuer="US Treasury", currency="USD", nominal=True, kind=kind,
                source=source, series=tuple(cols.values()))
    version = ("GSW parameters", beta_unit, data.sha256(rows.to_csv().encode()).hexdigest())
    return _record(info, levels, release, vintage, status, asof, version, derived=derived, discrepancy=discrepancy,
                   direct=direct, errors=errors, units=(beta_unit, "Years"))


def compare(reference, fit_history, market, years, *, weekly=False, asof=None, issuer=None):
    """Compare only compatible nodes observed on the same day. Leave missing fits visible."""
    currency, aliases = data._MARKETS.get(market, (None, ()))
    if (not reference["nominal"] or reference["issuer"] != market or reference["currency"] != currency
            or issuer and issuer.lower() not in aliases):
        raise ValueError("Comparison requires the same issuer, currency and nominal yield universe.")
    if reference["kind"] not in KINDS:
        raise ValueError("Specify the reference yield convention to compare.")
    rates = reference["levels"]
    nodes = sorted(set(years).intersection(rates.columns))
    if not nodes:
        raise ValueError("No common maturities.")
    cutoff = _cutoff(asof) if asof is not None else pd.Timestamp.max
    if reference["availability"] is not None:
        rates = rates.loc[reference["availability"] <= cutoff]
    history = {d: r for d, r in fit_history.items() if d <= cutoff}
    if not history or not rates.index.intersection(history).size:
        raise ValueError("No common observation dates through the cutoff.")
    book, errors = curves.par_history(history, nodes, market, kind=reference["kind"])
    book = book.set_axis(nodes, axis=1).sort_index() * 10000
    supplied = rates.reindex(index=book.index, columns=nodes)
    gap = book - supplied
    if weekly:
        # Keep the last common quote, or mark the week missing if no date matched.
        weeks = gap.index.to_period("W-FRI")
        paired = gap.notna().any(axis=1)
        eligible = paired | ~paired.groupby(weeks).transform("any")
        days = gap.index[eligible]
        days = days[~days.to_period("W-FRI").duplicated(keep="last")]
        book, supplied, gap = book.loc[days], supplied.loc[days], gap.loc[days]
    gap.attrs["errors"] = errors
    return book, supplied, gap
