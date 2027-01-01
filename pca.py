"""Covariance PCA, fixed quote portfolios and Chapter 3 sensitivity analysis."""

import re

import numpy as np
import pandas as pd

import curves
import data
import models


def bond_target(date, years):
    """Translate a numeric curve tenor to a contractual date, preserving month ends."""
    months = 12 * years
    if not np.isfinite(months) or months <= 0 or not np.isclose(months, round(months), rtol=8 * _EPS, atol=0):
        return None
    return curves._roll(pd.Timestamp(date), round(months))


def bond_side(weight, side):
    """A positive signed yield exposure requires selling the bond."""
    return None if side is None or weight == 0 else -side * np.sign(weight)


def _by_issue(bonds):
    return bonds.set_index("issue_id") if "issue_id" in bonds else bonds


def bond_candidates(bonds, target, direction, months=2, cap=None):
    """Filter fitted issues after calibration. Separate mechanical fits from independent evidence."""
    rows = _by_issue(bonds)
    target = pd.Timestamp(target)
    if pd.isna(target) or not rows.index.is_unique:
        raise ValueError("Supply the target maturity date and unique issue IDs.")
    if months is not None:
        if not np.isfinite(months) or months < 0 or months != int(months):
            raise ValueError("Use whole nonnegative months or clear the distance.")
        lower, upper = (curves._roll(target, n) for n in (-int(months), int(months)))
        rows = rows[rows.maturity_date.between(lower, upper)]
    if cap is not None:
        rows = rows[rows.maturity_date <= pd.Timestamp(cap)]
    rows = rows.sort_index()
    if direction is None:
        return rows.sort_values("maturity_date", kind="stable")
    rank = pd.DataFrame(dict(mechanical=~rows.independent.fillna(False), spread=-direction * rows.spread_bp,
                             distance=(rows.maturity_date - target).abs(), issue=rows.index), index=rows.index)
    return rows.loc[rank.sort_values(list(rank)).index]


def issue_history(history, ids, entry, weekly=False, *, forward=False):
    """Keep the same issues and fitted specification through entry, including failures as gaps."""
    dates = pd.DatetimeIndex(sorted([d for d in history if d < entry] + [entry]))
    if weekly:
        dates = dates[~dates.to_period("W-FRI").duplicated(keep="last")]
    lines = pd.DataFrame(index=dates, columns=ids, dtype=float)
    specification = None
    for day in (dates if forward else reversed(dates)):
        result = history.get(day)
        if not result or "error" in result:
            continue
        bonds, anchors = result.get("bonds"), result.get("anchors")
        # A change in the anchor basis matters. Ordinary benchmark ID turnover does not.
        basket = tuple(zip(anchors.sector, anchors.source)) if anchors is not None else ()
        basis = tuple(bonds.basis.unique()) if bonds is not None and "basis" in bonds else result.get("basis")
        key = (result.get("method"), tuple(result.get("coefficients", {}).keys()), basis,
               result.get("approximate"), basket)
        if specification is None:
            specification = key
        if (key != specification or bonds is None
                or not {"spread_bp", "independent"} <= set(bonds)):
            continue
        rows = _by_issue(bonds)
        spreads = rows.spread_bp.where(rows.independent.eq(True))
        lines.loc[day] = spreads.reindex(ids)
    if weekly and len(dates):
        weeks = pd.period_range(dates[0], dates[-1], freq="W-FRI")
        missing = weeks.difference(dates.to_period("W-FRI"))
        lines = lines.reindex(dates.union(missing.to_timestamp(how="end").normalize()))
    return lines.where(np.isfinite(lines))


def issue_horizon(entry, maturity, frequency):
    """Whole observation steps strictly before redemption, using the issue forecast calendar."""
    if frequency == "Daily":
        return int(np.busday_count((entry + pd.Timedelta(days=1)).date(), maturity.date()))
    if frequency == "Weekly":
        return ((maturity - entry).days - 1) // 7
    months = (maturity.year - entry.year) * 12 + maturity.month - entry.month
    steps = months // (12 // data.FREQUENCIES[frequency])
    return steps - int(carry_date(entry, steps, frequency) >= maturity)


def issue_sample(series, frequency):
    """Keep the issue's own consecutive history up to an independent current quote."""
    if pd.isna(series.iloc[-1]):
        raise ValueError("No current independent valuation.")
    if frequency not in data.FREQUENCIES:
        raise ValueError("Unknown observation frequency.")
    sample = series.loc[series.first_valid_index():]
    if sample.isna().any() or (len(sample) > 1 and not data.regular(sample.index, frequency)):
        raise ValueError("Gaps or irregular observation dates.")
    return sample


def issue_stats(lines, bonds, frequency, steps=None, direction=None, *, eligible=None, fits=None):
    """Keep the original OU fit or failure with each eligible issue, independent of horizon."""
    if fits is None:
        fits = {}
    result = pd.DataFrame(dict(count=lines.count(), current=lines.iloc[-1], mean=lines.mean(), sd=lines.std()))
    result.loc[(result["count"] > 1) & lines.max().eq(lines.min()), "sd"] = 0.
    result["z"] = (result.current - result["mean"]) / result.sd.where(result.sd > 0)
    result[["mu", "half_life", "change", "sharpe"]] = np.nan
    result["reason"] = ""
    for issue, series in lines.items():
        if eligible is not None and issue not in eligible:
            continue
        if issue not in fits:
            try:
                fits[issue] = models.fit_ou(issue_sample(series, frequency))
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                fits[issue] = str(exc)
        fit = fits[issue]
        if isinstance(fit, str):
            result.at[issue, "reason"] = fit
        else:
            result.loc[issue, ["mu", "half_life"]] = fit["mu"], fit["half_life"]
    if steps is None:
        return result
    return issue_forecasts(result, fits, bonds, lines.index[-1], frequency, steps, direction)


def issue_forecasts(stats, fits, bonds, entry, frequency, steps, direction):
    """Forecast only fitted issues, preserving the sign of the position's residual gain."""
    result = stats.copy()
    maturities = _by_issue(bonds).maturity_date
    for issue in result.index[result.mu.notna()]:
        try:
            if not np.isfinite(steps) or steps < 1 or steps != int(steps):
                raise ValueError("Choose a positive whole number of observations.")
            maturity = maturities.loc[issue]
            if pd.isna(maturity) or steps > issue_horizon(entry, maturity, frequency):
                raise ValueError("Forecast reaches redemption.")
            values, _ = models.conditional_distributions(fits[issue], result.at[issue, "current"], steps)
            result.at[issue, "change"] = values["change"][0]
            if direction is not None:
                ratios = models.trade_ratios(values, steps, data.FREQUENCIES[frequency], -direction)
                result.at[issue, "sharpe"] = ratios["sharpe"][0]
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            result.at[issue, "reason"] = str(exc)
    return result


def bond_issues(quotes, legs, date, currency):
    """Match one explicitly selected issue per active curve point, in weight order."""
    rows = quotes.copy()
    rows["ID"] = rows["ID"].fillna("").str.strip()
    rows["Currency"] = rows["Currency"].fillna("").str.strip().str.upper()
    for col in ("Quote", "Maturity"):
        rows[col] = pd.to_datetime(rows[col], format="%Y-%m-%d", errors="coerce")
    if not currency or not rows["Currency"].eq(currency).all():
        raise ValueError(f"Quote every issue in {currency}. Currency conversion is unavailable.")
    if not rows["Quote"].eq(date).all() or not rows["Maturity"].gt(date).all():
        raise ValueError(f"Each quote must be dated {date:%Y-%m-%d} and mature after that date.")
    if rows["ID"].eq("").any() or rows["ID"].duplicated().any() or not rows["Curve"].isin(legs).all():
        raise ValueError("Provide unique issue IDs and map each issue to an active curve point.")
    if not np.isfinite(rows["Spread"].to_numpy(float)).all():
        raise ValueError("Enter each observed yield less its fitted issue yield in bp.")
    chosen = rows.loc[rows["Use"].eq(True)].set_index("Curve")
    if len(chosen) != len(legs) or not legs.isin(chosen.index).all():
        raise ValueError("Select exactly one issue per active curve point.")
    return chosen.loc[legs]


def _bpv_rate(bpv, face):
    if not np.isfinite([bpv, face]).all() or (bpv <= 0).any() or (face <= 0).any():
        raise ValueError("BPV and its face unit must be positive for each issue.")
    return bpv / face


def quote_weights(nominal, bpv, face, scale):
    """Convert signed purchases to yield coefficients, without imposing a trade side."""
    nominal, bpv, face = np.asarray([nominal, bpv, face], dtype=float)
    if nominal.ndim != 1 or not nominal.size or not np.isfinite(nominal).all():
        raise ValueError("Enter a signed face amount for each issue.")
    if scale is None or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Enter a positive amount per synthetic bp.")
    return -nominal * _bpv_rate(bpv, face) / scale


def residual_position(bonds, lines, day, clock, currency, sides, targets, lots=None):
    """Freeze the actual entry BPVs and use only complete observations of those same issues."""
    ids = bonds.index
    if bonds.empty or not ids.is_unique or ids.isna().any() or not ids.isin(lines.columns).all():
        raise ValueError("Select distinct issues with valuation histories.")
    market = bonds.market.iloc[0]
    if (market not in data._MARKETS or not bonds.market.eq(market).all()
            or not bonds.currency.eq(currency).all() or data._MARKETS[market][0] != currency):
        raise ValueError("Use one market and currency for all issues.")
    if (not bonds.quote_date.eq(day).all() or not bonds.settlement_date.ge(day).all()
            or not bonds.maturity_date.gt(bonds.settlement_date).all()):
        raise ValueError("Check entry quotes, settlements and redemption dates.")
    values = lines.loc[:day, ids]
    if (day not in values.index or not np.isfinite(values.loc[day]).all() or not bonds.independent.isin([True]).all()
            or not np.isfinite(bonds[["spread_bp", "dirty_price", "fitted_price"]]).all().all()
            or (bonds[["dirty_price", "fitted_price"]] <= 0).any().any()):
        raise ValueError("Every leg needs an independent valuation and valid prices on the quote date.")
    signs = pd.Series(sides, index=ids).map({"Buy": 1, "Sell": -1})
    if signs.isna().any():
        raise ValueError("Choose Buy or Sell for each issue.")
    targets = pd.Series(targets, index=ids, dtype=float)
    if not np.isfinite(targets).all() or (targets <= 0).any():
        raise ValueError("Enter a positive target BPV for each issue.")
    # Fitted prices and BPVs are quoted per 100 face. bond_size returns yield exposure.
    terms = pd.DataFrame(dict(BPV=bonds.bpv, Face=bonds.get("face_unit", 100.),
                              Lot=pd.Series(lots, index=ids, dtype=float)))
    signed = signs * targets
    _, sized = bond_size(signed, terms, -1, 1.)
    achieved = signed.where(terms.Lot.isna(), -sized.Exposure)
    lost = ids[(np.sign(sized.Traded) != signs) | (np.sign(achieved) != signs) | ~np.isfinite(achieved)]
    if len(lost):
        raise ValueError(f"{', '.join(lost)} rounded to zero or changed sign. Check the lot size.")
    legs = bonds.assign(face=sized.Traded, face_unit=terms.Face, signed_bpv=achieved)
    scale = achieved.abs().max()
    weights = achieved / scale
    values = values.loc[max(values[i].first_valid_index() for i in ids):]
    limit = issue_horizon(day, bonds.maturity_date.min(), clock) if clock in data.FREQUENCIES else 0
    if len(ids) == 1:
        series, direction = values[ids[0]].copy(), -int(signs.iloc[0])
    else:
        name = "Switch residual" if len(ids) == 2 and signs.sum() == 0 else "Portfolio residual"
        series, direction = (values @ weights).rename(name), -1
    series.attrs.update(unit="bp", frequency=clock, limit=limit)
    return dict(legs=legs, day=day, clock=clock, currency=currency, scale=scale,
                weights=weights, series=series, direction=direction, limit=limit)


def bond_size(weights, terms, side, amount, anchor=None):
    """Use actual BPVs at entry and retain the exposure after rounding to lots."""
    if side not in (-1, 1) or amount is None or not np.isfinite(amount) or amount <= 0:
        raise ValueError("Choose a spread direction and a positive size.")
    if not weights.index.equals(terms.index) or (weights == 0).any() or not np.isfinite(weights).all():
        raise ValueError("Map the issue terms to the active weights.")
    lots = terms["Lot"]
    if (lots <= 0).any() or np.isinf(lots).any():
        raise ValueError("Use positive lot sizes or leave them blank.")
    rate = _bpv_rate(terms["BPV"], terms["Face"])
    unit = -side * weights / rate
    scale = amount if anchor is None else amount / abs(unit.loc[anchor])
    ideal = scale * unit
    traded = (ideal / lots).round().mul(lots).where(lots.notna(), ideal)
    if not np.isfinite([ideal, traded]).all():
        raise ValueError("Issue sizing is outside numerical precision.")
    return scale, terms.assign(Ideal=ideal, Traded=traded, Exposure=-traded * rate / scale)


def carry_horizons(paths, grid):
    """Use the first passage reference, retaining censored times as infinity in the inverse CDF."""
    mode = "grid" if grid or "bridge" not in paths else "bridge"
    stats = paths[mode][paths["reference"]]
    slow = np.quantile(stats["times"], .9, method="inverted_cdf")
    return stats, stats["mean"] if stats["fraction"] == 1 else None, slow


def carry_date(start, steps, frequency, confirmed=None):
    """Map whole observation intervals to a date, with an explicit daily calendar."""
    if not np.isfinite(steps) or steps < 0 or steps != int(steps):
        raise ValueError("Use a nonnegative whole observation count.")
    if not steps:
        return start
    if frequency == "Daily":
        if confirmed is None or (pd.Timestamp(confirmed) - start).days < steps:
            raise ValueError("Confirm the horizon date using the applicable trading calendar.")
        return pd.Timestamp(confirmed)
    if frequency == "Weekly":
        return start + pd.DateOffset(weeks=steps)
    return start + pd.DateOffset(months=steps * {"Monthly": 1, "Quarterly": 3, "Annual": 12}[frequency])


def repo_matches(tenor, start, end, market):
    """Compare the quoted tenor to the actual financing period between settlements."""
    term = str(tenor).strip().lower()
    if term in ("on", "o/n", "overnight"):
        term = "1d"
    match = re.fullmatch(r"(\d{1,5})[ -]*(d(?:ays?)?|w(?:eeks?|ks?)?|m(?:onths?|os?)?|y(?:ears?|rs?)?)", term)
    if not match or not 0 < int(match[1]) <= (end - start).days:
        return False
    n, unit = int(match[1]), match[2][0]
    if unit in ("m", "y"):
        months = n * (12 if unit == "y" else 1)
        if months > 12 * (end.year - start.year) + end.month - start.month:
            return False
        due = curves._roll(start, months)
    else:
        due = start + pd.DateOffset(days=n * (7 if unit == "w" else 1))
    return due == end or pd.Timestamp(curves._payments([due], market)[0]) == end


def bond_carry(positions, end, quotes, *, details=False, observed=False):
    """Signed cash by traded issue. Preserve available components when a financing term is missing."""
    end = pd.Timestamp(end)
    if (positions["Maturity"] <= end).any():
        raise ValueError("Carry is unavailable for horizons reaching an issue's redemption date.")
    traded = positions["Traded"]
    invalid = traded.eq(0) | np.sign(traded).ne(np.sign(positions.get("Ideal", traded)))
    if invalid.any():
        ids = ", ".join(positions.loc[invalid, "ID"])
        raise ValueError(f"{ids} rounded to zero or changed sign. Check the lot size.")
    if positions["Quote"].eq(end).all() and quotes is None:
        zeros = pd.DataFrame(0., index=positions.index, columns=["Price", "Coupons", "Funding", "Carry"])
        return zeros if details else zeros.Carry
    keys = ["ID", "Currency", "Quote", "Face", "Traded"]
    if (quotes is None or not quotes[keys].equals(positions[keys]) or not quotes["Horizon"].eq(end).all()
            or not positions["Quote"].le(end).all()):
        raise ValueError("Match each carry quote to the dates, currency, issue, face unit and signed amount.")
    cash = quotes.reindex(columns=["Entry", "Roll", "Flows", "Funding", "Rate", "Basis"]).apply(pd.to_numeric)
    if np.isinf(cash.to_numpy(float)).any() or (cash[["Entry", "Roll"]] <= 0).any().any() or (cash.Flows < 0).any():
        raise ValueError("Use finite values, positive dirty prices and nonnegative coupon amounts.")
    units = traded / positions["Face"]
    repo = cash.Rate.notna()
    if (repo & (cash.Funding.notna() | ~cash.Basis.isin([360, 365]))).any():
        raise ValueError("Use either a repo rate with ACT/360 or ACT/365, or a signed cash amount per issue.")
    same = positions["Quote"].eq(end)
    if repo.any() or "Settlement" in quotes or "Exit" in quotes:
        if not {"Settlement", "Exit"} <= set(quotes):
            raise ValueError("Supply both settlement dates.")
        start, exit_date = pd.to_datetime(quotes.Settlement), pd.to_datetime(quotes.Exit)
        if not ((start >= positions.Quote) & (exit_date >= end) & (exit_date >= start)).all():
            raise ValueError("Check settlement dates against the quote dates and each other.")
        if (exit_date >= positions.Maturity).any():
            raise ValueError("A settlement reaches redemption.")
        same = start.eq(exit_date)
        interest = -units * cash.Entry * cash.Rate * (exit_date - start).dt.days / cash.Basis
        cash.loc[repo, "Funding"] = interest[repo]
    parts = pd.DataFrame(dict(Price=units * (cash.Roll - cash.Entry), Coupons=units * cash.Flows,
                              Funding=cash.Funding))
    # When-issued quotes can move even if both trades settle on the issue date.
    if not observed:
        parts.loc[same] = 0.
    parts["Carry"] = parts.sum(axis=1, skipna=False)
    if details:
        return parts
    if not np.isfinite(parts.Carry).all():
        raise ValueError("Enter both dirty prices, interim flows and signed funding. Enter zeros explicitly.")
    return parts.Carry


def outcome_history(source, result, entry, end):
    """Reuse dated fits where possible. Any new marks stay outside the estimation history."""
    market = source["market"]
    prices, contracts = source["evaluation"]
    dates = pd.to_datetime(prices.quote_date)
    history = {entry: result["history"][entry]}
    sections, pending = {}, {}
    for day, rows in prices[dates.gt(entry) & dates.le(end)].groupby(dates):
        published = rows.get("available_date", pd.Series(pd.NaT, index=rows.index))
        release = data._cutoff(rows, published, "available_timestamp")
        known = release.isna() | release.le(data._cutoff(rows, rows.quote_date, "quote_timestamp"))
        if day in result["history"] and known.all():
            history[day] = result["history"][day]
            sections[day] = source["history"][day]
            continue
        if not known.any():
            history[day] = dict(error="No quotes available on the valuation date.")
            continue
        try:
            dated = data.prepare_bonds(rows[known], market, terms=contracts)
            sample = data.bond_history(dated, {c: c for c in dated}, source["issuer"], source["currency"],
                                       market, day, day)
            sections[day] = pending[day] = sample["history"][day]
        except ValueError as exc:
            history[day] = dict(error=str(exc))
    if pending:
        history.update(curves.fit_history(pending, market, *result["settings"]))
    return history, sections


def observed_exit(position, history, end, target=None, stop=None):
    """Use the first observed crossing at its actual quote, or the predeclared horizon."""
    legs, direction = position["legs"], position["direction"]
    residuals = issue_history(history, legs.index, end, forward=True)
    for day, fit in history.items():
        if day == position["day"] or "error" in fit:
            continue
        rows = _by_issue(fit["bonds"]).reindex(legs.index)
        same = rows.maturity_date.eq(legs.maturity_date) & rows.coupon_pct.eq(legs.coupon_pct)
        residuals.loc[day, ~same] = np.nan
    path = residuals.iloc[:, 0] if len(legs) == 1 else residuals @ position["weights"]
    for date, value in path.iloc[1:].items():
        if target is not None and direction * (value - target) >= 0:
            return path.loc[:date], "Target"
        if stop is not None and direction * (value - stop) <= 0:
            return path.loc[:date], "Stop"
    return path, "Horizon"


def position_cash(position, end, terms, *, settlement=None, spline=None, rows=None):
    """Signed dirty-price and coupon cash. An observed exit never uses the projected roll."""
    legs = position["legs"]
    market = legs.market.iloc[0]
    sizes = pd.DataFrame(dict(ID=legs.index, Currency=legs.currency, Quote=legs.quote_date,
                              Maturity=legs.maturity_date, Traded=legs.face, Face=legs.face_unit))
    quotes = sizes.assign(Entry=legs.dirty_price, Settlement=legs.settlement_date, Exit=settlement,
                          Horizon=end, Flows=np.nan, Roll=np.nan, Rate=terms.Rate, Basis=terms.Basis)
    if spline is None:
        if isinstance(rows, pd.DataFrame):
            exact = rows.quote_date.eq(end) & rows.issue_id.isin(legs.index)
            marks, _ = curves.prepare(rows.loc[exact], market, min_years=0)
            if not marks.empty:
                marks = _by_issue(marks).reindex(legs.index)
                same = marks.maturity_date.eq(legs.maturity_date) & marks.coupon_pct.eq(legs.coupon_pct)
                quotes["Exit"] = marks.settlement_date.where(same)
                quotes["Roll"] = marks.dirty_price.where(same)
        quotes = quotes.dropna(subset=["Exit"])
    for issue, exit_date in quotes.Exit.items():
        row = legs.loc[issue]
        if spline is not None:
            try:
                roll = curves.roll(row, market, spline, exit_date)
                quotes.loc[issue, ["Roll", "Flows"]] = roll["roll_price"], roll["coupons"]
                continue
            except ValueError:
                pass  # Coupons and financing can still be known outside the curve's support.
        quotes.at[issue, "Flows"] = curves.coupon_flows(row, market, exit_date)["coupons"]
    cash = bond_carry(sizes.loc[quotes.index], end, quotes, details=True, observed=spline is None).reindex(legs.index)
    return pd.DataFrame({"Settlement": pd.to_datetime(quotes.Exit), "Dirty price change": cash.Price, "Coupons": cash.Coupons,
                         "Gross cash": cash.Price + cash.Coupons, "Funding": cash.Funding,
                         "Costs": terms.Costs, "Net cash": cash.Carry - terms.Costs}, index=legs.index)


_EPS = np.finfo(float).eps


def _constant(x, scale):
    """Range indistinguishable from roundoff at the scale of the observations."""
    span = np.ptp(x, axis=0) if isinstance(x, np.ndarray) else x.max() - x.min()
    return span <= 8 * _EPS * scale


def fit(levels, changes=False):
    """Fit a single labelled covariance basis on the supplied calibration window."""
    if levels.shape[1] < 2 or not levels.columns.is_unique:
        raise ValueError("Select at least two distinct quotes.")
    if not levels.index.is_unique or not levels.index.is_monotonic_increasing:
        raise ValueError("Calibration dates must be unique and increasing.")
    levels = levels.astype(float)
    x = levels.diff().iloc[1:] if changes else levels
    t, n = x.shape
    if t < 2 or not np.isfinite(x.to_numpy()).all():
        raise ValueError("PCA requires at least two complete, finite observations.")
    flat = x.columns[_constant(x, levels.abs().max())]
    if len(flat):
        raise ValueError("No measurable variation in " + ", ".join(map(str, flat)) + ".")

    z = (x - x.mean()).to_numpy()
    c = z.T @ z / (t - 1)
    if not np.isfinite(c).all() or c.trace() <= 0:
        raise ValueError("The sample covariance must be finite with positive total variance.")
    try:
        values, v = np.linalg.eigh(c)
    except np.linalg.LinAlgError as error:
        raise ValueError("The covariance decomposition did not converge.") from error
    values, v = values[::-1], v[:, ::-1]
    tol = n * _EPS * values[0]
    if values[-1] < -32 * tol:
        raise ValueError("The sample covariance has a materially negative eigenvalue.")
    values = np.maximum(0, values)
    rank = min(t - 1, np.count_nonzero(values > tol))
    pcs = pd.Index([f"PC{j + 1}" for j in range(n)], name="Factor")
    splits = np.flatnonzero(np.diff(values[:rank]) >= -tol) + 1
    tied = pcs[:rank].isin(pcs[np.r_[splits - 1, splits]])

    # Largest absolute coefficient positive, breaking roundoff ties by stable ID.
    for column in v.T:
        candidates = np.flatnonzero(abs(column) >= abs(column).max() - n * _EPS)
        column *= np.sign(column[min(candidates, key=lambda i: str(x.columns[i]))])
    scores = z @ v
    checks = {
        "Eigenvectors": abs(c @ v - v * values).max() / values[0],
        "Orthogonality": abs(v.T @ v - np.eye(n)).max(),
        "Trace": abs(c.trace() - values.sum()) / c.trace(),
        "Reconstruction": abs(scores @ v.T - z).max() / abs(z).max(),
    }
    if not np.isfinite(list(checks.values())).all() or max(checks.values()) > 64 * n * _EPS:
        raise ValueError("Covariance decomposition or reconstruction failed numerical checks.")
    values = pd.Series(values, index=pcs)
    return dict(levels=levels, changes=changes, x=x, center=levels.mean(),
                cov=pd.DataFrame(c, index=x.columns, columns=x.columns),
                values=values, shares=values / values.sum(),
                loadings=pd.DataFrame(v, index=x.columns, columns=pcs),
                scores=pd.DataFrame(scores, index=x.index, columns=pcs),
                rank=rank, factors=list(pcs[:rank][~tied]), tied=list(pcs[:rank][tied]),
                tied_splits=tuple(splits), checks=checks)


def reconstruct(b, k):
    """Project onto the first k columns, returning fitted and observed minus fitted."""
    if not 0 <= k <= len(b["values"]):
        raise ValueError("Use a factor count between zero and the number of quotes.")
    if k in b["tied_splits"]:
        raise ValueError("Retain or omit the entire tied factor group.")
    fitted = b["scores"].iloc[:, :k] @ b["loadings"].iloc[:, :k].T + b["x"].mean()
    return fitted, b["x"] - fitted


def monitor(b, *, estimate_ou=True):
    """Describe each identifiable score over the full sample, then fit eligible levels."""
    scores = b["scores"][b["factors"]]
    current, sd = scores.iloc[-1], scores.std(ddof=1)
    z = (current - scores.mean()) / sd.where(np.isfinite(sd) & (sd > 0))
    table = pd.DataFrame({"Current": current, "SD": sd, "Z": z}).rename_axis("Factor")
    if b["changes"] or not estimate_ou:
        return table

    table["OU mean"] = table["Half-life"] = np.nan
    table["Reason"] = ""
    for factor, series in scores.items():
        try:
            fit = models.fit_ou(series)
        except (ValueError, ArithmeticError) as error:
            table.at[factor, "Reason"] = str(error)
        else:
            table.loc[factor, ["OU mean", "Half-life"]] = fit["mu"], fit["half_life"]
    return table


def _solve(matrix, rhs):
    """Solve quote sensitivities, allowing neither a regularizer nor a pseudoinverse."""
    a, d = np.asarray(matrix, float), np.asarray(rhs, float)
    if a.shape != (d.size, d.size) or not d.size or not np.isfinite(a).all() or not np.isfinite(d).all():
        raise ValueError("Supply one finite value for each independent constraint.")
    singular = np.linalg.svd(a, compute_uv=False)
    if singular[-1] <= np.sqrt(_EPS) * max(1, singular[0]):
        raise ValueError("The loadings are singular or unstable. Change the legs, factors or anchor.")
    solution = np.linalg.solve(a, d)
    scale = abs(a) @ abs(solution) + abs(d)
    if not np.isfinite(solution).all() or abs(a @ solution - d).max() > 32 * d.size * _EPS * scale.max():
        raise ValueError("The sensitivity equations could not be solved accurately.")
    return solution


def weights(b, supplied):
    """Pad signed quote coefficients in the original universe order."""
    w = pd.Series(supplied, dtype=float)
    columns = b["levels"].columns
    if not w.index.is_unique or not w.index.isin(columns).all():
        raise ValueError("Use distinct quotes from the PCA universe.")
    if not np.isfinite(w).all() or not w.any():
        raise ValueError("Use finite weights and at least one nonzero coefficient.")
    return w.reindex(columns, fill_value=0.)


def _other_legs(legs, anchor, coefficient):
    if len(set(legs)) != len(legs) or anchor not in legs:
        raise ValueError("Choose distinct legs and one of them as the anchor.")
    if not np.isfinite(coefficient) or coefficient == 0:
        raise ValueError("Use a finite nonzero anchor coefficient.")
    return [leg for leg in legs if leg != anchor]


def hedge(b, legs, anchor, coefficient=1., target=None):
    """Neutralize the first len(legs) - 1 factors at a fixed anchor coefficient."""
    others = _other_legs(legs, anchor, coefficient)
    v = b["loadings"]
    if not set(legs).issubset(v.index):
        raise ValueError("All legs must belong to this PCA universe.")
    constrained = v.columns[:len(others)]
    if len(others) >= b["rank"]:
        raise ValueError("Choose fewer legs. The hedge would eliminate all measurable variation.")
    if len(others) in b["tied_splits"]:
        raise ValueError("Hedge the whole tied factor group or leave it out.")
    w = weights(b, {anchor: coefficient})
    if others:
        w.loc[others] = _solve(v.loc[others, constrained].T, -v.loc[anchor, constrained] * coefficient)
    if target is not None:
        if target not in b["factors"]:
            raise ValueError("Choose a positive-variance factor outside a tied eigenspace.")
        if abs(w @ v[target]) <= np.sqrt(_EPS) * abs(w).sum():
            raise ValueError("The position lacks exposure to the selected factor. Change the legs.")
    return w


def benchmark(legs, anchor, coefficient=1.):
    """Parallel-shift neutral reference at the same anchor scale."""
    others = _other_legs(legs, anchor, coefficient)
    if not others:
        raise ValueError("A parallel-neutral benchmark needs at least two legs.")
    w = pd.Series(-float(coefficient) / len(others), index=legs)
    w[anchor] = coefficient
    return w


def project(levels, center, weights):
    """Use frozen labelled coefficients and a fixed level origin on any history."""
    if not levels.index.is_unique or not levels.index.is_monotonic_increasing:
        raise ValueError("Projection dates must be unique and increasing.")
    if not all(isinstance(s, pd.Series) and s.index.equals(levels.columns) for s in (center, weights)):
        raise ValueError("Level columns, centre and weights must have the same quote order.")
    position = (levels - center) @ weights
    if not np.isfinite(position).all():
        raise ValueError("Projection requires finite levels, centre and coefficients.")
    return position.rename("PCA basket")


def observed_path(panel, b, confirmed, horizon):
    """Project new quotes only, preserving empty periods and the entry definition."""
    levels, later = panel["levels"], panel["later"]
    entry, frequency = levels.index[-1], panel["frequency"]
    dates = later.index
    if frequency == "Daily":
        steps = (dates - entry).days if (levels.index.day_of_week >= 5).any() else np.busday_count(
            entry.date(), dates.to_numpy(dtype="datetime64[D]"))
    else:
        period = data.PERIOD[frequency]
        steps = dates.to_period(period).asi8 - entry.to_period(period).ordinal
    steps = pd.Index(steps)
    keep = np.asarray((steps > 0) & (steps <= horizon) & ~steps.duplicated(keep=False))
    y = project(later.loc[keep], b["center"], confirmed["weights"])
    external = confirmed["external"]
    if external:
        index = external["later"].reindex(y.index)
        y = y - external["intercept"] - external["slope"] * index
    return y.set_axis(steps[keep]).where(np.isfinite(y.to_numpy())).dropna()


def scenario(b, moves, factors):
    """Infer all quote moves from a square system of observed legs and assumed factors."""
    moves = pd.Series(moves, dtype=float)
    if not moves.index.is_unique or not moves.index.isin(b["levels"].columns).all():
        raise ValueError("Supply moves for distinct quotes in the PCA universe.")
    if len(set(factors)) != len(factors) or not set(factors).issubset(b["factors"]):
        raise ValueError("Use distinct, identifiable factors.")
    v = b["loadings"][list(factors)]
    return (v @ _solve(v.loc[moves.index], moves)).rename("Implied move")


def surface(loading, expiry, tenor):
    """Restore a labelled expiry-by-underlying grid, leaving unobserved cells blank."""
    grid = pd.DataFrame({"Expiry": expiry, "Tenor": tenor, "Loading": loading})
    if grid.isna().any().any() or grid.duplicated(["Expiry", "Tenor"]).any():
        raise ValueError("Supply one distinct expiry and tenor pair for each loading.")
    return grid.pivot(index="Expiry", columns="Tenor", values="Loading")


def _paired(y, x, start=None):
    """Match actual observation dates without filling missing values."""
    if not y.index.is_unique or not x.index.is_unique:
        raise ValueError("Use distinct observation dates.")
    pair = pd.concat([y.rename("y"), x.rename("x")], axis=1, join="inner").dropna().sort_index()
    if start is not None:
        pair = pair.loc[pd.Timestamp(start):]
    if not np.isfinite(pair.to_numpy()).all():
        raise ValueError("Matched observations must be finite.")
    return pair


def regress(y, x, start=None):
    """Fit y on a constant and x over exact common dates."""
    pair = _paired(y, x, start)
    if len(pair) < 3 or _constant(pair, pair.abs().max()).any():
        raise ValueError("At least three matched observations with variation in both series are needed.")
    yc, xc = pair.y - pair.y.mean(), pair.x - pair.x.mean()
    slope = (xc @ yc) / (xc @ xc)
    intercept = pair.y.mean() - slope * pair.x.mean()
    corr = np.clip(slope * np.linalg.norm(xc) / np.linalg.norm(yc), -1, 1)
    if not np.isfinite([slope, intercept, corr]).all():
        raise ValueError("The fitted relationship is numerically unstable.")
    return dict(y=pair.y, x=pair.x, n=len(pair), slope=slope, intercept=intercept, corr=corr,
                r2=corr**2, residual=(yc - slope * xc).rename("Residual"))


def _score_corr(values, scale):
    """Centre within the window and mask ranges negligible at the full score scale."""
    flat = _constant(values, scale)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(values, rowvar=False)
    corr[flat, :] = corr[:, flat] = np.nan
    return corr


def window_bounds(dates):
    """The excluded boundary must be on or after the first date and before the third last."""
    if len(dates) < 4:
        return None
    end = dates[-1]

    def whole_months(date):
        return (end.year - date.year) * 12 + end.month - date.month - int(end.day < date.day)

    low, high = whole_months(dates[-3]) + 1, whole_months(dates[0])
    return (low, high) if low <= high else None


def _recent(scores, months):
    start = scores.index[-1] - pd.DateOffset(months=months)
    return scores.loc[scores.index > start]


def recent_correlations(scores, months):
    """Return the included score dates and the latest genuine subperiod matrix."""
    recent = _recent(scores, months)
    if len(recent) < 3 or len(recent) == len(scores):
        return recent.index, None
    matrix = _score_corr(recent.to_numpy(), scores.abs().max().to_numpy())
    return recent.index, pd.DataFrame(matrix, index=scores.columns, columns=scores.columns)


def rolling_factors(pair, months):
    """Use (date minus calendar months, date] on the two fixed score histories."""
    dates = pair.index
    starts = dates.searchsorted(dates - pd.DateOffset(months=months), side="right")
    first = starts.searchsorted(1)  # Earlier windows start before the score history.
    values, scale = pair.to_numpy(), pair.abs().max().to_numpy()
    result = np.full(len(pair), np.nan)
    for end in range(first, len(pair)):
        window = values[starts[end]:end + 1]
        if len(window) >= 3:
            result[end] = _score_corr(window, scale)[0, 1]
    return pd.Series(result[first:], index=dates[first:], name="Correlation")


def rolling(y, x, window):
    """Rolling correlation over matched observations, with no refitting of scores."""
    pair = _paired(y, x)
    if window < 3 or window > len(pair):
        raise ValueError("Choose a window of at least three matched observations within the sample.")
    centered = pair - pair.mean()
    result = centered.y.rolling(window).corr(centered.x)
    flat = _constant(pair.rolling(window), pair.abs().max()).any(axis=1)
    return result.mask(flat | ~np.isfinite(result)).clip(-1, 1).rename("Correlation")


def external_hedge(position, index, start=None):
    """Estimate on the chosen dates and apply the same intercept and slope to all matched levels."""
    pair = _paired(position, index)
    if pair.empty or pair.index[-1] != position.index[-1]:
        raise ValueError("The external series must have an observation at the position cutoff.")
    result = regress(pair.y, pair.x, start)
    if result["residual"].std() <= 32 * _EPS * result["y"].abs().max():
        raise ValueError("The external hedge leaves no measurable residual variance.")
    result["series"] = (pair.y - result["intercept"] - result["slope"] * pair.x).rename("Hedged basket")
    if not np.isfinite(result["series"]).all():
        raise ValueError("The estimated hedge does not give finite residuals over the matched history.")
    return result


def external_shock(b, index, shock, start=None):
    """Regress changes sharing both endpoints. Change PCA scores are already changes."""
    if not np.isfinite(shock) or not b["factors"]:
        raise ValueError("A finite shock and identifiable factors are required.")
    dx = index.reindex(b["levels"].index).diff()
    scores = b["scores"] if b["changes"] else b["scores"].diff()
    slopes = pd.Series({pc: regress(scores[pc], dx, start)["slope"] for pc in b["factors"]})
    return b["loadings"][slopes.index] @ (slopes * shock), slopes


def regressions(b, position, months=None, *, fits=None):
    """Compare fixed scores with levels or matched changes, optionally saving the fits for plotting."""
    y = position.reindex(b["levels"].index)
    if b["changes"]:
        y = y.diff()
    scores = b["scores"].iloc[:, :b["rank"]]
    sample = scores if months is None else _recent(scores, months)
    matched = y.loc[sample.index].dropna()
    sample = sample.loc[matched.index]
    flat = months is not None and _constant(matched, y.abs().max())
    duplicate = months is not None and len(sample) == y.count()
    rows = {}
    for factor, score in sample.items():
        row = rows[factor] = {"Start": sample.index.min(), "End": sample.index.max(), "N": len(sample),
                              "Slope": np.nan, "Correlation": np.nan, "R²": np.nan, "Reason": ""}
        try:
            if duplicate:
                raise ValueError("The recent and full windows coincide.")
            if months is not None and len(sample) >= 3 and (flat or _constant(score, scores[factor].abs().max())):
                raise ValueError("No measurable variation in the recent " + ("spread." if flat else "factor."))
            fit = regress(matched, score)
            row.update({"Slope": fit["slope"], "Correlation": fit["corr"], "R²": fit["r2"]})
        except ValueError as error:
            row["Reason"] = str(error)
            fit = dict(x=score, y=matched)
        if fits is not None:
            fits[factor] = fit
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("Factor")


def exposures(b, supplied, *, fits=None):
    """Check each calibration regression against its loading and variance decomposition."""
    w = weights(b, supplied)
    variance = w @ b["cov"] @ w
    scale = b["values"].iloc[0] * (w @ w)
    tol = _EPS * len(w)
    if not np.isfinite(variance) or variance <= tol * scale:
        raise ValueError("The position has no measurable variance. Change the legs or weights.")
    values = b["values"].iloc[:b["rank"]]
    beta = b["loadings"][values.index].T @ w
    risk = beta * np.sqrt(values)
    shares = risk**2 / variance
    table = regressions(b, project(b["levels"], b["center"], w), fits=fits)
    # Small eigenvalues amplify covariance roundoff in regression slopes.
    error = 64 * tol * scale / variance
    if (abs(shares.sum() - 1) > error
            or ((table["Slope"] - beta).abs() * values > 64 * tol * b["values"].iloc[0] * abs(w).sum()).any()
            or (table["R²"] - shares).abs().max() > error):
        raise ValueError("Exposure regressions do not agree with the calibration covariance.")
    return pd.DataFrame({"Exposure": beta, "1 SD": risk, "Share": shares}).join(
        table.drop(columns=["Start", "End"]))


def stability(b, supplied, years):
    """Refit in disjoint calendar blocks and project the original weights on each basis."""
    if years not in (1, 5):
        raise ValueError("Use one-year or five-year blocks.")
    levels = b["levels"]
    dates = levels.index
    # Allow for weekends and holidays at either year boundary.
    cadence = max(pd.Timedelta(days=4), dates.to_series().diff().median())
    w = weights(b, supplied)
    reference = b["loadings"]
    base = (w @ reference) * np.sqrt(b["values"])
    rows, profiles = [], {}
    starts = dates.year - (dates.year - dates[0].year) % years
    for year, block in levels.groupby(starts):
        first, last = block.index[[0, -1]]
        name = str(year) if last.year == year else f"{year}–{last.year}"
        partial = first - pd.Timestamp(year, 1, 1) > cadence or pd.Timestamp(year + years - 1, 12, 31) - last > cadence
        info = {"Block": name, "Start": first, "End": last, "N": len(block) - int(b["changes"]),
                "Partial": partial}
        try:
            local = fit(block, b["changes"])
        except ValueError as error:
            rows.append({**info, "Factor": None, "Note": str(error)})
            continue
        pcs = reference.columns[:min(local["rank"], b["rank"])]
        v = local["loadings"][pcs]
        similarities = reference.iloc[:, :b["rank"]].T @ v
        signs = np.where(np.diag(similarities) < 0, -1, 1)
        aligned = profiles[name] = v * signs
        beta = w @ aligned
        risk = beta * np.sqrt(local["values"][pcs])
        splits = set(local["tied_splits"]) | set(b["tied_splits"])
        for i, pc in enumerate(pcs):
            matches = similarities[pc].abs()
            alignment = matches[pc]
            closest = matches.idxmax()
            note = "" if closest == pc else f"Closer to Factor {closest[2:]}. Check for rotation or a swap."
            if (matches.max() - matches <= len(w) * _EPS).sum() > 1:
                note = "The closest original factor is ambiguous."
            if pc in local["tied"] or pc in b["tied"]:
                note = "Tied eigenvalues. Individual loadings are not unique."
                alignment = np.nan
            elif alignment <= len(w) * _EPS:
                note = "Possible factor swap. The loading sign cannot be aligned."
                alignment = np.nan
            if pd.isna(alignment):
                del aligned[pc]
            # A joint result must not split a tied group in either basis.
            pair = pcs[i:i+2] if i not in splits and i + 2 not in splits else []
            rows.append({**info, "Factor": pc, "Exposure": beta[pc] if pc in aligned else np.nan,
                         "1 SD": risk[pc] if pc in aligned else np.nan, "Alignment": alignment, "Note": note,
                         "Pair": " + ".join(pair) if len(pair) == 2 else "",
                         "Joint risk": np.linalg.norm(risk[pair]) if len(pair) == 2 else np.nan,
                         "Base joint risk": np.linalg.norm(base[pair]) if len(pair) == 2 else np.nan})
        for pc in reference.columns[len(pcs):b["rank"]]:
            rows.append({**info, "Factor": pc, "Note": "Too few independent observations for this factor."})
    return pd.DataFrame(rows), profiles
