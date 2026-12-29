"""Government bond cash flows and joint estimation of a common discount curve."""

from calendar import monthrange
from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np
import pandas as pd
from pandas.tseries import holiday
from scipy.interpolate import CubicSpline
from scipy.linalg import qr
from scipy.optimize import brentq, least_squares, minimize


# Bond conventions
FREQUENCY = {"US Treasury": 2, "German federal": 1}


@lru_cache
def _calendar(market):
    """Regular Fedwire and TARGET payment holidays. Settlement is supplied explicitly."""
    if market == "US Treasury":
        # Fedwire stays open on Friday when a fixed-date holiday falls on Saturday.
        rules = [holiday.Holiday(h.name, month=h.month, day=h.day, start_date=h.start_date,
                                 observance=holiday.sunday_to_monday) if h.observance else h
                 for h in holiday.USFederalHolidayCalendar.rules]
        dates = holiday.AbstractHolidayCalendar(rules=rules).holidays("1971", "2200")
    else:
        rules = [holiday.Holiday("New Year", month=1, day=1), holiday.Holiday("Christmas", month=12, day=25),
                 holiday.GoodFriday, holiday.EasterMonday, holiday.Holiday("Labour Day", month=5, day=1),
                 holiday.Holiday("Boxing Day", month=12, day=26)]
        dates = holiday.AbstractHolidayCalendar(rules=rules).holidays("2000", "2200")
        dates = dates.union(pd.to_datetime(["1999-01-01", "1999-12-31", "2001-12-31"]))
    return np.busdaycalendar(holidays=dates.to_numpy(dtype="datetime64[D]"))


def _roll(anchor, months):
    """Shift directly from the contractual anchor, preserving month ends through February."""
    years, month = divmod(anchor.month - 1 + months, 12)
    year = anchor.year + years
    last = monthrange(year, month + 1)[1]
    return anchor.replace(year=year, month=month + 1, day=last if anchor.is_month_end else min(last, anchor.day))


def _times(settlement, dates, market):
    """ACT/365 fixed to following business-day payments. Accrual dates stay unadjusted."""
    if settlement.year < (1971 if market == "US Treasury" else 1999) or dates[-1].year >= 2200:
        raise ValueError("Payment dates outside the supported calendar.")
    payments = np.busday_offset(np.array(dates, dtype="datetime64[D]"), 0, roll="forward",
                                busdaycal=_calendar(market))
    return (payments - np.datetime64(settlement, "D")).astype(float) / 365


def benchmark(settlement, years, market):
    """Fresh par issue with regular full coupons from settlement and no accrued interest."""
    frequency = FREQUENCY[market]
    count = years * frequency
    if not np.isfinite(count) or count <= 0 or count != int(count) or settlement.year + years >= 2200:
        raise ValueError("Choose a tenor comprising whole coupon periods.")
    dates = [_roll(settlement, i * (12 // frequency)) for i in range(1, int(count) + 1)]
    return _times(settlement, dates, market), np.full(len(dates), 1 / frequency)


@dataclass
class Bond:
    times: np.ndarray
    flows: np.ndarray
    periods: np.ndarray
    frequency: int

    def price(self, y):
        """Dirty price per 100 at the quoted annual yield in decimal units."""
        rate = y / self.frequency
        if self.frequency == 2 and self.periods[-1] <= 1:
            return self.flows[-1] / (1 + rate * self.periods[-1])
        return self.flows @ np.exp(-self.periods * np.log1p(rate))

    def yield_from_price(self, dirty):
        if not np.isfinite(dirty) or dirty <= 0:
            raise ValueError("Supply a finite positive dirty price.")
        lower, upper = -.5 * self.frequency, 1.
        while self.price(lower) < dirty and lower + self.frequency > .0002:
            lower = (lower - self.frequency) / 2
        while self.price(upper) > dirty and np.isfinite(upper):
            upper *= 2
        if self.price(lower) < dirty or not np.isfinite(upper):
            raise ValueError("Cannot bracket the yield. Check price and terms.")
        y = brentq(lambda rate: self.price(rate) - dirty, lower, upper, xtol=1e-14)
        if not np.isclose(self.price(y), dirty, rtol=1e-11, atol=1e-11):
            raise ValueError("The quoted yield does not reproduce the dirty price.")
        return y


def issue_types(market):
    issues = (("treasury", "treasurynote", "treasurybond", "ustreasurynote", "ustreasurybond", "tnote", "tbond")
              if market == "US Treasury" else ("bund", "bobl", "schatz", "bko", "obl", "dbr"))
    return ("bond", "note", "bullet", "nominal", "fixed", "fixedrate", "fixedratebullet",
            "governmentbond", "fixedratebond", "zerocoupon", "zerocouponbond", *issues)


def unfamiliar_type(label):
    if re.search(r"\b(tips|frns?|bills?|strips?|floating|inflation|callable|amorti[sz]ing)\b", label, re.I):
        return False
    return all(re.sub("[^a-z]", "", label.lower()) not in issue_types(m) for m in FREQUENCY)


def _schedule(row, market, min_years):
    """Regular bullet coupons, Actual/Actual ICMA. The original issue date only affects age."""
    settlement, maturity = row["settlement_date"], row["maturity_date"]
    coupon, frequency = row["coupon_pct"], FREQUENCY[market]
    if pd.isna(settlement) or pd.isna(maturity) or not row["quote_date"] <= settlement < maturity:
        raise ValueError("Use quote date ≤ settlement < maturity.")
    if row.get("issue_date", pd.NaT) > row["quote_date"]:
        raise ValueError("Original issue date follows the quote date.")
    if maturity < _roll(settlement, round(12 * min_years)):
        raise ValueError("Below the minimum remaining maturity.")
    if pd.isna(coupon) or not np.isfinite(coupon) or coupon < 0 or row["frequency"] != frequency:
        raise ValueError(f"Supply a nonnegative coupon and {frequency} payment(s) per year.")
    flags = ("inflation_linked", "floating_rate", "callable", "stripped", "amortising")
    if any(row.get(key) == 1 for key in flags):
        raise ValueError("Only nominal fixed-rate bullet issues are supported.")
    allowed = {
        "instrument_type": issue_types(market),
        "payment_adjustment": ("f", "following"),
        "day_count": ("actualactual", "actact", "actacticma", "actualactualicma", "actactisma")}
    for key, options in allowed.items():
        if pd.notna(row.get(key)) and re.sub("[^a-z]", "", str(row[key]).lower()) not in options:
            raise ValueError(f"Unsupported {key} {row[key]}.")

    months = 12 // frequency
    dates = []
    previous = maturity
    while previous > settlement:
        dates.append(previous)
        previous = _roll(maturity, -len(dates) * months)
    dates.reverse()
    # No separate ex-coupon period. The coupon due on settlement belongs to the seller.
    first, dated = row.get("first_coupon_date", pd.NaT), row.get("dated_date", pd.NaT)
    last, ex = row.get("last_coupon_date", pd.NaT), row.get("ex_coupon_date", pd.NaT)
    start = first if pd.notna(first) else dated
    if pd.notna(start):
        gap = (maturity.year - start.year) * 12 + maturity.month - start.month
        if gap % months or start != _roll(maturity, -gap):
            raise ValueError("Irregular coupon dates are unsupported. Check the original schedule.")
    if (first > dates[0] or dated > previous or
            pd.notna(last) and last not in (maturity, _roll(maturity, -months)) or
            first == dates[0] and pd.notna(dated) and dated != previous):
        raise ValueError("Irregular coupon periods are unsupported. Check the original schedule.")
    if pd.notna(ex) and ex != dates[0]:
        raise ValueError("Separate ex-coupon periods are unsupported.")
    elapsed = (settlement - previous).days / (dates[0] - previous).days
    payment = coupon / frequency
    flows = np.full(len(dates), payment)
    flows[-1] += 100
    periods = np.arange(1, len(dates) + 1) - elapsed
    if not coupon:
        dates, periods, flows = dates[-1:], periods[-1:], flows[-1:]
    return Bond(_times(settlement, dates, market), flows, periods, frequency), payment * elapsed


def _terms(row, market, min_years):
    bond, interest = _schedule(row, market, min_years)
    accrued = row.get("accrued")
    if pd.isna(accrued):
        accrued = interest
    precision = row.get("quote_precision")
    precision = .001 if pd.isna(precision) else precision
    maximum = row["coupon_pct"] / bond.frequency if interest else 0
    if not np.isfinite([accrued, precision]).all() or precision <= 0 or not 0 <= accrued <= maximum:
        raise ValueError("Check accrued interest and positive quote precision per 100.")
    clean, dirty = row.get("clean_price"), row.get("dirty_price")
    if pd.notna(clean):
        if not np.isfinite(clean) or clean <= 0:
            raise ValueError("Supply a finite positive clean price.")
        if pd.notna(dirty) and not np.isclose(dirty, clean + accrued, rtol=1e-14, atol=precision):
            raise ValueError("Clean price plus accrued interest differs from dirty price.")
        if pd.isna(dirty):
            dirty = clean + accrued
    if pd.isna(dirty):
        raise ValueError("Supply a dirty or clean price per 100.")
    y = bond.yield_from_price(dirty)
    bpv = (bond.price(y - .0001) - bond.price(y + .0001)) / 2
    if not np.isfinite(bpv) or bpv <= 0:
        raise ValueError("Nonpositive or nonfinite BPV. Check price and terms.")
    return dict(row, bond=bond, accrued=accrued, dirty_price=dirty, ytm=y, bpv=bpv)


def prepare(rows, market, min_years=1.):
    """Prepare a single cross-section, retaining every reason for exclusion."""
    if market not in FREQUENCY:
        raise ValueError("Choose US Treasury or German federal bond conventions.")
    included, exclusions = [], []
    for row in rows.to_dict("records"):
        try:
            included.append(_terms(row, market, min_years))
        except ValueError as exc:
            exclusions.append(f"{row['issue_id']} · {exc}")
    bonds = pd.DataFrame(included)
    if not bonds.empty and bonds.settlement_date.nunique() != 1:
        raise ValueError("Align all eligible issues to one settlement date before fitting.")
    return bonds, exclusions


# Calibration
KNOTS = (0, .5, 1, 1.5, 2, 5, 7, 10, 12, 15, 20, 30, 35)
LOSSES = ("Squared price errors", "Absolute price errors", "Weighted squared price errors")


def knot_grid(knots):
    grid = np.asarray(knots, dtype=float)
    if (grid.ndim != 1 or grid.size < 2 or not np.isfinite(grid).all()
            or grid[0] != 0 or np.any(np.diff(grid) <= 0)):
        raise ValueError("Enter strictly increasing knots in years beginning at zero.")
    return grid


def discount(spline, times):
    """The natural spline interpolates h(t) = -log D(t), with h(0) fixed at zero."""
    with np.errstate(over="ignore"):
        factors = np.exp(-spline(times, extrapolate=False))
    if not np.isfinite(factors).all() or np.any(factors <= 0):
        raise ValueError("Check discount factors and keep payments inside the knot range.")
    return factors


def par_rate(spline, times, accruals):
    """Annual decimal coupon of a new par bond with no issue effects or accrued interest."""
    times, accruals = np.asarray(times, float), np.asarray(accruals, float)
    if (times.ndim != 1 or not times.size or times.shape != accruals.shape or times[0] <= 0
            or np.any(np.diff(times) <= 0) or np.any(accruals <= 0)):
        raise ValueError("Provide increasing payment times and positive coupon accruals.")
    factors = discount(spline, times)
    annuity = accruals @ factors
    if not np.isfinite(annuity) or annuity <= 0:
        raise ValueError("The par annuity must be finite and positive.")
    coupon = (1 - factors[-1]) / annuity
    if not np.isclose(100 * (factors[-1] + coupon * annuity), 100, rtol=0, atol=1e-10):
        raise ValueError("The synthetic bond does not reprice to par.")
    return coupon


def _regressors(bonds, effects):
    columns = []
    for name in effects:
        if name not in bonds:
            raise ValueError(f"Supply {name} for every eligible issue or remove the effect.")
        values = bonds[name]
        if name == "issue_date":
            # Use original issuance and age at the quote date, in years.
            values = (bonds.quote_date - values).dt.days / 365.25
            valid = values >= 0
        elif name == "amount_outstanding_bn":
            valid = values > 0
        elif name.startswith("deliverable_"):
            valid = values.isin([0, 1])
            values = values * bonds.bpv
        else:
            raise ValueError(f"Unknown issue effect {name}.")
        bad = ~(valid & np.isfinite(values)).fillna(False)
        if bad.any():
            raise ValueError(f"Check {name} for " + ", ".join(bonds.issue_id[bad].astype(str)) + ".")
        columns.append(values.to_numpy(float))
    return np.column_stack(columns) if columns else np.empty((len(bonds), 0))


def _identified(jac, names):
    lengths = np.linalg.norm(jac, axis=0)
    scaled = jac / np.where(lengths > 0, lengths, 1)
    singular = np.linalg.svd(scaled, compute_uv=False)
    rank = np.count_nonzero(singular > singular[0] * max(jac.shape) * np.finfo(float).eps)
    if rank < len(names):
        _, _, pivot = qr(scaled, mode="economic", pivoting=True)
        redundant = ", ".join(names[j] for j in pivot[rank:])
        raise ValueError(f"Rank-deficient price Jacobian. Review unsupported knots or redundant effects ({redundant}).")
    return rank, singular[0] / singular[-1]


def _absolute_fit(error, jac, start):
    """Minimise sum(u) subject to -u <= price error <= u, with one slack per bond."""
    k = len(start)
    initial = np.abs(error(start))
    identity = np.eye(len(initial))
    scale = np.linalg.norm(jac(start), axis=0)
    scale[scale == 0] = 1

    def constraints(z):
        r = error(start + z[:k] / scale)
        return np.r_[z[k:] - r, z[k:] + r]

    def derivative(z):
        j = jac(start + z[:k] / scale) / scale
        return np.block([[-j, identity], [j, identity]])

    weights = np.r_[np.zeros(k), np.ones(len(initial))]
    result = minimize(lambda z: weights @ z, np.r_[np.zeros(k), initial], jac=lambda z: weights,
                      method="SLSQP", constraints=dict(type="ineq", fun=constraints, jac=derivative),
                      options=dict(ftol=1e-10, maxiter=500))
    if not result.success:
        raise ValueError(f"Absolute error fit failed. {result.message}")
    return start + result.x[:k] / scale


def fit(bonds, knots=KNOTS, effects=(), loss=LOSSES[0]):
    """Jointly estimate free negative log discounts and linear issue effects for one date."""
    knots = knot_grid(knots)
    k = len(knots) - 1
    names = [f"{t:g}Y" for t in knots[1:]] + list(effects)
    if len(bonds) <= len(names):
        raise ValueError(f"{len(bonds)} bonds available for {len(names)} parameters. "
                         "Reduce the number of knots or include more eligible bonds.")
    if bonds.issue_id.duplicated().any() or bonds.quote_date.nunique() != 1 or bonds.settlement_date.nunique() != 1:
        raise ValueError("Use one quote per issue and a common quote and settlement date.")
    if loss not in LOSSES:
        raise ValueError("Choose a supported price loss.")
    if (not np.isfinite(bonds[["dirty_price", "bpv", "ytm"]]).all().all()
            or (bonds[["dirty_price", "bpv"]] <= 0).any().any()):
        raise ValueError("Each bond needs a finite yield, positive dirty price and positive BPV.")
    controls = _regressors(bonds, effects)
    prices = bonds.dirty_price.to_numpy(float)
    variance = np.ones(len(bonds))
    if loss == LOSSES[2]:
        variance = np.asarray(bonds.get("price_variance", np.nan), dtype=float)
        if not np.isfinite(variance).all() or np.any(variance <= 0):
            raise ValueError("Supply a finite positive price variance for each issue.")
    # Variances are relative. A common scale must not change solver stopping tolerances.
    weights = np.sqrt(variance.min()) / np.sqrt(variance)

    times = np.concatenate([b.times for b in bonds.bond])
    flows = np.concatenate([b.flows for b in bonds.bond])
    offsets = np.cumsum([0] + [len(b.flows) for b in bonds.bond])[:-1]
    if not np.isfinite(times).all() or times.min() <= 0 or times.max() > knots[-1]:
        raise ValueError(f"Cover all future cash flows through {times.max():.6g} years with the knot grid.")
    # Each column gives the response of h to a unit change at one free knot.
    basis = CubicSpline(knots, np.eye(k + 1)[:, 1:], bc_type="natural", extrapolate=False)(times)

    def present_values(p):
        return flows * np.exp(-basis @ p[:k])

    def error(p):
        common = np.add.reduceat(present_values(p), offsets)
        return (common + controls @ p[k:] - prices) * weights

    def jac(p):
        gradient = np.add.reduceat(-present_values(p)[:, None] * basis, offsets, axis=0)
        return np.column_stack((gradient, controls)) * weights[:, None]

    start = np.r_[knots[1:] * bonds.ytm.median(), np.zeros(len(effects))]
    with np.errstate(over="raise", invalid="raise"):
        if loss == LOSSES[1]:
            params = _absolute_fit(error, jac, start)
        else:
            result = least_squares(error, start, jac=jac, x_scale="jac")
            if not result.success:
                raise ValueError(f"Curve fit failed. {result.message}")
            params = result.x
    rank, condition = _identified(jac(params) / weights[:, None], names)
    warnings = []
    if condition > 1 / np.sqrt(np.finfo(float).eps):
        warnings.append(f"Weak identification. Scaled Jacobian condition number {condition:.3g}. Review the knot grid.")

    spline = CubicSpline(knots, np.r_[0, params[:k]], bc_type="natural", extrapolate=False)
    common = np.add.reduceat(flows * discount(spline, times), offsets)
    premium = controls @ params[k:]
    fitted = common + premium
    residual = prices - fitted
    objective = np.abs(residual).sum() if loss == LOSSES[1] else np.sum(residual**2 / variance)
    if not np.isfinite(objective) or np.any(fitted <= 0):
        raise ValueError("The fitted prices or loss are invalid. Review the issue terms and knot grid.")
    yields = np.array([b.yield_from_price(price) for b, price in zip(bonds.bond, fitted)])
    if not np.isfinite(yields).all():
        raise ValueError("Check the fitted issue yields.")
    status = np.where(np.isclose(prices, fitted, rtol=1e-12, atol=1e-12), "At fitted value",
                      np.where(residual > 0, "Rich", "Cheap"))
    detail = bonds.assign(common_price=common, premium=premium, fitted_price=fitted, residual=residual,
                          residual_bp=residual / bonds.bpv, fitted_ytm=yields, spread_bp=(bonds.ytm - yields) * 1e4,
                          status=status)
    return dict(bonds=detail, coefficients=pd.Series(params[k:], index=effects), spline=spline,
                objective=objective, condition=condition, rank=rank, warnings=warnings, params=params)


def cross_section(rows, market, min_years):
    """Keep observable yields available when calibration fails or has not been run."""
    if isinstance(rows, str):
        return dict(error=rows)
    try:
        bonds, excluded = prepare(rows, market, min_years)
    except ValueError as exc:
        return dict(error=str(exc))
    result = dict(bonds=bonds, excluded=excluded)
    if bonds.empty:
        result["error"] = "No eligible issues. Review terms and maturity coverage."
    return result


def fit_history(sections, market, min_years, knots, effects, loss, progress=None):
    """Fit each quote date independently, with the same specification even after a failure."""
    results = {}
    for i, (day, rows) in enumerate(sections.items(), 1):
        result = cross_section(rows, market, min_years)
        if "error" not in result:
            try:
                result.update(fit(result["bonds"], knots, effects, loss))
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                result["error"] = str(exc)
        results[day] = result
        if progress:
            progress(i / len(sections))
    return results


def par_history(results, years, market):
    """Revalue new par bonds inside the observed maturity range, without recalibrating."""
    rates = pd.DataFrame(index=pd.DatetimeIndex(results, name="date"),
                         columns=[f"{t:g}Y" for t in years], dtype=float)
    errors = {}
    for day, result in results.items():
        if "error" in result:
            errors[day] = result["error"]
            continue
        bonds = result["bonds"]
        settlement = bonds.settlement_date.iloc[0]
        first, last = bonds.maturity_date.min(), bonds.maturity_date.max()
        missing = []
        for t, label in zip(years, rates):
            if not first <= _roll(settlement, int(12 * t)) <= last:
                missing.append(label)
                continue
            try:
                rates.at[day, label] = par_rate(result["spline"], *benchmark(settlement, t, market))
            except ValueError as exc:
                errors[day] = f"{label} · {exc}"
        if missing:
            errors[day] = f"Outside issue maturities ({first:%Y-%m-%d} to {last:%Y-%m-%d}) · " + ", ".join(missing)
    return rates, errors
