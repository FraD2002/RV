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
from scipy.optimize import brentq, least_squares, linprog, minimize, minimize_scalar

from data import BASKET_PREFIXES as BASKETS


# Bond conventions
FREQUENCY = {"US Treasury": 2, "German federal": 1}


@lru_cache
def _calendar(market):
    """Regular Fedwire and TARGET payment holidays."""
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


def settlement_date(quote, market):
    """Regular-way secondary Treasury trades use T+1 on the Fedwire calendar."""
    quote = pd.Timestamp(quote)
    if market != "US Treasury" or not 1986 <= quote.year < 2200:
        return None
    day, calendar = np.datetime64(quote.date()), _calendar(market)
    if not np.is_busday(day, busdaycal=calendar):
        return None
    date = pd.Timestamp(np.busday_offset(day, 1, busdaycal=calendar))
    return date if date.year < 2200 else None


def _roll(anchor, months):
    """Shift directly from the contractual anchor, preserving month ends through February."""
    years, month = divmod(anchor.month - 1 + months, 12)
    year = anchor.year + years
    last = monthrange(year, month + 1)[1]
    return anchor.replace(year=year, month=month + 1, day=last if anchor.is_month_end else min(last, anchor.day))


def _payments(dates, market):
    return np.busday_offset(np.array(dates, dtype="datetime64[D]"), 0, roll="forward",
                            busdaycal=_calendar(market))


def _times(settlement, dates, market):
    """ACT/365 fixed to following business-day payments. Accrual dates stay unadjusted."""
    if settlement.year < (1971 if market == "US Treasury" else 1999) or dates[-1].year >= 2200:
        raise ValueError("Payment dates outside the supported calendar.")
    return (_payments(dates, market) - np.datetime64(settlement, "D")).astype(float) / 365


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

    def bpv(self, y):
        value = (self.price(y - .0001) - self.price(y + .0001)) / 2
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Nonpositive or nonfinite BPV. Check price and terms.")
        return value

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


def _convention(row, market):
    if market not in FREQUENCY:
        raise ValueError("Choose US Treasury or German federal bond conventions.")
    if pd.notna(row.get("frequency")) and row["frequency"] != FREQUENCY[market]:
        raise ValueError(f"Use {FREQUENCY[market]} payment(s) per year.")
    if pd.notna(row.get("issue_date")) and row["issue_date"] > row["quote_date"]:
        raise ValueError("Original issue date follows the quote date.")
    flags = ("inflation_linked", "floating_rate", "callable", "stripped", "amortising")
    if any(pd.notna(row.get(key)) and row[key] == 1 for key in flags):
        raise ValueError("Only nominal fixed-rate bullet issues are supported.")
    allowed = {
        "instrument_type": issue_types(market),
        "payment_adjustment": ("f", "following"),
        "day_count": ("actualactual", "actact", "actacticma", "actualactualicma", "actactisma")}
    for key, options in allowed.items():
        if pd.notna(row.get(key)) and re.sub("[^a-z]", "", str(row[key]).lower()) not in options:
            raise ValueError(f"Unsupported {key} {row[key]}.")


def _cashflows(row, market, min_years):
    """Regular bullet coupons, Actual/Actual ICMA. The original issue date only affects age."""
    _convention(row, market)
    settlement, maturity = row["settlement_date"], row["maturity_date"]
    coupon, frequency = row.get("coupon_pct"), FREQUENCY[market]
    if pd.isna(settlement) or pd.isna(maturity) or not row["quote_date"] <= settlement < maturity:
        raise ValueError("Use quote date ≤ settlement < maturity.")
    if maturity < _roll(settlement, round(12 * min_years)):
        raise ValueError("Below the minimum remaining maturity.")
    if pd.isna(coupon) or not np.isfinite(coupon) or coupon < 0 or pd.isna(row.get("frequency")):
        raise ValueError(f"Supply a nonnegative coupon and {frequency} payment(s) per year.")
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
    return Bond(_times(settlement, dates, market), flows, periods, frequency), payment * elapsed, dates


def _schedule(row, market, min_years):
    return _cashflows(row, market, min_years)[:2]


def _entry_price(row, interest):
    """Combine observed clean price and accrued interest exactly once, in units per 100."""
    clean, dirty = row.get("clean_price"), row.get("dirty_price")
    accrued = row.get("accrued")
    if pd.isna(accrued):
        accrued = interest
    if pd.isna(accrued) and pd.notna(clean) and pd.notna(dirty):
        accrued = dirty - clean
    precision = row.get("quote_precision")
    precision = .001 if pd.isna(precision) else precision
    maximum = np.inf
    if pd.notna(row.get("coupon_pct")) and pd.notna(row.get("frequency")):
        maximum = 0 if interest == 0 else row["coupon_pct"] / row["frequency"]
    if (not np.isfinite(precision) or precision <= 0 or
            pd.notna(accrued) and (not np.isfinite(accrued) or not 0 <= accrued <= maximum)):
        raise ValueError("Check accrued interest and positive quote precision per 100.")
    if pd.notna(clean):
        if not np.isfinite(clean) or clean <= 0:
            raise ValueError("Supply a finite positive clean price.")
        if pd.notna(accrued):
            if pd.notna(dirty) and not np.isclose(dirty, clean + accrued, rtol=1e-14, atol=precision):
                raise ValueError("Clean price plus accrued interest differs from dirty price.")
            if pd.isna(dirty):
                dirty = clean + accrued
    return accrued, dirty, precision


def _terms(row, market, min_years):
    bond, interest = _schedule(row, market, min_years)
    accrued, dirty, _ = _entry_price(row, interest)
    if pd.isna(dirty):
        raise ValueError("Supply a dirty or clean price per 100.")
    y = bond.yield_from_price(dirty)
    return dict(row, bond=bond, accrued=accrued, dirty_price=dirty, ytm=y, bpv=bond.bpv(y))


def supplied_valuation(row, market):
    """Complete an issue valuation from per-100 prices, decimal yields or a spread in bp."""
    result = dict(row)
    for key in ("dirty_price", "fitted_price", "bpv", "coupon_pct", "ytm", "fitted_ytm", "spread_bp"):
        value = result.get(key)
        if pd.isna(value):
            result[key] = np.nan
        elif (not np.isfinite(value) or key in ("dirty_price", "fitted_price", "bpv") and value <= 0
              or key == "coupon_pct" and value < 0):
            raise ValueError(f"Check the supplied {key}.")
    settlement = result.get("settlement_date")
    if pd.notna(settlement) and not result["quote_date"] <= settlement < result["maturity_date"]:
        raise ValueError("Use quote date ≤ settlement < maturity.")
    bond, interest = None, np.nan
    if all(pd.notna(result.get(k)) for k in ("settlement_date", "coupon_pct", "frequency")):
        bond, interest = _schedule(result, market, min_years=0)
        result["bond"] = bond
    else:
        _convention(result, market)
    accrued, dirty, precision = _entry_price(result, interest)
    if bond and not np.isclose(accrued, interest, atol=precision, rtol=0):
        raise ValueError("Accrued interest differs from the coupon schedule.")
    result.update(accrued=accrued, dirty_price=dirty)
    pairs = (("dirty_price", "ytm"), ("fitted_price", "fitted_ytm"))
    for price, y in pairs:
        if bond and pd.notna(result[price]):
            implied = bond.yield_from_price(result[price])
            if pd.notna(result[y]) and not np.isclose(bond.price(result[y]), result[price], atol=precision, rtol=0):
                raise ValueError(f"Supplied {y} and {price} disagree.")
            result[y] = implied
    y, fitted, spread = result["ytm"], result["fitted_ytm"], result["spread_bp"]
    if pd.notna(y) and pd.notna(fitted):
        implied = (y - fitted) * 1e4
        if pd.notna(spread) and not np.isclose(spread, implied, atol=.001, rtol=0):
            raise ValueError("Supplied spread and yields disagree.")
        result["spread_bp"] = implied
    elif pd.isna(spread):
        raise ValueError("Supply a spread in bp, both yields or both prices with complete bond terms.")
    elif pd.notna(y):
        result["fitted_ytm"] = y - spread / 1e4
    elif pd.notna(fitted):
        result["ytm"] = fitted + spread / 1e4
    if bond and pd.notna(result["ytm"]):
        for price, y in pairs:
            if pd.isna(result[price]):
                result[price] = bond.price(result[y])
                if not np.isfinite(result[price]) or result[price] <= 0:
                    raise ValueError(f"Invalid price implied by {y}.")
        bpv = bond.bpv(result["ytm"])
        if pd.notna(result["bpv"]) and not np.isclose(result["bpv"], bpv, rtol=1e-6, atol=1e-8):
            raise ValueError("Supplied BPV differs from the observed-yield BPV per 100.")
        result["bpv"] = bpv
    return result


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
METHODS = ("Cubic spline", "Exponential spline")
LOSSES = ("Squared price errors", "Absolute price errors", "Weighted squared price errors",
          "BPV-weighted squared price errors")
EFFECTS = ("amount_outstanding_bn", "issue_date", "repo_specialness_bp", "bid_ask_price",
           "net_flow_bn", "benchmark", "on_the_run", "first_off_the_run")


def effect_unit(name):
    return {"amount_outstanding_bn": "price per 100 per billion", "issue_date": "price per 100 per year",
            "net_flow_bn": "price per 100 per billion", "repo_specialness_bp": "bp per bp of specialness",
            "bid_ask_price": "price per 100 per unit of width"}.get(name, "bp")


def knot_grid(knots):
    grid = np.asarray(knots, dtype=float)
    if (grid.ndim != 1 or grid.size < 2 or not np.isfinite(grid).all()
            or grid[0] != 0 or np.any(np.diff(grid) <= 0)):
        raise ValueError("Enter strictly increasing knots in years beginning at zero.")
    return grid


@dataclass
class ExponentialSpline:
    """D(t) = x P((1-x)/scale) with x = exp(-alpha t), degree(P) = 6 and P(0) = 1."""
    alpha: float
    polynomial: np.polynomial.Polynomial
    horizon: float

    def __post_init__(self):
        if self.alpha <= 0 or self.horizon <= 0 or self.polynomial(0.) != 1.:
            raise ValueError("Check positive decay, maturity range and unit discount at zero.")
        # x > 0, so checking P at its endpoints and interior extrema suffices.
        roots = self.polynomial.deriv().roots()
        real = roots.real[np.isreal(roots)]
        values = self.polynomial(np.r_[0., 1., real[(real > 0) & (real < 1)]])
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("Nonpositive discount factor inside the fitted maturity range.")

    @property
    def scale(self):
        return -np.expm1(-self.alpha * self.horizon)

    @property
    def beta(self):
        """The seven exponential coefficients in ascending order of the decay multiples."""
        return self.polynomial(np.polynomial.Polynomial([1., -1.]) / self.scale).coef

    def __call__(self, times):
        t = np.asarray(times, float)
        if np.any((t < 0) | (t > self.horizon)):
            raise ValueError("Keep payments inside the fitted maturity range.")
        return np.exp(-self.alpha * t) * self.polynomial(-np.expm1(-self.alpha * t) / self.scale)


def discount(spline, times):
    """The cubic spline interpolates −log D. The exponential spline returns D directly."""
    with np.errstate(over="ignore"):
        factors = (spline(times) if isinstance(spline, ExponentialSpline)
                   else np.exp(-spline(times, extrapolate=False)))
    if not np.isfinite(factors).all() or np.any(factors <= 0):
        raise ValueError("Check discount factors and keep payments inside the knot range.")
    return factors


def _holding_period(row, market, settlement):
    start = row.get("settlement_date")
    if pd.isna(start) or pd.isna(settlement) or not start <= settlement < row["maturity_date"]:
        raise ValueError("Use entry settlement ≤ horizon settlement < maturity.")
    bond, interest, dates = _cashflows(row, market, min_years=0)
    # The entry schedule already excludes the seller's coupon. At exit the seller is entitled.
    earned = tuple(d for d in dates if d <= settlement)
    payments = tuple(pd.to_datetime(_payments(earned, market)))
    amounts = bond.flows[:len(earned)]
    pending = sum(v for v, date in zip(amounts, payments) if date > settlement)
    return bond, interest, dict(coupon_dates=earned, payment_dates=payments,
                                coupons=amounts.sum(), receivable=pending)


def coupon_flows(row, market, settlement):
    """Unsigned coupons per 100, including any earned but unpaid coupon once."""
    return _holding_period(row, market, pd.Timestamp(settlement))[2]


def roll(row, market, spline, settlement):
    """Age the bond on the entry curve, preserving its full observed-to-common yield gap."""
    settlement = pd.Timestamp(settlement)
    entry, interest, flows = _holding_period(row, market, settlement)
    if spline is None:
        raise ValueError("Supply the rolled dirty price without a fitted discount curve.")
    _, dirty, _ = _entry_price(row, interest)
    if pd.isna(dirty) or not np.isfinite(dirty) or dirty <= 0:
        raise ValueError("Supply an entry dirty price.")
    common = entry.flows @ discount(spline, entry.times)
    if pd.notna(row.get("common_price")):
        if not np.isclose(row["common_price"], common, rtol=1e-11, atol=1e-11):
            raise ValueError("Entry common price differs from the fitted curve.")
        common = row["common_price"]
    y = row.get("ytm")
    if pd.isna(y):
        y = entry.yield_from_price(dirty)
    if not np.isclose(entry.price(y), dirty, rtol=1e-11, atol=1e-11):
        raise ValueError("Entry yield differs from the observed dirty price.")
    gap = y - entry.yield_from_price(common)
    terms = dict(row, settlement_date=settlement, ex_coupon_date=pd.NaT)
    aged, _ = _schedule(terms, market, min_years=0)
    curve_ytm = aged.yield_from_price(aged.flows @ discount(spline, aged.times))
    price = aged.price(curve_ytm + gap)
    if not np.isfinite(price) or price <= 0:
        raise ValueError("Check the rolled yield and remaining cash flows.")
    if settlement == row["settlement_date"]:
        if not np.isclose(price, dirty, rtol=1e-11, atol=1e-11):
            raise ValueError("The unchanged settlement must reproduce the observed dirty price.")
        price = dirty
    return dict(flows, roll_price=price, curve_ytm=curve_ytm, gap_bp=gap * 1e4)


def zero_rate(spline, years, compounding="continuous"):
    """Decimal spot yield for maturity in years."""
    if compounding not in ("annual", "continuous") or np.any(np.asarray(years) <= 0):
        raise ValueError("Choose positive tenors and annual or continuous compounding.")
    rate = -np.log(discount(spline, years)) / years
    return np.expm1(rate) if compounding == "annual" else rate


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


def _effect_values(bonds, name):
    """Check the selected term across all eligible issues, before any BPV scaling."""
    if bonds.empty:
        raise ValueError("No eligible issues.")
    values = bonds.get(name, pd.Series(np.nan, index=bonds.index))
    if name == "issue_date":
        values = (bonds.quote_date - pd.to_datetime(values, errors="coerce")).dt.days / 365.25
    values = pd.to_numeric(values, errors="coerce").to_numpy(float, na_value=np.nan)
    valid = np.isfinite(values)
    if name in ("amount_outstanding_bn", "price_variance"):
        valid &= values > 0
    elif name in ("issue_date", "bid_ask_price"):
        valid &= values >= 0
    elif name.startswith("expected_ctd_"):
        valid &= (values >= 0) & (values <= 1)
    elif name.startswith(BASKETS) or name in ("benchmark", "on_the_run", "first_off_the_run"):
        valid &= np.isin(values, [0, 1])
        if name.startswith("current_ctd_"):
            basket = "deliverable_" + name.removeprefix("current_ctd_")
            member = bonds[basket].eq(1).fillna(False).to_numpy(bool) if basket in bonds else False
            valid &= (values == 0) | member
    elif name not in ("repo_specialness_bp", "net_flow_bn"):
        raise ValueError(f"Unknown issue effect {name}.")
    if not valid.all():
        bad = bonds.issue_id[~valid].astype(str)
        raise ValueError(f"{name} · Missing or invalid for {len(bad)} of {len(bonds)} eligible issues on "
                         f"{bonds.quote_date.iloc[0]:%Y-%m-%d} · " + ", ".join(bad))
    if name != "price_variance" and np.ptp(values) == 0:
        raise ValueError(f"Rank-deficient design. No cross-sectional variation in {name}.")
    return values


def effect_problem(bonds, name):
    try:
        _effect_values(bonds, name)
    except ValueError as exc:
        return str(exc)


def _regressors(bonds, effects):
    columns = []
    for name in effects:
        if name not in EFFECTS and not name.startswith(BASKETS):
            raise ValueError(f"Unknown issue effect {name}.")
        values = _effect_values(bonds, name)
        if name.startswith(BASKETS) or name in ("repo_specialness_bp", "benchmark", "on_the_run", "first_off_the_run"):
            values = values * bonds.bpv.to_numpy()
        columns.append(values)
    if not columns:
        return np.empty((len(bonds), 0))
    design = np.column_stack(columns)
    _identified(design, effects)
    return design


def _identified(jac, names):
    if not np.isfinite(jac).all():
        raise ValueError("Nonfinite price Jacobian. Review the selected terms.")
    lengths = np.linalg.norm(jac, axis=0)
    scaled = jac / np.where(lengths > 0, lengths, 1)
    singular = np.linalg.svd(scaled, compute_uv=False)
    rank = np.count_nonzero(singular > singular[0] * max(jac.shape) * np.finfo(float).eps)
    if rank < len(names):
        _, _, pivot = qr(scaled, mode="economic", pivoting=True)
        redundant = ", ".join(names[j] for j in pivot[rank:])
        raise ValueError(f"Rank-deficient price Jacobian. Review unsupported curve terms or redundant effects ({redundant}).")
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


def _cubic(bonds, knots, times, flows, offsets, prices, controls, weights, absolute):
    k = len(knots) - 1
    if times.max() > knots[-1]:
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

    start = np.r_[knots[1:] * bonds.ytm.median(), np.zeros(controls.shape[1])]
    if absolute:
        params = _absolute_fit(error, jac, start)
    else:
        result = least_squares(error, start, jac=jac, x_scale="jac")
        if not result.success:
            raise ValueError(f"Curve fit failed. {result.message}")
        params = result.x
    spline = CubicSpline(knots, np.r_[0, params[:k]], bc_type="natural", extrapolate=False)
    return spline, params, jac(params)


def _linear_fit(matrix, target, absolute):
    scale = np.linalg.norm(matrix, axis=0)
    scaled = matrix / np.where(scale > 0, scale, 1)
    if absolute:
        # Dual of min ||Ax-b||₁. The equality multipliers recover the primal coefficients.
        q, r = np.linalg.qr(scaled)
        result = linprog(-target, A_eq=q.T, b_eq=np.zeros(q.shape[1]), bounds=(-1., 1.),
                         options={"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9})
        if not result.success:
            raise ValueError(f"Absolute error fit failed. {result.message}")
        solution = np.linalg.solve(r, -result.eqlin.marginals)
    else:
        solution, _, rank, _ = np.linalg.lstsq(scaled, target, rcond=None)
        if rank < scaled.shape[1]:
            raise ValueError("Rank-deficient exponential spline design.")
    return solution / scale


def _exponential(times, flows, offsets, prices, controls, weights, absolute):
    """Profile log(alpha × horizon), solving the complete linear regression at each step."""
    horizon = times.max()

    def regression(log_decay):
        alpha = np.exp(log_decay) / horizon
        # The shifted, scaled polynomial basis spans the same six free exponential terms.
        x = np.exp(-alpha * times)
        z = -np.expm1(-alpha * times) / -np.expm1(-alpha * horizon)
        basis = np.polynomial.polynomial.polyvander(z, 6)
        pv = np.add.reduceat((flows * x)[:, None] * basis, offsets, axis=0)
        matrix = np.column_stack((pv[:, 1:], controls)) * weights[:, None]
        target = (prices - pv[:, 0]) * weights
        solution = _linear_fit(matrix, target, absolute)
        return matrix, target, solution

    def profile(log_decay):
        try:
            matrix, target, solution = regression(log_decay)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return np.inf
        residual = matrix @ solution - target
        return np.abs(residual).sum() if absolute else residual @ residual

    # Cover the transition from an almost polynomial fit to numerical saturation.
    eps = np.finfo(float).eps
    grid = np.linspace(np.log(eps) / 4, np.log(-np.log(eps)), 65)
    losses = np.array([profile(t) for t in grid])
    minima = []
    for i in range(1, len(grid) - 1):
        if losses[i - 1] >= losses[i] < losses[i + 1]:
            optimum = minimize_scalar(profile, bounds=(grid[i-1], grid[i+1]), method="bounded",
                                      options={"xatol": 1e-12})
            if optimum.success and np.isfinite(optimum.fun):
                minima.append((optimum.fun, optimum.x))
    if not minima or min(minima)[0] > min(losses[0], losses[-1]):
        raise ValueError("No identified interior minimum for the exponential spline decay.")
    _, best = min(minima)
    matrix, _, solution = regression(best)
    alpha = np.exp(best) / horizon
    poly = np.polynomial.Polynomial(np.r_[1., solution[:6]])
    spline = ExponentialSpline(alpha, poly, horizon)
    # Include the derivative with respect to log decay in the joint price Jacobian.
    u = alpha * times
    x = np.exp(-u)
    z = -np.expm1(-u) / spline.scale
    dz = (u * x - z * alpha * horizon * np.exp(-alpha * horizon)) / spline.scale
    derivative = np.add.reduceat(flows * x * (poly.deriv()(z) * dz - u * poly(z)), offsets)
    return spline, np.r_[alpha, solution], np.column_stack((derivative * weights, matrix))


def fit(bonds, knots=KNOTS, effects=(), loss=LOSSES[0], method=METHODS[0]):
    """Jointly estimate one discount curve and the selected issue effects on dirty prices."""
    if method == METHODS[0]:
        knots = knot_grid(knots)
        names = [f"{t:g}Y" for t in knots[1:]]
    elif method == METHODS[1]:
        names = ["Decay"] + [f"Exponential term {i}" for i in range(2, 8)]
    else:
        raise ValueError("Choose a supported book curve.")
    k = len(names)
    names.extend(effects)
    if len(bonds) <= len(names):
        raise ValueError(f"{len(bonds)} bonds available for {len(names)} parameters. "
                         "Reduce the number of parameters or include more eligible bonds.")
    if (bonds.issue_id.duplicated().any() or any(bonds[field].nunique(dropna=False) != 1
            for field in ("quote_date", "settlement_date", "market", "issuer", "currency") if field in bonds)):
        raise ValueError("Use one quote per issue from one market and issuer on a common quote and settlement date.")
    if loss not in LOSSES:
        raise ValueError("Choose a supported price loss.")
    if (not np.isfinite(bonds[["dirty_price", "bpv", "ytm"]]).all().all()
            or (bonds[["dirty_price", "bpv"]] <= 0).any().any()):
        raise ValueError("Each bond needs a finite yield, positive dirty price and positive BPV.")
    controls = _regressors(bonds, effects)
    prices = bonds.dirty_price.to_numpy(float)
    variance = np.ones(len(bonds))
    if loss == LOSSES[2]:
        variance = _effect_values(bonds, "price_variance")
    elif loss == LOSSES[3]:
        variance = bonds.bpv.to_numpy() ** 2
    # A common variance scale must not change solver stopping tolerances.
    weights = np.sqrt(variance.min()) / np.sqrt(variance)
    times = np.concatenate([b.times for b in bonds.bond])
    flows = np.concatenate([b.flows for b in bonds.bond])
    offsets = np.cumsum([0] + [len(b.flows) for b in bonds.bond])[:-1]
    if not np.isfinite(times).all() or times.min() <= 0 or not np.isfinite(flows).all():
        raise ValueError("Check future cash flows and payment dates.")
    args = times, flows, offsets, prices, controls, weights, loss == LOSSES[1]
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        spline, params, jac = _cubic(bonds, knots, *args) if method == METHODS[0] else _exponential(*args)
    rank, condition = _identified(jac, names)
    warnings = []
    if condition > 1 / np.sqrt(np.finfo(float).eps):
        warnings.append(f"Weak identification. Scaled Jacobian condition number {condition:.3g}.")
    independent = np.ones(len(bonds), dtype=bool)
    for name, column in zip(effects, controls.T):
        if np.count_nonzero(column) == 1:
            i = np.flatnonzero(column)[0]
            independent[i] = False
            warnings.append(f"{name} · Only {bonds.issue_id.iloc[i]} supports this effect. "
                            "Its residual is mechanically fitted.")
    common = np.add.reduceat(flows * discount(spline, times), offsets)
    contributions = pd.DataFrame(controls * params[k:], index=bonds.index, columns=effects)
    premium = contributions.sum(axis=1).to_numpy()
    fitted = common + premium
    residual = prices - fitted
    objective = np.abs(residual).sum() if loss == LOSSES[1] else np.sum(residual**2 / variance)
    if not np.isfinite(objective) or np.any(fitted <= 0):
        raise ValueError("The fitted prices or loss are invalid. Review the issue terms and curve specification.")
    yields = np.array([b.yield_from_price(price) for b, price in zip(bonds.bond, fitted)])
    if not np.isfinite(yields).all():
        raise ValueError("Check the fitted issue yields.")
    status = np.where(np.isclose(prices, fitted, rtol=1e-12, atol=1e-12), "At fitted value",
                      np.where(residual > 0, "Rich", "Cheap"))
    detail = bonds.assign(common_price=common, premium=premium, fitted_price=fitted, residual=residual,
                          residual_bp=residual / bonds.bpv, fitted_ytm=yields, spread_bp=(bonds.ytm - yields) * 1e4,
                          status=status, independent=independent)
    return dict(bonds=detail, coefficients=pd.Series(params[k:], index=effects), spline=spline,
                contributions=contributions, method=method, objective=objective, condition=condition,
                rank=rank, warnings=warnings, params=params)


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


def fit_history(sections, market, min_years, knots, effects, loss, method=METHODS[0], progress=None):
    """Fit each quote date independently, with the same specification even after a failure."""
    results = {}
    for i, (day, rows) in enumerate(sections.items(), 1):
        result = cross_section(rows, market, min_years)
        if "error" not in result:
            try:
                result.update(fit(result["bonds"], knots, effects, loss, method))
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                result["error"] = str(exc)
        results[day] = result
        if progress:
            progress(i / len(sections))
    return results


def par_history(results, years, market, kind="Par"):
    """Revalue par or zero yields inside the observed maturity range without recalibrating."""
    if kind not in ("Par", "Annual zero", "Continuous zero"):
        raise ValueError("Choose par yields or annual or continuous zero yields.")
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
                rates.at[day, label] = (par_rate(result["spline"], *benchmark(settlement, t, market))
                                        if kind == "Par" else zero_rate(result["spline"], t, kind.split()[0].lower()))
            except ValueError as exc:
                errors[day] = f"{label} · {exc}"
        if missing:
            errors[day] = f"Outside issue maturities ({first:%Y-%m-%d} to {last:%Y-%m-%d}) · " + ", ".join(missing)
    return rates, errors
