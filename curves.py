"""Government bond cash flows and joint estimation of a common discount curve."""

from calendar import monthrange
from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np
import pandas as pd
from pandas.tseries import holiday
from scipy.interpolate import CubicSpline, PchipInterpolator, PPoly
from scipy.linalg import qr
from scipy.optimize import brentq, least_squares, linprog, minimize, minimize_scalar

from data import BASKET_PREFIXES as BASKETS, _MARKETS, bill_mask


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
    if re.search(r"\b(tips|frns?|bills?|composite|strips?|floating|inflation|callable|amorti[sz]ing)\b", label, re.I):
        return False
    return all(re.sub("[^a-z]", "", label.lower()) not in issue_types(m) for m in FREQUENCY)


def _convention(row, market):
    if market not in FREQUENCY:
        raise ValueError("Choose US Treasury or German federal bond conventions.")
    if pd.notna(row.get("frequency")) and row["frequency"] != FREQUENCY[market]:
        raise ValueError(f"Use {FREQUENCY[market]} payment(s) per year.")
    if pd.notna(row.get("issue_date")) and row["issue_date"] > row["quote_date"]:
        if not (market == "US Treasury" and pd.notna(row.get("auction_date"))
                and row["auction_date"] <= row["quote_date"] and pd.notna(row.get("settlement_date"))
                and row["issue_date"] <= row["settlement_date"]):
            raise ValueError("Original issue date follows the quote date without valid when-issued terms.")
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


def _aligned(bonds, when_issued):
    if when_issued and "issue_date" in bonds:
        bonds = bonds.loc[~bonds.issue_date.gt(bonds.quote_date)]
    return "settlement_date" not in bonds or bonds.settlement_date.nunique() <= 1


def prepare(rows, market, min_years=1., *, when_issued=False):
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
    if not _aligned(bonds, when_issued):
        raise ValueError("Align all eligible issues to one settlement date before fitting.")
    return bonds, exclusions


# Calibration
KNOTS = (0, .5, 1, 1.5, 2, 5, 7, 10, 12, 15, 20, 30, 35)
BOOK = ("Cubic spline", "Exponential spline")
TREASURY = ("Hermite", "Monotone convex")
METHODS = (*BOOK, *TREASURY, "Svensson")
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
    """Only a discount curve can value cash flows. Hermite interpolates benchmark yields."""
    if isinstance(spline, Hermite):
        raise ValueError("A CMT yield estimate does not supply discounts or bond prices.")
    with np.errstate(over="ignore"):
        factors = np.exp(-spline(times, extrapolate=False)) if isinstance(spline, CubicSpline) else spline(times)
    if not np.isfinite(factors).all() or np.any(factors <= 0):
        raise ValueError("Check discount factors and keep payments inside the knot range.")
    return factors


def payment_times(bond, spline):
    return bond.periods / bond.frequency if spline is not None and isinstance(spline, MonotoneConvex) else bond.times


def payment_arrays(bonds, spline=None):
    times = np.concatenate([payment_times(b, spline) for b in bonds.bond])
    flows = np.concatenate([b.flows for b in bonds.bond])
    offsets = np.cumsum([0] + [len(b.flows) for b in bonds.bond])[:-1]
    return times, flows, offsets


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
    common = entry.flows @ discount(spline, payment_times(entry, spline))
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
    curve_ytm = aged.yield_from_price(aged.flows @ discount(spline, payment_times(aged, spline)))
    price = aged.price(curve_ytm + gap)
    if not np.isfinite(price) or price <= 0:
        raise ValueError("Check the rolled yield and remaining cash flows.")
    if settlement == row["settlement_date"]:
        if not np.isclose(price, dirty, rtol=1e-11, atol=1e-11):
            raise ValueError("The unchanged settlement must reproduce the observed dirty price.")
        price = dirty
    return dict(flows, roll_price=price, curve_ytm=curve_ytm, gap_bp=gap * 1e4)


# Dated US Treasury benchmark inputs
def _treasury_sectors(day):
    """Auction tenors in force and historical sectors requiring supplied composites."""
    date = day.date().isoformat()
    weeks = [13, 26]
    for w, launch in ((4, "2001-07-31"), (8, "2018-10-16"), (17, "2022-10-19"), (6, "2025-02-18")):
        if date >= launch:
            weeks.append(w)
    if date <= "2001-08-24" or date >= "2008-06-03":
        weeks.append(52)
    years, composites = [2, 5, 10], []
    if date < "1998-06-01" or "2003-05-06" <= date < "2007-12-03" or date >= "2008-11-10":
        years.append(3)
    elif "2007-12-03" <= date < "2008-11-10":
        composites.append(3)
    if date < "1993-05-01" or date >= "2009-02-26":
        years.append(7)
    if date < "1987-01-01" or date >= "2020-05-20":
        years.append(20)
    elif date >= "1993-10-01":
        composites.append(20)
    if date < "2002-02-18" or date >= "2006-02-09":
        years.append(30)
    return weeks, years, composites


def _bill_quote(row):
    """Actual days to payment. Treasury auction rules, Appendix B, section D."""
    start = row["settlement_date"]
    payment = _payments([row["maturity_date"]], "US Treasury")[0]
    days = int((payment - np.datetime64(start, "D")) / np.timedelta64(1, "D"))
    year = (start + pd.DateOffset(years=1) - start).days
    t = days / year
    if not 0 < days <= year + 2:
        raise ValueError("Check bill payment and settlement dates.")
    bank, bey = row.get("bill_discount"), row.get("bill_bey")
    price = row.get("dirty_price")
    if pd.isna(price):
        price = row.get("clean_price")
    # Coupon-equivalent yield y satisfies 1/D = 1 + t*y + max(t/2 - 1/4, 0)*y².
    a = max(t / 2 - .25, 0.)
    if pd.notna(bank):
        factor = 1 - bank * days / 360
    elif pd.notna(price):
        factor = price / 100
    elif pd.notna(bey) and 1 + t * bey + a * bey**2 > 0:
        factor = 1 / (1 + t * bey + a * bey**2)
    else:
        raise ValueError("Supply the bill price, bank-discount rate or bond-equivalent yield.")
    if not np.isfinite(factor) or factor <= 0 or pd.notna(price) and abs(price - 100 * factor) > .001:
        raise ValueError("Check bill price and bank-discount convention.")
    excess = 1 / factor - 1
    y = 2 * excess / (t + np.sqrt(t*t + 4*a*excess))
    if pd.notna(bey) and abs(y - bey) > .000011:
        raise ValueError("Bill discount and bond-equivalent rates disagree.")
    return t, y, 100 * factor


def treasury_anchors(bonds, bills, method):
    """Select one dated quote per sector, independently of the requested outputs."""
    inputs = [table for table in (bonds, bills) if table is not None and not table.empty]
    dates = {d for table in inputs for d in table.quote_date.unique()}
    if len(dates) != 1:
        raise ValueError("Supply Treasury quotes for one date.")
    day = pd.Timestamp(dates.pop())
    weeks, years, composites = _treasury_sectors(day)
    # A when-issued quote can settle on the new issue date after regular-way settlement.
    settlement = None
    for table in inputs:
        issued = table.get("issue_date", pd.Series(pd.NaT, index=table.index))
        regular = table.loc[~issued.gt(day), "settlement_date"].dropna()
        if not regular.empty:
            settlement = regular.iloc[0]
            break
    targets = {}
    warnings, selected = [], {}
    for table in inputs:
        for row in table.to_dict("records"):
            issue, maturity = row["issue_id"], row["maturity_date"]
            start, issued = row["settlement_date"], row.get("issue_date")
            auction = row.get("auction_date")
            if pd.notna(auction) and auction > day:
                continue
            wi = pd.notna(issued) and issued > day
            if (pd.isna(maturity) or pd.isna(start) or not day <= start < maturity
                    or (not wi and start != settlement) or (wi and (pd.isna(auction) or issued > start))):
                warnings.append(f"{issue} · Check auction, maturity and settlement dates.")
                continue
            tenor = row.get("original_tenor")
            composite = row.get("instrument_type") == "Composite"
            flagged = row.get("benchmark") == 1 or row.get("on_the_run") == 1
            prior = row.get("first_off_the_run") == 1
            if composite:
                if tenor not in composites or method != "Hermite" or pd.isna(row.get("bill_bey")):
                    continue
                sector, distance = f"{tenor:g}Y", 0
                t, y, price = (maturity - start).days / 365, row["bill_bey"], np.nan
            elif table is bills:
                try:
                    t, y, price = _bill_quote(row)
                except ValueError as exc:
                    warnings.append(f"{issue} · {exc}")
                    continue
                term = tenor * 52 if pd.notna(tenor) else (maturity - start).days / 7
                w = min((4, 6, 8, 13, 17, 26, 52), key=lambda k: abs(k - term))
                if w not in weeks or abs(w - term) > 1:
                    continue
                sector, distance = f"{w}W", abs((maturity - start).days - w * 7)
            else:
                bond = row["bond"]
                t, y, price = bond.periods[-1] / bond.frequency, row["ytm"], row["dirty_price"]
                k = tenor if pd.notna(tenor) else min(years, key=lambda n: abs(n - t))
                if k not in years:
                    continue
                if (start, k) not in targets:
                    target = _roll(start, int(12 * k))
                    targets[start, k] = _roll(target, -3), target, _roll(target, 3)
                lower, target, upper = targets[start, k]
                if not lower <= maturity <= upper and not (pd.notna(tenor) and (flagged or prior)):
                    continue
                sector, distance = f"{k:g}Y", abs((maturity - target).days)
            if composite or flagged:
                rank, source = 0, "Supplied composite" if composite else "Dated benchmark"
            elif (pd.notna(auction) and pd.notna(tenor)) or prior:
                rank, source = 1, "First off the run" if prior else "Latest quoted auction"
            elif pd.notna(tenor):
                rank, source = 2, "Quoted issue of same tenor"
            else:
                rank, source = 3, "Nearest maturity"
            date = auction if pd.notna(auction) else row.get("issue_date")
            recency = -date.toordinal() if rank < 3 and pd.notna(date) else 0
            key = rank, recency, distance, issue
            if sector not in selected or key < selected[sector][0]:
                selected[sector] = key, dict(sector=sector, issue_id=issue, maturity_date=maturity, time=t,
                                             yield_decimal=y, price=price, source=source, substitution=rank != 0,
                                             settlement_date=start, when_issued=wi)
    if len(selected) < 2:
        raise ValueError("Supply at least two distinct dated Treasury benchmark maturities with quotes.")
    anchors = pd.DataFrame([row for _, row in selected.values()]).sort_values("time").reset_index(drop=True)
    if not anchors.time.is_unique or not anchors.issue_id.is_unique or not anchors.maturity_date.is_unique:
        raise ValueError("Use distinct Treasury anchor IDs and maturities.")
    missing = [k for k in [*(f"{w}W" for w in weeks), *(f"{y}Y" for y in years),
                            *(f"{y}Y composite" for y in composites)] if k.split()[0] not in selected]
    if anchors.substitution.any() or missing:
        warnings.insert(0, "Approximate anchors · RV uses quoted substitutes and a three-month coupon-sector window.")
    if missing:
        warnings.append("Unavailable inputs · " + ", ".join(missing))
    if anchors.when_issued.any():
        warnings.append("When-issued anchors use remaining times from their own settlement dates.")
    if method == "Monotone convex" and anchors.time.iloc[0] > 1:
        warnings.append("No bill quotes · The first forward interval from D(0) = 1 is model-dependent.")
    return anchors, warnings


class Hermite:
    """Shape-preserving interpolation of Treasury coupon-equivalent yields only."""
    def __init__(self, times, yields):
        self.x = np.asarray(times, float)
        self.start, self.horizon = self.x[0], self.x[-1]
        self._yield = PchipInterpolator(self.x, yields, extrapolate=False)

    def __call__(self, times):
        y = self._yield(times)
        if not np.isfinite(y).all():
            raise ValueError("Keep CMT estimates within the quoted maturities.")
        return y


class MonotoneConvex:
    """Hagan–West forward interpolation, equations 38–56, without a positivity floor."""
    def __init__(self, times, log_discounts):
        self.x = x = np.r_[0., times]
        self.start, self.horizon = x[1], x[-1]
        dt = np.diff(x)
        if len(dt) < 2 or (dt <= 0).any():
            raise ValueError("Use increasing, positive Treasury anchor times.")
        avg = np.diff(np.r_[0., log_discounts]) / dt
        f = np.empty_like(x)
        f[1:-1] = (dt[1:] * avg[:-1] + dt[:-1] * avg[1:]) / (dt[1:] + dt[:-1])
        f[0], f[-1] = 1.5 * avg[0] - .5 * f[1], 1.5 * avg[-1] - .5 * f[-2]

        # Each quadratic correction to the discrete forward has zero integral.
        knots, coeff = [0.], []
        for i, (h, rate) in enumerate(zip(dt, avg)):
            a, b = f[i] - rate, f[i+1] - rate
            if a * b > 0:
                eta, mid = b / (a + b), -a * b / (a + b)
            elif abs(b) > 2 * abs(a):
                eta, mid = (b + 2 * a) / (b - a), a
            elif abs(a) > 2 * abs(b):
                eta, mid = 3 * b / (b - a), b
            else:
                eta = 0.
            split = x[i] + eta * h
            if 0 < eta < 1 and x[i] < split < x[i+1]:
                left, right = split - x[i], x[i+1] - split
                coeff.append(((a - mid) / left**2, -2 * (a - mid) / left, f[i]))
                coeff.append(((b - mid) / right**2, 0., rate + mid))
                knots.append(split)
            else:
                # The single quadratic also covers a flat or degenerate interval.
                coeff.append((3 * (a + b) / h**2, -(4 * a + 2 * b) / h, f[i]))
            knots.append(x[i+1])
        self.forward = PPoly(np.array(coeff).T, knots, extrapolate=False)
        self._integral = self.forward.antiderivative()

    def __call__(self, times):
        factors = np.exp(-self._integral(times))
        if not np.isfinite(factors).all() or (factors <= 0).any():
            raise ValueError("Check discounts and keep payments within Treasury anchor coverage.")
        return factors


def _bootstrap(anchors, bonds):
    """Bills pin discount nodes. Solve coupled coupon prices to reprice every anchor."""
    bills = anchors.sector.str.endswith("W")
    n = bills.sum()
    if not bills.iloc[:n].all():
        raise ValueError("Check auction tenors. Bill anchors must mature before coupon anchors.")
    times, prices = anchors.time.to_numpy(), anchors.price.to_numpy()
    fixed = -np.log(prices[:n] / 100)
    if n == len(times):
        return MonotoneConvex(times, fixed)
    notes = bonds.set_index("issue_id").loc[anchors.issue_id.iloc[n:]]
    initial = 2 * times[n:] * np.log1p(anchors.yield_decimal.to_numpy()[n:] / 2)
    payments, flows, offsets = payment_arrays(notes, MonotoneConvex(times, np.r_[fixed, initial]))

    def residual(values):
        curve = MonotoneConvex(times, np.r_[fixed, values])
        return np.add.reduceat(flows * curve(payments), offsets) - prices[n:]

    result = least_squares(residual, initial, method="lm", x_scale="jac", xtol=1e-12)
    if not result.success or np.linalg.matrix_rank(result.jac) < len(initial):
        raise ValueError("The Treasury bootstrap is unstable. Check available dates, terms and prices.")
    curve = MonotoneConvex(times, np.r_[fixed, result.x])
    errors = np.r_[100 * curve(times[:n]) - prices[:n], residual(result.x)]
    if not np.isfinite(errors).all() or np.max(np.abs(errors)) > 1e-7:
        raise ValueError("The bootstrap could not reprice every Treasury anchor.")
    return curve


def treasury_fit(bonds, bills, method):
    """Estimate a dated curve using only the supplied nominal Treasury observations."""
    anchors, warnings = treasury_anchors(bonds, bills, method)
    if method == "Hermite":
        spline = Hermite(anchors.time, anchors.yield_decimal)
    elif method == "Monotone convex":
        spline = _bootstrap(anchors, bonds)
    else:
        raise ValueError("Choose Hermite or monotone convex.")
    return dict(spline=spline, anchors=anchors, warnings=warnings,
                approximate=any(w.startswith("Approximate anchors") for w in warnings))


def zero_rate(spline, years, compounding="continuous"):
    """Decimal spot yield for maturity in years."""
    if isinstance(spline, MonotoneConvex) and np.any(np.asarray(years) < spline.start):
        raise ValueError("Zero yields below the first Treasury anchor are unsupported.")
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


def fit(bonds, knots=KNOTS, effects=(), loss=LOSSES[0], method=METHODS[0], *, market=None, bills=None):
    """Fit one date. Only the book splines have a price-loss choice and joint issue effects."""
    if bonds.empty:
        raise ValueError("No eligible coupon bonds.")
    if (bonds.issue_id.duplicated().any() or not _aligned(bonds, method in TREASURY)
            or any(bonds[field].nunique(dropna=False) != 1
                   for field in ("quote_date", "market", "issuer", "currency") if field in bonds)):
        raise ValueError("Use one quote per issue from one market and issuer on a common quote and settlement date.")
    if method not in BOOK:
        market = market or (bonds.market.iloc[0] if "market" in bonds else "US Treasury")
        return _institutional(bonds, bills, market, method)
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
    times, flows, offsets = payment_arrays(bonds)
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
    detail = _valuations(bonds, common, premium, independent)
    residual = detail.residual.to_numpy()
    objective = np.abs(residual).sum() if loss == LOSSES[1] else np.sum(residual**2 / variance)
    if not np.isfinite(objective):
        raise ValueError("The price loss is invalid.")
    return dict(bonds=detail, coefficients=pd.Series(params[k:], index=effects), spline=spline,
                contributions=contributions, method=method, objective=objective, condition=condition,
                rank=rank, warnings=warnings, params=params)


def _valuations(bonds, common, premium, independent):
    prices = bonds.dirty_price.to_numpy()
    fitted = common + premium
    if not np.isfinite(fitted).all() or np.any(fitted <= 0):
        raise ValueError("The fitted prices are invalid. Review the issue terms and curve specification.")
    residual = prices - fitted
    yields = np.array([b.yield_from_price(price) for b, price in zip(bonds.bond, fitted)])
    if not np.isfinite(yields).all():
        raise ValueError("Check the fitted issue yields.")
    status = np.where(np.isclose(prices, fitted, rtol=1e-12, atol=1e-12), "At fitted value",
                      np.where(residual > 0, "Rich", "Cheap"))
    return bonds.assign(common_price=common, premium=premium, fitted_price=fitted, residual=residual,
                          residual_bp=residual / bonds.bpv, fitted_ytm=yields, spread_bp=(bonds.ytm - yields) * 1e4,
                          status=status, independent=independent)


def _institutional(bonds, bills, market, method):
    if method == "Svensson":
        result = svensson_fit(bonds, market)
        independent = True
    elif method in TREASURY and market == "US Treasury":
        if "issuer" in bonds and not bonds.issuer.str.lower().isin(_MARKETS[market][1]).all():
            raise ValueError("Treasury benchmark methods require nominal US Treasury issues.")
        result = treasury_fit(bonds, bills if bills is not None else pd.DataFrame(), method)
        if method == "Hermite":
            return dict(result, method=method, bonds=bonds)
        # A coupon outside the last supported discount node cannot be valued.
        covered = bonds.bond.map(lambda b: b.periods[-1] / b.frequency <= result["spline"].horizon)
        result["unpriced"] = bonds.loc[~covered, "issue_id"].tolist()
        bonds = bonds.loc[covered]
        if bonds.empty:
            raise ValueError("No coupon bonds fall within the supported Treasury discount range.")
        independent = ~bonds.issue_id.isin(result["anchors"].issue_id)
    else:
        raise ValueError("Choose a supported method for this market.")
    spline = result["spline"]
    times, flows, offsets = payment_arrays(bonds, spline)
    prices = np.add.reduceat(flows * discount(spline, times), offsets)
    detail = _valuations(bonds, prices, 0., independent)
    return dict(result, method=method, bonds=detail, coefficients=pd.Series(dtype=float))


def _gsw_loadings(t, tau):
    x = t / tau
    e = np.exp(-x)
    level = np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x != 0)
    return level, level - e, x * e


def gsw_zero(years, beta, tau):
    """Continuous zero yield in decimals, with time in years and decimal betas."""
    t = np.asarray(years, dtype=float)
    a, b, c, d = np.asarray(beta, dtype=float)
    r, s = np.asarray(tau, dtype=float)
    if np.any(t < 0) or np.any(r <= 0) or np.any(s <= 0) or not all(np.isfinite(v).all() for v in (t, beta, tau)):
        raise ValueError("Check GSW parameters and positive decay times.")
    level, first, _ = _gsw_loadings(t, r)
    return a + b * level + c * first + d * _gsw_loadings(t, s)[1]


@dataclass
class Svensson:
    beta: np.ndarray
    tau: np.ndarray

    def __call__(self, times):
        return np.exp(-np.asarray(times) * gsw_zero(times, self.beta, self.tau))


def _svensson_sample(bonds, market):
    """Use dated flags first. Infer the two newest original issues only with complete issuance data."""
    if market != "US Treasury":
        return bonds, [], []
    eligible = bonds.maturity_date.ge(_roll(bonds.settlement_date.iloc[0], 3)) & bonds.coupon_pct.gt(0)
    excluded = [f"{i} · Below three months or no coupon" for i in bonds.issue_id[~eligible]]
    rows = bonds.loc[eligible]
    flags = rows.reindex(columns=["on_the_run", "first_off_the_run"])
    if ({"issue_date", "original_tenor"} <= set(rows) and rows.issue_date.le(rows.quote_date).all()
            and rows.original_tenor.gt(0).all()):
        by_tenor = rows.groupby("original_tenor").issue_date
        rank = by_tenor.rank(ascending=False)
        implied = pd.DataFrame(dict(on_the_run=rank.eq(1), first_off_the_run=rank.eq(2)))
        conflict = ((flags.notna() & flags.ne(implied)).any(axis=1)
                    | rows.duplicated(["original_tenor", "issue_date"], keep=False))
        complete = by_tenor.transform("size").ge(2) & ~conflict.groupby(rows.original_tenor).transform("any")
        flags = flags.fillna(implied.where(complete).astype(float))
    recent = flags.eq(1).any(axis=1)
    known = flags.notna().all(axis=1) | recent
    warnings = []
    if not known.all():
        warnings.append(f"Issue status unavailable · fit uses eligible bonds · {known.sum()}/{len(rows)} classified")
    excluded += [f"{i} · On-the-run or first off-the-run" for i in rows.issue_id[recent]]
    return rows.loc[~recent], excluded, warnings


def svensson_fit(bonds, market):
    """Fit six parameters to dirty price residuals divided by observed modified duration."""
    sample, excluded, warnings = _svensson_sample(bonds, market)
    if len(sample) <= 6 or sample.maturity_date.nunique() < 6:
        raise ValueError("Svensson needs more than six eligible prices and at least six distinct maturities.")
    prices, bpv, y = sample[["dirty_price", "bpv", "ytm"]].to_numpy(float).T
    if not np.isfinite([prices, bpv, y]).all() or (prices <= 0).any() or (bpv <= 0).any():
        raise ValueError("Check dirty prices, yields and positive BPVs for Svensson estimation.")
    duration = 1e4 * bpv / prices
    # Many issues share payment dates. Evaluate each discount factor only once.
    dates, amounts, offsets = payment_arrays(sample)
    ends = np.r_[offsets, len(dates)]
    terms = dates[ends[1:] - 1]
    times, index = np.unique(dates, return_inverse=True)
    flows = np.zeros((len(sample), len(times)))
    np.add.at(flows, (np.repeat(np.arange(len(sample)), np.diff(ends)), index), amounts)

    def evaluate(p, jac=False):
        a, b, c, d = p[:4]
        r, s = np.exp(p[4:])
        level, first, u = _gsw_loadings(times, r)
        _, second, v = _gsw_loadings(times, s)
        factors = np.exp(-times * (a + b * level + c * first + d * second))
        if not jac:
            return (flows @ factors - prices) / duration
        # Derivatives of L and C with respect to log(tau) are C and C - x exp(-x).
        gradient = np.column_stack((np.ones_like(times), level, first, second,
                                    b * first + c * (first - u), d * (second - v)))
        return flows @ ((-times * factors)[:, None] * gradient) / duration[:, None]

    best = None
    for tau in ((1, 4), (4, 1), (3, 12), (.4, 2), (.25, 10), (5, 18)):
        level, first, _ = _gsw_loadings(terms, tau[0])
        basis = np.column_stack((np.ones_like(terms), level, first, _gsw_loadings(terms, tau[1])[1]))
        start = np.r_[np.linalg.lstsq(basis, y, rcond=None)[0], np.log(tau)]
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                fit = least_squares(evaluate, start, jac=lambda p: evaluate(p, True),
                                    x_scale="jac", method="lm", max_nfev=160)
                if not fit.success or best is not None and fit.cost >= best["objective"] / 2:
                    continue
                spline = Svensson(fit.x[:4], np.exp(fit.x[4:]))
                factors = spline(np.r_[0., times])
                if factors[0] != 1 or not np.isfinite(factors).all() or (factors <= 0).any():
                    continue
                # Express sensitivity to a 1% yield factor and a unit change in log decay on a common scale.
                jac = fit.jac * np.array([.01, .01, .01, .01, 1., 1.])
                condition = np.linalg.cond(jac)
                if not np.isfinite(condition) or condition > 1 / np.sqrt(np.finfo(float).eps):
                    continue
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            continue
        best = dict(spline=spline, params=np.r_[spline.beta, spline.tau], warnings=warnings,
                    basis="Incomplete issue status" if warnings else market,
                    calibration=sample, calibration_excluded=excluded, rank=6, condition=condition,
                    objective=2 * fit.cost)
    if best is None:
        raise ValueError("No identified Svensson fit. Check maturity coverage and separation of the decay terms.")
    if best["condition"] > np.finfo(float).eps ** (-1 / 4):
        warnings.append(f"Weakly identified Svensson parameters · Scaled Jacobian condition {best['condition']:.3g}.")
    return best


def cross_section(rows, market, min_years, *, when_issued=False):
    """Keep observable yields available when calibration fails or has not been run."""
    if isinstance(rows, str):
        return dict(error=rows)
    try:
        bills = bill_mask(rows)
        bonds, excluded = prepare(rows.loc[~bills], market, min_years, when_issued=when_issued)
    except ValueError as exc:
        return dict(error=str(exc))
    result = dict(bonds=bonds, bills=rows.loc[bills], excluded=excluded)
    if bonds.empty:
        result["error"] = "No eligible issues. Review terms and maturity coverage."
    return result


def fit_history(sections, market, min_years=1., knots=KNOTS, effects=(), loss=LOSSES[0],
                method=METHODS[0], progress=None):
    """Fit each quote date independently, with the same specification even after a failure."""
    results = {}
    for i, (day, rows) in enumerate(sections.items(), 1):
        result = cross_section(rows, market, min_years if method in BOOK else 0, when_issued=method in TREASURY)
        if "error" not in result:
            try:
                result.update(fit(result["bonds"], knots, effects, loss, method, market=market, bills=result["bills"]))
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                result["error"] = str(exc)
        results[day] = result
        if progress:
            progress(i / len(sections))
    return results


def par_history(results, years, market, kind="Par", *, coupon_equivalent=False):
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
        model = result["spline"]
        bonds = result.get("calibration", result["bonds"])
        settlement = bonds.settlement_date.iloc[0]
        first, last = bonds.maturity_date.min(), bonds.maturity_date.max()
        missing = []
        for t, label in zip(years, rates):
            if isinstance(model, (Hermite, MonotoneConvex)):
                supported = model.start <= t <= model.horizon
            else:
                supported = first <= _roll(settlement, round(12 * t)) <= last
            if not supported:
                missing.append(label)
                continue
            try:
                if isinstance(model, Hermite):
                    if kind != "Par":
                        raise ValueError("Hermite supplies CMT yields only.")
                    value = model(t)
                elif kind != "Par":
                    value = zero_rate(model, t, kind.split()[0].lower())
                elif coupon_equivalent or isinstance(model, (Svensson, MonotoneConvex)):
                    frequency = FREQUENCY[market]
                    if t * frequency != int(t * frequency):
                        raise ValueError("Choose a whole number of coupon periods.")
                    times = np.arange(1, int(t * frequency) + 1) / frequency
                    value = par_rate(model, times, np.full_like(times, 1 / frequency))
                else:
                    value = par_rate(model, *benchmark(settlement, t, market))
                rates.at[day, label] = value
            except ValueError as exc:
                errors[day] = f"{label} · {exc}"
        if missing:
            errors[day] = "Outside supported maturities · " + ", ".join(missing)
    return rates, errors
