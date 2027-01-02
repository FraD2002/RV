import math
import os
import unittest
from datetime import date
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from openpyxl import Workbook
from statsmodels.datasets import macrodata
from streamlit.dataframe_util import convert_arrow_bytes_to_pandas_df
from streamlit.testing.v1 import AppTest

import benchmarks
import curves
import data
import diagnostics as diag
import execution
import models
import pca


def market_file(name):
    return next((f for f in data.local_files() if Path(f).name == name), name)


TREASURY = market_file("US_Treasury_2000-2025.csv")
REFERENCE_DATES = (date(2005, 1, 3), date(2025, 12, 31))
FORECAST_COLUMNS = ["Expected level", "Expected change", "Std. dev.", "P(increase)", "P(decrease)"]
SHARPE_COLUMNS = ["Sharpe ratio", "Annualized Sharpe ratio"]
SIX_QUOTES = b"date,x\n2024-01-02,1\n2024-01-03,2\n2024-01-05,4\n2024-01-06,3\n2024-01-09,2\n2024-01-10,1"
STATIONARY = ((-4, 0, .01, "", True), (.1, 0, .10, ">", False))
TIED_LEVELS = pd.DataFrame([[2, 2, 1], [2, -2, -1], [-2, -2, 1], [-2, 2, -1]])


def fresh():
    return AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=20).run()


def use_curve(app):
    click(app, "next_curves")
    click(app, "curve_use")


def select(app, label, value):
    box = next(box for box in app.selectbox if box.label.startswith(label))
    box.select(value).run()


def click(app, key):
    app.button(key=key).click().run()
    if app.exception:
        raise AssertionError(app.exception[0].value)


def select_rows(app, key, rows):
    # AppTest has no public dataframe selection action. Send native row events.
    widgets = app._tree.get_widget_states()
    widgets.widgets.add(id=app.dataframe(key=key).proto.id, string_value='{"selection":{"rows":%s}}' % rows)
    app._run(widgets)
    if app.exception:
        raise AssertionError(app.exception[0].value)


def seed_spread(app, series):
    """Start at the confirmed-position boundary to isolate the Chapter 2 screens."""
    series.attrs["source"] = "PCA"
    levels = series.to_frame()
    panel = dict(levels=levels, later=levels.iloc[:0], unit=series.attrs["unit"],
                 frequency=series.attrs["frequency"], market="Other", ordered=False, mode="Levels",
                 equal_time=True, digests={}, asof=series.index[-1])
    identity = (series.name, panel["unit"], panel["frequency"], tuple(series.items()))
    position = dict(series=series, identity=identity, view="Existing portfolio", legs=list(levels),
                    external=None, weights=pd.Series(1., index=levels.columns), summary=series.name)
    state = app.session_state
    state["panel"], state["draft"], state["confirmed"] = panel, position, position
    state["page"] = "spread"
    app.run()
    if app.exception:
        raise AssertionError(app.exception[0].value)
    return app


def confirm_portfolio(app, weights):
    click(app, "idea")
    app.selectbox(key="pc_view").select("Existing portfolio").run()
    click(app, "next_hedge")
    app.multiselect(key="pc_legs").set_value(list(weights)).run()
    for name, value in weights.items():
        app.number_input(key=f"pc_weight_Signed quote weight_{name}").set_value(value)
    app.run()
    click(app, "stability")
    click(app, "pc_confirm")


def blocked(app, *pages):
    return all(app.button(key=page).disabled for page in pages)


RESEARCH_PAGES = ("diagnostics", "estimation", "precision", "distributions", "passage", "execution")


def plotted(chart):
    return next(iter(chart.datasets.values()))


def forecast_table(app, column="Expected level"):
    return next(t.value for t in app.dataframe if column in t.value)


def forecast_path(app):
    chart = app.echarts_chart(key="conditional_path")
    return plotted(chart).set_index("index")


def observed(chart):
    frame = plotted(chart)
    return pd.Series(frame.value.to_numpy(), index=pd.to_datetime(frame.iloc[:, 0], unit="ms"))


class BondSourceChecks(unittest.TestCase):
    @staticmethod
    def history(rows, market="US Treasury", **settings):
        return data.bond_history(rows, {c: c for c in rows}, market, None, market, **settings)

    def test_equivalent_layouts(self):
        quotes = CurveWorkflowChecks.quotes(["2024-03-04"])
        baseline = data.bond_csv(quotes.to_csv(index=False).encode())
        vendor = quotes.rename(columns={"quote_date": "Date", "issue_id": "CUSIP", "frequency": "Freq",
                                        "maturity_date": "Maturity", "coupon_pct": "Coupon %", "dirty_price": "Full Price"})
        inputs = [data.read_table(df.to_csv(index=False).encode(), "source.csv")
                  for df in (quotes.iloc[:4], vendor.iloc[4:])]
        parts = [data.map_bonds(f, data.bond_layout(f)["mapping"], coupon_unit="Percent") for f in inputs]
        mapped = data.prepare_bonds(pd.concat(parts), "US Treasury")
        day = pd.Timestamp("2024-03-04")
        expected = self.history(baseline)["history"][day]
        actual = self.history(mapped)["history"][day]
        pd.testing.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)
        fits = []
        for rows in (expected, actual):
            eligible, excluded = curves.prepare(rows, "US Treasury")
            self.assertFalse(excluded)
            fits.append(curves.fit(eligible, (0, 2, 5, 7, 12)))
        np.testing.assert_allclose(fits[0]["bonds"].fitted_price, fits[1]["bonds"].fitted_price)
        np.testing.assert_allclose(*[[curves.par_rate(fit["spline"], *curves.benchmark(day, y, "US Treasury"))
                                     for y in (2, 5, 7, 10)] for fit in fits])

    def test_explicit_id_parts_and_excel_coupon(self):
        book = Workbook()
        sheet = book.active
        sheet.title = "07.12.2012"
        sheet.append(["Daily report", date(2012, 12, 7)])
        sheet.append(["Tail", "Prefix", "Code", "Maturity", "Coupon", "Clean", "Dirty", "Issue volume mn"])
        sheet.append(["1", "DE", "000113529", date(2016, 1, 4), .035, 110.735, 114.0054918, 12000])
        sheet["E3"].number_format = "0.00%"
        stream = BytesIO()
        book.save(stream)
        frame = data.read_table(stream.getvalue(), "book.xlsx", sheet.title)
        mapping = data.bond_layout(frame)["mapping"]
        mapping.update(Prefix="issue_part_1", Code="issue_part_2", Tail="issue_part_3")
        day, origin = data.snapshot_date(frame, "book.xlsx", sheet.title, "Day first")
        self.assertEqual(day, pd.Timestamp("2012-12-07"))
        self.assertIn("title", origin)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            data.snapshot_date(frame, "book.xlsx", "08.12.2012", "Day first")
        with self.assertRaisesRegex(ValueError, "Excel percentage"):
            data.map_bonds(frame, mapping, quote_date=day, coupon_unit="Percent")
        settings = dict(quote_date=day, coupon_unit=data.coupon_unit(frame, "Coupon"))
        mapped = data.map_bonds(frame, mapping, **settings)
        with self.assertRaisesRegex(ValueError, "settlement"):
            data.prepare_bonds(mapped, "German federal")
        rows = data.prepare_bonds(mapped, "German federal", settlement_date="2012-12-11")
        row = self.history(rows, "German federal")["history"][day].iloc[0]
        self.assertEqual((row.issue_id, row.frequency, row.issue_volume_bn), ("DE0001135291", 1, 12))
        np.testing.assert_allclose([row.coupon_pct, row.clean_price, row.dirty_price], [3.5, 110.735, 114.0054918])
        for bad in ({"Code": ""}, {"Code": "issue_part_1"}, {"Code": "issue_id"}):
            with self.assertRaisesRegex(ValueError, "ID parts"):
                data.map_bonds(frame, mapping | bad, **settings)
        for bad in ({"Code": "113529"}, {"Tail": "2"}):
            invalid = data.map_bonds(frame.assign(**bad), mapping, **settings)
            self.assertIn("row 3", invalid["_error"].iloc[0])
        split = frame.assign(Prefix="912828", Code="5M8")
        self.assertEqual(data.map_bonds(split, mapping | {"Tail": ""}, **settings).issue_id.iloc[0], "9128285M8")

    def test_anonymous_price_columns(self):
        records = [["001234567", "Fixed A", ".02625", "04/05/2030", "99.1", "99.2", "99.3", "x", "0"],
                   ["912345678", "Floating B", ".01", "01/10/2030", "98", "99", "100", "y", "1"]]
        fields = ["issue_id", "instrument_type", "coupon_pct", "maturity_date", "", "", "price", "", ""]
        settings = dict(quote_date="2024-04-04", coupon_unit="Decimal", date_format="Month first")
        for order in (range(8), [4, 2, 7, 0, 1, 6, 5, 3, 8]):
            text = "\n".join(",".join(row[i] for i in order) for row in records)
            frame = data.read_table(text.encode(), f"quotes{len(order)}.txt", header=0)
            self.assertFalse(any(data.bond_layout(frame)["mapping"].values()))
            mapping = {c: fields[i] for c, i in zip(frame, order)}
            with self.assertRaisesRegex(ValueError, "clean or dirty"):
                data.map_bonds(frame, mapping, **settings)
            mapped = data.map_bonds(frame, mapping, price_basis="dirty_price", **settings)
            rows = data.prepare_bonds(mapped, "US Treasury", settlement_date="2024-04-05")
            quotes = next(iter(self.history(rows)["history"].values()))
            self.assertEqual(len(curves.prepare(quotes, "US Treasury")[1]), 2)
            mapped = data.map_bonds(frame, mapping, price_basis="dirty_price", **settings,
                                    classifications={"Fixed A": "Note"})
            quotes = next(iter(self.history(data.prepare_bonds(mapped, "US Treasury", "2024-04-05"))["history"].values()))
            bonds, excluded = curves.prepare(quotes, "US Treasury")
            self.assertEqual(len(excluded), 1)
            self.assertEqual(bonds.issue_id.tolist(), ["001234567"])
            self.assertEqual(bonds.maturity_date.iloc[0], pd.Timestamp("2030-04-05"))
            np.testing.assert_allclose([bonds.coupon_pct.iloc[0], bonds.dirty_price.iloc[0]], [2.625, 99.3])
        self.assertTrue(curves.unfamiliar_type("Fixed A"))
        for label in ("Note", "Bund", "Treasury Bills", "FRN", "TIPS", "Floating B"):
            self.assertFalse(curves.unfamiliar_type(label))

    def test_terms_by_issue_and_availability(self):
        frame = data.read_table(b"Date,Settlement,000,001\n2024-01-03,2024-01-05,99,100\n"
                                b"2024-01-04,2024-01-08,101,102\n2024-01-05,2024-01-09,103,104", "prices.csv")
        prices = data.map_bonds(frame, data.bond_layout(frame)["mapping"], price_basis="dirty_price")
        frame = data.read_table(b"CUSIP,Coupon %,Maturity,Issue Date,Original Issue Date,Published,Outstanding bn\n"
                                b"000,3,2037-01-31,2024-01-01,2024-01-01,2024-01-01,10\n"
                                b"001,4,2037-01-31,2024-01-01,2024-01-01,2024-01-01,20\n"
                                b"001,4,2037-01-31,2024-01-04,2024-01-01,2024-01-05,30", "terms.csv")
        terms = data.map_bonds(frame, data.bond_layout(frame, True)["mapping"], terms=True, coupon_unit="Percent")
        def join(updates):
            return self.history(data.prepare_bonds(prices, "US Treasury", terms=updates))["history"]
        history = join(pd.concat([terms, terms]))
        for day, expected in zip(history.values(), [20, 20, 30]):
            self.assertEqual(day.amount_outstanding_bn.tolist(), [10, expected])
            self.assertEqual(day.issue_date.nunique(), 1)
        self.assertIn("Missing", next(iter(join(terms.iloc[[0, 2]]).values())))
        conflict = terms.iloc[[2]].assign(coupon_pct="5")
        history = join(pd.concat([terms, conflict]))
        self.assertIsInstance(history[pd.Timestamp("2024-01-04")], pd.DataFrame)
        self.assertIn("Conflicting", history[pd.Timestamp("2024-01-05")])

    def test_mixed_files_missing_fields_and_unreleased_rows(self):
        day = pd.Timestamp("2024-01-03")

        def mapped(text, terms=False):
            frame = data.read_table(text, "input.csv")
            return data.map_bonds(frame, data.bond_layout(frame, terms)["mapping"], terms=terms,
                                  coupon_unit="Percent", asof=day)

        inline = mapped(b"Date,ID,Settlement,Maturity,Coupon %,Dirty\n"
                        b"2024-01-03,001,2024-01-05,2032-01-31,3,101")
        prices = mapped(b"Date,ID,Settlement,Dirty,Market,Currency,Published\n"
                        b"2024-01-03,002,2024-01-05,100,US,USD,2024-01-03\n"
                        b"bad,003,2024-01-07,98,DE,EUR,2024-01-10")
        terms = mapped(b"ID,Published,Maturity,Coupon %\n002,2024-01-02,2031-02-14,4\n"
                       b",2024-01-08,2031-02-14,6", True)
        quotes = data.prepare_bonds(pd.concat([inline, prices]), "US Treasury", terms=terms)
        rows = self.history(quotes, asof=day)["history"][day]
        self.assertEqual(rows.coupon_pct.tolist(), [3, 4])
        self.assertEqual(rows.currency.tolist(), ["USD", "USD"])

        blank = mapped(b"Date,ID,Type,Settlement,Maturity,Coupon %,Dirty\n"
                       b"2024-01-03,001,,2024-01-05,2032-01-31,3,101")
        untyped = data.prepare_bonds(blank, "US Treasury")
        self.assertEqual(untyped.instrument_type.iloc[0], "Unknown")
        for label in (b"Note", b""):
            terms = mapped(b"ID,Type\n001," + label, True)
            joined = data.prepare_bonds(blank, "US Treasury", terms=terms)
            self.assertEqual(joined.instrument_type.iloc[0], label.decode() or "Unknown")
            self.assertNotIn("_error", joined)


    def test_future_only_invalid_data(self):
        frame = data.read_table(b"Date,ID,Maturity,Coupon %,Dirty,Settlement\n"
                                b"2024-01-03,001,2032-01-31,4,98,2024-01-04\n"
                                b"2024-01-04,002,2032-01-31,4,99,2024-01-05", "input.csv")
        asof = pd.Timestamp("2024-01-03")
        def source():
            rows = data.map_bonds(frame, data.bond_layout(frame)["mapping"], source="input.csv",
                                  asof=asof, coupon_unit="Percent")
            return self.history(data.prepare_bonds(rows, "US Treasury"), asof=asof)
        baseline = source()
        frame["deliverable_mar"] = ["", "1"]
        for field, value in [("Dirty", "101-22"), ("ID", "")]:
            frame.at[3, field] = value
            result = source()
            self.assertEqual(result["digest"], baseline["digest"])
            self.assertIn("input.csv, row 3", next(iter(result["future"].values())))

    def test_published_revisions_and_conventions(self):
        frame = data.read_table(b"Date,Published,CUSIP,Coupon,Dirty\n"
                                b"04/05/2018,2018-05-08,001,3.5%,98\n"
                                b"04/17/2018,2019-01-02,002,3.5%,99", "history.csv")
        mapping = data.bond_layout(frame)["mapping"]
        with self.assertRaises(data.Ambiguous):
            data.bond_quote_dates(frame, mapping, asof=pd.Timestamp("2018-12-31"))
        with self.assertRaisesRegex(ValueError, "Choose Percent"):
            data.map_bonds(frame, mapping, coupon_unit="Decimal")
        with self.assertRaisesRegex(ValueError, "observed bond price"):
            data.map_bonds(frame.rename(columns={"Dirty": "Yield"}), {"Date": "quote_date", "Yield": "wide_price"},
                           price_basis="clean_price")


class IssueCharacteristicChecks(unittest.TestCase):
    prices = ("Date,ID,Settlement,Maturity,Coupon %,Dirty\n"
              "2024-01-03,001,2024-01-05,2032-01-31,3,101\n"
              "2024-01-03,002,2024-01-05,2031-01-31,2,99\n"
              "2024-01-04,001,2024-01-08,2032-01-31,3,102\n"
              "2024-01-04,002,2024-01-08,2031-01-31,2,100")

    @staticmethod
    def mapped(text, terms=False):
        frame = data.read_table(text.encode(), "issues.csv", header=1)
        return data.map_bonds(frame, data.bond_layout(frame, terms)["mapping"], terms=terms,
                              coupon_unit="Percent", decimal=".")

    def history(self, terms, prices=None):
        quotes = self.mapped(prices or self.prices)
        frame = data.prepare_bonds(quotes, "US Treasury", terms=self.mapped(terms, True))
        return list(BondSourceChecks.history(frame)["history"].values())

    def test_overlapping_baskets_expiry_and_forecasts(self):
        terms = ("Date,ID,Exchange,Contract,Expiry,Deliverable,CTD,Expected CTD,Forecast date,Valid until\n"
                 "2024-01-03,001,X,FOO,2024-02-01,1,1,0.2,2024-01-03,\n"
                 "2024-01-03,002,X,FOO,2024-02-01,1,0,0.8,2024-01-03,\n"
                 "2024-01-03,001,X,BAR,2024-01-03,1,0,,,2024-02-01\n"
                 "2024-01-03,002,X,BAR,2024-01-03,0,0,,,2024-02-01\n"
                 "2024-01-04,001,X,BAR,2024-03-01,0,0,0.4,2024-01-05,")
        first, next_day = self.history(terms)
        for day in (first, next_day):
            self.assertEqual(day.issue_id.tolist(), ["001", "002"])
        self.assertEqual(first.deliverable_x_foo_2024_02_01.tolist(), [1, 1])
        self.assertEqual(first.deliverable_x_bar_2024_01_03.tolist(), [1, 0])
        self.assertEqual(first.current_ctd_x_foo_2024_02_01.tolist(), [1, 0])
        np.testing.assert_allclose(first.expected_ctd_x_foo_2024_02_01, [.2, .8])
        self.assertTrue(next_day.deliverable_x_bar_2024_01_03.isna().all())
        self.assertEqual(next_day.deliverable_x_bar_2024_03_01.iloc[0], 0)
        self.assertTrue(pd.isna(next_day.deliverable_x_bar_2024_03_01.iloc[1]))
        self.assertTrue(next_day.expected_ctd_x_bar_2024_03_01.isna().all())
        self.assertTrue(next_day.current_ctd_x_foo_2024_02_01.isna().all())

    def test_explicit_expiry_roll(self):
        dates = ["2024-01-03", "2024-01-04"]
        terms = "Date,ID,Expiry,Deliverable X Front\n" + "\n".join(
            f"{d},00{i},{expiry},{int(i==1)}" for d, expiry in zip(dates, ["2024-02-01", "2024-05-01"])
            for i in [1, 2])
        first, second = self.history(terms)
        old, new = "deliverable_x_front_2024_02_01", "deliverable_x_front_2024_05_01"
        self.assertEqual(first[old].tolist(), [1., 0.])
        self.assertEqual(second[new].tolist(), [1., 0.])
        self.assertTrue(first[new].isna().all() and second[old].isna().all())

    def test_intraday_cutoff_and_reopening(self):
        prices = ("Date,ID,Settlement,Maturity,Coupon %,Dirty,Quote timestamp\n"
                  "2024-01-03,001,2024-01-05,2032-01-31,3,101,2024-01-03T20:30:00Z\n"
                  "2024-01-04,001,2024-01-08,2032-01-31,3,102,2024-01-04T20:30:00Z")
        terms = ("ID,Issue date,Original issue date,Available timestamp,Outstanding bn,Repo specialness bp\n"
                 "001,2024-01-03,2020-01-01,2024-01-03T15:00:00-05:00,10,1\n"
                 "001,2024-01-03,2020-01-01,2024-01-03T15:45:00-05:00,12,2\n"
                 "001,2024-01-04,2020-01-01,2024-01-04T12:00:00-05:00,14,3\n"
                 "001,2024-01-03,2020-01-01,2024-01-04T13:00:00-05:00,15,4")
        days = self.history(terms, prices)
        self.assertEqual([d.amount_outstanding_bn.iloc[0] for d in days], [10, 14])
        self.assertEqual([d.repo_specialness_bp.iloc[0] for d in days], [1, 3])
        self.assertTrue(all(d.issue_date.iloc[0] == pd.Timestamp("2020-01-01") for d in days))

    def test_market_inputs_are_dated_and_unit_specific(self):
        terms = ("Date,ID,GC rate pct,Specific rate bp,Repo tenor,Repo date,Repo currency,Bid price,Ask price,"
                 "Quote timestamp,Net flow mn,Flow horizon,On the run,First off the run,Benchmark\n"
                 "2024-01-03,001,3.5,351,ON,2024-01-03,USD,100,100.02,2024-01-03T19:00Z,-300,1d,1,0,1\n"
                 "2024-01-03,002,4.2,410,ON,2024-01-02,USD,101,100.02,2024-01-03T19:00Z,200,1d,0,1,0")
        first, next_day = self.history(terms)
        self.assertEqual(first.repo_specialness_bp.iloc[0], -1.)
        self.assertEqual(first.repo_rate_pct.iloc[0], 3.51)
        self.assertTrue(pd.isna(first.repo_rate_pct.iloc[1]))
        self.assertAlmostEqual(first.bid_ask_price.iloc[0], .02)
        self.assertTrue(first.loc[first.issue_id == "002", ["repo_specialness_bp", "bid_ask_price"]].isna().all().all())
        np.testing.assert_allclose(first.net_flow_bn, [-.3, .2])
        for key in ("repo_specialness_bp", "bid_ask_price", "net_flow_bn", "on_the_run", "first_off_the_run", "benchmark"):
            self.assertTrue(next_day[key].isna().all())
        self.assertNotIn("bid_ask_price", data.bond_fields(["Yield spread (bp)", "Bid–ask"]))
        table = data.read_table(b"ID,bid_ask_bp\n001,3", "x.csv")
        with self.assertRaisesRegex(ValueError, "price per 100"):
            data.map_bonds(table, {"ID": "issue_id", "bid_ask_bp": "bid_ask_price"}, terms=True)

    def test_recent_ctd_and_conflicting_revisions(self):
        terms = ("Date,ID,Product ID,Contract,Expiry,Recent CTD,Lookback days,On the run\n"
                 "2024-01-03,001,F,B,2023-12-29,1,7,0\n"
                 "2024-01-03,002,F,B,2023-12-29,0,,1\n"
                 "2024-01-03,001,F,B,2023-12-29,1,7,1")
        first, _ = self.history(terms)
        self.assertEqual(first.recent_ctd_f_b_2023_12_29.iloc[0], 1)
        self.assertTrue(pd.isna(first.recent_ctd_f_b_2023_12_29.iloc[1]))
        self.assertTrue(pd.isna(first.on_the_run.iloc[0]))
        self.assertEqual(first.on_the_run.iloc[1], 1)
        self.assertEqual(len(curves.prepare(first, "US Treasury")[0]), 2)


class CurveWorkflowChecks(unittest.TestCase):
    def setUp(self):
        def read(name):
            if name not in self.files:
                raise FileNotFoundError(name)
            return self.files[name]

        self.files = {}
        self.enterContext(patch.object(data, "local_files", side_effect=lambda folder: list(self.files)))
        self.enterContext(patch.object(data, "read_local", side_effect=read))

    def open_bonds(self, quotes):
        self.files["b.csv"] = quotes.to_csv(index=False).encode()
        app = fresh()
        self.assertEqual(app.title[0].value, "Sources")
        self.assertTrue(blocked(app, "individual"))
        self.assertEqual([w.key for w in app.multiselect], ["curve_files", "pca_files"])
        self.assertNotIn("pca_mode", app.session_state)
        app.multiselect(key="curve_files").set_value(["b.csv"]).run()
        app.selectbox(key="curve_market").select("US Treasury").run()
        self.assertFalse(app.exception)
        return app

    @staticmethod
    def preview(app):
        return next(w.value for w in app.dataframe if w.value.index.name == "Row")

    @staticmethod
    def quotes(dates):
        # Small, overidentified pricing case. The last two distinct issues share a maturity.
        rows = [(d, f"00{j}", d, f"{2024+t}-07-15", 2+j/4, 2,
                 100-j + .3*np.sin(i*j+.2) + .1*i + .2*np.cos(i/j))
                for i, d in enumerate(dates) for j, t in enumerate((1, 2, 4, 5, 7, 9, 11, 11), 1)]
        return pd.DataFrame(rows, columns=[*data.BOND_REQUIRED, "dirty_price"])

    def test_long_table(self):
        day = pd.Timestamp("2024-03-04")
        quotes = self.quotes([day]).rename(columns={"issue_id": "ISIN", "dirty_price": "price"})
        quotes["available_date"] = day
        quotes.loc[0, "available_date"] = day + pd.Timedelta(days=1)
        quotes["deliverable_mar"] = [1, 0, None, 1, 0, 0, 1, 0]
        frame = data.bond_csv(quotes.to_csv(index=False).encode())
        mapping = {k: v[0] for k, v in data.bond_fields(frame).items()}
        with self.assertRaisesRegex(ValueError, "clean or dirty"):
            data.normalize_bonds(frame, mapping, "US", "USD", "US Treasury")
        mapping["dirty_price"] = mapping.pop("price")

        def history(table):
            return data.bond_history(table, mapping, "US", "USD", "US Treasury", asof=day)["history"][day]

        rows = history(pd.concat([frame, frame], ignore_index=True))
        self.assertEqual(rows.issue_id.tolist(), [f"00{i}" for i in range(2, 9)])
        self.assertEqual(rows.maturity_date.nunique(), 6)
        self.assertEqual(rows.deliverable_mar.isna().sum(), 1)
        future = frame.iloc[:1].assign(quote_date="2024-04-04", available_date="invalid")
        pd.testing.assert_frame_equal(history(pd.concat([frame, future], ignore_index=True)), rows)
        altered = frame.iloc[1:2].assign(price="101.5")
        self.assertIn("Conflicting", history(pd.concat([frame, altered], ignore_index=True)))
        mapping["currency"] = "currency"
        with self.assertRaisesRegex(ValueError, "currency"):
            history(frame.assign(currency=["USD"]*7 + ["EUR"]))

    def test_missing_and_failed_dates(self):
        days = pd.bdate_range("2024-03-04", periods=5)
        quotes = self.quotes(days.delete(2))
        quotes.loc[quotes.quote_date == days[-1], "settlement_date"] = pd.NaT
        frame = data.bond_csv(quotes.to_csv(index=False).encode())
        source = data.bond_history(frame, {k: k for k in frame}, "US", "USD", "US Treasury")
        fitted = curves.fit_history(source["history"], source["market"], 1, (0, 2, 5, 7, 12), (), curves.LOSSES[0])
        rates, errors = curves.par_history(fitted, (2, 5), source["market"])
        self.assertNotIn(days[2], rates.index)
        self.assertIn(days[-1], errors)
        self.assertTrue(rates.iloc[-1].isna().all())
        self.assertEqual(data.missing_periods(rates.dropna().index, "Daily"), 1)
        self.assertEqual(data.common_quotes(dict(rates.dropna().items()), True).index[-1], days[-2])
        wide, missing = curves.par_history(fitted, (1, 2, 5, 35), source["market"])
        self.assertTrue(wide[["1Y", "35Y"]].isna().all().all())
        self.assertIn("Outside", missing[days[0]])
        pd.testing.assert_frame_equal(wide[["2Y", "5Y"]], rates)

        app = self.open_bonds(quotes)
        click(app, "next_curves")
        self.assertEqual(app.selectbox(key="curve_date").value, days[-2])
        app.text_input(key="curve_knots").set_value("0, 2, 5, 7, 12").run()
        app.selectbox(key="curve_date").select(days[-1]).run()
        self.assertFalse(blocked(app, "curve_run"))
        click(app, "curve_run")
        self.assertIn("error", app.session_state["curve_result"]["history"][days[-1]])
        self.assertTrue(any("Fit failed" in w.value and "2024-03-08" in w.value for w in app.warning))
        self.assertEqual(len(app.session_state["curve_rates"][0].dropna()), 3)
        self.assertTrue(blocked(app, "rv_open"))
        app.selectbox(key="curve_date").select(days[-2]).run()
        self.assertFalse(blocked(app, "rv_open"))

    @staticmethod
    def edit(app, suffix, rows):
        editor = next(w for w in app.data_editor if w.key.endswith(suffix))
        app.session_state[editor.key] = {"edited_rows": rows, "added_rows": [], "deleted_rows": []}
        app.run()

    def test_interpreted_snapshot_and_mapping_edits(self):
        self.files["daily.txt"] = (b"001234567,Local A,0.02625,04/05/2030,99.1,99.2,99.3,x\n"
                                   b"009876543,Local B,0.03,04/05/2031,97,98,99,y")
        app = fresh()
        app.multiselect(key="curve_files").set_value(["daily.txt"]).run()
        self.assertIsNone(app.selectbox(key="curve_market").value)
        self.assertNotIn("curve_source", app.session_state)
        app.date_input[0].set_value(date(2024, 4, 4))
        select(app, "Date format", "Month first")
        select(app, "Market convention", "US Treasury")
        fields = {0: "Issue ID", 1: "Instrument type", 2: "Annual coupon", 3: "Maturity date", 6: "Price"}
        self.edit(app, "_map", {i: {"Use as": label} for i, label in fields.items()})
        self.assertNotIn("curve_source", app.session_state)
        select(app, "Annual coupon unit", "Decimal")
        select(app, "Price basis", "Dirty")
        self.assertNotIn("curve_source", app.session_state)
        next(w for w in app.date_input if w.label.startswith("Settlement date")).set_value(date(2024, 4, 5)).run()
        self.assertIn("pca_mode", [w.key for w in app.selectbox])
        self.assertFalse(next(e for e in app.expander if e.label == "Bond terms").proto.expanded)
        self.edit(app, "_map", {8: {"Use as": "Note"}, 9: {"Use as": "Exclude"}})
        row = self.preview(app).iloc[0]
        self.assertEqual((row["Issue ID"], row["Maturity date"]), ("001234567", "2030-04-05"))
        np.testing.assert_allclose([float(row["Annual coupon (%)"]), float(row["Dirty price"])], [2.625, 99.3])
        click(app, "next_curves")
        click(app, "sources")
        self.assertFalse(app.exception)
        quotes = next(iter(app.session_state["curve_source"]["history"].values()))
        bonds, excluded = curves.prepare(quotes, "US Treasury")
        self.assertEqual(bonds.issue_id.tolist(), ["001234567"])
        self.assertIn("Local B", excluded[0])
        self.edit(app, "_map", {6: {"Use as": "Ignore"}})
        self.assertNotIn("curve_source", app.session_state)

    def test_workbook_row_limits_and_ordered_identifier(self):
        book = Workbook()
        sheet = book.active
        sheet.append(["Daily closing prices"])
        sheet.append(["Date", "End", "Start", "Code", "Settlement", "Maturity", "Coupon", "Dirty", "Type"])
        sheet.append(["Second header", "End", "Start", "Digits", "Date", "Date", "Annual", "Price", "Security"])
        sheet.append([date(2012, 12, 7), 1, "DE", 113529, date(2012, 12, 11), date(2016, 1, 4), 3.5, 114, "Bond"])
        sheet["D4"].number_format = "000000000"
        sheet.append(["Additional information", None, None, None, None, None, .05])
        sheet["G5"].number_format = "0.00%"
        sheet.append(["More details\ncontinued on a separate line"])
        stream = BytesIO()
        book.save(stream)
        self.files["report.xlsx"] = stream.getvalue()
        app = fresh()
        app.multiselect(key="curve_files").set_value(["report.xlsx"]).run()
        self.edit(app, "_rows", {0: {"Header row": 2, "First data row": 4, "Last data row": 4}})
        raw = next(w.value for w in app.dataframe if w.value.index.name == "Raw row")
        self.assertEqual(raw.index.tolist(), [4])
        self.assertEqual(raw["Code"].iloc[0], "000113529")
        self.edit(app, "_map", {i: {"Use as": f"Issue ID part {n}"} for i, n in [(2, 1), (3, 2), (1, 3)]})
        select(app, "Market convention", "German federal")
        select(app, "Annual coupon unit", "Percent")
        self.assertEqual(self.preview(app).loc[4, "Issue ID"], "DE0001135291")
        click(app, "next_curves")
        click(app, "sources")
        day, actual = next(iter(app.session_state["curve_source"]["history"].items()))
        clean = data.bond_csv(b"quote_date,issue_id,settlement_date,maturity_date,coupon_pct,frequency,dirty_price,instrument_type\n"
                              b"2012-12-07,DE0001135291,2012-12-11,2016-01-04,3.5,1,114,Bond")
        expected = BondSourceChecks.history(clean, "German federal")["history"][day]
        pd.testing.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)
        self.assertEqual(curves.prepare(actual, "German federal")[1], curves.prepare(expected, "German federal")[1])

    def test_workbook_preview_and_terms(self):
        book = Workbook()
        for day in (3, 4):
            sheet = book.active if day == 3 else book.create_sheet()
            sheet.title = f"2024-01-0{day}"
            sheet.append(["Settlement", "CUSIP", "Dirty Price"])
            sheet.append([date(2024, 1, 5), "001", 97 + day])
        stream = BytesIO()
        book.save(stream)
        self.files["prices.xlsx"] = stream.getvalue()
        self.files["terms.tsv"] = b"CUSIP\tCoupon %\tMaturity\n001\t2.5\t2032-03-15"
        app = fresh()
        app.multiselect(key="curve_files").set_value(["prices.xlsx"]).run()
        next(w for w in app.multiselect if w.label.startswith("Sheets")).set_value(book.sheetnames).run()
        self.assertEqual(sum(w.key.endswith("_map") for w in app.data_editor), 1)
        self.assertTrue(next(e for e in app.expander if e.label == "Bond terms").proto.expanded)
        select(app, "Market convention", "US Treasury")
        app.multiselect(key="terms_files").set_value(["terms.tsv"]).run()
        self.assertFalse(app.exception)
        source = app.session_state["curve_source"]
        self.assertEqual(len(source["history"]), 2)
        self.assertEqual(source["history"][pd.Timestamp("2024-01-04")].coupon_pct.iloc[0], 2.5)
        preview = app.selectbox(key="curve_preview")
        preview.select("prices.xlsx · 2024-01-04").run()
        self.assertEqual(app.session_state["curve_source"]["identity"], source["identity"])
        self.assertEqual(float(self.preview(app)["Dirty price"].iloc[0]), 101.)
        self.assertEqual(self.preview(app)["Issue ID"].iloc[0], "001")

    def test_coverage_without_refitting(self):
        app = self.open_bonds(self.quotes(pd.bdate_range("2024-03-04", periods=12)))
        click(app, "next_curves")
        self.assertEqual(app.selectbox(key="curve_loss").value, "Squared price errors")
        app.text_input(key="curve_knots").set_value("0, 2, 5, 7, 12").run()
        click(app, "curve_run")
        self.assertFalse(app.warning)
        self.assertNotIn("Fit details", [e.label for e in app.expander])
        app.multiselect(key="curve_years").set_value([2, 5, 35]).run()
        self.assertTrue(any("35Y" in w.value for w in app.warning))
        self.assertEqual(app.session_state["curve_rates"][0].count().tolist(), [12, 12, 0])
        self.assertTrue(blocked(app, "curve_use"))
        with patch.object(curves, "fit", side_effect=AssertionError("unexpected recalibration")):
            click(app, "sources")
            click(app, "next_curves")
            app.multiselect(key="curve_years").set_value([2, 5]).run()
            self.assertFalse(app.warning)
            self.assertFalse(app.button(key="curve_use").disabled)


    def test_single_date_and_source_reset(self):
        quotes = self.quotes(["2024-03-04"])
        quotes.loc[1, ["coupon_pct", "dirty_price"]] = [3.125, 101.345]
        quotes["coupon_pct"] = quotes.coupon_pct.map("{:.3f}".format)
        quotes["dirty_price"] = quotes.dirty_price.map("{:.3f}".format)
        app = self.open_bonds(quotes)
        state = app.session_state
        rows = state["curve_source"]["history"][pd.Timestamp("2024-03-04")]
        self.assertEqual((rows.coupon_pct.iloc[1], rows.dirty_price.iloc[1]), (3.125, 101.345))
        click(app, "next_curves")
        self.assertNotIn("curve_date", [w.key for w in app.selectbox])
        self.assertEqual([c.key for c in app.echarts_chart], ["market_yields"])
        point = app.echarts_chart[0].spec["series"][0]["data"][0]
        self.assertIn("001 · 2.25% · 2025-07-15", point["name"])
        self.assertTrue(blocked(app, "curve_run"))
        self.assertIn("8 bonds available for 12 parameters", app.warning[0].value)
        self.assertTrue(blocked(app, "curve_use", "structure"))
        app.text_input(key="curve_knots").set_value("0, 2, 5, 7, 12").run()
        click(app, "curve_run")
        self.assertEqual([c.key for c in app.echarts_chart], ["curve_yields"])
        self.assertEqual(state["curve_rates"][0].shape, (1, 4))
        self.assertTrue(blocked(app, "curve_use", "structure"))
        click(app, "rv_open")
        snapshot = app.dataframe(key="rv_table").value
        self.assertEqual(len(snapshot), len(rows))
        self.assertTrue(snapshot["Obs."].eq(1).all() and snapshot["Z-score"].isna().all())
        self.assertTrue(snapshot.Stationarity.eq("Unavailable").all())
        self.assertTrue(blocked(app, "rv_view"))
        select_rows(app, "rv_table", [1])
        self.assertEqual(state["page"], "rich_cheap")
        click(app, "rv_view")
        self.assertEqual(app.selectbox(key="rv_issue").value, snapshot["Issue ID"].iloc[1])
        self.assertFalse(app.echarts_chart)
        self.assertNotIn("Regression coefficient history", [e.label for e in app.expander])
        click(app, "curves")
        app.run()
        self.assertEqual(app.title[0].value, "Yield Curves")
        self.files.clear()
        app.run()
        self.assertFalse(app.exception)
        self.assertNotIn("curve_result", state)
        self.assertEqual(app.title[0].value, "Sources")
        self.assertNotIn("curves", [w.key for w in app.sidebar.button])

    def test_bond_relative_value(self):
        dates = pd.date_range("2024-01-05", periods=14, freq="W-FRI")
        day = dates[-3]
        quotes = self.quotes(dates)
        quotes["amount_outstanding_bn"] = [5, 6, 2, 8, 4, 2, 3, 5] * len(dates)
        quotes.loc[(quotes.quote_date > day) & quotes.issue_id.eq("008"), "issue_id"] = "009"
        app = self.open_bonds(quotes)
        app.selectbox(key="pca_mode").select("Changes").run()
        click(app, "next_curves")
        app.text_input(key="curve_knots").set_value("0, 2, 5, 7, 12")
        app.multiselect(key="curve_effects").set_value(["amount_outstanding_bn"]).run()
        click(app, "curve_run")
        app.selectbox(key="curve_date").select(day).run()
        app.multiselect(key="curve_years").set_value([]).run()
        state = app.session_state
        self.assertTrue(blocked(app, "curve_use"))
        self.assertNotIn("rv_analysis", state)
        # Both p-values round to 0.05. Only the original decisions distinguish the four cases.
        reject, keep = (-4., 1, .04999999, "", True), (.1, 2, .05000001, "", False)
        pairs = {"001": (reject, keep), "002": (keep, reject), "003": (reject, reject),
                 "004": (keep, keep), "005": (None, keep), "006": STATIONARY,
                 "007": (reject, None), "008": STATIONARY}
        with patch.object(diag, "stationarity", side_effect=lambda x: pairs[x.name]) as tests:
            click(app, "rv_open")
        self.assertEqual(app.segmented_control(key="analysis").value, "Bond RV")
        self.assertFalse({"individual", "hedge", "spread", "bonds"} & {w.key for w in app.sidebar.button})
        self.assertTrue(blocked(app, "rv_trade", "rv_carry", "execution"))
        history = state["curve_result"]["history"]
        entry = history[day]["bonds"].set_index("issue_id")
        lines = pca.issue_history(history, entry.index, day, weekly=True)
        self.assertCountEqual([c.args[0].name for c in tests.call_args_list], entry.index)
        for call in tests.call_args_list:
            sample = call.args[0]
            pd.testing.assert_series_equal(sample, lines[sample.name])
        expected = pca.issue_stats(lines, entry, "Weekly", 2, direction=1)
        table = app.dataframe(key="rv_table").value.set_index("Issue ID")
        self.assertCountEqual(table.index, entry.index)
        self.assertEqual(table.columns.get_loc("Stationarity"), table.columns.get_loc("Z-score") + 1)
        self.assertEqual(table.loc[list(pairs), "Stationarity"].tolist(),
                         ["Pass", "Fail", "Inconclusive", "Inconclusive", "Unavailable", "Pass", "Unavailable", "Pass"])
        self.assertEqual(list(state["rv_analysis"]["lines"].index), list(dates[:-2]))
        self.assertTrue(table["Obs."].eq(12).all())
        self.assertEqual(table.Status.to_dict(), entry.spread_bp.map(lambda r: "Rich" if r < 0 else "Cheap").to_dict())
        passed = table.Stationarity == "Pass"
        expected.loc[~passed, ["half_life", "sharpe"]] = np.nan
        np.testing.assert_allclose(table[["Yield residual (bp)", "Z-score", "Half-life (weeks)"]],
                                   expected.loc[table.index, ["current", "z", "half_life"]])
        changes = expected.change.where(passed)
        self.assertEqual(table["Suggested side"].tolist(), np.select(
            [changes < 0, changes > 0], ["Buy", "Sell"], default="").tolist())
        np.testing.assert_allclose(table["Residual Sharpe · 2W"], expected.sharpe.abs())
        with (patch.object(curves, "fit", side_effect=AssertionError),
              patch.object(models, "fit_ou", side_effect=AssertionError),
              patch.object(diag, "stationarity", side_effect=AssertionError),
              patch.object(pca, "issue_stats", side_effect=AssertionError)):
            click(app, "valuation_history")
            self.assertIsNone(app.selectbox(key="rv_issue").value)
            for issue in ("001", "002", "003", "004", "005"):
                app.selectbox(key="rv_issue").select(issue).run()
                detail = next(t.value for t in app.dataframe if "Decision at 5%" in t.value)
                decisions = ["—" if t is None else "Reject H0" if t[-1] else "Do not reject H0" for t in pairs[issue]]
                self.assertEqual(detail["Decision at 5%"].fillna("—").tolist(), decisions)
                self.assertEqual(blocked(app, "rv_analyse"), not passed[issue])
                if passed[issue]:
                    click(app, "rv_analyse")
                    self.assertEqual(app.title[0].value, "Model Diagnostics")
                    self.assertEqual(state["rv_ou_tests"]["levels"], pairs[issue])
                    self.assertEqual(blocked(app, "diagnostics"), not passed[issue])
                    click(app, "valuation_history")
            click(app, "rich_cheap")
            select_rows(app, "rv_table", [table.index.get_loc("008")])
            app.date_input(key="rv_maturity").set_value((date(2025, 7, 15), date(2033, 7, 15)))
            app.multiselect(key="rv_status").set_value(["Rich"]).run()
            self.assertCountEqual(app.dataframe(key="rv_table").value["Issue ID"], ["001", "004", "006"])
            app.number_input(key="rv_score").set_value(.5).run()
            filtered = app.dataframe(key="rv_table").value
            self.assertCountEqual(filtered["Issue ID"], ["004", "006"])
            select_rows(app, "rv_table", [1, 0])
            self.assertEqual(state["page"], "rich_cheap")
            self.assertCountEqual(state["rv_selected"], ["004", "006", "008"])
            self.assertIn("3", app.button(key="rv_view").label)
            self.assertTrue(any("hidden" in c.value.lower() for c in app.caption))
            click(app, "rv_view")
            comparison = next(t.value for t in app.dataframe if "Issue ID" in t.value).set_index("Issue ID")
            pd.testing.assert_frame_equal(comparison, table.loc[comparison.index])
            chart = app.echarts_chart(key="rv_comparison")
            ids = chart.spec["legend"]["data"]
            self.assertCountEqual(ids, ["004", "006", "008"])
            np.testing.assert_allclose(plotted(chart).iloc[:, 1:], lines[ids])
            self.assertIsNone(app.selectbox(key="rv_issue").value)
            issue = "006"
            app.selectbox(key="rv_issue").select(issue).run()
            chart = app.echarts_chart(key="rv_history_line")
            self.assertEqual(chart.spec["yAxis"]["name"], "Yield residual (bp)")
            np.testing.assert_allclose(plotted(chart).iloc[:, 1], lines[issue])
            series = chart.spec["series"][0]
            self.assertEqual(series["markPoint"]["data"][0]["coord"][0], day.timestamp() * 1000)
            np.testing.assert_allclose([m["yAxis"] for m in series["markLine"]["data"]], [0, lines[issue].mean()])
            state["rv_coefficients"] = True
            app.run()
            coefficients = plotted(app.echarts_chart(key="rv_coefficient_line")).iloc[:, 1]
            np.testing.assert_allclose(coefficients, [history[d]["coefficients"].iloc[0] for d in dates[:-2]])
            click(app, "rv_back")
            pd.testing.assert_frame_equal(app.dataframe(key="rv_table").value, filtered)
            select_rows(app, "rv_table", [1])
            self.assertCountEqual(state["rv_selected"], ["006", "008"])
            click(app, "rv_view")
            self.assertCountEqual(app.echarts_chart(key="rv_comparison").spec["legend"]["data"], ["006", "008"])
            click(app, "rv_back")
            app.multiselect(key="rv_stationarity").set_value(["Pass"]).run()
            self.assertEqual(app.dataframe(key="rv_table").value["Issue ID"].tolist(), ["006"])
        with patch.object(diag, "stationarity", side_effect=AssertionError), patch.object(models, "fit_ou", side_effect=AssertionError):
            app.selectbox(key="rv_horizon").select("1M").run()
        monthly = pca.issue_stats(lines, entry, "Weekly", 4, direction=1)
        changed = app.dataframe(key="rv_table").value.set_index("Issue ID")
        np.testing.assert_allclose(changed["Residual Sharpe · 1M"], monthly.loc[changed.index, "sharpe"].abs())
        click(app, "rv_view")
        app.selectbox(key="rv_issue").select(issue).run()
        forecast = next(t.value for t in app.dataframe if "Buy Sharpe · 1M" in t.value)
        ratio = monthly.at[issue, "sharpe"]
        np.testing.assert_allclose(forecast.iloc[0], [monthly.at[issue, "change"], ratio, -ratio])
        click(app, "rv_analyse")
        self.assertEqual(state["rv_ou_tests"]["levels"], pairs[issue])
        self.assertTrue(all(k not in state for k in ("panel", "basis", "confirmed", "side")))
        click(app, "curves")
        app.selectbox(key="curve_date").select(dates[-1]).run()
        with patch.object(diag, "stationarity", wraps=diag.stationarity) as tests:
            click(app, "rich_cheap")
        self.assertTrue(tests.called)
        self.assertIn("009", app.dataframe(key="rv_table").value["Issue ID"].values)
        self.assertNotIn("rv_ou_tests", state)
        self.assertEqual(state["rv_selected"], ["006"])
        click(app, "rv_clear")
        self.assertTrue(blocked(app, "rv_view"))
        with (patch.object(diag, "STATIONARITY_SPECIFICATION", "changed"),
              patch.object(diag, "stationarity", wraps=diag.stationarity) as tests):
            app.run()
            self.assertTrue(tests.called)

    def test_issue_and_portfolio_research(self):
        dates = pd.date_range("2023-08-04", periods=45, freq="W-FRI")
        app = self.open_bonds(self.quotes(dates))
        click(app, "next_curves")
        app.text_input(key="curve_knots").set_value("0, 2, 5, 7, 12").run()
        click(app, "curve_run")
        click(app, "curve_use")
        state = app.session_state
        self.assertEqual(app.segmented_control(key="analysis").value, "PCA")
        with patch.object(diag, "stationarity", return_value=STATIONARY):
            confirm_portfolio(app, {"2Y": 1., "5Y": -1.})
        click(app, "estimation")
        click(app, "estimate")
        click(app, "hedge")
        app.selectbox(key="side").select("Short spread").run()
        click(app, "bonds")
        app.number_input(key="bond_months").set_value(None)
        state["bond_compare"] = True
        app.run()
        buy = next(t.value for t in app.dataframe if "Observations" in t.value)
        saved = {k: state[k] for k in ("basis", "confirmed", "tests", "fit", "bond_analysis")}
        weights = state["confirmed"]["weights"].copy()
        app.segmented_control(key="analysis").set_value("Bond RV").run()
        screen = app.dataframe(key="rv_table").value.set_index("Issue ID").loc[buy.index]
        passed = screen.Stationarity.eq("Pass")
        np.testing.assert_allclose(screen[["Yield residual (bp)", "Obs.", "Z-score"]],
                                   buy[["Yield residual (bp)", "Observations", "Z-score"]])
        forecasts = ["Half-life (weeks)", "Residual Sharpe · 2W"]
        np.testing.assert_allclose(screen.loc[passed, forecasts],
                                   buy.loc[passed, [forecasts[0], "Gross issue Sharpe · 2W"]].abs())
        self.assertTrue(screen.loc[~passed, forecasts].isna().all().all())
        self.assertTrue(buy.loc[~passed, "Gross issue Sharpe · 2W"].notna().any())
        app.multiselect(key="rv_stationarity").set_value(["Pass"]).run()
        ids = app.dataframe(key="rv_table").value["Issue ID"].tolist()
        select_rows(app, "rv_table", [ids.index("008")])
        click(app, "rv_view")
        with patch.object(models, "fit_ou", side_effect=AssertionError):
            click(app, "rv_analyse")
            click(app, "estimation")
            self.assertNotIn("estimate", [w.key for w in app.button])
        self.assertAlmostEqual(state["rv_ou_fit"]["half_life"], screen.at["008", "Half-life (weeks)"])
        click(app, "distributions")
        self.assertNotIn("pc_overlay", [w.key for w in app.checkbox])
        self.assertEqual(len(app.metric), 2)
        self.assertEqual([e.label for e in app.main.expander], ["Conditional densities and probabilities"])
        self.assertNotIn("Residual Sharpe", forecast_table(app, "Expected level (bp)"))
        click(app, "passage")
        app.number_input(key="rv_ou_passage_count").set_value(50)
        app.number_input(key="rv_ou_passage_steps").set_value(3)
        app.number_input(key="rv_ou_passage_target").set_value(2.)
        app.number_input(key="rv_ou_passage_stop").set_value(-2.).run()
        click(app, "run_passage")
        results = state["rv_ou_passage_result"]
        app.selectbox(key="rv_ou_passage_level").select("All levels").run()
        app.segmented_control(key="rv_ou_passage_view").set_value("Cumulative probability").run()
        self.assertEqual(len(app.echarts_chart(key="rv_ou_passage_plot").spec["series"]), 4)
        self.assertEqual(app.dataframe[0].value.Level.tolist(), ["Long-run mean", "Target", "Stop", "Zero residual"])
        self.assertEqual(len(app.dataframe[1].value.columns), 5)
        self.assertTrue(blocked(app, "rv_carry", "execution"))
        self.assertFalse({"spread", "bonds", "next_execution", "next_bonds"} & {w.key for w in app.button})
        with patch.object(diag, "stationarity", side_effect=AssertionError):
            app.segmented_control(key="analysis").set_value("PCA").run()
            self.assertEqual(state["page"], "bonds")
            for key, value in saved.items():
                self.assertIs(state[key], value)
            pd.testing.assert_series_equal(state["confirmed"]["weights"], weights)
            self.assertEqual(state["side"], "Short spread")
            self.assertNotIn("passage_result", state)
            app.segmented_control(key="analysis").set_value("Bond RV").run()
            self.assertEqual(state["page"], "passage")
            self.assertIs(state["rv_ou_passage_result"], results)
            self.assertEqual(state["rv_selected"], ["008"])
            self.assertEqual(state["rv_stationarity"], ["Pass"])
        click(app, "valuation_history")
        app.selectbox(key="rv_issue").select("001").run()
        self.assertIs(state["rv_ou_tests"], state["rv_analysis"]["tests"]["008"])
        self.assertIs(state["rv_ou_passage_result"], results)
        self.assertEqual(state["rv_selected"], ["008"])

    def test_confirmed_residual_trade(self):
        dates = pd.date_range("2023-08-04", periods=45, freq="W-FRI")
        app = self.open_bonds(self.quotes(dates))
        click(app, "next_curves")
        app.text_input(key="curve_knots").set_value("0, 2, 5, 7, 12").run()
        click(app, "curve_run")
        app.selectbox(key="curve_date").select(dates[-3]).run()
        click(app, "rv_open")
        state = app.session_state
        screen = app.dataframe(key="rv_table").value.set_index("Issue ID")
        cache = state["rv_analysis"]
        a, b = "003", "005"
        self.assertFalse(screen.loc[[a, b], "Stationarity"].eq("Pass").any())
        select_rows(app, "rv_table", [screen.index.get_loc(i) for i in (a, b)])
        click(app, "rv_view")
        app.selectbox(key="rv_issue").select(a).run()
        click(app, "rv_build")
        self.assertEqual(state["rv_ids"], [a, b])
        self.assertTrue(blocked(app, "rv_confirm", "diagnostics"))
        self.edit(app, "rv_edit_table", {0: {"Side": "Buy"}, 1: {"Side": "Sell"}})
        app.number_input(key="rv_edit_amount").set_value(100.).run()
        with patch.object(models, "fit_ou", side_effect=AssertionError):
            click(app, "rv_confirm")
            sample = state["rv_sample"]
            pd.testing.assert_series_equal(sample, cache["lines"][a] - cache["lines"][b], check_names=False)
            self.assertEqual(sample.index[-1], dates[-3])
            self.assertEqual(state["rv_ou_tests"]["label"], "Pass")
            self.assertTrue(blocked(app, "distributions", "execution"))
            click(app, "next_diagnostics")
            click(app, "next_estimation")
        click(app, "estimate")
        fit = state["rv_ou_fit"]
        self.assertEqual(fit, models.fit_ou(sample))
        click(app, "distributions")
        values, _ = models.conditional_distributions(fit, sample.iloc[-1], 2)
        summary = forecast_table(app, "Convergence estimate (USD)").iloc[0]
        self.assertAlmostEqual(summary["Residual Sharpe"], -values["change"][0] / values["sd"][0])
        self.assertAlmostEqual(summary["Convergence estimate (USD)"], -100 * values["change"][0])
        self.assertTrue(any(f"Intended exit {dates[-1]:%d %b %Y}" in c.value for c in app.caption))
        forecasts = forecast_table(app).set_index("Horizon")
        ratios = forecast_table(app, "Annualized residual Sharpe").set_index("Horizon")
        self.assertTrue(forecasts.index.equals(ratios.index))
        self.assertEqual(summary["Residual Sharpe"], ratios.at["2W", "Residual Sharpe"])
        self.assertEqual(summary["Expected level (bp)"], forecasts.at["2W", "Expected level"])
        click(app, "rv_carry")
        self.assertTrue(app.dataframe[-1].value["Net cash"].isna().all())
        click(app, "next_execution")
        app.number_input(key="rv_exit_target").set_value(float(sample.iloc[-1] - .1)).run()
        click(app, "rv_evaluate")
        self.assertEqual(len(app.dataframe[0].value), 2)
        self.assertEqual(len(app.echarts_chart(key="rv_cash_path").spec["series"]), 1)
        with patch.object(diag, "stationarity", side_effect=AssertionError), patch.object(models, "fit_ou", side_effect=AssertionError):
            click(app, "rv_trade")
            app.number_input(key="rv_edit_amount").set_value(200.).run()
            self.assertTrue(blocked(app, "diagnostics", "rv_carry", "execution"))
            for key in ("rv_position", "rv_exit_result", "rv_cash_rates"):
                self.assertNotIn(key, state)
            click(app, "rv_confirm")
            self.assertIs(state["rv_ou_fit"], fit)
            self.assertEqual(state["rv_position"]["scale"], 200)
        app.checkbox(key="rv_edit_equal").uncheck().run()
        self.edit(app, "rv_edit_table", {1: {"Target BPV": 75.}})
        with patch.object(diag, "stationarity", return_value=STATIONARY[::-1]), patch.object(models, "fit_ou", side_effect=AssertionError):
            click(app, "rv_confirm")
        self.assertEqual(state["rv_ou_tests"]["label"], "Fail")
        self.assertNotIn("rv_ou_fit", state)
        self.assertTrue(blocked(app, "diagnostics", "estimation", "execution"))
        click(app, "rich_cheap")
        select_rows(app, "rv_table", [screen.index.get_loc("008")])
        click(app, "rv_view")
        click(app, "rv_build")
        with patch.object(models, "fit_ou", side_effect=AssertionError), patch.object(diag, "stationarity", side_effect=AssertionError):
            for side, sign in (("Buy", 1), ("Sell", -1)):
                self.edit(app, "rv_edit_table", {0: {"Side": side, "Target BPV": 100.}})
                click(app, "rv_confirm")
                self.assertIs(state["rv_ou_fit"], cache["fits"]["008"])
                click(app, "distributions")
                summary = forecast_table(app, "Convergence estimate (USD)")
                self.assertAlmostEqual(summary.at[0, "Residual Sharpe"], sign * cache[2].at["008", "sharpe"])
                click(app, "rv_trade")

    def test_reference_and_snapshot(self):
        dates = pd.bdate_range("2024-03-04", periods=20)
        quotes = self.quotes(dates[-1:])
        quotes["amount_outstanding_bn"] = [5, 6, 2, 8, 4, 2, 3, 5]
        self.files["b.csv"] = quotes.to_csv(index=False).encode()
        i = np.arange(len(dates))
        self.files["rates.csv"] = pd.DataFrame(dict(Date=dates, DGS2=4 + np.sin(i), DGS5=3 + np.cos(i))).to_csv(
            index=False).encode()
        app = fresh()
        app.multiselect(key="pca_files").set_value(["rates.csv"]).run()
        state = app.session_state
        self.assertNotIn("panel", state)
        use_curve(app)
        click(app, "sources")
        basis = state["basis"]
        app.multiselect(key="curve_files").set_value(["b.csv"]).run()
        app.selectbox(key="curve_market").select("US Treasury").run()
        click(app, "next_curves")
        app.text_input(key="curve_knots").set_value("0, 2, 5, 7, 12").run()
        click(app, "curve_run")
        gap = state["curve_compare"][1][2]
        self.assertTrue(gap.iloc[:, 2:].isna().all().all())
        np.testing.assert_allclose(gap.iloc[0, :2], state["curve_rates"][0].iloc[0, :2].to_numpy() * 1e4 - basis["levels"].iloc[-1])
        app.selectbox(key="curve_method").select(curves.METHODS[1]).run()
        self.assertFalse(any(w.key == "curve_knots" for w in app.text_input))
        self.assertNotIn("curve_result", state)
        self.assertNotIn("curve_compare", state)
        app.selectbox(key="curve_method").select(curves.METHODS[0]).run()
        app.multiselect(key="curve_effects").set_value(["amount_outstanding_bn"]).run()
        app.selectbox(key="curve_loss").select(curves.LOSSES[3]).run()
        click(app, "curve_run")
        bonds = state["curve_result"]["history"][dates[-1]]["bonds"].set_index("issue_id")
        self.assertIs(state["basis"], basis)
        self.assertEqual(state["panel"]["origin"], "Reference rates")
        self.assertNotIn("curve_pca_source", [w.key for w in app.selectbox])
        with patch.object(diag, "stationarity", return_value=STATIONARY):
            confirm_portfolio(app, {"DGS2": 1., "DGS5": -1.})
        click(app, "bonds")
        legs, ids = ["DGS2", "DGS5"], ["002", "004"]
        for leg in legs:
            self.assertIsNone(app.selectbox(key="bond_fit_" + leg).value)
        self.assertEqual(app.number_input(key="bond_months").value, 2)
        self.assertTrue(app.selectbox(key="bond_fit_DGS2").disabled)
        app.number_input(key="bond_months").set_value(None).run()
        self.assertEqual(len(app.selectbox(key="bond_fit_DGS2").options), len(bonds))
        for leg in legs:
            app.selectbox(key="bond_fit_" + leg).select("002")
        app.run()
        self.assertFalse(any(w.key == "bond_scale_basis" for w in app.selectbox))
        click(app, "hedge")
        app.selectbox(key="side").select("Short spread").run()
        click(app, "bonds")
        app.number_input(key="bond_months").set_value(5).run()
        for leg, issue in zip(legs, ids):
            app.selectbox(key="bond_fit_" + leg).select(issue)
        state["bond_compare"] = True
        state["bond_history"] = True
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Only the entry valuation" in w.value for w in app.caption))
        shown = next(t.value for t in app.dataframe if "Yield residual (bp)" in t.value)
        self.assertAlmostEqual(shown.at[ids[0], "Yield residual (bp)"], bonds.at[ids[0], "spread_bp"])
        self.assertEqual(shown.at[ids[0], "Status"], bonds.at[ids[0], "status"])
        app.number_input(key="bond_scale_Money per synthetic bp").set_value(1000.).run()
        sized = next(t.value for t in app.dataframe if "BPV per 100" in t.value)
        np.testing.assert_allclose(sized["BPV per 100"], bonds.loc[ids, "bpv"])
        self.assertEqual(sized.Side.tolist(), ["Buy", "Sell"])
        app.number_input(key="bond_lot_002").set_value(1e9).run()
        self.assertTrue(any("002" in w.value for w in app.warning))
        self.assertFalse(any(w.key == "bond_horizon" for w in app.selectbox))
        app.number_input(key="bond_lot_002").set_value(None).run()
        app.selectbox(key="bond_horizon").select("Manual date").run()
        app.date_input(key="bond_date").set_value(date(2024, 4, 5)).run()
        details = next(t.value for t in app.dataframe if "Entry dirty" in t.value)
        np.testing.assert_allclose(details["Entry dirty"], bonds.loc[ids, "dirty_price"])
        self.assertFalse(any("Total carry" in w.value for w in app.markdown))
        app.number_input(key="bond_repo").set_value(0.).run()
        self.assertTrue(any("Total carry" in w.value for w in app.markdown))
        self.assertIs(state["basis"], basis)

        # Isolate the carry handoff using a known weekly fit on the confirmed portfolio.
        entry = state["confirmed"]["series"].iloc[-1]
        state["fit"] = dict(mu=entry - 10., k=.08, sigma=2., v=-25 * np.expm1(-.16))
        app.run()
        click(app, "passage")
        app.number_input(key="passage_count").set_value(1000)
        app.number_input(key="passage_target").set_value(entry - 5.).run()
        click(app, "run_passage")
        mean = app.dataframe[0].value.at[0, "Mean hitting time"]
        app.selectbox(key="passage_level").select(entry - 5.).run()
        self.assertAlmostEqual(float(app.metric[2].value), mean, places=4)
        click(app, "bonds")
        self.assertEqual(app.selectbox(key="bond_horizon").value, "Manual date")
        app.selectbox(key="bond_horizon").select("Mean hitting time").run()
        self.assertTrue(any(f"{mean:.5g} weeks, rounded up to 18 weeks" in w.value for w in app.caption))
        click(app, "passage")
        app.segmented_control(key="passage_grid").set_value(True).run()
        self.assertEqual(app.metric[2].value, "—")
        click(app, "bonds")
        holding = app.selectbox(key="bond_horizon")
        self.assertIsNone(holding.value)
        self.assertNotIn("Mean hitting time", holding.options)
        self.assertIn("90th percentile", holding.options)
        app.date_input(key="bond_latest").set_value(date(2027, 1, 1)).run()
        self.assertEqual(app.selectbox(key="bond_fit_DGS2").value, "002")
        self.assertIsNone(app.selectbox(key="bond_fit_DGS5").value)
        app.date_input(key="bond_latest").set_value(None).run()
        self.assertIsNone(app.selectbox(key="bond_fit_DGS5").value)
        click(app, "hedge")
        app.selectbox(key="side").select("Long spread").run()
        click(app, "bonds")
        self.assertIsNone(app.selectbox(key="bond_fit_DGS2").value)
        click(app, "curves")
        app.selectbox(key="curve_loss").select(curves.LOSSES[0]).run()
        click(app, "curve_run")
        click(app, "bonds")
        self.assertIsNone(state["bond_valuation_source"])
        self.assertIs(state["basis"], basis)
        state["curve_source"]["asof"] += pd.Timedelta(days=1)
        app.run()
        self.assertTrue(any("information cutoff" in w.value for w in app.caption))
        state["curve_source"]["asof"] = dates[-1]
        state["curve_result"]["history"][dates[-1]]["error"] = "Failed fit"
        app.run()
        self.assertTrue(any("No successful issue fit" in w.value for w in app.caption))

    def test_supplied_valuations_and_cash(self):
        dates = pd.bdate_range("2024-03-04", periods=20)
        i = np.arange(len(dates))
        self.files["rates.csv"] = pd.DataFrame(dict(Date=dates, DGS2=4 + np.sin(i), DGS5=3 + np.cos(i))).to_csv(
            index=False).encode()
        self.files["values.csv"] = (b"ID,Issuer,Currency,Quote,Maturity,Spread,BPV,Face,Dirty price,Repo rate %,Repo tenor\n"
                                    b"A,US,USD,2024-03-29,2026-03-29,2,.02,100,100,0,1W\n"
                                    b"B,US,USD,2024-03-29,2029-03-29,-3,.5,1000,101,-.25,ON")
        app = fresh()
        app.multiselect(key="pca_files").set_value(["rates.csv"]).run()
        use_curve(app)
        confirm_portfolio(app, {"DGS2": 1., "DGS5": -1.})
        click(app, "hedge")
        app.selectbox(key="side").select("Short spread").run()
        click(app, "bonds")
        app.multiselect(key="valuations_files").set_value(["values.csv"]).run()
        self.assertFalse(app.exception)
        app.selectbox(key="bond_fit_DGS2").select("A")
        app.selectbox(key="bond_fit_DGS5").select("B").run()
        app.number_input(key="bond_scale_Money per synthetic bp").set_value(10.).run()
        app.selectbox(key="bond_horizon").select("Manual date").run()
        app.date_input(key="bond_date").set_value(date(2024, 4, 5)).run()
        def details():
            return next(t.value for t in app.dataframe if "Entry dirty" in t.value).set_index("Issue")

        self.assertIsNone(app.number_input(key="bond_rate_B").value)
        self.assertEqual(details().at["A", "Repo (%)"], 0.)
        self.assertTrue(pd.isna(details().at["B", "Repo (%)"]))
        app.toggle(key="bond_cash_flat_B").set_value(True).run()
        self.assertEqual(details().at["B", "Repo (%)"], -.25)
        app.number_input(key="bond_repo").set_value(2.46).run()
        np.testing.assert_allclose(details()["Repo (%)"], 2.46)
        app.number_input(key="bond_rate_A").set_value(0.).run()
        np.testing.assert_allclose(details()["Repo (%)"], [0., 2.46])
        self.assertTrue(any("Effective repo (%)" in t.value for t in app.dataframe))
        app.selectbox(key="bond_funding_B").select("Signed funding").run()
        for issue in ("A", "B"):
            app.number_input(key=f"bond_cash_value_{issue}_Roll").set_value(101.)
            app.number_input(key=f"bond_cash_value_{issue}_Flows").set_value(0.)
        app.number_input(key="bond_cash_value_B_fund").set_value(-10.).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Total carry · +490.00 USD" in w.value for w in app.markdown))
        app.date_input(key="bond_date").set_value(date(2024, 4, 8)).run()
        self.assertIsNone(app.number_input(key="bond_cash_value_B_fund").value)
        self.assertIsNone(app.number_input(key="bond_cash_value_A_Roll").value)
        self.assertEqual(app.number_input(key="bond_rate_A").value, 0.)
        self.assertFalse(any("Total carry" in w.value for w in app.markdown))
        app.session_state["panel"]["nominal"] = False
        app.run()
        self.assertFalse(any(w.key == "valuations_files" for w in app.multiselect))
        self.assertTrue(any("nominal" in w.value for w in app.info))

    def test_mixed_valuation_units(self):
        day = pd.Timestamp("2024-01-03")
        header = "ID,Issuer,Currency,Quote,Maturity,Observed yield,Fitted yield,Coupon %,Repo rate %,Repo tenor,Published"
        book = Workbook()
        book.active.append(header.split(","))
        book.active.append(["A", "UST", "USD", "2024-01-03", "2030-01-31", .025, .0251, .03, .04, "ON", "2024-01-03"])
        for col in "FGHI":
            book.active[col + "2"].number_format = "0.00%"
        stream = BytesIO()
        book.save(stream)
        csv = (header + "\nA,US,USD,2024-01-03,2030-01-31,2.5,2.51,3,4,ON,2024-01-03\n"
               "B,US,USD,2024-01-03,2031-01-31,2.5,2.51,3,4,ON,2024-01-03\n"
               "A,US,USD,2024-01-03,2030-01-31,2.6,2.51,3,4,ON,2024-01-04")
        tables = {"e": data.read_table(stream.getvalue(), "e.xlsx"), "c": data.read_table(csv.encode(), "c.csv")}
        rows = data.issue_valuations(tables, "US Treasury", day, day)
        self.assertEqual(rows.issue_id.tolist(), ["A", "B"])
        np.testing.assert_allclose(rows.ytm, .025)
        np.testing.assert_allclose(rows.spread_bp, -1.)
        np.testing.assert_allclose(rows.coupon_pct, 3.)
        np.testing.assert_allclose(rows.repo_rate_pct, 4.)
        self.assertTrue(rows.repo_date.eq(day).all() and rows.repo_currency.eq("USD").all())
        self.assertEqual(rows.repo_source.tolist(), ["e", "c"])
        revised = data.issue_valuations(tables, "US Treasury", day, day + pd.Timedelta(days=1))
        self.assertAlmostEqual(revised.ytm.iloc[0], .026)
        tables["e"]["Maturity"] = "2030-02-01"
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            data.issue_valuations(tables, "US Treasury", day, day)

    def test_repo_tenor(self):
        start = pd.Timestamp("2024-01-05")
        self.assertTrue(pca.repo_matches("O/N", start, pd.Timestamp("2024-01-08"), "US Treasury"))
        end = start + pd.DateOffset(weeks=13)
        for tenor in ("13 weeks", "13W", "91D"):
            self.assertTrue(pca.repo_matches(tenor, start, end, "US Treasury"))
        for tenor in ("ON", "1M", None, "unknown"):
            self.assertFalse(pca.repo_matches(tenor, start, end, "US Treasury"))
    def test_parameter_history_without_bonds(self):
        self.files["p.csv"] = (b"Date,Beta0,Beta1,Beta2,Beta3,Tau1,Tau2\n"
                               b"2024-01-05,3,2,1,-1,1,2\n2024-01-12,4,0,1,0,1,2\n"
                               b"2024-01-19,4,1,2,0,1,2\n2024-01-26,3,1,2,0,1,2")
        app = fresh()
        app.multiselect(key="pca_files").set_value(["p.csv"]).run()
        app.date_input(key="pca_asof").set_value(date(2024, 1, 19)).run()
        click(app, "next_curves")
        self.assertFalse(any(b.key == "curve_run" for b in app.button))
        self.assertTrue(blocked(app, "rv_open"))
        self.assertNotIn("rich_cheap", [w.key for w in app.sidebar.button])
        click(app, "curve_use")
        panel = app.session_state["panel"]
        self.assertEqual(panel["origin"], "Fed GSW parameters")
        ref = app.session_state["references"][panel["origin"]]
        np.testing.assert_allclose(panel["levels"], ref["derived"])
        self.assertEqual(len(panel["later"]), 1)
        basis = app.session_state["basis"]
        self.files["p.csv"] = self.files["p.csv"].replace(b"26,3,", b"26,5,")
        app.run()
        self.assertIs(app.session_state["basis"], basis)
        self.assertFalse(panel["later"].equals(app.session_state["panel"]["later"]))

    def test_svensson_independent_of_reference_and_outputs(self):
        dates = pd.bdate_range("2016-01-04", periods=5)
        self.files["rates.csv"] = pd.DataFrame(dict(Date=dates[1:], DGS2=4., DGS5=3.)).to_csv(index=False).encode()
        self.files["fed.csv"] = (b"Date,Beta0,Beta1,Beta2,Beta3,Tau1,Tau2,SVENPY02\n"
                                 b"2016-01-08,4,0,1,0,1,2,5.25")
        prices = SvenssonChecks().prices()
        app = self.open_bonds(pd.concat([prices.assign(quote_date=d, settlement_date=d) for d in dates]))
        click(app, "next_curves")
        self.assertEqual(app.selectbox(key="curve_method").options, [
            "Cubic spline", "Exponential spline", "Monotone convex (US Treasury, from 6 Dec 2021)",
            "Svensson (Federal Reserve GSW, from 1980)"])
        app.selectbox(key="curve_method").select("Svensson").run()
        click(app, "curve_run")
        state = app.session_state
        fitted = state["curve_result"]
        last = fitted["history"][dates[-1]]
        params, prices = last["params"].copy(), last["bonds"].fitted_price.copy()
        rates = state["curve_rates"][0]
        with patch.object(curves, "fit", side_effect=AssertionError("unexpected recalibration")):
            app.multiselect(key="curve_years").set_value([2, 5, 8]).run()
            pd.testing.assert_frame_equal(state["curve_rates"][0][["2Y", "5Y"]], rates[["2Y", "5Y"]])
            for files in (["rates.csv"], ["fed.csv"], []):
                click(app, "sources")
                app.multiselect(key="pca_files").set_value(files).run()
                click(app, "next_curves")
                self.assertIs(state["curve_result"], fitted)
                np.testing.assert_array_equal(last["params"], params)
                pd.testing.assert_series_equal(last["bonds"].fitted_price, prices)
                if files == ["rates.csv"]:
                    app.selectbox(key="curve_date").select(dates[1]).run()
                    table = app.table[0].value
                    self.assertAlmostEqual(table.iloc[0]["Difference (bp)"], rates.iloc[1, 0] * 1e4 - 400)
                    app.selectbox(key="curve_date").select(dates[0]).run()
                    self.assertTrue(any("No matching external" in w.value for w in app.warning))
                    app.selectbox(key="curve_date").select(dates[-1]).run()
                if files == ["fed.csv"]:
                    table = app.table[0].value
                    self.assertEqual(table["External source"].tolist(), ["Published quote", "Derived", "Derived"])
                    self.assertEqual(table.iloc[0]["External par yield (%)"], 5.25)

    def test_select_curve_history_and_inspect_residuals(self):
        dates = pd.bdate_range("2024-03-04", periods=15)
        self.files["zero.csv"] = pd.DataFrame(dict(Date=dates, SVENY02=3 + np.sin(np.arange(15)),
                                                   SVENY05=4 + np.cos(np.arange(15)))).to_csv(index=False).encode()
        app = self.open_bonds(self.quotes(dates))
        app.multiselect(key="pca_files").set_value(["zero.csv"]).run()
        click(app, "next_curves")
        state = app.session_state
        self.assertEqual([c.key for c in app.echarts_chart], ["market_yields"])
        app.text_input(key="curve_knots").set_value("0, 2, 5, 7, 12").run()
        click(app, "curve_run")
        self.assertIsNone(app.selectbox(key="curve_pca_source").value)
        self.assertTrue(blocked(app, "curve_use"))
        last = state["curve_result"]["history"][dates[-1]]
        par = state["curve_rates"][0]
        table = app.table[0].value
        self.assertTrue(table["External zero-coupon yield (%)"].iloc[2:].isna().all())
        zero = curves.zero_rate(last["spline"], np.array([2., 5., 7., 10.]))
        np.testing.assert_allclose(table["Fitted zero-coupon yield (%)"], zero * 100)
        graph = app.echarts_chart(key="curve_yields")
        self.assertEqual(graph.spec["xAxis"]["type"], "value")
        self.assertEqual(graph.spec["yAxis"]["name"], "Zero-coupon yield (%)")
        np.testing.assert_array_equal(plotted(graph).Years, [2, 5, 7, 10])
        with patch.object(curves, "fit", side_effect=AssertionError("unexpected recalibration")):
            self.assertNotIn("Comparison details", [e.label for e in app.expander])
            gap = state["curve_compare"][1][2].iloc[4::5, :2]
            mean = np.abs(gap.to_numpy()).mean()
            self.assertIn(f"Mean absolute difference · {mean:.2f} bp · 3 common dates", [c.value for c in app.caption])
            app.selectbox(key="curve_pca_source").select("Bond curve").run()
            click(app, "curve_use")
            basis = state["basis"]
            np.testing.assert_allclose(basis["levels"], par.iloc[4::5] * 1e4)
            click(app, "curves")
            self.assertEqual(app.selectbox(key="curve_pca_source").value, "Bond curve")
            app.segmented_control(key="curve_view").set_value("Residuals").run()
            self.assertEqual([c.key for c in app.echarts_chart], ["curve_residual"])
            self.assertEqual(app.echarts_chart[0].spec["yAxis"]["name"], "Price residual (USD)")
            app.segmented_control(key="curve_unit").set_value("Basis points").run()
            self.assertEqual([c.key for c in app.echarts_chart], ["curve_residual_bp"])
            self.assertEqual(app.echarts_chart[0].spec["yAxis"]["name"], "Price residual (bp)")
            points = app.echarts_chart[0].spec["series"][0]["data"]
            np.testing.assert_allclose([p["value"][1] for p in points], last["bonds"].residual / last["bonds"].bpv)
            self.assertNotIn("Valuation history", [e.label for e in app.expander])
            state["curve_valuations"] = True
            app.run()
            self.assertEqual([c.key for c in app.echarts_chart], ["curve_residual_bp"])
            table = next(t.value for t in app.dataframe if "Yield residual (bp)" in t.value)
            self.assertIn("Status", table)
            np.testing.assert_array_equal(table["Yield residual (bp)"], last["bonds"].spread_bp)
            np.testing.assert_array_equal(table["Price residual (USD)"], last["bonds"].residual)
            np.testing.assert_array_equal(table["Price residual (bp)"], last["bonds"].residual_bp)
            app.segmented_control(key="curve_view").set_value("Bond yields").run()
            self.assertEqual([c.key for c in app.echarts_chart], ["market_yields"])
            self.assertIs(state["basis"], basis)
        click(app, "curve_run")
        self.assertNotIn("basis", state)
        self.assertEqual(app.segmented_control(key="curve_view").value, "Fitted curve")
        # A session left open across an upgrade must discard a retired estimator.
        state["curve_result"]["settings"] = (0, (), (), None, "Retired method")
        app.run()
        self.assertFalse(app.exception)
        self.assertNotIn("curve_result", state)
        self.assertEqual([c.key for c in app.echarts_chart], ["market_yields"])

    def test_changed_fit_requires_confirmation(self):
        app = self.open_bonds(self.quotes(pd.bdate_range("2024-03-04", periods=18)))
        click(app, "next_curves")
        app.text_input(key="curve_knots").set_value("0, 2, 5, 7, 12").run()
        click(app, "curve_run")
        click(app, "curve_use")
        state = app.session_state
        before = state["basis"]
        click(app, "curves")
        app.selectbox(key="curve_loss").select(curves.LOSSES[3]).run()
        self.assertNotIn("curve_result", state)
        self.assertNotIn("basis", state)
        click(app, "curve_run")
        self.assertNotIn("basis", state)
        click(app, "curve_use")
        self.assertIsNot(before, state["basis"])

    def test_same_pca_and_portfolio(self):
        dates = pd.bdate_range("2024-03-04", periods=28)
        cutoff = dates[22]  # Wednesday, with two more quotes that week.
        quotes = self.quotes(dates)
        quotes["deliverable_jun24"] = 0
        quotes["issue_date"] = "2024-01-15"
        right = self.open_bonds(quotes)
        right.date_input(key="pca_asof").set_value(cutoff.date()).run()
        click(right, "next_curves")
        right.text_input(key="curve_knots").set_value("0, 2, 5, 7, 12").run()
        click(right, "curve_run")
        state = right.session_state
        fitted = state["curve_result"]
        rates = state["curve_rates"][0]
        self.files["par.csv"] = rates.to_csv().encode()
        left = fresh()
        left.multiselect(key="pca_files").set_value(["par.csv"]).run()
        left.text_input(key="pca_currency").set_value("USD")
        left.selectbox(key="pca_unit").select("decimal").run()
        left.date_input(key="pca_asof").set_value(cutoff.date()).run()
        with patch.object(curves, "fit", side_effect=AssertionError("unexpected recalibration")):
            for weekly, mode in [(True, "Levels"), (True, "Changes"), (False, "Levels"), (False, "Changes")]:
                with self.subTest(weekly=weekly, mode=mode):
                    for app in (left, right):
                        if app.title[0].value != "Sources":
                            click(app, "sources")
                        app.checkbox(key="pca_weekly").set_value(weekly)
                        app.selectbox(key="pca_mode").select(mode).run()
                        use_curve(app)
                    self.assertIs(fitted, state["curve_result"])
                    self.assertEqual(right.title[0].value, "Individual Series")
                    self.assertEqual(right.subheader[0].value, "Constant-maturity par yields")
                    panel, basis = state["panel"], state["basis"]
                    self.assertEqual(panel["levels"].index[-1], cutoff)
                    self.assertEqual(len(panel["levels"]), 5 if weekly else 23)
                    self.assertTrue(panel["later"].empty)
                    for key in ("levels", "later"):
                        pd.testing.assert_frame_equal(panel[key], left.session_state["panel"][key], check_names=False)
                    other = left.session_state["basis"]
                    self.assertEqual(len(basis["x"]), len(panel["levels"]) - (mode == "Changes"))
                    for key in ("x", "cov", "values", "loadings", "scores"):
                        np.testing.assert_allclose(basis[key], other[key], atol=1e-9)
                    legs = ["2Y", "5Y", "10Y"]
                    def position(b):
                        w = pca.hedge(b, legs, "5Y", -1, "PC3")
                        return pca.project(b["levels"], b["center"], w)
                    pd.testing.assert_series_equal(position(basis), position(other), check_names=False)
            click(right, "curves")
            right.selectbox(key="curve_date").select(dates[0]).run()
            self.assertIs(state["basis"], basis)
            self.assertIs(state["curve_result"], fitted)
        confirm_portfolio(right, {"2Y": 1., "5Y": -1.})
        confirmed = state["confirmed"]
        later = panel["later"].copy()
        quotes.loc[quotes.quote_date > cutoff, "dirty_price"] += .25
        quotes.loc[quotes.quote_date > cutoff, "deliverable_jun24"] = 1
        quotes.loc[quotes.quote_date > cutoff, "deliverable_sep24"] = "1"
        quotes.loc[quotes.quote_date > cutoff, "issue_date"] = "2024-04-04"
        new = quotes.iloc[[-1]].assign(issue_id="009", issue_date="2024-04-09")
        quotes = pd.concat([quotes, new], ignore_index=True)
        self.files["b.csv"] = quotes.to_csv(index=False).encode()
        right.run()
        self.assertFalse(right.exception)
        self.assertIs(state["confirmed"], confirmed)
        self.assertIs(state["basis"], basis)
        self.assertTrue(later.equals(state["panel"]["later"]))
        click(right, "sources")
        with patch.object(curves, "fit", side_effect=AssertionError("unexpected recalibration")):
            click(right, "next_curves")
            right.multiselect(key="curve_years").set_value([2, 5]).run()
            self.assertIs(state["curve_result"], fitted)
            self.assertNotIn("confirmed", state)
            click(right, "curve_use")
            self.assertEqual(list(state["panel"]["later"]), ["2Y", "5Y"])
        quotes.loc[0, "dirty_price"] += .25
        self.files["b.csv"] = quotes.to_csv(index=False).encode()
        right.run()
        for key in ("panel", "basis", "confirmed", "tests", "curve_result"):
            self.assertNotIn(key, state)


class SourceReaderChecks(unittest.TestCase):
    def test_delimited_layouts_preserve_source_locations(self):
        raw = ("Daily quotes\n\nQuote;Annual;Clean\ndate;coupon;price\n"
               "07.12.2012;3,50;110,735\nbad;;n/a\nSource: vendor\n").encode("utf-16")
        frame = data.read_table(raw, "prices.txt")
        self.assertEqual(list(frame), ["Quote date", "Annual coupon", "Clean price"])
        self.assertEqual(frame.index.tolist(), [5, 6])
        self.assertEqual(frame.loc[5, "Clean price"], "110,735")
        self.assertEqual(frame.loc[6].tolist(), ["bad", "", "n/a"])
        self.assertEqual([frame.attrs[k] for k in ("title", "header", "delimiter", "blanks", "footer")],
                         ["Daily quotes", 4, ";", 1, 1])
        raw = "Document\nKennung\tFälligkeit\n001\t04.01.2016".encode("cp1252")
        frame = data.read_table(raw, "terms.tsv", header=2, delimiter="\t")
        self.assertEqual(frame.loc[3, "Kennung"], "001")
        self.assertIn("Fälligkeit", frame)
        raw = b"000000001,NOTE,0.02625,05/03/2030,99,100,101"
        frame = data.read_table(raw, "daily.csv")
        self.assertEqual(frame.attrs["header"], 0)
        self.assertEqual(frame.loc[1, "Column 1"], "000000001")
        pd.testing.assert_frame_equal(data.read_table(raw, "daily.csv", header=0), frame)
        padded = b'Notes\nDate,ID\nExtra heading\n2024-01-03,001\n"Notes\ncontinued"\n'
        part = data.read_table(padded, "table.csv", header=2, first=4, last=4)
        self.assertEqual(part.ID.to_dict(), {4: "001"})
        for first, last in [(2, 4), (4, 3)]:
            with self.assertRaisesRegex(ValueError, "one-based"):
                data.read_table(padded, "table.csv", header=2, first=first, last=last)

    def test_excel_cells_and_sheets(self):
        book = Workbook()
        book.active.title = "Notes"
        book.active.append(["Date", 1])
        book.active["B1"].number_format = "000"
        book.active.append([date(2012, 12, 7), 99])
        sheet = book.create_sheet("07.12.2012")
        sheet.append([date(2012, 12, 7)])
        sheet.append(["ISIN", None, None, "Maturity", "Coupon", "Price", "Other"])
        sheet.merge_cells("A2:C2")
        sheet.append(["DE", 113529, 1, date(2016, 1, 4), .035, 110.735, "=1+2"])
        sheet["B3"].number_format = "000000000"
        sheet["E3"].number_format = "0.00%"
        sheet.append(["Notes: nominal securities"])
        content = BytesIO()
        book.save(content)
        self.assertEqual(data.sheet_names(content.getvalue()), ["Notes", "07.12.2012"])
        wide = data.read_table(content.getvalue(), "quotes.xlsx", "Notes", header=1, first=2)
        self.assertEqual(list(wide), ["Date", "001"])
        frame = data.read_table(content.getvalue(), "quotes.xlsx", sheet.title)
        self.assertEqual(frame.attrs["title"], "2012-12-07")
        self.assertEqual(frame.attrs["percent"], ["Coupon"])
        self.assertIn("Price", frame.attrs["numeric"])
        self.assertEqual(frame.loc[3].tolist(), ["DE", "000113529", "1", "2016-01-04", "0.035",
                                                "110.735", data.UNCACHED])
        with self.assertRaises(ValueError):
            data.sheet_names(b"broken")

    def test_data_directory(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ):
            os.environ.pop("RV_DATA_DIR", None)
            repo = Path(tmp) / "checkout"
            local, shared = repo / "data", Path(tmp) / "data"
            self.assertEqual(data._data_dir(repo), local)
            (shared / "raw").mkdir(parents=True)
            self.assertEqual(data._data_dir(repo), shared)
            (local / "raw").mkdir(parents=True)
            self.assertEqual(data._data_dir(repo), local)
            os.environ["RV_DATA_DIR"] = str(shared)
            self.assertEqual(data._data_dir(repo), shared)

    def test_route_files_and_legacy_paths(self):
        with TemporaryDirectory() as tmp, patch.object(data, "RAW_DIR", Path(tmp)):
            market = "market_series/us/daily/quotes.csv"
            bonds = "bond_data/us/quotes.csv"
            for name in (market, bonds, "bond_data/terms.XLSX", "quotes.csv", "market_series/notes.md"):
                path = data.RAW_DIR / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(name.encode())
            self.assertEqual(data.local_files(), [market, "quotes.csv"])
            self.assertEqual(data.local_files("bond_data"), ["bond_data/terms.XLSX", bonds, "quotes.csv"])
            for name in (market, bonds, "quotes.csv"):
                self.assertEqual(data.read_local(name), name.encode())

    def test_local_file_restrictions(self):
        for name in ("../file.xlsx", "market_series/../file.csv", "/file.csv", "test.xlsm", "test.xlsx:x.txt"):
            with self.assertRaises(ValueError):
                data.read_local(name)


class ExecutionChecks(unittest.TestCase):
    def test_pathwise_costs_exits_and_scaling(self):
        paths = np.array([[10., 8., 11., 13., 0.], [10., 7., 8., 10., 17.],
                          [10., 10., 10., 10., 10.], [10., 11., 9., 8., 12.]])
        for side in (1, -1):
            rules = [dict(target=None, stop=None, moving=False, scaled=False),
                     dict(target=12*side, stop=7*side, moving=False, scaled=True)]
            change = paths[:, -1] - paths[:, 0]
            hold = execution._account(side*paths, rules[:1], np.zeros(4), side, 1.5, 0., 0.)
            np.testing.assert_allclose(hold["pnl"][0], change)
            result = execution._account(side*paths, rules, np.zeros(4), side, 1.5, .2, .1)
            np.testing.assert_allclose(result["pnl"][0], change + 4*.2 - 2*.1)
            # Path 1 holds 1, 1.5, 0.5 units, exits at 13 and stays flat on the last move.
            np.testing.assert_allclose(result["pnl"][1], [3.8, -3., .6, 5.])
            np.testing.assert_allclose(result["drawdown"][1], [1.95, 3., .1, 2.2])
            np.testing.assert_array_equal(result["turnover"][1], [3., 2., 2., 4.])
            np.testing.assert_array_equal(result["peak"][1], [1.5, 1., 1., 1.5])
            np.testing.assert_array_equal(result["event"][1], [1, -1, 0, 1])
            np.testing.assert_array_equal(result["holding"][1], [3, 1, 4, 4])
        moving = dict(target=12., stop=None, moving=True, scaled=False)
        out = execution._account(np.array([[10., 11., 10.8, 15.]]), [moving], [9., 10.9, 11.], 1, 2, 0., 0.)
        self.assertAlmostEqual(out["pnl"][0, 0], .8)
        self.assertEqual(out["event"][0, 0], -1)

    def test_same_paths_for_forecast_passage_and_execution(self):
        series, fit, n, h = [12.35], ModelChecks.book_fit(365), 4000, 10
        paths = next(models.path_batches(series, fit, h, n))
        pnl = series[0] - paths[:, -1]
        hits = models.monitored_passages(series, fit, [7., 8.35, 16.35], h, n)["times"]
        for target, stop in ((7., None), (7., 16.35), (8.35, 16.35)):
            with patch.object(execution, "_account", wraps=execution._account) as account:
                result = execution.evaluate(series, fit, h, 365, -1, simulations=n, target=target,
                                            stop_type="Fixed level" if stop else "No stop", stop=stop,
                                            size_rule="One unit")
            account.assert_called_once()
            np.testing.assert_array_equal(account.call_args.args[0], paths)
            self.assertEqual([r["rule"] for r in result["rows"]], ["Your plan", "Hold to horizon"])
            plan, hold = result["rows"]
            self.assertEqual((plan["target"], plan["stop"]), (target, stop))
            np.testing.assert_allclose([hold["mean"], hold["sd"]], [pnl.mean(), pnl.std(ddof=1)])
            self.assertLess(abs(hold["mean"] - (series[0] - result["mean"][-1])), 5 * hold["se"])
            self.assertAlmostEqual(hold["sd"], result["sd"][-1], delta=.06 * result["sd"][-1])
            if stop is None:
                self.assertEqual(plan["target_first"], (hits[target] <= h).mean())
            else:
                t, s = hits[target], hits[stop]
                self.assertEqual(plan["target_first"], (t < s).mean())
                self.assertEqual(plan["stop_first"], (s < t).mean())
                self.assertEqual(plan["time_exit"], (np.minimum(t, s) > h).mean())

    def test_execution_units_and_common_costs(self):
        def evaluate(scale):
            series = np.array([-.4, -.5]) * scale
            fit = dict(mu=.5*scale, k=-np.log(.75), v=.04*scale**2)
            result = execution.evaluate(series, fit, 12, 252, 1, target=.1*scale, stop=-.9*scale,
                                        stop_type="Fixed level", size_rule="Capped scaling", cap=1.5,
                                        carry=.21*scale, cost=.02*scale, simulations=500)
            plan, hold = result["rows"]
            self.assertTrue(plan["scaled"])
            self.assertLessEqual(plan["peak"], 1.5)
            paths = next(models.path_batches(series, fit, 12, 500))
            pnl = paths[:, -1] - series[-1] + scale * (.21*12/252 - 2*.02)
            np.testing.assert_allclose([hold["mean"], hold["sd"]], [pnl.mean(), pnl.std(ddof=1)])
            return plan, hold

        for a, b in zip(evaluate(1.), evaluate(100.)):
            for key in ("ratio", "loss", "target_first", "stop_first", "time_exit", "peak", "turnover"):
                self.assertAlmostEqual(a[key], b[key])
            for key in ("mean", "sd", "drawdown"):
                self.assertAlmostEqual(100*a[key], b[key])

    def test_exact_moving_stop(self):
        plan = dict(stop_type="Moving 2 SD band", size_rule="One unit", simulations=4)
        market = np.array([[0., -.2, 1.], [0., .9, .3], [0., .6, 1.4], [0., 1.2, 1.6]])
        for side in (-1, 1):
            fit = dict(mu=side, k=np.log(2), v=.04)
            with patch.object(models, "path_batches", return_value=[side * market]) as paths:
                result = execution.evaluate([0.], fit, 2, 252, side, **plan)
                paths.assert_called_once()
            mean = side * np.array([.5, .75])
            np.testing.assert_allclose(result["mean"], mean)
            np.testing.assert_allclose(result["band"], mean - 2*side*np.sqrt([.04, .05]))
            trade, hold = result["rows"]
            self.assertEqual((trade["stop_first"], hold["stop_first"]), (.5, 0.))
            with patch.object(models, "path_batches", side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError, "crosses the target"):
                    execution.evaluate([0.], fit, 2, 252, side, target=.3*side, **plan)

    def test_hold_alone_and_drawdown(self):
        fit = dict(mu=1., k=.1, v=.2)
        # Summing the successive changes would give slightly different final P&Ls.
        paths = np.array([[0., -2., .2], [0., .5, .2]])
        for side in (-1, 1):
            with patch.object(models, "path_batches", return_value=[side * paths]) as market:
                result = execution.evaluate([0.], fit, 2, 252, side, stop_type="No stop", size_rule="One unit",
                                            simulations=2, limit=1., tolerance=.25)
            market.assert_called_once()
            row, = result["rows"]
            self.assertEqual((row["mean"], row["ratio"], row["time_exit"]), (.2, None, 1.))
            self.assertEqual((row["breach"], row["status"]), (.5, "Drawdown limit exceeded"))
            with patch.object(models, "path_batches", return_value=[side * paths]):
                result = execution.evaluate([0.], fit, 2, 252, side, stop_type="Fixed level", stop=-side,
                                            size_rule="One unit", simulations=2)
            trade, hold = result["rows"]
            self.assertEqual((trade["mean"], trade["stop_first"]), (-.9, .5))
            self.assertEqual(hold["status"], "Undefined ratio")

    def test_invalid_plans_do_not_simulate(self):
        settings = dict(direction=1, steps=2, stop_type="No stop", size_rule="One unit")
        invalid = [dict(direction=None), dict(stop_type=None), dict(size_rule=None), dict(steps=0), dict(steps=.5),
                   dict(target=0.), dict(target=-1.), dict(direction=-1, target=1.), dict(stop=1.),
                   dict(stop_type="Fixed level"), dict(stop_type="Moving 2 SD band", stop=-1.),
                   dict(stop_type="Fixed level", stop=0.), dict(stop_type="Fixed level", stop=1.),
                   dict(direction=-1, stop_type="Fixed level", stop=-1.), dict(target=np.inf),
                   dict(size_rule="Capped scaling", cap=2.), dict(size_rule="Capped scaling", target=1.),
                   dict(size_rule="Capped scaling", target=1., cap=.9)]
        with patch.object(models, "path_batches", side_effect=AssertionError):
            for bad in invalid:
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    execution.evaluate([0.], {}, periods=252, **(settings | bad))


class PCADataChecks(unittest.TestCase):
    def test_short_period_preserves_sampling_and_resets_base(self):
        files = ["EUR_CHF.csv", "EUR_GBP.csv"]
        if not all((data.RAW_DIR / name).is_file() for name in files):
            self.skipTest("Local FX data unavailable")
        app = fresh()
        app.selectbox(key="pca_market").select("FX").run()
        app.multiselect(key="pca_files").set_value(files).run()
        app.selectbox(key="pca_unit").select("decimal").run()
        app.date_input(key="pca_start").set_value(date(2023, 4, 1))
        app.date_input(key="pca_asof").set_value(date(2024, 12, 31))
        app.checkbox(key="pca_rebase").check().run()
        app.date_input(key="pca_start").set_value(date(2024, 12, 20)).run()
        panel = app.session_state["panel"]
        self.assertEqual(panel["base"], pd.Timestamp("2024-12-20"))
        self.assertEqual(app.selectbox(key="pca_base").options, ["2024-12-20", "2024-12-27", "2024-12-31"])
        np.testing.assert_allclose(panel["levels"].iloc[0], 1)
        click(app, "structure")
        self.assertEqual(app.dataframe[0].value.columns[1], "Eigenvalue")
        self.assertEqual(list(app.dataframe[1].value.index), list(panel["levels"]))
        click(app, "sources")
        app.date_input(key="pca_start").set_value(date(2024, 12, 30)).run()
        self.assertNotIn("panel", app.session_state)
        self.assertTrue(blocked(app, "structure", "spread"))

    def test_selected_columns_and_edits_survive_navigation(self):
        csv = (b"date,DGS10,DGS7,DGS2\n2024-01-01,4,1,1\n2024-01-08,4.1,2,2"
               b"\n2024-01-15,4.3,1,1\n2024-01-22,4.2,3,3")
        with (patch.object(data, "local_files", return_value=["curve.csv"]),
              patch.object(data, "read_local", return_value=csv) as read):
            app = fresh()
            self.assertNotIn("construction", [w.key for w in app.radio])
            app.multiselect(key="pca_files").set_value(["curve.csv"]).run()
            self.assertIn("Duplicate series", app.warning[0].value)
            app.multiselect(key="pca_columns").set_value(["DGS10", "DGS7"]).run()
            self.assertNotIn("pca_frequency", [w.key for w in app.selectbox])
            self.assertNotIn("Edit instruments", [e.label for e in app.expander])
            editor = next(w.key for w in app.data_editor if w.key.startswith("pca_meta_"))
            app.session_state[editor] = {"edited_rows": {1: {"Label": "Seven", "Unit": "bp"}},
                                         "added_rows": [], "deleted_rows": []}
            app.run()
            panel = app.session_state["references"]["Reference rates"]["panel"]
            self.assertEqual(panel["frequency"], "Weekly")
            np.testing.assert_array_equal(panel["levels"].iloc[0], [1, 400])
            self.assertEqual(list(panel["levels"]), ["Seven", "DGS10"])
            self.assertEqual(list(panel["meta"].Maturity), [7, 10])
            self.assertEqual(list(panel["meta"].Unit), ["bp", "%"])
            self.assertEqual(panel["unit"], "bp")
            for selection in (["DGS7", "DGS10", "DGS2"], ["DGS10", "DGS7"]):
                app.multiselect(key="pca_columns").set_value(selection).run()
                self.assertEqual(app.session_state["references"]["Reference rates"]["panel"]["meta"].loc["Seven", "Unit"], "bp")
            use_curve(app)
            click(app, "sources")
            self.assertEqual(app.session_state["panel"]["identity"], panel["identity"])
            app.selectbox(key="pca_unit").select("bp").run()
            np.testing.assert_array_equal(app.session_state["references"]["Reference rates"]["panel"]["levels"].iloc[0], [1, 4])
            read.return_value = csv.replace(b"DGS7", b"DGS5")
            app.run()
            self.assertIn("DGS7", app.warning[0].value)
            self.assertNotIn("panel", app.session_state)

    def test_gap_override_belongs_to_the_observation_schedule(self):
        csv = (b"date,DGS2,DGS5\n2024-01-01,4,1\n2024-01-08,4.1,2"
               b"\n2024-01-15,4.3,1\n2024-01-29,4.2,3")
        with (patch.object(data, "local_files", return_value=["curve.csv"]),
              patch.object(data, "read_local", return_value=csv) as read):
            app = fresh()
            app.multiselect(key="pca_files").set_value(["curve.csv"]).run()
            use_curve(app)
            click(app, "factors")
            descriptive = app.dataframe[0].value
            self.assertEqual(list(descriptive), ["Current (bp)", "Std. dev. (bp)", "Z-score"])
            self.assertIn("three observations", app.info[0].value)
            self.assertFalse(app.number_input)
            click(app, "sources")
            app.checkbox(key="pca_equal_time").check().run()
            self.assertTrue(app.session_state["panel"]["equal_time"])
            click(app, "factors")
            summary = app.dataframe[0].value
            self.assertIn("Half-life (observations)", summary)
            pd.testing.assert_frame_equal(summary[descriptive.columns], descriptive)
            click(app, "sources")
            read.return_value = csv.replace(b"2024-01-29", b"2024-01-22")
            app.run()
            self.assertNotIn("pca_equal_time", [w.key for w in app.checkbox])
            self.assertFalse(app.session_state["references"]["Reference rates"]["panel"]["equal_time"])
            read.return_value = csv
            app.run()
            self.assertFalse(app.checkbox(key="pca_equal_time").value)

            # Two dates identify one factor and leave the observation frequency unknown.
            read.return_value = b"\n".join(csv.splitlines()[:3])
            app.run()
            use_curve(app)
            self.assertFalse(app.session_state["panel"]["frequency"])
            click(app, "factors")
            self.assertEqual(app.dataframe[0].value.shape, (1, 3))
            self.assertFalse(app.number_input)
            click(app, "next_idea")
            self.assertEqual(list(app.dataframe[0].value), ["Z-score", "View"])
            self.assertIsNone(app.selectbox(key="pc_view").value)

    def test_trade_idea_with_tied_factors_and_unavailable_ou(self):
        levels = TIED_LEVELS.set_axis(["DGS2", "DGS5", "DGS7"], axis=1)
        levels.index = pd.date_range("2024-01-05", periods=4, freq="W-FRI", name="date")
        with (patch.object(data, "local_files", return_value=["quotes.csv"]),
              patch.object(data, "read_local", return_value=levels.to_csv().encode())):
            app = fresh()
            app.selectbox(key="pca_market").select("Other").run()
            app.multiselect(key="pca_files").set_value(["quotes.csv"]).run()
            click(app, "idea")
            self.assertEqual(app.selectbox(key="pc_view").options, ["Factor 3", "Existing portfolio"])
            table = app.dataframe[0].value
            self.assertEqual(list(table.index), ["Factor 3"])
            self.assertTrue(pd.isna(table.at["Factor 3", "Half-life (weeks)"]))
            app.selectbox(key="pc_view").select("PC3").run()
            app.selectbox(key="pc_direction").select("Increase").run()
            chart = app.echarts_chart(key="pc_idea_chart")
            self.assertEqual(chart.spec["yAxis"]["name"], "Quote change (percentage points)")
            self.assertEqual(list(plotted(chart).iloc[:, 0]), list(levels))
            self.assertEqual(len(app.dataframe), 1)
            self.assertEqual(app.button(key="next_maturities").label, "Asset Selection")
            click(app, "next_maturities")
            self.assertFalse(app.dataframe)
            app.multiselect(key="pc_legs").set_value(list(levels)).run()
            click(app, "next_hedge")
            self.assertIsNone(app.selectbox(key="pc_anchor").value)
            app.selectbox(key="pc_anchor").select("DGS7").run()
            app.number_input(key="pc_size").set_value(-2.).run()
            self.assertEqual(list(app.dataframe[0].value), ["Instrument", "Quote coefficient"])
            self.assertIn(r"P_t = -2\tilde q_{\text{DGS7},t}", app.latex[0].value)
            self.assertIn("expressed in %", app.caption[-1].value)
            click(app, "next_exposure")
            self.assertEqual(list(app.dataframe[1].value), ["Factor", "PCA-neutral R²", "Parallel-neutral R²"])
            self.assertEqual(app.dataframe[1].value.Factor.tolist(), ["Factor 3"])
            self.assertEqual(len(app.echarts_chart), 3)

            click(app, "sources")
            app.selectbox(key="pca_market").select("Yield curve").run()
            use_curve(app)
            click(app, "idea")
            app.selectbox(key="pc_view").select("PC3").run()
            app.selectbox(key="pc_direction").select("Increase").run()
            yields = app.dataframe[1].value
            self.assertEqual(yields["Bond price"].tolist(), ["—", "—", "↓"])
            np.testing.assert_array_equal(yields["Yield change"].iloc[:2], [0, 0])

    def test_alignment_cutoff_and_units(self):
        x = b"date,x\n2024-01-04,4.18\n2024-01-05,4.2\n2024-01-10,-.01\n2024-01-12,5"
        y = b"date,y\n2024-01-04,.0418\n2024-01-10,.0421\n2024-01-12,.05"
        raw = b"date,x,y\n2024-01-04,4.18,.0418\n2024-01-05,4.2,\n2024-01-10,-.01,.0421\n2024-01-12,5,.05"
        cutoff = pd.Timestamp("2024-01-10")
        wide = data.parse_csv(raw, "curve.csv")
        series = {k: data.asof_quotes(wide, i, None, cutoff)[0] for i, k in wide.labels.items()}
        separate = {k: data.asof_quotes(data.parse_csv(b, k + ".csv"), 1, None, cutoff)[0]
                    for k, b in {"x": x, "y": y}.items()}
        levels = data.common_quotes(series, True)
        pd.testing.assert_frame_equal(levels, data.common_quotes(separate, True))
        self.assertEqual(list(levels.index.day), [4, 10])
        meta = pd.DataFrame({"Unit": ["%", "decimal"]}, index=["x", "y"])
        bp, _, _, unit = data.transform(levels, levels.iloc[:0], meta, "Yield curve")
        self.assertEqual(unit, "bp")
        np.testing.assert_array_equal(bp, [[418, 418], [-1, 421]])
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            data.transform(levels, levels.iloc[:0], meta, "Other")
        with self.assertRaisesRegex(ValueError, "missing column"):
            data.asof_quotes(wide, 4, "%", cutoff)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            data.asof_quotes(data.parse_csv(x + b"\n2024-01-04,0", "x.csv"), 1, "%", cutoff)

    def test_publication_timing_and_weekly_gaps(self):
        raw = (b"date,publication_date,v\n2024-01-01,2024-01-02,1\n2024-01-08,2024-02-01,9"
               b"\n2024-01-15,2024-01-16,3\n2024-01-22,2024-01-23,5")
        def dated(content):
            return data.asof_quotes(data.parse_csv(content, "v.csv"), 2, None, pd.Timestamp("2024-01-24"))
        eligible, _, _ = dated(raw)
        changed, later, _ = dated(raw + b"\n2024-01-26,2024-01-26,55")
        pd.testing.assert_series_equal(eligible, changed)
        self.assertEqual(eligible.attrs["digest"], changed.attrs["digest"])
        self.assertEqual(later.tolist(), [55])
        self.assertEqual(eligible.tolist(), [1, 3, 5])
        bounded, _, _ = data.asof_quotes(data.parse_csv(raw, "v.csv"), 2, None, pd.Timestamp("2024-01-23"),
                                         start=date(2024, 1, 8))
        pd.testing.assert_series_equal(bounded, eligible.iloc[1:])
        self.assertFalse(data.regular(eligible.index, "Weekly"))
        self.assertTrue(data.regular(eligible.index[1:], "Weekly"))

    def test_forward_intervals_and_cds_maturities(self):
        meta = pd.DataFrame(dict(File="quotes.csv", Column=["B", "A"], Unit="bp",
                                 Start=[1., 0.], End=[2., 1.]), index=["B", "A"])
        forward = data.coordinates(meta, "Swap forwards")
        self.assertEqual(list(forward.index), ["A", "B"])
        with self.assertRaisesRegex(ValueError, "consecutive"):
            data.coordinates(meta.assign(Start=[1.5, 0.]), "Swap forwards")
        cds = meta.assign(Maturity=5.)
        pd.testing.assert_frame_equal(data.coordinates(cds, "Sovereign CDS"), cds)
        with self.assertRaisesRegex(ValueError, "CDS"):
            data.coordinates(cds.assign(Maturity=[5., 10.]), "Sovereign CDS")


    def test_optional_volatility_loadings(self):
        file = market_file("Swaptions_USD_5Y5Y_5Y10Y.csv")
        if not (data.RAW_DIR / file).is_file():
            self.skipTest("Local swaption data unavailable")
        app = fresh()
        app.selectbox(key="pca_market").select("Volatility surface").run()
        app.multiselect(key="pca_files").set_value([file]).run()
        app.selectbox(key="pca_unit").select("volatility points").run()
        click(app, "structure")
        self.assertEqual([e.label for e in app.main.expander], ["Loading surface", "Loading pairs"])
        self.assertFalse(app.main.selectbox)
        basis = app.session_state["basis"]
        app.session_state["pc_loading_surface"] = app.session_state["pc_loading_pairs"] = True
        app.run()
        app.selectbox(key="pc_surface").select("PC2").run()
        grid = app.expander(key="pc_loading_surface").dataframe[0].value
        np.testing.assert_allclose(grid.loc[5, ["5Y", "10Y"]], basis["loadings"].PC2)
        pairs = plotted(app.echarts_chart(key="pc_loading_pair"))
        np.testing.assert_allclose(pairs.iloc[:, 1:], basis["loadings"])
        click(app, "sources")
        app.date_input(key="pca_start").set_value(basis["levels"].index[-2].date()).run()
        click(app, "structure")
        self.assertEqual([e.label for e in app.main.expander], ["Loading surface"])

    def test_surface_and_fixed_quote_scales(self):
        labels = ["USD_5Y10Y", "1M5Y"]
        surface = pd.DataFrame([data.instrument(k, "Volatility surface") for k in labels], index=labels)
        surface["File"], surface["Column"], surface["Unit"] = "vol.csv", surface.index, "bp"
        ordered = data.coordinates(surface, "Volatility surface")
        np.testing.assert_allclose(ordered[["Expiry", "Underlying"]], [[1/12, 5], [5, 10]])
        quotes = pd.DataFrame({"x": [2., 4., 8.], "y": [4., 2., 1.]})
        meta = pd.DataFrame({"Unit": ["USD", "USD"], "Direction": ["As quoted", "Reciprocal"]},
                            index=quotes.columns)
        levels, later, record, unit = data.transform(quotes.iloc[:2], quotes.iloc[2:], meta, "FX", 0)
        self.assertEqual(unit, "dimensionless")
        np.testing.assert_array_equal(levels, [[1, 1], [2, 2]])
        np.testing.assert_array_equal(later, [[4, 4]])
        np.testing.assert_array_equal(record.Base, [2, 4])
        np.testing.assert_array_equal(record.Scale, [.5, 4])


class SeriesSourceChecks(unittest.TestCase):
    def test_same_pca_after_mapping_reordered_and_anonymous_series(self):
        files = {
            "wide.csv": (b"Date,DGS2,DGS5,Record code\n2024-01-03,4.25,4.1,001\n"
                         b"2024-01-10,4.3,4.2,002\n2024-01-17,4.15,4.25,003"),
            "long.tsv": (b"Series ID\tYield (bp)\tTrade date\nDGS5\t410\t2024-01-03\nDGS2\t425\t2024-01-03\n"
                         b"DGS5\t420\t2024-01-10\nDGS2\t430\t2024-01-10\nDGS5\t425\t2024-01-17\nDGS2\t415\t2024-01-17"),
            "anonymous.txt": b"4.1|2024-01-03|4.25\n4.2|2024-01-10|4.3\n4.25|2024-01-17|4.15",
        }
        with (patch.object(data, "local_files", return_value=list(files)),
              patch.object(data, "read_local", side_effect=files.__getitem__)):
            app = fresh()
            expected = pd.DataFrame({"DGS2": [425., 430., 415.], "DGS5": [410., 420., 425.]},
                                    index=pd.to_datetime(["2024-01-03", "2024-01-10", "2024-01-17"]))
            for name in files:
                app.multiselect(key="pca_files").set_value([name]).run()
                if name == "anonymous.txt":
                    editor = next(w for w in app.data_editor if w.key.startswith("pca_meta_"))
                    edits = {i: {"Label": f"DGS{t}", "Unit": "%", "Maturity": t} for i, t in enumerate([5, 2])}
                    app.session_state[editor.key] = {"edited_rows": edits, "added_rows": [], "deleted_rows": []}
                    app.text_input(key="pca_currency").set_value("USD").run()
                self.assertFalse(app.exception)
                panel = app.session_state["references"]["Reference rates"]["panel"]
                self.assertEqual((panel["unit"], panel["currency"]), ("bp", "USD"))
                pd.testing.assert_frame_equal(panel["levels"], expected, check_names=False)
                for mode, x in (("Levels", expected), ("Changes", expected.diff().iloc[1:])):
                    app.selectbox(key="pca_mode").select(mode).run()
                    use_curve(app)
                    pd.testing.assert_frame_equal(app.session_state["basis"]["x"], x, check_names=False)
                    click(app, "sources")

    def test_explicit_series_metadata(self):
        raw = (b"Title,3-month bond,Indexed bond,Spread\nDescription,3 months maturity,Real bond 5 years,10 years\n"
               b"Units,Per cent per annum,bp,percent\nDate,A,B,T10Y2Y\n2024-01-03,4.25,125,1")
        frame = data.read_table(raw, "unnamed.csv", header=4)
        file = data.series_file(frame, "unnamed.csv", "", **data.series_fields(frame))
        short, real, spread = [data.series_instrument(file, p, "Yield curve") for p in file.defaults]
        self.assertEqual((short["Maturity"], short["Unit"]), (.25, "%"))
        self.assertEqual((real["Maturity"], real["Unit"]), (5., "bp"))
        self.assertNotEqual(real["Curve"], short["Curve"])
        self.assertTrue(np.isnan(spread["Maturity"]))

    def test_switch_to_long_mapping(self):
        raw = (b"Date;VendorCode;Bid;Ask\n2024-01-03;DGS2;1;2\n2024-01-03;DGS10;4;5\n"
               b"2024-01-10;DGS2;2;3\n2024-01-10;DGS10;3;4")
        with patch.object(data, "local_files", return_value=["long.txt"]), patch.object(data, "read_local", return_value=raw):
            app = fresh()
            app.multiselect(key="pca_files").set_value(["long.txt"]).run()
            select(app, "Series identifier", "VendorCode")
            select(app, "Quote", "Ask")
            self.assertEqual(app.multiselect(key="pca_columns").value, ["DGS2", "DGS10"])
            panel = app.session_state["references"]["Reference rates"]["panel"]
            self.assertEqual(panel["currency"], "USD")
            np.testing.assert_array_equal(panel["levels"], [[200., 500.], [300., 400.]])

    def test_excel_quote_conventions(self):
        book = Workbook()
        book.active.append(["Date", "2Y", "5Y", "10Y"])
        book.active.append([date(2024, 1, 2), .0425, 1.235, "=B2+C2"])
        book.active["B2"].number_format = "0.00%"
        stream = BytesIO()
        book.save(stream)
        file = data.parse_csv(stream.getvalue(), "quotes.xlsx")
        self.assertEqual(data.series_instrument(file, 1, "Yield curve")["Unit"], "decimal")
        self.assertEqual(data.clean(file, 1, "decimal")[0].iloc[0], .0425)
        self.assertEqual(data.clean(file, 2)[0].iloc[0], 1.235)
        with self.assertRaisesRegex(ValueError, "Excel percentages"):
            data.clean(file, 1, "%")
        with self.assertRaisesRegex(ValueError, "quotes.xlsx.*10Y.*row 2.*cached"):
            data.clean(file, 3)

    def test_equivalent_layouts_and_units(self):
        wide = data.parse_csv(b"Date,DGS2,DGS5\n2024-01-02,4.25,4.1\n2024-01-03,4.3,4.2", "wide.csv")
        long = data.parse_csv(b"Observation date;Series ID;Yield (bp);Published\n"
                              b"2024-01-02;DGS2;425;2024-01-02\n2024-01-02;DGS5;410;2024-01-02\n"
                              b"2024-01-03;DGS5;420;2024-01-03\n2024-01-03;DGS2;430;2024-01-03\n"
                              b"2024-01-02;DGS2;900;2024-01-04", "long.txt")
        separate = [data.parse_csv(b"Date\tDGS2\n2024-01-02\t0.0425\n2024-01-03\t0.043", "two.tsv"),
                    data.parse_csv(b"Date\tDGS5\n2024-01-02\t0.041\n2024-01-03\t0.042", "five.tsv")]

        def levels(files, unit=None):
            units, series = {}, {}
            for file in files:
                for pos, name in file.labels.items():
                    units[name] = unit or data.series_instrument(file, pos, "Yield curve")["Unit"]
                    series[name] = data.asof_quotes(file, pos, units[name], pd.Timestamp("2024-01-03"))[0]
            frame = data.common_quotes(series)
            return data.transform(frame, frame.iloc[:0], pd.DataFrame({"Unit": units}), "Yield curve")[0]

        expected = levels([wide])
        np.testing.assert_array_equal(expected, [[425, 410], [430, 420]])
        pd.testing.assert_frame_equal(levels([long]), expected)
        pd.testing.assert_frame_equal(levels(separate, "decimal"), expected)
        with self.assertRaisesRegex(ValueError, "long.txt.*Yield.*DGS2.*rows 2, 6"):
            data.asof_quotes(long, long.defaults[0], "bp", None)

    def test_future_revision_does_not_change_parsing(self):
        raw = b"Date;Publication date;Rate\n31/01/2024;2024-01-31;4,2\n01/02/2024;2024-02-01;4,3"
        revision = b"\n01/31/2024;2024-03-01;9.5"
        quotes = [data.asof_quotes(data.parse_csv(b, "q.csv"), 2, "%", pd.Timestamp("2024-02-28"))[0]
                  for b in (raw, raw + revision)]
        pd.testing.assert_series_equal(*quotes)
        self.assertEqual(quotes[0].attrs["digest"], quotes[1].attrs["digest"])

        raw = (b"Date,Published,Series,Yield\n2024-01-03,2024-01-03,2Y,4%\n"
               b"2024-01-03,2024-01-12,2Y,9.3\n2024-01-03,2024-01-15,,5.2")
        frame = data.read_table(raw, "curve.csv")
        file = data.series_file(frame, "curve.csv", "", **data.series_fields(frame), asof=pd.Timestamp("2024-01-09"))
        self.assertEqual(data.series_instrument(file, file.defaults[0], "Yield curve")["Unit"], "%")

    def test_mapping_and_tenors(self):
        file = data.parse_csv(b"Date,ID,Volume,3M,6 months,2Y,10 years,12,T10Y2Y\n"
                              b"2024-01-01,00001,800,4,5,6,7,8,9", "curve.csv")
        self.assertEqual(file.defaults, [3, 4, 5, 6, 7, 8])
        years = [data.series_instrument(file, p, "Yield curve")["Maturity"] for p in file.defaults]
        np.testing.assert_allclose(years, [.25, .5, 2, 10, np.nan, np.nan])
        self.assertEqual(data.series_instrument(file, 7, "Yield curve", "Months")["Maturity"], 1.)
        frame = data.read_table(b"Date;Tenor (months);Bid;Ask\n2024-01-01;003;4,2;4,3", "q.txt")
        fields = data.series_fields(frame)
        self.assertEqual(fields["series"], "Tenor (months)")
        self.assertIsNone(fields["quote"])
        selected = data.series_file(frame, "q.txt", "digest", **(fields | {"quote": "Ask"}))
        pos = selected.defaults[0]
        self.assertEqual(selected.labels[pos], "003")
        self.assertEqual(data.series_instrument(selected, pos, "Yield curve")["Maturity"], .25)
        self.assertEqual(data.clean(selected, pos)[0].tolist(), [4.3])


class DataChecks(unittest.TestCase):
    def test_require_panel(self):
        with (patch.object(data, "local_files", return_value=["a.csv"]),
              patch.object(data, "read_local", return_value=SIX_QUOTES),
              patch.object(diag, "stationarity") as tests):
            app = fresh()
            self.assertEqual(app.title[0].value, "Sources")
            self.assertNotIn("construction", app.session_state)
            self.assertFalse(any(box.label == "Construction" for box in app.radio))
            app.multiselect(key="pca_files").set_value(["a.csv"]).run()
            self.assertEqual([msg.value for msg in app.info], ["Select at least two comparable series for PCA."])
            self.assertTrue(blocked(app, "spread", *RESEARCH_PAGES))
            self.assertNotIn("panel", app.session_state)
            tests.assert_not_called()

    def test_short_spread(self):
        series, _ = data.clean(data.parse_csv(SIX_QUOTES, "a.csv"), 1, "bp")
        series.attrs["frequency"] = "Daily"
        with patch.object(diag, "stationarity", wraps=diag.stationarity) as tests:
            app = seed_spread(fresh(), series)
        for key, call, expected in zip(("levels", "changes"), tests.call_args_list,
                                       (series, diag.changes(series)), strict=True):
            np.testing.assert_array_equal(observed(app.echarts_chart(key=key)), expected)
            np.testing.assert_array_equal(call.args[0], expected)
        self.assertFalse(app.selectbox or app.date_input)
        self.assertEqual(app.dataframe[0].value["p-value"].tolist(), ["0.41468", "p > 0.10"])
        self.assertIn("Inconclusive", [t.value for t in app.main.text])
        self.assertTrue(blocked(app, *RESEARCH_PAGES))
        self.assertNotIn("fit", app.session_state)

    def test_inferred_frequency_and_gaps(self):
        for freq, code in zip(data.FREQUENCIES, ("B", "W", "MS", "QS", "YS")):
            dates = pd.date_range("2020-01-03", periods=5, freq=code)
            self.assertEqual(data._frequency(dates), freq)
            self.assertFalse(data.has_gaps(dates, freq))
            self.assertTrue(data.has_gaps(dates.delete(1), freq))
        self.assertEqual(data._frequency(pd.to_datetime(["2024-01-03", "2024-02-08", "2024-02-09"])), "")

    def test_formats_exclusions_and_conflicts(self):
        raw = ('observation_date;Rate;Rate;\n2024-01-03;"1.234,50";"1,234.50";0\n'
               '2024-01-01;-1;-1;0\n2024-01-01;;-1;1\n\nbad;0;0;0\n2024-01-05;bad;.;0')
        file = data.parse_csv(raw.encode("utf-16"), "test.csv")
        self.assertEqual(len(set(file.labels.values())), 3)
        x, note = data.clean(file, 1, "EUR")
        y, duplicates = data.clean(file, 2, "EUR")
        self.assertEqual(x.tolist(), [-1, 1234.5])
        self.assertEqual(x.tolist(), y.tolist())
        self.assertIn("invalid", note)
        self.assertIn("duplicate", duplicates)
        with self.assertRaisesRegex(ValueError, "test.csv.*2024-01-01.*3, 4"):
            data.clean(file, 3, "EUR")

    def test_ambiguity_and_alignment(self):
        raw = b"date;x;y\n01/02/2024;4.18;0.0347\n02/02/2024;4.20;.\n03/02/2024;4.21;0.0349"
        file = data.parse_csv(raw, "quotes.csv")
        with self.assertRaises(data.Ambiguous):
            data.clean(file, 1, "%")
        x, _ = data.clean(file, 1, "%", "Day first")
        y, _ = data.clean(file, 2, "decimal", "Day first")
        levels = data.common_quotes({"x": x, "y": y})
        meta = pd.DataFrame({"Unit": ["%", "decimal"]}, index=levels.columns)
        bp, _, _, unit = data.transform(levels, levels.iloc[:0], meta, "Yield curve")
        self.assertEqual(unit, "bp")
        np.testing.assert_allclose(bp.x - bp.y, [71, 72])
        np.testing.assert_allclose(diag.changes(bp.x - bp.y), [1])
        self.assertEqual((len(x), len(y)), (3, 2))
        meta.loc["y", "Unit"] = "USD"
        with self.assertRaises(ValueError):
            data.transform(levels, levels.iloc[:0], meta, "Other")
        meta.loc["x", "Unit"] = "USD"
        self.assertEqual(data.transform(levels, levels.iloc[:0], meta, "Other")[3], "USD")

    def test_as_quoted_and_explicit_units(self):
        raw = b"date,a,b,c\n2024-01-02,4.18%,3.47,1\n2024-01-03,4.20%,3.48,2"
        file = data.parse_csv(raw, "rates.csv")
        x, _ = data.clean(file, 1)
        self.assertEqual(x.attrs["unit"], "%")
        self.assertEqual(x.iloc[0], 4.18)
        self.assertEqual(data.clean(file, 2)[0].attrs["unit"], data.AS_QUOTED)
        self.assertEqual(data.clean(file, 2, "%")[0].attrs["unit"], "%")
        with self.assertRaisesRegex(ValueError, "Percent signs"):
            data.clean(file, 1, "bp")

    def test_shared_dates_independent_numbers(self):
        raw = b"date;x;y\n01/02/2024;1.222;1,002\n02/02/2024;1.201;1,010\n03/02/2024;1.199;1,020"
        with patch.object(data, "local_files", return_value=["a.csv"]), patch.object(data, "read_local", return_value=raw):
            app = fresh()
            app.selectbox(key="pca_market").select("Other").run()
            app.multiselect(key="pca_files").set_value(["a.csv"]).run()
            app.selectbox(key="pca_unit").select("%").run()
            next(w for w in app.selectbox if w.label == "Date format").select("Day first").run()
            for name, mark in [("x", "."), ("y", ",")]:
                next(w for w in app.selectbox if w.label.endswith("a.csv · " + name)).select(mark).run()
            app.checkbox(key="pca_weekly").uncheck().run()
            levels = app.session_state["panel"]["levels"]
            np.testing.assert_allclose(levels.x - levels.y, [.22, .191, .179])
            click(app, "individual")
            for name in levels:
                app.selectbox(key="pc_individual").select(name).run()
                self.assertEqual(len(app.echarts_chart), 2)
                for key, expected in (("levels", levels[name]), ("changes", diag.changes(levels[name]))):
                    np.testing.assert_allclose(observed(app.echarts_chart(key=key)), expected)
                    self.assertIn(diag.summary(expected), [t.value for t in app.text])
                self.assertEqual(app.echarts_chart(key="levels").spec["xAxis"], app.echarts_chart(key="changes").spec["xAxis"])
            click(app, "sources")
            pd.testing.assert_frame_equal(app.session_state["panel"]["levels"], levels)
            self.assertTrue(blocked(app, "spread", *RESEARCH_PAGES))
            click(app, "structure")
            self.assertEqual(app.title[0].value, "Factor Structure")
            confirm_portfolio(app, {"x": 1., "y": -1.})
            self.assertEqual(app.title[0].value, "Spread")
            delta = levels.x - levels.y
            np.testing.assert_allclose(observed(app.echarts_chart(key="levels")), delta - delta.mean())
            self.assertTrue(blocked(app, *RESEARCH_PAGES))

    def test_file_first_refresh_and_failed_read(self):
        files = {"a.csv": b"date,note,DGS2,DGS5,empty\n2024-01-01,a,0,3,.\n2024-01-08,b,-1,2,"}
        with (patch.object(data, "local_files", lambda folder: sorted(files)),
              patch.object(data, "read_local", side_effect=lambda name: files[name]) as read):
            app = fresh()
            read.assert_not_called()
            app.multiselect(key="pca_files").set_value(["a.csv"]).run()
            read.assert_called_once_with("a.csv")
            self.assertEqual(app.multiselect(key="pca_columns").options, ["DGS2", "DGS5"])
            self.assertEqual(app.session_state["references"]["Reference rates"]["panel"]["levels"].DGS2.tolist(), [0, -100])
            files["a.csv"] = b"bad"
            app.run()
            self.assertTrue(app.error or app.warning)
            self.assertFalse(app.echarts_chart or app.exception)
            self.assertNotIn("panel", app.session_state)
            files["b.csv"] = b"date,y\n2024-01-01,0"
            app.run()
            self.assertIn("b.csv", app.multiselect(key="pca_files").options)
            app.multiselect(key="pca_files").set_value(["b.csv"]).run()
            del files["b.csv"]
            read.side_effect = FileNotFoundError("b.csv")
            app.run()
            self.assertTrue(app.warning)
            self.assertFalse(app.echarts_chart or app.exception)
class DiagnosticChecks(unittest.TestCase):
    def test_edges_crossing_and_empty_buckets(self):
        table = diag.buckets(pd.Series([49, 50, 52, 49, 50, 53, 100]), 4)
        self.assertEqual(table.index.tolist(), [49.5, 50.5, 51.5, 52.5])
        self.assertEqual(table.lower.tolist(), [49, 50, 51, 52])
        self.assertEqual(table.upper.tolist(), [50, 51, 52, 53])
        self.assertEqual(table["count"].tolist(), [4, 0, 1, 1])
        np.testing.assert_allclose(table.drift, [1.75, np.nan, -3, 47])
        self.assertAlmostEqual(table.diffusion.iloc[0], np.std([1, 2, 1, 3], ddof=1))
        self.assertTrue(table.diffusion.iloc[1:].isna().all())
        self.assertEqual(diag.buckets(pd.Series([.1, .2, .3]), 1).diffusion.iloc[0], 0)
        for levels in ([1, 2], [1, 1, 2]):
            with self.assertRaises(ValueError):
                diag.buckets(pd.Series(levels))

    def test_stationarity_unavailable_and_degenerate_levels(self):
        for levels in ([1, 2], [.1] * 5, [1, 2, np.nan, 3]):
            self.assertEqual(diag.stationarity(levels), (None, None))
        adf, kpss = diag.stationarity([1, 2, 3, 4])
        self.assertIsNone(adf)  # Constant changes give a perfect fit.
        phi, bandwidth, eta, omega = diag._kpss_components([1, 2, 3, 4])
        np.testing.assert_allclose([phi, bandwidth, eta, omega], [5/11, 0, 17/32, 2/3])
        self.assertAlmostEqual(kpss[0], 51/64)
        self.assertEqual(kpss[1:], (0, .01, "<", True))
        self.assertIsNone(diag.stationarity([1, 2, 3])[1])
        adf, kpss = diag.stationarity([-1, -1, -1, -1, 0, -1, 0, 1, 1, 3])
        self.assertIsNotNone(adf)
        self.assertIsNone(kpss)  # phi = 1

    def test_prewhitening_and_bartlett_variance(self):
        # Direct Bartlett quadratic form with independent AR least squares, including phi > 1.
        y = macrodata.load_pandas().data.tbilrate.to_numpy()[:85]
        u = y - y.mean()
        phi = np.linalg.lstsq(u[:-1, None], u[1:], rcond=None)[0][0]
        self.assertGreater(phi, 1.)
        v = u[1:] - phi*u[:-1]
        v -= v.mean()
        i = np.arange(len(v))
        bandwidth = 2
        kernel = np.maximum(0., 1 - np.abs(i[:, None] - i) / (bandwidth + 1))
        omega = v @ kernel @ v / len(v) / (1 - phi)**2
        eta = sum(u[:j].sum()**2 for j in range(1, len(u)+1)) / len(u)**2
        for values in (y, 100 - 3*y):
            stat, lags, _, _, reject = diag.stationarity(values)[1]
            self.assertAlmostEqual(stat, eta / omega)
            self.assertEqual(lags, bandwidth)
            self.assertFalse(reject)

    def test_kpss_thresholds(self):
        for stat, p, bound, reject in [
            (.346, .10, ">", False), (.347, .10, "", False), (.405, .075, "", False),
            (np.nextafter(.463, 0), .05, "", False), (.463, .05, "", True),
            (.574, .025, "", True), (.739, .01, "", True), (.740, .01, "<", True),
        ]:
            result = diag._kpss_result(stat, 0)
            self.assertAlmostEqual(result[2], p)
            self.assertEqual(result[3:], (bound, reject))

    def test_joint_stationarity_and_integration_order(self):
        series, _ = data.clean(data.parse_csv(SIX_QUOTES, "a.csv"), 1, "bp")
        series.attrs["frequency"] = "Daily"
        # Both p-values display as 0.05. Only the original decisions distinguish them.
        reject = (0, 0, .04999999, "", True)
        keep = (0, 0, .05000001, "", False)
        for adf, kpss, expected, phrase in [
            (reject, keep, True, "evidence of stationarity"),
            (keep, reject, False, "evidence of nonstationarity"),
            (reject, reject, None, "conflicting results"),
            (keep, keep, None, "insufficient evidence"),
            (None, keep, None, "Insufficient information"),
            (reject, None, None, "Insufficient information"),
        ]:
            evidence, sentence = diag.joint_stationarity(adf, kpss)
            self.assertIs(evidence, expected)
            self.assertIn(phrase, sentence)
            with patch.object(diag, "stationarity", return_value=(adf, kpss)):
                app = seed_spread(fresh(), series)
            self.assertEqual(app.button(key="diagnostics").disabled, expected is not True)
            if expected is not True:
                feedback = "Unavailable" if None in (adf, kpss) else "ADF does not reject" if expected is False else phrase
                self.assertIn(feedback, app.warning[0].value)
        for differences in (True, False, None):
            self.assertEqual(diag.integration_order(True, differences), "Consistent with I(0)")
            self.assertEqual(diag.integration_order(None, differences), "Inconclusive")
            expected = "Consistent with I(1)" if differences else "Inconclusive"
            self.assertEqual(diag.integration_order(False, differences), expected)

    def test_whiskers_only_where_supported(self):
        levels = pd.Series([49, 50, 52, 49, 50, 53, 100], name="x")
        levels.attrs.update(unit="bp", frequency="")
        table = diag.buckets(levels, 4)
        (mean, caption), (sd, note) = diag.estimates(levels, table)
        self.assertIn("±1 SE, assuming independent changes", caption)
        self.assertIn("independent, normally distributed changes", note)
        s = np.std([1, 2, 1, 3], ddof=1)
        for figure, center, se in ((mean, 1.75, s / 2), (sd, s, s / np.sqrt(6))):
            bars = figure["series"][-1]["data"]
            self.assertEqual(len(bars), 1)
            np.testing.assert_allclose(bars[0]["coords"], [[49.5, center - se], [49.5, center + se]])
            self.assertGreater(figure["yAxis"]["max"], center + se)
            self.assertLessEqual(figure["yAxis"]["min"], center - se)

    def test_summary_and_quarterly_dates(self):
        self.assertEqual(diag.summary(pd.Series([-1, 0, 1])),
                         "Average 0   Median 0   25% -0.5   75% 0.5   Min -1   Max 1   Std. dev. 1")
        self.assertTrue(diag.summary(pd.Series([0])).endswith("Std. dev. —"))
        self.assertTrue(diag.summary(pd.Series([.68] * 10)).endswith("Std. dev. 0"))
        dates = pd.to_datetime(["2024-01-02", "2025-12-31"])
        axis = diag.date_axis(dates)
        ticks = pd.to_datetime(axis["axisLabel"]["customValues"], unit="ms")
        self.assertListEqual(list(ticks), list(pd.date_range("2024-01-01", dates[1], freq="QS")))
        self.assertTrue(axis["axisLabel"]["hideOverlap"])

    @unittest.skipUnless("T10Y2Y.csv" in data.local_files(), "Local CSV unavailable")
    def test_precomputed_spread_counts(self):
        file = data.parse_csv(data.read_local("T10Y2Y.csv"), "T10Y2Y.csv")
        spread = data.clean(file, 1)[0].loc[slice(*map(pd.Timestamp, REFERENCE_DATES))]
        self.assertEqual(len(spread), 5253)
        for expected in ([127, 319, 571, 979, 692, 573, 709, 454, 451, 377],
                         [162, 461, 1163, 902, 760, 800, 491, 513]):
            table = diag.buckets(spread, len(expected))
            self.assertEqual(table["count"].tolist(), expected)
            for figure, caption in diag.estimates(spread, table):
                self.assertNotIn("FIGURE", caption.upper())
                points = figure["dataset"]["source"]
                self.assertEqual(points["count"].tolist(), expected)
                np.testing.assert_array_equal(points.level, table.index)

    @unittest.skipUnless("T10Y2Y.csv" in data.local_files(), "Local CSV unavailable")
    def test_inconclusive_spread(self):
        full, _ = data.clean(data.parse_csv(data.read_local("T10Y2Y.csv"), "T10Y2Y.csv"), 1, "bp")
        sample = full.loc["2024"]
        sample.attrs["frequency"] = "Daily"
        app = seed_spread(fresh(), sample)
        self.assertIn("First differences", [x.label for x in app.expander])
        tests, differences = [t.value for t in app.dataframe if "Test" in t.value]
        self.assertEqual(tests.Test.tolist(), ["ADF", "KPSS (AR(1) prewhitening)"])
        np.testing.assert_allclose(tests.Statistic, [-.198316703, .0333007636762])
        self.assertEqual(tests["Lags / bandwidth"].tolist(), [2, 5])
        self.assertEqual(tests["p-value"].tolist(), ["0.93872", "p > 0.10"])
        self.assertEqual(tests["Decision at 5%"].tolist(), ["Do not reject H0", "Do not reject H0"])
        np.testing.assert_allclose(differences.Statistic, [-12.75521255, .149389474396])
        self.assertEqual(differences["Lags / bandwidth"].tolist(), [1, 4])
        self.assertIn("Inconclusive", [t.value for t in app.main.text])
        self.assertTrue(blocked(app, *RESEARCH_PAGES))
        self.assertNotIn("fit", app.session_state)

    @unittest.skipUnless("T10Y2Y.csv" in data.local_files(), "Local CSV unavailable")
    def test_fitted_one_step_changes(self):
        # Exercise the numerical references independently of the statistical gate.
        file = data.parse_csv(data.read_local("T10Y2Y.csv"), "T10Y2Y.csv")
        series = data.clean(file, 1, "bp")[0].loc["2024"] / 100  # Percent reference values.
        series.attrs["unit"] = "%"
        starts, fit = series.iloc[:-1], models.fit_ou(series)
        table = diag.buckets(series)
        empirical = list(diag.estimates(series, table))
        for i, (chart, _) in enumerate(diag.estimates(series, table, fit=fit)):
            original = empirical[i][0]
            pd.testing.assert_frame_equal(original["dataset"]["source"], chart["dataset"]["source"])
            self.assertEqual(original["series"][-1], chart["series"][-1])
            self.assertEqual(chart["series"][1]["type"], "line")
            x, y = np.array(chart["series"][1]["data"]).T
            np.testing.assert_allclose(x, [starts.min(), starts.max()])
            expected = (1 - fit["b"]) * (fit["mu"] - x) if i == 0 else np.sqrt(fit["v"])
            np.testing.assert_allclose(y, expected)
        n = np.array([5, 10, 21, 42, 63, 126, 189, 252])
        result, _ = models.conditional_distributions(fit, series.iloc[-1], n)
        np.testing.assert_allclose(result["change"], (fit["mu"] - .33) * (1 - fit["b"]**n))
        np.testing.assert_allclose([v[2] for v in result.values()],
                                   [.33206864307, .00206864307, .15949831928, .50517401093, .49482598907])

    @unittest.skipUnless({TREASURY, "DGS10.csv", "T10Y2Y.csv"} <= set(data.local_files()), "Local CSVs unavailable")
    def test_treasury_workflow(self):
        app = fresh()
        app.multiselect(key="pca_files").set_value([TREASURY]).run()
        self.assertEqual(len(app.multiselect(key="pca_columns").options), 8)
        app.multiselect(key="pca_columns").set_value(["DGS10", "DGS2"]).run()
        app.checkbox(key="pca_weekly").uncheck().run()
        wide = app.session_state["references"]["Reference rates"]["panel"]["levels"]
        self.assertEqual(list(wide), ["DGS2", "DGS10"])
        self.assertEqual(diag.buckets(wide.DGS10, 3)["count"].tolist(), [2258, 3359, 884])
        self.assertAlmostEqual((wide.DGS10 - wide.DGS2).iloc[-1], 71)
        self.assertTrue(blocked(app, "spread", *RESEARCH_PAGES))

        # Combine two files and use explicit weights at their common dates.
        app.multiselect(key="pca_files").set_value(["DGS10.csv", TREASURY]).run()
        ten = "DGS10 (DGS10.csv)"
        app.multiselect(key="pca_columns").set_value([ten, "DGS2"]).run()
        app.checkbox(key="pca_weekly").uncheck().run()
        app.checkbox(key="pca_equal_time").check().run()
        levels = app.session_state["references"]["Reference rates"]["panel"]["levels"]
        self.assertEqual(app.session_state["references"]["Reference rates"]["panel"]["frequency"], "Daily")
        np.testing.assert_array_equal(levels.index, wide.index)
        np.testing.assert_allclose(levels, wide)
        app.date_input(key="pca_start").set_value(REFERENCE_DATES[0])
        app.date_input(key="pca_asof").set_value(REFERENCE_DATES[1]).run()
        app.checkbox(key="pca_equal_time").check().run()
        use_curve(app)
        confirm_portfolio(app, {ten: 1., "DGS2": -1.})
        span = slice(*map(pd.Timestamp, REFERENCE_DATES))
        raw = (levels[ten] - levels.DGS2).loc[span]
        pair = observed(app.echarts_chart(key="levels"))
        self.assertEqual(len(pair), 5253)
        np.testing.assert_array_equal(pair.index, raw.index)
        np.testing.assert_allclose(pair, raw - raw.mean(), atol=1e-12)
        self.assertEqual(diag.buckets(pair)["count"].sum(), len(pair) - 1)
        np.testing.assert_allclose(observed(app.echarts_chart(key="changes")), pair.diff().iloc[1:], atol=1e-12)
        tests, differences = [t.value for t in app.dataframe if "Test" in t.value]
        np.testing.assert_allclose(tests.Statistic, [-1.54138482, .0797110423075])
        self.assertEqual(tests["Lags / bandwidth"].tolist(), [26, 22])
        np.testing.assert_allclose(differences.Statistic, [-13.43173623, .107174195050])
        self.assertEqual(differences["Lags / bandwidth"].tolist(), [25, 22])
        self.assertIn("Inconclusive", [t.value for t in app.text])
        self.assertTrue(blocked(app, *RESEARCH_PAGES))
        self.assertNotIn("fit", app.session_state)
        # Compare the fixed projection with the published, uncentred spread.
        supplied = data.clean(data.parse_csv(data.read_local("T10Y2Y.csv"), "T10Y2Y.csv"), 1, "bp")[0].loc[span]
        np.testing.assert_array_equal(pair.index, supplied.index)
        np.testing.assert_allclose(pair + raw.mean(), supplied, atol=1e-12)
        click(app, "sources")
        app.date_input(key="pca_start").set_value(date(2025, 4, 1))
        app.date_input(key="pca_asof").set_value(date(2025, 6, 30)).run()
        app.checkbox(key="pca_equal_time").check().run()
        use_curve(app)
        confirm_portfolio(app, {ten: 1., "DGS2": -1.})
        click(app, "estimation")
        with patch.object(models, "fit_ou", wraps=models.fit_ou) as estimate:
            click(app, "estimate")
            estimate.assert_called_once()
            sample, = estimate.call_args.args
        state = app.session_state
        expected = raw.loc["2025-04":"2025-06"]
        self.assertIs(sample, state["confirmed"]["series"])
        np.testing.assert_array_equal(sample.index, expected.index)
        np.testing.assert_allclose(sample, expected - expected.mean(), atol=1e-12)
        self.assertEqual(sample.attrs["unit"], "bp")
        fit = state["fit"]
        self.assertAlmostEqual(fit["b"], .7143844926422788)
        click(app, "next_distributions")
        self.assertTrue(app.echarts_chart(key="conditional_path"))
        self.assertNotIn("simulation", state)
        for page, key, count, run, result in (
            ("precision", "simulations", 3, "run", "simulation"),
            ("passage", "passage_count", 200, "run_passage", "passage_result"),
        ):
            click(app, page)
            app.number_input(key=key).set_value(count).run()
            click(app, run)
            self.assertIn(result, state)
            self.assertIs(state["fit"], fit)
        click(app, "hedge")
        select(app, "Direction", "Short spread")
        click(app, "execution")
        self.assertTrue(app.button(key="evaluate").disabled)
        select(app, "Stop type", "Moving 2 SD band")
        select(app, "Size rule", "One unit")
        click(app, "evaluate")
        self.assertIs(state["fit"], fit)
        self.assertEqual(app.dataframe[0].value.Plan.tolist(), ["Your plan", "Hold to horizon"])
        click(app, "individual")
        self.assertEqual(len(plotted(app.echarts_chart(key="levels"))), len(expected))
        click(app, "sources")
        app.multiselect(key="pca_files").set_value(["T10Y2Y.csv"]).run()
        self.assertTrue(blocked(app, "spread", *RESEARCH_PAGES))
        self.assertNotIn("fit", app.session_state)
        self.assertNotIn("execution_result", app.session_state)
        self.assertFalse(app.exception or app.error)


class BondConventionChecks(unittest.TestCase):
    def setUp(self):
        self.note = dict(issue_id="001", quote_date=pd.Timestamp("2023-10-27"),
                         settlement_date=pd.Timestamp("2023-10-30"), maturity_date=pd.Timestamp("2025-02-28"),
                         coupon_pct=3.64, frequency=2, clean_price=99.75)

    def test_accrual_reopening_and_yield(self):
        # 60 days since 31 August, 182 days in the coupon period ending 29 February.
        original = dict(self.note, issue_date=pd.Timestamp("2021-08-31"), dated_date=pd.Timestamp("2021-08-31"),
                        first_coupon_date=pd.Timestamp("2022-02-28"))
        reopened = dict(original, issue_id="002", clean_price=np.nan, dirty_price=100.35, accrued=.60,
                        reopening_date=pd.Timestamp("2023-09-15"))
        bonds, excluded = curves.prepare(pd.DataFrame([original, reopened]), "US Treasury")
        self.assertFalse(excluded)
        np.testing.assert_allclose(bonds.accrued, [.60, .60], atol=1e-12)
        np.testing.assert_allclose(bonds.dirty_price, [100.35, 100.35], atol=1e-12)
        np.testing.assert_allclose(bonds.ytm[0], bonds.ytm[1], atol=1e-12)
        bond = bonds.bond[0]
        np.testing.assert_allclose(bond.flows, [1.82, 1.82, 101.82])
        for y in (-.02, 0., .05):
            price = sum(c / (1 + y / 2)**(i + 122/182) for i, c in enumerate(bond.flows))
            self.assertAlmostEqual(bond.price(y), price, places=11)
            self.assertAlmostEqual(bond.yield_from_price(price), y, places=12)
        y = bonds.ytm[0]
        self.assertAlmostEqual(bonds.bpv[0], (bond.price(y-.0001) - bond.price(y+.0001)) / 2)

    def test_coupon_date_and_payment_calendars(self):
        settlement = pd.Timestamp("2024-02-29")
        note = dict(self.note, settlement_date=settlement, clean_price=100.)
        bonds, _ = curves.prepare(pd.DataFrame([note]), "US Treasury")
        self.assertEqual(bonds.accrued[0], 0.)
        self.assertAlmostEqual(bonds.ytm[0], .0364, places=12)
        # 31 August falls on Saturday, then Monday is Labor Day.
        times, accruals = curves.benchmark(settlement, 1, "US Treasury")
        np.testing.assert_allclose(times, [187/365, 1])
        np.testing.assert_equal(accruals, [.5, .5])
        np.testing.assert_equal(bonds.bond[0].times, times)
        # A German coupon due on Good Friday settles after Easter Monday.
        times, accruals = curves.benchmark(pd.Timestamp("2023-03-29"), 1, "German federal")
        np.testing.assert_allclose(times, [370/365])
        np.testing.assert_equal(accruals, [1.])

    def test_zero_coupon_and_negative_yield(self):
        zero = dict(issue_id="BKO", quote_date=pd.Timestamp("2012-12-07"),
                    settlement_date=pd.Timestamp("2012-12-11"), maturity_date=pd.Timestamp("2014-12-12"),
                    coupon_pct=0., frequency=1, dirty_price=101.)
        bonds, _ = curves.prepare(pd.DataFrame([zero]), "German federal")
        bond = bonds.bond[0]
        self.assertEqual(bonds.accrued[0], 0.)
        np.testing.assert_equal(bond.flows, [100.])
        self.assertAlmostEqual(bonds.ytm[0], (100/101)**(1 / (2 + 1/366)) - 1, places=12)
        self.assertGreater(bonds.bpv[0], 0)

    def test_incompatible_terms(self):
        for edits in (dict(inflation_linked=1), dict(first_coupon_date=pd.Timestamp("2024-01-15")),
                      dict(dirty_price=100.36, accrued=.60), dict(frequency=1), dict(coupon_pct=np.nan),
                      dict(maturity_date=pd.Timestamp("2024-06-30")), dict(settlement_date=pd.NaT)):
            with self.subTest(edits):
                bonds, excluded = curves.prepare(pd.DataFrame([dict(self.note, **edits)]), "US Treasury")
                self.assertTrue(bonds.empty and excluded)
        other = dict(self.note, issue_id="002", settlement_date=pd.Timestamp("2023-10-31"))
        with self.assertRaisesRegex(ValueError, "settlement"):
            curves.prepare(pd.DataFrame([self.note, other]), "US Treasury")


class BondChecks(unittest.TestCase):
    def setUp(self):
        self.date = pd.Timestamp("2025-01-03")
        self.weights = pd.Series([.5, -1.], index=["2Y", "5Y"])
        self.quotes = pd.DataFrame(dict(Curve=["5Y", "2Y", "2Y"], ID=["B", "A", "C"], Quote=self.date,
                                        Currency="EUR", Maturity=["2030-01-05", "2027-01-01", "2027-03-04"],
                                        Spread=[1., -2., 3.], Use=[True, True, False]))
        self.terms = self.select().assign(BPV=[.02, 5.], Face=[100., 10_000.], Lot=np.nan)

    def select(self, **edits):
        return pca.bond_issues(self.quotes.assign(**edits), self.weights.index, self.date, "EUR")

    def test_selected_issues(self):
        self.assertEqual(self.terms["ID"].tolist(), ["A", "B"])
        for column, value in [("Currency", "USD"), ("Quote", self.date - pd.Timedelta(days=1)),
                              ("Spread", np.nan), ("ID", "A"), ("Use", False)]:
            with self.subTest(column=column), self.assertRaises(ValueError):
                self.select(**{column: value})

    def test_signed_face_and_scale(self):
        weights = pca.quote_weights([-80, 100, -58], [1.98, 4.86, 6.62], [100]*3, 4.86)
        np.testing.assert_allclose(weights, [.326, -1, .790], atol=.0005)
        with self.assertRaises(ValueError):
            pca.quote_weights([1], [np.nan], [100], 1)
        with self.assertRaises(ValueError):
            pca.bond_size(self.weights, self.terms, None, 100)
        for side in (-1, 1):
            scale, bonds = pca.bond_size(self.weights, self.terms, side, 200_000, "5Y")
            self.assertEqual(scale, 100)
            np.testing.assert_allclose(bonds["Ideal"], [-side*250_000, side*200_000])
            np.testing.assert_allclose(bonds["Exposure"], side*self.weights)
            _, same = pca.bond_size(2*self.weights, self.terms, side, scale/2)
            np.testing.assert_allclose(same["Traded"], bonds["Ideal"])
        for field in ("Face", "BPV", "Lot"):
            with self.assertRaises(ValueError):
                pca.bond_size(self.weights, self.terms.assign(**{field: 0}), 1, 10)

    def test_traded_carry(self):
        _, positions = pca.bond_size(self.weights, self.terms.assign(Lot=[300_000, 10_000]), 1, 100)
        np.testing.assert_allclose(positions["Exposure"], [.6, -1.])
        end = pca.carry_date(self.date, 12, "Weekly")
        self.assertEqual((end - self.date).days, 84)
        quotes = positions.assign(Horizon=end, Entry=[100, 10_000], Roll=[100.5, 10_005],
                                  Flows=[1., 0.], Funding=[20., -15.])
        np.testing.assert_allclose(pca.bond_carry(positions, end, quotes), [-4480., 85.])
        np.testing.assert_equal(pca.bond_carry(positions, self.date, None).to_numpy(), [0., 0.])
        for bad in (dict(Horizon=self.date), dict(Traded=1), dict(Funding=np.nan), dict(Face=100)):
            with self.assertRaises(ValueError):
                pca.bond_carry(positions, end, quotes.assign(**bad))
        with self.assertRaisesRegex(ValueError, "redemption"):
            pca.bond_carry(positions, positions["Maturity"].min(), quotes)
        with self.assertRaises(ValueError):
            pca.carry_date(self.date, 5, "Daily")
        self.assertEqual(pca.carry_date(self.date, 5, "Daily", date(2025, 1, 10)), self.date + pd.Timedelta(7, "D"))
        _, rounded = pca.bond_size(self.weights, self.terms.assign(Lot=[600_000, 10_000]), 1, 100)
        np.testing.assert_allclose(rounded["Exposure"], [0., -1.])
        with self.assertRaisesRegex(ValueError, "rounded to zero"):
            pca.bond_carry(rounded, end, quotes.assign(Traded=rounded["Traded"]))

    def test_reference_horizons(self):
        def stats(t):
            return models.passage_statistics(t, 10, [10], discrete=True)
        paths: dict = dict(reference=3, grid={3: stats([1]*9 + [np.inf])}, bridge={3: stats([.5, .7])})
        restricted, mean, slow = pca.carry_horizons(paths, True)
        self.assertEqual((restricted["restricted"], mean, slow), (1.9, None, 1.))
        self.assertEqual(pca.carry_horizons(paths, False)[1:], (.6, .7))
        paths["grid"][3] = stats([1]*8 + [np.inf]*2)
        self.assertEqual(pca.carry_horizons(paths, True)[1:], (None, np.inf))
        fit = dict(mu=3., sigma=1., k=.05)
        result = models.passage_statistics([np.inf]*10, 1, [1], fit=fit, current=7., barrier=3.)
        paths["bridge"][3] = result
        self.assertEqual(pca.carry_horizons(paths, False)[1:], (result["mean"], result["quantiles"][1]))
        self.assertGreater(result["mean"], result["restricted"])


class ModelChecks(unittest.TestCase):
    @unittest.skipUnless({TREASURY, "DGS10.csv"} <= set(data.local_files()), "Local CSVs unavailable")
    def test_treasury_ou_references(self):
        file = data.parse_csv(data.read_local(TREASURY), TREASURY)
        columns = {label: pos for pos, label in file.labels.items()}
        x, y = [data.clean(file, columns[name], "%")[0] for name in ("DGS10", "DGS2")]
        both = data.common_quotes({"DGS10": x, "DGS2": y})
        full = (both.DGS10 - both.DGS2) * 100
        annual = models.annualize(models.fit_ou(full), 252)
        np.testing.assert_allclose(list(annual.values()), [115.29012802, .0008625848455 * 252,
                                   3.915011845 * np.sqrt(252), 803.56985656])
        file = data.parse_csv(data.read_local("DGS10.csv"), "DGS10.csv")
        both = data.common_quotes({"DGS10": data.clean(file, 1, "%")[0], "DGS2": y})
        pair = (both.DGS10 - both.DGS2).loc[slice(*map(pd.Timestamp, REFERENCE_DATES))] * 100
        forecast, _ = models.conditional_distributions(models.fit_ou(pair), pair.iloc[-1], 21)
        np.testing.assert_allclose([v[0] for v in forecast.values()],
                                   [71.306910599, .306910599, 17.988088457, .506806375, .493193625])

    def test_conditional_likelihood_and_one_step_moments(self):
        levels = np.array([.68, .71, .70, .77, .79, .79, .82, .86])
        x, y = levels[:-1], levels[1:]
        a, b = np.linalg.lstsq(np.column_stack((np.ones_like(x), x)), y, rcond=None)[0]
        v = np.sum((y - a - b*x)**2) / (len(levels) - 1)
        fit = models.fit_ou(levels)
        mu, k, sigma, half_life = (fit[key] for key in models.PARAMETERS)
        np.testing.assert_allclose([mu*(1-b), np.exp(-k), sigma**2 * -np.expm1(-2*k)/(2*k)], [a, b, v])
        self.assertAlmostEqual(np.exp(-k*half_life), .5)
        mean, sd = models.moments(fit, x)
        np.testing.assert_allclose(mean, a + b*x - x)
        np.testing.assert_allclose(sd, np.sqrt(v))
        np.testing.assert_allclose([fit["b"], fit["v"]], [b, v])
        bp = models.fit_ou(100 * levels)
        np.testing.assert_allclose([bp[p] for p in models.PARAMETERS], [100*mu, k, 100*sigma, half_life])
        for periods in data.FREQUENCIES.values():
            annual = models.annualize(fit, periods)
            np.testing.assert_allclose([annual[p] for p in models.PARAMETERS],
                                       [mu, -periods*np.log(b), sigma*np.sqrt(periods), half_life])
            self.assertAlmostEqual(annual["half_life"] / periods, np.log(2) / annual["k"])

    def test_conditional_distributions(self):
        levels = np.array([1., 2., 4., 3., 2., 1.])
        fit, x = models.fit_ou(levels), levels[-1]
        steps = [1, fit["half_life"], 100 * fit["half_life"]]
        result, variance = models.conditional_distributions(fit, x, steps)
        result.update(models.trade_ratios(result, steps, 252, 1))
        np.testing.assert_allclose([result["change"][0], result["sd"][0]], models.moments(fit, x))
        self.assertAlmostEqual(variance, fit["sigma"]**2 / (2 * fit["k"]))
        np.testing.assert_allclose(result["mean"][1:], [(x + fit["mu"]) / 2, fit["mu"]])
        np.testing.assert_allclose(result["sd"][1:]**2, [.75 * variance, variance])

        doubled = models.fit_ou(2 * levels)
        scaled, scaled_variance = models.conditional_distributions(doubled, 2 * x, steps)
        scaled.update(models.trade_ratios(scaled, steps, 252, 1))
        self.assertAlmostEqual(doubled["half_life"], fit["half_life"])
        self.assertAlmostEqual(scaled_variance, 4 * variance)
        for key in result:
            scale = 2 if key in ("mean", "change", "sd") else 1
            np.testing.assert_allclose(scaled[key], scale * result[key])
        base = models.trade_outcomes(fit, x, result, 1)
        for key, value in models.trade_outcomes(doubled, 2 * x, scaled, 1).items():
            np.testing.assert_allclose(value, 2 * base[key])

    def test_direction_and_small_tails(self):
        fit = dict(mu=0, k=np.log(2), v=1)
        for x, side in ((-20, 1), (0, None), (20, -1)):
            result, _ = models.conditional_distributions(fit, x, 1)
            ratios = models.trade_ratios(result, 1, 52, side)
            expected = abs(x) / 2 if side else np.nan
            np.testing.assert_allclose([r[0] for r in ratios.values()], [expected, expected * np.sqrt(52)])
            up, down = result["increase"][0], result["decrease"][0]
            self.assertAlmostEqual(up + down, 1)
            self.assertEqual(np.sign(result["change"][0]), -np.sign(x))
            self.assertEqual(np.sign(up - .5), -np.sign(x))
            if x:
                np.testing.assert_allclose(min(up, down), 7.61985302416047e-24)  # Ten standard deviations.
            else:
                self.assertEqual((up, down), (.5, .5))
                long = models.trade_outcomes(fit, x, result, 1)
                self.assertEqual((long["at_mean"], long["expected"][0], long["at_band"][0]), (0., 0., -2.))

    @staticmethod
    def book_fit(year):
        # Published EUR minus GBP 5Y5Y calibration, converted to observation steps.
        k = 16.5 / year
        return dict(mu=1.046, k=k, v=28.25**2 * -np.expm1(-2 * k) / (2 * 16.5))

    def test_book_convergence_sharpe(self):
        year = data.FREQUENCIES["Daily"]
        steps = [5, 21, 63, year]
        result, _ = models.conditional_distributions(self.book_fit(year), 12.35, steps)
        ratios = models.trade_ratios(result, steps, year, -1)
        raw, annual = ratios["sharpe"], ratios["annualized_sharpe"]
        np.testing.assert_allclose(raw, -result["change"] / result["sd"])
        # Trading-day horizons only approximate the calendar fractions used below.
        np.testing.assert_allclose(raw[:3], [.91, 1.78, 2.26], rtol=.02)
        np.testing.assert_allclose(annual[:3], [6.56, 6.12, 4.50], rtol=.02)
        self.assertTrue(np.all(np.diff(raw) > 0))
        self.assertTrue(np.all(np.diff(annual) < 0))
        self.assertEqual(raw[-1], annual[-1])

    def test_book_calendar_calibration(self):
        from scipy.integrate import quad
        from scipy.special import erfcx

        year, x = 365, 12.35
        fit = self.book_fit(year)
        mu, k = fit["mu"], fit["k"]
        self.assertAlmostEqual(np.log(2) / k, 15.3332558124)
        steps = year / np.array([52., 12., 4.])
        values, _ = models.conditional_distributions(fit, x, steps)
        ratios = models.trade_ratios(values, steps, year, -1)
        np.testing.assert_allclose(values["increase"], [.18094526, .03793832, .01185550], atol=1e-8)
        np.testing.assert_allclose(ratios["sharpe"], [.91176865, 1.77512874, 2.26177989], atol=1e-8)
        np.testing.assert_allclose(ratios["annualized_sharpe"], [6.57485721, 6.14922634, 4.52355978], atol=1e-8)

        # Exact continuous OU hitting times in calendar days, from the backward equation.
        scale = np.sqrt(16.5) / 28.25
        hi = (x - mu) * scale
        exact = {}
        for level, expected in ((7., 11.3167982163), (mu, 34.1655930252)):
            exact[level] = quad(erfcx, (level - mu) * scale, hi)[0] * np.sqrt(np.pi) / k
            self.assertAlmostEqual(exact[level], expected)
            self.assertAlmostEqual(models.mean_hitting_time(fit, x, level), exact[level])

        # The path reaches 7 before the mean, so this survival integral bounds both omitted tails.
        def survival(t):
            return math.erf(hi * math.exp(-k*t) / math.sqrt(-math.expm1(-2*k*t)))

        tail = quad(survival, year, np.inf, epsabs=1e-12)[0]
        self.assertLess(tail, 1e-5)
        for seed, step in ((42, year / 1008), (43, year / 2016)):
            times = models.first_passage_times(fit, x, exact, year, year, 5000, seed, max_step=step)
            for level, reference in exact.items():
                stats = models.passage_statistics(times[level], year, [year])
                # Allow one grid step because hits are recorded at the right endpoint.
                self.assertAlmostEqual(stats["restricted"], reference, delta=5 * stats["se"] + step + tail)

    def test_continuous_ou_first_hits(self):
        x, mu = 9.7138607869, -.4777113733
        fit = dict(mu=mu, k=.07732790559, sigma=2.15089461225)
        for a, expected in ((mu, 17.66671), (4.618075, 6.59304), (13.09617, 229.39803)):
            self.assertAlmostEqual(models.mean_hitting_time(fit, x, a), expected, places=5)
            self.assertAlmostEqual(models.mean_hitting_time(dict(fit, mu=-mu), -x, -a), expected, places=5)
        fit["v"] = fit["sigma"]**2 * -np.expm1(-2 * fit["k"]) / (2 * fit["k"])
        for horizon, seed in ((13, 42), (52, 23)):
            reports = [0, 13, horizon]
            times = models.first_passage_times(fit, x, [mu], horizon, 52, 500, seed)[mu]
            r = models.passage_statistics(times, horizon, reports, fit=fit, current=x, barrier=mu)
            self.assertTrue(r["analytic"])
            self.assertAlmostEqual(r["mean"], 17.66671, places=5)
            np.testing.assert_allclose(r["quantiles"], [13.93753, 34.90117], atol=5e-6)
            np.testing.assert_allclose(models.equilibrium_cdf(fit, x, r["quantiles"]), [.5, .9])
            expected = [0., .463721, .463721 if horizon == 13 else .973337]
            np.testing.assert_allclose(r["probabilities"], expected, atol=6e-7)
            grid, cdf = r["cdf"]
            np.testing.assert_equal(cdf[np.searchsorted(grid, reports)], r["probabilities"])
            self.assertEqual(grid[-1], horizon)
            self.assertEqual(r["empirical"][-1], r["fraction"])
        self.assertEqual(models.equilibrium_cdf(fit, x, 1e6), 1.)
        target = models.passage_statistics([1, np.inf], 13, [1, 13], fit=fit, current=x, barrier=4.618075)
        self.assertFalse(target["analytic"])
        self.assertAlmostEqual(target["mean"], 6.59304, places=5)
        np.testing.assert_equal(target["probabilities"], [.5, .5])
        np.testing.assert_equal(target["quantiles"], [1., np.inf])
        sampled = models.monitored_passages([x], fit, [mu], 52)["times"][mu]
        weekly = models.passage_statistics(sampled, 52, [13, 52], discrete=True, fit=fit, current=x, barrier=mu)
        self.assertFalse(weekly["analytic"])
        self.assertIsNone(weekly["mean"])
        self.assertLessEqual(weekly["quantiles"][1], 52)
        p = np.array([.3622, .9457])
        self.assertTrue(np.all(abs(weekly["probabilities"] - p) <= 5 * np.sqrt(p * (1 - p) / len(sampled))))

    def test_passage_entry_and_numerical_limits(self):
        fit = dict(mu=1., k=.1, sigma=2.)
        r = models.passage_statistics([0, 0], 3, [0, 1, 3], fit=fit, current=1., barrier=1.)
        self.assertEqual(r["mean"], 0.)
        np.testing.assert_array_equal(r["probabilities"], 1.)
        np.testing.assert_array_equal(r["quantiles"], 0.)
        self.assertEqual(models.passage_interval(r["times"], 0, 3), 0)
        for invalid in (dict(mu=np.nan), dict(k=-1), dict(k=np.inf), dict(sigma=0), dict(sigma=np.nan)):
            with self.assertRaises(ValueError):
                models.mean_hitting_time(dict(fit, **invalid), 0, 1)
        for current, barrier in ((np.nan, 0), (0, np.inf)):
            with self.assertRaises(ValueError):
                models.mean_hitting_time(fit, current, barrier)
        extreme = models.passage_statistics([np.inf], 3, [3], fit=fit, current=0., barrier=1e6)
        self.assertIsNone(extreme["mean"])
        self.assertTrue(extreme["error"])
        self.assertEqual(extreme["restricted"], 3)
        np.testing.assert_array_equal(extreme["probabilities"], 0.)

    def test_fractional_steps_and_slow_reversion(self):
        near_unit = models.fit_ou([0., 1., 2., 3. - 2e-10])
        self.assertAlmostEqual(near_unit["k"], 1e-10, delta=1e-15)
        self.assertAlmostEqual(near_unit["sigma"] / np.sqrt(near_unit["v"]), 1., places=9)
        fit = dict(mu=2, k=1e-18, v=4)
        result, variance = models.conditional_distributions(fit, 1, .25)
        np.testing.assert_allclose([result["change"][0], result["sd"][0], variance], [2.5e-19, 1, 2e18])
        for steps in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                models.conditional_distributions(fit, 1, steps)
        for v in (0, np.inf, 1e308):
            with self.assertRaises(ValueError):
                models.conditional_distributions(dict(fit, v=v), 1, 1)

    def test_passage_transition_moments(self):
        fit = models.fit_ou([1, 2, 4, 3, 2, 1])
        rng = np.random.default_rng(42)
        for dt in (.01, .25, 1):
            pull, sd, _ = models._transition(fit, dt)
            draws = 1 + pull * (fit["mu"] - 1) + sd * rng.standard_normal(50_000)
            reference, _ = models.conditional_distributions(fit, 1, dt)
            self.assertAlmostEqual(draws.mean(), reference["mean"][0], delta=5 * sd / np.sqrt(len(draws)))
            self.assertAlmostEqual(draws.std(), reference["sd"][0], delta=5 * sd / np.sqrt(2 * len(draws)))

    def test_nested_and_opposite_barriers(self):
        fit = dict(mu=-1., k=.05, v=.5)
        barriers = [-1., -1.5, -2., -.5, 0., -1.5, 1e6]
        times = models.first_passage_times(fit, -1., barriers, 8, 252, 3000)
        self.assertEqual(len(times), len(set(barriers)))
        np.testing.assert_array_equal(times[-1], 0)
        self.assertTrue(np.isinf(times[1e6]).all())
        self.assertTrue(np.all(times[-1.5] <= times[-2]))
        self.assertTrue(np.all(times[-.5] <= times[0]))
        both = np.isfinite(times[-2]) & np.isfinite(times[0])
        self.assertTrue(np.any(both & (times[-2] < times[0])))
        self.assertTrue(np.any(both & (times[0] < times[-2])))
        again = models.first_passage_times(fit, -1., barriers, 8, 252, 3000)
        np.testing.assert_array_equal(again[-2], times[-2])

    def test_passage_mean_barrier_and_grid_convergence(self):
        # The book uses calendar days. Include each comparison time as a grid endpoint.
        year, x, paths = 365, 12.35, 20_000
        fit = self.book_fit(year)
        mu, k, sigma = fit["mu"], fit["k"], 28.25 / np.sqrt(year)
        # A path ending at or below 7 on day five has hit 7 by that date.
        terminal, _ = models.conditional_distributions(fit, x, 5)
        p5 = .5 * math.erfc((terminal["mean"][0] - 7) / (np.sqrt(2) * terminal["sd"][0]))
        self.assertAlmostEqual(p5, .150831, places=6)
        self.assertGreater(p5, .131)  # Book's reported day-five hit probability.
        sample = np.concatenate(list(models.path_batches([x], fit, 5, paths, seed=207)))
        hits = models.monitored_passages([x], fit, [7.], 5, paths, seed=207)["times"][7.]
        below = sample[:, -1] <= 7
        self.assertTrue(np.all(hits[below] <= 5))
        self.assertAlmostEqual(below.mean(), p5, delta=5 * np.sqrt(p5 * (1 - p5) / paths))

        t = np.array([5, 10, 15, 20, 40], dtype=float)
        levels = [7., mu, 16.35]
        coarse = models.first_passage_times(fit, x, levels, t[-1], year, paths, reports=t)
        fine = models.first_passage_times(fit, x, levels, t[-1], year, paths, reports=t,
                                          seed=43, max_step=year / 2016)
        variance = sigma**2 * -np.expm1(-2*k*t) / (2*k)
        exact = np.array([math.erfc(z) for z in abs(x - mu) * np.exp(-k*t) / np.sqrt(2 * variance)])
        for barrier in levels:
            p, q = [(run[barrier][:, None] <= t).mean(axis=0) for run in (coarse, fine)]
            # Five binomial standard errors, pooling independent samples for the grid comparison.
            pooled = (p + q) / 2
            self.assertTrue(np.all(abs(p - q) <= 5 * np.sqrt(2 * pooled * (1 - pooled) / paths)))
            if barrier == mu:
                for estimate in (p, q):
                    self.assertTrue(np.all(abs(estimate - exact) <= 5 * np.sqrt(exact * (1 - exact) / paths)))
            elif barrier == 7.:
                for hit in (p[0], q[0]):
                    se = np.sqrt((hit * (1 - hit) + p5 * (1 - p5)) / paths)
                    self.assertLessEqual(below.mean(), hit + 5 * se)

    def test_censored_passage_statistics(self):
        reports = [.5, 1, 2, 3, 4]
        r = models.passage_statistics([1, 1, 2, np.inf, np.inf], 3, reports)
        np.testing.assert_allclose(r["probabilities"], [0, .4, .6, .6, np.nan])
        np.testing.assert_array_equal(r["quantiles"], [2, np.inf])
        self.assertEqual(r["fraction"], .6)
        self.assertIsNone(r["mean"])
        self.assertEqual(r["restricted"], 2)
        self.assertIsNone(r["sd"])
        self.assertIsNone(r["mode"])
        self.assertIsNone(r["density"])
        for t, fraction in ((0., 1.), (np.inf, 0.)):
            edge = models.passage_statistics(np.full(30, t), 3, reports)
            self.assertEqual(edge["fraction"], fraction)
            np.testing.assert_array_equal(edge["quantiles"], t)
            self.assertIsNone(edge["density"])
        complete = models.passage_statistics([1, 2, 3], 3, reports)
        self.assertEqual(complete["mean"], 2)
        self.assertEqual(complete["sd"], 1)
        np.testing.assert_array_equal(complete["quantiles"], [2, 3])
        truncated = models.passage_statistics(np.arange(1, 21), 17, [])
        self.assertEqual(truncated["fraction"], .85)
        np.testing.assert_array_equal(truncated["quantiles"], [10, np.inf])
        sparse = models.passage_statistics(np.repeat([1., 2.], 25), 3, reports)
        self.assertIsNone(sparse["density"])
        at_limit = models.passage_statistics(np.r_[1, 2, np.full(48, 3), np.inf], 3, reports)
        self.assertIsNotNone(at_limit["density"])
        self.assertIsNone(at_limit["mode"])

    def test_passage_density_and_empirical_cdf(self):
        times = np.r_[np.linspace(.1, 4, 80), np.full(20, np.inf)]
        fit = dict(k=1., sigma=1., mu=0.)
        r = models.passage_statistics(times, 5, [1, 3, 5], fit=fit, current=1., barrier=.5)
        x, y = r["density"]
        self.assertTrue(np.all((x >= 0) & (x <= 5) & (y >= 0)))
        self.assertAlmostEqual(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2), .8)
        chart = diag.passage_chart({"Target": r}, 5, "months")
        self.assertEqual([s["type"] for s in chart["series"]], ["bar", "line"])
        self.assertEqual(chart["series"][1]["markLine"]["data"], [dict(xAxis=r["mean"])])
        for mean in (None, np.inf, 1000.):
            far = diag.passage_chart({"Target": dict(r, mean=mean)}, 5, "months")
            self.assertNotIn("markLine", far["series"][1])
            self.assertEqual(far["xAxis"]["max"], 5)
        bars = chart["dataset"][0]["source"]
        self.assertAlmostEqual(bars.density.sum() * 5 / len(bars), .8)
        cdf = diag.passage_chart({"Target": r}, 5, "months", cumulative=True)
        self.assertEqual(cdf["series"][0]["step"], "end")
        points = cdf["dataset"][0]["source"]
        self.assertTrue(points.probability.is_monotonic_increasing)
        self.assertTrue(points.probability.between(0, 100).all())
        self.assertEqual(points.probability.iloc[-1], 100 * r["fraction"])
        self.assertEqual(r["probabilities"][-1], r["fraction"])
        eq = models.passage_statistics(times, 5, [5], fit=fit, current=1., barrier=0.)
        levels = {"Long-run mean": eq, "Target": r, "Stop": r, "Zero residual": r}
        lines = diag.passage_chart(levels, 5, "months")["series"]
        self.assertEqual([s["name"] for s in lines], list(levels))
        self.assertTrue(all(s["type"] == "line" for s in lines))
        self.assertEqual(lines[1]["lineStyle"], chart["series"][1]["lineStyle"])
        cdf = diag.passage_chart(levels, 5, "months", True)
        self.assertEqual([s["step"] for s in cdf["series"]], [False, "end", "end", "end"])
        np.testing.assert_allclose(cdf["dataset"][0]["source"].probability, 100 * eq["cdf"][1])
        sparse = models.passage_statistics([1., np.inf], 5, [])
        self.assertEqual(diag.passage_chart({"Stop": sparse}, 5, "months")["series"][0]["type"], "bar")
        empty = models.passage_statistics([np.inf], 5, [], fit=fit, current=1., barrier=0.)
        self.assertIsNone(diag.passage_chart({"Long-run mean": empty}, 5, "months"))
        entry = models.passage_statistics([0., 0.], 5, [])
        point = diag.passage_chart({"Target / Stop": entry}, 5, "months")["dataset"][0]["source"]
        np.testing.assert_array_equal(point, [[0., 100.]])

    def test_reject_invalid_ou(self):
        for levels, reason in [
            ([1, 2, 1], "four"), ([1, 2, np.inf, 0], "finite"), ([.68]*10 + [1], "vary"),
            ([8, 4, 2, 1], "variance"), ([1, 2, 3, 4], "slope"), ([1, 2, 1, 2], "slope"),
            ([0, 0, 2, 3, 0, 1], "slope"), ([0, 1, 3, 6], "slope"),
        ]:
            with self.subTest(levels=levels), self.assertRaisesRegex(ValueError, reason):
                models.fit_ou(levels)

    def test_precision_paths_and_failures(self):
        levels = [1, 2, 4, 3, 2, 1]
        fit = models.fit_ou(levels)
        progress = []
        result = models.precision(levels, fit, 20, progress=progress.append)
        self.assertEqual(progress[-1], 1.)
        refits = result["refits"]
        self.assertEqual((len(refits), result["attempted"]), (11, 20))
        np.testing.assert_array_equal(refits, models.precision(levels, fit, 20)["refits"])
        expected = []
        rng = np.random.default_rng(result["seed"])
        for _ in range(20):
            path = [levels[0]]
            for z in rng.standard_normal(len(levels)-1):
                path.append(fit["mu"] + fit["b"]*(path[-1] - fit["mu"]) + np.sqrt(fit["v"])*z)
            try:
                params = models.fit_ou(path)
            except ValueError:
                continue
            expected.append([params[key] for key in models.PARAMETERS])
        np.testing.assert_allclose(refits, expected)
        np.testing.assert_allclose(result["summary"][:, 0], refits.std(axis=0, ddof=1))
        np.testing.assert_allclose(result["summary"][:, 1:], np.percentile(refits, [2.5, 97.5], axis=0).T)
        for n in (1, 2):
            small = models.precision(levels, fit, n)
            self.assertEqual(len(small["refits"]), n-1)
            self.assertIsNone(small["summary"])


class ForecastChecks(unittest.TestCase):
    @unittest.skipUnless(TREASURY in data.local_files(), "Local CSV unavailable")
    def test_weekly_treasury_portfolio(self):
        file = data.parse_csv(data.read_local(TREASURY), TREASURY)
        columns = {label: pos for pos, label in file.labels.items()}
        quotes = {name: data.asof_quotes(file, columns[name], "%", pd.Timestamp("2024-12-31"),
                                         start=date(2023, 4, 1))[0]
                  for name in ("DGS2", "DGS5", "DGS7", "DGS10")}
        levels = 100 * data.common_quotes(quotes, weekly=True)
        b = pca.fit(levels)
        w = pca.hedge(b, ["DGS2", "DGS5", "DGS10"], "DGS5", -1, "PC3")
        spread = pca.project(levels, b["center"], w)
        self.assertEqual(len(spread), 92)
        np.testing.assert_allclose(w, [.392243, -1, 0, .661966], rtol=0, atol=5e-7)
        self.assertIsNone(diag.joint_stationarity(*diag.stationarity(spread))[0])

        # Verify the numerical example separately from the dashboard's eligibility screen.
        fit, x = models.fit_ou(spread), spread.iloc[-1]
        values, _ = models.conditional_distributions(fit, x, 1)
        long = models.trade_outcomes(fit, x, values, 1)
        np.testing.assert_allclose(
            [x, fit["mu"], fit["half_life"], long["at_mean"], values["mean"][0], values["sd"][0],
             long["expected"][0], long["band"][0], long["at_band"][0]],
            [-5.5651, .0981, 2.7176, 5.6632, -4.2901, 2.0353, 1.2750, -8.3606, -2.7956],
            rtol=0, atol=5e-5)
        short = models.trade_outcomes(fit, x, values, -1)
        self.assertEqual(short["at_mean"], -long["at_mean"])
        np.testing.assert_allclose(short["expected"], -long["expected"])
        np.testing.assert_allclose(short["band"], values["mean"] + 2 * values["sd"])
        np.testing.assert_allclose(short["at_band"], x - short["band"])
        self.assertEqual(models.trade_outcomes(fit, x, values, None), {})

    def test_exact_forecast_and_simulation(self):
        fit = dict(mu=-1., k=-np.log(.6), v=.4)
        steps = np.arange(1, 11)
        values, _ = models.conditional_distributions(fit, 1., steps)
        mean, variance = values["mean"], values["sd"]**2
        np.testing.assert_allclose(mean, -1 + 2 * .6**steps)
        np.testing.assert_allclose(variance, .4 * (1 - .6**(2*steps)) / (1 - .6**2))
        grid, pdf = models.normal_grid(mean[-1], values["sd"][-1])
        self.assertAlmostEqual(np.sum(np.diff(grid) * (pdf[1:] + pdf[:-1]) / 2), 1., delta=1e-4)
        labels = ["1W", "2W", "1M", "2M", "3M", "6M", "9M", "1Y", "7 obs.", "Unconditional"]
        chart = diag.densities(dict.fromkeys(labels, (grid, pdf)), 1., "bp")
        styles = {s["name"]: s["lineStyle"] for s in chart["series"][:-1]}
        self.assertEqual(len({(v["color"], str(v["type"])) for v in styles.values()}), len(labels))
        self.assertGreater(styles["Unconditional"]["width"], styles["1Y"]["width"])
        for name in ("9M", "1Y", "Unconditional"):
            single = diag.densities({name: (grid, pdf)}, 1., "bp")
            self.assertEqual(single["legend"]["data"], [name])
            self.assertEqual(single["series"][0]["lineStyle"], styles[name])
            self.assertEqual(single["series"][-1]["markLine"]["data"], [{"xAxis": 1.}])
        draws = np.concatenate(list(models.path_batches([1.], fit, 10, 16384)))[:, 1:]
        # Estimate Monte Carlo error from 64 independent batches for both moments.
        for samples, expected in ((draws, mean), ((draws-mean)**2, variance)):
            batches = samples.reshape(64, -1, 10).mean(axis=1)
            np.testing.assert_array_less(abs(batches.mean(axis=0)-expected), 5*batches.std(axis=0, ddof=1)/8)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            next(models.path_batches([np.inf], fit, 2, 2))
        low, high = models.binomial_interval([0, 10], 10)
        np.testing.assert_allclose(low, [0., .7224672])
        np.testing.assert_allclose(high, [.2775328, 1.])

    def test_signed_ratios_and_zero_risk(self):
        values = dict(change=np.array([-1., 1.]), sd=np.array([.5, 0.]))
        ratios = models.trade_ratios(values, [21, 63], 252, 1, carry=1.2, cost=.15)
        self.assertAlmostEqual(ratios["sharpe"][0], -2.)
        self.assertAlmostEqual(ratios["annualized_sharpe"][0], -2*np.sqrt(12))
        self.assertAlmostEqual(ratios["adjusted"][0], -2.4)
        self.assertAlmostEqual(ratios["adjusted_annual"][0], -2.4*np.sqrt(12))
        self.assertTrue(all(np.isnan(v[1]) for v in ratios.values()))
        short = models.trade_ratios(values, [21, 63], 252, -1, carry=-1.2, cost=.15)
        self.assertAlmostEqual(short["adjusted"][0], (1. - 1.2/12 - 2*.15) / .5)
        self.assertTrue(np.isnan(models.trade_ratios(values, [21, 63], 252, None)["sharpe"]).all())


class PCAWorkflowChecks(unittest.TestCase):
    start, end = date(2023, 4, 1), date(2024, 12, 31)
    legs = ["DGS2", "DGS5", "DGS7"]

    def treasury(self, start=None):
        self.rows = data.read_local(TREASURY).splitlines()
        self.enterContext(patch.object(data, "local_files", return_value=[TREASURY]))
        self.read = self.enterContext(patch.object(data, "read_local", return_value=b"\n".join(self.rows)))
        app = fresh()
        self.assertNotIn("construction", [widget.key for widget in app.radio])
        app.multiselect(key="pca_files").set_value([TREASURY]).run()
        app.multiselect(key="pca_columns").set_value(self.legs + ["DGS10"]).run()
        app.date_input(key="pca_asof").set_value(self.end).run()
        app.date_input(key="pca_start").set_value(start or self.start).run()
        return app

    def panel(self, start=None, legs=None, *, changes=False):
        app = self.treasury(start)
        if changes:
            app.selectbox(key="pca_mode").select("Changes").run()
        use_curve(app)
        click(app, "next_structure")
        self.assertEqual(len(plotted(app.echarts_chart(key="pc_variance"))), 4)
        click(app, "next_factors")
        self.assertNotIn("pc_view", [w.key for w in app.selectbox])
        click(app, "next_idea")
        self.assertIsNone(app.selectbox(key="pc_view").value)
        self.assertNotIn("fit", app.session_state)
        app.selectbox(key="pc_view").select("PC3").run()
        self.assertIsNone(app.selectbox(key="pc_direction").value)
        app.selectbox(key="pc_direction").select("Decrease").run()
        click(app, "next_maturities")
        self.assertFalse(app.multiselect(key="pc_legs").value)
        self.assertNotIn("side", app.session_state)
        app.multiselect(key="pc_legs").set_value(legs or self.legs).run()
        click(app, "hedge")
        return app

    def test_trade_idea(self):
        app = self.treasury()
        use_curve(app)
        state = app.session_state
        b = state["basis"]
        scores, loadings = b["scores"].copy(), b["loadings"].copy()
        self.assertNotIn("pc_summary", state)
        headings = ["**Data**", "**Principal Component Analysis**", "**Trade Construction**",
                    "**Mean Reversion**", "**Trade Implementation**"]
        pages = [w.key for w in app.sidebar.button]
        self.assertFalse(app.sidebar.expander)
        self.assertEqual([h.value for h in app.sidebar.markdown], headings)
        click(app, "idea")
        summary = state["pc_summary"].copy()
        self.assertFalse(app.sidebar.expander)
        self.assertEqual([h.value for h in app.sidebar.markdown], headings)
        self.assertEqual([w.key for w in app.sidebar.button], pages)
        self.assertEqual([w.key for w in app.sidebar.button if w.proto.type == "primary"], ["idea"])
        self.assertEqual(pages[:3], ["sources", "curves", "individual"])
        self.assertNotIn("rich_cheap", pages)
        self.assertEqual(pages[3:11],
                         ["structure", "factors", "external", "idea", "maturities", "hedge", "exposure", "stability"])
        self.assertIsNone(app.selectbox(key="pc_view").value)
        self.assertTrue(app.dataframe[0].value.View.eq("No view").all())
        self.assertFalse(app.main.button or app.echarts_chart)
        app.selectbox(key="pc_view").select("PC3").run()
        self.assertIsNone(app.selectbox(key="pc_direction").value)
        self.assertFalse(app.main.button or app.echarts_chart)
        self.assertTrue(blocked(app, "hedge", "exposure", "stability"))
        click(app, "maturities")
        self.assertTrue(app.echarts_chart(key="pc_residuals"))
        self.assertFalse(app.multiselect or app.main.button)
        app.selectbox(key="pc_retain").select(4).run()
        state["pc_history"] = True
        app.run()
        self.assertTrue(app.dataframe[0].value["Relative value"].eq("Neutral").all())
        np.testing.assert_array_equal(app.dataframe[1].value.iloc[0, :2], [0., 0.])
        self.assertTrue(pd.isna(app.dataframe[1].value.at[0, "Z-score"]))
        click(app, "external")
        click(app, "next_idea")
        self.assertEqual(app.selectbox(key="pc_view").value, "PC3")

        self.assertAlmostEqual(summary.at["PC3", "SD"], 2.642, places=3)
        app.selectbox(key="pc_direction").select("Decrease").run()
        chart = app.echarts_chart(key="pc_idea_chart")
        self.assertEqual(chart.spec["yAxis"]["name"], "Yield change (bp)")
        bars = plotted(chart)
        self.assertEqual(list(bars.Maturity), ["2Y", "5Y", "7Y", "10Y"])
        np.testing.assert_allclose(bars["Factor 3"], [.83, -1.97, -.28, 1.53], atol=.005)
        np.testing.assert_allclose(bars["Factor 3"], -loadings.PC3 * scores.PC3.std())
        self.assertEqual(app.dataframe[0].value.View.tolist(), ["No view", "No view", "Decrease", "No view"])
        yields = app.dataframe[1].value
        self.assertEqual(list(yields), ["Maturity", "Eigenvector", "Yield change", "Bond price"])
        self.assertEqual(yields.Maturity.tolist(), bars.Maturity.tolist())
        np.testing.assert_array_equal(yields.Eigenvector, loadings.PC3)
        np.testing.assert_array_equal(yields["Yield change"], bars["Factor 3"])
        self.assertEqual(yields["Bond price"].tolist(), ["↓", "↑", "↑", "↓"])
        app.selectbox(key="pc_direction").select("Increase").run()
        np.testing.assert_array_equal(plotted(app.echarts_chart(key="pc_idea_chart"))["Factor 3"], -bars["Factor 3"])
        reverse = app.dataframe[1].value
        np.testing.assert_array_equal(reverse.Eigenvector, yields.Eigenvector)
        np.testing.assert_array_equal(reverse["Yield change"], -yields["Yield change"])
        self.assertEqual(reverse["Bond price"].tolist(), ["↑", "↓", "↓", "↑"])
        app.selectbox(key="pc_direction").select(None).run()
        self.assertEqual(len(app.dataframe), 1)
        self.assertFalse(app.main.button or app.echarts_chart)
        self.assertTrue(app.dataframe[0].value.View.eq("No view").all())
        app.selectbox(key="pc_direction").select("Increase").run()
        app.selectbox(key="pc_view").select("PC1").run()
        self.assertIsNone(app.selectbox(key="pc_direction").value)
        app.selectbox(key="pc_direction").select("Decrease").run()
        self.assertTrue(any("No earlier factors" in text.value for text in app.markdown))
        app.selectbox(key="pc_view").select(None).run()
        self.assertNotIn("pc_direction", state)
        self.assertFalse(app.main.button or app.echarts_chart)
        self.assertIs(state["basis"], b)
        pd.testing.assert_frame_equal(state["pc_summary"], summary)
        pd.testing.assert_frame_equal(b["scores"], scores)
        pd.testing.assert_frame_equal(b["loadings"], loadings)

        for route, legs in [("Directional bond selection", ["DGS2"]), ("Residual after three factors", list(b["x"]))]:
            app.selectbox(key="pc_view").select(route).run()
            self.assertNotIn("pc_direction", [w.key for w in app.selectbox])
            self.assertFalse(app.echarts_chart)
            click(app, "next_maturities")
            self.assertNotIn("pc_candidates", [t.key for t in app.dataframe])
            self.assertFalse(app.multiselect(key="pc_legs").value)
            app.multiselect(key="pc_legs").set_value(legs).run()
            click(app, "next_hedge")
            if len(legs) == 4:
                app.selectbox(key="pc_anchor").select("DGS5").run()
            self.assertEqual(len(app.dataframe[1].value.columns), 4 if len(legs) == 4 else 2)
            self.assertIsNone(app.selectbox(key="side").value)
            self.assertFalse(any("Suggested" in m.value for m in app.markdown))
            click(app, "idea")

    def test_two_factor_residuals(self):
        app = self.panel()
        click(app, "stability")
        click(app, "pc_confirm")
        state = app.session_state
        b, confirmed = state["basis"], state["confirmed"]
        click(app, "maturities")
        self.assertTrue(any("Factor 3 · Decrease · Butterfly · Hedge Factors 1 and 2" in m.value for m in app.markdown))
        self.assertEqual(app.subheader[0].value, "Two-factor residuals")
        self.assertEqual(len(app.echarts_chart), 1)
        table = app.dataframe[0].value
        self.assertEqual(table.Maturity.tolist(), ["2Y", "5Y", "7Y", "10Y"])
        self.assertEqual(table["Relative value"].tolist(), ["Rich", "Cheap", "Cheap", "Rich"])
        np.testing.assert_allclose(table["Residual (bp)"], [-1.41, 3.25, .62, -2.66], atol=.005)
        chart = app.echarts_chart(key="pc_residuals")
        self.assertEqual(chart.spec["series"][0]["type"], "bar")
        np.testing.assert_array_equal(plotted(chart).Residual, table["Residual (bp)"])

        fitted = b["x"].mean() + b["scores"].iloc[:, :2] @ b["loadings"].iloc[:, :2].T
        residual = b["x"].DGS5 - fitted.DGS5
        with patch.object(pca, "reconstruct", side_effect=AssertionError):
            state["pc_curves"] = state["pc_history"] = True
            app.run()
            app.selectbox(key="pc_residual_history").select("DGS5").run()
            for date in (residual.index[-1], residual.index[0]):
                app.selectbox(key="pc_display_date").select(date).run()
                candidates = app.dataframe(key="pc_candidates").value
                checked = state["pc_candidates"]["selection"]["rows"]
                self.assertEqual(candidates.Maturities.iloc[checked].tolist(), ["2Y–5Y–7Y"])
                curves = plotted(app.echarts_chart(key="pc_curve"))
                np.testing.assert_allclose(curves.Observed, b["x"].loc[date])
                np.testing.assert_allclose(curves.Reconstructed, fitted.loc[date])
                history = app.echarts_chart(key="pc_history_chart")
                np.testing.assert_allclose(plotted(history).iloc[:, 1], residual)
                line = history.spec["series"][0]
                self.assertEqual(line["markLine"]["data"][0]["yAxis"], 0)
                value, sd = residual.at[date], residual.std(ddof=1)
                np.testing.assert_allclose(line["markPoint"]["data"][0]["coord"], [date.timestamp() * 1000, value])
                np.testing.assert_allclose(app.dataframe[-1].value.iloc[0], [value, sd, (value - residual.mean()) / sd])
        self.assertTrue(app.dataframe(key="pc_candidates").value.iloc[:, 1:].isna().all().all())
        self.assertIs(state["basis"], b)
        self.assertIs(state["confirmed"], confirmed)
        self.assertEqual((state["pc_view"], state["pc_direction"]), ("PC3", "Decrease"))

    def test_maturity_screen(self):
        self.legs = ["DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7"]
        app = self.treasury()
        use_curve(app)
        state = app.session_state
        b = state["basis"]
        for pc, count in [("PC2", 28), ("PC3", 56), ("PC4", 70)]:
            click(app, "idea")
            app.selectbox(key="pc_view").select(pc).run()
            app.selectbox(key="pc_direction").select("Decrease").run()
            with patch.object(pca, "fit", side_effect=AssertionError):
                click(app, "next_maturities")
            table = app.dataframe(key="pc_candidates").value
            self.assertEqual(table.Maturities.nunique(), count)
            self.assertTrue(table[f"R² with {pc}"].is_monotonic_decreasing)
            self.assertFalse(app.multiselect(key="pc_legs").value)
            if pc == "PC2":
                self.assertEqual(table.Maturities.iloc[0], "6M–7Y")
                np.testing.assert_allclose(table.iloc[0, 1:].astype(float), [2.72338729, .99718632, .99794683])
        legs = ["DGS2", "DGS5", "DGS7", "DGS10"]
        row = table.Maturities.tolist().index("2Y–5Y–7Y–10Y")
        app.multiselect(key="pc_legs").set_value(legs[::-1]).run()
        self.assertEqual(state["pc_candidates"]["selection"]["rows"], [row])
        click(app, "hedge")
        app.selectbox(key="pc_anchor").select(legs[0]).run()
        manual = state["draft"]
        click(app, "maturities")
        self.assertEqual(state["pc_candidates"]["selection"]["rows"], [row])
        with patch.object(pca, "regressions", side_effect=AssertionError):
            for rows in ([], [row]):
                select_rows(app, "pc_candidates", rows)
                self.assertEqual(app.multiselect(key="pc_legs").value, legs if rows else [])
                self.assertEqual(state["pc_candidates"]["selection"]["rows"], rows)
        self.assertNotIn("draft", state)
        click(app, "hedge")
        self.assertIsNone(app.selectbox(key="pc_anchor").value)
        app.selectbox(key="pc_anchor").select(legs[0]).run()
        pd.testing.assert_series_equal(state["draft"]["weights"], manual["weights"])
        self.assertAlmostEqual(table.iloc[row]["R² with PC4"], state["draft"]["risk"].at["PC4", "R²"])
        self.assertIs(state["basis"], b)
        click(app, "maturities")
        app.multiselect(key="pc_legs").set_value(legs[:-1]).run()
        self.assertFalse(state["pc_candidates"]["selection"]["rows"])

    def test_factor_view_and_spread_direction(self):
        legs = ["DGS2", "DGS5", "DGS10"]
        app = self.panel(legs=legs)
        state = app.session_state
        weights = state["draft"]["weights"].copy()
        spread = state["draft"]["series"].copy()
        risk = state["draft"]["risk"]
        self.assertAlmostEqual(risk.at["PC3", "Exposure"], -1.25147, places=5)
        self.assertAlmostEqual(state["pc_summary"].at["PC3", "SD"], 2.64170, places=5)
        self.assertAlmostEqual(-risk.at["PC3", "1 SD"], 3.306, places=3)
        self.assertEqual(app.caption[0].value, "Factor 3 · Decrease · 2Y–5Y–10Y Butterfly")
        self.assertEqual([s.value for s in app.subheader],
                         ["PCA-neutral weights", "Factor sensitivities", "Spread definition"])
        self.assertIn("one-unit increase", app.subheader[1].proto.help)
        settings, = app.main.expander
        self.assertEqual(settings.label, "Advanced settings")
        self.assertFalse(settings.proto.expanded)
        self.assertEqual([c.key for c in settings.checkbox], ["pc_restrict", "pc_external_on"])
        self.assertEqual(settings.number_input[0].value, 1.)
        self.assertFalse(app.echarts_chart)
        self.assertIsNone(app.selectbox(key="side").value)
        self.assertTrue(app.dataframe[0].value["Bond position"].eq("—").all())
        np.testing.assert_allclose(weights[legs], [.39224, -1., .66197], atol=.000005)
        sensitivities = app.dataframe[1].value
        self.assertEqual(list(sensitivities), ["Maturity", "Factor 1", "Factor 2", "Factor 3"])
        self.assertEqual(sensitivities.Maturity.tolist(), ["2Y", "5Y", "10Y", "Total"])
        v = state["basis"]["loadings"].loc[legs].iloc[:, :3]
        np.testing.assert_allclose(sensitivities.iloc[:-1, 1:], v.mul(weights[legs], axis=0))
        np.testing.assert_allclose(sensitivities.iloc[-1, 1:].astype(float), weights[legs] @ v, atol=1e-14)
        formula = app.latex[0].value
        self.assertIn(r"P_t = 0.39224\tilde y_{\text{2Y},t} -\tilde y_{\text{5Y},t} "
                      r"+0.66197\tilde y_{\text{10Y},t}", formula)
        suggestion = next(m for m in app.markdown if "Suggested" in m.value)
        self.assertIn("Long spread", suggestion.value)
        self.assertIn("+3.306 bp", suggestion.proto.help)
        for side, positions in [("Long spread", ["Short", "Long", "Short"]),
                                ("Short spread", ["Long", "Short", "Long"])]:
            with patch.object(pca, "fit", side_effect=AssertionError):
                select(app, "Direction", side)
            table = app.dataframe[0].value
            self.assertEqual(table["Bond position"].tolist(), positions)
            np.testing.assert_array_equal(table["Yield coefficient"], weights[legs])
            pd.testing.assert_frame_equal(app.dataframe[1].value, sensitivities)
            self.assertEqual(app.latex[0].value, formula)
            pd.testing.assert_series_equal(state["draft"]["series"], spread)
            self.assertEqual(any("opposite exposure" in c.value for c in app.caption), side == "Short spread")

        select(app, "Direction", "Long spread")
        click(app, "stability")
        click(app, "pc_confirm")
        self.assertEqual(len(state["confirmed"]["series"]), 92)
        self.assertIsNone(diag.joint_stationarity(*state["tests"]["levels"])[0])
        self.assertTrue(blocked(app, *RESEARCH_PAGES))
        self.assertNotIn("fit", state)
        click(app, "hedge")
        app.checkbox(key="pc_restrict").check().run()
        self.assertIsNone(app.selectbox(key="side").value)
        self.assertIn("+3.305 bp", next(m.proto.help for m in app.markdown if "Suggested" in m.value))
        restricted = state["draft"]["weights"][legs]
        self.assertTrue(any("original PCA" in c.value for c in app.caption))
        np.testing.assert_allclose(app.dataframe[1].value.iloc[-1, 1:].astype(float), restricted @ v)
        app.number_input(key="pc_size").set_value(0.).run()
        self.assertTrue(app.warning)
        self.assertNotIn("draft", state)
        self.assertTrue(blocked(app, "exposure"))
        app.number_input(key="pc_size").set_value(2.).run()
        np.testing.assert_allclose(app.dataframe[0].value["Yield coefficient"], 2 * restricted)
        self.assertIn(r"-2\tilde y_{\text{5Y},t}", app.latex[0].value)
        click(app, "idea")
        app.selectbox(key="pc_direction").select("Increase").run()
        click(app, "next_maturities")
        app.multiselect(key="pc_legs").set_value(legs).run()
        click(app, "next_hedge")
        pd.testing.assert_series_equal(state["draft"]["weights"], weights)
        self.assertTrue(any("Suggested · Short spread" in m.value for m in app.markdown))
        state["draft"]["risk"].at["PC3", "1 SD"] = 0.
        app.run()
        self.assertFalse(any("Suggested" in m.value for m in app.markdown))

    def test_curve_comparison_and_factor_tables(self):
        app = fresh()
        app.multiselect(key="pca_files").set_value([TREASURY]).run()
        app.date_input(key="pca_start").set_value(self.start)
        app.date_input(key="pca_asof").set_value(self.end)
        for mode, months in (("Levels", 6), ("Changes", 3)):
            with self.subTest(mode=mode):
                app.selectbox(key="pca_mode").select(mode).run()
                use_curve(app)
                self.check_curve_and_factors(app)
                self.check_factor_histories(app, months)
                click(app, "sources")

    def test_external_correlations(self):
        app = self.treasury()
        use_curve(app)
        click(app, "external")
        app.multiselect(key="explore_files").set_value([TREASURY]).run()
        b = app.session_state["basis"]
        rows = [[np.nan, -1., 0., 1.], [-.003, .003, .126, np.nan]]
        fits = [ValueError() if pd.isna(r) else {"corr": r} for row in rows for r in row]
        with patch.object(pca, "regress", autospec=True, side_effect=fits):
            app.multiselect(key="explore_columns").set_value(["DGS2", "DGS5"]).run()
        main, details = [t for t in app.dataframe if "Factor" in t.value.columns[-1]]
        np.testing.assert_allclose(pd.concat([main.value, details.value[["Factor 4"]]], axis=1), rows)
        dates = b["scores"].index
        self.assertEqual(details.value.loc["DGS2"].tolist(), [len(dates), dates[0], dates[-1], 1.])
        for table, labels in ((main, [["—", "-1.00", "0.00"], ["0.00", "0.00", "+0.13"]]),
                              (details, [["+1.00"], ["—"]])):
            style = table.proto.arrow_data.styler
            display = convert_arrow_bytes_to_pandas_df(style.display_values)
            self.assertEqual(display.filter(like="Factor").values.tolist(), labels)
            self.assertNotRegex(style.styles, "row0_col0" if table is main else "col[012]|row1_col3")
        self.assertIn("rgb(172, 27, 42)", main.proto.arrow_data.styler.styles)
        self.assertIn("rgb(249, 249, 249)", main.proto.arrow_data.styler.styles)
        self.assertIn("rgb(0, 90, 60)", details.proto.arrow_data.styler.styles)
        with patch.dict(b, factors=b["factors"][:3]):
            app.run()
            counts = next(t for t in app.dataframe if "First match" in t.value)
            pd.testing.assert_frame_equal(counts.value, details.value.drop(columns="Factor 4"))
            self.assertFalse(counts.proto.arrow_data.styler.styles)

    def check_curve_and_factors(self, app):
        panel, b = app.session_state["panel"], app.session_state["basis"]
        levels = panel["levels"]
        click(app, "individual")
        dates = app.selectbox(key="pc_curve_date")
        self.assertEqual(dates.options, list(levels.index[::-1].strftime("%Y-%m-%d")))
        for day in (levels.index[-1], levels.index[0]):
            if day == levels.index[0]:
                dates.select(day).run()
            chart = app.echarts_chart(key="pc_observed_curve")
            self.assertEqual(chart.spec["xAxis"]["type"], "value")
            self.assertEqual(chart.spec["yAxis"]["name"], "Par yield (%)")
            curve = plotted(chart)
            np.testing.assert_allclose(curve.Years, panel["meta"].Maturity)
            np.testing.assert_allclose(curve.Yield, levels.loc[day] / 100)
        series = levels.iloc[:, 0]
        for key, expected in (("levels", series), ("changes", diag.changes(series))):
            pd.testing.assert_series_equal(observed(app.echarts_chart(key=key)), expected, check_names=False)
            self.assertIn(diag.summary(expected), [t.value for t in app.text])
        matrix, comparison = app.main.expander
        self.assertEqual(matrix.label, "Correlation matrix")
        self.assertFalse(matrix.proto.expanded)
        self.assertEqual(comparison.label, "Compare two series")
        self.assertFalse(comparison.proto.expanded)
        app.session_state["pc_correlations"] = app.session_state["pc_compare"] = True
        app.run()
        pd.testing.assert_frame_equal(app.expander(key="pc_correlations").dataframe[0].value, b["x"].corr())
        app.selectbox(key="pc_quotes_x").select("DGS2").run()
        self.assertNotIn("DGS2", app.selectbox(key="pc_quotes_y").options)
        app.selectbox(key="pc_quotes_y").select("DGS10").run()
        chart = app.echarts_chart(key="pc_quote_pair")
        points, = chart.spec["series"]
        self.assertEqual(points["type"], "scatter")
        self.assertFalse(points.get("label", {}).get("show"))
        self.assertEqual(points["encode"]["itemName"], 0)
        self.assertEqual(points["encode"]["tooltip"], [1, 2])
        quotes = plotted(chart)
        self.assertEqual(len(quotes), len(levels) - b["changes"])
        self.assertEqual(list(quotes.iloc[:, 0]), list(b["x"].index.strftime("%Y-%m-%d")))
        np.testing.assert_allclose(quotes.iloc[:, 1:], b["x"][["DGS2", "DGS10"]])
        self.assertEqual(app.selectbox(key="pc_curve_date").value, levels.index[0])
        self.assertEqual(app.selectbox(key="pc_individual").value, series.name)
        self.assertIs(b, app.session_state["basis"])
        click(app, "structure")
        self.assertEqual([w.key for w in app.selectbox], ["pc_extra"])
        self.assertFalse(app.main.expander or app.success or app.warning)
        self.assertFalse(any("Box 3.1" in c.value for c in app.caption))
        self.assertEqual(list(app.dataframe[1].value), ["Factor 1", "Factor 2", "Factor 3"])
        app.selectbox(key="pc_extra").select("PC6").run()
        variance, loadings = [t.value for t in app.dataframe]
        self.assertEqual(list(variance), ["Factor", "Eigenvalue (bp²)", "Explained variance",
                                          "Cumulative explained variance"])
        np.testing.assert_allclose(variance.iloc[:, 1], b["values"])
        np.testing.assert_allclose(variance.iloc[:, 2], 100 * b["shares"])
        np.testing.assert_allclose(variance.iloc[:, 3], 100 * b["shares"].cumsum())
        self.assertEqual(f"{variance.iloc[-1, 3]:.3f}%", "100.000%")
        bars = plotted(app.echarts_chart(key="pc_variance"))
        self.assertEqual(list(bars.iloc[:, 0]), [str(i + 1) for i in range(len(bars))])
        self.assertEqual(list(variance.Factor), [f"Factor {i + 1}" for i in range(len(bars))])
        np.testing.assert_allclose(bars["Explained variance"], variance.iloc[:, 2])
        self.assertEqual(list(loadings.index), list(curve.Tenor))
        self.assertEqual(list(loadings), ["Factor 1", "Factor 2", "Factor 3", "Factor 6"])
        np.testing.assert_allclose(loadings, b["loadings"][["PC1", "PC2", "PC3", "PC6"]])
        pd.testing.assert_frame_equal(plotted(app.echarts_chart(key="pc_loadings_chart")), loadings.reset_index())

    def check_factor_histories(self, app, months):
        b = app.session_state["basis"]
        with (patch.object(pca, "fit", side_effect=AssertionError),
              patch.object(diag, "stationarity", side_effect=AssertionError),
              patch.object(pca, "rolling_factors", wraps=pca.rolling_factors) as roll):
            click(app, "factors")
            scores = b["scores"][b["factors"]]
            chart = app.echarts_chart(key="pc_histories_chart")
            np.testing.assert_allclose(plotted(chart).iloc[:, 1:], scores.iloc[:, :3])
            self.assertEqual(chart.spec["series"][2]["yAxisIndex"], 1)
            summary, matrix = [t.value for t in app.dataframe]
            current = "Latest change" if b["changes"] else "Current"
            columns = [f"{current} (bp)", "Std. dev. (bp)", "Z-score"]
            if not b["changes"]:
                columns += ["OU mean (bp)", "Half-life (weeks)"]
            self.assertEqual(list(summary), columns)
            np.testing.assert_allclose(summary.iloc[:, 0], scores.iloc[-1])
            self.assertEqual(app.number_input(key="pc_roll_months").value, months)
            recent = scores.loc[scores.index > scores.index[-1] - pd.DateOffset(months=months)]
            np.testing.assert_allclose(matrix, recent.corr())
            roll.assert_not_called()
            app.selectbox(key="pc_solo").select("PC4").run()
            np.testing.assert_allclose(plotted(app.echarts_chart(key="pc_histories_chart")).iloc[:, 1], scores.PC4)
            app.session_state["pc_roll"] = True
            app.run()
            app.selectbox(key="pc_rolling_x").select("PC3").run()
            self.assertNotIn("Factor 3", app.selectbox(key="pc_rolling_y").options)
            app.selectbox(key="pc_rolling_y").select("PC2").run()
            app.number_input(key="pc_roll_months").set_value(3).run()
            chart = app.echarts_chart(key="pc_rolling_chart")
            self.assertEqual([chart.spec["yAxis"][k] for k in ("min", "max")], [-1, 1])
            recent = scores.loc[scores.index > scores.index[-1] - pd.DateOffset(months=3)]
            r = recent.PC3.corr(recent.PC2)
            self.assertAlmostEqual(plotted(chart).iloc[-1, 1], r)
            self.assertAlmostEqual(app.dataframe[1].value.loc["Factor 3", "Factor 2"], r)
            pd.testing.assert_frame_equal(app.dataframe[0].value, summary)
            self.assertNotIn("pc_view", [w.key for w in app.selectbox])
            click(app, "next_idea")
            self.assertIsNone(app.selectbox(key="pc_view").value)
            self.assertTrue(app.dataframe[0].value.View.eq("No view").all())
            pd.testing.assert_series_equal(app.dataframe[0].value["Z-score"], summary["Z-score"])
            self.assertIs(app.session_state["basis"], b)
            self.assertNotIn("draft", app.session_state)

    def test_failed_decomposition_and_recovery(self):
        app = self.panel()
        click(app, "stability")
        click(app, "pc_confirm")
        click(app, "sources")
        with patch.object(np.linalg, "eigh", side_effect=np.linalg.LinAlgError):
            app.selectbox(key="pca_mode").select("Changes").run()
            use_curve(app)
        self.assertFalse(app.exception)
        warning, = app.warning
        self.assertIn("did not converge", warning.value)
        self.assertIn("Check", warning.value)
        self.assertTrue(blocked(app, "individual", "structure", "factors", "idea", "spread"))
        for key in ("panel", "basis", "draft", "confirmed", "tests"):
            self.assertNotIn(key, app.session_state)
        click(app, "sources")
        app.selectbox(key="pca_mode").select("Levels").run()
        self.assertFalse(app.warning)
        use_curve(app)
        click(app, "next_structure")
        self.assertEqual(len(app.dataframe), 2)
        self.assertFalse(app.warning or app.main.expander)

    def test_factor_exposure(self):
        legs = ["DGS2", "DGS5", "DGS10"]
        app = self.panel(legs=legs)
        select(app, "Direction", "Long spread")
        click(app, "next_exposure")
        self.assertEqual(app.caption[0].value, "Factor 3 · Decrease · 2Y–5Y–10Y Butterfly")
        self.assertEqual([h.value for h in app.subheader],
                         ["Historical butterfly", "Factor regressions", "Explained variance"])
        self.assertEqual([h.value for h in app.main.markdown], ["**PCA-neutral**", "**DV01-neutral**"])
        self.assertIn("two wings", app.main.markdown[1].proto.help)
        history = plotted(app.echarts_chart(key="pc_position_history"))
        self.assertEqual(len(history), 92)
        summary, shares = (table.value for table in app.dataframe)
        self.assertEqual(list(summary), ["Current (bp)", "Mean (bp)", "Std. dev. (bp)", "Z-score"])
        np.testing.assert_allclose(summary.iloc[0], [-5.565067, 0, 3.310726, -1.680920], atol=1e-6)
        self.assertEqual(list(shares), ["Factor", "PCA-neutral R²", "DV01-neutral R²"])
        self.assertEqual(shares.Factor.tolist(), [f"Factor {i}" for i in range(1, 5)])
        np.testing.assert_allclose(shares["PCA-neutral R²"], [0, 0, .99714979, .00285021], atol=1e-8)
        np.testing.assert_allclose(shares["DV01-neutral R²"], [.05539078, .60185937, .34069319, .00205666], atol=1e-8)
        np.testing.assert_allclose(shares.iloc[:, 1:].sum(), 1.)
        for pc in ("PC1", "PC2"):
            self.assertEqual(app.echarts_chart(key=f"pc_exposure_P_{pc}").spec["title"]["subtext"],
                             "y = 0.000 · R² = 0.000")
        with (patch.object(pca, "fit", side_effect=AssertionError),
              patch.object(pca, "regressions", side_effect=AssertionError)):
            app.multiselect(key="pc_regression_factors").set_value(["PC1", "PC2", "PC3", "PC4"]).run()
            self.assertEqual(len(app.echarts_chart), 9)
            click(app, "hedge")
            select(app, "Direction", "Short spread")
            click(app, "next_exposure")
            pd.testing.assert_frame_equal(history, plotted(app.echarts_chart(key="pc_position_history")))
            pd.testing.assert_frame_equal(summary, app.dataframe[0].value)
            pd.testing.assert_frame_equal(shares, app.dataframe[1].value)

        click(app, "hedge")
        app.checkbox(key="pc_restrict").check().run()
        click(app, "next_exposure")
        original = app.dataframe[1].value["Restricted hedge R²"]
        np.testing.assert_allclose(original.iloc[:2], [6.27294e-6, 1.499363e-5], rtol=1e-6)
        self.assertIn("-0.000122x", app.echarts_chart(key="pc_exposure_P_PC1").spec["title"]["subtext"])
        self.assertEqual(app.main.expander[0].label, "Restricted PCA factors")
        np.testing.assert_allclose(app.dataframe[2].value["R²"], [0., 0., 1.], atol=1e-14)

        click(app, "idea")
        app.selectbox(key="pc_view").select("PC4").run()
        app.selectbox(key="pc_direction").select("Increase").run()
        click(app, "next_maturities")
        app.multiselect(key="pc_legs").set_value(self.legs + ["DGS10"]).run()
        click(app, "next_hedge")
        app.selectbox(key="pc_anchor").select("DGS5").run()
        click(app, "next_exposure")
        self.assertIn("PC4", app.multiselect(key="pc_regression_factors").value)
        self.assertEqual(len(app.echarts_chart), 9)
        self.assertTrue(app.echarts_chart(key="pc_exposure_P_PC4"))
        click(app, "next_stability")
        self.assertFalse(app.selectbox)
        self.assertEqual(len(app.echarts_chart), 8)
        self.assertTrue(app.echarts_chart(key="pc_stability_P_recent_PC4"))

    def test_butterfly_comparisons_and_dates(self):
        app = self.panel()
        state = app.session_state
        panel, b = state["panel"], state["basis"]
        levels = panel["levels"]
        self.assertEqual(len(levels), 92)
        self.assertEqual(levels.index[0].date(), date(2023, 4, 7))
        self.assertEqual(levels.index[-1].date(), self.end)
        pd.testing.assert_frame_equal(b["levels"], levels)
        pd.testing.assert_index_equal(b["scores"].index, levels.index)
        for wing in ("DGS7", "DGS10"):
            legs = ["DGS2", "DGS5", wing]
            if wing != "DGS7":
                click(app, "maturities")
                app.multiselect(key="pc_legs").set_value(legs).run()
                self.assertNotIn("confirmed", state)
                click(app, "hedge")
            click(app, "exposure")
            draft = state["draft"]
            self.assertEqual(len(app.echarts_chart), 7)
            np.testing.assert_allclose(plotted(app.echarts_chart[0]).iloc[:, 1], draft["position"])
            self.assertEqual(draft["legs"], legs)
            self.assertEqual(draft["weights"]["DGS5"], -1.)
            np.testing.assert_allclose(draft["benchmark"][legs], [.5, -1, .5])
            conventional = pca.project(b["levels"], b["center"], pca.weights(b, draft["benchmark"]))
            for pc in ("PC1", "PC2", "PC3"):
                limits = []
                for tag, y in (("P", draft["position"]), ("C", conventional)):
                    chart = app.echarts_chart(key=f"pc_exposure_{tag}_{pc}")
                    limits.append(chart.spec["yAxis"])
                    points = plotted(chart)
                    np.testing.assert_allclose(points.iloc[:, 1], b["scores"][pc])
                    np.testing.assert_allclose(points.iloc[:, 2], y.loc[b["scores"].index])
                self.assertEqual(*limits)
            click(app, "stability")
            self.assertNotIn("pc_roll", [e.key for e in app.expander])
            months = app.number_input(key="pc_roll_months").value
            dates, _ = pca.recent_correlations(b["scores"], months)
            for key, index in (("full", levels.index), ("recent", dates)):
                points = plotted(app.echarts_chart(key=f"pc_stability_P_{key}_PC1"))
                np.testing.assert_allclose(points.iloc[:, 1], b["scores"].PC1.loc[index])
            click(app, "pc_confirm")
            pd.testing.assert_index_equal(state["confirmed"]["series"].index, levels.index)
            np.testing.assert_array_equal(observed(app.echarts_chart(key="levels")), draft["position"])
            self.assertTrue(blocked(app, *RESEARCH_PAGES))

        click(app, "idea")
        app.selectbox(key="pc_direction").select("Increase").run()
        self.assertEqual(state["pc_direction"], "Increase")
        self.assertTrue(blocked(app, "hedge", "exposure", "stability", "spread"))
        for key in ("pc_legs", "draft", "confirmed", "tests", "side"):
            self.assertNotIn(key, state)

    def test_hedge_stability(self):
        for changes in (False, True):
            app = self.panel(legs=["DGS2", "DGS5", "DGS10"], changes=changes)
            state = app.session_state
            draft, b = state["draft"], state["basis"]
            select(app, "Direction", "Long spread")
            click(app, "next_exposure")
            self.assertEqual(app.main.expander[-1].label, "Scenarios")
            self.assertFalse(app.radio)
            click(app, "next_stability")
            self.assertEqual(app.segmented_control(key="pc_stability_view").value, "Spread correlations")
            self.assertFalse(app.main.expander or app.dataframe)
            selector = app.multiselect(key="pc_regression_factors")
            self.assertEqual(selector.options, b["factors"])
            self.assertEqual(selector.value, ["PC1", "PC2", "PC3"])
            self.assertNotIn("blocks", draft)
            self.assertEqual([c.key for c in app.echarts_chart],
                             [f"pc_stability_P_{period}_PC{i}" for i in (1, 2, 3) for period in ("full", "recent")])
            self.assertEqual([m.value for m in app.main.markdown][:2], ["**Full sample**", "**Last 6 months**"])
            self.assertEqual([c.value for c in app.caption if c.value.endswith(" observations")],
                             [("14 Apr 2023 – 31 Dec 2024 · 91" if changes else "7 Apr 2023 – 31 Dec 2024 · 92")
                              + " observations", "5 Jul 2024 – 31 Dec 2024 · 27 observations"])

            def factor_two():
                return (app.echarts_chart(key=f"pc_stability_P_{period}_PC2") for period in ("full", "recent"))

            left, right = factor_two()
            full, recent = plotted(left), plotted(right)
            for chart, data in ((left, full), (right, recent)):
                line = np.asarray(chart.spec["series"][1]["data"])
                for i, axis in enumerate(("xAxis", "yAxis")):
                    values = np.r_[data.iloc[:, i + 1], line[:, i]]
                    pad = np.ptp(values) * .06
                    np.testing.assert_allclose([chart.spec[axis][k] for k in ("min", "max")],
                                               [values.min() - pad, values.max() + pad])
                self.assertEqual(chart.spec["series"][0]["markPoint"]["data"][0]["coord"],
                                 recent.iloc[-1, 1:3].tolist())
            self.assertEqual((len(full), len(recent)), (91 if changes else 92, 27))
            self.assertEqual(recent.Label.iloc[[0, -1]].tolist(), ["2024-07-05", "2024-12-31"])
            pd.testing.assert_frame_equal(full.loc[full.Recent == 1].reset_index(drop=True), recent)
            np.testing.assert_array_equal(full.iloc[:, 1], b["scores"].PC2)
            y = draft["position"]
            np.testing.assert_array_equal(full.iloc[:, 2], y.diff().iloc[1:] if changes else y)
            self.assertEqual(full.columns[2], "Butterfly change (bp)" if changes else "Butterfly (bp)")
            intercept = f"{y.diff().mean():.3g}" if changes else "0.000"
            self.assertEqual(left.spec["title"]["subtext"], f"y = {intercept} · R² = 0.000 · Correlation = 0.000")
            equation = right.spec["title"]["subtext"]
            with (patch.object(pca, "fit", side_effect=AssertionError),
                  patch.object(pca, "regressions", side_effect=AssertionError)):
                selector.set_value(b["factors"]).run()
                self.assertEqual(len(app.echarts_chart), 8)
                self.assertTrue(app.echarts_chart(key="pc_stability_P_recent_PC4"))
            if changes:
                self.assertIn("Correlation = +0.404", equation)
            else:
                self.assertEqual(right.spec["title"]["text"], "Butterfly vs Factor 2 · Last 6 months")
                self.assertEqual(equation, "y = 0.249x + 6.073 · R² = 0.722 · Correlation = +0.850")
                for months, n, expected in [(6, 27, [.849661, .248828, .721923]),
                                            (3, 14, [.588268, .160142, .346059]),
                                            (12, 53, [.614642, .113951, .377785])]:
                    with (patch.object(pca, "fit", side_effect=AssertionError),
                          patch.object(pca, "regressions", wraps=pca.regressions) as regressions):
                        app.number_input(key="pc_roll_months").set_value(months).run()
                        self.assertEqual(regressions.call_count, int(months != 6))
                    current, window = factor_two()
                    self.assertEqual(current.spec["series"][1], left.spec["series"][1])
                    self.assertEqual(current.spec["title"], left.spec["title"])
                    all_points, subset = plotted(current), plotted(window)
                    self.assertEqual((len(all_points), len(subset)), (92, n))
                    pd.testing.assert_frame_equal(all_points[all_points.Recent == 1].reset_index(drop=True), subset)
                    x, y_window = subset.iloc[:, 1], subset.iloc[:, 2]
                    corr = x.corr(y_window)
                    slope, intercept = np.polyfit(x, y_window, 1)
                    np.testing.assert_allclose([corr, slope, corr**2], expected, atol=1e-6)
                    self.assertEqual(window.spec["title"]["subtext"], f"y = {slope:.3f}x + {intercept:.3f} · "
                                     f"R² = {corr**2:.3f} · Correlation = {corr:+.3f}")
                    self.assertEqual(app.main.markdown[1].value, f"**Last {months} months**")
                click(app, "factors")
                self.assertEqual(app.number_input(key="pc_roll_months").value, 12)
                app.number_input(key="pc_roll_months").set_value(6).run()
                click(app, "stability")
                self.assertEqual(app.number_input(key="pc_roll_months").value, 6)

            app.segmented_control(key="pc_stability_view").set_value("Eigenvectors over time").run()
            self.assertFalse(app.exception)
            selector, = app.selectbox
            self.assertEqual((selector.label, selector.value), ("Factor to check", "PC1"))
            selector.select("PC2").run()
            self.assertEqual([c.key for c in app.echarts_chart], ["pc_blocks_chart"])
            self.assertFalse(app.number_input)
            self.assertEqual(len(app.segmented_control), 1)
            summary, details = [t.value for t in app.dataframe]
            self.assertEqual(summary.Period.tolist(), ["Full sample", "Apr–Dec 2023", "2024"])
            self.assertEqual(summary.Observations.tolist(), [91, 38, 52] if changes else [92, 39, 53])
            self.assertEqual(summary.shape[1], 3)
            expected = ([[-.041177, -.325109], [.032139, .158901]] if changes else
                        [[-.131130, -2.157302], [.158039, 2.515043]])
            actual = np.column_stack([details.Exposure, summary.iloc[:, 2]])
            np.testing.assert_allclose(actual, [[0., 0.], *expected], atol=1e-6)
            with patch.object(pca, "fit", side_effect=AssertionError):
                app.selectbox(key="pc_stability_factor").select("PC3").run()
                bars = plotted(app.echarts_chart(key="pc_blocks_chart"))
                self.assertEqual(list(bars)[1:], ["2Y", "5Y", "7Y", "10Y"])
                self.assertTrue((bars.iloc[:, 1:].to_numpy() @ b["loadings"].PC3.to_numpy() > 0).all())
            app.segmented_control(key="pc_stability_view").set_value("Spread correlations").run()
            self.assertEqual(app.multiselect(key="pc_regression_factors").value, b["factors"])
            self.assertIs(b, state["basis"])
            self.assertIs(draft, state["draft"])
            self.assertEqual((state["pc_view"], state["pc_direction"], state["side"]),
                             ("PC3", "Decrease", "Long spread"))
            click(app, "hedge")
            select(app, "Direction", "Short spread")
            click(app, "stability")
            _, window = factor_two()
            self.assertEqual(window.spec["title"]["subtext"], equation)
            pd.testing.assert_frame_equal(plotted(window), recent)
            click(app, "pc_confirm")
            pd.testing.assert_series_equal(state["confirmed"]["series"], y)

    def test_display_all_or_selected_factors(self):
        self.legs = ["DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7"]
        self.end = date(2025, 12, 31)
        app = self.treasury(date(2000, 1, 1))
        use_curve(app)
        click(app, "idea")
        app.selectbox(key="pc_view").select("PC3").run()
        app.selectbox(key="pc_direction").select("Decrease").run()
        click(app, "maturities")
        app.multiselect(key="pc_legs").set_value(["DGS2", "DGS5", "DGS10"]).run()
        click(app, "hedge")
        select(app, "Direction", "Long spread")
        click(app, "exposure")
        factors = [f"PC{i}" for i in range(1, 9)]
        app.multiselect(key="pc_regression_factors").set_value(factors).run()
        self.assertEqual(len(app.echarts_chart), 17)
        click(app, "stability")
        self.assertEqual(len(app.echarts_chart), 16)
        with (patch.object(pca, "fit", side_effect=AssertionError),
              patch.object(pca, "regressions", side_effect=AssertionError)):
            app.multiselect(key="pc_regression_factors").set_value(["PC8", "PC4", "PC7"]).run()
            self.assertEqual([c.key for c in app.echarts_chart],
                             [f"pc_stability_P_{k}_PC{i}" for i in (4, 7, 8) for k in ("full", "recent")])
            self.assertEqual([m.value for m in app.main.markdown][:2], ["**Full sample**", "**Last 6 months**"])
            app.multiselect(key="pc_regression_factors").set_value([]).run()
            self.assertFalse(app.exception or app.echarts_chart)

    def test_short_stability_windows(self):
        app = self.panel(date(2024, 12, 1), changes=True)
        click(app, "stability")
        self.assertFalse(app.number_input)
        self.assertEqual([c.key for c in app.echarts_chart], [f"pc_stability_P_full_PC{i}" for i in (1, 2, 3)])
        self.assertFalse(app.dataframe)
        self.assertEqual(len(app.info), 1)
        app.segmented_control(key="pc_stability_view").set_value("Eigenvectors over time").run()
        self.assertFalse(app.exception or app.echarts_chart)
        self.assertEqual(len(app.info), 1)
        click(app, "pc_confirm")

    def test_shared_window_after_source_change(self):
        app = self.treasury()
        use_curve(app)
        click(app, "factors")
        app.number_input(key="pc_roll_months").set_value(12).run()
        click(app, "sources")
        app.date_input(key="pca_start").set_value(date(2024, 9, 1)).run()
        use_curve(app)
        click(app, "factors")
        self.assertEqual(app.number_input(key="pc_roll_months").value, 3)
        click(app, "sources")
        app.date_input(key="pca_start").set_value(date(2024, 10, 1)).run()
        use_curve(app)
        click(app, "factors")
        self.assertEqual(app.number_input(key="pc_roll_months").value, 2)

    def test_calendar_grouping_is_lazy(self):
        app = self.panel(date(2018, 1, 1))
        click(app, "stability")
        draft = app.session_state["draft"]
        app.segmented_control(key="pc_stability_view").set_value("Eigenvectors over time").run()
        self.assertEqual(list(draft["blocks"]), [1])
        app.segmented_control(key="pc_years").set_value(5).run()
        self.assertEqual(list(draft["blocks"]), [1, 5])
        self.assertEqual(app.dataframe[0].value.Observations.iloc[1:].sum(), len(draft["position"]))
        app.segmented_control(key="pc_stability_view").set_value("Spread correlations").run()
        self.assertEqual(app.number_input(key="pc_roll_months").value, 6)

    def test_source_dates_and_draft(self):
        app = self.panel(date(2024, 1, 1))
        state = app.session_state
        self.assertTrue(blocked(app, "spread"))
        self.assertFalse(app.button(key="bonds").disabled)
        click(app, "stability")
        click(app, "pc_confirm")
        self.assertFalse(app.button(key="diagnostics").disabled)
        click(app, "structure")
        app.selectbox(key="pc_extra").select("PC4").run()
        click(app, "maturities")
        app.selectbox(key="pc_display_date").select(state["basis"]["x"].index[3]).run()
        self.assertIn("confirmed", state)
        app.multiselect(key="pc_legs").set_value(["DGS2", "DGS5", "DGS10"]).run()
        self.assertNotIn("confirmed", state)
        click(app, "hedge")
        click(app, "stability")
        click(app, "pc_confirm")
        self.assertFalse(app.button(key="estimation").disabled)
        click(app, "sources")
        app.date_input(key="pca_start").set_value(self.start).run()
        for key in ("confirmed", "draft", "tests"):
            self.assertNotIn(key, state)
        use_curve(app)
        confirm_portfolio(app, {"DGS2": -1., "DGS5": 1.})
        history = state["confirmed"]["series"]
        pd.testing.assert_index_equal(history.index, state["panel"]["levels"].index)
        self.assertTrue(blocked(app, *RESEARCH_PAGES))
        click(app, "sources")
        app.date_input(key="pca_asof").set_value(date(2024, 12, 27)).run()
        self.assertNotIn("confirmed", state)
        pd.testing.assert_index_equal(state["references"]["Reference rates"]["panel"]["levels"].index, history.index[:-1])
        app.date_input(key="pca_asof").set_value(date(2023, 3, 31)).run()
        self.assertNotIn("basis", state)
        self.assertTrue(blocked(app, "structure", "spread"))

    def test_factor_scenarios_by_mode(self):
        app = self.treasury()
        for mode in ("Changes", "Levels"):
            app.selectbox(key="pca_mode").select(mode).run()
            use_curve(app)
            click(app, "idea")
            self.assertIsNone(app.selectbox(key="pc_view").value)
            self.assertNotIn("pc_direction", app.session_state)
            b = app.session_state["basis"]
            changes = mode == "Changes"
            labels = ["Positive shock (+1 SD)", "Negative shock (−1 SD)"] if changes else ["Increase", "Decrease"]
            column = "Yield contribution (bp)" if changes else "Yield change"
            for pc in ("PC3", "PC4"):
                app.selectbox(key="pc_view").select(pc).run()
                direction = app.selectbox(key="pc_direction")
                self.assertIsNone(direction.value)
                self.assertEqual(direction.options, labels)
                direction.select("Decrease").run()
                self.assertEqual(app.dataframe[0].value.View.at[f"Factor {pc[2:]}"], labels[1])
                yields = app.dataframe[1].value
                self.assertEqual(list(yields), ["Maturity", "Eigenvector", column, "Bond price"])
                expected = -b["loadings"][pc] * np.sqrt(b["values"][pc])
                np.testing.assert_array_equal(yields.Eigenvector, b["loadings"][pc])
                np.testing.assert_allclose(yields[column], expected)
                np.testing.assert_array_equal(yields[column], plotted(app.echarts_chart(key="pc_idea_chart")).iloc[:, 1])
                arrows = ["↑" if x < 0 else "↓" if x > 0 else "—" for x in expected]
                self.assertEqual(yields["Bond price"].tolist(), arrows)
            click(app, "next_maturities")
            self.assertEqual(any("Relative value" in t.value for t in app.dataframe), not changes)
            self.assertTrue(any(labels[1] in m.value for m in app.markdown))
            click(app, "sources")

    def test_changes_and_existing_portfolio(self):
        app = self.panel()
        click(app, "sources")
        app.selectbox(key="pca_mode").select("Changes").run()
        use_curve(app)
        click(app, "factors")
        self.assertEqual([n.key for n in app.number_input], ["pc_roll_months"])
        click(app, "next_idea")
        self.assertIsNone(app.selectbox(key="pc_view").value)
        self.assertEqual(list(app.dataframe[0].value), ["Z-score", "View"])
        self.assertNotIn("pc_direction", app.session_state)
        app.selectbox(key="pc_view").select("PC2").run()
        app.selectbox(key="pc_direction").select("Increase").run()
        b = app.session_state["basis"]
        chart = app.echarts_chart(key="pc_idea_chart")
        self.assertEqual(chart.spec["yAxis"]["name"], "Contribution to change (bp)")
        self.assertEqual(app.dataframe[0].value.View.at["Factor 2"], "Positive shock (+1 SD)")
        np.testing.assert_array_equal(app.dataframe[1].value["Yield contribution (bp)"], plotted(chart)["Factor 2"])
        np.testing.assert_allclose(plotted(chart)["Factor 2"], b["loadings"].PC2 * np.sqrt(b["values"].PC2))
        click(app, "next_maturities")
        date = pd.Timestamp("2024-06-28")
        app.selectbox(key="pc_display_date").select(date).run()
        grid, = app.dataframe
        self.assertEqual(list(grid.value), ["Maturities", "Change Z-score", "R² with PC2", "R² last 6 months"])
        w = pca.hedge(b, self.legs[:2], "DGS5", target="PC2")
        y = b["x"].loc[:date] @ w
        score = b["scores"].PC2.loc[:date]
        recent = y[y.index > date - pd.DateOffset(months=6)]
        np.testing.assert_allclose(grid.value.set_index("Maturities").loc["2Y–5Y"],
                                   [(y.iloc[-1] - y.mean()) / y.std(), y.corr(score)**2, recent.corr(score)**2])
        app.multiselect(key="pc_legs").set_value(self.legs[:2]).run()
        click(app, "next_hedge")
        click(app, "next_exposure")
        levels = plotted(app.echarts_chart[0]).iloc[:, 1]
        self.assertEqual(len(levels), 92)
        chart = app.echarts_chart(key="pc_exposure_P_PC2")
        self.assertEqual(chart.spec["xAxis"]["name"], "Factor 2 change (bp)")
        self.assertEqual(chart.spec["yAxis"]["name"], "Spread change (bp)")
        np.testing.assert_allclose(plotted(chart).iloc[:, 1], b["scores"].PC2)
        np.testing.assert_allclose(plotted(chart).iloc[:, 2], levels.diff().iloc[1:])
        click(app, "idea")
        app.selectbox(key="pc_view").select("Existing portfolio").run()
        self.assertNotIn("pc_direction", [w.key for w in app.selectbox])
        self.assertFalse(app.echarts_chart)
        click(app, "next_hedge")
        app.multiselect(key="pc_legs").set_value(self.legs[:2]).run()
        for name, value in zip(self.legs, (-1., 2.)):
            app.number_input(key=f"pc_weight_Signed quote weight_{name}").set_value(value).run()
        self.assertFalse(any("Suggested" in m.value for m in app.markdown))
        self.assertIsNone(app.selectbox(key="side").value)
        click(app, "exposure")
        self.assertEqual(len(app.echarts_chart), 4)
        self.assertEqual(list(app.dataframe[1].value), ["Factor", "Portfolio R²"])
        np.testing.assert_allclose(plotted(app.echarts_chart[0]).iloc[:, 1], app.session_state["draft"]["position"])
        click(app, "stability")
        click(app, "pc_confirm")
        state = app.session_state
        b, levels = state["basis"], state["panel"]["levels"]
        self.assertEqual(len(b["scores"]), 91)
        pd.testing.assert_frame_equal(b["x"], levels.diff().iloc[1:])
        y = 2 * levels.DGS5 - levels.DGS2
        expected = y - y.mean()
        np.testing.assert_allclose(state["confirmed"]["series"], expected, atol=1e-12)
        self.assertIsNone(state["side"])
        click(app, "sources")
        app.selectbox(key="pca_unit").select("bp").run()
        self.assertNotIn("confirmed", state)
        self.assertNotIn("tests", state)

    def test_external_residual(self):
        app = self.panel()
        state = app.session_state
        b = state["basis"]
        select(app, "Direction", "Long spread")
        app.checkbox(key="pc_external_on").check().run()
        self.assertIsNone(app.selectbox(key="side").value)
        self.assertFalse(any("Suggested" in m.value for m in app.markdown))
        app.selectbox(key="pc_external_files").select(TREASURY).run()
        app.selectbox(key="pc_external_columns").select("DGS1").run()
        self.assertNotIn("confirmed", state)
        click(app, "stability")
        self.assertNotIn("pc_confirm", [btn.key for btn in app.button])
        click(app, "hedge")
        app.checkbox(key="pc_residual").check().run()
        self.assertFalse(any("Suggested" in m.value for m in app.markdown))
        self.assertFalse(app.echarts_chart)
        self.assertTrue(blocked(app, "bonds"))
        click(app, "exposure")
        np.testing.assert_allclose(plotted(app.echarts_chart[-1]).iloc[:, 1], state["draft"]["series"])
        self.assertTrue(any("Final residual" in h.value for h in app.subheader))
        state["pc_scenarios"] = True
        app.run()
        self.assertTrue(any("internal basket P only" in c.value for c in app.caption))
        self.assertFalse(any("futures" in c.value for c in app.caption))
        click(app, "stability")
        app.number_input(key="pc_roll_months").set_value(1).run()
        self.assertEqual(len(app.echarts_chart), 12)
        self.assertFalse(app.dataframe)
        self.assertEqual([m.value for m in app.main.markdown].count("**Last month**"), 2)
        residual = plotted(app.echarts_chart(key="pc_stability_e_recent_PC1"))
        self.assertEqual(len(residual), 5)
        np.testing.assert_allclose(plotted(app.echarts_chart(key="pc_stability_e_full_PC1")).iloc[:, 2],
                                   state["draft"]["series"])
        click(app, "pc_confirm")
        position = state["confirmed"]
        y = pca.project(state["panel"]["levels"], b["center"], position["weights"])
        raw = data.parse_csv(self.read.return_value, TREASURY)
        x, _ = data.clean(raw, next(i for i, name in raw.labels.items() if name == "DGS1"))
        result = pca.external_hedge(y, x.loc[str(self.start):str(self.end)])
        pd.testing.assert_series_equal(position["series"], result["series"])
        self.assertAlmostEqual(position["external"]["slope"], result["slope"])
        self.assertTrue(any("Engle" in c.value for c in app.caption))
        later = pca.observed_path(state["panel"], b, position, 52)
        levels = state["panel"]["later"]
        projected = pca.project(levels, b["center"], position["weights"])
        expected = projected - result["intercept"] - result["slope"] * x.reindex(levels.index)
        np.testing.assert_allclose(later, expected.iloc[:52].dropna())
        # A single file can supply both the panel and external hedge.
        self.read.return_value = b"\n".join(line for line in self.rows if line[:10] < b"2025-01-06"
                                          or line[:10] > b"2025-01-10")
        click(app, "exposure")
        self.assertEqual(state["page"], "sources")
        click(app, "exposure")
        self.assertEqual(state["page"], "hedge")
        self.assertIs(position, state["confirmed"])
        self.assertNotIn(pd.Timestamp("2025-01-10"), position["external"]["later"].index)
        app.selectbox(key="pc_external_columns").select("DGS3").run()
        self.assertNotIn("confirmed", state)
        self.assertIs(b, state["basis"])

    def test_source_removal_after_confirmation(self):
        app = self.panel(date(2024, 1, 1))
        click(app, "stability")
        click(app, "pc_confirm")
        click(app, "estimation")
        click(app, "estimate")
        click(app, "passage")
        app.number_input(key="passage_count").set_value(50).run()
        click(app, "run_passage")
        state = app.session_state
        state["bond_issues"] = {}
        click(app, "sources")
        keys = ("panel", "draft", "confirmed", "tests", "fit", "passage_result", "bond_issues")
        for key in keys:
            self.assertIn(key, state)
        app.multiselect(key="pca_files").set_value([]).run()
        for key in keys:
            self.assertNotIn(key, state)

    def test_confirmed_position_and_later_observations(self):
        tests = self.enterContext(patch.object(diag, "stationarity", wraps=diag.stationarity))
        app = self.panel(date(2024, 1, 1))
        state = app.session_state
        self.assertIsNone(app.selectbox(key="side").value)
        select(app, "Direction", "Long spread")
        click(app, "stability")
        click(app, "pc_confirm")
        self.assertEqual(state["side"], "Long spread")
        confirmed = state["confirmed"]
        sample = confirmed["series"]
        basis = state["basis"]
        pd.testing.assert_index_equal(sample.index, basis["levels"].index)
        pd.testing.assert_series_equal(tests.call_args_list[0].args[0], sample)
        self.assertEqual(sample.attrs["frequency"], "Weekly")
        click(app, "diagnostics")
        self.assertEqual(len(app.echarts_chart), 2)
        click(app, "estimation")
        with patch.object(models, "fit_ou", wraps=models.fit_ou) as estimate:
            click(app, "estimate")
            estimate.assert_called_once()
            self.assertIs(estimate.call_args.args[0], sample)
        click(app, "next_distributions")
        self.assertNotIn("simulation", state)
        self.assertNotIn("side", [w.key for w in app.selectbox])
        self.assertNotIn("Observed", forecast_path(app))
        app.checkbox(key="pc_overlay").check().run()
        path = forecast_path(app)
        future = path[path.index > 0]
        self.assertIn(52 / 12, future.index)
        values, _ = models.conditional_distributions(state["fit"], sample.iloc[-1], future.index)
        np.testing.assert_allclose(path.History.dropna(), sample)
        self.assertEqual(path.History.loc[0], path.Mean.loc[0])
        np.testing.assert_allclose(future.Mean, values["mean"])
        np.testing.assert_allclose(future["+2 SD"], values["mean"] + 2 * values["sd"])
        np.testing.assert_allclose(path["Long-run mean"], state["fit"]["mu"])
        history = path.loc[path.History.notna(), "Hover"]
        self.assertEqual(history.tolist(), [f"{date:%Y-%m-%d}\nObserved level  {x:.6g} bp"
                                            for date, x in sample.items()])
        for i, tip in enumerate(future.Hover):
            self.assertIn(f"Expected gross P&L  {values['change'][i]:+.6g} bp", tip)
            self.assertIn(f"Gross P&L at adverse band  {future['−2 SD'].iloc[i] - sample.iloc[-1]:+.6g} bp", tip)
        self.assertIn(f"Observed level  {path.Observed.loc[1]:.6g} bp", future.Hover.iloc[0])
        terminal = forecast_table(app)
        gross = forecast_table(app, "Sharpe ratio")
        click(app, "passage")
        app.number_input(key="passage_count").set_value(100).run()
        click(app, "run_passage")
        self.assertTrue(any("calendar days" in c.value for c in app.caption))
        click(app, "next_bonds")
        self.assertEqual(app.title[0].value, "Bond Selection & Carry")
        self.assertEqual(state["side"], "Long spread")
        click(app, "execution")
        self.assertEqual(state["side"], "Long spread")
        app.number_input(key="carry").set_value(.5)
        app.number_input(key="cost").set_value(.15).run()
        select(app, "Stop type", "No stop")
        select(app, "Size rule", "One unit")
        click(app, "evaluate")
        result = state["execution_result"]
        click(app, "distributions")
        self.assertFalse(app.number_input)
        pd.testing.assert_frame_equal(gross, forecast_table(app, "Sharpe ratio"))
        pd.testing.assert_series_equal(path.Hover, forecast_path(app).Hover)
        click(app, "execution")
        self.assertEqual(app.number_input(key="carry").value, .5)
        self.assertEqual(app.number_input(key="cost").value, .15)
        self.assertIs(state["execution_result"], result)
        click(app, "passage")
        click(app, "run_passage")
        self.assertIn("execution_result", state)
        # Withhold the Friday in the entry week and the entire following week.
        self.read.return_value = b"\n".join(r for r in self.rows if not b"2025-01-01" <= r[:10] <= b"2025-01-10")
        click(app, "sources")
        click(app, "distributions")
        app.checkbox(key="pc_overlay").check().run()
        updated = forecast_path(app)
        self.assertTrue(np.isnan(updated.Observed.loc[1]))
        self.assertNotIn("Observed level", updated.Hover.loc[1])
        self.assertTrue(np.isfinite(path.Observed.loc[1]))
        pd.testing.assert_series_equal(path.Mean, updated.Mean)
        self.assertEqual(state["confirmed"]["identity"], confirmed["identity"])
        click(app, "individual")
        app.selectbox(key="pc_curve_date").select(sample.index[0]).run()
        state["pc_compare"] = True
        app.run()
        app.selectbox(key="pc_quotes_y").select("DGS10").run()
        fit, result = state["fit"], state["execution_result"]
        calls = tests.call_count
        click(app, "factors")
        app.number_input(key="pc_roll_months").set_value(3).run()
        click(app, "next_idea")
        self.assertEqual(app.selectbox(key="pc_view").value, "PC3")
        self.assertEqual(app.selectbox(key="pc_direction").value, "Decrease")
        self.assertEqual(state["side"], "Long spread")
        self.assertEqual(tests.call_count, calls)
        self.assertIs(fit, state["fit"])
        self.assertIs(result, state["execution_result"])
        self.assertIs(basis, state["basis"])
        self.assertIs(confirmed, state["confirmed"])
        self.assertIn("execution_result", state)
        click(app, "maturities")
        app.selectbox(key="pc_display_date").select(state["basis"]["x"].index[4]).run()
        click(app, "stability")
        self.assertEqual(app.number_input(key="pc_roll_months").value, 3)
        app.number_input(key="pc_roll_months").set_value(12).run()
        app.segmented_control(key="pc_stability_view").set_value("Eigenvectors over time").run()
        app.selectbox(key="pc_stability_factor").select("PC4").run()
        self.assertEqual(app.button(key="next_spread").label, "View spread")
        self.assertIs(state["execution_result"], result)
        self.assertIs(state["confirmed"], confirmed)
        self.assertIs(state["fit"], fit)
        click(app, "hedge")
        self.assertEqual(state["carry"], .5)
        with patch.object(models, "fit_ou", side_effect=AssertionError):
            select(app, "Direction", "Short spread")
            for key in ("execution_result", "carry", "stop_type", "size_rule"):
                self.assertNotIn(key, state)
            click(app, "distributions")
        self.assertFalse(app.number_input)
        self.assertEqual(state["cost"], .15)
        self.assertIs(state["confirmed"], confirmed)
        self.assertIs(state["fit"], fit)
        for i, tip in enumerate(forecast_path(app).Hover.loc[future.index]):
            self.assertIn(f"Expected gross P&L  {-values['change'][i]:+.6g} bp", tip)
            self.assertIn(f"Gross P&L at adverse band  {sample.iloc[-1] - future['+2 SD'].iloc[i]:+.6g} bp", tip)
        pd.testing.assert_frame_equal(terminal, forecast_table(app))
        np.testing.assert_allclose(forecast_table(app, "Sharpe ratio")[SHARPE_COLUMNS], -gross[SHARPE_COLUMNS])
        click(app, "hedge")
        select(app, "Direction", None)
        click(app, "distributions")
        self.assertEqual(len(app.metric), 2)
        self.assertEqual(len(app.dataframe), 1)
        self.assertIn("Observed", forecast_path(app))
        self.assertFalse(forecast_path(app).Hover.str.contains("P&L").any())
        pd.testing.assert_frame_equal(terminal, forecast_table(app))
        app.checkbox(key="pc_overlay").uncheck().run()
        pd.testing.assert_frame_equal(terminal, forecast_table(app))
        click(app, "hedge")
        app.checkbox(key="pc_restrict").check().run()
        self.assertIsNone(app.selectbox(key="side").value)
        for key in ("confirmed", "tests", "fit", "passage_result", "execution_result"):
            self.assertNotIn(key, state)


class WorkflowChecks(unittest.TestCase):
    def setUp(self):
        # Keep the actual estimation, forecasts and trading controls on six observations.
        self.tests = self.enterContext(patch.object(diag, "stationarity", return_value=STATIONARY))
        self.app = fresh()

    def spread(self, frequency="Weekly", unit="bp", last=1.):
        freq = {"Daily": "D", "Weekly": "W", "Monthly": "MS", "Quarterly": "QS", "Annual": "YS"}
        dates = pd.date_range("2024-01-01", periods=6, freq=freq[frequency])
        series = pd.Series([1., 2., 4., 3., 2., last], name="Basket", index=dates)
        series.attrs.update(frequency=frequency, unit=unit)
        return seed_spread(self.app, series)


    def test_screen_versions_reset_fit_and_results(self):
        app = self.spread()
        app.session_state["fit"] = app.session_state["passage_result"] = {}
        self.tests.reset_mock()
        with patch.object(diag, "STATIONARITY_SPECIFICATION", "changed"):
            app.run()
        self.assertNotIn("fit", app.session_state)
        self.assertNotIn("passage_result", app.session_state)
        self.assertEqual([len(c.args[0]) for c in self.tests.call_args_list], [6, 5])

    def test_frequency_follows_the_retained_dates(self):
        app = self.spread()
        state = app.session_state
        panel = state["panel"]
        # A missing sampling period needs the declared equal-time convention or a regular interval.
        levels = state["confirmed"]["series"].drop(state["confirmed"]["series"].index[1])
        seed_spread(app, levels)
        state["panel"]["equal_time"] = False
        app.run()
        self.assertTrue(blocked(app, *RESEARCH_PAGES))
        state["panel"]["equal_time"] = True
        app.run()
        self.assertFalse(app.button(key="estimation").disabled)
        self.assertEqual(state["confirmed"]["series"].attrs["frequency"], panel["frequency"])
        app = self.spread("Monthly")
        click(app, "estimation")
        click(app, "estimate")
        self.assertEqual(app.dataframe[0].value.Unit["half_life"], "months")

    def test_sharpe_annualization_by_frequency(self):
        for frequency in data.FREQUENCIES:
            with self.subTest(frequency=frequency):
                app = self.spread(frequency)
                app.session_state["side"] = "Long spread"
                click(app, "estimation")
                click(app, "estimate")
                click(app, "distributions")
                table, ratios = forecast_table(app), forecast_table(app, "Sharpe ratio")
                self.assertEqual(ratios.columns.tolist(), ["Horizon", *SHARPE_COLUMNS])
                self.assertEqual(ratios.Horizon.tolist(), table.Horizon.tolist())
                weeks = [252/5, 252/10] if frequency == "Daily" else [52, 26]
                factors = np.sqrt([*weeks, 12, 6, 4, 2, 4/3, 1])
                raw = table["Expected change"] / table["Std. dev."]
                np.testing.assert_allclose(ratios["Sharpe ratio"], raw)
                np.testing.assert_allclose(ratios["Annualized Sharpe ratio"], raw * factors)
                step = 5 if frequency == "Daily" else data.FREQUENCIES[frequency] / 52
                path = forecast_path(app)
                self.assertIn("Horizon  1W", path.at[step, "Hover"])
                self.assertIn(f"Expected gross P&L  {table['Expected change'][0]:+.6g} bp", path.at[step, "Hover"])
                self.assertFalse(any("Expected gross P&L" in m.value for m in app.markdown))
                self.assertAlmostEqual(float(app.metric[2].value), app.session_state["fit"]["mu"] - 1, places=4)

    def test_distributions_and_sample_change(self):
        app = self.spread("Monthly")
        self.assertTrue(blocked(app, "distributions"))
        click(app, "estimation")
        click(app, "estimate")
        fit = app.session_state["fit"]
        with patch.object(models, "fit_ou") as refit, patch.object(models, "precision") as simulate:
            click(app, "distributions")
            refit.assert_not_called()
            simulate.assert_not_called()
        self.assertNotIn("simulation", app.session_state)
        self.assertFalse(any("One week" in c.value for c in app.caption))
        self.assertTrue(any("between observations" in h.value for h in app.html))
        self.assertEqual(len(app.metric), 2)
        self.assertEqual([e.label for e in app.main.expander], ["Conditional densities and probabilities"])
        self.assertEqual(len(app.dataframe), 1)
        self.assertNotIn("side", [w.key for w in app.selectbox])
        self.assertNotIn("run_forecast", [w.key for w in app.button])
        self.assertFalse(app.number_input)
        rows = forecast_table(app)
        self.assertEqual(rows.columns.tolist(), ["Horizon", *FORECAST_COLUMNS])
        np.testing.assert_allclose(rows["P(increase)"] + rows["P(decrease)"], 1.)
        labels = ["1W", "2W", "1M", "2M", "3M", "6M", "9M", "1Y"]
        self.assertEqual(rows.Horizon.tolist(), labels)
        n = np.array([12/52, 24/52, 1, 2, 3, 6, 9, 12])
        np.testing.assert_allclose(rows["Expected level"], fit["mu"] + (1 - fit["mu"]) * fit["b"]**n)
        month = rows.set_index("Horizon").loc["1M", ["Expected change", "Std. dev."]]
        np.testing.assert_allclose(month, models.moments(fit, 1))

        chart = app.echarts_chart(key="densities")
        lines = chart.spec["series"]
        self.assertEqual(chart.spec["legend"]["data"], labels + ["Unconditional"])
        self.assertEqual(lines[-1]["markLine"]["data"], [{"xAxis": 1}])
        self.assertEqual(lines[-2]["lineStyle"]["type"], "dashed")
        points = plotted(chart)
        means = [*rows["Expected level"], fit["mu"]]
        sds = [*rows["Std. dev."], np.sqrt(fit["v"] / (1 - fit["b"]**2))]
        for line, mean, sd in zip(lines[:-1], means, sds, strict=True):
            x, y = (points[line["encode"][key]] for key in ("x", "y"))
            self.assertAlmostEqual(x.iloc[y.argmax()], mean)
            self.assertAlmostEqual(y.max(), 1 / (sd * np.sqrt(2 * np.pi)))
            np.testing.assert_allclose([x.min(), x.max()], [mean - 4 * sd, mean + 4 * sd])
        path = forecast_path(app)
        tooltip = app.echarts_chart(key="conditional_path").spec["tooltip"]
        self.assertEqual(tooltip["trigger"], "axis")
        self.assertEqual(tooltip["formatter"], "{@Hover}")
        for step, label, mean, sd in zip(n, labels, means, sds):
            self.assertEqual(path.at[step, "Hover"].splitlines(), [
                f"Horizon  {label}", f"Expected level  {mean:.6g} bp",
                f"Lower band (−2 SD)  {mean - 2*sd:.6g} bp", f"Upper band (+2 SD)  {mean + 2*sd:.6g} bp"])
        self.assertIn("Horizon  5 months", path.at[5, "Hover"])
        app.session_state["side"] = "Long spread"
        with patch.object(models, "trade_ratios", wraps=models.trade_ratios) as ratios:
            app.run()
            ratios.assert_called_once()
            self.assertEqual(len(ratios.call_args.args), 4)
        self.assertFalse(app.number_input)
        self.assertEqual([e.label for e in app.main.expander],
                         ["Conditional densities and probabilities", "Ex ante Sharpe ratio"])
        sharpe = forecast_table(app, "Sharpe ratio")
        self.assertEqual(sharpe.Horizon.tolist(), labels)
        app.checkbox(key="show_sharpe").check().run()
        self.assertEqual(len(app.echarts_chart), 3)
        np.testing.assert_allclose(plotted(app.echarts_chart[-1]), np.column_stack([n, sharpe[SHARPE_COLUMNS]]))
        app.session_state["fit"] = dict(fit, mu=1.)
        app.run()
        np.testing.assert_array_equal(forecast_table(app, "Sharpe ratio")[SHARPE_COLUMNS].to_numpy(), 0)
        self.assertIn("Expected gross P&L  +0 bp", forecast_path(app).at[1, "Hover"])
        self.assertEqual(float(app.metric[2].value), 0)
        seed_spread(app, app.session_state["confirmed"]["series"].iloc[:-1])
        self.assertNotIn("fit", app.session_state)
        self.assertTrue(blocked(app, "distributions"))

    def test_passage_workflow(self):
        def order(ran):
            keys = ["passage_grid", "passage_levels", "passage_target", "passage_stop", "passage_settings",
                    "passage_steps", "passage_count", "passage_seed", "passage_questions", "passage_from",
                    "passage_to", "passage_direction", "passage_probability", "run_passage"]
            if ran:
                keys.extend(["passage_level", "passage_view", "passage_plot", "passage_details"])
            self.assertEqual([w.key for w in app.main if w.key in keys], keys)

        app = self.spread("Monthly")
        self.assertTrue(blocked(app, "passage"))
        click(app, "estimation")
        click(app, "estimate")
        fit = app.session_state["fit"]
        with (patch.object(models, "first_passage_times", wraps=models.first_passage_times) as simulate,
              patch.object(models, "fit_ou") as refit):
            click(app, "passage")
            self.assertEqual(app.button(key="passage").label, "First Passage Times")
            order(False)
            self.assertEqual(app.metric[2].value, "—")
            self.assertFalse(app.segmented_control(key="passage_grid").value)
            for key, value in (("passage_target", None), ("passage_stop", None), ("passage_steps", 12),
                               ("passage_count", 10_000), ("passage_seed", 42)):
                self.assertEqual(app.number_input(key=key).value, value)
            app.number_input(key="passage_count").set_value(300).run()
            simulate.assert_not_called()
            click(app, "run_passage")
            self.assertEqual(app.segmented_control(key="passage_view").value, "Density")
            self.assertEqual(len(app.echarts_chart), 1)
            summary, probabilities = [table.value for table in app.dataframe[:2]]
            self.assertIn("Mean hitting time", summary.columns)
            self.assertEqual(summary.Level.tolist(), ["Long-run mean"])
            self.assertEqual(probabilities.columns.tolist(), ["Horizon", "Long-run mean"])
            self.assertIn("90th percentile", summary)
            self.assertNotIn("side", [w.key for w in app.selectbox])
            self.assertEqual(len(probabilities), 8)
            paths = app.session_state["passage_result"]
            stats = paths["bridge"][fit["mu"]]
            order(True)
            self.assertEqual(summary.columns.tolist(),
                             ["Level", "Value (bp)", "Mean hitting time", "Median", "90th percentile"])
            self.assertEqual(summary["Mean hitting time"].iloc[0], stats["mean"])
            self.assertAlmostEqual(float(app.metric[2].value), stats["mean"], places=5)
            self.assertAlmostEqual(float(summary.Median.iloc[0]), stats["quantiles"][0], places=4)
            self.assertEqual(pca.carry_horizons(paths, False)[1], stats["mean"])
            mark = app.echarts_chart(key="passage_plot").spec["series"][-1]["markLine"]
            self.assertAlmostEqual(mark["data"][0]["xAxis"], stats["mean"])
            app.number_input(key="passage_from").set_value(.5)
            app.number_input(key="passage_to").set_value(2.).run()
            lo, hi = models.equilibrium_cdf(fit, 1., [.5, 2.])
            self.assertTrue(any(f"Long-run mean {hi-lo:.2%}" in w.value for w in app.caption))
            app.segmented_control(key="passage_direction").set_value("Upper").run()
            for grid in (False, True):
                if grid:
                    app.session_state["bond_date"] = date(2026, 1, 1)
                    app.session_state["bond_cash_scope"] = "old"
                    app.segmented_control(key="passage_grid").set_value(True).run()
                    self.assertNotIn("bond_date", app.session_state)
                    self.assertNotIn("bond_cash_scope", app.session_state)
                    self.assertIsInstance(app.number_input(key="passage_from").value, int)
                level, rate = models.inverse_stop(paths if grid else paths["bridge_extrema"], 1., .1, True)
                self.assertTrue(any(f"Upper level {level:.7g} bp" in w.value and f"{rate:.2%}" in w.value
                                    for w in app.text))
                order(True)
            self.assertEqual(app.segmented_control(key="passage_view").value, "Probability mass")
            self.assertEqual(app.echarts_chart(key="passage_plot").spec["series"][0]["type"], "bar")
            grid = paths["grid"][fit["mu"]]
            self.assertEqual(app.dataframe[1].value.iloc[-1, 1], grid["fraction"])
            self.assertIs(app.session_state["passage_result"], paths)
            app.segmented_control(key="passage_grid").set_value(False).run()
            app.segmented_control(key="passage_view").set_value("Cumulative probability").run()
            self.assertEqual(app.echarts_chart(key="passage_plot").spec["yAxis"]["max"], 100)
            click(app, "distributions")
            forecasts = forecast_table(app)
            refit.assert_not_called()
            click(app, "precision")
            app.number_input(key="simulations").set_value(20).run()
            click(app, "run")
            precision = app.session_state["simulation"]
            click(app, "passage")
            simulate.assert_called_once()
            pd.testing.assert_frame_equal(app.dataframe[1].value, probabilities)
            for key, value in [("passage_target", fit["mu"]), ("passage_stop", -1e6),
                               ("passage_count", 200), ("passage_steps", 6)]:
                app.number_input(key=key).set_value(value).run()
                self.assertFalse(app.echarts_chart or app.dataframe)
                click(app, "run_passage")
            order(True)
            self.assertEqual(len(app.echarts_chart(key="passage_plot").spec["series"]), 1)
            app.selectbox(key="passage_level").select("All levels").run()
            self.assertEqual(len(app.echarts_chart(key="passage_plot").spec["series"]), 2)
            summary, probabilities = [table.value for table in app.dataframe[:2]]
            self.assertIn("Mean hitting time", summary.columns)
            self.assertEqual(app.dataframe[2].value["Restricted mean"].iloc[-1], 6.)
            self.assertEqual(summary.Level.iloc[0], "Long-run mean / Target")
            self.assertTrue(pd.isna(summary["Mean hitting time"].iloc[-1]))
            self.assertEqual(summary.Median.iloc[-1], "> 6 months")
            self.assertEqual(probabilities.Horizon.tolist(), ["1W", "2W", "1M", "2M", "3M", "6M"])
            self.assertTrue(probabilities.iloc[:, -1].eq(0).all())
            self.assertEqual(summary["90th percentile"].iloc[-1], "> 6 months")
            self.assertEqual(app.dataframe[2].value.Censored.iloc[-1], 1.)
            self.assertNotIn("execution_result", app.session_state)
            app.number_input(key="passage_steps").set_value(24).run()
            click(app, "run_passage")
            self.assertEqual(app.dataframe[1].value.Horizon.iloc[-1], "2Y")
            self.assertIs(app.session_state["simulation"], precision)
            click(app, "distributions")
            pd.testing.assert_frame_equal(forecast_table(app), forecasts)
            refit.assert_not_called()
        click(app, "estimation")
        click(app, "estimate")
        click(app, "passage")
        self.assertFalse(app.dataframe or app.echarts_chart)
        self.assertIsNone(app.number_input(key="passage_stop").value)
        click(app, "run_passage")
        self.spread("Weekly")
        self.assertNotIn("passage_result", app.session_state)

    def test_passage_at_entry_and_separate_exits(self):
        app = self.spread()
        state = app.session_state
        state["side"] = "Long spread"
        click(app, "estimation")
        click(app, "estimate")
        state["fit"] = dict(state["fit"], mu=1.)
        click(app, "passage")
        app.number_input(key="passage_count").set_value(100)
        app.number_input(key="passage_steps").set_value(1)
        app.number_input(key="passage_target").set_value(2.)
        app.number_input(key="passage_stop").set_value(.5).run()
        click(app, "run_passage")
        paths = state["passage_result"]
        for mode in ("bridge", "grid"):
            np.testing.assert_array_equal(paths[mode][1.]["times"], 0.)
        summary = app.dataframe[0].value.iloc[0]
        self.assertEqual(summary["Mean hitting time"], 0.)
        self.assertEqual(app.dataframe[1].value.iloc[0, 1], 1.)
        self.assertTrue(any("Long-run mean 0.00%" in w.value for w in app.caption))
        self.assertTrue(any("time zero" in c.value for c in app.caption))
        self.assertFalse(any("Target first" in table.value for table in app.dataframe))
        app.segmented_control(key="passage_direction").set_value("Upper").run()
        click(app, "execution")
        self.assertIsNone(app.number_input(key="execution_target").value)
        self.assertIsNone(app.selectbox(key="stop_type").value)
        self.assertIsNone(app.selectbox(key="size_rule").value)
        self.assertIs(state["passage_result"], paths)

    def test_fit_precision_and_navigation(self):
        app = self.spread("Daily")
        with (patch.object(models, "fit_ou", wraps=models.fit_ou) as ou,
              patch.object(models, "precision", wraps=models.precision) as simulate):
            self.assertTrue(blocked(app, "precision"))
            click(app, "diagnostics")
            empirical = list(map(plotted, app.echarts_chart))
            whiskers = [chart.spec["series"][-1] for chart in app.echarts_chart]
            click(app, "estimation")
            ou.assert_not_called()
            self.assertEqual(app.title[0].value, "OU Estimation")
            self.assertEqual(app.button(key="estimate").label, "Fit OU")
            self.assertFalse(app.dataframe)
            for chart, points in zip(app.echarts_chart, empirical, strict=True):
                pd.testing.assert_frame_equal(plotted(chart), points)
            click(app, "estimate")
            self.assertTrue(app.latex)
            estimate = app.session_state["fit"]
            self.assertFalse(app.segmented_control)
            self.assertEqual(len(app.echarts_chart), 2)
            for chart, bars in zip(app.echarts_chart[:2], whiskers, strict=True):
                self.assertEqual(bars["type"], "lines")
                self.assertEqual(chart.spec["series"][-1], bars)
            self.assertEqual(app.dataframe[0].value.Unit["half_life"], "observations")
            self.assertTrue(any("252" in c.value and "weekend" in c.value.lower() for c in app.caption))
            observed = app.dataframe[0].value.Estimate
            np.testing.assert_allclose(observed, list(models.annualize(estimate, 252).values()))
            click(app, "precision")
            self.assertIs(app.session_state["fit"], estimate)
            self.assertEqual(app.number_input(key="simulations").value, 10_000)
            app.number_input(key="simulations").set_value(20).run()
            simulate.assert_not_called()
            click(app, "run")
            self.assertIn("11 valid refits · 20 attempted", app.main.text[-1].value)
            self.assertIn("biased", app.warning[0].value)
            raw = app.session_state["simulation"]["refits"]
            for i, key in enumerate(observed.index):
                draws = raw[:, i] * [1, 252, np.sqrt(252), 1][i]
                app.selectbox(key="parameter").select(key).run()
                row = app.dataframe[0].value.loc[key]
                expected = [draws.std(ddof=1), *np.quantile(draws, [.025, .975])]
                np.testing.assert_allclose(row.iloc[-3:].astype(float), expected)
                chart = app.echarts_chart[0]
                self.assertEqual(plotted(chart)["count"].sum(), 11)
                self.assertEqual(chart.spec["series"][0]["markLine"]["data"][0]["xAxis"], observed[key])
            click(app, "distributions")
            self.assertIs(app.session_state["simulation"]["refits"], raw)
            click(app, "estimation")
            click(app, "diagnostics")
            app.number_input(key="buckets").set_value(3).run()
            click(app, "estimation")
            self.assertIs(app.session_state["fit"], estimate)
            pd.testing.assert_series_equal(observed, app.dataframe[0].value.Estimate)
            click(app, "precision")
            self.assertTrue(app.echarts_chart)
            app.number_input(key="simulations").set_value(2).run()
            self.assertFalse(app.dataframe or app.echarts_chart)
            ou.assert_called_once()
            simulate.assert_called_once()
            click(app, "run")
            self.assertTrue(app.info)
            self.assertFalse(app.dataframe or app.echarts_chart)
            self.spread("Weekly")
            for key in ("simulation", "fit"):
                self.assertNotIn(key, app.session_state)
            self.assertTrue(blocked(app, "distributions"))
            click(app, "estimation")
            click(app, "estimate")
            weekly = app.dataframe[0].value.Estimate
            np.testing.assert_allclose(weekly, observed * [1, 52/252, np.sqrt(52/252), 1])

    def test_manual_execution(self):
        app = self.spread("Daily")
        click(app, "estimation")
        click(app, "estimate")
        click(app, "execution")
        self.assertTrue(app.info)
        self.assertFalse(app.dataframe or app.echarts_chart)
        app.session_state["side"] = "Long spread"
        app.run()
        for key in ("stop_type", "size_rule"):
            self.assertIsNone(app.selectbox(key=key).value)
        self.assertFalse({"size_cap", "execution_stop"} & {box.key for box in app.number_input})
        with patch.object(execution, "evaluate", wraps=execution.evaluate) as evaluate:
            select(app, "Stop type", "No stop")
            self.assertTrue(app.button(key="evaluate").disabled)
            select(app, "Size rule", "One unit")
            for key, value in (("drawdown_limit", 0.), ("cost", .1), ("passage_steps", 2), ("passage_count", 40)):
                app.number_input(key=key).set_value(value).run()
            evaluate.assert_not_called()
            click(app, "evaluate")
            evaluate.assert_called_once()
            table = app.dataframe[0].value
            self.assertEqual(table.Plan.tolist(), ["Your plan"])
            self.assertEqual(table["P(breach)"].iloc[0], 1.)
            self.assertIn("exceeded", table.Status.iloc[0])
            self.assertEqual(len(app.echarts_chart), 1)
        select(app, "Size rule", "Capped scaling")
        self.assertFalse(app.dataframe or app.echarts_chart)
        self.assertTrue(app.button(key="evaluate").disabled)
        app.number_input(key="size_cap").set_value(1.5).run()
        app.number_input(key="execution_target").set_value(2.).run()
        click(app, "evaluate")
        self.assertEqual(app.dataframe[0].value.Plan.tolist(), ["Your plan", "Hold to horizon"])
        select(app, "Stop type", "Fixed level")
        app.number_input(key="execution_stop").set_value(.5).run()
        self.assertNotIn("execution_result", app.session_state)
        click(app, "evaluate")
        self.assertTrue(any("Target first" in c.value for c in app.caption))
        self.assertEqual(app.number_input(key="cost").value, .1)

    def test_sparse_bucket_details(self):
        app = self.spread()
        click(app, "diagnostics")
        self.assertEqual(len(app.dataframe[0].value), 10)
        app.number_input(key="buckets").set_value(6).run()
        table = app.dataframe[0].value
        self.assertEqual(len(table), 6)
        self.assertEqual(table.Observations.sum(), 5)
        for chart, field in zip(app.echarts_chart, ("Mean change", "Std. dev."), strict=True):
            rows = table.dropna(subset=[field])
            np.testing.assert_allclose(plotted(chart).iloc[:, 1], rows[field])
        self.assertNotIn("fit", app.session_state)

    def test_inputs_and_failed_estimates_clear_results(self):
        app = self.spread("Daily")
        click(app, "estimation")
        click(app, "estimate")
        click(app, "precision")
        app.number_input(key="simulations").set_value(20).run()
        click(app, "run")
        click(app, "estimation")
        with patch.object(models, "fit_ou", side_effect=ValueError("Invalid slope.")):
            click(app, "estimate")
        self.assertIn("slope", app.warning[0].value)
        self.assertFalse(app.dataframe)
        self.assertEqual(len(app.echarts_chart), 2)
        for key in ("fit", "simulation"):
            self.assertNotIn(key, app.session_state)
        self.assertTrue(blocked(app, *RESEARCH_PAGES[2:]))
        click(app, "estimate")
        self.spread("Weekly", unit="%")
        self.assertNotIn("fit", app.session_state)
        click(app, "estimation")
        click(app, "estimate")
        self.assertTrue(app.dataframe)
        self.tests.return_value = (None, None)
        self.spread("Weekly", unit="%", last=1.5)
        self.assertEqual(app.title[0].value, "Spread")
        self.assertTrue(blocked(app, *RESEARCH_PAGES))
        self.assertNotIn("fit", app.session_state)


class PassageChecks(unittest.TestCase):
    def test_inverse_levels_use_matching_full_horizon_extrema(self):
        fit = dict(mu=0., k=.1, v=.4)
        extrema = {}
        entry = models.first_passage_times(fit, 0., [0.], 6, 252, 1000, extrema=extrema)
        np.testing.assert_array_equal(entry[0], 0.)
        for continuous in (False, True):
            paths = extrema if continuous else models.monitored_passages([0.], fit, [0.], 6, 1000)
            levels = dict(models.inverse_stop(paths, 0., .25, upper) for upper in (False, True))
            if continuous:
                again = {}
                hits = models.first_passage_times(fit, 0., levels, 6, 252, 1000, extrema=again)
                for side in extrema:
                    np.testing.assert_array_equal(again[side], extrema[side])
            else:
                hits = models.monitored_passages([0.], fit, levels, 6, 1000)["times"]
            for level, rate in levels.items():
                self.assertEqual(rate, np.isfinite(hits[level]).mean())
                self.assertEqual(rate, .25)

    def test_observation_hits_and_extrema(self):
        # Entry is 10. Include an overshoot, both exit orders, a final-date hit and no exit.
        paths = np.array([[10., 14., 6., 10.], [10., 7., 8., 13.],
                          [10., 9., 11., 10.], [10., 10., 11., 12.]])
        with patch.object(models, "path_batches", return_value=(paths[:1], paths[1:])):
            result = models.monitored_passages([10.], {}, [10., 12., 8., 13., 12.], 3, 4)
        hits = result["times"]
        np.testing.assert_array_equal(hits[10], 0.)
        np.testing.assert_array_equal(hits[12], [1., 3., np.inf, 3.])
        np.testing.assert_array_equal(hits[8], [2., 1., np.inf, np.inf])
        self.assertTrue(np.all(hits[13] >= hits[12]))
        np.testing.assert_array_equal(result["minimum"], [6., 7., 9., 10.])
        np.testing.assert_array_equal(result["maximum"], [14., 13., 11., 12.])
        self.assertEqual(models.passage_interval(hits[12], 1, 3), .5)

    def test_discrete_mass_censoring_and_inverse_stops(self):
        hits = [1., 1., 3., np.inf]
        r = models.passage_statistics(hits, 3, [0, 1, 2, 3, 4], discrete=True)
        self.assertEqual((r["mode"], r["sd"], r["density"]), (None, None, None))
        self.assertIsNone(r["mean"])
        self.assertEqual(r["restricted"], 2.)
        self.assertAlmostEqual(r["se"], np.std([1., 1., 3., 3.], ddof=1) / 2)
        np.testing.assert_allclose(r["probabilities"], [0., .5, .5, .75, np.nan])
        chart = diag.passage_chart({"Target": r}, 3, "weeks")
        self.assertEqual(chart["series"][0]["type"], "bar")
        self.assertEqual(chart["dataset"][0]["source"].probability.sum(), 75.)
        levels = dict.fromkeys(["Long-run mean", "Target", "Stop", "Zero residual"], r)
        points = diag.passage_chart(levels, 3, "weeks")["series"]
        self.assertTrue(all(s["type"] == "scatter" for s in points))
        self.assertEqual(len({s["symbol"] for s in points}), 4)
        self.assertEqual(points[1]["itemStyle"], chart["series"][0]["itemStyle"])
        cdf = diag.passage_chart({"Target": r}, 3, "weeks", True)
        self.assertTrue(cdf["dataset"][0]["source"].probability.is_monotonic_increasing)
        self.assertEqual(cdf["series"][0]["step"], "end")
        self.assertEqual(models.passage_statistics([1, 1, 2], 3, [], discrete=True)["mode"], 1.)
        self.assertIsNone(models.passage_statistics([1, 2], 3, [], discrete=True)["mode"])
        paths = dict(maximum=np.array([0., 1., 1., 2.]), minimum=np.array([-2., 0., 0., 0.]))
        self.assertEqual(models.inverse_stop(paths, 0., .5, True), (1., .75))
        self.assertEqual(models.inverse_stop(paths, 0., .5, False), (None, .25))
        self.assertEqual(models.inverse_stop(paths, 0., .25, False), (-.5, .25))

    def test_observation_scale_and_terminal_probability(self):
        fit = dict(mu=.8, k=-np.log(.75), v=.1)
        levels = np.array([-.5, 0.])
        paths = next(models.path_batches(levels, fit, 20, 200))
        base = models.monitored_passages(levels, fit, [.5], 20, 200)
        self.assertTrue(np.all((paths[:, -1] < .5) | (base["times"][.5] <= 20)))
        scaled = dict(fit, mu=80., v=1000.)
        bp = models.monitored_passages(100*levels, scaled, [50.], 20, 200)
        np.testing.assert_array_equal(bp["times"][50.], base["times"][.5])
        np.testing.assert_allclose(bp["maximum"], 100*base["maximum"])


class PCAChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A fixed matrix of quarterly observations for algebra and calendar checks.
        source = macrodata.load_pandas().data
        source.index = pd.date_range("1959-01-01", periods=len(source), freq="QS")
        cls.levels = source[["infl", "tbilrate", "unemp", "pop"]]
        cls.index = source.realdpi
        cls.legs = list(cls.levels.columns[:3])

    def test_covariance_rank_and_reconstruction(self):
        y = self.levels
        b = pca.fit(y)
        v, f, values = (b[k] for k in ("loadings", "scores", "values"))
        np.testing.assert_allclose(f.mean(), 0, atol=1e-12)
        np.testing.assert_allclose(v.T @ v, np.eye(4), atol=1e-14)
        np.testing.assert_allclose(b["cov"], y.cov())
        np.testing.assert_allclose(y.cov() @ v, v * values)
        self.assertTrue(values.is_monotonic_decreasing)
        self.assertAlmostEqual(b["shares"].sum(), 1)
        for k in range(5):
            fitted, residual = pca.reconstruct(b, k)
            np.testing.assert_allclose(fitted + residual, y, atol=1e-12)
            np.testing.assert_allclose(residual, f.iloc[:, k:] @ v.iloc[:, k:].T, atol=1e-12)
        rank_one = pca.fit(y.iloc[:2])
        self.assertEqual(rank_one["factors"], ["PC1"])
        tied = pca.fit(pd.DataFrame([[0, 1], [1, 0], [0, -1], [-1, 0]]))
        self.assertEqual(tied["tied"], ["PC1", "PC2"])
        self.assertFalse(tied["factors"])
        with self.assertRaises(ValueError):
            pca.reconstruct(tied, 1)
        partial = pca.fit(TIED_LEVELS)
        self.assertEqual(partial["factors"], ["PC3"])
        neutral = pca.hedge(partial, [0, 1, 2], 2, target="PC3")
        np.testing.assert_allclose(neutral, [0, 0, 1])
        with self.assertRaisesRegex(ValueError, "flat"):
            pca.fit(y.assign(flat=1 + y.infl * 1e-17))

    def test_weights_hedges_and_restricted_basis(self):
        b = pca.fit(self.levels)
        for size in (2, 3, 4):
            legs = self.levels.columns[:size]
            w = pca.hedge(b, legs, "tbilrate", -1, f"PC{size}")
            self.assertEqual(w["tbilrate"], -1)
            self.assertFalse(w.iloc[size:].any())
            table = pca.exposures(b, w)
            np.testing.assert_allclose(table["Exposure"].iloc[:size-1], 0, atol=1e-12)
            np.testing.assert_allclose(table["Exposure"], table["Slope"], atol=1e-11)
            np.testing.assert_allclose(table["Share"], table["R²"], atol=1e-11)
            self.assertAlmostEqual(table["Share"].sum(), 1)
            s = pca.project(self.levels, b["center"], w)
            np.testing.assert_allclose(s, pca.reconstruct(b, size-1)[1] @ w, atol=1e-12)
        local = pca.fit(self.levels[self.legs])
        w = pca.hedge(local, self.legs, "tbilrate", -1)
        self.assertAlmostEqual(pca.exposures(local, w).loc["PC3", "R²"], 1.)
        self.assertGreater(pca.exposures(b, w).loc["PC4", "Share"], 0.)
        reference = pca.benchmark(self.legs, "tbilrate", -1)
        np.testing.assert_allclose(reference, [.5, -1, .5])
        self.assertNotAlmostEqual(pca.exposures(b, reference).loc["PC1", "Exposure"], 0.)
        np.testing.assert_allclose(pca._solve([[.84, 3.51], [-1.66, 1.91]], [-2.69, .22]),
                                   [-.79533, -.57605], atol=5e-6)
        for args in ((b, self.legs * 2, "infl"), (b, self.legs, "infl", 1, "PC2"),
                     (pca.fit(self.levels.iloc[:2]), self.legs, "infl")):
            with self.assertRaises(ValueError):
                pca.hedge(*args)
        with self.assertRaises(ValueError):
            pca._solve([[1, 1], [1, 1 + 1e-14]], [1, 1])

    def test_orientation_column_order_and_frozen_projection(self):
        y = self.levels
        b = pca.fit(y.iloc[:-4])
        w = pca.hedge(b, self.legs, "tbilrate", -1)
        s = pca.project(y, b["center"], w)
        permuted = pca.fit(y.iloc[:-4, ::-1])
        np.testing.assert_allclose(permuted["scores"], b["scores"], atol=1e-11)
        reverse = pca.hedge(permuted, self.legs[::-1], "tbilrate", -1)
        np.testing.assert_allclose(pca.project(y.iloc[:, ::-1], permuted["center"], reverse), s)
        with self.assertRaises(ValueError):
            pca.project(y, b["center"], reverse)
        b["loadings"]["PC1"] *= -1
        b["scores"]["PC1"] *= -1
        np.testing.assert_allclose(pca.hedge(b, self.legs, "tbilrate", -1), w)
        np.testing.assert_allclose(pca.reconstruct(b, 2)[1] @ w, s.iloc[:-4], atol=1e-12)
        np.testing.assert_allclose(pca.project(y, b["center"], 2*w), 2*s)

    def test_change_basis_keeps_level_origin_and_both_endpoints(self):
        y = self.levels
        b = pca.fit(y, changes=True)
        w = pca.hedge(b, self.legs, "tbilrate", -1)
        s = pca.project(y, b["center"], w)
        pd.testing.assert_series_equal(b["center"], y.mean())
        pd.testing.assert_frame_equal(b["x"], y.diff().iloc[1:])
        np.testing.assert_allclose(s.diff().iloc[1:], b["x"] @ w, atol=1e-12)
        ds = s.diff().dropna()
        np.testing.assert_allclose(ds - ds.mean(), pca.reconstruct(b, 2)[1] @ w, atol=1e-12)
        np.testing.assert_allclose(pca.exposures(b, w)["Slope"], b["loadings"].T @ w, atol=1e-11)
        self.assertTrue((pca.regressions(b, s.drop(s.index[10]))["N"] == len(y) - 3).all())
        fits = {}
        pca.regressions(b, s.drop(s.index[-3]), months=18, fits=fits)
        # Six quarters, excluding both changes that touch the missing level.
        dates = s.index[[-6, -5, -4, -1]]
        pd.testing.assert_index_equal(fits["PC2"]["x"].index, dates)
        np.testing.assert_allclose(fits["PC2"]["x"], b["scores"].PC2.loc[dates])
        np.testing.assert_allclose(fits["PC2"]["y"], ds.loc[dates])
        with patch.object(models, "fit_ou", side_effect=AssertionError):
            summary = pca.monitor(b)
        self.assertEqual(list(summary), ["Current", "SD", "Z"])
        np.testing.assert_allclose(summary["Current"], b["scores"].iloc[-1])
        np.testing.assert_allclose(summary["SD"], np.sqrt(b["values"]))

    def test_factor_monitoring_and_stability(self):
        b = pca.fit(self.levels)
        with patch.object(models, "conditional_distributions", side_effect=AssertionError):
            monitor = pca.monitor(b)
        with patch.object(models, "fit_ou", side_effect=AssertionError):
            descriptive = pca.monitor(b, estimate_ou=False)
        pd.testing.assert_frame_equal(descriptive, monitor[["Current", "SD", "Z"]])
        scores = b["scores"]
        self.assertEqual(list(monitor.index), b["factors"])
        np.testing.assert_allclose(monitor["Current"], scores.iloc[-1])
        np.testing.assert_allclose(monitor["SD"], np.sqrt(b["values"]))
        np.testing.assert_allclose(monitor["Z"], (scores.iloc[-1] - scores.mean()) / scores.std(ddof=1))
        self.assertTrue(monitor.loc["PC1", "Reason"])
        self.assertTrue(monitor.loc["PC1", ["OU mean", "Half-life"]].isna().all())
        f = scores["PC3"]
        ou = models.fit_ou(f)
        self.assertNotAlmostEqual(ou["mu"], 0.)
        self.assertAlmostEqual(monitor.loc["PC3", "OU mean"], ou["mu"])
        self.assertAlmostEqual(monitor.loc["PC3", "Half-life"], math.log(.5) / math.log(ou["b"]))
        w = pca.weights(b, {"infl": 1, "tbilrate": -1})
        s = pca.project(self.levels, b["center"], w)
        fits = {}
        recent = pca.regressions(b, s, months=6, fits=fits).loc["PC3"]
        self.assertEqual((recent["Start"], recent["N"]), (s.index[-2], 2))
        self.assertTrue(recent["Reason"])
        self.assertTrue(recent[["Correlation", "Slope", "R²"]].isna().all())
        self.assertNotIn("slope", fits["PC3"])
        np.testing.assert_array_equal(fits["PC3"]["x"], f.iloc[-2:])
        np.testing.assert_array_equal(fits["PC3"]["y"], s.iloc[-2:])
        figure = diag.scatter(**fits["PC3"], xlabel="Factor", ylabel="Spread", recent=f.index[-2:])
        self.assertEqual([item["type"] for item in figure["series"]], ["scatter"])
        self.assertEqual(figure["dataset"]["source"].Recent.tolist(), [1, 1])
        self.assertAlmostEqual(pca.rolling(f, s, 12).iloc[-1], f.iloc[-12:].corr(s))
        rows, profiles = pca.stability(b, w, 5)
        first = rows.iloc[0]
        self.assertGreaterEqual(first["Alignment"], 0)
        self.assertAlmostEqual(first["Exposure"], w @ profiles[first["Block"]]["PC1"])
        blocks = rows.drop_duplicates("Block")
        self.assertEqual(blocks.Start.tolist(), s.index[::20].tolist())
        self.assertEqual(blocks.End.tolist(), [*s.index[19::20], s.index[-1]])
        self.assertEqual(blocks.N.tolist(), [20] * 10 + [3])
        self.assertEqual(blocks.Partial.tolist(), [False] * 10 + [True])
        self.assertNotIn("PC4", profiles[blocks.Block.iat[-1]])

    def test_tied_block_keeps_joint_risk(self):
        levels = TIED_LEVELS.set_axis(self.levels.index[:4])
        rows, profiles = pca.stability(pca.fit(levels), {0: 1}, 1)
        self.assertEqual(list(profiles[rows.Block.iat[0]]), ["PC3"])
        tied = rows.set_index("Factor").loc[["PC1", "PC2"]]
        self.assertTrue(tied[["Exposure", "1 SD", "Alignment"]].isna().all().all())
        self.assertTrue(tied.Note.str.contains("tied", case=False).all())
        self.assertAlmostEqual(tied.at["PC1", "Joint risk"], levels[0].std())
        self.assertTrue(np.isnan(tied.at["PC2", "Joint risk"]))

    def test_factor_correlation_windows(self):
        scores = pca.fit(self.levels)["scores"]
        self.assertIsNone(pca.window_bounds(scores.index[:3]))
        self.assertEqual(pca.window_bounds(scores.index[:4]), (7, 9))
        self.assertIsNone(pca.window_bounds(pd.date_range("2024-01-01", periods=20)))
        self.assertEqual(pca.window_bounds(pd.date_range("2024-02-29", periods=4, freq="ME")), (3, 3))
        dates, matrix = pca.recent_correlations(scores, 6)
        self.assertEqual(len(dates), 2)  # Quarterly, excluding the lower boundary.
        self.assertIsNone(matrix)
        self.assertTrue(pca.rolling_factors(scores.iloc[:, :2], 6).isna().all())
        for freq, end in (("D", "2024-08-31"), ("W-FRI", "2024-07-26")):
            levels = self.levels.set_axis(pd.date_range(end=end, periods=len(scores), freq=freq))
            b = pca.fit(levels)
            scores = b["scores"]
            lower = scores.index - pd.DateOffset(months=6)
            self.assertIn(lower[-1], scores.index)
            recent = scores.loc[scores.index > lower[-1]]
            spread = levels.infl - levels.tbilrate
            fit = pca.regressions(b, spread, months=6).loc["PC3"]
            self.assertEqual((fit["Start"], fit["N"]), (recent.index[0], len(recent)))
            self.assertAlmostEqual(fit["Correlation"], spread.corr(recent.PC3))
            dates, matrix = pca.recent_correlations(scores, 6)
            pd.testing.assert_index_equal(dates, recent.index)
            pd.testing.assert_frame_equal(matrix, recent.corr())
            rolling = pca.rolling_factors(scores[["PC1", "PC2"]], 6)
            pd.testing.assert_index_equal(rolling.index, scores.index[lower >= scores.index[0]])
            self.assertAlmostEqual(rolling.iloc[-1], matrix.loc["PC1", "PC2"])
            self.assertIsNone(pca.recent_correlations(recent, 6)[1])
            self.assertTrue(pca.rolling_factors(recent.iloc[:, :2], 6).empty)

        scores.loc[dates, "PC1"] = 1.
        scores.loc[dates[-1], "PC1"] = np.nextafter(1., 2.)
        fits = {}
        self.assertTrue(pca.regressions(b, spread, months=6, fits=fits).loc["PC1", "Reason"])
        self.assertNotIn("slope", fits["PC1"])
        pd.testing.assert_index_equal(fits["PC1"]["x"].index, dates)
        self.assertTrue(np.isnan(pca.rolling(scores.PC1, spread, len(dates)).iloc[-1]))
        _, matrix = pca.recent_correlations(scores, 6)
        self.assertTrue(matrix.PC1.isna().all() and matrix.loc["PC1"].isna().all())
        self.assertAlmostEqual(matrix.loc["PC2", "PC3"], recent.PC2.corr(recent.PC3))
        rolling = pca.rolling_factors(scores[["PC1", "PC2"]], 6)
        self.assertTrue(np.isfinite(rolling.iloc[-2]) and np.isnan(rolling.iloc[-1]))

    def test_scenarios_surface_and_matched_external_regression(self):
        y = self.levels
        b = pca.fit(y)
        v = b["loadings"]
        pure = pca.scenario(b, {"infl": -2}, ["PC2"])
        np.testing.assert_allclose(pure, -2 * v.PC2 / v.loc["infl", "PC2"])
        move = v.iloc[:, :3] @ np.array([3, -1, 2])
        np.testing.assert_allclose(pca.scenario(b, move.iloc[:3], b["factors"][:3]), move)
        expiry = pd.Series([1, 1, 2, 3], index=y.columns)
        tenor = pd.Series([2, 7, 7, 10], index=y.columns)
        grid = pca.surface(v.PC1, expiry, tenor)
        self.assertEqual(grid.loc[2, 7], v.PC1["unemp"])
        self.assertTrue(np.isnan(grid.loc[1, 10]))
        index = self.index.drop(self.index.index[25])
        for changes in (True, False):
            implied, slopes = pca.external_shock(pca.fit(y, changes), index, 2.)
            dx = index.reindex(y.index).diff()
            np.testing.assert_allclose(implied, 2 * y.diff().apply(lambda z: z.cov(dx)) / dx.var())
        w = pca.hedge(b, self.legs, "tbilrate", -1)
        s = pca.project(y, b["center"], w)
        start = y.index[20]
        fit = pca.external_hedge(s, index, start)
        self.assertNotAlmostEqual(fit["slope"], pca.regress(b["scores"]["PC3"], index, start)["slope"])
        self.assertEqual(fit["n"], len(y) - 21)
        residual = fit["series"].loc[start:]
        self.assertAlmostEqual(residual.mean(), 0)
        self.assertAlmostEqual(residual.cov(index), 0)
        pd.testing.assert_series_equal(b["center"], y.mean())
        for invalid in (index.iloc[:-1], s, index * 0):
            with self.assertRaises(ValueError):
                pca.external_hedge(s, invalid)


class CurveCalibrationChecks(unittest.TestCase):
    def bonds(self, prices, years=1, coupon=0):
        # Both August 3 payment dates are business days at exactly 365 and 730 days.
        settlement = pd.Timestamp("2021-08-03")
        rows = pd.DataFrame(dict(quote_date=settlement, settlement_date=settlement,
                                 issue_id=list("ABCDEFGH")[:len(prices)], frequency=1,
                                 maturity_date=settlement + pd.to_timedelta(365 * np.asarray(years), unit="D"),
                                 coupon_pct=coupon, dirty_price=prices))
        bonds, excluded = curves.prepare(rows, "German federal")
        self.assertFalse(excluded)
        return bonds

    def test_price_losses_and_signs(self):
        # Identical cash flows reduce the three optima to a mean, median and weighted mean.
        prices = np.array([101.06, 100.85, 101.09])
        bonds = self.bonds(prices).assign(bpv=.04, price_variance=[4., 1., 1.])
        for loss, optimum in zip(curves.LOSSES, [101., 101.06, 100.98]):
            fit = curves.fit(bonds, (0, 1), loss=loss)
            detail = fit["bonds"]
            np.testing.assert_allclose(detail.fitted_price, optimum, rtol=0, atol=1e-8)
            e = prices - optimum
            objectives = [e @ e, abs(e).sum(), np.sum(e**2 / bonds.price_variance)]
            self.assertAlmostEqual(fit["objective"], objectives[curves.LOSSES.index(loss)], places=8)
            self.assertGreater(curves.discount(fit["spline"], 1), 1)
            if loss == curves.LOSSES[0]:
                self.assertAlmostEqual(detail.residual.iloc[0], .06)
                self.assertAlmostEqual(detail.residual_bp.iloc[0], 1.5)
                self.assertLess(detail.spread_bp.iloc[0], 0)
                self.assertEqual(list(detail.status), ["Rich", "Cheap", "Rich"])
        rescaled = curves.fit(bonds.assign(price_variance=1e10 * bonds.price_variance), (0, 1), loss=curves.LOSSES[2])
        self.assertAlmostEqual(rescaled["bonds"].fitted_price.iloc[0], 100.98)
        with self.assertRaises(ValueError):
            curves.fit(bonds.assign(price_variance=0), (0, 1), loss=curves.LOSSES[2])

    def test_joint_price_fit_and_par(self):
        # One- and two-year prices at D(1)=.97 and D(2)=.94 with annual coupons.
        common = np.array([97, 98.94, 99.91, 102.82, 94, 99.73, 97.82, 105.46])
        amount = np.array([1, 2, 1, 3, 5, 2, 1, 4])
        age = np.array([0, 0, 4, 0, 4, 4, 0, 0])
        eligible = np.array([0, 0, 0, 1, 0, 0, 1, 0])
        effects = ["amount_outstanding_bn", "issue_date", "deliverable_bobl"]
        for bp in (2.8, 0.):
            prices = common + .01 * amount - .02 * age + bp * .04 * eligible
            bonds = self.bonds(prices, [1]*4 + [2]*4, [0, 2, 3, 6, 0, 3, 2, 6])
            bonds = bonds.assign(bpv=.04, amount_outstanding_bn=amount, deliverable_bobl=eligible,
                                 issue_date=bonds.quote_date - pd.to_timedelta(365.25 * age, unit="D"))
            fit = curves.fit(bonds, (0, 1, 2), effects)
            self.assertEqual(fit["rank"], 5)
            np.testing.assert_allclose(fit["coefficients"], [.01, -.02, bp], atol=1e-8)
            np.testing.assert_allclose(fit["bonds"].common_price, common, rtol=0, atol=1e-9)
            np.testing.assert_allclose(fit["bonds"].premium, prices - common, atol=1e-9)
            spline = fit["spline"]
            np.testing.assert_allclose(spline([0, 2], 2), 0., atol=1e-12)
            np.testing.assert_allclose(curves.discount(spline, [0, 1, 2]), [1, .97, .94], atol=1e-10)
            self.assertAlmostEqual(curves.par_rate(spline, [1, 2], [1, 1]), .06/1.91, places=10)
            with self.assertRaises(ValueError):
                curves.discount(spline, 2.01)
        with self.assertRaisesRegex(ValueError, "Rank-deficient"):
            curves.fit(bonds.assign(deliverable_other=eligible), (0, 1, 2), effects + ["deliverable_other"])
        with self.assertRaisesRegex(ValueError, "deliverable_bobl"):
            curves.fit(bonds.assign(deliverable_bobl=np.nan), (0, 1, 2), effects)
        with self.assertRaisesRegex(ValueError, "cash flows"):
            curves.fit(bonds, (0, 1))
        with self.assertRaisesRegex(ValueError, "12 parameters"):
            curves.fit(bonds)

    def test_semiannual_par_coupon(self):
        spline = curves.CubicSpline([0, .5, 1], -np.log([1, .99, .97]), bc_type="natural", extrapolate=False)
        coupon = curves.par_rate(spline, [.5, 1], [.5, .5])
        self.assertAlmostEqual(coupon, .03/.98, places=12)
        self.assertAlmostEqual(97 + 50 * coupon * (.99 + .97), 100.)


class BookCurveChecks(unittest.TestCase):
    def test_treasury_snapshot(self):
        name = next((f for f in data.local_files("bond_data")
                     if f.endswith("US_Treasury_FedInvest_2014-2018_weekly.csv")), None)
        if not name:
            self.skipTest("Local Treasury quotes unavailable")
        raw = data.read_local(name).splitlines()
        sample = b"\n".join([raw[0], *(line for line in raw if line.startswith(b"2018-12-31,"))])
        frame = data.read_table(sample, name)
        rows = data.map_bonds(frame, data.bond_layout(frame)["mapping"], coupon_unit="Percent", decimal=".")
        market = "US Treasury"
        history = BondSourceChecks.history(data.prepare_bonds(rows, market))["history"]
        for method in curves.BOOK:
            fits = curves.fit_history(history, market, 1, curves.KNOTS, (), curves.LOSSES[0], method)
            rates, errors = curves.par_history(fits, (2, 5, 7, 10), market)
            self.assertFalse(errors)
            self.assertTrue(np.isfinite(rates.to_numpy()).all())
            if method == "Cubic spline":
                np.testing.assert_allclose(100 * rates.iloc[0], [2.505898, 2.523741, 2.598411, 2.712321],
                                           rtol=0, atol=5e-7)
                issue = fits[rates.index[0]]["bonds"].set_index("issue_id").loc["9128285P1"]
                self.assertGreater(issue.residual, 0)
                self.assertAlmostEqual(issue.spread_bp, -2.7203, places=4)
                self.assertEqual(issue.status, "Rich")

    def basket_sample(self, method):
        day = pd.Timestamp("2020-01-03")
        i = np.arange(48)
        rows = pd.DataFrame(dict(quote_date=day, settlement_date=day, issue_id=[f"B{n}" for n in i],
                                 maturity_date=day + pd.to_timedelta(400 + i * 220, unit="D"),
                                 frequency=1, coupon_pct=0., dirty_price=100., price_variance=1 + i % 3,
                                 amount_outstanding_bn=1 + (7*i) % 13,
                                 issue_date=day - pd.to_timedelta((29*i) % 153, unit="D")))
        baskets = [f"deliverable_{name}_20200310" for name in ("schatz", "bobl", "bund", "buxl")]
        for j, key in enumerate(baskets):
            rows[key] = (i % 7 == j).astype(int)
        gamma = np.array([.015, -.04, 3., 1., -2., 2.])
        bonds, _ = curves.prepare(rows, "German federal")
        t = np.array([b.times[0] for b in bonds.bond])
        beta = [1.12, -.3, .25, -.15, .12, -.08, .04]
        common = 100 * (np.exp(-.027*t) if method == "Cubic spline"
                        else np.exp(-.064 * t[:, None] * np.arange(1, 8)) @ beta)
        # Match the observed BPV to the dirty price including the known basket premium.
        base = common + gamma[0]*rows.amount_outstanding_bn + gamma[1]*(day - rows.issue_date).dt.days / 365.25
        for _ in range(6):
            rows["dirty_price"] = base + bonds.bpv * (rows[baskets] @ gamma[2:])
            bonds, _ = curves.prepare(rows, "German federal")
        return bonds, ["amount_outstanding_bn", "issue_date", *baskets], gamma, common

    def test_joint_book_fits(self):
        for method in curves.BOOK:
            bonds, effects, gamma, common = self.basket_sample(method)
            for loss in curves.LOSSES:
                with self.subTest(method=method, loss=loss):
                    fit = curves.fit(bonds, (0, 1, 2, 4, 7, 10, 20, 30, 35), effects, loss, method)
                    detail = fit["bonds"]
                    self.assertEqual(fit["rank"], (8 if method == "Cubic spline" else 7) + len(effects))
                    np.testing.assert_allclose(fit["coefficients"], gamma, atol=1e-7)
                    np.testing.assert_allclose(detail.common_price, common, atol=1e-8, rtol=0)
                    np.testing.assert_allclose(fit["contributions"].sum(axis=1), detail.premium)
                    for row in detail.itertuples():
                        self.assertAlmostEqual(row.bond.price(row.fitted_ytm), row.fitted_price)
                    if method == "Exponential spline":
                        spline = fit["spline"]
                        self.assertAlmostEqual(spline.alpha, .064, places=7)
                        self.assertAlmostEqual(spline.beta.sum(), 1.)
                        self.assertEqual(curves.discount(spline, 0), 1.)
                        with self.assertRaises(ValueError):
                            curves.discount(spline, spline.horizon + .01)

    def test_effects_and_identification(self):
        b, keys, _, _ = self.basket_sample("Exponential spline")
        ctd = keys[2].replace("deliverable", "current_ctd")
        b[ctd] = (b.index == 0).astype(int)
        fit = curves.fit(b, effects=[*keys, ctd], method="Exponential spline")
        self.assertIn(ctd, " ".join(fit["warnings"]))
        self.assertEqual(fit["bonds"].loc[~fit["bonds"].independent, "issue_id"].tolist(), ["B0"])
        b.loc[0, keys[2]] = np.nan
        for field in [keys[2], ctd]:
            with self.assertRaisesRegex(ValueError, "2020-01-03.*B0"):
                curves.fit(b, effects=[field], method="Exponential spline")
        with self.assertRaisesRegex(ValueError, "benchmark"):
            curves.fit(b.assign(benchmark=0), effects=["benchmark"])
        with self.assertRaisesRegex(ValueError, "Rank-deficient"):
            curves.fit(b.assign(benchmark=b[keys[3]]), effects=[keys[3], "benchmark"])
        self.assertIn("billion", curves.effect_unit(keys[0]))
        self.assertIn("year", curves.effect_unit(keys[1]))
        self.assertEqual(curves.effect_unit(keys[2]), "bp")

    def test_adjusted_issue_and_bpv_weights(self):
        bonds = CurveCalibrationChecks().bonds([100.08, 100.16, 100.2, 100.28])
        bonds["amount_outstanding_bn"] = [1, 1, 2, 2]
        fit = curves.fit(bonds, (0, 1), ["amount_outstanding_bn"])
        issue = fit["bonds"].iloc[0]
        np.testing.assert_allclose([issue.common_price, issue.premium, issue.residual], [100., .12, -.04])
        self.assertGreater(issue.spread_bp, 0)
        self.assertEqual(issue.status, "Cheap")
        self.assertAlmostEqual(curves.par_rate(fit["spline"], [1], [1]), 0.)
        bonds["bpv"] = [.01, .02, .02, .04]
        fit = curves.fit(bonds, (0, 1), loss=curves.LOSSES[3])
        price = np.average(bonds.dirty_price, weights=bonds.bpv**-2)
        np.testing.assert_allclose(fit["bonds"].common_price, price)
        self.assertAlmostEqual(fit["objective"], np.sum(((price - bonds.dirty_price) / bonds.bpv)**2))

    def test_exponential_interval_and_zero_quotes(self):
        # Both endpoints of P are positive, but the interior minimum is negative.
        with self.assertRaisesRegex(ValueError, "Nonpositive"):
            curves.ExponentialSpline(.07, np.polynomial.Polynomial([1., -5., 5.]), 30.)
        spline = curves.ExponentialSpline(.02, np.polynomial.Polynomial([1., 1.]), 5.)
        factor = curves.discount(spline, 2.)
        self.assertGreater(factor, 1)
        self.assertAlmostEqual(curves.zero_rate(spline, 2.), -np.log(factor) / 2)
        self.assertAlmostEqual(curves.zero_rate(spline, 2., "annual"), factor**(-.5) - 1)

    def test_issue_effect_scales(self):
        b = pd.DataFrame(dict(bpv=[.02, .04], repo_specialness_bp=[-2., 4.], bid_ask_price=[.1, .2],
                              net_flow_bn=[-2., 1.], benchmark=[0, 1], expected_ctd_test_20200310=[.25, .6]))
        names = list(b)[1:]
        actual = np.column_stack([curves._regressors(b, [name]) for name in names])
        np.testing.assert_allclose(actual, [[-.04, .1, -2., 0., .005], [.16, .2, 1., .04, .024]])


class BenchmarkChecks(unittest.TestCase):
    def test_reference_release_cutoff(self):
        raw = (b"Date,Published,Vintage,DGS2,DGS5\n"
               b"2024-01-04,2024-01-05T13:00Z,v1,4,5\n"
               b"2024-01-04,2024-01-05T17:00Z,v2,5,6\n"
               b"2024-01-04,2024-01-05T23:30-05:00,v3,6,7")
        file = data.parse_csv(raw, "v.csv")
        asof = pd.Timestamp("2024-01-05")
        columns = {file.labels[i]: (file, i) for i in file.defaults}
        meta = pd.DataFrame(dict(Column=list(columns), File=file.name, Maturity=[2, 5], Unit="%"), index=list(columns))
        quotes = {k: data.asof_quotes(f, i, "%", asof)[0] for k, (f, i) in columns.items()}
        ref = benchmarks.reference(pd.DataFrame(quotes) * 100, meta, "USD", columns=columns, asof=asof)
        self.assertEqual(ref["levels"].iloc[0].tolist(), [500., 600.])
        self.assertEqual(ref["vintage"].iloc[0].tolist(), ["v2", "v2"])
        self.assertEqual(ref["availability"].iloc[0], pd.Timestamp("2024-01-05 17:00"))
        conflict = data.parse_csv(raw.replace(b"v2", b"v1"), "v.csv")
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            data.asof_quotes(conflict, conflict.defaults[0], "%", asof)

    def test_fed_published_parameters(self):
        # Fed staff GSW table, https://www.federalreserve.gov/data/yield-curve-tables/feds200628_1.html
        raw = (b"Date,BETA0,BETA1,BETA2,BETA3,TAU1,TAU2,SVENPY02,SVENPY05,SVENPY07,SVENPY10\n"
               b"2026-12-18,0.00327110750461439,4.71643676030438,-484.418336096841,495.64724713203,"
               b"14.1194192224101,14.3215290361515,4.7713,4.8436,4.9192,5.0447\n"
               b"2026-12-17,0.00300828919288928,4.69519827444405,-474.562150973482,485.83275636048,"
               b"14.240929175655,14.4443721835421,4.7622,4.8454,4.9247,5.0524")
        f = data.read_table(raw, "curve.csv")
        with patch.object(curves, "fit", side_effect=AssertionError("unexpected calibration")):
            ref = benchmarks.parameters(f, [2, 5, 7, 10])
            self.assertLess(ref["discrepancy"].abs().to_numpy().max(), .006)
            np.testing.assert_allclose(ref["levels"].iloc[-1], [477.13, 484.36, 491.92, 504.47])
            changed = benchmarks.parameters(f.assign(SVENPY02="4"), [2, 5, 7, 10])
            pd.testing.assert_frame_equal(changed["derived"], ref["derived"])
            self.assertNotEqual(changed["identity"], ref["identity"])
            partial = benchmarks.parameters(f.assign(SVENPY02=""), [2, 3])
            self.assertTrue(partial["levels"][2].isna().all())
            self.assertTrue(partial["derived"][2].notna().all())
            pd.testing.assert_series_equal(partial["levels"][3], partial["derived"][3])
        self.assertTrue(ref["retrospective"])
        self.assertEqual(ref["status"], "Imported")
        with self.assertRaises(TypeError):
            benchmarks.parameters(f, [2], effects=["issue_date"])

    def test_parameter_dates_and_units(self):
        raw = (b"Date,Vintage,Published,Beta0,Beta1,Beta2,Beta3,Tau1,Tau2\n"
               b"1979-12-31,a,1980-01-03,1,1,1,0,1,1\n"
               b"2024-01-03,b,2024-01-03T11:00:00Z,-.01,0,0,0,1,2\n"
               b"2024-01-03,c,2024-01-03T16:00:00Z,.03,0,0,0,1,2\n"
               b"2024-01-04,d,2024-01-04,.02,0,0,0,0,2")
        f = data.read_table(raw, "parameters.csv")
        early = benchmarks.parameters(f, [2], "Continuous zero", asof="2024-01-03T12:00Z", beta_unit="decimal")
        self.assertEqual(early["levels"].iloc[-1, 0], -100.)
        self.assertEqual(early["vintage"].iloc[-1], "b")
        self.assertFalse(early["errors"])
        self.assertAlmostEqual(early["levels"].iloc[0, 0], 1e4 * curves.gsw_zero(2, [1, 1, 1, 0], [1, 1]))
        late = benchmarks.parameters(f, [2], "Continuous zero", start="2024-01-03", beta_unit="decimal")
        self.assertEqual(late["levels"].iloc[0, 0], 300.)
        self.assertIn(pd.Timestamp("2024-01-04"), late["errors"])
        self.assertTrue(pd.isna(late["levels"].iloc[-1, 0]))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            benchmarks.parameters(f.drop(columns="Vintage"), [2])
        np.testing.assert_allclose(benchmarks.gsw_zero([0, 1.e-14], [.01, .02, .03, -.01], [1, 2]), .03)

    def test_cmt_source_methods(self):
        raw = (b"Date,Published,Vintage,DGS2,DGS5\n"
               b"2021-12-03,2021-12-06,a,1,2\n2021-12-06,2021-12-07,b,2,3")
        f = data.parse_csv(raw, "official.csv")
        columns = {f.labels[i]: (f, i) for i in f.defaults}
        meta = pd.DataFrame(dict(Column=list(columns), File=f.name, Maturity=[2, 5], Unit="%"), index=list(columns))
        levels = pd.DataFrame([[100, 200], [200, 300]], columns=meta.index, index=pd.to_datetime(f.raw.Date))
        ref = benchmarks.reference(levels, meta, "USD", columns=columns, asof=pd.Timestamp("2021-12-06"))
        self.assertEqual(ref["levels"].shape, (1, 2))
        self.assertEqual(ref["availability"].iloc[0], pd.Timestamp("2021-12-06"))
        self.assertEqual(ref["status"], "Imported")
        for day, expected in zip(levels.index, ["Quasi-cubic Hermite", "Monotone convex"]):
            self.assertEqual(benchmarks.method(ref["provider"], day), expected)
        with self.assertRaises(TypeError):
            benchmarks.reference(levels, meta, "USD", status="Published")

    def test_reference_comparison(self):
        from scipy.interpolate import CubicSpline

        days = pd.to_datetime(["2024-01-03", "2024-01-04", "2024-01-05", "2024-01-12"])
        bonds = pd.DataFrame(dict(maturity_date=pd.to_datetime(["2025-01-01", "2030-01-01"])))
        history = {d: dict(bonds=bonds.assign(settlement_date=d), spline=CubicSpline([0, 10], [0, -.10])) for d in days}
        history[days[-1]] = {"error": "failed fit"}
        observed = pd.DataFrame([[-90, -80], [-95, -81], [-93, -82]], index=days[[0, 1, 3]], columns=["a", "b"])
        meta = pd.DataFrame(dict(Column=["DE_2Y", "DE_5Y"], File="x", Maturity=[2, 5], Unit="bp"), index=observed.columns)
        ref = benchmarks.reference(observed, meta, "EUR")
        book, supplied, gap = benchmarks.compare(ref, history, "German federal", [2, 5], weekly=True)
        self.assertEqual(gap.index.tolist(), [days[1], days[3]])
        self.assertTrue(gap.iloc[-1].isna().all())
        np.testing.assert_allclose(book.iloc[0], np.expm1(-.01) * 10000)
        np.testing.assert_allclose(gap.iloc[0], book.iloc[0] - supplied.iloc[0])
        self.assertEqual(ref["levels"].shape, (3, 2))
        zero = benchmarks.reference(observed, meta.assign(Column=["SVENY02", "SVENY05"]), "USD")
        book, _, _ = benchmarks.compare(zero, history, "US Treasury", [2, 5], asof=days[0])
        np.testing.assert_allclose(book.iloc[0], -100)
        par = benchmarks.reference(observed, meta.assign(Column=["DGS2", "DGS5"]), "USD")
        book, _, _ = benchmarks.compare(par, history, "US Treasury", [2, 5])
        expected, _ = curves.par_history(history, [2, 5], "US Treasury")
        np.testing.assert_allclose(book, expected * 10000)
        with self.assertRaisesRegex(ValueError, "same issuer"):
            benchmarks.compare(benchmarks.reference(observed, meta.assign(Column=["ECB2Y", "ECB5Y"]), "EUR"),
                               history, "German federal", [2, 5])
        with self.assertRaisesRegex(ValueError, "same issuer"):
            benchmarks.compare(benchmarks.reference(observed, meta.assign(Column=["DFII2", "DFII5"]), "USD"),
                               history, "US Treasury", [2, 5])


class BondRollChecks(unittest.TestCase):
    def setUp(self):
        self.market = "US Treasury"
        self.note = dict(issue_id="A", quote_date=pd.Timestamp("2024-02-28"),
                         settlement_date=pd.Timestamp("2024-02-29"), maturity_date=pd.Timestamp("2025-02-28"),
                         coupon_pct=4., frequency=2)
        self.due = pd.Timestamp("2024-08-31")
        self.paid = pd.Timestamp("2024-09-03")

    def test_constant_gap_roll(self):
        # Both splines give D(t) = exp(-.03 t). The fitted issue has a premium to this curve.
        splines = (curves.CubicSpline([0., 1.], [0., .03]),
                   curves.ExponentialSpline(.03, np.polynomial.Polynomial([1.]), 1.))
        for market, frequency in curves.FREQUENCY.items():
            terms = dict(self.note, frequency=frequency)
            bond, _ = curves._schedule(terms, market, 0)
            common = bond.flows @ np.exp(-.03 * bond.times)
            y = bond.yield_from_price(common)
            row = curves.supplied_valuation(dict(terms, ytm=y+.001, fitted_ytm=y-.002,
                                                  common_price=common), market)
            self.assertGreater(row["fitted_price"], common)
            self.assertAlmostEqual(row["spread_bp"], 30.)
            for spline in splines:
                with self.subTest(market=market, spline=type(spline).__name__):
                    same = curves.roll(row, market, spline, terms["settlement_date"])
                    self.assertEqual(same["roll_price"], row["dirty_price"])
                    self.assertEqual(same["coupons"], 0.)
                    result = curves.roll(row, market, spline, self.due)
                    self.assertAlmostEqual(result["gap_bp"], 10.)
                    self.assertEqual(result["coupons"], 2. if frequency == 2 else 0.)
                    # A single remaining payment, with 181 days to redemption.
                    periods = 1. if frequency == 2 else 181/365
                    rate = np.expm1(.03 * 181/365 / periods) + .001 / frequency
                    self.assertAlmostEqual(result["roll_price"], (100+4/frequency) / (1+rate)**periods)

    def test_coupon_entitlement(self):
        note = dict(self.note, clean_price=100., ex_coupon_date=self.due)
        before = curves.coupon_flows(note, self.market, self.due - pd.Timedelta(days=1))
        self.assertEqual(before["coupons"], 0.)
        earned = curves.roll(note, self.market, curves.CubicSpline([0, 1], [0, 0]), self.due)
        self.assertEqual(earned["coupon_dates"], (self.due,))
        self.assertEqual(earned["payment_dates"], (self.paid,))
        self.assertEqual((earned["coupons"], earned["receivable"]), (2., 2.))
        paid = curves.coupon_flows(note, self.market, self.paid)
        self.assertEqual((paid["coupons"], paid["receivable"]), (2., 0.))
        for terms in (dict(self.note, settlement_date=self.due), dict(self.note, coupon_pct=0.)):
            self.assertEqual(curves.coupon_flows(terms, self.market, self.paid)["coupons"], 0.)

    def test_settlement_and_coverage(self):
        self.assertEqual(curves.settlement_date(date(2018, 12, 31), self.market), pd.Timestamp("2019-01-02"))
        self.assertEqual(curves.settlement_date(date(2019, 4, 1), self.market), pd.Timestamp("2019-04-02"))
        self.assertIsNone(curves.settlement_date(self.due, self.market))
        self.assertIsNone(curves.settlement_date(self.paid, "German federal"))
        for end in (self.note["quote_date"], self.note["maturity_date"]):
            with self.assertRaises(ValueError):
                curves.coupon_flows(self.note, self.market, end)
        for spline in (curves.CubicSpline([0., .5], [0., .01]),
                       curves.ExponentialSpline(.03, np.polynomial.Polynomial([1.]), .5)):
            with self.assertRaises(ValueError):
                curves.roll(dict(self.note, dirty_price=100.), self.market, spline, self.due)

    def test_supplied_prices_and_yields(self):
        terms = dict(self.note, settlement_date=pd.Timestamp("2024-05-01"), clean_price=99.5,
                     fitted_price=101.)
        result = curves.supplied_valuation(terms, self.market)
        dirty = 99.5 + 2 * 62/184
        self.assertAlmostEqual(result["dirty_price"], dirty)
        bond, y = result["bond"], result["ytm"]
        self.assertAlmostEqual(bond.price(y), dirty)
        self.assertAlmostEqual(bond.price(result["fitted_ytm"]), 101.)
        self.assertAlmostEqual(result["bpv"], (bond.price(y-.0001) - bond.price(y+.0001)) / 2)
        self.assertAlmostEqual(result["spread_bp"], (y - result["fitted_ytm"]) * 1e4)
        self.assertEqual(curves.supplied_valuation(dict(spread_bp=-2.), self.market)["spread_bp"], -2.)
        pair = curves.supplied_valuation(dict(ytm=.021, fitted_ytm=.022), self.market)
        self.assertAlmostEqual(pair["spread_bp"], -10.)
        for change in (dict(ytm=.01), dict(fitted_ytm=.04), dict(accrued=.01), dict(dirty_price=99.5),
                       dict(spread_bp=-2.), dict(bpv=2.), dict(inflation_linked=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                curves.supplied_valuation(dict(terms, **change), self.market)


class ValuationSourceChecks(unittest.TestCase):
    day = pd.Timestamp("2024-01-03")
    prices = ("Date,ID,Settlement,Dirty,Quote timestamp,Available timestamp\n"
              "2024-01-03,001,2024-01-05,101,2024-01-03T15:00Z,2024-01-03T15:00Z")

    def test_intraday_bid_ask(self):
        def match(bid, ask, release):
            terms = ("Date,ID,Maturity,Coupon %,Repo rate %,Bid price,Ask price,Bid timestamp,Ask timestamp,"
                     "Available timestamp\n2024-01-03,001,2032-01-31,3,-0.2,100,100.02,"
                     f"2024-01-03T{bid},2024-01-03T{ask},2024-01-03T{release}")
            return IssueCharacteristicChecks().history(terms, self.prices)[0]

        timely = match("14:00Z", "09:00-05:00", "14:30Z")
        self.assertAlmostEqual(timely.bid_ask_price.iloc[0], .02)
        self.assertEqual(data.valuation_timing(timely, self.day, ["bid_ask_price"]), "")
        for bid, ask in (("20:00Z", "20:00Z"), ("20:00Z", "14:00Z"), ("14:00Z", "20:00Z")):
            late = match(bid, ask, "14:30Z")
            self.assertTrue(late.bid_ask_price.isna().all())
            self.assertEqual(late.coupon_pct.iloc[0], 3)
            self.assertEqual(late.repo_rate_pct.iloc[0], -.2)
        self.assertIn("Missing applicable terms", match("14:00Z", "14:00Z", "16:00Z"))

    def test_all_inputs_at_cutoff(self):
        terms = "Date,ID,Outstanding bn\n2024-01-03,001,5"
        prices = self.prices.replace("Dirty", "Maturity,Coupon %,Dirty").replace(",101,", ",2032-01-31,3,101,")
        rows = IssueCharacteristicChecks().history(terms, prices)[0]
        self.assertEqual(data.valuation_timing(rows, self.day), "")
        self.assertIn("Retrospective", data.valuation_timing(rows, self.day, ["amount_outstanding_bn"]))
        later = rows.assign(issue_id="002", available_date=pd.Timestamp("2024-01-04"))
        with self.assertRaisesRegex(ValueError, "cutoff"):
            data.valuation_timing(pd.concat([rows, later]), self.day)
        self.assertIn("Retrospective", data.valuation_timing(later, pd.Timestamp("2024-01-04")))

    def test_supplied_issue_history(self):
        raw = data.read_table(b"Quote,ID,Issuer,Currency,Maturity,Spread,Published,Repo rate %\n"
                              b"2024-01-02,001,UST,USD,2030-01-31,2,2024-01-02,2\n"
                              b"2024-01-03,001,US Treasury,USD,2030-01-31,-1,2024-01-03,0\n"
                              b"2024-01-03,001,US Treasury,USD,2030-01-31,9,2024-01-04,1\n"
                              b"2024-01-04,001,UST,USD,2030-01-31,bad,2024-01-04,1", "issues.csv")
        rows = data.issue_valuations(raw, "US Treasury", self.day, self.day)
        self.assertEqual(rows.issue_id.tolist(), ["001", "001"])
        self.assertEqual(rows.spread_bp.tolist(), [2, -1])
        latest = data.issue_valuations(raw, "US Treasury", self.day, self.day, start=self.day)
        self.assertEqual(latest.spread_bp.tolist(), [-1])
        self.assertEqual(rows.repo_rate_pct.tolist(), [2, 0])
        self.assertTrue(rows.bpv.isna().all())
        self.assertEqual(data.valuation_timing(rows, self.day), "")
        revised = data.issue_valuations(raw, "US Treasury", self.day, pd.Timestamp("2024-01-04"))
        self.assertEqual(revised.spread_bp.tolist(), [2, 9])

    def test_supplied_units_and_identity(self):
        raw = pd.DataFrame([["001", "US", "USD", "2024-01-03", "2030-01-31", 2.5, 2.51, 2, 1000]],
                           columns=["ID", "Issuer", "Currency", "Quote", "Maturity",
                                    "Observed yield", "Fitted yield", "BPV", "Face"])

        def load(table, unit="Percent"):
            return data.issue_valuations(table, "US Treasury", self.day, self.day, "Curve-only", unit)

        rows = load(raw)
        self.assertAlmostEqual(rows.spread_bp.iloc[0], -1)
        self.assertAlmostEqual(rows.bpv.iloc[0], .2)
        self.assertIn("Retrospective", data.valuation_timing(rows, self.day))
        for unit, factor in (("Decimal", .01), ("bp", 100)):
            changed = raw.copy()
            changed[["Observed yield", "Fitted yield"]] *= factor
            self.assertAlmostEqual(load(changed, unit).spread_bp.iloc[0], -1)
        for override in (dict(Issuer="Other"), dict(Currency="EUR"), dict(Spread=1), dict(Face=None),
                         dict(TIPS="yes"), dict(Basis="Issue-adjusted"), dict(Quote="2024-01-04")):
            with self.subTest(override=override), self.assertRaises(ValueError):
                load(raw.assign(**override))

    def test_indexed_metadata_overrides_nominal_label(self):
        self.assertEqual(data.instrument("TIPSY02", "Yield curve")["Curve"], "Indexed")
        file = data.parse_csv(b"Date,DGS2\n2024-01-03,2\n2024-01-04,2.1", "test.csv")
        file.raw.attrs["metadata"] = {"DGS2": {"description": "Real 2-year government yield"}}
        self.assertEqual(data.series_instrument(file, 1, "Yield curve")["Curve"], "Indexed")


class SelectionChecks(unittest.TestCase):
    def test_calendar_window_and_issue_order(self):
        day = pd.Timestamp("2018-12-31")
        target = pca.bond_target(day, 5)
        self.assertEqual(pca.bond_target(pd.Timestamp("2023-02-28"), 1), pd.Timestamp("2024-02-29"))
        self.assertIsNone(pca.bond_target(day, 1.01))
        bonds = pd.DataFrame(dict(issue_id=list("BACDEF"), spread_bp=[2., 2., 2., -1., 9., 7.],
                                  independent=[True]*5 + [False], maturity_date=pd.to_datetime([
                                      "2023-10-31", "2023-10-31", "2023-12-31", "2024-02-29",
                                      "2024-03-01", "2023-11-30"])))
        for weight, side, expected in [(1, -1, "CABDF"), (-1, -1, "DCABF"), (1, 1, "DCABF"),
                                       (1, None, "ABFCD")]:
            direction = pca.bond_side(weight, side)
            self.assertEqual(list(pca.bond_candidates(bonds, target, direction).index), list(expected))
        self.assertEqual(list(pca.bond_candidates(bonds, target, 1, 0).index), ["C"])
        self.assertTrue(pca.bond_candidates(bonds, target, 1, 0, "2023-12-30").empty)
        self.assertEqual(len(pca.bond_candidates(bonds, target, 1, None)), 6)

    def test_fixed_residual_position(self):
        days = pd.date_range("2020-01-03", periods=6, freq="W-FRI")
        day = days[-2]
        lines = pd.DataFrame(dict(B=[np.nan, 1, 1, 1, -3, 900], A=[2, 1, 0, 1, 2, 400],
                                  C=[np.nan, np.nan, 0, 2, 1, 300]), index=days)
        bonds = pd.DataFrame(dict(quote_date=day, settlement_date=day, market="US Treasury", currency="USD",
                                  maturity_date=[day + pd.Timedelta(weeks=n) for n in (8, 3, 6)],
                                  spread_bp=lines.loc[day], dirty_price=99., fitted_price=100., independent=True),
                             index=list("ABC")).assign(bpv=[.05, .08, .3], face_unit=[100., 100., 1000.])

        def position(sides, targets, lots=None, rows=bonds, history=lines):
            return pca.residual_position(rows.iloc[:len(sides)], history, day, "Weekly", "USD", sides, targets, lots)

        switch = position(["Buy", "Sell"], [100, 100])
        expected = (lines.A - lines.B).loc[days[1]:day]
        np.testing.assert_array_equal(switch["series"], expected)
        self.assertEqual(switch["limit"], 2)
        self.assertEqual(switch["direction"], -1)
        falls = -np.eye(2) @ switch["weights"]
        np.testing.assert_allclose(switch["direction"] * switch["scale"] * falls, [100, -100])
        reverse = position(["Sell", "Buy"], [100, 100])
        np.testing.assert_array_equal(reverse["series"], -expected)
        for side, direction in [("Buy", -1), ("Sell", 1)]:
            one = position([side], [100])
            self.assertEqual(one["direction"], direction)
            pd.testing.assert_series_equal(one["series"], lines.A.loc[:day])
        sides = ["Buy", "Sell", "Buy"]
        basket = position(sides, [100, 80, 60])
        twice = position(sides, [200, 160, 120])
        np.testing.assert_allclose(basket["weights"], [1, -.8, .6])
        combined = lines.A - .8 * lines.B + .6 * lines.C
        np.testing.assert_allclose(basket["series"], combined.loc[days[2]:day])
        pd.testing.assert_series_equal(twice["series"], basket["series"])
        np.testing.assert_allclose(twice["legs"].face, [400000, -200000, 400000])
        rounded = position(sides, [100, 80, 60], [60000., 30000., 30000.])
        legs = rounded["legs"]
        np.testing.assert_allclose(legs.signed_bpv, [90, -72, 63])
        np.testing.assert_allclose(rounded["weights"], -pca.quote_weights(legs.face, legs.bpv, legs.face_unit, 90))
        gaps = lines.copy()
        gaps.at[days[3], "B"] = np.nan
        self.assertTrue(pd.isna(position(sides, [1]*3, history=gaps)["series"].loc[days[3]]))
        gaps.at[day, "A"] = np.nan
        with self.assertRaises(ValueError):
            position(sides, [1]*3, history=gaps)
        for inputs in [dict(currency="EUR"), dict(market="German federal"), dict(independent=False),
                       dict(bpv=0), dict(face_unit=-1), dict(quote_date=days[0]), dict(settlement_date=pd.NaT)]:
            with self.subTest(inputs), self.assertRaises(ValueError):
                position(sides, [1]*3, rows=bonds.assign(**inputs))
        for bad in [([None], [1]), (["Buy"], [0]), (["Sell"], [1], [1e6])]:
            with self.assertRaises(ValueError):
                position(*bad)

    def test_issue_evidence(self):
        levels = [.68, .71, .70, .77, .79, .79, .82, .86]
        dates = pd.date_range("2020-01-03", periods=len(levels), freq="W-FRI")
        bonds = pd.DataFrame(dict(issue_id=["A", "B"], independent=True, maturity_date=pd.Timestamp("2024-01-01")))
        history = {d: dict(bonds=bonds.assign(spread_bp=[v, -v]), method="Cubic spline")
                   for d, v in zip(dates, levels)}
        lines = pca.issue_history(history, ["A"], dates[-1], weekly=True)
        self.assertEqual(list(lines.A), levels)
        fit = models.fit_ou(levels)
        buy = pca.issue_stats(lines, bonds, "Weekly", 2, 1).loc["A"]
        sell = pca.issue_stats(lines, bonds, "Weekly", 2, -1).loc["A"]
        self.assertEqual(buy.mu, sell.mu)
        self.assertAlmostEqual(buy.mu, fit["mu"])
        self.assertAlmostEqual(buy.z, (levels[-1] - np.mean(levels)) / np.std(levels, ddof=1))
        self.assertAlmostEqual(buy.change, (buy.mu - levels[-1]) * (1 - np.exp(-2 * fit["k"])))
        self.assertAlmostEqual(buy.sharpe, -sell.sharpe)
        forecast = dict(change=np.array([-.4]), sd=np.array([.8]))
        with patch.object(models, "conditional_distributions", return_value=(forecast, 1)):
            for direction in (1, -1):
                ratios = pca.issue_stats(lines, bonds, "Weekly", 2, direction)
                self.assertAlmostEqual(ratios.at["A", "sharpe"], .5 * direction)
        mature = bonds.assign(maturity_date=dates[-1] + pd.Timedelta(14, "D"))
        self.assertTrue(pd.isna(pca.issue_stats(lines, mature, "Weekly", 2, 1).at["A", "change"]))
        for clock in data.FREQUENCIES:
            day = pd.Timestamp("2024-01-31")
            end = day + pd.offsets.BDay(2) if clock == "Daily" else pca.carry_date(day, 2, clock)
            self.assertEqual(pca.issue_horizon(day, end, clock), 1)
            self.assertEqual(pca.issue_horizon(day, end + pd.Timedelta(days=1), clock), 2)
        self.assertEqual(pca.issue_stats(lines, bonds, "").at["A", "count"], len(levels))
        constant = pca.issue_stats(lines * 0, bonds, "Weekly", 2, 1)
        self.assertTrue(constant.loc["A", ["z", "mu", "sharpe"]].isna().all())
        history[dates[-1]]["bonds"].loc[0, "independent"] = False
        mechanical = pca.issue_history(history, ["A"], dates[-1], weekly=True)
        masked = pca.issue_stats(mechanical, bonds, "Weekly", 2, 1).loc["A"]
        self.assertEqual(masked["count"], len(levels) - 1)
        self.assertTrue(masked[["current", "z", "mu", "sharpe"]].isna().all())
        history[dates[1]]["method"] = "Exponential spline"
        history[dates[2]]["error"] = "failed"
        history[dates[3]]["bonds"].loc[0, "independent"] = False
        del history[dates[4]]
        gaps = pca.issue_history(history, ["A"], dates[-2], weekly=True)
        self.assertTrue(gaps.A.iloc[1:5].isna().all())
        self.assertEqual(gaps.index[-1], dates[-2])
        self.assertTrue(pd.isna(pca.issue_stats(gaps, bonds, "Weekly", 2, 1).at["A", "mu"]))
        for invalid in (gaps.A, mechanical.A, lines.A * 0, lines.A.iloc[:2], lines.A.drop(dates[3])):
            tests = diag.level_tests(invalid, issue_frequency="Weekly")
            self.assertEqual(tests["label"], "Unavailable")
            self.assertTrue(tests["reason"])
        young = lines.A.copy()
        young.iloc[:2] = np.nan
        with patch.object(diag, "stationarity", return_value=STATIONARY) as check:
            tests = diag.level_tests(young, issue_frequency="Weekly")
            pd.testing.assert_series_equal(check.call_args.args[0], lines.A.iloc[2:])
        self.assertEqual(tests["label"], "Pass")
        self.assertEqual(tests["levels"], STATIONARY)
        fits = {}
        with patch.object(models, "fit_ou", side_effect=ValueError("Invalid slope")) as estimate:
            for steps in (2, 4):
                failed = pca.issue_stats(lines, bonds, "Weekly", steps, 1, eligible={"A"}, fits=fits)
                self.assertEqual(failed.at["A", "reason"], "Invalid slope")
                self.assertTrue(failed.loc["A", ["half_life", "change", "sharpe"]].isna().all())
            estimate.assert_called_once()
        gated = pca.issue_stats(lines, mature, "Weekly", 2, 1, eligible={"A"})
        self.assertTrue(np.isfinite(gated.at["A", "half_life"]))
        self.assertTrue(pd.isna(gated.at["A", "sharpe"]))
        with patch.object(diag, "stationarity", side_effect=ValueError("Invalid sample")):
            self.assertEqual(diag.level_tests(lines.A, issue_frequency="Weekly")["label"], "Unavailable")

    def test_observed_cash_and_entry_cutoff(self):
        day, middle, end = pd.date_range("2024-01-05", periods=3, freq="W-FRI")
        quotes = CurveWorkflowChecks.quotes([day, middle, end])
        frame = data.read_table(quotes.to_csv(index=False).encode(), "test.csv")
        prices = data.map_bonds(frame, data.bond_layout(frame)["mapping"], coupon_unit="Percent", asof=day)
        source = BondSourceChecks.history(data.prepare_bonds(prices, "US Treasury"), asof=day)
        source["evaluation"] = prices, None
        settings = (1, (0, 2, 5, 7, 12), (), curves.LOSSES[0], curves.METHODS[0])
        fitted = curves.fit_history(source["history"], "US Treasury", *settings)
        result = dict(history=fitted, settings=settings)
        legs = fitted[day]["bonds"].set_index("issue_id").loc[["001", "002"]]
        lines = pca.issue_history(fitted, legs.index, day)
        position = pca.residual_position(legs, lines, day, "Weekly", "USD", ["Buy", "Sell"], [100, 100])
        history, sections = pca.outcome_history(source, result, day, end)
        self.assertEqual(list(fitted), [day])
        path, rule = pca.observed_exit(position, history, end)
        self.assertEqual(rule, "Horizon")
        raw = pca.issue_history(history, legs.index, end)
        np.testing.assert_allclose(path, raw["001"] - raw["002"])
        early, rule = pca.observed_exit(position, history, end, stop=path[middle] - .1)
        self.assertEqual((rule, early.index[-1], early.iloc[-1]), ("Stop", middle, path[middle]))
        absent = end + pd.Timedelta(days=3)
        incomplete, _ = pca.observed_exit(position, history, absent)
        self.assertEqual(list(incomplete.index), [day, middle, end, absent])
        self.assertTrue(pd.isna(incomplete.iloc[-1]))
        sale = pca.residual_position(legs.iloc[:1], lines, day, "Weekly", "USD", ["Sell"], [100])
        np.testing.assert_allclose(pca.observed_exit(sale, history, end)[0], raw["001"])
        terms = pd.DataFrame(dict(Costs=[7., 2.], Rate=.02, Basis=360), index=legs.index)
        cash = pca.position_cash(position, end, terms, rows=sections[end])
        roll = pca.position_cash(position, end, terms, settlement=end, spline=fitted[day]["spline"])
        units = position["legs"].face / 100
        dirty = sections[end].set_index("issue_id").loc[legs.index].dirty_price
        gross = units * (dirty - legs.dirty_price + legs.coupon_pct / 2)
        np.testing.assert_allclose(cash["Gross cash"], gross)
        np.testing.assert_allclose(cash["Net cash"], gross - units * legs.dirty_price * .02 * 14 / 360 - terms.Costs)
        np.testing.assert_allclose(cash.Coupons, roll.Coupons)
        self.assertFalse(np.allclose(cash["Gross cash"], roll["Gross cash"]))
        partial = pca.position_cash(position, end, terms.assign(Rate=np.nan), rows=sections[end].iloc[:1])
        self.assertTrue(partial["Net cash"].isna().all())
        np.testing.assert_allclose(partial["Gross cash"], [gross.iloc[0], np.nan])
        self.assertTrue(pca.position_cash(position, absent, terms, rows=sections[end])["Gross cash"].isna().all())
        source["history"].update(sections)
        with patch.object(curves, "fit_history", side_effect=AssertionError):
            cached, _ = pca.outcome_history(source, dict(result, history=history), day, end)
            self.assertIs(cached[end], history[end])
        prices.loc[prices.quote_date.eq(f"{middle:%Y-%m-%d}"), "available_date"] = f"{end:%Y-%m-%d}"
        delayed, _ = pca.outcome_history(source, dict(result, history=history), day, end)
        missing, rule = pca.observed_exit(position, delayed, end, stop=path[middle] - .1)
        self.assertTrue(pd.isna(missing[middle]))
        self.assertEqual(rule, "Horizon")

    def test_funding_and_partial_carry(self):
        entry, exit_date = pd.Timestamp("2019-01-02"), pd.Timestamp("2019-04-02")
        end = pd.Timestamp("2019-04-01")
        positions = pd.DataFrame(dict(ID=["A", "B"], Traded=[1000., -2000.], Face=100., Currency="USD",
                                      Quote=pd.Timestamp("2018-12-31"), Maturity=pd.Timestamp("2025-01-01")))
        quotes = positions.assign(Horizon=end, Settlement=entry, Exit=exit_date, Rate=.02, Basis=360,
                                  Entry=100., Roll=101., Flows=.5)
        parts = pca.bond_carry(positions, end, quotes, details=True)
        np.testing.assert_allclose(parts.Funding, [-5, 10])
        np.testing.assert_allclose(parts.Carry, [10, -20])
        special = quotes.assign(Rate=[0., -.01])
        np.testing.assert_allclose(pca.bond_carry(positions, end, special), [15, -35])
        manual = quotes.assign(Rate=np.nan, Funding=[10., np.nan])
        parts = pca.bond_carry(positions, end, manual, details=True)
        np.testing.assert_allclose(parts.Carry, [25., np.nan])
        np.testing.assert_allclose(parts.Coupons, [5, -10])
        with self.assertRaises(ValueError):
            pca.bond_carry(positions, end, quotes.assign(Funding=10.))
        with self.assertRaises(ValueError):
            pca.bond_carry(positions, end, quotes.assign(Settlement=end, Exit=entry))
        same = quotes.assign(Settlement=exit_date)
        np.testing.assert_allclose(pca.bond_carry(positions, end, same), [0., 0.])
        np.testing.assert_allclose(pca.bond_carry(positions, end, same.assign(Flows=0.), observed=True), [10., -20.])

    def test_treasury_selection_and_carry(self):
        name = next((f for f in data.local_files("bond_data")
                     if f.endswith("US_Treasury_FedInvest_2014-2018_weekly.csv")), None)
        if not name:
            self.skipTest("Local Treasury quotes unavailable")
        day, market = pd.Timestamp("2018-12-31"), "US Treasury"
        history = BondSourceChecks.history(data.bond_csv(data.read_local(name)), asof=day)["history"]
        fits = curves.fit_history(history, market, 1, curves.KNOTS, (), curves.LOSSES[0])
        rates, errors = curves.par_history(fits, (2, 5, 7, 10), market)
        self.assertFalse(errors)
        entry = fits[day]["bonds"]
        self.assertEqual((len(rates), len(entry)), (262, 261))
        legs = ["2Y", "5Y", "10Y"]
        weights = pca.hedge(pca.fit(rates * 1e4), legs, "5Y", -1, "PC3").loc[legs]
        np.testing.assert_allclose(weights, [.421, -1, .60824], atol=5e-6)
        ids = ["912828P87", "9128285P1", "912810FF0"]
        for tenor, weight, count, issue in zip((2, 5, 10), weights, (20, 10, 3), ids):
            rows = pca.bond_candidates(entry, pca.bond_target(day, tenor), pca.bond_side(weight, -1))
            self.assertEqual((len(rows), rows.index[0]), (count, issue))
        self.assertIn("9128285M8", rows.index)
        lines = pca.issue_history(fits, ids, day, weekly=True)
        stats = pca.issue_stats(lines, entry, "Weekly", 2)
        np.testing.assert_array_equal(stats["count"], [149, 6, 262])
        np.testing.assert_allclose(stats["mean"], [-.214, -2.683, -.366], atol=.001)
        np.testing.assert_allclose(stats.z, [.96, -.21, 2.81], atol=.005)
        self.assertTrue(pd.isna(stats.at[ids[1], "mu"]))
        chosen = entry.set_index("issue_id").loc[ids]
        np.testing.assert_allclose(chosen.spread_bp, [1.360556, -2.720296, 1.453036], atol=1e-6)
        np.testing.assert_allclose(chosen.bpv, [.0205042544, .0464030962, .0967846879], atol=1e-10)
        terms = pd.DataFrame(dict(Curve=legs, ID=ids, Currency="USD", Quote=day, Use=True, Face=100., Lot=1000.,
                                  Maturity=chosen.maturity_date.values, Spread=chosen.spread_bp.values, BPV=chosen.bpv.values))
        _, positions = pca.bond_size(weights, pca.bond_issues(terms, weights.index, day, "USD"), -1, 1000)
        np.testing.assert_array_equal(positions.Traded, [2053000, -2155000, 628000])
        end, exit_date = pca.carry_date(day, 13, "Weekly"), pd.Timestamp("2019-04-02")
        rolls = [curves.roll(row, market, fits[day]["spline"], exit_date) for _, row in chosen.iterrows()]
        cash = positions.assign(Horizon=end, Entry=chosen.dirty_price.values, Roll=[r["roll_price"] for r in rolls],
                                Flows=[r["coupons"] for r in rolls], Settlement=chosen.settlement_date.values,
                                Exit=exit_date, Rate=.0246, Basis=360)
        parts = pca.bond_carry(positions, end, cash, details=True)
        np.testing.assert_allclose(parts.Funding, [-12311.61, 13519.73, -4732.74], atol=.005)
        np.testing.assert_allclose(parts.Carry, [-712.95, -741.83, 876.98], atol=.005)
        self.assertAlmostEqual(parts.Carry.sum(), -577.80, delta=.05)


class TreasuryInputChecks(unittest.TestCase):
    @staticmethod
    def mapped(text, terms=False):
        frame = data.read_table(text.encode(), "input.csv", header=1)
        return data.map_bonds(frame, data.bond_layout(frame, terms)["mapping"], terms=terms,
                              coupon_unit="Percent", decimal=".")

    def test_bill_units_and_universe(self):
        day = pd.Timestamp("2024-01-03")
        bills = self.mapped("Date,ID,Settlement,Maturity,Original tenor,Bill discount %\n"
                            "2024-01-03,T4,2024-01-04,2024-02-01,4-Week,5.25%")
        other = self.mapped("Date,ID,Settlement,Maturity,Original tenor,Bill BEY (decimal)\n"
                            "2024-01-03,T13,2024-01-04,2024-04-04,13W,.052")
        note = self.mapped("Date,ID,Settlement,Maturity,Coupon %,Dirty\n"
                           "2024-01-03,N,2024-01-04,2026-01-15,4,99")
        standalone = data.prepare_bonds(bills, "US Treasury")
        self.assertAlmostEqual(BondSourceChecks.history(standalone)["history"][day].bill_discount.iloc[0], .0525)
        rows = data.prepare_bonds(pd.concat([bills, other, note]), "US Treasury")
        quotes = BondSourceChecks.history(rows)["history"][day]
        section = curves.cross_section(quotes, "US Treasury", 0)
        self.assertEqual(section["bonds"].issue_id.tolist(), ["N"])
        self.assertEqual(section["bills"].issue_id.tolist(), ["T4", "T13"])
        self.assertAlmostEqual(section["bills"].bill_bey.iloc[1], .052)
        np.testing.assert_allclose(section["bills"].original_tenor, [4/52, 13/52])

    def test_auction_terms_at_quote(self):
        prices = self.mapped("Date,ID,Settlement,Maturity,Coupon %,Dirty\n"
                             "2024-01-02,A,2024-01-05,2034-01-05,4,103\n"
                             "2024-01-03,A,2024-01-05,2034-01-05,4,102\n"
                             "2024-02-03,A,2024-02-06,2034-01-05,4,101")
        auctions = self.mapped(
            "ID,Original issue date,Issue date,Auction date,Reopening,Original security term,Security term\n"
            "A,2024-01-05,2024-01-05,2024-01-03,No,10-Year,10-Year\n"
            "A,2024-01-05,2024-02-05,2024-02-02,Yes,10-Year,9-Year 11-Month", True)
        flags = self.mapped("Date,Benchmark ID\n2024-01-03,A", True)
        rows = data.prepare_bonds(prices, "US Treasury", terms=pd.concat([auctions, flags]))
        prior, wi, reopened = BondSourceChecks.history(rows)["history"].values()
        self.assertTrue(prior.auction_date.isna().all())
        self.assertEqual(wi.benchmark.iloc[0], 1)
        self.assertTrue(reopened.benchmark.isna().all())
        self.assertEqual(wi.reopening.iloc[0], 0)
        self.assertEqual(reopened.reopening.iloc[0], 1)
        self.assertEqual(reopened.issue_date.iloc[0], wi.issue_date.iloc[0])
        self.assertEqual(reopened.original_tenor.iloc[0], 10)
        self.assertEqual(len(curves.prepare(wi, "US Treasury", 0)[0]), 1)

    def test_revisions_and_reused_id(self):
        day = pd.Timestamp("2024-01-03")
        quotes = self.mapped("Date,ID,Settlement,Maturity,Coupon %,Dirty,Published at\n"
                             "2024-01-03,A,2024-01-05,2034-01-05,4,99,2024-01-03T12:00Z\n"
                             "2024-01-03,A,2024-01-05,2034-01-05,4,98,2024-01-03T14:00Z\n"
                             "2024-01-03,A,2024-01-05,2034-01-05,4,97,2024-01-04T12:00Z\n"
                             "2024-01-04,A,2024-01-05,2035-01-05,4,101,2024-01-04T14:00Z")
        combined = data.prepare_bonds(pd.concat([quotes.iloc[1:], quotes.iloc[:2]]), "US Treasury")
        sample = BondSourceChecks.history(combined, asof=day)
        self.assertEqual(len(sample["sample"]), 1)
        self.assertEqual(sample["history"][day].dirty_price.tolist(), [98])
        full = BondSourceChecks.history(combined)
        self.assertEqual(full["history"][day].dirty_price.tolist(), [97])
        self.assertIn("Inconsistent maturity or coupon", full["history"][pd.Timestamp("2024-01-04")])


class TreasuryAnchorChecks(unittest.TestCase):
    @staticmethod
    def notes(day="2021-12-03"):
        d = pd.Timestamp(day)
        start = curves.settlement_date(d, "US Treasury")
        tenor = [2, 3, 5, 7, 10, 20, 30]
        rows = pd.DataFrame(dict(quote_date=d, settlement_date=start, coupon_pct=2., frequency=2,
                                 maturity_date=[start + pd.DateOffset(years=k) for k in tenor],
                                 issue_id=[f"N{k}" for k in tenor], dirty_price=[101, 100, 103, 99, 101, 98, 97]))
        bonds, excluded = curves.prepare(rows, "US Treasury", 0)
        if excluded:
            raise AssertionError(excluded)
        return bonds

    def test_dated_anchors(self):
        bonds = self.notes()
        bonds["original_tenor"] = [2, 3, 5, 7, 10, 20, 30]
        bonds["auction_date"] = pd.Timestamp("2021-11-24")
        old = bonds.iloc[[0]].assign(issue_id="A", auction_date=pd.Timestamp("2021-11-01"), benchmark=1)
        future = old.assign(issue_id="WI", auction_date=pd.Timestamp("2021-12-06"))
        rows = pd.concat([bonds, old, future], ignore_index=True)
        anchors, _ = curves.treasury_anchors(rows, None)
        self.assertEqual(anchors.issue_id.iloc[0], "A")
        rows["benchmark"] = np.nan
        rows.loc[0, "reopening"] = 1
        anchors, _ = curves.treasury_anchors(rows, None)
        self.assertEqual(anchors.issue_id.iloc[0], "N2")
        self.assertTrue(anchors.maturity_date.is_unique)
        # Without auction data, distinct issues with identical maturities tie by ID.
        proxies = rows.drop(columns=["original_tenor", "auction_date"])
        fit = curves.treasury_fit(proxies, None)
        self.assertEqual(fit["anchors"].issue_id.iloc[0], "A")
        self.assertTrue(fit["approximate"])
        self.assertIn("Approximate Treasury inputs", fit["warnings"][0])
        self.assertTrue(fit["anchors"].substitution.all())

    def test_substitute_order_and_window(self):
        bonds = self.notes()
        dated = bonds.iloc[[0]].assign(issue_id="Z", original_tenor=2., benchmark=0)
        unknown = bonds.assign(benchmark=1)
        anchors, _ = curves.treasury_anchors(pd.concat([dated, unknown]), None)
        self.assertEqual(anchors.issue_id.iloc[0], "Z")
        self.assertTrue(anchors.substitution.all())
        # A first-off-the-run outside the three-month window cannot displace the proxy.
        dated["maturity_date"] += pd.DateOffset(months=4)
        dated["first_off_the_run"] = 1
        anchors, _ = curves.treasury_anchors(pd.concat([dated, unknown]), None)
        self.assertEqual(anchors.issue_id.iloc[0], "N2")

    def test_reopened_bill(self):
        notes = self.notes("2024-01-03")
        bills = TreasuryInputChecks.mapped(
            "Date,ID,Settlement,Maturity,Original security term,Security term,Reopening,Auction date,Bill discount %\n"
            "2024-01-03,B,2024-01-04,2024-04-04,26-Week,13-Week,Yes,2024-01-02,5.25%")
        rows = data.prepare_bonds(bills, "US Treasury")
        quotes = next(iter(BondSourceChecks.history(rows)["history"].values()))
        self.assertEqual(quotes.original_tenor.iloc[0], .5)
        self.assertEqual(quotes.offered_tenor.iloc[0], .25)
        anchors, _ = curves.treasury_anchors(notes, quotes)
        self.assertEqual(anchors.loc[anchors.issue_id == "B", "sector"].tolist(), ["13W"])
        anchors, warnings = curves.treasury_anchors(notes, quotes.assign(offered_tenor=.5))
        self.assertNotIn("B", anchors.issue_id.tolist())
        self.assertIn("offered term", " ".join(warnings))

    def test_historical_basket(self):
        for day, term in [("2018-10-16", 8), ("2022-10-19", 17), ("2025-02-18", 6)]:
            d = pd.Timestamp(day)
            self.assertNotIn(term, curves._treasury_sectors(d - pd.Timedelta(days=1))[0])
            self.assertIn(term, curves._treasury_sectors(d)[0])
        bonds = self.notes("2020-05-19")
        old = curves.treasury_fit(bonds, None)
        self.assertNotIn("N20", old["anchors"].issue_id.tolist())
        current = curves.treasury_fit(self.notes("2020-05-20"), None)
        self.assertIn("N20", current["anchors"].issue_id.tolist())

    def test_bill_and_coupon_quotes(self):
        bonds = self.notes()
        start = bonds.settlement_date.iloc[0]
        bills = pd.DataFrame(dict(quote_date=bonds.quote_date.iloc[0], settlement_date=start, bill_discount=.02,
                                 instrument_type="Bill", issue_id=["B13", "B52"], original_tenor=[.25, 1.],
                                 maturity_date=[start + pd.Timedelta(days=n) for n in (91, 364)]))
        fit = curves.treasury_fit(bonds, bills)
        factors = 1 - .02 * np.array([91, 364]) / 360
        np.testing.assert_allclose(fit["spline"](np.array([91, 364])/365), factors, atol=1e-14)
        y = fit["anchors"].yield_decimal.iloc[:2].to_numpy()
        self.assertAlmostEqual(y[0], (1 / factors[0] - 1) * 365 / 91)
        self.assertAlmostEqual((1 + y[1]/2) * (1 + y[1]*(364/365 - .5)), 1 / factors[1])
        equivalent = bills.assign(bill_bey=y).drop(columns="bill_discount")
        quote = curves.treasury_fit(bonds, equivalent)
        np.testing.assert_allclose(quote["anchors"].price.iloc[:2], 100 * factors)

    def test_hagan_west(self):
        x = np.array([0., .5, 1., 3., 5., 8., 10., 20., 30.])
        forwards = np.array([.01, .02, -.005, .006, .01, .04, .03, -.01])
        cumulative = np.cumsum(np.diff(x) * forwards)
        model = curves.MonotoneConvex(x[1:], cumulative)
        np.testing.assert_allclose(model(x), np.exp(-np.r_[0., cumulative]), atol=1e-13)
        self.assertTrue((model(np.linspace(0, 30, 200)) > 0).all())
        interior = model.forward.x[1:-1]
        np.testing.assert_allclose(model.forward(interior-1e-9), model.forward(interior+1e-9), atol=1e-8)
        for t0, t1, f in zip(x, x[1:], forwards):
            self.assertAlmostEqual(model.forward.integrate(t0, t1), f * (t1 - t0))

    def test_treasury_pricing(self):
        days = pd.to_datetime(["2021-12-03", "2021-12-06"])
        for d in days:
            notes = self.notes(d)
            fit = curves.fit(notes, effects=["issue_date"], loss=curves.LOSSES[2], method="Monotone convex")
            self.assertIn("model-dependent", " ".join(fit["warnings"]))
            self.assertFalse(fit["bonds"].independent.any())
            self.assertTrue(pca.issue_history({d: fit}, ["N5"], d).isna().all().all())
            with self.assertRaisesRegex(ValueError, "Treasury"):
                curves.fit(notes.assign(issuer="Other"), method="Monotone convex")
            np.testing.assert_allclose(fit["bonds"].common_price, notes.dirty_price, atol=1e-7, rtol=0)
            par, missing = curves.par_history({d: fit}, [1, 5], "US Treasury")
            self.assertIn(d, missing)
            self.assertTrue(pd.isna(par.at[d, "1Y"]))
            self.assertTrue(np.isfinite(par.at[d, "5Y"]))
            row = fit["bonds"].iloc[2]
            rolled = curves.roll(row, "US Treasury", fit["spline"], row.settlement_date)
            self.assertAlmostEqual(rolled["roll_price"], row.dirty_price)

    def test_when_issued(self):
        bonds = self.notes()
        day = bonds.quote_date.iloc[0]
        issue = pd.Timestamp("2021-12-15")
        row = dict(issue_id="WI", original_tenor=2., auction_date=day, quote_date=day, issue_date=issue,
                   settlement_date=issue, maturity_date=issue + pd.DateOffset(years=2),
                   coupon_pct=2., frequency=2, dirty_price=99.5, benchmark=1)
        wi, _ = curves.prepare(pd.DataFrame([row]), "US Treasury", 0)
        rows = pd.concat([bonds, wi], ignore_index=True)
        fit = curves.fit_history({day: rows}, "US Treasury", method="Monotone convex")[day]
        self.assertEqual(fit["anchors"].issue_id.iloc[0], "N2")
        self.assertIn("Different settlement", " ".join(fit["warnings"]))
        wi = fit["bonds"].set_index("issue_id").loc["WI"]
        self.assertTrue(pd.isna(wi.fitted_price))
        self.assertFalse(wi.independent)
        with self.assertRaises(ValueError):
            curves.roll(wi, "US Treasury", fit["spline"], wi.settlement_date)
        rows.loc[rows.issue_id == "WI", "settlement_date"] = pd.NaT
        fallback = curves.fit_history({day: rows}, "US Treasury", method="Monotone convex")[day]
        self.assertEqual(fallback["anchors"].issue_id.iloc[0], "N2")
        self.assertTrue(fallback["approximate"])


class SvenssonChecks(unittest.TestCase):
    market = "US Treasury"

    def prices(self, beta=(-.008, -.011, .02, -.022), tau=(1.3, 5.)):
        """An exact pricing identity, with coupons, negative rates and short maturities."""
        settlement = pd.Timestamp("2016-01-05")
        rows = []
        for months in [2, 3, 12, 24, 36, 48, 60, 72, 84, 108, 120, 144, 180, 240, 300, 360]:
            row = dict(issue_id=str(months), quote_date=settlement, settlement_date=settlement, frequency=2,
                       maturity_date=curves._roll(settlement, months), coupon_pct=3.)
            bond, _ = curves._schedule(row, self.market, 0)
            discount = np.exp(-bond.times * benchmarks.gsw_zero(bond.times, beta, tau))
            rows.append(dict(row, dirty_price=bond.flows @ discount))
        return pd.DataFrame(rows)

    def test_six_parameters_from_cash_flows(self):
        rows = self.prices()
        day = rows.quote_date.iloc[0]
        result = curves.fit_history({day: rows}, self.market, 40, (), ("benchmark",), curves.LOSSES[1], "Svensson")[day]
        np.testing.assert_allclose(result["params"], [-.008, -.011, .02, -.022, 1.3, 5.], atol=1e-8)
        self.assertIn("Issue status unavailable", result["warnings"][0])
        self.assertEqual(len(result["calibration"]), len(rows) - 1)
        self.assertEqual(len(result["bonds"]), len(rows))
        np.testing.assert_allclose(result["bonds"].spread_bp.iloc[1:], 0, atol=1e-7)
        short = result["bonds"].iloc[0]
        self.assertFalse(short.independent)
        self.assertTrue(pd.isna(short.fitted_price))
        with self.assertRaisesRegex(ValueError, "calibration range"):
            curves.roll(short, self.market, result["spline"], short.settlement_date)
        self.assertEqual(curves.discount(result["spline"], 0.), 1.)
        rates, errors = curves.par_history({day: result}, [2, 5, 10], self.market)
        self.assertFalse(errors)
        times = np.arange(.5, 10.1, .5)
        d = curves.discount(result["spline"], times)
        self.assertAlmostEqual(rates.at[day, "10Y"] * .5 * d.sum() + d[-1], 1.)
        row = result["bonds"].iloc[2]
        same = curves.roll(row, self.market, result["spline"], row.settlement_date)
        self.assertEqual(same["roll_price"], row.dirty_price)
        rows.loc[5, "dirty_price"] += .001
        bonds, _ = curves.prepare(rows, self.market, 0)
        fit = curves.fit(bonds, method="Svensson", market=self.market)
        priced = fit["bonds"].loc[fit["calibration"].index]
        duration = 1e4 * priced.bpv / priced.dirty_price
        self.assertAlmostEqual(fit["objective"], np.sum((priced.residual / duration)**2), places=16)

    def test_issue_status(self):
        rows = self.prices()
        rows["on_the_run"] = rows.issue_id.eq("12")
        rows["first_off_the_run"] = rows.issue_id.eq("24")
        sample, excluded, warnings = curves._svensson_sample(rows, self.market)
        self.assertFalse(warnings)
        self.assertEqual(set(rows.issue_id) - set(sample.issue_id), {"2", "12", "24"})
        self.assertEqual(len(excluded), 3)
        rows = self.prices().assign(original_tenor=30.)
        rows["issue_date"] = rows.maturity_date - pd.DateOffset(years=30)
        sample, _, warnings = curves._svensson_sample(rows, self.market)
        self.assertTrue(warnings)
        self.assertEqual(len(sample), len(rows) - 1)
        self.assertEqual(len(curves._svensson_sample(rows, "German federal")[0]), len(rows))
    def test_dated_issuance_universe(self):
        prices = TreasuryInputChecks.mapped("Date,ID,Settlement,Maturity,Coupon %,Dirty\n"
                                            "2024-01-03,A,2024-01-04,2033-01-15,4,103\n"
                                            "2024-01-03,B,2024-01-04,2033-04-15,4,103")
        ledger = TreasuryInputChecks.mapped("Date,ID,Original issue date,Original security term,Issuance complete\n"
                                            "2024-01-03,A,2023-01-15,10-Year,yes\n"
                                            "2024-01-03,B,2023-04-15,10-Year,yes\n"
                                            "2024-01-03,B,2023-04-15,10-Year,yes\n"
                                            "2024-01-03,C,2023-07-15,10-Year,yes", True)
        for complete in (True, False):
            terms = ledger if complete else ledger.drop(columns="issuance_complete")
            rows = data.prepare_bonds(prices, self.market, terms=terms)
            day = next(iter(BondSourceChecks.history(rows)["history"].values()))
            sample, _, warnings = curves._svensson_sample(day, self.market)
            self.assertEqual(bool(warnings), not complete)
            self.assertEqual(sample.issue_id.tolist(), ["A"] if complete else ["A", "B"])

    def test_shared_contractual_accrual(self):
        row = dict(issue_id="A", quote_date=pd.Timestamp("2023-10-27"), settlement_date=pd.Timestamp("2023-10-30"),
                   maturity_date=pd.Timestamp("2025-02-28"), coupon_pct=3.64, frequency=2,
                   clean_price=99.75, accrued=.61, quote_precision=.001)
        bonds, excluded = curves.prepare(pd.DataFrame([row]), self.market)
        self.assertTrue(bonds.empty)
        self.assertIn("2023-10-27 · A", excluded[0])
        with self.assertRaisesRegex(ValueError, "Accrued interest"):
            curves.supplied_valuation(dict(row, fitted_price=100), self.market)
        row.update(accrued=.6004)
        bonds, excluded = curves.prepare(pd.DataFrame([row]), self.market)
        self.assertFalse(excluded)
        self.assertAlmostEqual(bonds.dirty_price.iloc[0], 100.3504)

    def test_identification(self):
        for tau in [(0, 1), (2, -1)]:
            with self.assertRaises(ValueError):
                curves.gsw_zero(1., [0.] * 4, tau)
        for rows in [self.prices().tail(6), self.prices([.03, 0., 0., 0.]), self.prices(tau=(3., 3.))]:
            sample, _ = curves.prepare(rows, self.market, 0)
            with self.assertRaisesRegex(ValueError, "Svensson"):
                curves.svensson_fit(sample, self.market)


class AnalysisDateChecks(unittest.TestCase):
    def local_sources(self, prices, rates):
        root = Path(self.enterContext(TemporaryDirectory())) / "data" / "raw"
        self.enterContext(patch.object(data, "RAW_DIR", root))
        files = {"curve": "bond_data/prices.csv", "pca": "market_series/rates.csv"}
        for key, content in (("curve", prices), ("pca", rates)):
            path = root / files[key]
            path.parent.mkdir(parents=True)
            path.write_bytes(content)
        return files

    def test_snapshot_and_external_history(self):
        day = pd.Timestamp("2018-12-31")
        name = next((f for f in data.local_files("bond_data") if "FedInvest" in f), None)
        if not name or TREASURY not in data.local_files():
            self.skipTest("Local Treasury quotes unavailable")
        lines = data.read_local(name).splitlines()
        snapshot = b"\n".join([lines[0], *(line for line in lines if line.startswith(b"2018-12-31,"))])
        files = self.local_sources(snapshot, data.read_local(TREASURY))
        for order in (["curve", "pca"], ["pca", "curve"]):
            app = fresh()
            state = app.session_state
            for key in order:
                app.multiselect(key=key + "_files").set_value([files[key]]).run()
            app.date_input(key="pca_start").set_value(date(2014, 1, 1))
            app.multiselect(key="pca_columns").set_value(["DGS2", "DGS5", "DGS7", "DGS10"]).run()
            for end in (None, date(2018, 12, 28), date(2025, 12, 31), None):
                app.date_input(key="pca_asof").set_value(end).run()
                self.assertFalse(app.exception)
                self.assertEqual(state["pca_asof"], end)
                cutoff = pd.Timestamp(end) if end else day
                ref = state["references"]["Reference rates"]
                self.assertEqual(ref["panel"]["asof"], cutoff)
                if cutoff < day:
                    self.assertNotIn("curve_source", state)
                    self.assertTrue(any("No bond quotes" in w.value for w in app.warning))
                    continue
                self.assertEqual(state["curve_source"]["asof"], cutoff)
                self.assertEqual(list(state["curve_source"]["history"]), [day])
                if end is None:
                    self.assertEqual(len(ref["panel"]["levels"]), 262)
                    self.assertEqual(ref["levels"].index[-1], day)
            click(app, "next_curves")
            click(app, "curve_run")
            self.assertEqual(len(state["curve_result"]["history"]), 1)
            gap = state["curve_compare"][1][2]
            self.assertEqual(list(gap.dropna().index), [day])
            self.assertEqual(len(state["references"]["Reference rates"]["panel"]["levels"]), 262)

    def test_inference_ignores_later_publications(self):
        prices = (b"Date,ID,Settlement,Maturity,Coupon %,Dirty,Market,Published at\n"
                  b"2024-01-03,A,2024-01-04,2032-01-31,3,101,US,2024-01-03T19:00Z\n"
                  b"2024-01-03,A,2024-01-04,2032-01-31,3,103,US,2024-01-05T11:00Z\n"
                  b"2024-01-04,A,2024-01-05,2032-01-31,3,102,US,2024-01-04T22:00-05:00")
        rates = (b"Date,Published,Vintage,DGS2,DGS5\n"
                 b"2024-01-02,2024-01-02,A,2,4\n2024-01-03,2024-01-03,A,3,6\n"
                 b"2024-01-03,2024-01-05,B,5,9\n2024-01-04,2024-01-05,A,4,8\n"
                 b"2024-01-08,2024-01-08,A,7,")
        files = self.local_sources(prices, rates)
        app = fresh()
        app.multiselect(key="pca_files").set_value([files["pca"]]).run()
        state = app.session_state
        self.assertEqual(state["effective_cutoff"], pd.Timestamp("2024-01-04"))
        app.multiselect(key="curve_files").set_value([files["curve"]]).run()
        self.assertFalse(app.exception)
        source = state["curve_source"]
        self.assertEqual(source["asof"], pd.Timestamp("2024-01-04"))
        self.assertEqual(list(source["history"]), [pd.Timestamp("2024-01-03")])
        self.assertEqual(float(CurveWorkflowChecks.preview(app)["Dirty price"].item()), 101.)
        ref = state["references"]["Reference rates"]
        self.assertEqual(ref["levels"].index[-1], pd.Timestamp("2024-01-03"))
        np.testing.assert_allclose(ref["levels"].iloc[-1], [300, 600])
        app.date_input(key="pca_asof").set_value(date(2024, 1, 5)).run()
        self.assertEqual(len(state["curve_source"]["history"]), 2)
        self.assertEqual(float(CurveWorkflowChecks.preview(app)["Dirty price"].iloc[0]), 103.)
        app.multiselect(key="pca_columns").set_value(["DGS2"]).run()
        self.assertNotIn("panel", state["references"]["Reference rates"])
        self.assertEqual(state["references"]["Reference rates"]["levels"].shape, (3, 1))

    def test_standalone_market_is_not_reinterpreted_as_a_curve(self):
        files = self.local_sources(
            b"Date,ID,Settlement,Maturity,Coupon %,Dirty,Market\n2024-01-19,A,2024-01-22,2032-01-31,3,101,US",
            b"Date,DGS2,DGS5\n2024-01-05,2,4\n2024-01-12,3,6\n2024-01-19,4,5")
        app = fresh()
        app.selectbox(key="pca_market").select("Other").run()
        app.multiselect(key="pca_files").set_value([files["pca"]]).run()
        self.assertEqual(app.session_state["panel"]["market"], "Other")
        app.multiselect(key="curve_files").set_value([files["curve"]]).run()
        self.assertNotIn("pca_market", [w.key for w in app.selectbox])
        self.assertFalse(app.session_state["references"])
        self.assertNotIn("panel", app.session_state)
        self.assertTrue(any("standalone market" in w.value for w in app.warning))
        app.multiselect(key="curve_files").set_value([]).run()
        self.assertEqual(app.session_state["panel"]["market"], "Other")
