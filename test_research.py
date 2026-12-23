import math
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

import data
import diagnostics as diag
import models


TREASURY = "US_Treasury_2000-2025.csv"
REFERENCE_DATES = (date(2005, 1, 3), date(2025, 12, 31))
FORECAST_COLUMNS = ["Expected level", "Expected change", "Std. dev.", "P(increase)", "P(decrease)"]
SHARPE_COLUMNS = ["Sharpe ratio", "Annualized Sharpe ratio"]


def dashboard():
    return AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=20).run()


def open_files(app, first, second=None):
    app.selectbox(key="file_x").select(first).run()
    if second:
        app.selectbox(key="file_y").select(second).run()


def select(app, label, value):
    box = next(box for box in app.selectbox if box.label.startswith(label))
    box.select(value).run()


def click(app, key):
    app.button(key=key).click().run()
    if app.exception:
        raise AssertionError(app.exception[0].value)


def histories(app):
    click(app, "individual")
    views = []
    for view in (("X", "Y", "spread") if app.tabs else ("X",)):
        if view == "Y":
            app.session_state["leg"] = "Y"
            app.run()
        elif view == "spread":
            click(app, "spread")
        level, change = map(plotted, app.echarts_chart)
        views.extend((level, change))
        summaries = [text.value for text in app.text]
        for frame in (level, change):
            if diag.summary(frame.value) not in summaries:
                raise AssertionError(f"Incorrect history summary for {view}")
        np.testing.assert_array_equal(level.iloc[1:, 0], change.iloc[:, 0])
        np.testing.assert_allclose(change.value, level.value.diff().iloc[1:], atol=1e-14)
        np.testing.assert_equal(app.echarts_chart[0].spec["xAxis"], app.echarts_chart[1].spec["xAxis"])
    return views


def plotted(chart):
    return next(iter(chart.datasets.values()))


class DataChecks(unittest.TestCase):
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
        spread = data.spread(x, y)
        self.assertEqual(spread.tolist(), [71, 72])
        self.assertEqual(diag.changes(spread).tolist(), [1])
        self.assertEqual((len(x), len(y)), (3, 2))
        y.attrs["unit"] = "USD"
        with self.assertRaises(ValueError):
            data.spread(x, y)
        x.attrs["unit"] = "USD"
        self.assertEqual(data.spread(x, y).attrs["unit"], "USD")
        y.attrs["frequency"] = "Monthly"
        with self.assertRaisesRegex(ValueError, "frequencies"):
            data.spread(x, y)

    def test_as_quoted_and_explicit_units(self):
        raw = b"date,a,b,c\n2024-01-02,4.18%,3.47,1\n2024-01-03,4.20%,3.48,2"
        file = data.parse_csv(raw, "rates.csv")
        x, _ = data.clean(file, 1)
        y, _ = data.clean(file, 2)
        z, _ = data.clean(file, 3)
        self.assertEqual(x.attrs["unit"], "%")
        self.assertEqual(x.iloc[0], 4.18)
        with self.assertRaisesRegex(ValueError, "units"):
            data.spread(y, z)
        y, _ = data.clean(file, 2, "%")
        self.assertEqual(data.spread(x, y).iloc[0], 71)

    def test_shared_dates_independent_numbers(self):
        raw = b"date;x;y\n01/02/2024;1.222;1,002\n02/02/2024;1.201;1,010\n03/02/2024;1.199;1,020"
        with patch.object(data, "local_files", return_value=["a.csv"]), patch.object(data, "read_local", return_value=raw):
            app = dashboard()
            open_files(app, "a.csv")
            select(app, "Series X", "x")
            select(app, "a.csv · Ambiguous dates", "Day first")
            select(app, "Series X · Ambiguous numbers", ".")
            select(app, "Series Y", "y")
            select(app, "Series Y · Ambiguous numbers", ",")
            click(app, "individual")
            self.assertEqual(len(app.tabs), 2)
            self.assertEqual(len(app.echarts_chart), 2)
            click(app, "diagnostics")
            self.assertFalse(app.echarts_chart)
            self.assertIn("units", app.warning[0].value)
            click(app, "sources")
            select(app, "Unit X", "%")
            select(app, "Unit Y", "%")
            click(app, "spread")
            self.assertEqual(plotted(app.echarts_chart[0]).value.tolist(), [22, 19.1, 17.9])
            click(app, "diagnostics")
            self.assertEqual([len(plotted(c)) for c in app.echarts_chart], [2, 0])
            self.assertEqual(plotted(app.echarts_chart[0])["count"].tolist(), [1, 1])
            self.assertEqual(app.dataframe[0].value.Observations.tolist(), [1] + [0] * 8 + [1])

    def test_file_first_refresh_and_failed_read(self):
        files = {"a.csv": b"date,note,x,empty\n2024-01-01,a,0,.\n2024-01-02,b,-1,", "bad.csv": b"bad"}
        with (patch.object(data, "local_files", lambda: sorted(files)),
              patch.object(data, "read_local", side_effect=files.get) as read):
            app = dashboard()
            read.assert_not_called()
            open_files(app, "a.csv")
            read.assert_called_once_with("a.csv")
            self.assertFalse(any(box.label.startswith("Series") for box in app.selectbox))
            self.assertFalse(app.button(key="spread").disabled)
            self.assertEqual(histories(app)[0].value.tolist(), [0, -1])
            files["a.csv"] = b"bad"
            app.run()
            self.assertTrue(app.error)
            self.assertFalse(app.echarts_chart or app.exception)
            click(app, "sources")
            files["b.csv"] = b"date,y\n2024-01-01,0"
            app.run()
            self.assertIn("b.csv", app.selectbox(key="file_x").options)
            open_files(app, "b.csv")
            self.assertEqual([len(c) for c in histories(app)], [1, 0])
            del files["b.csv"]
            app.run()
            self.assertFalse(app.echarts_chart or app.exception)

    def test_date_range_and_reset(self):
        raw = b"date,x,y\n2024-01-02,4,3\n2024-01-03,6,\n2024-01-04,5,2\n2024-01-05,9,3\n2024-01-08,1,1"
        with patch.object(data, "local_files", return_value=["a.csv"]), patch.object(data, "read_local", return_value=raw):
            app = dashboard()
            open_files(app, "a.csv")
            select(app, "Series X", "x")
            select(app, "Series Y", "y")
            select(app, "Unit X", "bp")
            select(app, "Unit Y", "bp")
            period = (date(2024, 1, 3), date(2024, 1, 5))
            app.date_input[0].set_value(period[:1]).run()
            self.assertFalse(app.echarts_chart or app.exception)
            app.date_input[0].set_value(period).run()
            self.assertEqual([c.value.tolist() for c in histories(app)],
                             [[6, 5, 9], [-1, 4], [2, 3], [1], [3, 6], [3]])
            self.assertIn("1.0000", app.text[0].value)
            click(app, "sources")
            app.date_input[0].set_value((date(2024, 1, 6), date(2024, 1, 7))).run()
            self.assertTrue(app.info)
            self.assertFalse(app.echarts_chart or app.exception)
            app.date_input[0].set_value((period[1], period[1])).run()
            click(app, "spread")
            self.assertTrue(app.text[0].value.endswith("—"))
            for table in app.dataframe:
                self.assertTrue(table.value["Decision at 5%"].isna().all())
            self.assertEqual([c.value for c in app.main.caption[-2:]],
                             ["Insufficient information to determine stationarity."] * 2)
            self.assertEqual(app.main.text[-1].value, "Inconclusive")
            click(app, "sources")
            app.date_input[0].set_value(()).run()
            self.assertEqual([len(c) for c in histories(app)], [5, 4, 4, 3, 4, 3])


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
        stat, lags, p, bound, reject = kpss
        np.testing.assert_allclose([stat, p], [.425, .06637931])
        self.assertEqual((lags, bound, reject), (0, "", False))

    def test_joint_stationarity_and_integration_order(self):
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
        for differences in (True, False, None):
            self.assertEqual(diag.integration_order(True, differences), "Consistent with I(0)")
            self.assertEqual(diag.integration_order(None, differences), "Inconclusive")
            expected = "Consistent with I(1)" if differences else "Inconclusive"
            self.assertEqual(diag.integration_order(False, differences), expected)

    def test_whiskers_only_where_supported(self):
        levels = pd.Series([49, 50, 52, 49, 50, 53, 100], name="x")
        levels.attrs.update(unit="bp", frequency="")
        table = diag.buckets(levels, 4)
        (mean, caption), (sd, note) = diag.estimates(levels, table, False)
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
        app = dashboard()
        open_files(app, "T10Y2Y.csv")
        app.date_input[0].set_value(REFERENCE_DATES).run()
        click(app, "diagnostics")
        self.assertIn("5,253 observations", app.sidebar.caption[0].value)
        self.assertFalse(any("FIGURE" in caption.value.upper() for caption in app.caption))
        for expected in ([127, 319, 571, 979, 692, 573, 709, 454, 451, 377],
                         [162, 461, 1163, 902, 760, 800, 491, 513]):
            app.number_input[0].set_value(len(expected)).run()
            counts = app.dataframe[0].value
            self.assertEqual(counts.Observations.tolist(), expected)
            for chart in app.echarts_chart:
                self.assertEqual(plotted(chart)["count"].tolist(), expected)
                np.testing.assert_array_equal(plotted(chart).level, counts.Midpoint)
        click(app, "sources")
        self.assertEqual(app.date_input[0].value, REFERENCE_DATES)

    @unittest.skipUnless("T10Y2Y.csv" in data.local_files(), "Local CSV unavailable")
    def test_change_and_coefficient_views(self):
        app = dashboard()
        open_files(app, "T10Y2Y.csv")
        select(app, "Unit X", "%")
        app.date_input[0].set_value((date(2024, 1, 1), date(2024, 12, 31))).run()
        starts = histories(app)[0].value.iloc[:-1]
        self.assertFalse(app.dataframe)
        click(app, "spread")
        self.assertFalse(any("Pearson" in text.value for text in app.text))
        self.assertEqual([h.value for h in app.main.subheader[1:]], [
            "Stationarity tests · Levels", "Stationarity tests · First differences", "Order of integration"])
        tests, differences = [t.value for t in app.dataframe]
        self.assertEqual(tests.Test.tolist(), ["ADF", "KPSS"])
        np.testing.assert_allclose(tests.Statistic, [-.198316703, 1.896235973])
        self.assertEqual(tests.Lags.tolist(), [2, 10])
        self.assertEqual(tests["p-value"].tolist(), ["0.93872", "p < 0.01"])
        self.assertEqual(tests["Decision at 5%"].tolist(), ["Do not reject H0", "Reject H0"])
        np.testing.assert_allclose(differences.Statistic, [-12.75521255, .158936022])
        self.assertEqual(differences.Lags.tolist(), [1, 5])
        self.assertEqual(app.main.text[-1].value, "Consistent with I(1)")
        click(app, "estimation")
        click(app, "estimate")
        fit = app.session_state["fit"]
        table = app.dataframe[0].value
        self.assertEqual(table.Unit["mu"], "%")
        self.assertEqual(table.Unit["sigma"], "percentage points per √year")
        axis = app.echarts_chart[0].spec["xAxis"]
        for i, chart in enumerate(app.echarts_chart):
            x, y = np.array(chart.spec["series"][1]["data"]).T
            np.testing.assert_allclose(x, [starts.min(), starts.max()])
            expected = (1 - fit["b"]) * (fit["mu"] - x) if i == 0 else np.sqrt(fit["v"])
            np.testing.assert_allclose(y, expected)
        app.segmented_control[0].set_value("Drift and diffusion").run()
        pd.testing.assert_frame_equal(app.dataframe[0].value, table)
        for chart in app.echarts_chart:
            self.assertEqual(chart.spec["xAxis"], axis)
            self.assertEqual(len(chart.spec["series"]), 1)
            self.assertEqual(chart.spec["series"][0]["type"], "line")
        drift, diffusion = map(plotted, app.echarts_chart)
        self.assertGreater(fit["mu"], starts.max())
        np.testing.assert_allclose(drift.drift, table.Estimate["k"] * (fit["mu"] - drift.level))
        np.testing.assert_allclose(drift.level + drift.drift / table.Estimate["k"], fit["mu"])
        np.testing.assert_allclose(diffusion.diffusion, table.Estimate["sigma"])
        self.assertIn("markLine", app.echarts_chart[0].spec["series"][0])
        y_axis = app.echarts_chart[1].spec["yAxis"]
        self.assertLess(y_axis["min"], table.Estimate["sigma"])
        self.assertGreater(y_axis["max"], table.Estimate["sigma"])

        click(app, "distributions")
        self.assertIn("2024-12-31", app.text[0].value)
        self.assertIn("percentage points", app.dataframe[0].proto.columns)
        self.assertEqual(app.echarts_chart[0].spec["series"][-1]["markLine"]["data"], [{"xAxis": .33}])
        rows = app.dataframe[0].value
        n = np.array([5, 10, 21, 42, 63, 126, 189, 252])
        np.testing.assert_allclose(rows["Expected change"], (fit["mu"] - .33) * (1 - fit["b"]**n))
        np.testing.assert_allclose(rows.set_index("Horizon").loc["1M", FORECAST_COLUMNS],
                                   [.33206864307, .00206864307, .15949831928, .50517401093, .49482598907])

    @unittest.skipUnless({TREASURY, "DGS10.csv", "T10Y2Y.csv"} <= set(data.local_files()), "Local CSVs unavailable")
    def test_treasury_workflow(self):
        app = dashboard()
        self.assertEqual(len(app.sidebar.button), 8)
        self.assertEqual(app.title[0].value, "Sources & Dates")
        open_files(app, TREASURY)
        self.assertEqual(len(app.selectbox[-1].options), 8)
        select(app, "Series X", "DGS10")
        self.assertNotIn("DGS10", next(b.options for b in app.selectbox if b.label.startswith("Series Y")))
        select(app, "Series Y", "DGS2")
        select(app, "Unit X", "%")
        select(app, "Unit Y", "%")
        x, y, spread = [c.value for c in histories(app)[::2]]
        self.assertIn(f"{x.corr(y):.4f}", app.text[0].value)
        click(app, "individual")
        self.assertEqual(app.session_state["leg"], "Y")
        self.assertEqual(diag.buckets(x, 3)["count"].tolist(), [2258, 3359, 884])
        self.assertEqual(spread.iloc[-1], 71)
        self.assertEqual(diag.buckets(spread)["count"].sum(), len(spread)-1)
        click(app, "estimation")
        click(app, "estimate")
        observed = app.dataframe[0].value
        np.testing.assert_allclose(observed.Estimate, [115.29012802, .0008625848455 * 252,
                                   3.915011845 * np.sqrt(252), 803.56985656, 803.56985656 / 252])
        self.assertEqual(observed.Unit["mu"], "bp")
        self.assertEqual(observed.Unit["half_life"], "trading days")
        click(app, "diagnostics")
        self.assertEqual(app.title[0].value, "Diagnostics for Model Selection")
        self.assertEqual(app.number_input[0].value, 10)
        drift, diffusion = app.echarts_chart
        self.assertEqual(drift.spec["xAxis"], diffusion.spec["xAxis"])
        self.assertEqual(drift.spec["xAxis"]["name"], "Level of spread (bp)")
        self.assertEqual(drift.spec["yAxis"]["name"], "Average daily change in spread (bp)")
        self.assertEqual(diffusion.spec["yAxis"]["name"], "Standard deviation of daily change in spread (bp)")
        self.assertEqual(diffusion.spec["yAxis"]["min"], 0)
        for n in (10, 8):
            app.number_input[0].set_value(n).run()
            self.assertEqual([len(plotted(c)) for c in app.echarts_chart], [n, n])
        click(app, "sources")
        self.assertEqual([box.value for box in app.selectbox], [TREASURY, None, "DGS10", "%", "DGS2", "%"])
        self.assertIn("Daily · 252 observations per year", [c.value for c in app.sidebar.caption])
        open_files(app, "DGS10.csv", TREASURY)
        select(app, "Series Y", "DGS2")
        select(app, "Unit X", "%")
        x, y, full = [c.iloc[:, 0] for c in histories(app)[::2]]
        np.testing.assert_array_equal(full, np.intersect1d(x, y))
        click(app, "sources")
        app.date_input[0].set_value(REFERENCE_DATES).run()
        views = histories(app)[::2]
        self.assertEqual([len(c) for c in views], [5253, 5253, 5253])
        pair = views[-1]
        tests, differences = [t.value for t in app.dataframe]
        np.testing.assert_allclose(tests.Statistic, [-1.54138482, 4.00828697])
        self.assertEqual(tests.Lags.tolist(), [26, 43])
        np.testing.assert_allclose(differences.Statistic, [-13.43173623, .106882337])
        self.assertEqual(differences.Lags.tolist(), [25, 22])
        self.assertEqual(app.main.text[-1].value, "Consistent with I(1)")
        click(app, "estimation")
        click(app, "estimate")
        click(app, "distributions")
        self.assertIn("2025-12-31", app.text[0].value)
        self.assertIn("Future level (bp)", app.echarts_chart[0].spec["xAxis"]["name"])
        self.assertEqual(app.echarts_chart[0].spec["series"][-1]["markLine"]["data"], [{"xAxis": 71}])
        np.testing.assert_allclose(app.dataframe[0].value.set_index("Horizon").loc["1M", FORECAST_COLUMNS],
                                   [71.306910599, .306910599, 17.988088457, .506806375, .493193625])
        click(app, "sources")
        open_files(app, "T10Y2Y.csv")
        select(app, "Unit X", "%")
        self.assertFalse(app.date_input[0].value)
        app.date_input[0].set_value(REFERENCE_DATES).run()
        supplied = histories(app)[0]
        self.assertEqual((supplied.value.iloc[-1], pair.value.iloc[-1]), (.71, 71))
        np.testing.assert_array_equal(pair.iloc[:, 0], supplied.iloc[:, 0])
        np.testing.assert_allclose(pair.value, supplied.value * 100)
        self.assertFalse(app.exception or app.error)


class ModelChecks(unittest.TestCase):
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
            if periods == 1:
                self.assertNotIn("half_life_years", annual)
            else:
                self.assertAlmostEqual(annual["half_life_years"], np.log(2) / annual["k"])

    def test_conditional_distributions(self):
        levels = np.array([1., 2., 4., 3., 2., 1.])
        fit, x = models.fit_ou(levels), levels[-1]
        steps = [1, fit["half_life"], 100 * fit["half_life"]]
        result, variance = models.conditional_distributions(fit, x, steps, periods=252)
        np.testing.assert_allclose([result["change"][0], result["sd"][0]], models.moments(fit, x))
        self.assertAlmostEqual(variance, fit["sigma"]**2 / (2 * fit["k"]))
        np.testing.assert_allclose(result["mean"][1:], [(x + fit["mu"]) / 2, fit["mu"]])
        np.testing.assert_allclose(result["sd"][1:]**2, [.75 * variance, variance])

        bp, bp_variance = models.conditional_distributions(models.fit_ou(100 * levels), 100 * x, steps, periods=252)
        self.assertAlmostEqual(bp_variance, 10000 * variance)
        for key in result:
            scale = 100 if key in ("mean", "change", "sd") else 1
            np.testing.assert_allclose(bp[key], scale * result[key])

    def test_direction_and_small_tails(self):
        fit = dict(mu=0, k=np.log(2), v=1)
        for x in (-20, 0, 20):
            result, _ = models.conditional_distributions(fit, x, 1, periods=52)
            self.assertAlmostEqual(result["sharpe"][0], abs(x) / 2)
            self.assertAlmostEqual(result["annualized_sharpe"][0], abs(x) / 2 * np.sqrt(52))
            up, down = result["increase"][0], result["decrease"][0]
            self.assertAlmostEqual(up + down, 1)
            self.assertEqual(np.sign(result["change"][0]), -np.sign(x))
            self.assertEqual(np.sign(up - .5), -np.sign(x))
            if x:
                np.testing.assert_allclose(min(up, down), 7.61985302416047e-24)  # Ten standard deviations.
            else:
                self.assertEqual((up, down), (.5, .5))

    def test_book_convergence_sharpe(self):
        # Huggins and Schaller, PDF pp. 104–107. Convert annual parameters to daily observation steps.
        year = data.FREQUENCIES["Daily"]
        k = 16.5 / year
        fit = dict(mu=1.046, k=k, v=28.25**2 * -np.expm1(-2 * k) / (2 * 16.5))
        result, _ = models.conditional_distributions(fit, 12.35, [5, 21, 63, year], periods=year)
        raw, annual = result["sharpe"], result["annualized_sharpe"]
        np.testing.assert_allclose(raw, -result["change"] / result["sd"])
        # The book rounds the parameters and uses a different week length.
        np.testing.assert_allclose(raw[:3], [.91, 1.78, 2.26], rtol=.02)
        np.testing.assert_allclose(annual[:3], [6.56, 6.12, 4.50], rtol=.02)
        self.assertTrue(np.all(np.diff(raw) > 0))
        self.assertTrue(np.all(np.diff(annual) < 0))
        self.assertEqual(raw[-1], annual[-1])

    def test_fractional_steps_and_slow_reversion(self):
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
        year, mu, x, paths = 365, 1.046, 12.35, 20_000
        k, sigma = 16.5 / year, 28.25 / np.sqrt(year)
        fit = dict(mu=mu, k=k, v=sigma**2 * -np.expm1(-2*k) / (2*k))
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

    def test_censored_passage_statistics(self):
        reports = [.5, 1, 2, 3, 4]
        r = models.passage_statistics([1, 1, 2, np.inf, np.inf], 3, reports)
        np.testing.assert_allclose(r["probabilities"], [0, .4, .6, .6, np.nan])
        np.testing.assert_array_equal(r["quantiles"], [1, 2, np.inf])
        self.assertEqual(r["mean"], 2)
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
        at_limit = models.passage_statistics(np.r_[1, 2, np.full(48, 3), np.inf], 3, reports)
        self.assertIsNotNone(at_limit["density"])
        self.assertIsNone(at_limit["mode"])

    def test_passage_density_and_empirical_cdf(self):
        times = np.r_[np.linspace(.1, 4, 80), np.full(20, np.inf)]
        r = models.passage_statistics(times, 5, [1, 3, 5])
        x, y = r["density"]
        self.assertTrue(np.all((x >= 0) & (x <= 5) & (y >= 0)))
        self.assertAlmostEqual(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2), .8)
        chart = diag.passage_chart({"Target": r}, 5, "months")
        self.assertEqual([s["type"] for s in chart["series"]], ["bar", "line"])
        bars = chart["dataset"][0]["source"]
        self.assertAlmostEqual(bars.density.sum() * 5 / len(bars), .8)
        cdf = diag.passage_chart({"Target": r}, 5, "months", cumulative=True)
        self.assertEqual(cdf["series"][0]["step"], "end")
        points = cdf["dataset"][0]["source"]
        self.assertTrue(points.probability.is_monotonic_increasing)
        self.assertTrue(points.probability.between(0, 100).all())
        self.assertEqual(points.probability.iloc[-1], 100 * r["fraction"])
        self.assertEqual(r["probabilities"][-1], r["fraction"])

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
        result = models.precision(levels, fit, 20)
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


class WorkflowChecks(unittest.TestCase):
    def setUp(self):
        self.raw = b"date,x\n2024-01-02,1\n2024-01-03,2\n2024-01-05,4\n2024-01-06,3\n2024-01-09,2\n2024-01-10,1"
        self.enterContext(patch.object(data, "local_files", return_value=["a.csv"]))
        self.enterContext(patch.object(data, "read_local", side_effect=lambda name: self.raw))
        self.app = dashboard()
        open_files(self.app, "a.csv")

    def test_single_series_spread(self):
        app = self.app
        with patch.object(diag, "stationarity", wraps=diag.stationarity) as tests:
            level, change = histories(app)
            tests.assert_not_called()
            with patch.object(diag, "changes", wraps=diag.changes) as changes:
                click(app, "spread")
                changes.assert_called_once()
        for chart, call, expected in zip(app.echarts_chart, tests.call_args_list, (level, change), strict=True):
            pd.testing.assert_frame_equal(plotted(chart), expected)
            np.testing.assert_array_equal(call.args[0], expected.value)
        self.assertFalse(any("Pearson" in text.value for text in app.text))
        self.assertEqual(app.dataframe[0].value["p-value"].tolist(), ["0.41468", "p > 0.10"])
        self.assertEqual(app.main.text[-1].value, "Inconclusive")
        self.assertNotIn("fit", app.session_state)

    def test_frequency_follows_the_retained_dates(self):
        app = self.app
        self.assertIsNone(app.selectbox(key="frequency").value)
        click(app, "estimation")
        self.assertTrue(app.button(key="estimate").disabled)
        self.assertEqual(len(app.echarts_chart), 2)
        click(app, "sources")
        select(app, "Data frequency", "Weekly")
        click(app, "individual")
        click(app, "sources")
        self.assertEqual(app.selectbox(key="frequency").value, "Weekly")
        app.date_input[0].set_value((date(2024, 1, 2), date(2024, 1, 9))).run()
        self.assertIsNone(app.selectbox(key="frequency").value)
        self.raw = b"date,x\n2024-01-31,1\n2024-02-29,2\n2024-03-31,4\n2024-04-30,3\n2024-05-31,2\n2024-06-30,1"
        app.run()
        self.assertNotIn("frequency", [b.key for b in app.selectbox])
        self.assertIn("Monthly · 12 observations per year", [c.value for c in app.sidebar.caption])
        click(app, "estimation")
        click(app, "estimate")
        self.assertEqual(app.dataframe[0].value.Unit["half_life"], "months")

    def test_sharpe_annualization_by_frequency(self):
        app = self.app
        for frequency in data.FREQUENCIES:
            with self.subTest(frequency=frequency):
                select(app, "Data frequency", frequency)
                click(app, "estimation")
                click(app, "estimate")
                click(app, "distributions")
                table = app.dataframe[0].value
                weeks = [252/5, 252/10] if frequency == "Daily" else [52, 26]
                factors = np.sqrt([*weeks, 12, 6, 4, 2, 4/3, 1])
                raw = table["Expected change"] / table["Std. dev."]
                np.testing.assert_allclose(table["Sharpe ratio"], raw)
                np.testing.assert_allclose(table["Annualized Sharpe ratio"], raw * factors)
                click(app, "sources")

    def test_distributions_and_sample_change(self):
        app = self.app
        click(app, "distributions")
        self.assertEqual([msg.value for msg in app.info], ["Estimate OU on page 05 first."])
        click(app, "sources")
        select(app, "Data frequency", "Monthly")
        click(app, "estimation")
        click(app, "estimate")
        fit = app.session_state["fit"]
        with patch.object(models, "fit_ou") as refit, patch.object(models, "precision") as simulate:
            click(app, "distributions")
            refit.assert_not_called()
            simulate.assert_not_called()
        self.assertNotIn("simulation", app.session_state)
        self.assertTrue(any("between observations" in c.value for c in app.caption))
        table, = app.dataframe
        rows = table.value
        self.assertEqual(rows.columns.tolist(), ["Horizon", *FORECAST_COLUMNS, *SHARPE_COLUMNS])
        self.assertEqual(app.main.text[-1].value, "Long spread — expected convergence toward the mean.")
        labels = ["1W", "2W", "1M", "2M", "3M", "6M", "9M", "1Y"]
        self.assertEqual(rows.Horizon.tolist(), labels)
        n = np.array([12/52, 24/52, 1, 2, 3, 6, 9, 12])
        np.testing.assert_allclose(rows["Expected level"], fit["mu"] + (1 - fit["mu"]) * fit["b"]**n)
        month = rows.set_index("Horizon").loc["1M", ["Expected change", "Std. dev."]]
        np.testing.assert_allclose(month, models.moments(fit, 1))

        chart, = app.echarts_chart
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

        # Reflect the fitted mean around the current level of 1, then place it at equilibrium.
        app.session_state["fit"] = dict(fit, mu=2 - fit["mu"])
        app.run()
        self.assertEqual(app.main.text[-1].value, "Short spread — expected convergence toward the mean.")
        short = app.dataframe[0].value
        np.testing.assert_allclose(short[SHARPE_COLUMNS], rows[SHARPE_COLUMNS])
        np.testing.assert_allclose(short["Expected change"], -rows["Expected change"])
        np.testing.assert_allclose(short["P(decrease)"], rows["P(increase)"])
        app.session_state["fit"] = dict(fit, mu=1)
        app.run()
        self.assertEqual(app.main.text[-1].value, "Current level equals the estimated long-run mean.")
        np.testing.assert_array_equal(app.dataframe[0].value[SHARPE_COLUMNS].to_numpy(), 0)

        click(app, "sources")
        app.date_input[0].set_value((date(2024, 1, 2), date(2024, 1, 9))).run()
        click(app, "distributions")
        self.assertTrue(app.info)
        self.assertFalse(app.echarts_chart or app.dataframe)

    def test_passage_workflow(self):
        app = self.app
        click(app, "passage")
        self.assertEqual(app.info[0].value, "Estimate OU on page 05 first.")
        click(app, "sources")
        select(app, "Data frequency", "Monthly")
        click(app, "estimation")
        click(app, "estimate")
        fit = app.session_state["fit"]
        with (patch.object(models, "first_passage_times", wraps=models.first_passage_times) as simulate,
              patch.object(models, "fit_ou") as refit):
            click(app, "passage")
            self.assertEqual(app.sidebar.button[-1].label, "08 First Passage Times")
            self.assertEqual([box.value for box in app.number_input], [(1 + fit["mu"]) / 2, None, 10000, 1.])
            app.number_input(key="passage_count").set_value(300).run()
            simulate.assert_not_called()
            click(app, "run_passage")
            self.assertEqual(app.segmented_control[0].value, "Density")
            self.assertEqual(len(app.echarts_chart), 1)
            summary, probabilities = [table.value for table in app.dataframe]
            self.assertEqual(summary.Level.tolist(), ["Target", "Long-run mean"])
            self.assertEqual(probabilities.columns.tolist(), ["Horizon", "Target", "Long-run mean"])
            self.assertEqual(len(probabilities), 8)
            app.segmented_control[0].set_value("Cumulative probability").run()
            self.assertEqual(app.echarts_chart[0].spec["yAxis"]["max"], 100)
            click(app, "distributions")
            forecasts = app.dataframe[0].value
            click(app, "precision")
            app.number_input[0].set_value(20).run()
            click(app, "run")
            precision = app.session_state["simulation"]
            click(app, "passage")
            simulate.assert_called_once()
            pd.testing.assert_frame_equal(app.dataframe[1].value, probabilities)
            for key, value in [("passage_target", fit["mu"]), ("passage_stop", -1e6),
                               ("passage_count", 200), ("passage_years", .5)]:
                app.number_input(key=key).set_value(value).run()
                self.assertFalse(app.echarts_chart or app.dataframe)
                click(app, "run_passage")
            self.assertEqual(len(app.echarts_chart[0].spec["series"]), 2)
            summary, probabilities = [table.value for table in app.dataframe]
            self.assertIn("restricted", summary.Mean.iloc[-1])
            self.assertEqual(summary.Median.iloc[-1], "> 6 months")
            self.assertTrue(probabilities["Stop loss"].iloc[:6].eq(0).all())
            self.assertTrue(probabilities["Stop loss"].iloc[6:].isna().all())
            app.number_input(key="passage_years").set_value(2.).run()
            click(app, "run_passage")
            self.assertEqual(app.dataframe[1].value.Horizon.iloc[-1], "2Y")
            self.assertIs(app.session_state["simulation"], precision)
            click(app, "distributions")
            pd.testing.assert_frame_equal(app.dataframe[0].value, forecasts)
            refit.assert_not_called()
        click(app, "estimation")
        click(app, "estimate")
        click(app, "passage")
        self.assertFalse(app.dataframe or app.echarts_chart)
        self.assertIsNone(app.number_input(key="passage_stop").value)
        click(app, "run_passage")
        click(app, "sources")
        select(app, "Data frequency", "Weekly")
        self.assertNotIn("passage_result", app.session_state)

    def test_fit_precision_and_navigation(self):
        app = self.app
        select(app, "Data frequency", "Daily")
        with (patch.object(models, "fit_ou", wraps=models.fit_ou) as ou,
              patch.object(models, "precision", wraps=models.precision) as simulate):
            click(app, "precision")
            self.assertTrue(app.info)
            click(app, "diagnostics")
            empirical = list(map(plotted, app.echarts_chart))
            whiskers = [chart.spec["series"][-1] for chart in app.echarts_chart]
            click(app, "estimation")
            ou.assert_not_called()
            self.assertFalse(app.dataframe)
            self.assertTrue(app.latex)
            for chart, points in zip(app.echarts_chart, empirical):
                pd.testing.assert_frame_equal(plotted(chart), points)
            click(app, "estimate")
            self.assertEqual(app.segmented_control[0].value, "Observed and fitted changes")
            for chart, bars in zip(app.echarts_chart, whiskers):
                self.assertEqual(bars["type"], "lines")
                self.assertEqual(chart.spec["series"][-1], bars)
            self.assertEqual(app.dataframe[0].value.Unit["half_life"], "observations")
            self.assertTrue(any("252" in c.value and "weekend" in c.value.lower() for c in app.sidebar.caption))
            observed = app.dataframe[0].value.Estimate
            click(app, "precision")
            self.assertEqual(app.number_input[0].value, 10_000)
            app.number_input[0].set_value(20).run()
            simulate.assert_not_called()
            click(app, "run")
            self.assertIn("11 valid refits · 20 attempted", app.text[0].value)
            self.assertIn("biased", app.warning[0].value)
            raw = app.session_state["simulation"]["refits"]
            for i, key in enumerate(observed.index):
                draws = raw[:, min(i, 3)] * [1, 252, np.sqrt(252), 1, 1/252][i]
                app.selectbox[0].select(key).run()
                row = app.dataframe[0].value.loc[key]
                expected = [draws.std(ddof=1), *np.quantile(draws, [.025, .975])]
                np.testing.assert_allclose(row.iloc[-3:].astype(float), expected)
                chart = app.echarts_chart[0]
                self.assertEqual(plotted(chart)["count"].sum(), 11)
                self.assertEqual(chart.spec["series"][0]["markLine"]["data"][0]["xAxis"], observed[key])
            click(app, "distributions")
            self.assertIs(app.session_state["simulation"]["refits"], raw)
            click(app, "estimation")
            app.segmented_control[0].set_value("Drift and diffusion").run()
            click(app, "diagnostics")
            app.number_input[0].set_value(3).run()
            click(app, "estimation")
            self.assertEqual(app.segmented_control[0].value, "Drift and diffusion")
            pd.testing.assert_series_equal(observed, app.dataframe[0].value.Estimate)
            click(app, "precision")
            self.assertTrue(app.echarts_chart)
            app.number_input[0].set_value(2).run()
            self.assertFalse(app.dataframe or app.echarts_chart)
            ou.assert_called_once()
            simulate.assert_called_once()
            click(app, "run")
            self.assertTrue(app.info)
            self.assertFalse(app.dataframe or app.echarts_chart)
            click(app, "sources")
            select(app, "Data frequency", "Weekly")
            self.assertNotIn("simulation", app.session_state)
            self.assertNotIn("fit", app.session_state)
            click(app, "distributions")
            self.assertFalse(app.echarts_chart or app.dataframe)
            click(app, "estimation")
            click(app, "estimate")
            weekly = app.dataframe[0].value.Estimate
            np.testing.assert_allclose(weekly, observed * [1, 52/252, np.sqrt(52/252), 1, 252/52])

    def test_nonparametric_segments_follow_buckets(self):
        app = self.app
        click(app, "diagnostics")
        self.assertEqual(len(app.dataframe[0].value), 10)
        app.expander[0].checkbox[0].check().run()
        app.number_input[0].set_value(6).run()
        table = app.dataframe[0].value
        self.assertEqual(len(table), 6)
        for chart, field in zip(app.echarts_chart, ("Mean change", "Std. dev.")):
            rows = table.dropna(subset=[field])
            expected = [[[r["Lower bound"], r[field]], [r["Upper bound"], r[field]]] for _, r in rows.iterrows()]
            self.assertEqual([s["coords"] for s in chart.spec["series"][1]["data"]], expected)
        self.assertNotIn("fit", app.session_state)

    def test_inputs_and_failed_estimates_clear_results(self):
        app = self.app
        select(app, "Data frequency", "Daily")
        click(app, "estimation")
        click(app, "estimate")
        click(app, "precision")
        app.number_input[0].set_value(20).run()
        click(app, "run")
        click(app, "estimation")
        with patch.object(models, "fit_ou", side_effect=ValueError("Invalid slope.")):
            click(app, "estimate")
        self.assertIn("slope", app.warning[0].value)
        self.assertFalse(app.dataframe)
        self.assertEqual(len(app.echarts_chart), 2)
        self.assertNotIn("fit", app.session_state)
        self.assertNotIn("simulation", app.session_state)
        click(app, "distributions")
        self.assertEqual(app.info[0].value, "Estimate OU on page 05 first.")
        self.assertFalse(app.echarts_chart or app.dataframe)
        click(app, "estimation")
        click(app, "estimate")
        click(app, "sources")
        select(app, "Unit X", "%")
        self.assertNotIn("fit", app.session_state)
        self.assertIsNone(app.selectbox(key="frequency").value)
        select(app, "Data frequency", "Weekly")
        click(app, "estimation")
        click(app, "estimate")
        self.assertTrue(app.dataframe)
        self.raw = self.raw.replace(b"05,4", b"05,5")
        app.run()
        self.assertFalse(app.dataframe)
        self.assertNotIn("fit", app.session_state)
