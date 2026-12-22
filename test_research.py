import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

import data
import diagnostics as diag


TREASURY = "US_Treasury_2000-2025.csv"
REFERENCE_DATES = (date(2005, 1, 3), date(2025, 12, 31))
PAGE = "Diagnostics for Model Selection"


def dashboard():
    return AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=20).run()


def open_files(app, first, second=None):
    app.selectbox(key="file_x").select(first).run()
    if second:
        app.selectbox(key="file_y").select(second).run()


def select(app, label, value):
    box = next(box for box in app.selectbox if box.label.startswith(label))
    box.select(value).run()


def plotted(chart):
    return next(iter(chart.datasets.values()))


class DataChecks(unittest.TestCase):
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
            self.assertEqual(len(app.echarts_chart), 4)
            app.radio[0].set_value(PAGE).run()
            self.assertFalse(app.echarts_chart)
            self.assertIn("units", app.warning[0].value)
            app.radio[0].set_value("Data").run()
            select(app, "Unit X", "%")
            select(app, "Unit Y", "%")
            self.assertEqual(len(app.echarts_chart), 6)
            self.assertEqual(plotted(app.echarts_chart[4]).value.tolist(), [22, 19.1, 17.9])
            app.radio[0].set_value(PAGE).run()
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
            self.assertEqual(len(app.echarts_chart), 2)
            self.assertEqual(plotted(app.echarts_chart[0]).value.tolist(), [0, -1])
            self.assertFalse(any(box.label.startswith("Series") for box in app.selectbox))
            files["a.csv"] = b"bad"
            app.run()
            self.assertTrue(app.error)
            self.assertFalse(app.echarts_chart or app.exception)
            files["b.csv"] = b"date,y\n2024-01-01,0"
            app.run()
            self.assertIn("b.csv", app.selectbox(key="file_x").options)
            open_files(app, "b.csv")
            self.assertEqual(len(app.echarts_chart), 2)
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
            self.assertEqual([plotted(c).value.tolist() for c in app.echarts_chart],
                             [[6, 5, 9], [-1, 4], [2, 3], [1], [3, 6], [3]])
            app.date_input[0].set_value((date(2024, 1, 6), date(2024, 1, 7))).run()
            self.assertTrue(app.info)
            self.assertFalse(app.echarts_chart or app.exception)
            app.date_input[0].set_value(()).run()
            self.assertEqual([len(plotted(c)) for c in app.echarts_chart], [5, 4, 4, 3, 4, 3])


class DiagnosticChecks(unittest.TestCase):
    def test_edges_crossing_and_empty_buckets(self):
        table = diag.buckets(pd.Series([49, 50, 52, 49, 50, 53, 100]), 4)
        self.assertEqual(table.index.tolist(), [49.5, 50.5, 51.5, 52.5])
        self.assertEqual(table["count"].tolist(), [4, 0, 1, 1])
        np.testing.assert_allclose(table.drift, [1.75, np.nan, -3, 47])
        self.assertAlmostEqual(table.diffusion.iloc[0], np.std([1, 2, 1, 3], ddof=1))
        self.assertTrue(table.diffusion.iloc[1:].isna().all())
        self.assertEqual(diag.buckets(pd.Series([.1, .2, .3]), 1).diffusion.iloc[0], 0)
        for levels in ([1, 2], [1, 1, 2]):
            with self.assertRaises(ValueError):
                diag.buckets(pd.Series(levels))

    def test_summary_and_quarterly_dates(self):
        self.assertEqual(diag.summary(pd.Series([-1, 0, 1])),
                         "Average 0   Median 0   25% -0.5   75% 0.5   Min -1   Max 1   Std. dev. 1")
        self.assertTrue(diag.summary(pd.Series([0])).endswith("Std. dev. —"))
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
        app.radio[0].set_value(PAGE).run()
        self.assertIn("5,253 levels · 5,252 changes", app.text[0].value)
        self.assertFalse(any("FIGURE" in caption.value.upper() for caption in app.caption))
        for expected in ([127, 319, 571, 979, 692, 573, 709, 454, 451, 377],
                         [162, 461, 1163, 902, 760, 800, 491, 513]):
            app.number_input[0].set_value(len(expected)).run()
            counts = app.dataframe[0].value
            self.assertEqual(counts.Observations.tolist(), expected)
            for chart in app.echarts_chart:
                self.assertEqual(plotted(chart)["count"].tolist(), expected)
                np.testing.assert_array_equal(plotted(chart).level, counts.iloc[:, 0])
        app.radio[0].set_value("Data").run()
        self.assertEqual(app.date_input[0].value, REFERENCE_DATES)

    @unittest.skipUnless({TREASURY, "DGS10.csv", "T10Y2Y.csv"} <= set(data.local_files()), "Local CSVs unavailable")
    def test_treasury_workflow(self):
        app = dashboard()
        self.assertEqual(app.sidebar.radio[0].options, ["Data", PAGE])
        self.assertEqual(app.title[0].value, "Data")
        open_files(app, TREASURY)
        self.assertEqual(len(app.selectbox[-1].options), 8)
        select(app, "Series X", "DGS10")
        self.assertNotIn("DGS10", app.selectbox[-1].options)
        select(app, "Series Y", "DGS2")
        select(app, "Unit X", "%")
        select(app, "Unit Y", "%")
        self.assertEqual((len(app.echarts_chart), len(app.text)), (6, 6))
        for i in (0, 2, 4):
            level, change = map(plotted, app.echarts_chart[i:i+2])
            self.assertEqual(app.text[i].value, diag.summary(level.value))
            self.assertEqual(app.text[i+1].value, diag.summary(change.value))
            np.testing.assert_array_equal(level.iloc[1:, 0], change.iloc[:, 0])
            np.testing.assert_allclose(change.value, level.value.diff().iloc[1:])
            self.assertEqual(app.echarts_chart[i].spec["xAxis"], app.echarts_chart[i+1].spec["xAxis"])
        x = plotted(app.echarts_chart[0]).value
        self.assertEqual(diag.buckets(x, 3)["count"].tolist(), [2258, 3359, 884])
        spread = plotted(app.echarts_chart[4]).value
        self.assertEqual(spread.iloc[-1], 71)
        self.assertEqual(diag.buckets(spread)["count"].sum(), len(spread)-1)
        app.radio[0].set_value(PAGE).run()
        self.assertEqual(app.title[0].value, PAGE.upper())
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
        app.radio[0].set_value("Data").run()
        self.assertEqual([box.value for box in app.selectbox], [TREASURY, None, "DGS10", "%", "DGS2", "%"])
        open_files(app, "DGS10.csv", TREASURY)
        select(app, "Series Y", "DGS2")
        select(app, "Unit X", "%")
        x, y, full = [plotted(c).iloc[:, 0] for c in app.echarts_chart[::2]]
        np.testing.assert_array_equal(full, np.intersect1d(x, y))
        app.date_input[0].set_value(REFERENCE_DATES).run()
        self.assertEqual([len(plotted(c)) for c in app.echarts_chart[::2]], [5253, 5253, 5253])
        pair = plotted(app.echarts_chart[4])
        open_files(app, "T10Y2Y.csv")
        self.assertFalse(app.date_input[0].value)
        app.date_input[0].set_value(REFERENCE_DATES).run()
        self.assertEqual(len(app.echarts_chart), 2)
        supplied = plotted(app.echarts_chart[0])
        np.testing.assert_array_equal(pair.iloc[:, 0], supplied.iloc[:, 0])
        np.testing.assert_allclose(pair.value, supplied.value * 100)
        self.assertFalse(app.exception or app.error)
