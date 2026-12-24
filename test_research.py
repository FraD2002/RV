import math
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import t
from statsmodels.datasets import macrodata, sunspots
from streamlit.testing.v1 import AppTest

import breaks
import data
import diagnostics as diag
import models


TREASURY = "US_Treasury_2000-2025.csv"
REFERENCE_DATES = (date(2005, 1, 3), date(2025, 12, 31))
FORECAST_COLUMNS = ["Expected level", "Expected change", "Std. dev.", "P(increase)", "P(decrease)"]
SHARPE_COLUMNS = ["Sharpe ratio", "Annualized Sharpe ratio"]
SIX_QUOTES = b"date,x\n2024-01-02,1\n2024-01-03,2\n2024-01-05,4\n2024-01-06,3\n2024-01-09,2\n2024-01-10,1"
STATIONARY = ((-4, 0, .01, "", True), (.1, 0, .10, ">", False))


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


def custom_dates(app, dates):
    click(app, "spread")
    select(app, "Analysis period", "Custom dates")
    app.date_input[0].set_value(dates).run()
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
            select(app, "Analysis period", "Full history")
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


def observed(chart):
    frame = plotted(chart)
    return pd.Series(frame.value.to_numpy(), index=pd.to_datetime(frame.iloc[:, 0], unit="ms"))


class DataChecks(unittest.TestCase):
    def test_single_series_spread(self):
        with (patch.object(data, "local_files", return_value=["a.csv"]),
              patch.object(data, "read_local", return_value=SIX_QUOTES),
              patch.object(diag, "stationarity", wraps=diag.stationarity) as tests):
            app = dashboard()
            open_files(app, "a.csv")
            level, change = histories(app)
            self.assertFalse(app.dataframe)
            click(app, "spread")
            for chart, call, expected in zip(app.echarts_chart, tests.call_args_list, (level, change), strict=True):
                pd.testing.assert_frame_equal(plotted(chart), expected)
                np.testing.assert_array_equal(call.args[0], expected.value)
            self.assertEqual(app.selectbox(key="analysis_period").options, ["Full history", "Custom dates"])
            self.assertEqual(app.selectbox(key="analysis_period").value, "Full history")
            self.assertNotIn("markLine", app.echarts_chart[0].spec["series"][0])
            self.assertIn("Level break analysis unavailable · fewer than 150 observations in the full history",
                          [c.value for c in app.main.caption])
            self.assertFalse(any("Pearson" in text.value for text in app.text))
            self.assertEqual(app.dataframe[0].value["p-value"].tolist(), ["0.41468", "p > 0.10"])
            self.assertEqual(app.main.text[-1].value, "Inconclusive")
            self.assertTrue(all(b.disabled for b in app.sidebar.button[3:]))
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
            click(app, "spread")
            self.assertFalse(app.echarts_chart)
            self.assertIn("units", app.warning[0].value)
            click(app, "sources")
            select(app, "Unit X", "%")
            select(app, "Unit Y", "%")
            click(app, "spread")
            self.assertEqual(plotted(app.echarts_chart[0]).value.tolist(), [22, 19.1, 17.9])
            self.assertTrue(all(b.disabled for b in app.sidebar.button[3:]))
            self.assertIn("fewer than 150 observations", " ".join(c.value for c in app.caption))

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
            self.assertFalse(app.date_input)
            custom_dates(app, period[:1])
            full = plotted(app.echarts_chart[0])
            self.assertEqual(full.value.tolist(), [1, 3, 6, 0])
            self.assertTrue(app.button(key="diagnostics").disabled)
            app.date_input[0].set_value(period).run()
            pd.testing.assert_frame_equal(plotted(app.echarts_chart[0]), full)
            self.assertEqual(plotted(app.echarts_chart[1]).value.tolist(), [3])
            self.assertIn(diag.summary(pd.Series([3, 6])), [t.value for t in app.text])
            self.assertTrue(any("1.0000" in t.value for t in app.text))
            app.date_input[0].set_value((date(2024, 1, 6), date(2024, 1, 7))).run()
            self.assertFalse(app.exception or app.dataframe)
            pd.testing.assert_frame_equal(plotted(app.echarts_chart[0]), full)
            app.date_input[0].set_value((period[1], period[1])).run()
            self.assertTrue(any("Pearson" in t.value and t.value.endswith("—") for t in app.text))
            for table in app.dataframe:
                self.assertTrue(table.value["Decision at 5%"].isna().all())
            self.assertEqual(app.main.text[-1].value, "Inconclusive")
            select(app, "Analysis period", "Full history")
            self.assertFalse(app.date_input)
            self.assertEqual([len(c) for c in histories(app)], [5, 4, 4, 3, 4, 3])


class BreakChecks(unittest.TestCase):
    def test_candidate_spacing_and_transition_counts(self):
        squared = breaks._capped_squares(np.array([-1., 2., 4., 100.]))
        self.assertAlmostEqual(squared[-1], (5 * 4 / .6744897501960817)**2)
        np.testing.assert_array_equal(breaks._counts(200, (80,)), [79, 120])
        with patch.object(breaks, "_weights", wraps=breaks._weights) as weights:
            breaks.level_breaks(sunspots.load_pandas().data.SUNACTIVITY.iloc[:150])
            self.assertEqual(weights.call_args.args[1], 23)  # 22.5 levels rounds up.
        t = np.array([30, 31, 59, 60, 90])
        self.assertEqual(breaks._peaks(t, np.array([2., 2., 1., 1., 0.]), 30, 6), {30, 60})
        np.testing.assert_array_equal(breaks._weights(np.ones(199), 30), np.ones(199))
        # Equality at h is admissible at both endpoints and between cuts.
        choices = list(breaks._partitions(203, [29, 30, 59, 60, 173, 174], 30))
        self.assertIn((30, 60, 173), choices)
        self.assertNotIn((30, 59), choices)
        self.assertNotIn((29,), choices)
        self.assertNotIn((174,), choices)

    def test_student_likelihood_and_level_search(self):
        x = macrodata.load_pandas().data.infl.to_numpy()
        _, e = breaks._ar1(x)
        w = breaks._weights(e, 30)
        np.testing.assert_allclose(w, np.repeat([2.41119842, .671322424, 6.58167545, .51386058], [55, 73, 41, 33]))
        dates = breaks._candidates(x, e, 30)
        self.assertEqual(dates, [34, 37, 55, 56, 58, 64, 70, 71, 85, 90, 94, 105, 108, 110, 127, 128])
        nu, scale, pooled, loss = breaks._distribution(x, w, breaks._capped_squares(e).mean())
        # Independent dense regressions, with the scale frozen after twelve updates.
        self.assertEqual(nu, 30)
        np.testing.assert_allclose([scale, pooled[0], loss], [5.44636394652, .637062262928, 212.389169326])
        residual = breaks._residuals(x, (), pooled)
        q = breaks._loss(w * residual**2 / scale, nu).sum()
        reference = -2 * t.logpdf(residual, df=nu, scale=np.sqrt(scale / w)).sum()
        self.assertAlmostEqual(breaks._deviance(q, len(w), nu, scale) - np.log(w).sum(), reference)
        for levels in (x, 100*x, x + 500):
            self.assertEqual(breaks.level_breaks(levels), (58, 94))

    def test_level_indicators_and_profiled_pulse(self):
        x = macrodata.load_pandas().data.infl.to_numpy()
        rho0, e = breaks._ar1(x)
        w = breaks._weights(e, 30)
        for cuts, omit in [((58, 94), None), ((94,), 58)]:
            fit = breaks._fit(x, w, cuts, rho0, omit=omit)
            rho, means, rss = fit
            residual = breaks._residuals(x, cuts, fit, omit)
            z = np.eye(len(cuts)+1)[np.searchsorted(cuts, np.arange(len(x)), side="right")]
            design = z[1:] - rho*z[:-1]
            response = x[1:] - rho*x[:-1]
            if omit:
                design = np.column_stack((design, np.arange(1, len(x)) == omit))
            beta = np.linalg.lstsq(design * np.sqrt(w[:, None]), response * np.sqrt(w), rcond=None)[0]
            direct = response - design @ beta
            np.testing.assert_allclose(means, beta[:len(means)])
            np.testing.assert_allclose(residual, direct, atol=1e-10)
            self.assertAlmostEqual(rss, w @ direct**2)
            self.assertAlmostEqual(breaks._loss(w * residual**2 / 5.4, 30).sum(),
                                   breaks._loss(w * direct**2 / 5.4, 30).sum())
            if omit:
                self.assertEqual(residual[57], 0)
                self.assertAlmostEqual(residual[58], x[59] - means[0] - rho*(x[58] - means[0]))
            else:
                self.assertAlmostEqual(residual[57], x[58] - means[1] - rho*(x[57] - means[0]))

    def test_strict_simultaneous_confirmation(self):
        cuts = (40, 80, 120)
        with patch.object(breaks, "_comparison_loss", side_effect=[10., 12., np.nextafter(12., 13.), 9.]) as fit:
            self.assertEqual(breaks._confirm(None, None, cuts, .5, 6, 1.), (80,))
            self.assertEqual([(c.args[2], c.kwargs.get("omit")) for c in fit.call_args_list],
                             [(cuts, None), ((80, 120), 40), ((40, 120), 80), ((40, 80), 120)])
        with patch.object(breaks, "_comparison_loss", side_effect=[10., np.nan]):
            with self.assertRaises(ValueError):
                breaks._confirm(None, None, cuts, .5, 6, 1.)

    def test_variance_changes_alone_do_not_split_levels(self):
        x = sunspots.load_pandas().data.SUNACTIVITY.iloc[-220:].to_numpy()
        _, e = breaks._ar1(x)
        w = breaks._weights(e, 33)
        np.testing.assert_allclose(w, np.repeat([4.675001996, 1.298751954, .517736996], [41, 115, 63]))
        with patch.object(breaks, "_comparison_loss") as compare:
            self.assertEqual(breaks.level_breaks(x), ())
            compare.assert_not_called()

    @unittest.skipUnless(TREASURY in data.local_files(), "Local Treasury CSV unavailable")
    def test_treasury_shock_replaces_only_proposed_cut(self):
        file = data.parse_csv(data.read_local(TREASURY), TREASURY)
        column = next(p for p, label in file.labels.items() if label == "DGS3MO")
        full, _ = data.clean(file, column, "%")
        with patch.object(breaks, "_confirm", wraps=breaks._confirm) as confirm:
            self.assertEqual(breaks.level_breaks(full), ())
        x, w, cuts, rho, nu, scale = confirm.call_args.args
        self.assertEqual((nu, cuts), (3, (2179,)))
        baseline = breaks._comparison_loss(x, w, cuts, rho, nu, scale)
        shock = breaks._comparison_loss(x, w, (), rho, nu, scale, omit=2179)
        self.assertAlmostEqual(shock - baseline, .473944384, places=5)

    def test_unavailable_and_segment_boundaries(self):
        with self.assertRaisesRegex(ValueError, "fewer than 150"):
            breaks.level_breaks([1.] * 149)
        for levels in ([1.] * 150, [1.] * 149 + [np.nan], [1.] * 75 + [2.] * 75,
                       [1.] * 50 + [2.] * 50 + [1.] * 50):
            with self.assertRaises(ValueError):
                breaks.level_breaks(levels)
        for splits, bounds, allowed in [
            ((), (0, 20), True), ((20, 40), (20, 40), True), ((20, 40), (19, 40), False),
            ((20, 40), (20, 41), False), (None, (0, 20), False), ((), None, False), ((), (3, 3), False),
        ]:
            _, reason = diag.stationarity_gate(STATIONARY, splits, bounds)
            self.assertEqual(reason is None, allowed)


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
            decision, reason = diag.stationarity_gate((adf, kpss), (), (1, 15))
            self.assertIs(decision, expected)
            self.assertEqual(reason is None, expected is True)
            if expected is not True:
                feedback = "Unavailable" if None in (adf, kpss) else "ADF does not reject" if expected is False else phrase
                self.assertIn(feedback, reason)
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

    def test_garch_markers_use_starting_intervals_and_total_variance(self):
        levels = pd.Series([49, 50, 52, 49, 50, 53, 53, 54], name="x")
        levels.attrs.update(unit="bp", frequency="Daily")
        table = diag.buckets(levels, 4)
        fit = dict(mean="linear", variance="garch", params=dict(m=51, r0=.5), scale=levels.iloc[:-1].std(ddof=0),
                   change=np.array([1, .5, -.5, 1, .5, -1, -1]), h=np.array([1, 4, 50, 9, 16, 5, 13]))
        empirical = list(diag.estimates(levels, table, False))
        fitted = list(diag.estimates(levels, table, False, fit=fit))
        for (original, _), (overlay, _) in zip(empirical, fitted):
            pd.testing.assert_frame_equal(original["dataset"]["source"], overlay["dataset"]["source"])
            self.assertEqual(original["series"][-1], overlay["series"][-1])
        sd = fitted[1][0]
        marker = sd["series"][1]
        self.assertEqual(marker["name"], "Fitted SD by starting interval")
        self.assertEqual(marker["type"], "scatter")
        # 50 belongs with 49. The first interval has E[h] = 7.5 and Var[a] = .25².
        np.testing.assert_allclose(marker["data"], [[49.5, 2.75], [52.5, 3]])
        self.assertGreater(sd["yAxis"]["max"], 3)

    def test_discrete_curves_span_starting_levels(self):
        levels = pd.Series([1., 2., 4., 3., 2., 8.], name="x")
        levels.attrs.update(unit="bp", frequency="Daily")
        table = diag.buckets(levels, 3)
        p = dict(m=2., r0=.4, r1=.8, omega=4.)
        fit = dict(mean="threshold", params=p, scale=levels.iloc[:-1].std(ddof=0))
        for variance in ("constant", "quadratic"):
            if variance == "quadratic":
                p["q"] = .2
            fit["variance"] = variance
            mean, sd = [f["series"][1] for f, _ in diag.estimates(levels, table, False, fit=fit)]
            x, y = np.array(mean["data"]).T
            np.testing.assert_equal(x[[0, -1]], [1, 4])
            self.assertIn(2., x)
            np.testing.assert_allclose(y, (2 - x) * np.where(x < 2, .6, .2))
            u, v = np.array(sd["data"]).T
            np.testing.assert_allclose(v, np.sqrt(4 + p.get("q", 0) * (u - 2)**2))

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
        spread = data.date_span(data.clean(file, 1)[0], *REFERENCE_DATES)
        self.assertEqual(len(spread), 5253)
        for expected in ([127, 319, 571, 979, 692, 573, 709, 454, 451, 377],
                         [162, 461, 1163, 902, 760, 800, 491, 513]):
            table = diag.buckets(spread, len(expected))
            self.assertEqual(table["count"].tolist(), expected)
            for figure, caption in diag.estimates(spread, table, False):
                self.assertNotIn("FIGURE", caption.upper())
                points = figure["dataset"]["source"]
                self.assertEqual(points["count"].tolist(), expected)
                np.testing.assert_array_equal(points.level, table.index)

    @unittest.skipUnless("T10Y2Y.csv" in data.local_files(), "Local CSV unavailable")
    def test_inconclusive_single_series(self):
        app = dashboard()
        open_files(app, "T10Y2Y.csv")
        select(app, "Unit X", "bp")
        custom_dates(app, (date(2024, 1, 1), date(2024, 12, 31)))
        self.assertFalse(any("Pearson" in text.value for text in app.text))
        self.assertEqual(app.expander[0].label, "First differences")
        tests, differences = [t.value for t in app.dataframe[-2:]]
        self.assertEqual(tests.Test.tolist(), ["ADF", "KPSS (AR(1) prewhitening)"])
        np.testing.assert_allclose(tests.Statistic, [-.198316703, .0333007636762])
        self.assertEqual(tests["Lags / bandwidth"].tolist(), [2, 5])
        self.assertEqual(tests["p-value"].tolist(), ["0.93872", "p > 0.10"])
        self.assertEqual(tests["Decision at 5%"].tolist(), ["Do not reject H0", "Do not reject H0"])
        np.testing.assert_allclose(differences.Statistic, [-12.75521255, .149389474396])
        self.assertEqual(differences["Lags / bandwidth"].tolist(), [1, 4])
        self.assertEqual(app.main.text[-1].value, "Inconclusive")
        self.assertTrue(all(b.disabled for b in app.sidebar.button[3:]))
        self.assertNotIn("fit", app.session_state)

    @unittest.skipUnless("T10Y2Y.csv" in data.local_files(), "Local CSV unavailable")
    def test_change_and_coefficient_views(self):
        # Exercise the numerical references directly, even where page 03 blocks model research.
        file = data.parse_csv(data.read_local("T10Y2Y.csv"), "T10Y2Y.csv")
        series = data.clean(file, 1, "bp")[0].loc["2024"] / 100  # Percent reference values.
        series.attrs["unit"] = "%"
        starts, fit = series.iloc[:-1], models.fit_ou(series)
        annual = models.annualize(fit, 252)
        table = diag.buckets(series)
        fitted = list(diag.estimates(series, table, False, fit=fit))
        for i, (chart, _) in enumerate(fitted):
            x, y = np.array(chart["series"][1]["data"]).T
            np.testing.assert_allclose(x, [starts.min(), starts.max()])
            expected = (1 - fit["b"]) * (fit["mu"] - x) if i == 0 else np.sqrt(fit["v"])
            np.testing.assert_allclose(y, expected)
        charts = [c for c, _ in diag.estimates(series, table, False, annual=annual)]
        for chart in charts:
            self.assertEqual(chart["xAxis"], fitted[0][0]["xAxis"])
            self.assertEqual(len(chart["series"]), 1)
            self.assertEqual(chart["series"][0]["type"], "line")
        drift, diffusion = [c["dataset"]["source"] for c in charts]
        self.assertGreater(fit["mu"], starts.max())
        np.testing.assert_allclose(drift.drift, annual["k"] * (fit["mu"] - drift.level))
        np.testing.assert_allclose(drift.level + drift.drift / annual["k"], fit["mu"])
        np.testing.assert_allclose(diffusion.diffusion, annual["sigma"])
        self.assertIn("markLine", charts[0]["series"][0])
        self.assertLess(charts[1]["yAxis"]["min"], annual["sigma"])
        self.assertGreater(charts[1]["yAxis"]["max"], annual["sigma"])
        n = np.array([5, 10, 21, 42, 63, 126, 189, 252])
        result, _ = models.conditional_distributions(fit, series.iloc[-1], n)
        np.testing.assert_allclose(result["change"], (fit["mu"] - .33) * (1 - fit["b"]**n))
        np.testing.assert_allclose([v[2] for v in result.values()],
                                   [.33206864307, .00206864307, .15949831928, .50517401093, .49482598907])

    def observed_dashboard(self, levels):
        # Supply observed levels at the cleaning boundary. Keep the actual stationarity tests.
        files = ["observations.csv"]
        self.enterContext(patch.object(data, "local_files", return_value=files))
        self.enterContext(patch.object(data, "read_local", return_value=SIX_QUOTES))
        self.enterContext(patch.object(data, "clean", return_value=(levels, "")))
        app = dashboard()
        open_files(app, files[0])
        return app, files

    def test_variance_changes_leave_menu_unchanged(self):
        observations = sunspots.load_pandas().data.iloc[-220:]
        levels = observations.SUNACTIVITY.copy()
        levels.index = pd.to_datetime(observations.YEAR.astype(int).astype(str) + "-12-31")
        levels.attrs.update(unit="count", frequency="Annual")
        detect = self.enterContext(patch.object(breaks, "level_breaks", return_value=()))
        app, files = self.observed_dashboard(levels)
        click(app, "spread")
        self.assertIn("No level break selected", [c.value for c in app.main.caption])
        self.assertEqual(app.selectbox(key="analysis_period").options, ["Full history", "Custom dates"])
        self.assertEqual(app.selectbox(key="analysis_period").value, "Full history")
        self.assertEqual(len(app.echarts_chart[0].spec["series"][0]["markLine"]["data"]), 1)
        self.assertEqual(len(app.dataframe), 2)

        # A fresh source defaults to its latest period and stays there even when the tests fail.
        select(app, "Analysis period", "Custom dates")
        files.append("other.csv")
        click(app, "sources")
        detect.return_value = (110,)
        open_files(app, files[1])
        self.assertEqual(app.session_state["bounds"], (110, 220))
        self.assertEqual(len(app.session_state["tests"]), 1)
        self.assertTrue(all(b.disabled for b in app.sidebar.button[3:]))
        click(app, "spread")
        self.assertEqual(app.selectbox(key="analysis_period").value, "1899-12-31 to 2008-12-31")
        self.assertTrue(any("insufficient evidence" in t.value for t in app.text))
        self.assertEqual(detect.call_count, 2)

    def test_periods_and_gate(self):
        observations = macrodata.load_pandas().data
        levels = observations.infl.copy()
        dates = observations[["year"]].assign(month=3 * observations.quarter, day=1)
        levels.index = pd.to_datetime(dates) + pd.offsets.MonthEnd()
        levels.attrs.update(unit="%", frequency="Quarterly")
        detect = self.enterContext(patch.object(breaks, "level_breaks", return_value=(58, 94)))
        app, files = self.observed_dashboard(levels)
        self.assertIn("1982-09-30 to 2009-09-30", app.sidebar.caption[0].value)
        self.assertFalse(app.button(key="diagnostics").disabled)
        click(app, "spread")
        periods = app.selectbox(key="analysis_period")
        self.assertEqual(periods.value, "1982-09-30 to 2009-09-30")
        self.assertEqual(periods.options, ["Full history", "1959-03-31 to 1973-06-30",
                                          "1973-09-30 to 1982-06-30", "1982-09-30 to 2009-09-30", "Custom dates"])
        periods.select("Full history").run()
        self.assertEqual(app.dataframe[1].value["Decision at 5%"].tolist(), ["Reject H0", "Do not reject H0"])
        self.assertTrue(all(b.disabled for b in app.sidebar.button[3:]))
        self.assertTrue(any("one estimated segment" in t.value for t in app.text))
        full = observed(app.echarts_chart[0])
        table = app.dataframe[0].value
        self.assertEqual(table.Observations.tolist(), [58, 36, 109])
        groups = [full.iloc[:58], full.iloc[58:94], full.iloc[94:]]
        np.testing.assert_allclose(table.Mean, [g.mean() for g in groups])
        np.testing.assert_allclose(table["Std. dev."], [g.std() for g in groups])
        dates = plotted(app.echarts_chart[0]).iloc[:, 0]
        marks = app.echarts_chart[0].spec["series"][0]["markLine"]["data"]
        self.assertEqual([m["xAxis"] for m in marks if isinstance(m, dict)], dates.iloc[[58, 94]].tolist())
        means = [[p["coord"] for p in m] for m in marks if isinstance(m, list)]
        np.testing.assert_allclose(means, [[[dates.iloc[a], g.mean()], [dates.iloc[b], g.mean()]]
                                           for a, b, g in zip([0, 58, 94], [57, 93, 202], groups)])
        select(app, "Analysis period", periods.options[2])
        self.assertIn("PASS · Continue to Diagnostics", [t.value for t in app.text])
        self.assertFalse(any(b.disabled for b in app.sidebar.button))
        self.assertNotIn("fit", app.session_state)
        click(app, "diagnostics")
        self.assertEqual(app.dataframe[0].value.Observations.sum(), 35)
        click(app, "estimation")
        click(app, "estimate")
        selection = app.session_state["selection"]
        self.assertAlmostEqual(selection["ou"]["b"], .55524855879213)
        details, = app.expander
        self.assertEqual(details.label, "Model selection details")
        self.assertFalse(details.proto.expanded)
        self.assertEqual(len(details.dataframe[0].value), len(selection["rows"]))
        click(app, "precision")
        if "fit" not in app.session_state:
            click(app, "use_ou")
        self.assertIs(app.session_state["fit"], selection["ou"])
        self.assertIn("1982-06-30", app.sidebar.caption[0].value)
        click(app, "distributions")
        self.assertIn("1982-06-30", app.text[0].value)
        self.assertEqual(app.echarts_chart[0].spec["series"][-1]["markLine"]["data"], [{"xAxis": 10.39}])
        click(app, "passage")
        self.assertAlmostEqual(app.number_input(key="passage_target").value, 9.50033186349)
        app.number_input(key="passage_stop").set_value(0.).run()
        click(app, "spread")
        self.assertEqual(app.selectbox(key="analysis_period").value, periods.options[2])
        app.session_state["simulation"] = app.session_state["passage_result"] = {}
        select(app, "Analysis period", periods.options[1])
        self.assertTrue(all(b.disabled for b in app.sidebar.button[3:]))
        for key in ("selection", "benchmark", "fit", "view", "simulation",
                    "passage_result", "passage_target", "passage_stop"):
            self.assertNotIn(key, app.session_state)
        pd.testing.assert_series_equal(observed(app.echarts_chart[0]), full)
        line = app.echarts_chart[0].spec["series"][0]
        self.assertEqual(line["markLine"]["data"], marks)
        self.assertEqual(line["markArea"]["data"], [[{"xAxis": dates.iloc[0]}, {"xAxis": dates.iloc[57]}]])
        pd.testing.assert_frame_equal(app.dataframe[0].value, table)
        pd.testing.assert_series_equal(observed(app.echarts_chart[1]), groups[0].diff().iloc[1:])
        # A different calendar range retaining exactly the same observations reuses the tests.
        cached = app.session_state["tests"].copy()
        custom_dates(app, (date(1959, 3, 31), date(1973, 7, 1)))
        self.assertEqual(len(app.session_state["tests"]), 8)
        for key, result in cached.items():
            self.assertIs(app.session_state["tests"][key], result)
        app.date_input[0].set_value((date(1973, 6, 30), date(1982, 6, 30))).run()
        self.assertTrue(any("one estimated segment" in t.value for t in app.text))
        self.assertTrue(all(b.disabled for b in app.sidebar.button[3:]))
        click(app, "individual")
        self.assertEqual(len(plotted(app.echarts_chart[0])), len(full))
        for page in ("diagnostics", "estimation", "precision", "distributions", "passage"):
            app.session_state["page"] = page
            app.run()
            self.assertEqual(app.title[0].value, "Spread")
            self.assertFalse(app.exception)
        detect.assert_called_once()
        np.testing.assert_array_equal(detect.call_args.args[0], full)
        files.clear()
        app.session_state["page"] = "estimation"
        app.run()
        self.assertEqual(app.title[0].value, "Sources")

    @unittest.skipUnless({TREASURY, "DGS10.csv", "T10Y2Y.csv"} <= set(data.local_files()), "Local CSVs unavailable")
    def test_treasury_workflow(self):
        app = dashboard()
        self.assertEqual(len(app.sidebar.button), 8)
        self.assertEqual(app.title[0].value, "Sources")
        open_files(app, TREASURY)
        self.assertEqual(len(app.selectbox[-1].options), 8)
        select(app, "Series X", "DGS10")
        self.assertNotIn("DGS10", next(b.options for b in app.selectbox if b.label.startswith("Series Y")))
        select(app, "Series Y", "DGS2")
        select(app, "Unit X", "%")
        select(app, "Unit Y", "%")
        x, y, spread = [c.value for c in histories(app)[::2]]
        self.assertTrue(any(f"{x.corr(y):.4f}" in text.value for text in app.text))
        click(app, "individual")
        self.assertEqual(app.session_state["leg"], "Y")
        self.assertEqual(diag.buckets(x, 3)["count"].tolist(), [2258, 3359, 884])
        self.assertEqual(spread.iloc[-1], 71)
        self.assertEqual(diag.buckets(spread)["count"].sum(), len(spread)-1)
        self.assertTrue(all(b.disabled for b in app.sidebar.button[3:]))
        click(app, "sources")
        self.assertEqual([box.value for box in app.selectbox], [TREASURY, None, "DGS10", "%", "DGS2", "%"])
        self.assertIn("Daily · 252 observations per year", [c.value for c in app.sidebar.caption])
        open_files(app, "DGS10.csv", TREASURY)
        select(app, "Series Y", "DGS2")
        select(app, "Unit X", "%")
        x, y, full = histories(app)[::2]
        self.assertNotEqual(len(x), len(y))
        np.testing.assert_array_equal(full.iloc[:, 0], np.intersect1d(x.iloc[:, 0], y.iloc[:, 0]))
        custom_dates(app, REFERENCE_DATES)
        pd.testing.assert_frame_equal(plotted(app.echarts_chart[0]), full)
        span = slice(*map(pd.Timestamp, REFERENCE_DATES))
        pair = observed(app.echarts_chart[0]).loc[span]
        self.assertEqual(len(pair), 5253)
        np.testing.assert_allclose(plotted(app.echarts_chart[1]).value, pair.diff().iloc[1:])
        tests, differences = [t.value for t in app.dataframe[-2:]]
        np.testing.assert_allclose(tests.Statistic, [-1.54138482, .0797110423075])
        self.assertEqual(tests["Lags / bandwidth"].tolist(), [26, 22])
        np.testing.assert_allclose(differences.Statistic, [-13.43173623, .107174195050])
        self.assertEqual(differences["Lags / bandwidth"].tolist(), [25, 22])
        self.assertEqual(app.main.text[-1].value, "Inconclusive")
        self.assertTrue(all(b.disabled for b in app.sidebar.button[3:]))
        self.assertNotIn("fit", app.session_state)
        # A passing custom range uses the aligned spread in basis points, with no preceding level.
        app.date_input[0].set_value((date(2025, 4, 1), date(2025, 6, 30))).run()
        click(app, "estimation")
        with patch.object(models, "select_model", wraps=models.select_model) as fit:
            click(app, "estimate")
            fit.assert_called_once()
            sample, = fit.call_args.args
            expected = pair.loc["2025-04":"2025-06"]
            np.testing.assert_array_equal(sample.index, expected.index)
            np.testing.assert_array_equal(sample, expected)
            self.assertEqual(sample.attrs["unit"], "bp")
            self.assertAlmostEqual(app.session_state["selection"]["ou"]["b"], .7143844926422788)
        click(app, "individual")
        self.assertEqual(len(plotted(app.echarts_chart[0])), len(y))
        click(app, "sources")
        open_files(app, "T10Y2Y.csv")
        select(app, "Unit X", "bp")
        click(app, "spread")
        periods = app.selectbox(key="analysis_period")
        self.assertEqual(periods.value, periods.options[-2])
        supplied = observed(app.echarts_chart[0]).loc[span]
        self.assertEqual((supplied.iloc[-1], pair.iloc[-1]), (71, 71))
        np.testing.assert_array_equal(pair.index, supplied.index)
        np.testing.assert_allclose(pair, supplied)
        self.assertFalse(app.exception or app.error)


class ModelChecks(unittest.TestCase):
    @unittest.skipUnless({TREASURY, "DGS10.csv"} <= set(data.local_files()), "Local CSVs unavailable")
    def test_treasury_ou_references(self):
        file = data.parse_csv(data.read_local(TREASURY), TREASURY)
        columns = {label: pos for pos, label in file.labels.items()}
        x, y = [data.clean(file, columns[name], "%")[0] for name in ("DGS10", "DGS2")]
        full = data.spread(x, y)
        annual = models.annualize(models.fit_ou(full), 252)
        np.testing.assert_allclose(list(annual.values()), [115.29012802, .0008625848455 * 252,
                                   3.915011845 * np.sqrt(252), 803.56985656, 803.56985656 / 252])
        file = data.parse_csv(data.read_local("DGS10.csv"), "DGS10.csv")
        pair = data.date_span(data.spread(data.clean(file, 1, "%")[0], y), *REFERENCE_DATES)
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


class SelectionChecks(unittest.TestCase):
    def test_conditional_filter_and_densities(self):
        x = np.array([4., 1., 3., 1.])
        p = dict(m=2., r0=.5, omega=.25, alpha=.2, beta=.5, q=.1)
        change, e, h = models._filter(x, "linear", p, 2.)
        np.testing.assert_allclose(change, [-1., .5, -.5])
        np.testing.assert_allclose(e, [-2., 1.5, -1.5])
        h1 = .25 + (.2 + .5)*2 + .1*4
        np.testing.assert_allclose(h[:2], [h1, .25 + .2*4 + .5*h1 + .1])
        moved = models._filter(np.array([4., 1., 80., 1.]), "linear", p, 2.)
        np.testing.assert_array_equal(moved[0][:2], change[:2])
        np.testing.assert_array_equal(moved[2][:2], h[:2])
        self.assertNotEqual(moved[2][-1], h[-1])
        self.assertAlmostEqual(models._log_likelihood(e, h), -.5 * np.sum(np.log(2*np.pi*h) + e**2/h))
        for nu in (2.1, 5., 35.):
            expected = t.logpdf(e, nu, scale=np.sqrt(h * (nu-2)/nu)).sum()
            self.assertAlmostEqual(models._log_likelihood(e, h, nu), expected)

    def test_slope_shapes_support_and_stability(self):
        p = dict(m=10., r0=.5, r1=.75, omega=1., alpha=.25, beta=.25, q=.125)
        u = np.array([-4., -1., 0., 1., 4.])
        x = 10 + 2*u
        weights = {"cubic": [1., 1/9, 0., 1/9, 1.], "threshold": [0., 0., 1., 1., 1.],
                   "smooth": 1 - np.exp(-.65*u**2)}
        for mean, w in weights.items():
            change = models.expected_change(x, mean, p, 2.)
            np.testing.assert_allclose(change, (-.5 + .25*np.asarray(w)) * 2*u)
            same = models.expected_change(x, mean, dict(p, r1=.5), 2.)
            np.testing.assert_array_equal(same, models.expected_change(x, "linear", p, 2.))
        with self.assertRaisesRegex(ValueError, "both sides"):
            models._check_design(x[2:], "threshold", p)
        with self.assertRaisesRegex(ValueError, "slopes"):
            models._check_design(np.array([2., 4., 6., 14.]), "cubic", p)
        flat = dict(params=p, h=np.ones(4), change=np.zeros(4))
        with self.assertRaisesRegex(ValueError, "Variance terms"):
            models._check_variance_design(x, 1., flat)
        self.assertTrue(models._admissible(p))
        for bad in (dict(q=.5*(1-.75**2)), dict(r1=1.), dict(alpha=.6, beta=.39999999999999997, q=0.),
                    dict(beta=-.1), dict(omega=0.), dict(nu=2.)):
            self.assertFalse(models._admissible(p | bad))

    def test_joint_likelihood_units_and_counts(self):
        x = macrodata.load_pandas().data.infl
        n = len(x) - 1
        with patch.object(models, "fit_ou", wraps=models.fit_ou) as benchmark:
            result = models.select_model(x)
            benchmark.assert_called_once_with(x)
        ou, rows, fit = result["ou"], result["rows"], result["winner"]
        change, sd = models.moments(ou, x.to_numpy()[:-1])
        ll = -.5 * np.sum(np.log(2*np.pi*sd**2) + ((np.diff(x)-change)/sd)**2)
        self.assertAlmostEqual(rows[0]["ll"], ll)
        self.assertEqual(len(fit["h"]), n)
        self.assertAlmostEqual(fit["scale"], x.iloc[:-1].std(ddof=0))
        self.assertEqual([r["k"] for r in rows], [3, 4, 4, 5, 5, 6, 6, 7])
        scaled = models.select_model(100*x)
        for a, b in zip(rows, scaled["rows"], strict=True):
            self.assertAlmostEqual(a["bic"], -2*a["ll"] + a["k"]*math.log(n))
            self.assertAlmostEqual(a["ll"] - n*math.log(100), b["ll"], places=5)
            self.assertAlmostEqual(a["delta"], b["delta"], places=5)
        other = scaled["winner"]
        for key in ("mean", "variance", "student"):
            self.assertEqual(fit[key], other[key])
        for key, value in fit["params"].items():
            factor = {"m": 100, "omega": 10000}.get(key, 1)
            np.testing.assert_allclose(other["params"][key], factor*value, rtol=2e-5, atol=1e-8)

    def test_staged_search(self):
        x = macrodata.load_pandas().data.infl
        # Controlled scores isolate the branching rule from numerical optimization.
        def score(x, initial, mean, p, scale=1.):
            ll = 10 * ("nu" in p) + 10 * ("alpha" in p)
            if nonlinear and mean == "threshold":
                ll += 20 + 10 * ("q" in p)
            return dict(params=p, ll=ll - (len(x)-1)*math.log(scale))

        def candidate(x, initial, mean, keys, nested):
            defaults = dict(r1=.6, alpha=.1, beta=.5, q=0., nu=6.) | nested[0]["params"]
            return score(x, initial, mean, {k: defaults[k] for k in keys})

        for pvalue, nonlinear, count in ((.05, True, 8), (None, True, 8), (.049999, False, 11), (.01, True, 18)):
            test = dict(pvalue=pvalue, reason="Unsupported score")
            with (patch.object(models, "linearity_test", return_value=test) as bootstrap,
                  patch.object(models, "_evaluate", side_effect=score),
                  patch.object(models, "_optimize", side_effect=candidate) as optimizer):
                result = models.select_model(x)
            bootstrap.assert_called_once_with(x)
            self.assertEqual(optimizer.call_count, count - 1)
            self.assertEqual(result["test"]["reject"], None if pvalue is None else count > 8)
            rows, winner = result["rows"], result["winner"]
            self.assertEqual(len(rows), count)
            self.assertEqual(len({(r["mean"], r["variance"], r["student"]) for r in rows}), count)
            self.assertEqual(result["provisional"], count == 11 or pvalue is None)
            if count == 11:
                self.assertIn("BIC still favours the linear model", result["warning"])
            if count == 18:
                self.assertEqual([r["stage"] for r in rows].count("Recheck"), 7)
                self.assertEqual((winner["mean"], winner["variance"], winner["k"]), ("threshold", "combined", 8))
                self.assertNotIn("half_life", winner)
            else:
                self.assertEqual((winner["mean"], winner["variance"], winner["k"]), ("linear", "garch", 6))

    def test_missing_nonlinear_comparisons(self):
        x = macrodata.load_pandas().data.infl
        optimize = models._optimize

        def linear_only(x, initial, mean, keys, nested):
            if mean != "linear":
                raise ValueError("No convergence")
            return optimize(x, initial, mean, keys, nested)

        with (patch.object(models, "linearity_test", return_value=dict(pvalue=.01)),
              patch.object(models, "_optimize", side_effect=linear_only)):
            result = models.select_model(x)
        self.assertIsNone(result["winner"])
        self.assertIn("unavailable", result["warning"])
        self.assertNotIn("BIC still favours", result["warning"])
        self.assertEqual(min(r["delta"] for r in result["rows"][:8]), 0.)
        self.assertEqual([r["status"] for r in result["rows"][8:]], ["No convergence"] * 3)

    def test_ties_and_unavailable_comparisons(self):
        row = dict(mean="linear", variance="constant", student=True, k=4, bic=10.)
        other = dict(row, variance="quadratic", student=False)
        simpler = dict(row, student=False, k=3, bic=10. + 1e-9)
        self.assertIs(models._best([other, row]), row)
        self.assertIs(models._best([row, simpler]), simpler)
        x = macrodata.load_pandas().data.infl
        with patch.object(models, "minimize") as optimizer:
            optimizer.return_value.success = False
            result = models.select_model(x)
            self.assertGreaterEqual(optimizer.call_count, 14)
            self.assertIsNone(result["winner"])
            self.assertIn("unavailable", result["warning"])
            self.assertIn("converge", result["rows"][1]["status"])
        with patch.object(models, "linearity_test") as bootstrap:
            for bad in (x.iloc[::-1], [1., 2., np.nan, 4.], [1., 2., 3., 4., 5.]):
                with self.assertRaises(ValueError):
                    models.select_model(bad)
            bootstrap.assert_not_called()
        result = models.select_model([1., 2., 4., 3., 2., 1.])
        self.assertTrue(result["provisional"])
        self.assertTrue(all(r["status"] == "Too few transitions" for r in result["rows"] if r["k"] >= 5))


class WorkflowChecks(unittest.TestCase):
    @staticmethod
    def ou_selection(sample):
        # Keep the actual conditional OU estimate. Only the model comparisons are stubbed.
        ou = models.fit_ou(sample)
        starts = sample.to_numpy()[:-1]
        change, sd = models.moments(ou, starts)
        params = dict(m=ou["mu"], r0=ou["b"], omega=ou["v"])
        winner = dict(mean="linear", variance="constant", student=False, params=params,
                      scale=starts.std(), change=change, h=sd**2, half_life=ou["half_life"])
        test = dict(statistic=1., pvalue=.5, reject=False, valid=999, seed=42, reason="")
        return dict(ou=ou, winner=winner, test=test, rows=[], warning="", provisional=False, variance_notes=[])

    def setUp(self):
        # Isolate the downstream UI from statistical screening and selection on six quotes.
        self.raw = SIX_QUOTES
        self.detect = self.enterContext(patch.object(breaks, "level_breaks", return_value=()))
        self.tests = self.enterContext(patch.object(diag, "stationarity", return_value=STATIONARY))
        self.selection = self.enterContext(patch.object(models, "select_model", side_effect=self.ou_selection))
        self.enterContext(patch.object(data, "local_files", return_value=["a.csv"]))
        self.enterContext(patch.object(data, "read_local", side_effect=lambda name: self.raw))
        self.app = dashboard()
        open_files(self.app, "a.csv")

    def test_screen_versions_reset_selection_and_results(self):
        app = self.app
        for module, key in [(breaks, "SPECIFICATION"), (diag, "STATIONARITY_SPECIFICATION")]:
            custom_dates(app, (date(2024, 1, 2), date(2024, 1, 9)))
            app.session_state["fit"] = app.session_state["passage_result"] = {}
            self.detect.reset_mock()
            self.tests.reset_mock()
            with patch.object(module, key, "changed"):
                app.run()
                self.assertEqual(app.selectbox(key="analysis_period").value, "Full history")
                self.assertNotIn("fit", app.session_state)
                self.assertNotIn("passage_result", app.session_state)
                self.detect.assert_called_once()
                self.assertEqual([len(c.args[0]) for c in self.tests.call_args_list], [6, 5])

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
        custom_dates(app, (date(2024, 1, 2), date(2024, 1, 9)))
        click(app, "sources")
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
        self.assertEqual([msg.value for msg in app.info], ["Fit a model on page 05 first."])
        self.assertFalse(app.main.button)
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

        custom_dates(app, (date(2024, 1, 2), date(2024, 1, 9)))
        self.assertNotIn("selection", app.session_state)
        click(app, "distributions")
        self.assertTrue(app.info)
        self.assertFalse(app.echarts_chart or app.dataframe)

    def test_passage_workflow(self):
        app = self.app
        click(app, "passage")
        self.assertEqual(app.info[0].value, "Fit a model on page 05 first.")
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
            self.assertIn("Mean hitting time", app.dataframe[0].proto.columns)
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
            self.assertIn("Mean hitting time", app.dataframe[0].proto.columns)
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
            self.selection.assert_not_called()
            self.assertEqual(app.button(key="estimate").label, "Fit model")
            self.assertFalse(app.dataframe)
            for chart, points in zip(app.echarts_chart, empirical, strict=True):
                pd.testing.assert_frame_equal(plotted(chart), points)
            click(app, "estimate")
            self.assertTrue(app.latex)
            self.assertIs(app.session_state["fit"], app.session_state["selection"]["ou"])
            self.assertEqual(app.segmented_control[0].value, "Observed and fitted changes")
            for chart, bars in zip(app.echarts_chart, whiskers, strict=True):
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
            self.selection.assert_called_once()
            simulate.assert_called_once()
            click(app, "run")
            self.assertTrue(app.info)
            self.assertFalse(app.dataframe or app.echarts_chart)
            click(app, "sources")
            select(app, "Data frequency", "Weekly")
            for key in ("simulation", "fit", "selection", "view"):
                self.assertNotIn(key, app.session_state)
            click(app, "distributions")
            self.assertFalse(app.echarts_chart or app.dataframe)
            click(app, "estimation")
            click(app, "estimate")
            weekly = app.dataframe[0].value.Estimate
            np.testing.assert_allclose(weekly, observed * [1, 52/252, np.sqrt(52/252), 1, 252/52])

    def test_explicit_ou_benchmark(self):
        app = self.app
        select(app, "Data frequency", "Weekly")
        click(app, "estimation")
        for provisional in (False, True):
            def choose(sample, provisional=provisional):
                result = self.ou_selection(sample)
                if provisional:
                    result.update(provisional=True, warning="Linearity test unavailable")
                    result["test"].update(pvalue=None, reject=None, valid=0, statistic=None, reason="Unsupported knots")
                else:
                    result["test"].update(pvalue=.01, reject=True)
                    winner = result["winner"]
                    winner["mean"] = "threshold"
                    winner["params"]["r1"] = .8
                    winner.pop("half_life")
                    winner["change"] = models.expected_change(sample.to_numpy()[:-1], "threshold",
                                                              winner["params"], winner["scale"])
                return result

            self.selection.side_effect = choose
            self.selection.reset_mock()
            click(app, "estimate")
            self.assertNotIn("benchmark", app.session_state)
            selection = app.session_state["selection"]
            estimates = app.dataframe[0].value
            if provisional:
                self.assertTrue(app.warning)
            else:
                self.assertCountEqual(estimates.index, ["m", "r0", "r1", "omega"])
                self.assertEqual(estimates.Parameter["m"], "Zero-drift level")
                self.assertFalse(app.segmented_control)
            for page in ("precision", "passage", "distributions"):
                click(app, page)
                self.assertNotIn("fit", app.session_state)
                self.assertFalse(app.number_input or app.echarts_chart or app.dataframe)
                self.assertEqual(app.button(key="use_ou").label, "Use OU benchmark")
            click(app, "use_ou")
            self.assertTrue(app.dataframe)
            for page in ("passage", "precision", "distributions"):
                click(app, page)
                self.assertIn("OU benchmark", [item.value for item in app.main.subheader])
                self.assertIs(app.session_state["fit"], selection["ou"])
            click(app, "estimation")
            self.selection.assert_called_once()
            self.assertIs(app.session_state["selection"], selection)
            pd.testing.assert_frame_equal(app.dataframe[0].value, estimates)
        click(app, "sources")
        select(app, "Data frequency", "Monthly")
        for key in ("selection", "benchmark", "fit"):
            self.assertNotIn(key, app.session_state)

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
        for key in ("fit", "selection", "view", "simulation"):
            self.assertNotIn(key, app.session_state)
        click(app, "distributions")
        self.assertEqual(app.info[0].value, "Fit a model on page 05 first.")
        self.assertFalse(app.echarts_chart or app.dataframe or app.main.button)
        click(app, "estimation")
        click(app, "estimate")
        click(app, "sources")
        select(app, "Unit X", "%")
        self.assertNotIn("fit", app.session_state)
        self.assertNotIn("selection", app.session_state)
        self.assertIsNone(app.selectbox(key="frequency").value)
        select(app, "Data frequency", "Weekly")
        click(app, "estimation")
        click(app, "estimate")
        self.assertTrue(app.dataframe)
        self.tests.return_value = (None, None)
        self.raw = self.raw.replace(b"05,4", b"05,5")
        app.run()
        self.assertEqual(app.title[0].value, "Spread")
        self.assertEqual(self.detect.call_count, 3)  # Original, changed unit and changed contents.
        self.assertTrue(all(b.disabled for b in app.sidebar.button[3:]))
        self.assertNotIn("fit", app.session_state)
        self.assertNotIn("selection", app.session_state)


class LinearityChecks(unittest.TestCase):
    def test_recursive_wild_bootstrap(self):
        levels = macrodata.load_pandas().data.infl
        test = models.linearity_test(levels)
        # Reference from separate least-squares projections and a scalar recursion.
        self.assertAlmostEqual(test["statistic"], 3.07119314890168, places=12)
        self.assertEqual((test["seed"], test["valid"], test["pvalue"]), (42, 999, .274))
        self.assertEqual(models.linearity_test(levels), test)

    def test_unsupported_knots_and_failed_draws(self):
        for levels in ([0, 0, 0, 0, 1, 2, 8, 1], [1, 3, 5, 1, 3, 5, 3], np.ones(8)):
            test = models.linearity_test(levels)
            self.assertIsNone(test["statistic"])
            self.assertIsNone(test["pvalue"])
            self.assertEqual(test["valid"], 0)
        levels = macrodata.load_pandas().data.infl
        partial = models.linearity_test(levels.iloc[9:16])
        self.assertEqual((partial["valid"], partial["pvalue"]), (964, 945 / 965))
        short = models.linearity_test(levels.iloc[:5])
        self.assertIsNotNone(short["statistic"])
        self.assertTrue(0 < short["valid"] < 950)
        self.assertIsNone(short["pvalue"])
        self.assertIn("950", short["reason"])
