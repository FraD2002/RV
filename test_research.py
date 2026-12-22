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
            self.assertTrue(app.button(key="spread").disabled)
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

    def test_mean_whiskers_only_where_supported(self):
        levels = pd.Series([49, 50, 52, 49, 50, 53, 100], name="x")
        levels.attrs.update(unit="bp", frequency="")
        table = diag.buckets(levels, 4)
        (mean, caption), (sd, _) = diag.estimates(levels, table, False)
        self.assertIn("±1 SE, assuming independent changes", caption)
        whiskers = mean["series"][-1]["data"]
        self.assertEqual(len(whiskers), 1)
        se = np.std([1, 2, 1, 3], ddof=1) / 2
        np.testing.assert_allclose(whiskers[0]["coords"], [[49.5, 1.75-se], [49.5, 1.75+se]])
        self.assertEqual(len(sd["series"]), 1)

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

    @unittest.skipUnless({TREASURY, "DGS10.csv", "T10Y2Y.csv"} <= set(data.local_files()), "Local CSVs unavailable")
    def test_treasury_workflow(self):
        app = dashboard()
        self.assertEqual(len(app.sidebar.button), 6)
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
        select(app, "Select model", 1)
        observed = app.dataframe[0].value
        np.testing.assert_allclose(observed.Estimate, [115.29012802, .0008625848455 * 252,
                                   3.915011845 * np.sqrt(252), 803.56985656, 803.56985656 / 252])
        self.assertEqual(observed.Unit["mu"], "bp")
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
        self.assertEqual([box.value for box in app.selectbox], [TREASURY, None, "DGS10", "%", "DGS2", "%", "Daily"])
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
        click(app, "sources")
        open_files(app, "T10Y2Y.csv")
        self.assertFalse(app.date_input[0].value)
        app.date_input[0].set_value(REFERENCE_DATES).run()
        supplied = histories(app)[0]
        np.testing.assert_array_equal(pair.iloc[:, 0], supplied.iloc[:, 0])
        np.testing.assert_allclose(pair.value, supplied.value * 100)
        self.assertFalse(app.exception or app.error)


class ModelChecks(unittest.TestCase):
    def test_conditional_likelihood_and_one_step_moments(self):
        levels = np.array([.68, .71, .70, .77, .79, .79, .82, .86])
        x, y = levels[:-1], levels[1:]
        a, b = np.linalg.lstsq(np.column_stack((np.ones_like(x), x)), y, rcond=None)[0]
        v = np.mean((y - a - b*x)**2)
        fit = models.fit_ou(levels)
        mu, k, sigma, half_life = (fit[key] for key in models.PARAMETERS)
        np.testing.assert_allclose([mu*(1-b), np.exp(-k), sigma**2 * -np.expm1(-2*k)/(2*k)], [a, b, v])
        self.assertAlmostEqual(np.exp(-k*half_life), .5)
        mean, sd = models.moments(fit, x)
        np.testing.assert_allclose(mean, a + b*x - x)
        np.testing.assert_allclose(sd, np.sqrt(v))

    def test_reject_invalid_ou(self):
        for levels, reason in [
            ([1, 2, 1], "four"), ([1, 2, np.inf, 0], "finite"), ([.68]*10 + [1], "vary"),
            ([8, 4, 2, 1], "variance"), ([1, 2, 3, 4], "slope"), ([1, 2, 1, 2], "slope"),
            ([0, 0, 2, 3, 0, 1], "slope"), ([0, 1, 3, 6], "slope"),
        ]:
            with self.subTest(levels=levels), self.assertRaisesRegex(ValueError, reason):
                models.fit_ou(levels)

    def test_gaussian_objective_gradient_and_reductions(self):
        x, d = np.array([-.7, -.1, .2, .5]), np.array([.03, .02, -.03, .01])
        params = dict(mu=.2, k=.03, v0=.01, a=.02, q=.2, c=-.1)
        loss, grad = models.gaussian_loss(params, x, d)
        variance = .01 + .2*(x+.1)**2
        mean = .03*(.2-x) + .02*(.2-x)**3
        expected = .5 * np.sum(np.log(2*np.pi*variance) + (mean-d)**2/variance)
        self.assertAlmostEqual(loss, expected)
        for key, g in zip(params, grad):
            def shifted(h):
                return models.gaussian_loss({**params, key: params[key] + h}, x, d)[0]
            self.assertAlmostEqual(g, (shifted(1e-7)-shifted(-1e-7))/2e-7, places=6)
        fit = dict(mu=.2, k=.03, sigma=.1)
        simple = models.pmle_moments(fit, x)
        np.testing.assert_allclose(models.pmle_moments(dict(fit, a=0, q=0, c=2), x), simple)
        np.testing.assert_allclose(simple[0], .03*(.2-x))
        np.testing.assert_allclose(simple[1], .1)

    def test_identification_and_local_failures(self):
        self.assertFalse(models.fit_all([128, 64, 32, 16, 8, 4, 2, 1])[0])
        fits, errors = models.fit_all([.63, .63, .63, .62, .61, .61, .61, .62, .63])
        self.assertEqual(set(errors), {3, 4})
        self.assertEqual(fits[2]["q"], 0)
        self.assertNotIn("c", fits[2])
        fits, errors = models.fit_all([1, -3, 5, -4, 7, -2, 3, -4, 7, -2, 5, -4])
        self.assertIn(1, errors)
        self.assertIn(3, fits)
        self.assertAlmostEqual(fits[3]["a"], 0)
        self.assertNotIn("half_life", fits[3])

    @unittest.skipUnless("T10Y2Y.csv" in data.local_files(), "Local CSV unavailable")
    def test_unit_equivalence_and_curves(self):
        file = data.parse_csv(data.read_local("T10Y2Y.csv"), "T10Y2Y.csv")
        series = data.clean(file, 1, "%")[0].loc["2023"]
        fits, errors = models.fit_all(series)
        self.assertFalse(errors)
        bp, errors = models.fit_all(series * 100)
        self.assertFalse(errors)
        for model, fit in fits.items():
            for key, value in fit.items():
                factor = {"mu": 100, "c": 100, "sigma": 100, "a": 1e-4, "v": 1e4}.get(key, 1)
                np.testing.assert_allclose(bp[model][key], value * factor, rtol=1e-5)
        table = diag.buckets(series)
        axes = []
        for model, fit in fits.items():
            charts = list(diag.estimates(series, table, False, model, fits))
            axes.append([chart["yAxis"] for chart, _ in charts])
            for i, (chart, _) in enumerate(charts):
                x, curve = np.array(chart["series"][1]["data"]).T
                np.testing.assert_allclose(x[[0, -1]], [series.iloc[:-1].min(), series.iloc[:-1].max()])
                if model == 1:
                    expected = models.moments(fit, x)
                else:
                    z = fit["mu"] - x
                    expected = (fit["k"]*z + fit.get("a", 0)*z**3,
                                np.sqrt(fit["sigma"]**2 + fit.get("q", 0)*(x-fit.get("c", 0))**2))
                np.testing.assert_allclose(curve, expected[i])
                self.assertLessEqual(chart["yAxis"]["min"], min(curve))
                self.assertGreaterEqual(chart["yAxis"]["max"], max(curve))
        self.assertTrue(all(axis == axes[0] for axis in axes))
        # Independent profile-likelihood estimates on the same 2023 observations.
        np.testing.assert_allclose([fits[4][p] for p in ("mu", "k", "a", "sigma", "q", "c")],
                                   [-.59153602, .013837107, .18128595, .052234034, .008461926, -.47628027],
                                   rtol=1e-5)
        step = models.pmle_moments(fits[4], x)
        for periods in data.FREQUENCIES.values():
            annual = models.annualize(fits[4], periods)
            m, s = models.pmle_moments(annual, x)
            np.testing.assert_allclose((m/periods, s/np.sqrt(periods)), step)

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

    def test_fit_precision_and_navigation(self):
        app = self.app
        self.assertIsNone(app.selectbox(key="frequency").value)
        click(app, "estimation")
        self.assertTrue(app.button(key="estimate").disabled)
        self.assertEqual(len(app.echarts_chart), 2)
        click(app, "sources")
        select(app, "Data frequency", "Daily")
        with (patch.object(models, "fit_ou", wraps=models.fit_ou) as ou,
              patch.object(models, "fit_pmle", wraps=models.fit_pmle) as pmle,
              patch.object(models, "precision", wraps=models.precision) as simulate):
            click(app, "precision")
            self.assertTrue(app.info)
            click(app, "diagnostics")
            empirical = list(map(plotted, app.echarts_chart))
            click(app, "estimation")
            ou.assert_not_called()
            pmle.assert_not_called()
            click(app, "estimate")
            self.assertIsNone(app.selectbox[0].value)
            self.assertFalse(app.dataframe)
            self.assertEqual([call.args[1] for call in pmle.call_args_list], [2, 3, 4])
            select(app, "Select model", 2)
            self.assertIn("Failed", app.selectbox[0].options[1])
            self.assertFalse(app.dataframe)
            select(app, "Select model", 1)
            self.assertTrue(app.latex)
            observed = app.dataframe[0].value.Estimate
            for chart, points in zip(app.echarts_chart, empirical):
                pd.testing.assert_frame_equal(plotted(chart), points)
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
            click(app, "estimation")
            select(app, "Select model", 3)
            self.assertNotIn("half_life", app.dataframe[0].value.index)
            click(app, "precision")
            self.assertFalse(app.number_input or app.echarts_chart)
            click(app, "diagnostics")
            app.number_input[0].set_value(3).run()
            click(app, "estimation")
            select(app, "Select model", 1)
            pd.testing.assert_series_equal(observed, app.dataframe[0].value.Estimate)
            click(app, "precision")
            self.assertTrue(app.echarts_chart)
            app.number_input[0].set_value(2).run()
            self.assertFalse(app.dataframe or app.echarts_chart)
            ou.assert_called_once()
            self.assertEqual(pmle.call_count, 3)
            simulate.assert_called_once()
            click(app, "run")
            self.assertTrue(app.info)
            self.assertFalse(app.dataframe or app.echarts_chart)
            click(app, "sources")
            select(app, "Data frequency", "Weekly")
            self.assertNotIn("simulation", app.session_state)
            self.assertNotIn("results", app.session_state)
            click(app, "estimation")
            click(app, "estimate")
            weekly = app.dataframe[0].value.Estimate
            np.testing.assert_allclose(weekly, observed * [1, 52/252, np.sqrt(52/252), 1, 252/52])

    def test_nonparametric_segments_follow_buckets(self):
        app = self.app
        click(app, "estimation")
        select(app, "Select model", "Nonparametric")
        self.assertNotIn("results", app.session_state)
        self.assertEqual(len(app.dataframe[0].value), 10)
        click(app, "diagnostics")
        app.number_input[0].set_value(6).run()
        click(app, "estimation")
        table = app.dataframe[0].value
        self.assertEqual(len(table), 6)
        for chart, field in zip(app.echarts_chart, ("Mean change", "Std. dev.")):
            rows = table.dropna(subset=[field])
            expected = [[[r["Lower bound"], r[field]], [r["Upper bound"], r[field]]] for _, r in rows.iterrows()]
            self.assertEqual([s["coords"] for s in chart.spec["series"][1]["data"]], expected)
        click(app, "precision")
        self.assertFalse(app.number_input)

    def test_inputs_and_failed_estimates_clear_results(self):
        app = self.app
        select(app, "Data frequency", "Daily")
        click(app, "estimation")
        select(app, "Select model", 1)
        click(app, "estimate")
        self.assertTrue(app.dataframe)
        click(app, "sources")
        select(app, "Unit X", "%")
        self.assertNotIn("results", app.session_state)
        select(app, "Data frequency", "Weekly")
        click(app, "estimation")
        click(app, "estimate")
        self.assertIn("percentage points", app.dataframe[0].value.Unit["sigma"])
        click(app, "sources")
        app.date_input[0].set_value((date(2024, 1, 2), date(2024, 1, 5))).run()
        self.assertNotIn("results", app.session_state)
        select(app, "Data frequency", "Daily")
        click(app, "estimation")
        click(app, "estimate")
        self.assertIn("four", app.session_state["results"][1][1])
        self.assertEqual(len(app.echarts_chart), 2)
        self.assertFalse(app.dataframe)
        click(app, "sources")
        app.date_input[0].set_value(()).run()
        select(app, "Data frequency", "Daily")
        click(app, "estimation")
        click(app, "estimate")
        self.assertTrue(app.dataframe)
        self.raw = self.raw.replace(b"05,4", b"05,5")
        app.run()
        self.assertFalse(app.dataframe)
        self.assertNotIn("results", app.session_state)
