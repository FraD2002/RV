import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.datasets import danish_data, macrodata

import data
import main
import models
import spread
from data import load_pair
import mean_reversion as mr
from models import OU, CUBIC, QUADRATIC, EMPIRICAL, Model, moments
from strategy import execution, horizon_risk


DANISH = danish_data.load_pandas().data
TREASURY = "US_Treasury_2000-2025.csv"
BOOK = Model(OU, 1/365, dict(kappa=16.5, mu=1.046, sigma=28.25))


class NumericalChecks(unittest.TestCase):
    def setUp(self):
        macro = macrodata.load_pandas().data
        macro.index = pd.PeriodIndex.from_fields(year=macro.year.astype(int), quarter=macro.quarter.astype(int),
                                                 freq="Q").to_timestamp()
        self.rates = macro[["infl", "realint"]]
        self.study = main.run_diagnostics(self.rates, "infl", "realint", "percent", idea="curve")
        self.s = self.study["spread"]
        self.addCleanup(plt.close, "all")

    def test_calendar_and_starting_buckets(self):
        s = self.s
        self.assertRaises(ValueError, mr.buckets, s.drop(s.index[2]))
        x, y = s.to_numpy()[:-1], np.diff(s)
        mid = np.median(x)
        table = mr.buckets(s, [x.min(), mid, x.max()], dt=.25)
        self.assertEqual(table["size"].sum(), len(y))
        self.assertAlmostEqual(table.drift.iloc[0], y[x <= mid].mean()/.25)
        self.assertAlmostEqual(table.diffusion.iloc[0], y[x <= mid].std(ddof=1)/.5)
        changes, variance = mr.mixture_moments(x, y, np.ones_like(y), table)
        self.assertAlmostEqual(changes[0], y[x <= mid].mean())
        self.assertAlmostEqual(variance[0], 1+y[x <= mid].var())
        sparse = mr.buckets(s, 100)
        self.assertTrue(sparse.loc[sparse["size"] < 2, "diffusion"].isna().all())
        self.assertTrue(sparse.loc[sparse["size"] == 0, "drift"].isna().all())

    def test_clocks_and_horizons(self):
        self.assertEqual(main.time_step(pd.to_datetime(["2025-01-03", "2025-01-06", "2025-01-07"]), 252), 1/252)
        self.assertRaises(ValueError, main.time_step, self.s.index, 365)
        self.assertEqual(main.time_step(self.s.index, 4), .25)
        self.assertEqual(main.time_step(pd.date_range("2020", periods=5), 365), 1/365)
        self.assertEqual(list(main.horizons(252).values()), [5, 10, 21, 42, 63, 126, 189, 252])
        self.assertEqual(list(main.horizons(365).values()), [7, 14, 30, 61, 91, 183, 274, 365])
        for steps in ([], [1, 1], [1.5], [0], [3000]):
            self.assertRaises(ValueError, main.horizons, None, steps)

    def test_exact_ou_optimum(self):
        values = self.s.to_numpy()
        x, y = values[:-1], values[1:]
        a, r = np.linalg.lstsq(np.column_stack((np.ones(len(x)), x)), y, rcond=None)[0]
        variance = np.mean((y-a-r*x)**2)
        expected = [-np.log(r), a/(1-r), np.sqrt(-2*np.log(r)*variance/(1-r*r))]
        fitted = mr.fit(self.s, OU)
        np.testing.assert_allclose(list(fitted.params.values()), expected, rtol=1e-11)
        mean, var = moments(fitted, y[-1])
        np.testing.assert_allclose([mean, np.sqrt(var)], [482.71319, 454.21453], atol=.0001)
        for levels in ([0, 1, 0, 1, 2, 0], [1, 2, 4, 9], [0, 1, 2, 3], [1, 1, 1, 2]):
            self.assertRaises(ValueError, models.fit_parametric, levels, OU, 1.)

    def test_nonlinear_fit_and_refinement(self):
        for kind in (QUADRATIC, CUBIC):
            fitted = mr.fit(self.s, kind)
            annual = mr.fit(self.s, kind, .25)
            mean, var = moments(fitted, self.s.iloc[:-1])
            expected = norm.logpdf(self.s.iloc[1:], mean, np.sqrt(var)).sum()
            self.assertAlmostEqual(models.log_likelihood(self.s, fitted), expected)
            np.testing.assert_allclose(moments(annual, self.s.iloc[:-1]), (mean, var))
            paths = mr.simulate(fitted, self.s.iloc[-1], 15, 500)
            np.testing.assert_allclose(paths, mr.simulate(annual, self.s.iloc[-1], 15, 500))
            self.assertEqual(paths.shape, (500, 16))
            self.assertIn("step", mr.refinement(fitted, paths))
        cubic = Model(CUBIC, .25, dict(mu=1., kappa=0., c=.5, sigma=2.))
        x = np.array([1., 1e15, -1e15])
        flow = models.advance(cubic, x, np.zeros(3), .25)
        np.testing.assert_allclose(flow, [1., 3., -1.])
        heavy = Model(QUADRATIC, 1., dict(mu=0., kappa=.2, sigma0=1., q=.4, m=2.))
        self.assertIsNone(mr.stationary(heavy, self.s)[0])
        self.assertRaises(ValueError, Model, CUBIC, 1., dict(mu=0., kappa=0., c=0., sigma=1.))

    def test_empirical_open_tails_and_reassignment(self):
        model = Model(EMPIRICAL, .25, {}, np.array([-3., -1., 1., 3.]), np.array([8., 1., -8.]),
                      np.array([.5, 2., 1.]))
        assert model.drift is not None and model.diffusion is not None
        paths = mr.simulate(model, -3.1, 8, 200, seed=3)
        shocks = np.random.default_rng(3).standard_normal((8, 200))
        for t, z in enumerate(shocks):
            x = paths[:, t]
            i = np.where(x <= -1, 0, np.where(x <= 1, 1, 2))
            np.testing.assert_allclose(paths[:, t+1], x+.25*model.drift[i]+.5*model.diffusion[i]*z)
        table = horizon_risk(model, paths, {"8": 8})
        self.assertEqual(table.loc["8", "P(left range)"], 1.)
        self.assertNotIn("P(loss)", table)
        self.assertRaises(ValueError, mr.simulate, model, 0., 8, substeps=2)
        self.assertRaisesRegex(ValueError, "30 changes", mr.fit, self.s.iloc[:80], EMPIRICAL)
        constant_moves = pd.Series(np.tile([0., 1., 2.], 40))
        self.assertRaisesRegex(ValueError, "positive", mr.fit, constant_moves, EMPIRICAL)

    def test_chronological_check_uses_only_training_data(self):
        cut = 4*(len(self.s)-1)//5
        changed = self.s.copy()
        changed.iloc[cut+1:] *= 10
        with patch("mean_reversion.fit", wraps=mr.fit) as estimate:
            check = mr.chronological(changed, OU, 1., 10)
            pd.testing.assert_series_equal(estimate.call_args.args[0], self.s.iloc[:cut+1])
        model = mr.fit(self.s.iloc[:cut+1], OU)
        mean, var = moments(model, changed.to_numpy()[cut:-1])
        y = changed.to_numpy()[cut+1:]
        self.assertAlmostEqual(check["rmse"], np.sqrt(np.mean((y-mean)**2)))
        self.assertAlmostEqual(check["baseline"], np.sqrt(np.mean(np.diff(changed.iloc[cut:])**2)))
        np.testing.assert_allclose(check["errors"], (y-mean)/np.sqrt(var))
        self.assertTrue(check["errors"].index.equals(self.s.index[cut+1:]))
        self.assertGreater(check["outside"], 0)

    def test_approval_regrouping_and_path_extension(self):
        study = self.study
        main.fit_model(study, OU)
        self.assertRaises(ValueError, main.scenarios, study, 5)
        main.accept(study)
        fitted = study["fit"]
        paths = main.scenarios(study, 5)
        with patch("mean_reversion.fit", side_effect=AssertionError), patch("mean_reversion.simulate", side_effect=AssertionError):
            main.regroup(study, 5)
            self.assertIs(study["fit"], fitted)
            self.assertIs(main.scenarios(study, 4), paths)
        extended = main.scenarios(study, 11)
        np.testing.assert_array_equal(extended[:, :6], paths)
        np.testing.assert_array_equal(extended, mr.simulate(fitted["model"], self.s.iloc[-1], 11))
        fitted["model"].params["mu"] += 1
        self.assertRaises(ValueError, main.accept, study)
        self.assertRaises(ValueError, main.scenarios, study, 5)
        with patch("mean_reversion.fit", side_effect=ValueError("Invalid fit")):
            main.fit_model(study, OU)
        self.assertEqual(study["error"], "Invalid fit")
        self.assertIsNone(study["fit"])
        self.assertNotIn("step_drift", study["empirical"])
        self.assertRaises(ValueError, main.accept, study)
        main.fit_model(study, OU)
        self.s.attrs["unit"] = "points"
        self.assertRaises(ValueError, main.accept, study)

    def test_refits_and_failures(self):
        model = mr.fit(self.s, OU)
        frame, failed = mr.bootstrap(self.s, model, 60)
        self.assertEqual(frame.Valid.iloc[0], 60-failed)
        self.assertGreater(frame.SE.min(), 0)
        with patch("mean_reversion.fit_parametric", side_effect=ValueError):
            frame, failed = mr.bootstrap(self.s, model, 5)
        self.assertEqual(failed, 5)
        self.assertTrue(frame.SE.isna().all())

    def test_book_forecast_and_crossings(self):
        # Published parameters, exact daily monitoring and no tuning. Original Bloomberg data are not supplied.
        start = 12.35
        self.assertAlmostEqual(np.log(2)/BOOK.params["kappa"]/BOOK.dt, 15.33, places=2)
        paths = mr.simulate(BOOK, start, 10, 100000)
        risk = horizon_risk(BOOK, paths, {"1W": 7}, -1, 365).iloc[0]
        self.assertAlmostEqual(risk["P(loss)"], .1813, places=4)
        self.assertAlmostEqual(risk.Sharpe, .911, places=3)
        self.assertAlmostEqual(risk.Annualized, risk.Sharpe*np.sqrt(365/7))
        # The text says below 1% at three months. The exact law gives 1.19%.
        annual = mr.simulate(BOOK, start, 365, 100)
        table = horizon_risk(BOOK, annual, main.horizons(365), -1, 365)
        self.assertAlmostEqual(table.loc["3M", "P(above)"], .0119, places=4)
        reference, _ = mr.stationary(BOOK, self.s)
        chart = mr.forecasts(BOOK, annual, main.horizons(365), reference, "bp/√year")
        lines = chart.axes[0].lines
        self.assertEqual([line.get_label() for line in lines[:-1]], [*main.horizons(365), "Stationary"])
        np.testing.assert_allclose(lines[-1].get_xdata(), start)
        for line in lines[:-1]:
            self.assertAlmostEqual(np.trapezoid(line.get_ydata(), line.get_xdata()), 1, places=3)
        hits = {key: mr.passage(paths, level) for key, level in [("Target", 7), ("Mean", 1.046), ("Stop", 16.35)]}
        table = mr.passage_table(hits, 10, (5, 10))
        # The book reports 45.1% for the target. The source of the difference is unknown.
        np.testing.assert_allclose(table.loc["10", ["Target", "Mean", "Stop"]], [.48405, .03819, .05783], atol=.006)
        self.assertAlmostEqual((paths[:, -1] <= 7).mean(), .372, delta=.006)
        self.assertAlmostEqual(table.loc["(5, 10]", "Target"], table.loc["10", "Target"]-table.loc["5", "Target"])
        mass = mr.hit_distribution(hits["Target"], 10)
        self.assertTrue((np.diff(mass.cumsum()) >= 0).all())
        self.assertAlmostEqual(mass.sum() + np.isinf(hits["Target"]).mean(), 1.)
        hits["Target"] = mr.passage(paths, 8.35)
        race = mr.passage_table(hits, 10, (5, 10)).loc["10"].iloc[-3:]
        self.assertAlmostEqual(race.sum(), 1.)
        np.testing.assert_allclose(race, [.64695, .0574, .29565], atol=.006)

    def test_realized_execution_levels_and_censoring(self):
        paths = np.array([[0., 2., 1.], [0., -3., 1.], [0., .2, .5]])
        target, stop = mr.passage(paths, 1.), mr.passage(paths, -1.)
        np.testing.assert_array_equal(mr.passage(paths, 0.), np.zeros(3))
        np.testing.assert_array_equal(target, [1, 2, np.inf])
        exits = {"Target": target, "Both": np.minimum(target, stop)}
        out = execution(paths, -1, exits, .1, .2)
        net = -np.array([2., -3., .5]) - .2*np.array([1, 1, 2]) - .2
        self.assertAlmostEqual(out.loc["Both", "Net change"], net.mean())
        self.assertAlmostEqual(out.loc["Both", "SD"], net.std(ddof=1))
        self.assertAlmostEqual(out.loc["Both", "P(loss)"], 2/3)


def select_quotes(app, names, unit):
    for i, name in enumerate(names):
        box = app.selectbox(key=f"leg_{i}")
        box.select_index(next(j for j, label in enumerate(box.options) if label.endswith(" · " + name))).run()
        app.selectbox(key=f"unit_{i}").select(unit).run()


def dashboard(test, rates=None, idea="curve"):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("app.py", default_timeout=90).run()

    def click(*labels):
        for label in labels:
            button = next(b for b in app.button if b.label == label)
            test.assertFalse(button.disabled)
            button.click().run()
            test.assertFalse(app.exception)

    if idea == "series":
        app.radio(key="input").set_value("Supplied series").run()
    if rates is not None:
        app.radio(key="mode").set_value("Upload files").run()
        app.file_uploader(key="uploads").upload("rates.csv", rates.to_csv(index_label="date").encode(), "text/csv").run()
        select_quotes(app, rates.columns, "percent")
        app.radio(key="clock").set_value("session").run()
        calendar = rates[[]].to_csv(index_label="date").encode()
        app.file_uploader(key="calendar_csv").upload("sessions.csv", calendar, "text/csv").run()
    return app, app.session_state, click


class WorkflowChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        macro = macrodata.load_pandas().data
        macro.index = pd.PeriodIndex.from_fields(year=macro.year.astype(int), quarter=macro.quarter.astype(int),
                                                 freq="Q").to_timestamp()
        cls.rates = macro[["infl", "realint"]]

    def tearDown(self):
        plt.close("all")

    def test_invalid_inputs(self):
        for idea, y, unit in [("curve", None, "bp"), ("curve", "infl", "bp"), ("series", "realint", "bp"),
                              ("curve", "missing", "percent"), ("swaption", "realint", "bp"),
                              ("swaption", "realint", ["bp/√year", "Black"]), ("curve", "realint", ["bp", "bp/√year"])]:
            with self.subTest(idea=idea, y=y, unit=unit):
                self.assertRaises(ValueError, main.run_diagnostics, self.rates, "infl", y, unit, idea=idea)
        bad = b"date,a\n2025-01-03,1\nwrong,2\n2025-01-07,3"
        self.assertRaisesRegex(ValueError, "invalid dates", main.run_diagnostics, bad, "a", unit="bp", idea="series")
        self.assertRaisesRegex(ValueError, "unit", main.run_diagnostics, self.rates, "infl", idea="series")
        missing = self.rates.drop(self.rates.index[2])
        self.assertRaisesRegex(ValueError, "missing", main.run_diagnostics, missing, "infl", idea="series",
                               sessions=self.rates.index, unit="percent")

    def test_cli_and_dashboard(self):
        with patch("streamlit.pyplot"), patch("main.plt.show"), TemporaryDirectory() as tmp:
            for idea, columns in [("curve", ["infl", "realint"]), ("series", ["infl"])]:
                raw = self.rates[columns]
                path = Path(tmp)/"quotes.csv"
                raw.to_csv(path, index_label="date")
                app, state, click = dashboard(self, raw, idea)
                click("Analyze")
                self.assertEqual(len(app.subheader), 5 if idea == "curve" else 4)
                self.assertEqual(app.subheader[0].value[:4], "2.17" if idea == "curve" else "2.18")
                self.assertIsNone(app.selectbox(key="model").value)
                with patch("sys.stdout", new_callable=StringIO) as out, patch("mean_reversion.diagnostic_figure", wraps=mr.diagnostic_figure) as draw:
                    main.main([str(path), *columns, "--unit", "percent", "--idea", idea])
                    self.assertIn(state["study"]["spread"].name, out.getvalue())
                    pd.testing.assert_frame_equal(draw.call_args.args[0], state["study"]["empirical"])
                self.assertFalse(app.error)

    def test_declared_units_and_short_samples(self):
        sample = self.rates[["infl"]]
        for unit in ["percent", "points", "bp/√year"]:
            result = main.run_diagnostics(sample, "infl", unit=unit, idea="series")
            self.assertEqual(result["spread"].attrs["unit"], unit)
            pd.testing.assert_series_equal(result["spread"], sample.infl.rename_axis("date"), check_freq=False)
        quoted = pd.DataFrame(dict(percent=[4.18], decimal=[.0418], bp=[418]), index=sample.index[:1])
        for name in quoted:
            single = main.run_diagnostics(quoted, name, unit=name, idea="series", to_bp=True)
            self.assertAlmostEqual(single["spread"].iloc[-1], 418.)
        for length in (1, 2, 20):
            study = main.run_diagnostics(sample.iloc[:length]*0, "infl", unit="points", idea="series")
            s = study["spread"]
            figures = list(spread.history(s))
            if length > 1:
                self.assertEqual(study["empirical"]["size"].sum(), length-1)
                figures.extend(mr.diagnostic_figure(study["empirical"], s, 1.))
            for _, fig, _ in figures:
                fig.canvas.draw()
            for kind in models.CHOICES:
                main.fit_model(study, kind)
                self.assertTrue(study["error"])
                self.assertIsNone(study["fit"])

    def test_split_file_dashboard_and_failed_replacement(self):
        with patch("streamlit.pyplot"):
            app, state, click = dashboard(self)
            app.radio(key="mode").set_value("Upload files").run()
            files = [(f"{name}.csv", self.rates[name].to_csv(index_label="date").encode(), "text/csv")
                     for name in self.rates]
            app.file_uploader(key="uploads").set_value(files).run()
            select_quotes(app, self.rates.columns, "percent")
            click("Analyze")
            app.selectbox(key="model").select(OU).run()
            click("Use this model")
            study = state["study"]
            self.assertEqual([e.value[:4] for e in app.subheader], [f"2.{i}" for i in range(17, 25)])
            with patch("mean_reversion.fit", side_effect=AssertionError), patch("mean_reversion.simulate", side_effect=AssertionError):
                paths = study["fit"]["paths"]
                app.number_input(key="target").set_value(-200.).run()
                app.number_input(key="bins").set_value(7).run()
                app.radio(key="direction").set_value("Long spread").run()
                self.assertIs(study["fit"]["paths"], paths)
                self.assertFalse(app.exception)
            app.selectbox(key="model").select(EMPIRICAL).run()
            self.assertTrue(study["error"])
            self.assertIsNone(study["fit"])
            self.assertEqual(len(app.subheader), 5)
            app.selectbox(key="model").select(OU).run()
            self.assertFalse(study["fit"]["approved"])
            app.selectbox(key="annual").select_index(5).run()
            self.assertNotIn("study", state)
            self.assertFalse(app.exception)

    def treasury(self):
        if TREASURY not in data.local_files():
            self.skipTest("Local Treasury CSV unavailable")
        return main.run_diagnostics(data.RAW_DIR/TREASURY, "DGS10", "DGS2", "percent", idea="curve")

    def test_treasury_and_second_curve(self):
        study = self.treasury()
        s, table = study["spread"], study["empirical"]
        self.assertEqual((len(s), table["size"].sum()), (6502, 6501))
        self.assertEqual(s.index[-1], pd.Timestamp("2025-12-31"))
        np.testing.assert_allclose(s.iloc[[0, -1]], [20., 71.])
        self.assertIn("4.18% − 3.47% = +71 bp", study["latest"])
        self.assertAlmostEqual(study["quotes"].corr().iloc[0, 1], .8424, places=4)
        here = table.loc[(table.left < s.iloc[-1]) & (s.iloc[-1] <= table.right)].iloc[0]
        np.testing.assert_allclose(here[["size", "drift", "diffusion"]], [726, -.197, 3.274], atol=.0005)
        main.fit_model(study, OU)
        fitted = study["fit"]["model"]
        self.assertAlmostEqual(fitted.params["mu"], 115.29, places=2)
        self.assertAlmostEqual(np.log(2)/fitted.params["kappa"], 803.57, places=2)
        self.assertAlmostEqual(float(moments(fitted, 71., 21)[0]), 71.795, places=3)
        quotes = pd.read_csv(data.RAW_DIR/TREASURY, index_col="date", parse_dates=True)
        left = quotes.DGS7.to_csv().encode()
        right = quotes.DGS3MO.to_csv().encode()
        split = main.run_diagnostics(left, "DGS7", "DGS3MO", "percent", y_source=right, idea="curve")
        expected = (quotes.DGS7-quotes.DGS3MO).dropna()*100
        np.testing.assert_allclose(split["spread"], expected, atol=1e-10)
        self.assertLess(split["spread"].min(), 0)
        self.assertAlmostEqual(split["spread"].iloc[-1], 27.)

    def test_treasury_empirical_model(self):
        study = self.treasury()
        s = study["spread"]
        main.fit_model(study, EMPIRICAL)
        model = study["fit"]["model"]
        table = study["empirical"]
        self.assertEqual(len(table), 10)
        np.testing.assert_allclose(table.drift, table.step_drift, atol=1e-12)
        np.testing.assert_allclose(table.diffusion, table.step_diffusion)
        main.accept(study)
        result = mr.simulate(model, 71., 21, 20000)
        self.assertAlmostEqual(result[:, -1].mean(), 67.36, delta=3*result[:, -1].std()/np.sqrt(len(result)))
        annual = mr.fit(s, EMPIRICAL, 1/252)
        np.testing.assert_allclose(result, mr.simulate(annual, 71., 21, 20000))
        frame, failed = mr.bootstrap(s, model, 45)
        self.assertEqual(len(frame), 20)
        self.assertLess(failed, 45)
        self.assertTrue(frame.loc[frame.Valid < 40, "SE"].isna().all())
        main.regroup(study, 50)
        self.assertLess(len(study["empirical"]), 50)
        self.assertIsNot(study["fit"]["model"], model)
        self.assertFalse(study["fit"]["approved"])
        self.assertNotIn("paths", study["fit"])

    def test_treasury_dashboard_charts(self):
        expected = self.treasury()
        with patch("streamlit.pyplot") as draw:
            app, state, click = dashboard(self)
            app.multiselect(key="library").select(TREASURY).run()
            select_quotes(app, ["DGS10", "DGS2"], "percent")
            self.assertIn("4.18% − 3.47% = +71 bp", app.text[0].value)
            click("Analyze")
            pd.testing.assert_series_equal(state["study"]["spread"], expected["spread"])
            self.assertEqual(draw.call_count, 5)
            app.selectbox(key="model").select(OU).run()
            draw.reset_mock()
            click("Use this model")
            self.assertFalse(app.error)
            charts = [call.args[0] for call in draw.call_args_list]
            self.assertEqual([e.value[:4] for e in app.subheader], [f"2.{i}" for i in range(17, 25)])
            self.assertEqual(len(charts), 8)
            s = expected["spread"]
            self.assertTrue(any("Pearson" in e.value and "0.8424" in e.value for e in app.caption))
            for i in range(2):
                np.testing.assert_allclose(charts[0].axes[0].lines[i].get_ydata(), expected["quotes"].iloc[:, i])
            np.testing.assert_allclose(charts[1].axes[0].lines[0].get_ydata(), s)
            np.testing.assert_allclose(charts[2].axes[0].lines[0].get_ydata(), np.diff(s))
            for i, col in [(3, "drift"), (4, "diffusion")]:
                points = charts[i].axes[0].containers[0].lines[0]
                self.assertEqual(points.get_linestyle(), "None")
                np.testing.assert_allclose(points.get_xdata(orig=False), expected["empirical"].index)
                np.testing.assert_allclose(points.get_ydata(orig=False), expected["empirical"][col])
            self.assertEqual(sum(bar.get_height() for bar in charts[4].axes[1].patches), 6501)
            fit = state["study"]["fit"]
            for fig, level in zip(charts[-2:], [state["target"], fit["mean"]]):
                path_mass = mr.hit_distribution(mr.passage(fit["paths"], level), 252)
                heights = [segment[-1, 1] for segment in fig.axes[0].collections[0].get_segments()]
                np.testing.assert_allclose(heights, path_mass)
            for fig in charts:
                fig.set_size_inches(4., fig.get_figheight())
                fig.set_dpi(80)
                canvas = FigureCanvasAgg(fig)
                canvas.draw()
                for ax in fig.axes:
                    bounds = ax.get_tightbbox(canvas.get_renderer())
                    self.assertGreaterEqual(bounds.x0, 0)
                    self.assertLessEqual(bounds.x1, 320)
            self.assertFalse(plt.get_fignums())


class ImportChecks(unittest.TestCase):
    def test_weekend_and_missing_weekday(self):
        # A small calendar fixture with one absent Tuesday.
        raw = b"date,x,y\n2025-01-03,1,2\n2025-01-06,2,4\n2025-01-08,4,5\n2025-01-09,5,7"
        dates = pd.bdate_range("2025-01-03", "2025-01-09")
        pair, report = load_pair(raw, "x", "y", sessions=dates, return_report=True)
        self.assertEqual(report["expected_count"], 5)
        self.assertEqual(report["absent from both"], [pd.Timestamp("2025-01-07")])
        self.assertEqual(report["gaps"].iloc[0], 3)
        self.assertRaises(ValueError, data.check_grid, pair)
        calendar = load_pair(raw, "x", "y", sessions=pair.index)
        common = load_pair(raw, "x", "y", clock="common", confirmed=True)
        self.assertEqual(len(common), 4)
        pd.testing.assert_frame_equal(load_pair(raw, "x", "y"), common)
        pd.testing.assert_frame_equal(common, calendar)

    def test_irregular_gaps_are_not_a_frequency_test(self):
        dates = pd.bdate_range("2025-01-06", periods=10)
        report = {"issues": []}
        data._check_frequency([dates, dates[[0, 1, 3, 5, 8, 9]]], report)
        self.assertIn("warning", report)
        self.assertFalse(report["issues"])

    def test_raw_exports(self):
        raw = 'metadata\n13/02/2025;1,20;2,30\n14/02/2025;0;-1,25'.encode("utf-8-sig")
        file = data.parse_csv(raw, skip=1)
        self.assertEqual(list(file.labels.values()), ["Series 1", "Series 2"])
        self.assertEqual(file.dates.iloc[0], pd.Timestamp("2025-02-13"))
        np.testing.assert_allclose(file.values, [[1.2, 2.3], [0, -1.25]])
        quoted = 'Café|Date|Café\n"1,234.50"|12/23/2020|0'.encode("cp1252")
        file = data.parse_csv(quoted, encoding="cp1252")
        self.assertEqual(file.values.iloc[0, 0], 1234.5)
        self.assertEqual(file.settings["date_column"], 1)
        self.assertEqual(len(set(file.labels.values())), 2)
        ambiguous = b'date,a,b\n03/04/2025,"1,234",3'
        self.assertEqual(set(data.parse_csv(ambiguous).issues), {0, 1})
        self.assertRaisesRegex(ValueError, "Ambiguous", load_pair, ambiguous, "a", "b", return_report=True)
        chosen = data.parse_csv(ambiguous, date_format="Month first", thousands=",")
        self.assertEqual(chosen.values.iloc[0, 0], 1234.)
        self.assertEqual(chosen.dates.iloc[0], pd.Timestamp("2025-03-04"))
        self.assertRaises(ValueError, data.read_calendar, b"date\n2025-01-02\n2025-01-02")

    def test_union_before_calendar(self):
        x = b"date\ta\n2025-01-01\t0\n2025-01-02\t1\n2025-01-02\t-2\n2025-01-03\tNA\n2025-01-06\tinf\n2025-01-08\t3\n"
        y = b"date,b\n2025-01-08,1\n2025-01-06,bad\n2025-01-03,2\n2025-01-02,0.12\n"
        dates = pd.bdate_range("2025-01-01", "2025-01-08")
        pair, report = load_pair(x, "a", "b", ("percent", "decimal"), dates, y_source=y, return_report=True)
        self.assertEqual(report["counts"], {"both": 2, "only X": 0, "only Y": 1, "neither": 1})
        self.assertEqual(report["absent from both"], [pd.Timestamp("2025-01-07")])
        self.assertEqual(len(report["earlier rows excluded"]), 1)
        np.testing.assert_allclose(pair.iloc[0], [-200, 1200])
        self.assertEqual(set(report["details"].Reason), {"Infinite quote", "Missing quote",
                                                        "Malformed quote", "Conflicting duplicate"})
        self.assertEqual(report["details"].query("Reason == 'Conflicting duplicate'").Row.iloc[0], 3)
        self.assertRaises(ValueError, load_pair, x, "a", "a", y_source=x)
        disjoint = b"date,b\n2023-02-03,3"
        empty, report = load_pair(x, "a", "b", y_source=disjoint, return_report=True)
        self.assertTrue(empty.empty)
        self.assertIn("No overlap", report["issues"][0])

    def test_split_sources_and_clock(self):
        rates = DANISH[["ibo", "ide"]]
        combined = rates.to_csv(index_label="date").encode()
        left = rates.ibo.to_csv(index_label="date").encode()
        right = rates.ide.iloc[::-1].to_csv(index_label="date").encode()
        expected = load_pair(combined, "ibo", "ide", "decimal", rates.index)
        pair = load_pair(left, "ibo", "ide", "decimal", rates.index, y_source=right)
        pd.testing.assert_frame_equal(pair, expected)
        self.assertRaisesRegex(ValueError, "confirm", load_pair, combined, "ibo", "ide", clock="common", confirmed=False)
        joint = load_pair(combined, "ibo", "ide", "decimal", clock="common", confirmed=True)
        pd.testing.assert_frame_equal(joint, pair)
        data.check_grid(joint)
        self.assertRaises(ValueError, data.check_grid, joint.drop(joint.index[5]))
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            load_pair(rates, "ibo", "ide", y_source=rates.iloc[::4], clock="common", confirmed=True)

    def test_local_refresh_and_upload_parity(self):
        raw = DANISH[["ibo", "ide"]]
        original = raw.to_csv(index_label="date").encode()
        calendar = raw[[]].to_csv(index_label="date").encode()
        with TemporaryDirectory() as tmp, patch.object(data, "RAW_DIR", Path(tmp) / "raw"), patch("streamlit.pyplot"):
            root = data.RAW_DIR
            self.assertEqual(data.local_files(), [])
            root.mkdir()
            self.assertEqual(data.local_files(), [])
            self.assertRaises(ValueError, data.read_local, "../prices.csv")
            path = root / "rates.csv"
            path.write_bytes(original)
            app, state, click = dashboard(self)
            self.assertEqual(app.radio(key="mode").value, "Local data")
            app.multiselect(key="library").select(path.name).run()
            select_quotes(app, raw.columns, "decimal")
            app.radio(key="clock").set_value("session").run()
            app.file_uploader(key="calendar_csv").upload("dates.csv", calendar, "text/csv").run()
            click("Analyze")
            local = state["study"]
            counts = state["prepared"]["sample"][1]["counts"]
            self.assertEqual(path.read_bytes(), original)
            other = root / "short.csv"
            other.write_bytes(raw.iloc[1:].to_csv(index_label="date").encode())
            with patch("main.construct_spread") as study:
                click("Refresh data")
                app.multiselect(key="library").select(other.name).run()
                self.assertIs(state["study"], local)
                other.write_bytes(b"bad")
                click("Refresh data")
                self.assertIs(state["study"], local)
                path.write_bytes(original + b"\n")
                click("Refresh data")
                self.assertNotIn("study", state)
                path.unlink()
                click("Refresh data")
                self.assertNotIn(path.name, app.multiselect(key="library").options)
                study.assert_not_called()
            app.radio(key="mode").set_value("Upload files").run()
            app.file_uploader(key="uploads").upload(path.name, original, "text/csv").run()
            select_quotes(app, raw.columns, "decimal")
            click("Analyze")
            uploaded = state["study"]
            pd.testing.assert_series_equal(uploaded["spread"], local["spread"])
            self.assertEqual(state["prepared"]["sample"][1]["counts"], counts)
            pd.testing.assert_frame_equal(uploaded["empirical"], local["empirical"])
            app.radio(key="mode").set_value("Local data").run()
            self.assertNotIn("study", state)
            self.assertEqual(list(root.iterdir()), [other])
