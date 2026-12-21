import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import lognorm, norm
from statsmodels.datasets import danish_data, macrodata

import main
from data import load_pair
from mean_reversion import SDE, bootstrap, buckets, fit, passage, simulate
from spread import curve
from strategy import execute_paths, horizon_risk


class ChapterTwoChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rates = danish_data.load_pandas().data
        calendar = pd.date_range(rates.index[0], rates.index[-1], freq="QS")
        cls.pair = load_pair(rates, "ibo", "ide", "decimal", calendar)

    def test_calendar_and_starting_buckets(self):
        spread = curve(self.pair)
        with self.assertRaises(ValueError):
            buckets(spread.drop(spread.index[2]))
        x = spread.to_numpy()
        mid = np.median(x[:-1])
        table = buckets(spread, [x.min(), mid, x.max()], dt=.25)
        changes = np.diff(x)[x[:-1] <= mid]
        self.assertEqual(table["size"].sum(), len(x)-1)
        self.assertAlmostEqual(table.drift.iloc[0], changes.mean()/.25)
        self.assertAlmostEqual(table.diffusion.iloc[0], changes.std(ddof=1)/.5)

    def test_exact_and_local_likelihoods(self):
        # A non-Gaussian transition with a known conditional MLE.
        s = self.pair.ibo

        def law(x, h, p):
            return lognorm(.2*np.sqrt(h), scale=x*np.exp((p["rate"]-.02)*h))

        for transition, expected in [(law, np.log(s).diff().mean()/.25 + .02),
                                     (None, s.pct_change().mean()/.25)]:
            spec = SDE(lambda x, p: p["rate"]*x, lambda x, p: .2*x,
                       {"rate": 0.}, dt=.25, transition=transition)
            model = fit(s, spec)
            self.assertAlmostEqual(model.params["rate"], expected, places=5)
            summary, discarded = bootstrap(s, model, count=5, seed=10)
            self.assertEqual(discarded, 0)
            self.assertGreater(summary.loc["rate", "se"], 0)

    def test_book_and_time_step(self):
        # Chapter 2, EUR minus GBP 5Y5Y. Parameters use years.
        def law(x, h, p):
            decay = np.exp(-16.5*h)
            return norm(1.046 + (x-1.046)*decay, 28.25*np.sqrt((1-decay**2)/33))

        model = SDE(lambda x, p: 16.5*(1.046-x), lambda x, p: 28.25, {}, 1/365, law)
        risk = horizon_risk(model, 12.35, [7], quantity=-1).iloc[0]
        self.assertAlmostEqual(risk.sharpe, .91, delta=.002)
        self.assertAlmostEqual(norm.cdf(-risk.sharpe), .181, delta=.001)
        numerical = SDE(model.drift, model.diffusion, {}, dt=model.dt)
        for spec in (model, numerical):
            paths = simulate(spec, 12.35, 7, count=50000, seed=42, substeps=4)
            self.assertAlmostEqual(paths[:, -1].mean(), 12.35-risk.net, delta=.06)
            self.assertAlmostEqual(paths[:, -1].std(), risk.sd, delta=.06)

    def test_crossings_and_execution(self):
        # Hand-calculated path arithmetic for delayed fills, scaling and censoring.
        paths = np.array([[2, 2.2, 2.6, 2.4, 1.8, 1, .8], [2]*7])
        np.testing.assert_equal(passage(paths, 1, dt=.25), [1.25, np.inf])
        for sign in (-1, 1):
            trades = execute_paths(sign*paths, 0., scale=2.5, cost=.1)
            self.assertEqual(list(trades.reason), ["target", "time"])
            np.testing.assert_allclose(trades.turnover, [2, 1])
            np.testing.assert_allclose(trades.net, [.8, -.1])


class WorkflowChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = macrodata.load_pandas().data
        data.index = pd.PeriodIndex.from_fields(year=data.year.astype(int), quarter=data.quarter.astype(int),
                                                freq="Q").to_timestamp()
        cls.rates = data[["infl", "realint"]]

    def test_short_charts_and_missing_session(self):
        data = danish_data.load_pandas().data
        quarterly = data.index
        screen = main.run_diagnostics(data, "ibo", "ide", "decimal", quarterly)
        self.assertEqual(screen["decision"], "Review")
        charts, errors = main.screening_charts(screen)
        self.assertFalse(errors)
        for key in ("X", "Y", "pair"):
            self.addCleanup(plt.close, charts[key])
            charts[key].canvas.draw()
        self.assertTrue(np.isfinite(charts["pair"].axes[0].lines[0].get_ydata()).any())
        incomplete = main.run_diagnostics(data.iloc[1:], "ibo", "ide", "decimal", quarterly)
        self.assertEqual(incomplete["report"]["missing sessions"], [quarterly[0]])
        self.assertIsNone(incomplete["empirical"])

    def test_stage_order(self):
        spec = main.SDE(lambda x, p: p["b"], lambda x, p: 500., {"b": 0.})
        for decision in ("Review", "Reject"):
            with patch("main.construct_spread", return_value={"decision": decision}) as construct:
                screen = main.run_diagnostics(self.rates, "infl", "realint", "percent", self.rates.index)
            construct.assert_called_once()
            self.assertIsNone(screen["empirical"])
            with self.assertRaises(ValueError):
                main.fit_model(screen, spec)
        screen = main.run_diagnostics(self.rates, "infl", "realint", "percent", self.rates.index)
        self.addCleanup(plt.close, screen["figure"])
        self.assertEqual(screen["decision"], "Proceed")
        with self.assertRaises(ValueError):
            main.fit_model(screen, None)
        fitted = main.fit_model(screen, spec)
        self.addCleanup(plt.close, fitted["figure"])
        with self.assertRaises(ValueError):
            main.run_analysis(fitted, "forecast", horizons=[1])
        fitted["accepted"] = True
        result = main.run_analysis(fitted, "passage", steps=2, level=0., count=20, seed=7)
        self.assertEqual(result["table"].iloc[0].time, 2.)

    def test_dashboard_inputs_and_failed_refit(self):
        from streamlit.testing.v1 import AppTest

        def click(label):
            next(b for b in app.button if b.label == label).click().run()
            self.assertFalse(app.exception)

        data = self.rates.to_csv(index_label="date").encode()
        app = AppTest.from_file("app.py", default_timeout=30).run()
        app.file_uploader[0].upload("rates.csv", data, "text/csv").run()
        app.file_uploader[1].upload("sessions.csv", data, "text/csv").run()
        for box in app.selectbox:
            if box.label in ("X unit", "Y unit"):
                box.select("percent")
        state = app.session_state
        with patch("streamlit.pyplot"):
            click("Run diagnostics")
            self.assertEqual(state["screen"]["decision"], "Proceed")
            self.assertNotIn("Fit model", [b.label for b in app.button])
            spec = main.SDE(lambda x, p: p["b"], lambda x, p: 500., {"b": 0.})
            with patch("main.build_model", return_value=spec):
                app.run()
                click("Fit model")
                click("Accept fit")
                click("Run analysis")
                self.assertIn("output", state)
                with patch("main.fit", side_effect=ValueError("Invalid coefficients")):
                    click("Fit model")
                self.assertTrue(app.error)
                self.assertNotIn("fitted", state)
                self.assertNotIn("output", state)
                self.assertNotIn("Run analysis", [b.label for b in app.button])
            replacement = self.rates.iloc[1:].to_csv(index_label="date").encode()
            app.file_uploader[0].upload("rates.csv", replacement, "text/csv").run()
            self.assertFalse(app.exception)
            self.assertNotIn("screen", state)
