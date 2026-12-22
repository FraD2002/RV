import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import lognorm, norm
from statsmodels.datasets import danish_data, macrodata

import data
import main
import models
import spread
from data import load_pair
from mean_reversion import SDE, bootstrap, buckets, fit, mixture_moments, passage, refinement, simulate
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

    def test_exact_transitions_and_small_steps(self):
        cases = [
            ("Constant", 12.35, dict(kappa=16.5, mu=1.046, sigma=28.25), 7/365, 9.283676197, 11.340664274),
            ("Square root", 20., dict(kappa=.1, mu=10., sigma=1.), 1., 19.048374180, 17.674128842),
        ]
        for diffusion, x, params, h, mean, variance in cases:
            model = models.build_model(models.Specification("Linear", diffusion, h, params))
            for start in [x, np.array([x, x])]:
                law = model.conditional(start)
                np.testing.assert_allclose(law.mean(), mean, atol=6e-10, rtol=0)
                np.testing.assert_allclose(law.var(), variance, atol=6e-10, rtol=0)
            tiny = 1e-8
            f, g = model.coefficients(x)
            law = model.transition(x, tiny, params)
            np.testing.assert_allclose((law.mean()-x)/tiny, f, rtol=2e-6)
            np.testing.assert_allclose(law.var()/tiny, g**2, rtol=2e-6)
            np.testing.assert_allclose(simulate(model, x, 3, 10, 4), simulate(model, x, 3, 10, 4))
        spec = models.Specification("Constant", "Constant", .5, dict(a0=-2., sigma=4.))
        law = models.build_model(spec).conditional(3.)
        self.assertAlmostEqual(law.mean(), 2.)
        self.assertAlmostEqual(law.var(), 8.)
        spec = models.Specification("Linear", "Square root", .25, dict(kappa=.4, mu=1100., sigma=5.))
        model = models.build_model(spec)
        self.assertIs(fit(self.pair.ibo, model).transition, models.cir)
        self.assertEqual(bootstrap(self.pair.ibo, model, count=3, seed=3)[1], 0)
        unsafe = replace(model, params=dict(kappa=.1, mu=2., sigma=1.))
        self.assertTrue(models.assess(unsafe, self.pair.ibo)["blocks"])
        with self.assertRaisesRegex(ValueError, "reach zero"):
            simulate(unsafe, 10., 1)

    def test_intervals_mixture_and_suggestions(self):
        s = pd.Series([0., 1., 4.])
        table = buckets(s, [-1., 2., 3.])
        mean, var = mixture_moments(s.to_numpy()[:-1], [1., 3.], [4., 4.], table)
        self.assertEqual((mean[0], var[0]), (2., 5.))
        self.assertTrue(np.isnan(mean[1]) and np.isnan(var[1]))
        self.assertEqual(table["size"].tolist(), [2, 0])
        self.assertTrue(table.iloc[1][["drift", "diffusion", "drift_se", "diffusion_se"]].isna().all())
        single = buckets(s, [-1., .5, 2.])
        self.assertTrue(single.diffusion.isna().all() and single.diffusion_se.isna().all())
        self.assertEqual(single.start_mean.tolist(), [0., 1.])
        for form in ("Quadratic", "Cubic"):
            values, notes = models.suggest(models.Specification(form), s, single)
            self.assertTrue(notes)
            self.assertFalse(values)
        for slope in (0., .1, -1.):
            flat = single.assign(drift=slope*single.start_mean)
            starts, notes = models.suggest(models.Specification("Linear"), s, flat)
            self.assertTrue(notes)
            self.assertNotIn("kappa", starts)
        local = single.assign(drift=1.-.5*single.start_mean)
        starts, _ = models.suggest(models.Specification("Linear", dt=.25), s, local)
        self.assertAlmostEqual(starts["kappa"], -np.log(.875)/.25)
        self.assertAlmostEqual(starts["mu"], 2.)

    def test_custom_equation_and_restrictions(self):
        spec = models.Specification("Custom", "Custom", drift_formula="kappa * (mu - x)",
                                    diffusion_formula=models.EXAMPLE, initial=dict(kappa=.2, mu=2., sigma0=1., q=.5))
        self.assertEqual(spec.names, ["kappa", "mu", "sigma0", "q"])
        model = models.build_model(spec)
        self.assertIsNone(model.transition)
        x = np.array([1., 2., 3.])
        np.testing.assert_allclose(model.coefficients(x), [[.2, 0., -.2], np.sqrt([1.5, 1., 1.5])])
        self.assertIn("Stationarity has not been established", " ".join(models.assess(model, pd.Series(x))["warnings"]))
        fixed = models.build_model(replace(spec, drift_formula="1-x", diffusion_formula="3", initial={}))
        np.testing.assert_equal(fixed.coefficients(x)[1], [3., 3., 3.])
        for formula in ("__import__('os')", "open('test')", "x.real", "x[0]", "lambda: x", "[x for x in x]",
                        "abs", "sqrt(x, x)", "1j", "True", "1e400", "x**50", "x**(6+9)", "1/(x-2)",
                        "log(-x)", "exp(1000)", "x+"*50+"1", "("*17+"x"+")"*17, "x"*241):
            with self.subTest(formula=formula), self.assertRaises(ValueError):
                models.Formula(formula)(x, {})
        for params in ({"kappa": None}, {"kappa": np.nan}, {"sigma0": 0.}, {"q": -1.}):
            with self.assertRaises(ValueError):
                models.build_model(replace(spec, initial=spec.initial | params))
        for bounds in [(np.nan, None), (0., .1), (2., 2.), (3., 2.)]:
            with self.assertRaises(ValueError):
                models.build_model(replace(spec, bounds={"mu": bounds}))
        with self.assertRaisesRegex(ValueError, "positive"):
            models.build_model(replace(spec, diffusion_formula="x-2", initial={"mu": 2., "kappa": .2})).coefficients(x)
        signed = pd.Series([10., 20., -1.])
        positive = models.build_model(models.Specification("Linear", "Square root",
                                                          initial=dict(kappa=.2, mu=2., sigma=1.)))
        with self.assertRaisesRegex(ValueError, "positive"):
            fit(signed, positive)
        cubic = models.build_model(models.Specification("Cubic", "Constant",
                                                       initial=dict(a0=0., a1=1., a2=0., a3=-1., sigma=1.)))
        checks = models.assess(cubic, signed)
        np.testing.assert_allclose(checks["restoring"], [-1., 1.])
        self.assertIn("Multiple equilibria", " ".join(checks["warnings"]))

    def test_simulation_accuracy_and_failed_refits(self):
        model = SDE(lambda x, p: -x, lambda x, p: 1., {"b": 1.})
        result = refinement(model, 1., 3, 3000, 7, 32)
        pd.testing.assert_frame_equal(result, refinement(model, 1., 3, 3000, 7, 32))
        with self.assertRaisesRegex(ValueError, "withheld"):
            refinement(model, 1., 3, 3000, 7, 1)
        unsafe = replace(model, drift=lambda x, p: -10., domain="positive")
        with self.assertRaisesRegex(ValueError, "positive"):
            simulate(unsafe, 1., 1, 2, 7)
        with self.assertRaisesRegex(ValueError, "positive"):
            simulate(replace(unsafe, transition=lambda x, h, p: norm(-10., .01)), 1., 1, 2, 7)
        with patch("mean_reversion.fit", side_effect=[model, ValueError("failed"), model]):
            summary, failed = bootstrap(self.pair.ibo, model, count=3, seed=3)
            self.assertEqual(failed, 1)
            self.assertEqual(summary.loc["b", "fit"], 1.)

    def test_scaled_bound_roundoff(self):
        scale = 351.6025714480275
        self.assertLess(models.FLOOR / scale * scale, models.FLOOR)
        drift = SDE(lambda x, p: p["a"], lambda x, p: 1., {"a": scale},
                    bounds={"a": (models.FLOOR, None)})
        constrained = fit(pd.Series([2., 1.]), drift)
        self.assertAlmostEqual(constrained.params["a"], models.FLOOR, places=12)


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
        self.assertIsNone(screen["spread"])
        self.assertTrue(screen["tests"].empty)
        charts, errors = main.screening_charts(screen)
        self.assertFalse(errors)
        for key in ("X", "Y", "pair"):
            self.addCleanup(plt.close, charts[key])
            charts[key].canvas.draw()
        self.assertTrue(np.isfinite(charts["pair"].axes[0].lines[0].get_ydata()).any())
        with patch("main.construct_spread") as screen_pair:
            incomplete = main.run_diagnostics(data.drop(quarterly[1]), "ibo", "ide", "decimal", quarterly)
            screen_pair.assert_not_called()
        self.assertEqual(incomplete["report"]["missing sessions"], [quarterly[1]])
        self.assertIsNone(incomplete["empirical"])

    def test_stage_order(self):
        spec = models.Specification("Linear", "Constant", initial=dict(kappa=.5, mu=250., sigma=600.))
        for decision in ("Review", "Reject"):
            with patch("main.construct_spread", return_value={"decision": decision}) as construct:
                screen = main.run_diagnostics(self.rates, "infl", "realint", "percent", self.rates.index)
            construct.assert_called_once()
            self.assertIsNone(screen["empirical"])
            with self.assertRaises(ValueError):
                main.fit_model(screen, spec, reviewed=True)
        screen = main.run_diagnostics(self.rates, "infl", "realint", "percent", self.rates.index)
        self.addCleanup(plt.close, screen["figure"])
        self.assertEqual(screen["decision"], "Proceed")
        with self.assertRaises(ValueError):
            main.fit_model(screen, None)
        with self.assertRaisesRegex(ValueError, "stability"):
            main.fit_model(screen, spec)
        fitted = main.fit_model(screen, spec, reviewed=True)
        with self.assertRaises(ValueError):
            main.run_analysis(fitted, "forecast", horizons=[1])
        main.accept_fit(fitted)
        result = main.run_analysis(fitted, "passage", steps=2, level=0., count=20, seed=7)
        self.assertEqual(result["table"].iloc[0].time, 2.)
        fitted["model"].params["mu"] += 1
        with self.assertRaises(ValueError):
            main.run_analysis(fitted, "forecast", horizons=[1])
        constant = SDE(lambda x, p: p["b"], lambda x, p: 500., {"b": 0.})
        comparison = main.fit_model(screen, constant, reviewed=True)
        with self.assertRaisesRegex(ValueError, "Constant drift"):
            main.accept_fit(comparison, reviewed=True)
        comparison["accepted"] = True
        screen["approval"] = comparison["identity"]
        with self.assertRaisesRegex(ValueError, "Constant drift"):
            main.run_analysis(comparison, "forecast", horizons=[1])

    def test_likelihood_uses_all_transitions_independent_of_intervals(self):
        screen = main.run_diagnostics(self.rates, "infl", "realint", "percent", self.rates.index)
        self.addCleanup(plt.close, screen["figure"])
        values = screen["spread"].to_numpy()
        x, y = values[:-1], values[1:]
        for form in ("Linear", "Custom"):
            spec = models.Specification(form, "Constant", drift_formula="kappa * (mu - x)",
                                        initial=dict(kappa=.5, mu=250., sigma=600.))
            fitted = main.fit_model(screen, spec, reviewed=True)
            self.assertEqual(len(fitted["errors"]), len(values)-1)
            p = fitted["model"].params
            if form == "Linear":
                r = np.exp(-p["kappa"])
                mean = p["mu"]+(x-p["mu"])*r
                sd = p["sigma"]*np.sqrt((1-r*r)/(2*p["kappa"]))
            else:
                mean = x+p["kappa"]*(p["mu"]-x)
                sd = p["sigma"]
            self.assertAlmostEqual(fitted["loglike"], norm.logpdf(y, mean, sd).sum())
            np.testing.assert_allclose(fitted["errors"], (y-mean)/sd)
            main.regroup(screen, screen["bins"]+3)
            self.addCleanup(plt.close, screen["figure"])
            self.assertEqual(main.fit_model(screen, spec, reviewed=True)["loglike"], fitted["loglike"])

    def dashboard(self):
        from streamlit.testing.v1 import AppTest
        content = self.rates.to_csv(index_label="date").encode()
        app = AppTest.from_file("app.py", default_timeout=60).run()
        app.radio(key="mode").set_value("Upload files").run()
        app.file_uploader[0].upload("rates.csv", content, "text/csv").run()
        app.file_uploader[1].upload("sessions.csv", content, "text/csv").run()
        for box in app.selectbox:
            if box.label in ("X unit", "Y unit"):
                box.select("percent")
        return app

    def click(self, app, label):
        button = next(b for b in app.button if b.label == label)
        self.assertFalse(button.disabled)
        button.click().run()
        self.assertFalse(app.exception)

    def test_dashboard_stopping_decisions(self):
        with patch("streamlit.pyplot"), patch("main.regroup") as chapter_two, patch("main.fit") as estimate:
            for decision in ("Reject", "Review"):
                app = self.dashboard()
                if decision == "Review":
                    raw = danish_data.load_pandas().data[["ibo", "ide"]].to_csv(index_label="date").encode()
                    app.file_uploader[0].clear().upload("rates.csv", raw, "text/csv")
                    app.file_uploader[1].clear().upload("sessions.csv", raw, "text/csv").run()
                    self.click(app, "Run diagnostics")
                else:
                    with patch("spread.classify", side_effect=["I(0)", "Unit root", "I(0)"]):
                        self.click(app, "Run diagnostics")
                self.assertEqual(app.session_state["screen"]["decision"], decision)
                self.assertNotIn("Inspect model", [b.label for b in app.button])
                self.assertNotIn("Drift function", [b.label for b in app.selectbox])
            chapter_two.assert_not_called()
            estimate.assert_not_called()

    def test_chapter_two_handoff_and_retry(self):
        with patch("streamlit.pyplot"), patch("main.buckets", wraps=buckets) as empirical, \
                patch("spread.stationarity_tests", wraps=spread.stationarity_tests) as tests:
            app = self.dashboard()
            self.click(app, "Run diagnostics")
            state = app.session_state
            self.assertIsNone(state["screen"]["empirical"])
            self.assertNotIn("dt", [n.key for n in app.number_input])
            empirical.assert_not_called()
            empirical.side_effect = ValueError("Unavailable")
            self.click(app, "Inspect model")
            empirical.assert_called_once()
            self.assertEqual(state["step"], "Spread")
            self.assertTrue(any("Unavailable" in e.value for e in app.error))
            empirical.side_effect = None
            self.click(app, "Inspect model")
            self.assertEqual(state["step"], "Model")
            self.assertNotIn("diagnostic_error", state["screen"])
            self.click(app, "Return to diagnostics")
            self.click(app, "Inspect model")
            self.assertEqual(empirical.call_count, 2)
            self.assertEqual(tests.call_count, 3)

    def test_prespecified_inputs_and_details(self):
        with patch("streamlit.pyplot"), patch("spread.stationarity_tests", wraps=spread.stationarity_tests) as tests:
            app = self.dashboard()
            state = app.session_state
            app.checkbox(key="comparable").uncheck().run()
            tests.assert_not_called()
            self.click(app, "Run diagnostics")
            self.assertIsNone(state["screen"]["spread"])
            self.assertEqual(list(app.dataframe[0].value.Order), ["I(0)", "I(0)"])
            self.click(app, "Edit inputs")
            app.number_input(key="beta").set_value(.9).run()
            self.click(app, "Run diagnostics")
            self.assertEqual(state["screen"]["decision"], "Review")
            self.assertEqual(tests.call_count, 2)
            self.click(app, "Edit inputs")
            app.text_input(key="basis").set_value("Relative contract size").run()
            app.checkbox(key="after").check().run()
            self.click(app, "Run diagnostics")
            screen = state["screen"]
            self.assertEqual(screen["decision"], "Review")
            self.assertIn("exploratory", screen["reason"])
            self.assertIsNone(screen["empirical"])
            self.assertEqual(tests.call_count, 3)
            app.toggle(key="details").set_value(True).run()
            with patch("spread.plot_details", side_effect=ValueError("ACF failed")):
                app.checkbox(key="acf_X").check().run()
                self.assertTrue(any("ACF failed" in w.value for w in app.warning))
            app.toggle(key="details").set_value(False).run()
            self.assertEqual(tests.call_count, 3)
            self.click(app, "Edit inputs")
            app.number_input(key="beta").set_value(0.).run()
            self.assertNotIn("screen", state)
            self.click(app, "Run diagnostics")
            self.assertEqual(state["screen"]["decision"], "Reject")
            self.assertIsNone(state["screen"]["spread"])
            self.assertEqual(tests.call_count, 3)
            self.click(app, "Edit inputs")
            app.selectbox(key="terms_X").select("ct").run()
            self.click(app, "Run diagnostics")
            self.assertEqual(tests.call_count, 4)
            self.assertEqual(tests.call_args.args[0].name, "infl")
            self.click(app, "Edit inputs")
            app.number_input(key="level").set_value(1.).run()
            self.click(app, "Run diagnostics")
            self.assertEqual(tests.call_count, 6)

    def test_reuse_requires_the_same_sample(self):
        pair = load_pair(self.rates, "infl", "realint", "percent", self.rates.index)
        old = spread.construct_spread(pair)
        with patch("spread.stationarity_tests", wraps=spread.stationarity_tests) as tests:
            result = spread.construct_spread(pair.iloc[:200], _previous=old["diagnostics"])
            self.assertEqual(result["decision"], "Review")
            self.assertEqual(tests.call_count, 2)

    def test_cli_preserves_individual_results_for_invalid_weights(self):
        source = load_pair(self.rates, "infl", "realint", "percent", self.rates.index, return_report=True)
        with patch("main.load_pair", return_value=source), patch("main.print_screen") as output, \
                patch("spread.curve") as build, patch("main.regroup") as chapter_two:
            for args, decision in [(["--beta", "invalid"], "Reject"), (["--beta", "nan"], "Reject"),
                                   (["--not-comparable", "--beta", "1"], "Review"), (["--after-inspection"], "Review")]:
                main.main(["rates.csv", "infl", "realint", *args])
                screen = output.call_args.args[0]
                self.assertEqual(screen["decision"], decision)
                self.assertEqual(list(screen["diagnostics"]), ["infl", "realint"])
            build.assert_not_called()
            chapter_two.assert_not_called()

    def test_preview_parses_each_component_once(self):
        screen = main.run_diagnostics(self.rates, "infl", "realint", "percent", self.rates.index, plot=False)
        self.assertIsNone(screen["figure"])
        spec = models.Specification("Linear", "Constant", initial=dict(kappa=.5, mu=250., sigma=600.))
        with patch("models.Formula", wraps=models.Formula) as parse:
            preview = main.preview(screen, spec)
            self.assertEqual(parse.call_count, 2)
        self.assertFalse(preview["errors"])
        self.assertTrue(preview["checks"]["restoring"])
        broken = replace(spec, diffusion="Custom", diffusion_formula="sigma * sqrt(x)")
        partial = main.preview(screen, broken)
        self.assertTrue(partial["errors"])
        self.assertIsNone(partial["checks"])
        self.assertIsNotNone(partial["curve"][2])
        self.assertIsNone(partial["curve"][3])

    def test_inactive_charts_and_navigation(self):
        app = self.dashboard()
        state = app.session_state
        with patch("streamlit.pyplot") as draw, patch("main.analyze_series") as series, \
                patch("main.analyze_pair") as pair, patch("main.plot_spread", side_effect=ValueError("chart error")) as chart, \
                patch("main.buckets", wraps=buckets) as empirical:
            self.click(app, "Run diagnostics")
            self.assertEqual(state["screen"]["decision"], "Proceed")
            self.assertEqual(draw.call_count, 1)
            draw.reset_mock()
            chart.assert_called_once()
            self.assertTrue(any("chart error" in w.value for w in app.warning))
            series.assert_not_called()
            pair.assert_not_called()
            empirical.assert_not_called()
            self.click(app, "Inspect model")
            empirical.assert_called_once()
            self.assertEqual(draw.call_count, 1)
            self.assertNotIn("Fit model", [b.label for b in app.button])
            app.selectbox(key="draft:drift").select("Linear").run()
            app.selectbox(key="draft:diffusion").select("Constant").run()
            self.click(app, "Suggest initial values")
            app.number_input(key="draft:Upper:kappa").set_value(2.).run()
            before = state["draft"]
            self.click(app, "Return to diagnostics")
            self.click(app, "Edit inputs")
            self.assertEqual(len(state["uploads_files"]), 1)
            self.assertEqual(len(state["calendar_csv_files"]), 1)
            self.assertEqual(app.selectbox(key="unit_Y").value, "percent")
            with patch("main.screen_pair") as screen:
                self.click(app, "Run diagnostics")
                draw.reset_mock()
                self.click(app, "Inspect model")
                self.assertEqual(draw.call_count, 1)
                self.assertEqual(state["draft"], before)
                screen.assert_not_called()
                empirical.assert_called_once()
            with patch("spread.stationarity_tests") as tests, patch("spread.coint") as coint:
                app.number_input(key="dt").set_value(.25).run()
                self.assertFalse(app.exception)
                self.assertEqual(state["screen"]["dt"], .25)
                self.assertFalse(state.get("history"))
                self.assertIsNone(app.selectbox(key="draft:drift").value)
                next(n for n in app.number_input if n.label == "Intervals").set_value(8).run()
                self.assertEqual(len(state["screen"]["empirical"]), 8)
                tests.assert_not_called()
                coint.assert_not_called()

    def test_dashboard_inputs_and_failed_refit(self):
        app = self.dashboard()
        state = app.session_state

        def click(label):
            self.click(app, label)

        def set_initial(**values):
            for name, value in values.items():
                app.number_input(key="draft:initial:"+name).set_value(value)
            app.run()
            return state["preview"]["curve"]

        def estimate():
            app.checkbox(key="equilibrium_review").check().run()
            click("Fit model")

        with patch("streamlit.pyplot"), patch("main.fit", wraps=fit) as fit_calls, patch("main.simulate") as simulation:
            click("Run diagnostics")
            self.assertEqual(state["screen"]["decision"], "Proceed")
            self.assertEqual(len(state["screen"]["pair"]), 203)
            self.assertEqual(state["screen"]["orders"], {"infl": "I(0)", "realint": "I(0)"})
            self.assertEqual(state["screen"]["beta"], 1.)
            self.assertEqual(state["screen"]["method"], "fixed")
            summary = app.dataframe[0].value
            self.assertEqual(list(summary.columns), ["Series", "ADF level p", "KPSS level p", "ADF Δ p", "KPSS Δ p", "Order"])
            self.assertTrue(summary["ADF Δ p"].eq("—").all())
            self.assertEqual(summary.loc[1, "KPSS level p"], "p > 0.10")
            self.assertNotIn("draft:drift", state)
            click("Inspect model")
            original = state["screen"]["empirical"].copy()
            self.assertEqual(original["size"].sum(), 202)
            for key in ("draft:drift", "draft:diffusion"):
                self.assertIsNone(app.selectbox(key=key).value)
            app.selectbox(key="draft:drift").select("Linear").run()
            _, grid, f, g = set_initial(kappa=.5, mu=200.)
            self.assertIsNone(g)
            np.testing.assert_allclose(f, .5*(200-grid))
            np.testing.assert_allclose(set_initial(mu=250.)[2], .5*(250-grid))
            np.testing.assert_allclose(set_initial(kappa=.6)[2], .6*(250-grid))
            app.selectbox(key="draft:diffusion").select("Constant").run()
            first = set_initial(sigma=500.)
            second = set_initial(sigma=550.)
            np.testing.assert_array_equal(first[2], second[2])
            np.testing.assert_allclose(second[3], 550.)
            pd.testing.assert_frame_equal(original, state["screen"]["empirical"])
            click("Suggest initial values")
            fit_calls.assert_not_called()
            simulation.assert_not_called()
            estimate()
            app.run()
            fit_calls.assert_called_once()
            self.assertFalse(state.get("outputs"))
            self.assertEqual(len(state["history"]), 1)
            saved = state["history"][1]["params"].copy()
            self.assertEqual(len(saved), 3)
            self.assertEqual(state["fitted"]["method"], models.MLE)
            click("Accept fit")
            click("Run analysis")
            self.assertEqual(state["outputs"]["forecast"]["fit_id"], 1)
            row = state["outputs"]["forecast"]["table"].iloc[0]
            np.testing.assert_allclose([row["mean"], row.sd], [482.713, 454.215], atol=.001)
            app.selectbox(key="calculation").select("Horizon risk").run()
            self.assertNotIn("Paths", [a.label for a in app.number_input])
            click("Run analysis")
            self.assertEqual(state["outputs"]["risk"]["fit_id"], 1)
            app.text_input(key="risk_horizons").set_value("2, 4").run()
            self.assertNotIn("risk", state["outputs"])
            app.selectbox(key="calculation").select("Forecast").run()
            self.assertEqual(state["outputs"]["forecast"]["fit_id"], 1)
            self.assertEqual([b.label for b in app.button], ["Edit inputs", "Review model", "Run analysis"])
            self.assertFalse(app.number_input)
            click("Review model")
            app.toggle(key="saved").set_value(True).run()
            click("Edit a copy")
            self.assertFalse(state.get("outputs"))
            app.selectbox(key="draft:diffusion").select("Quadratic variance").run()
            set_initial(sigma0=320., q=.2, m=100.)
            estimate()
            self.assertEqual(len(state["history"][2]["params"]), 5)
            self.assertEqual(state["fitted"]["method"], models.PMLE)
            app.toggle(key="saved").set_value(True).run()
            app.multiselect(key="compare_ids").set_value([1, 2]).run()
            self.assertNotIn("Delete", [b.label for b in app.button])
            self.assertEqual(len(state["history"]), 2)
            self.assertNotIn("winner", str(app.markdown).lower())
            app.toggle(key="saved").set_value(False).run()
            click("Modify")
            app.selectbox(key="draft:diffusion").select("Custom").run()
            app.text_input(key="draft:diffusion_formula").set_value(models.EXAMPLE).run()
            set_initial(sigma0=320., q=.2)
            self.assertEqual(len(state["draft"].names), 4)
            estimate()
            app.checkbox(key="risk_review").check().run()
            click("Accept fit")
            self.assertFalse(state.get("outputs"))
            next(n for n in app.number_input if n.label == "Euler substeps").set_value(16).run()
            click("Run analysis")
            self.assertIsNotNone(state["outputs"]["forecast"]["accuracy"])
            click("Review model")
            click("Modify")
            app.text_input(key="draft:diffusion_formula").set_value(models.EXAMPLE.replace("q *", "2*q *")).run()
            self.assertNotIn("fitted", state)
            self.assertFalse(state.get("outputs"))
            app.text_input(key="draft:diffusion_formula").set_value("x.real").run()
            self.assertTrue(app.error)
            self.assertNotIn("Fit model", [b.label for b in app.button])
            app.toggle(key="saved").set_value(True).run()
            app.multiselect(key="compare_ids").set_value([1]).run()
            click("Edit a copy")
            with patch("main.fit", side_effect=ValueError("Invalid coefficients")):
                estimate()
            self.assertTrue(app.error)
            self.assertEqual(len(state["history"]), 3)
            self.assertNotIn("fitted", state)
            app.toggle(key="saved").set_value(True).run()
            click("Restore fit")
            self.assertFalse(state["fitted"]["accepted"])
            click("Accept fit")
            click("Run analysis")
            click("Review model")
            app.toggle(key="saved").set_value(True).run()
            app.multiselect(key="compare_ids").set_value([2]).run()
            self.assertEqual(state["outputs"]["forecast"]["fit_id"], 1)
            with patch("main.screen_pair") as screen:
                click("Return to diagnostics")
                app.toggle(key="details").set_value(True).run()
                next(b for b in app.selectbox if b.label == "More evidence").select("X").run()
                app.checkbox(key="acf_X").check().run()
                next(n for n in app.number_input if n.label == "Lags").set_value(10).run()
                click("Inspect model")
                self.assertTrue(state["fitted"]["accepted"])
                next(n for n in app.number_input if n.label == "Intervals").set_value(9).run()
                screen.assert_not_called()
            self.assertEqual(len(state["fitted"]["table"]), 9)
            self.assertFalse(state["fitted"]["accepted"])
            self.assertFalse(state.get("outputs"))
            self.assertEqual(state["history"][1]["params"], saved)
            self.assertEqual(fit_calls.call_count, 3)
            click("Accept fit")
            click("Review model")
            app.toggle(key="saved").set_value(True).run()
            app.multiselect(key="compare_ids").set_value([1]).run()
            click("Delete")
            self.assertNotIn("fitted", state)
            self.assertNotIn(1, state["history"])
            app.toggle(key="saved").set_value(True).run()
            click("Restore fit")
            click("Return to diagnostics")
            self.assertEqual(len(state["history"]), 2)
            self.assertEqual(state["fitted"]["id"], 2)
            click("Edit inputs")
            self.assertIn("screen", state)
            replacement = self.rates.iloc[1:].to_csv(index_label="date").encode()
            app.file_uploader[0].clear().upload("rates.csv", replacement, "text/csv").run()
            self.assertFalse(app.exception)
            self.assertNotIn("screen", state)
            self.assertNotIn("history", state)


class StatisticalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rates = danish_data.load_pandas().data
        cls.pair = load_pair(rates, "ibo", "ide", "decimal", rates.index)

    def test_interpretations(self):
        for adf, kpss, expected in [(True, False, "I(0)"), (False, True, "Unit root"),
                                    (True, True, "Conflicting"), (False, False, "Inconclusive")]:
            self.assertEqual(spread.classify(adf, kpss), expected)
        self.assertEqual(spread.classify(True, False, "ct"), "Trend allowed")
        self.assertEqual(spread.classify(None, False), "Unavailable")
        for status, label in [("Trend allowed", "Trend requires review"),
                              ("Conflicting", "Inconclusive"), ("Inconclusive", "Inconclusive")]:
            terms = ("ct" if status == "Trend allowed" else "c", "c")
            with patch("spread.classify", side_effect=[status, "I(0)"]), patch("spread.curve") as build:
                result = spread.construct_spread(self.pair, 1., terms)
                build.assert_not_called()
            self.assertEqual(result["decision"], "Review")
            self.assertIn("ibo", result["reason"])
            summary = spread.series_table(result["diagnostics"])
            self.assertEqual(list(summary.Order), [label, "I(0)"])
            self.assertTrue(summary["ADF Δ p"].eq("—").all())

    def test_conditional_differencing(self):
        for status in ("I(0)", "Unit root", "Conflicting", "Inconclusive"):
            with patch("spread.classify", side_effect=["Unit root", status]) as classify:
                result = spread.stationarity_tests(self.pair.ibo, "ct")
            self.assertEqual(classify.call_count, 2)
            self.assertEqual(result["order"], "I(1)" if status == "I(0)" else "Review")
            if status in ("Conflicting", "Inconclusive"):
                summary = spread.series_table({"ibo": result})
                self.assertEqual(summary.iloc[0]["Order"], "Inconclusive")
                self.assertRegex(result["reason"].lower(), "difference|Δ")

    def test_matched_terms_and_automatic_lags(self):
        with patch("spread.adfuller", wraps=spread.adfuller) as adf, patch("spread.kpss", wraps=spread.kpss) as kp, \
                patch("spread.classify", side_effect=["Unit root", "Conflicting"]):
            result = spread.stationarity_tests(self.pair.ibo, "ct")
        self.assertEqual([(c.kwargs["regression"], c.kwargs["autolag"]) for c in adf.call_args_list],
                         [("ct", "AIC"), ("c", "AIC")])
        self.assertEqual([(c.kwargs["regression"], c.kwargs["nlags"]) for c in kp.call_args_list],
                         [("ct", "auto"), ("c", "auto")])
        for method in (adf, kp):
            pd.testing.assert_series_equal(method.call_args.args[0], self.pair.ibo.diff().iloc[1:])
        rows = result["tests"]
        self.assertEqual(list(rows.test), ["ADF", "KPSS", "ADF", "KPSS"])
        self.assertEqual(rows.iloc[0].max_lags, 11)
        self.assertEqual(rows.iloc[0].n, len(result["residuals"]["Level"]))
        self.assertEqual(rows.iloc[0].at_limit, rows.iloc[0].lags == rows.iloc[0].max_lags)
        self.assertGreaterEqual(rows.iloc[1].bandwidth, 0)
        self.assertTrue(pd.isna(rows.iloc[1].lags))

    def test_significance_and_bounds(self):
        self.assertEqual(spread.format_p({"p_value": 0.}), "p < 0.001")
        labels = []
        for p, reject in [(.04999, True), (.05, False), (.05001, False)]:
            row = spread._test("ADF", "X", "c", -2.86, p, 0, 55, {"5%": -2.86}, .05)
            self.assertEqual(row["reject"], reject)
            labels.append(spread.format_p(row))
        self.assertEqual(len(set(labels)), 3)
        for stat, p, label, reject in [(1., .01, "p < 0.01", True), (.1, .10, "p > 0.10", False),
                                       (.739, .01, None, False)]:
            row = spread._test("KPSS", "X", "c", stat, p, 2, 55, {"1%": .739, "10%": .347}, p)
            self.assertEqual(row["reject"], reject)
            if label:
                self.assertEqual(spread.format_p(row), label)

    def test_unavailable_test_preserves_other_evidence(self):
        flat = spread.stationarity_tests(self.pair.ibo * 0)
        self.assertTrue(flat["tests"].reject.isna().all())
        for method, name, other in [("adfuller", "ADF", "KPSS"), ("kpss", "KPSS", "ADF")]:
            original = getattr(spread, method)

            def fail_x(series, **kwargs):
                if series.name == "ibo":
                    raise ValueError("Invalid input")
                return original(series, **kwargs)

            with patch.object(spread, method, side_effect=fail_x):
                result = spread.construct_spread(self.pair, 1.)
            self.assertEqual(result["decision"], "Review")
            self.assertIsNone(result["spread"])
            self.assertIn("Invalid input", result["reason"])
            summary = spread.series_table(result["diagnostics"])
            self.assertEqual(summary.loc[0, "Order"], "Unavailable")
            self.assertEqual(summary.loc[0, f"{name} level p"], "Unavailable")
            self.assertTrue(summary.loc[0, f"{other} level p"].startswith("p "))
            self.assertTrue(summary.loc[1, ["ADF level p", "KPSS level p"]].str.startswith("p ").all())

    def test_ineligible_pair_never_reaches_a_weight_or_spread(self):
        cases = [
            ("Review", "I(0)", "Review", {}), ("I(1)", "Review", "Review", {}),
            ("I(0)", "I(1)", "Reject", {}), ("I(1)", "I(0)", "Reject", {}),
            ("I(0)", "I(0)", "Review", {"breaks": ("ibo",)}),
            ("I(1)", "I(1)", "Review", {"comparable": False, "justification": " "}),
        ]
        for first, second, decision, options in cases:
            for beta in (None, 1.):
                self.check_blocked(self.pair, first, second, beta, decision, **options)
        self.check_blocked(self.pair, "I(0)", "I(0)", None, "Review", comparable=False, justification="Conversion")
        for beta in (0., np.inf, np.nan, "invalid"):
            self.check_blocked(self.pair, "I(1)", "I(1)", beta, "Reject")
        for beta in (None, 1.):
            self.check_blocked(self.pair.assign(ide=self.pair.ibo), "I(1)", "I(1)", beta, "Reject")

    def check_blocked(self, pair, first, second, beta, decision, **options):
        evidence = [dict(order=order, status=order, reason="Unresolved") for order in (first, second)]
        with self.subTest(first=first, second=second, beta=beta, **options), \
                patch("spread.stationarity_tests", side_effect=evidence) as tests, \
                patch("spread._weight") as weight, patch("spread.curve") as build, patch("spread.coint") as coint:
            result = spread.construct_spread(pair, beta, **options)
            self.assertEqual(tests.call_count, 2)
            self.assertEqual(result["decision"], decision)
            self.assertEqual(list(result["diagnostics"]), ["ibo", "ide"])
            self.assertIsNone(result["spread"])
            self.assertTrue(result["tests"].empty)
            weight.assert_not_called()
            build.assert_not_called()
            coint.assert_not_called()

    def test_fixed_combinations_use_only_the_level_tests(self):
        for order, beta in [("I(0)", None), ("I(0)", .8), ("I(1)", 1.74876)]:
            settings = {} if beta is None else dict(comparable=False, justification="Contract conversion")
            statuses = ["I(0)"]*2 if order == "I(0)" else ["Unit root", "I(0)"]*2
            with patch("spread.classify", side_effect=statuses + ["I(0)"]), \
                    patch("spread.stationarity_tests", wraps=spread.stationarity_tests) as tests, \
                    patch("spread._weight") as weight, patch("spread.coint") as coint:
                result = spread.construct_spread(self.pair, beta, **settings)
                self.assertEqual(tests.call_count, 3)
                self.assertFalse(tests.call_args.kwargs["test_differences"])
                weight.assert_not_called()
                coint.assert_not_called()
            self.assertEqual(result["method"], "fixed")
            self.assertEqual(result["decision"], "Proceed")
            self.assertIsNone(result["cointegration"])
            self.assertEqual(result["beta"], 1. if beta is None else beta)
            self.assertEqual(list(result["tests"].test), ["ADF", "KPSS"])
            self.assertTrue(result["tests"].spec.eq("c").all())
            self.assertNotIn("beta", result["stability"])
            self.check_spread(result)
        self.assertFalse(hasattr(spread, "validate_spread"))
        for method in ("Engle-Granger", "unknown"):
            settings = {"method": method}
            with self.assertRaises(TypeError):
                spread.construct_spread(self.pair, 1.74876, **settings)

    def test_fixed_spread_decisions_and_concerns(self):
        for status, expected, options in [
            ("Unit root", "Reject", {}), ("Conflicting", "Review", {}), ("Inconclusive", "Review", {}),
            ("Unavailable", "Review", {}), ("I(0)", "Review", {"check_spread_break": True}),
            ("I(0)", "Review", {"prespecified": False}), ("Unit root", "Reject", {"prespecified": False}),
        ]:
            with patch("spread.classify", side_effect=["I(0)", "I(0)", status]):
                result = spread.construct_spread(self.pair, 1., **options)
            self.assertEqual(result["decision"], expected)
            self.assertEqual(list(result["tests"].test), ["ADF", "KPSS"])
            if "prespecified" in options:
                self.assertIn("exploratory", result["reason"].lower())

    def check_spread(self, result):
        expected = self.pair.ibo - result["beta"] * self.pair.ide
        pd.testing.assert_series_equal(result["spread"], expected, check_names=False, check_exact=True)
        mid = len(expected)//2
        samples = (expected, expected.iloc[:mid], expected.iloc[mid:])
        for row, sample in zip(result["stability"].itertuples(), samples, strict=True):
            self.assertEqual(row.n, len(sample))
            self.assertAlmostEqual(row.mean, sample.mean())
            self.assertAlmostEqual(row.sd, sample.std(ddof=1))

    i1 = dict(order="I(1)", status="Unit root")
    favorable = (-5., .001, [-4.1, -3.4, -3.1])

    def test_estimated_weight_uses_only_engle_granger(self):
        pair = self.pair
        with patch("spread.stationarity_tests", side_effect=[self.i1, self.i1]), \
                patch("spread._weight", wraps=spread._weight) as weight, \
                patch("spread.coint", wraps=spread.coint) as coint, \
                patch("spread.adfuller", side_effect=AssertionError("Ordinary residual ADF")), \
                patch("spread.kpss", side_effect=AssertionError("Residual KPSS")):
            result = spread.construct_spread(pair)
            weight.assert_called_once()
            coint.assert_called_once()
            self.assertEqual(coint.call_args.kwargs, {"trend": "c", "autolag": "aic"})
            for actual, expected in zip(coint.call_args.args, (pair.ibo, pair.ide), strict=True):
                pd.testing.assert_series_equal(actual, expected)
        stat, p, critical = spread.coint(pair.ibo, pair.ide, trend="c", autolag="aic")
        self.assertAlmostEqual(result["cointegration"]["statistic"], stat)
        self.assertAlmostEqual(result["cointegration"]["p_value"], p)
        self.assertAlmostEqual(result["cointegration"]["5%"], critical[1])
        self.assertEqual(result["decision"], "Reject")
        self.assertEqual(list(result["tests"].test), ["Engle-Granger"])
        self.assertNotIn("beta", result["stability"])
        self.check_spread(result)

    def test_supported_relationship_keeps_one_spread(self):
        # A control-flow check only. The Danish levels have unresolved orders.
        with patch("spread.stationarity_tests", side_effect=[self.i1, self.i1]), \
                patch("spread.coint", return_value=self.favorable) as coint:
            result = spread.construct_spread(self.pair)
            coint.assert_called_once()
        self.assertEqual(result["decision"], "Proceed")
        self.assertAlmostEqual(result["beta"], self.pair.ibo.cov(self.pair.ide) / self.pair.ide.var(), places=13)
        self.assertAlmostEqual(result["alpha"], self.pair.ibo.mean() - result["beta"] * self.pair.ide.mean())
        np.testing.assert_allclose(result["stability"].beta, [1.74876, .89955, 2.39718], atol=5e-6)
        self.check_spread(result)

    def test_stability_concerns_preserve_cointegration_evidence(self):
        pair = self.pair.copy()
        pair.iloc[:len(pair)//2, 1] = pair.ide.iloc[0]
        with patch("spread.stationarity_tests", return_value=self.i1), \
                patch("spread.coint", return_value=self.favorable) as coint, \
                patch("spread._weight", wraps=spread._weight) as weight, patch("spread.curve", wraps=curve) as build:
            result = spread.construct_spread(self.pair, check_spread_break=True)
            self.assertEqual(result["decision"], "Review")
            self.assertTrue(result["cointegration"]["reject"])
            self.assertEqual([len(c.args[0]) for c in weight.call_args_list], [55, 27, 28])
            build.assert_called_once()
            coint.assert_called_once()
            missing = spread.construct_spread(pair)
        parts = missing["stability"]
        self.assertEqual(missing["decision"], "Review")
        self.assertTrue(pd.isna(parts.iloc[1].beta))
        self.assertIsInstance(parts.iloc[1].reason, str)
        self.assertTrue(parts.iloc[1].reason.strip())
        self.assertTrue(np.isfinite(parts.iloc[2].beta))

    def test_failed_or_invalid_cointegration(self):
        for error in (ValueError("Invalid regression"), spread.CollinearityWarning("Near collinearity")):
            with patch("spread.stationarity_tests", return_value=self.i1), patch("spread.coint", side_effect=error):
                failed = spread.construct_spread(self.pair)
                self.assertEqual(failed["decision"], "Review")
                self.assertIn(str(error), failed["reason"])
                self.assertEqual(spread.spread_table(failed["tests"]).iloc[0]["p-value"], "Unavailable")
        with patch("spread.stationarity_tests", return_value=self.i1), \
                patch("spread._weight", return_value=(3., 0.)), patch("spread.curve") as build:
            self.assertEqual(spread.construct_spread(self.pair)["decision"], "Reject")
            build.assert_not_called()

    def test_weekend_and_missing_weekday(self):
        # A small calendar fixture with one absent Tuesday.
        raw = b"date,x,y\n2025-01-03,1,2\n2025-01-06,2,4\n2025-01-08,4,5\n2025-01-09,5,7"
        pair, report = load_pair(raw, "x", "y", return_report=True)
        self.assertEqual(report["expected_count"], 5)
        self.assertEqual(report["absent from both"], [pd.Timestamp("2025-01-07")])
        self.assertEqual(report["gaps"].iloc[0], 3)
        with self.assertRaises(ValueError):
            data.check_grid(pair)
        calendar = load_pair(raw, "x", "y", sessions=pair.index)
        common = load_pair(raw, "x", "y", clock="common", confirmed=True)
        self.assertEqual(len(common), 4)
        pd.testing.assert_frame_equal(common, calendar)

    def test_irregular_gaps_are_not_a_frequency_test(self):
        dates = pd.bdate_range("2025-01-06", periods=10)
        report = {"issues": []}
        data._check_frequency([dates, dates[[0, 1, 3, 5, 8, 9]]], report)
        self.assertIn("warning", report)
        self.assertFalse(report["issues"])

    def test_optional_charts_and_failed_plot(self):
        with patch("spread.plt.subplots") as plots:
            correlations = spread.analyze_pair(self.pair)
            self.assertAlmostEqual(correlations["levels"], self.pair.ibo.corr(self.pair.ide))
            plots.assert_not_called()
        with patch("spread.plot_pacf") as pacf, patch("spread.probplot") as qq:
            fig = spread.analyze_series(self.pair.ibo, window=8)
            self.addCleanup(plt.close, fig)
            expected = self.pair.ibo.diff().rolling(8).std()
            np.testing.assert_allclose(fig.axes[2].lines[0].get_ydata(), expected)
            pacf.assert_not_called()
            qq.assert_not_called()
        with patch("spread._unit_tests", return_value=([], "I(0)", None)):
            screen = spread.construct_spread(self.pair)
        decision = screen["decision"]
        with patch("main.plot_spread", side_effect=ValueError("Chart failed")):
            charts, errors = main.screening_charts(dict(screen, pair=self.pair))
        for name in ("X", "Y", "pair"):
            self.addCleanup(plt.close, charts[name])
        self.assertIn("spread", errors)
        self.assertEqual(screen["decision"], decision)
        self.assertIsNotNone(screen["spread"])


class ImportChecks(unittest.TestCase):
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
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            load_pair(ambiguous, "a", "b", return_report=True)
        chosen = data.parse_csv(ambiguous, date_format="Month first", thousands=",")
        self.assertEqual(chosen.values.iloc[0, 0], 1234.)
        self.assertEqual(chosen.dates.iloc[0], pd.Timestamp("2025-03-04"))
        with self.assertRaises(ValueError):
            data.read_calendar(b"date\n2025-01-02\n2025-01-02")

    def test_union_before_calendar(self):
        x = b"date\ta\n2025-01-01\t0\n2025-01-02\t1\n2025-01-02\t-2\n2025-01-03\tNA\n2025-01-06\tinf\n2025-01-08\t3\n"
        y = b"date,b\n2025-01-08,1\n2025-01-06,bad\n2025-01-03,2\n2025-01-02,0.12\n"
        pair, report = load_pair(x, "a", "b", ("percent", "decimal"), y_source=y, return_report=True)
        self.assertEqual(report["counts"], {"both": 2, "only X": 0, "only Y": 1, "neither": 1})
        self.assertEqual(report["absent from both"], [pd.Timestamp("2025-01-07")])
        self.assertEqual(len(report["earlier rows excluded"]), 1)
        np.testing.assert_allclose(pair.iloc[0], [-200, 1200])
        self.assertEqual(set(report["details"].Reason), {"Infinite quote", "Missing quote",
                                                        "Malformed quote", "Conflicting duplicate"})
        self.assertEqual(report["details"].query("Reason == 'Conflicting duplicate'").Row.iloc[0], 3)
        with self.assertRaises(ValueError):
            load_pair(x, "a", "a", y_source=x)
        disjoint = b"date,b\n2023-02-03,3"
        empty, report = load_pair(x, "a", "b", y_source=disjoint, return_report=True)
        self.assertTrue(empty.empty)
        self.assertIn("No overlap", report["issues"][0])

    def test_split_sources_and_clock(self):
        rates = danish_data.load_pandas().data[["ibo", "ide"]]
        combined = rates.to_csv(index_label="date").encode()
        left = rates.ibo.to_csv(index_label="date").encode()
        right = rates.ide.iloc[::-1].to_csv(index_label="date").encode()
        expected = load_pair(combined, "ibo", "ide", "decimal", rates.index)
        pair = load_pair(left, "ibo", "ide", "decimal", rates.index, y_source=right)
        pd.testing.assert_frame_equal(pair, expected)
        with self.assertRaisesRegex(ValueError, "confirm"):
            load_pair(combined, "ibo", "ide", clock="common")
        joint = load_pair(combined, "ibo", "ide", "decimal", clock="common", confirmed=True)
        pd.testing.assert_frame_equal(joint, pair)
        data.check_grid(joint)
        with self.assertRaises(ValueError):
            data.check_grid(joint.drop(joint.index[5]))
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            load_pair(rates, "ibo", "ide", y_source=rates.iloc[::4], clock="common", confirmed=True)

    def test_local_refresh_and_upload_parity(self):
        from streamlit.testing.v1 import AppTest

        raw = danish_data.load_pandas().data[["ibo", "ide"]]
        original = raw.to_csv(index_label="date").encode()
        calendar = raw[[]].to_csv(index_label="date").encode()
        with TemporaryDirectory() as tmp, patch.object(data, "RAW_DIR", Path(tmp) / "raw"), patch("streamlit.pyplot"):
            root = data.RAW_DIR
            self.assertEqual(data.local_files(), [])
            root.mkdir()
            self.assertEqual(data.local_files(), [])
            with self.assertRaises(ValueError):
                data.read_local("../prices.csv")
            path = root / "rates.csv"
            path.write_bytes(original)
            app = AppTest.from_file("app.py", default_timeout=45).run()
            state = app.session_state

            def click(label):
                next(b for b in app.button if b.label == label).click().run()
                self.assertFalse(app.exception)

            self.assertEqual(app.radio(key="mode").value, "Local data")
            app.multiselect(key="library").select(path.name).run()
            app.file_uploader(key="calendar_csv").upload("dates.csv", calendar, "text/csv").run()
            click("Run diagnostics")
            local = state["screen"]
            click("Edit inputs")
            self.assertEqual(path.read_bytes(), original)
            other = root / "short.csv"
            other.write_bytes(raw.iloc[1:].to_csv(index_label="date").encode())
            with patch("main.construct_spread") as screen:
                click("Refresh data")
                app.multiselect(key="library").select(other.name).run()
                self.assertIs(state["screen"], local)
                other.write_bytes(b"bad")
                click("Refresh data")
                self.assertIs(state["screen"], local)
                path.write_bytes(original + b"\n")
                click("Refresh data")
                self.assertNotIn("screen", state)
                path.unlink()
                click("Refresh data")
                self.assertNotIn(path.name, app.multiselect(key="library").options)
                screen.assert_not_called()
            app.radio(key="mode").set_value("Upload files").run()
            app.file_uploader(key="uploads").upload(path.name, original, "text/csv").run()
            click("Run diagnostics")
            uploaded = state["screen"]
            click("Edit inputs")
            pd.testing.assert_frame_equal(uploaded["pair"], local["pair"])
            self.assertEqual(uploaded["report"]["counts"], local["report"]["counts"])
            self.assertEqual(uploaded["decision"], local["decision"])
            app.radio(key="mode").set_value("Local data").run()
            self.assertNotIn("screen", state)
            self.assertEqual(list(root.iterdir()), [other])
