import unittest
from dataclasses import replace
from io import StringIO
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
from mean_reversion import passage_table
from strategy import execute_paths, horizon_risk


DANISH = danish_data.load_pandas().data


class ChapterTwoChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        calendar = pd.date_range(DANISH.index[0], DANISH.index[-1], freq="QS")
        cls.pair = load_pair(DANISH, "ibo", "ide", "decimal", calendar)

    def test_calendar_and_starting_buckets(self):
        series = spread.construct_spread(self.pair, "curve")
        self.assertRaises(ValueError, buckets, series.drop(series.index[2]))
        x = series.to_numpy()
        mid = np.median(x[:-1])
        table = buckets(series, [x.min(), mid, x.max()], dt=.25)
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
            summary, discarded = bootstrap(s, model, count=40, seed=10)
            self.assertEqual(discarded, 0)
            self.assertGreater(summary.loc["rate", "se"], 0)

    def test_book_and_time_step(self):
        # Published EUR minus GBP 5Y5Y parameters, in years. No calibration data are implied.
        p = dict(kappa=16.5, mu=1.046, sigma=28.25)
        model = models.build_model(models.Specification("Linear", "Constant", 1/365, p))
        forecast = main.forecast_result(model, 12.35, [7], "bp/√year")
        self.addCleanup(plt.close, forecast["figure"])
        self.assertAlmostEqual(forecast["half_life"]*365, 15.33326, places=5)
        self.assertAlmostEqual(forecast["stationary_sd"], 28.25/np.sqrt(33))
        ax = forecast["figure"].axes[0]
        self.assertIn("bp/√year", ax.get_xlabel())
        self.assertIn("Stationary", [line.get_label() for line in ax.lines])
        self.assertIn("Current 12.35", [line.get_label() for line in ax.lines])
        risk = horizon_risk(model, 12.35, [7], quantity=-1).iloc[0]
        self.assertAlmostEqual(risk.sharpe, .911, delta=.0005)
        self.assertAlmostEqual(risk.p_loss, .1813, delta=.00005)
        self.assertAlmostEqual(risk.p_loss, norm.cdf(-risk.sharpe))
        numerical = replace(model, transition=None)
        for spec in (model, numerical):
            paths = simulate(spec, 12.35, 7, count=50000, seed=42, substeps=4)
            self.assertAlmostEqual(paths[:, -1].mean(), 12.35-risk.net, delta=.06)
            self.assertAlmostEqual(paths[:, -1].std(), risk.sd, delta=.06)
            net = -2*(paths[:, -1]-12.35+.3*7/365)-4*.1
            short = horizon_risk(spec, 12.35, [7], -2, cost=.1, carry=.3, count=50000, seed=42, substeps=4)
            self.assertAlmostEqual(short.iloc[0].p_loss, (net < 0).mean(), delta=.006 if spec.transition else 1e-12)

        # PDF p. 109 reports 45.1%. Exact daily OU draws monitored at days 1–10
        # give about 48.4% for a crossing, versus 37.2% below the barrier on day 10.
        paths = simulate(model, 12.35, 10, count=100000, seed=42)
        hits = passage_table(paths, 7., model.dt)
        self.assertAlmostEqual(hits.p_hit.iloc[-1], .484, delta=.008)
        np.testing.assert_allclose(hits.p_hit, (np.minimum.accumulate(paths[:, 1:], axis=1) <= 7).mean(axis=0))
        self.assertGreater(hits.p_hit.iloc[-1], (paths[:, -1] <= 7).mean())

    def test_crossings_and_execution(self):
        # Hand-calculated path arithmetic for delayed fills, scaling and censoring.
        paths = np.array([[2, 2.2, 2.6, 2.4, 1.8, 1, .8], [2]*7])
        np.testing.assert_equal(passage(paths, 1, dt=.25), [1.25, np.inf])
        table = passage_table(paths, 1., .25)
        np.testing.assert_equal(table.p_hit.to_numpy(), [0., 0., 0., 0., .5, .5])
        self.assertTrue(np.isnan(table.mean_time_given_hit.iloc[0]))
        self.assertEqual(table.mean_time_given_hit.iloc[-1], 1.25)
        self.assertEqual(table.censored.iloc[-1], 1)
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
        self.assertRaisesRegex(ValueError, "reach zero", simulate, unsafe, 10., 1)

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
            self.assertRaises(ValueError, models.build_model, replace(spec, initial=spec.initial | params))
        for bounds in [(np.nan, None), (0., .1), (2., 2.), (3., 2.)]:
            self.assertRaises(ValueError, models.build_model, replace(spec, bounds={"mu": bounds}))
        with self.assertRaisesRegex(ValueError, "positive"):
            models.build_model(replace(spec, diffusion_formula="x-2", initial={"mu": 2., "kappa": .2})).coefficients(x)
        signed = pd.Series([10., 20., -1.])
        positive = models.build_model(models.Specification("Linear", "Square root",
                                                          initial=dict(kappa=.2, mu=2., sigma=1.)))
        self.assertRaisesRegex(ValueError, "positive", fit, signed, positive)
        cubic = models.build_model(models.Specification("Cubic", "Constant",
                                                       initial=dict(a0=0., a1=1., a2=0., a3=-1., sigma=1.)))
        checks = models.assess(cubic, signed)
        np.testing.assert_allclose(checks["restoring"], [-1., 1.])
        self.assertIn("Multiple equilibria", " ".join(checks["warnings"]))

    def test_simulation_accuracy_and_failed_refits(self):
        model = SDE(lambda x, p: -x, lambda x, p: 1., {"b": 1.})
        result = refinement(model, 1., 3, 3000, 7, 32)
        pd.testing.assert_frame_equal(result, refinement(model, 1., 3, 3000, 7, 32))
        self.assertRaisesRegex(ValueError, "withheld", refinement, model, 1., 3, 3000, 7, 1)
        unsafe = replace(model, drift=lambda x, p: -10., domain="positive")
        self.assertRaisesRegex(ValueError, "positive", simulate, unsafe, 1., 1, 2, 7)
        with self.assertRaisesRegex(ValueError, "positive"):
            simulate(replace(unsafe, transition=lambda x, h, p: norm(-10., .01)), 1., 1, 2, 7)
        with patch("mean_reversion.fit", side_effect=[model, ValueError("failed"), model]):
            summary, failed = bootstrap(self.pair.ibo, model, count=3, seed=3)
            self.assertEqual(failed, 1)
            self.assertEqual(summary.loc["b", "fit"], 1.)
            self.assertEqual(list(summary), ["fit"])

    def test_scaled_bound_roundoff(self):
        scale = 351.6025714480275
        self.assertLess(models.FLOOR / scale * scale, models.FLOOR)
        drift = SDE(lambda x, p: p["a"], lambda x, p: 1., {"a": scale},
                    bounds={"a": (models.FLOOR, None)})
        constrained = fit(pd.Series([2., 1.]), drift)
        self.assertAlmostEqual(constrained.params["a"], models.FLOOR, places=12)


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

    if idea:
        click(spread.IDEAS[idea][0])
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
        cls.inputs = (cls.rates, "infl", "realint", "percent", macro.index)
        cls.linear = models.Specification("Linear", "Constant", initial=dict(kappa=.5, mu=250., sigma=600.))

    def study(self):
        return main.run_diagnostics(*self.inputs, idea="curve", plot=False)

    def test_trade_menu(self):
        app, state, click = dashboard(self, idea=None)
        self.assertEqual(app.title[0].value, "What would you like to study?")
        disabled = {b.label for b in app.button if b.disabled}
        self.assertEqual(disabled, set(spread.UNAVAILABLE))
        for name, _, roles, _ in spread.IDEAS.values():
            with self.subTest(name=name):
                click(name)
                self.assertEqual(state["step"], "Data")
                self.assertEqual([box.label for box in app.selectbox if box.key.startswith("leg_")], list(roles))
                self.assertTrue(all(box.value is None for box in app.selectbox))
                self.assertNotIn("Analyze", [b.label for b in app.button])
                click("Trade ideas")

    def test_ideas_and_units(self):
        for idea in spread.IDEAS:
            with self.subTest(idea=idea):
                y = None if idea == "series" else "realint"
                unit = "percent/√year" if idea == "swaption" else "percent"
                study = main.run_diagnostics(self.rates, "infl", y, unit, idea=idea)
                self.addCleanup(plt.close, study["figure"])
                s = study["spread"]
                self.assertEqual(study["empirical"]["size"].sum(), 202)
                expected = self.rates.infl if y is None else self.rates.infl-self.rates.realint
                np.testing.assert_allclose(s, expected*100)
                self.assertEqual(s.attrs["unit"], "bp/√year" if idea == "swaption" else "bp")
                self.assertEqual(len(s.attrs["sources"]), 1 if y is None else 2)
                self.assertIn(s.attrs["unit"], study["figure"].axes[2].get_xlabel())
                if idea not in ("series", "breakeven"):
                    reverse = main.run_diagnostics(*self.inputs[:3], unit, idea=idea, reverse=True, plot=False)
                    np.testing.assert_equal(reverse["spread"].to_numpy(), -s.to_numpy())
                else:
                    self.assertRaises(ValueError, main.run_diagnostics, self.rates, "infl", y, unit, idea=idea, reverse=True)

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

    def test_supplied_and_constant(self):
        rates = self.rates[["infl"]]
        study = main.run_diagnostics(rates, "infl", unit="percent/√year", sessions=rates.index, idea="series", plot=False)
        self.assertEqual(study["spread"].name, "infl")
        self.assertEqual(study["spread"].attrs["unit"], "bp/√year")
        self.assertTrue(study["spread"].index.equals(rates.index))
        for length in (1, 2, 20):
            sample = rates.iloc[:length]*0
            result = main.run_diagnostics(sample, "infl", unit="percent", idea="series")
            self.addCleanup(plt.close, result["figure"])
            self.addCleanup(plt.close, spread.history(result["spread"]))
            if length > 1:
                result["figure"].canvas.draw()
                self.assertEqual(result["empirical"]["size"].sum(), length-1)
            self.assertRaises(ValueError, main.fit_model, result, self.linear)

    def test_treasury(self):
        name = "US_Treasury_2000-2025.csv"
        if name not in data.local_files():
            self.skipTest("Local Treasury CSV unavailable")
        result = main.run_diagnostics(data.RAW_DIR / name, "DGS10", "DGS2", "percent", idea="curve")
        self.addCleanup(plt.close, result["figure"])
        s = result["spread"]
        self.assertEqual((len(s), result["empirical"]["size"].sum()), (6502, 6501))
        self.assertEqual(s.index[-1], pd.Timestamp("2025-12-31"))
        np.testing.assert_allclose(s.iloc[[0, -1]], [20., 71.])
        result["figure"].canvas.draw()
        with patch("streamlit.pyplot") as draw:
            app, state, click = dashboard(self)
            app.multiselect(key="library").select(name).run()
            select_quotes(app, ["DGS10", "DGS2"], "percent")
            self.assertIn("4.18% − 3.47% = +71 bp", app.text[0].value)
            click("Analyze")
            self.assertEqual(state["step"], "Diagnostics")
            self.assertEqual(draw.call_count, 2)
            pd.testing.assert_series_equal(s, state["study"]["spread"])
            pd.testing.assert_frame_equal(result["empirical"], state["study"]["empirical"])

    def test_cli_and_dashboard(self):
        with patch("streamlit.pyplot"), patch("main.plt.show"), TemporaryDirectory() as tmp:
            for idea, columns in [("curve", ["infl", "realint"]), ("series", ["infl"])]:
                raw = self.rates[columns]
                path = Path(tmp)/"quotes.csv"
                raw.to_csv(path, index_label="date")
                app, state, click = dashboard(self, raw, idea)
                click("Analyze")
                with patch("sys.stdout", new_callable=StringIO) as out, patch("main.diagnostic_figure", wraps=main.diagnostic_figure) as draw:
                    main.main([str(path), *columns, "--unit", "percent", "--idea", idea])
                    self.assertIn(state["study"]["spread"].name, out.getvalue())
                    pd.testing.assert_frame_equal(draw.call_args.args[0], state["study"]["empirical"])
                self.assertFalse(app.error)

    def test_exact_ou_optimum(self):
        study = self.study()
        values = study["spread"].to_numpy()
        x, y = values[:-1], values[1:]
        a, r = np.linalg.lstsq(np.column_stack((np.ones(len(x)), x)), y, rcond=None)[0]
        variance = np.mean((y-a-r*x)**2)
        expected = [-np.log(r), a/(1-r), np.sqrt(-2*np.log(r)*variance/(1-r*r))]
        for spec in [self.linear, replace(self.linear, initial=dict(kappa=20., mu=250., sigma=3000.))]:
            fitted = main.fit_model(study, spec)
            np.testing.assert_allclose(list(fitted["model"].params.values()), expected, rtol=1e-11)
            main.accept_fit(fitted)
            forecast = main.run_analysis(fitted, "forecast", horizons=[1])
            self.addCleanup(plt.close, forecast["figure"])
            np.testing.assert_allclose(forecast["table"].iloc[0][["mean", "sd"]], [482.71319, 454.21453], atol=.00001)
            self.assertAlmostEqual(fitted["loglike"], -1522.57664542, places=6)
        model = models.build_model(self.linear)
        restricted = fit(study["spread"], replace(model, bounds=model.bounds | {"kappa": (.01, .5)}))
        np.testing.assert_allclose(list(restricted.params.values()), [.5, 269.12398939, 575.74496481])
        for series in ([1.1]*7+[1.101], [2, 1, 2, 0, 3], [1, 2, 4, 7, 12]):
            self.assertRaises(ValueError, fit, pd.Series(series), model)
        draws, failed = bootstrap(study["spread"], model, count=45, seed=19)
        self.assertEqual(failed, 0)
        paths = simulate(model, values[0], len(x), count=45, seed=19)
        slopes = [np.polyfit(path[:-1], path[1:], 1)[0] for path in paths]
        self.assertAlmostEqual(draws.loc["kappa", "se"], np.std(-np.log(slopes), ddof=1))

    def test_approval_and_failures(self):
        study = self.study()
        self.assertRaises(ValueError, main.fit_model, study, None)
        fitted = main.fit_model(study, self.linear)
        self.assertRaises(ValueError, main.run_analysis, fitted, "forecast", horizons=[1])
        main.accept_fit(fitted)
        result = main.run_analysis(fitted, "passage", steps=2, level=0., count=20, seed=7)
        self.assertEqual(result["table"].iloc[-1].time, 2.)
        with patch("main.fit", side_effect=ValueError("Invalid coefficients")):
            self.assertRaises(ValueError, main.fit_model, study, self.linear)
        self.assertRaises(ValueError, main.run_analysis, fitted, "forecast", horizons=[1])
        self.assertRaises(ValueError, main.accept_fit, fitted)
        constant = SDE(lambda x, p: p["b"], lambda x, p: 500., {"b": 0.})
        comparison = main.fit_model(study, constant)
        self.assertRaisesRegex(ValueError, "Constant drift", main.accept_fit, comparison, reviewed=True)
        for change in ("parameters", "date", "unit", "direction", "time"):
            with self.subTest(change=change):
                study = self.study()
                fitted = main.fit_model(study, self.linear)
                main.accept_fit(fitted)
                if change == "parameters":
                    fitted["model"].params["mu"] += 1
                elif change == "date":
                    study["spread"].index = study["spread"].index + pd.Timedelta(1, unit="D")
                elif change == "time":
                    study["dt"] = .25
                    self.assertRaisesRegex(ValueError, "time step", main.fit_model, study, replace(self.linear, dt=.25))
                else:
                    study["spread"].attrs[change] = "changed"
                self.assertRaises(ValueError, main.run_analysis, fitted, "forecast", horizons=[1])

    def test_likelihood_uses_all_transitions_independent_of_intervals(self):
        study = main.run_diagnostics(*self.inputs, idea="curve")
        self.addCleanup(plt.close, study["figure"])
        values = study["spread"].to_numpy()
        x, y = values[:-1], values[1:]
        for form in ("Linear", "Custom"):
            spec = replace(self.linear, drift=form, drift_formula="kappa * (mu - x)")
            fitted = main.fit_model(study, spec)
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
            main.regroup(study, study["bins"]+3)
            self.addCleanup(plt.close, study["figure"])
            self.assertEqual(main.fit_model(study, spec)["loglike"], fitted["loglike"])

    def test_preview_parses_each_component_once(self):
        study = self.study()
        self.assertIsNone(study["figure"])
        with patch("models.Formula", wraps=models.Formula) as parse:
            preview = main.preview(study, self.linear)
            self.assertEqual(parse.call_count, 2)
        self.assertFalse(preview["errors"])
        self.assertTrue(preview["checks"]["restoring"])
        broken = replace(self.linear, diffusion="Custom", diffusion_formula="sigma * sqrt(x)")
        partial = main.preview(study, broken)
        self.assertTrue(partial["errors"])
        self.assertIsNone(partial["checks"])
        self.assertIsNotNone(partial["curve"][2])
        self.assertIsNone(partial["curve"][3])

    def test_navigation_and_definition_changes(self):
        with patch("streamlit.pyplot"), patch("main.fit", wraps=fit) as estimate:
            app, state, click = dashboard(self, self.rates)
            with patch("spread.history", side_effect=ValueError("chart failed")):
                click("Analyze")
                self.assertTrue(any("chart failed" in w.value for w in app.warning))
            app.run()
            self.assertFalse(app.warning)
            click("Specify model")
            app.selectbox(key="draft:drift").select("Linear").run()
            app.selectbox(key="draft:diffusion").select("Constant").run()
            click("Suggest initial values")
            before = state["draft"]
            with patch("main.diagnostics") as prepare:
                click("Return to diagnostics", "Edit inputs", "Analyze", "Specify model")
                self.assertEqual(before, state["draft"])
                prepare.assert_not_called()
            estimate.assert_not_called()
            click("Fit model")
            self.assertTrue(next(b for b in app.button if b.label == "Accept for analysis").disabled)
            app.checkbox(key="risk_review").check().run()
            click("Accept for analysis", "Run analysis", "Edit inputs")
            active = state["fitted"]
            self.assertIn("forecast", state["outputs"])
            short = self.rates.iloc[-5:].to_csv(index_label="date").encode()
            app.file_uploader(key="uploads").upload("short.csv", short, "text/csv").run()
            self.assertIs(state["fitted"], active)
            self.assertEqual(len(state["study"]["spread"]), 203)
            self.assertIn("forecast", state["outputs"])
            app.checkbox(key="reverse").check().run()
            for key in ("study", "history", "fitted", "outputs"):
                self.assertNotIn(key, state)
            self.assertRaises(ValueError, main.run_analysis, active, "forecast", horizons=[1])
            click("Analyze")
            np.testing.assert_array_equal(state["study"]["spread"], -active["spread"])
            click("Trade ideas", "Use an existing series")
            self.assertNotIn("calendar_csv_files", state)
            self.assertIsNone(app.selectbox(key="leg_0").value)
            estimate.assert_called_once()

    def test_dashboard_inputs_and_failed_refit(self):
        app, state, click = dashboard(self, self.rates)

        def set_initial(**values):
            for name, value in values.items():
                app.number_input(key="draft:initial:"+name).set_value(value)
            app.run()
            return state["preview"]["curve"]

        def estimate():
            click("Fit model")

        def approve(*actions):
            app.checkbox(key="risk_review").check().run()
            click("Accept for analysis", *actions)

        def saved_fit(action=None, ids=None):
            app.toggle(key="saved").set_value(True).run()
            if ids:
                app.multiselect(key="compare_ids").set_value(ids).run()
            if action:
                click(action)

        with patch("streamlit.pyplot"), patch("main.fit", wraps=fit) as fit_calls, patch("main.simulate") as simulation:
            click("Analyze")
            self.assertEqual(len(state["study"]["spread"]), 203)
            self.assertNotIn("draft:drift", state)
            click("Specify model")
            original = state["study"]["empirical"].copy()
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
            pd.testing.assert_frame_equal(original, state["study"]["empirical"])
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
            approve("Run analysis")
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
            self.assertEqual([b.label for b in app.button], ["Trade ideas", "Edit inputs", "Review model", "Run analysis"])
            self.assertFalse(app.number_input)
            click("Review model")
            saved_fit("Edit a copy")
            self.assertFalse(state.get("outputs"))
            app.selectbox(key="draft:diffusion").select("Quadratic variance").run()
            set_initial(sigma0=320., q=.2, m=100.)
            estimate()
            self.assertEqual(len(state["history"][2]["params"]), 5)
            self.assertEqual(state["fitted"]["method"], models.PMLE)
            saved_fit(ids=[1, 2])
            self.assertNotIn("Delete", [b.label for b in app.button])
            self.assertEqual(len(state["history"]), 2)
            self.assertNotIn("winner", str(app.markdown).lower())
            app.toggle(key="saved").set_value(False).run()
            click("Revise model")
            app.selectbox(key="draft:diffusion").select("Custom").run()
            app.text_input(key="draft:diffusion_formula").set_value(models.EXAMPLE).run()
            set_initial(sigma0=320., q=.2)
            self.assertEqual(len(state["draft"].names), 4)
            estimate()
            approve()
            self.assertFalse(state.get("outputs"))
            next(n for n in app.number_input if n.label == "Euler substeps").set_value(16).run()
            click("Run analysis")
            self.assertIsNotNone(state["outputs"]["forecast"]["accuracy"])
            click("Review model", "Revise model")
            app.text_input(key="draft:diffusion_formula").set_value(models.EXAMPLE.replace("q *", "2*q *")).run()
            self.assertNotIn("fitted", state)
            self.assertFalse(state.get("outputs"))
            app.text_input(key="draft:diffusion_formula").set_value("x.real").run()
            self.assertTrue(app.error)
            self.assertNotIn("Fit model", [b.label for b in app.button])
            saved_fit("Edit a copy", ids=[1])
            with patch("main.fit", side_effect=ValueError("Invalid coefficients")):
                estimate()
            self.assertTrue(app.error)
            self.assertEqual(len(state["history"]), 3)
            self.assertNotIn("fitted", state)
            saved_fit("Restore fit")
            self.assertFalse(state["fitted"]["accepted"])
            approve("Run analysis", "Review model")
            saved_fit(ids=[2])
            self.assertEqual(state["outputs"]["forecast"]["fit_id"], 1)
            with patch("main.diagnostics") as prepare:
                click("Return to diagnostics", "Review model")
                self.assertTrue(state["fitted"]["accepted"])
                next(n for n in app.number_input if n.label == "Intervals").set_value(9).run()
                prepare.assert_not_called()
            self.assertEqual(len(state["fitted"]["table"]), 9)
            self.assertFalse(state["fitted"]["accepted"])
            self.assertFalse(state.get("outputs"))
            self.assertEqual(state["history"][1]["params"], saved)
            self.assertEqual(fit_calls.call_count, 3)
            approve("Review model")
            saved_fit("Delete", ids=[1])
            self.assertNotIn("fitted", state)
            self.assertNotIn(1, state["history"])
            saved_fit("Restore fit")
            click("Return to diagnostics")
            self.assertEqual(len(state["history"]), 2)
            self.assertEqual(state["fitted"]["id"], 2)
            click("Edit inputs")
            self.assertIn("study", state)
            replacement = self.rates.iloc[1:].to_csv(index_label="date").encode()
            app.file_uploader[0].clear().upload("rates.csv", replacement, "text/csv").run()
            self.assertFalse(app.exception)
            self.assertNotIn("study", state)
            self.assertNotIn("history", state)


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
            click("Edit inputs")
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
            click("Edit inputs")
            pd.testing.assert_series_equal(uploaded["spread"], local["spread"])
            self.assertEqual(state["prepared"]["sample"][1]["counts"], counts)
            pd.testing.assert_frame_equal(uploaded["empirical"], local["empirical"])
            app.radio(key="mode").set_value("Local data").run()
            self.assertNotIn("study", state)
            self.assertEqual(list(root.iterdir()), [other])
