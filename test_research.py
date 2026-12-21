import unittest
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
        with patch("main.construct_spread") as screen_pair:
            incomplete = main.run_diagnostics(data.drop(quarterly[1]), "ibo", "ide", "decimal", quarterly)
            screen_pair.assert_not_called()
        self.assertEqual(incomplete["report"]["missing sessions"], [quarterly[1]])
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
        app.radio(key="mode").set_value("Upload files").run()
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
            app.file_uploader[0].clear().upload("rates.csv", replacement, "text/csv").run()
            self.assertFalse(app.exception)
            self.assertNotIn("screen", state)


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
            pd.testing.assert_frame_equal(uploaded["pair"], local["pair"])
            self.assertEqual(uploaded["report"]["counts"], local["report"]["counts"])
            self.assertEqual(uploaded["decision"], local["decision"])
            app.radio(key="mode").set_value("Local data").run()
            self.assertNotIn("screen", state)
            self.assertEqual(list(root.iterdir()), [other])
