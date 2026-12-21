import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scipy.signal import lfilter

from data import load_pair, split, synthetic_pair
from spread import classify, construct_spread, curve
from mean_reversion import (assess, bootstrap, buckets, choose, crps, diagnose, fit, forecast_comparison,
                            moments, passage, passage_summary, simulate)
from strategy import (book_check, compare_rules, execute_paths, horizon_risk, ledger,
                      summarize_execution, trade, walk_forward)


class ResearchChecks(unittest.TestCase):
    def test_calendar_and_units(self):
        dates = pd.bdate_range("2020-01-01", periods=5)
        frame = pd.DataFrame({"10Y": 3., "2Y": 2.}, index=dates)
        self.assertEqual(load_pair(frame, unit="percent").iloc[0, 0], 300)
        with self.assertRaises(ValueError):
            load_pair(frame.drop(dates[2]))
        b = buckets(pd.Series([1., 10., 1., 3.]), bins=2)
        self.assertEqual(b.loc[1., "drift"], 5.5)

    def test_daily_transition(self):
        model = dict(mu=50, kappa=.08, sigma=2)
        series = simulate(model, 50, 20000, 1, 21)[0]
        estimated = fit(series)
        for key, tolerance in zip(model, [.6, .012, .05]):
            self.assertAlmostEqual(estimated[key], model[key], delta=tolerance)
        terminal = simulate(model, 55, 20, 50000, 42)[:, -1]
        mean, var = moments(55, 20, **model)
        self.assertAlmostEqual(terminal.mean(), mean, delta=.08)
        self.assertAlmostEqual(terminal.var()/var, 1, delta=.03)

    def test_first_passage(self):
        paths = np.array([[2, 1, 3], [2, 3, 0], [2, 2, 2], [2, 0, 1]])
        for direction in [-1, 1]:
            hits = passage(direction*paths, 0, direction, 3*direction)
            self.assertEqual(list(hits.target_first), ["target", "stop", "neither", "target"])
            self.assertEqual(list(hits.mean_first), ["stop", "stop", "neither", "mean"])

    def test_fill_timing(self):
        for side in [-1, 1]:
            prices = side*np.array([1.5, 2.1, 2.2, .3, .2])
            orders = trade(prices, 0, 0, 1, scale=True, cost=.1)
            result = ledger(prices, orders, .1)
            np.testing.assert_allclose(result.net_bp, [0, -.05, -.1, 1.9, 0], atol=1e-12)

    def test_future_changes_do_not_affect_holdings(self):
        s = pd.Series(simulate(dict(mu=0, kappa=.12, sigma=1), 0, 900, 1, 12)[0])
        base = walk_forward(s[:600], s[600:])
        s.iloc[800:] += 1
        changed = walk_forward(s[:600], s[600:])
        pd.testing.assert_frame_equal(base.iloc[:200], changed.iloc[:200])


class DecisionChecks(unittest.TestCase):
    def test_logical_cases(self):
        self.assertEqual(classify(True, True), "Review")
        self.assertEqual(classify(False, False), "Review")
        self.assertEqual(classify(False, True), "Unit root")
        self.assertEqual(classify(True, False, "ct"), "Trend")
        self.assertEqual(classify(True, False), "I(0)")

    def test_blocked_stages(self):
        for decision in ("Review", "Reject"):
            blocked = dict(decision=decision, reason="Stop")
            with patch("mean_reversion.fit") as estimate:
                result = assess(blocked, None)
                estimate.assert_not_called()
            self.assertEqual(result, blocked)
            with patch("strategy.simulate") as simulator, self.assertRaises(ValueError):
                compare_rules(result, {"base": {}})
            simulator.assert_not_called()

    def test_conflict_blocks_weight(self):
        pair = pd.DataFrame({"x": range(100), "y": range(100)})
        with patch("spread._unit_tests", return_value=([], "Review")), patch("spread._weight") as weight:
            decision = construct_spread(pair, None)
        self.assertEqual(decision["decision"], "Review")
        weight.assert_not_called()


class SyntheticCases(unittest.TestCase):
    # Reproducible samples remain subject to statistical testing error.
    def setUp(self):
        a, b, c = np.random.default_rng(42).normal(size=(3, 1200))
        self.x = lfilter([1], [1, -.7], a)
        self.y = lfilter([1], [1, -.5], b)
        self.w = c.cumsum()
        self.independent = a.cumsum()
        self.dates = pd.bdate_range("2012-01-02", periods=len(a))

    def pair(self, x, y):
        return pd.DataFrame({"x": x, "y": y}, index=self.dates)

    def test_stationary(self):
        result = construct_spread(self.pair(self.x+.7*self.y, self.y), None)
        self.assertEqual(result["decision"], "Proceed")
        self.assertEqual(result["method"], "minimum variance")
        self.assertAlmostEqual(result["beta"], .7, delta=.08)

    def test_cointegrated(self):
        pair = self.pair(5 + 1.2*self.w + self.x, self.w)
        result = construct_spread(pair, None)
        self.assertEqual(result["decision"], "Proceed")
        self.assertAlmostEqual(result["beta"], 1.2, delta=.02)
        self.assertAlmostEqual(result["spread"].mean(), result["alpha"])
        self.assertTrue(result["cointegration"]["reject"])
        self.assertTrue(result["tests"].empty)

    def test_unrelated_and_mixed(self):
        unrelated = construct_spread(self.pair(self.independent, self.w), None)
        self.assertEqual(unrelated["decision"], "Reject")
        self.assertFalse(unrelated["cointegration"]["reject"])
        for x, y in [(self.x, self.w), (self.w, self.x)]:
            mixed = construct_spread(self.pair(x, y), 1)
            self.assertEqual(mixed["decision"], "Reject")
            self.assertIsNone(mixed["spread"])

    def test_break(self):
        shift = 8 * (np.arange(len(self.w)) > 600)
        result = construct_spread(self.pair(self.w+self.x+shift, self.w))
        self.assertEqual(result["decision"], "Review")
        self.assertIn("Zivot-Andrews", result["tests"].test.values)
        self.assertIn(result["tests"].break_date.iloc[-1], self.dates)

    def test_validation_and_calendar(self):
        raw = synthetic_pair(42, continuation_seed=43)
        train, comparison, valid, reserved = split(load_pair(raw), "2023-06-02", "2025-05-02",
                                                   comparison_start="2021-07-02")
        self.assertEqual([len(train), len(comparison), len(valid), len(reserved)], [3000, 500, 500, 500])
        result = construct_spread(train)
        later = curve(comparison, result["beta"])
        recent = curve(valid, result["beta"])
        analysis = assess(result, later, recent)
        self.assertEqual(analysis["decision"], "Proceed", analysis["reason"])
        self.assertEqual(analysis["candidates"], ["OU"])
        self.assertEqual(analysis["selected"], "OU")
        self.assertTrue(analysis["details"]["OU"]["scores"].index.equals(comparison.index))
        self.assertEqual(analysis["current"], recent.iloc[-1])
        self.assertEqual(analysis["model"], fit(analysis["estimation"]))
        self.assertEqual(analysis["estimation"].index[-1], comparison.index[-1])
        for bad in (None, recent*2, recent.iloc[1:], recent.drop(recent.index[15]),
                    later, curve(valid, .95)):
            blocked = assess(result, later, bad)
            self.assertEqual(blocked["decision"], "Review")
            self.assertNotIn("model", blocked)
            pd.testing.assert_frame_equal(analysis["comparison"], blocked["comparison"])

    def test_cleaning_report(self):
        raw = synthetic_pair().iloc[:40].copy()
        raw.iloc[5, 0] = np.inf
        raw.iloc[10, 0] = 9000
        raw.iloc[15:22, 1] = 1.
        raw.iloc[:, 1] /= 100
        dirty = pd.concat([raw.drop(raw.index[2]), raw.iloc[[0]]])
        clean, report = load_pair(dirty, unit={"10Y": "bp", "2Y": "percent"}, return_report=True)
        self.assertEqual(report["missing sessions"], [raw.index[2]])
        self.assertEqual(report["duplicates excluded"], [raw.index[0]])
        self.assertEqual(report["10Y invalid"], [raw.index[5]])
        self.assertEqual(report["10Y possible scale errors"], [raw.index[10]])
        self.assertIn(raw.index[20], report["2Y unchanged for 5 sessions"])
        self.assertEqual(clean.loc[raw.index[10], "10Y"], 9000)
        self.assertEqual(clean.loc[raw.index[20], "2Y"], 1)
        self.assertEqual(construct_spread(clean)["decision"], "Review")
        later, checks = load_pair(raw, start=raw.index[24], return_report=True)
        self.assertFalse(any(checks.values()))
        self.assertEqual(tuple(later.index), later.attrs["sessions"])


class SelectionChecks(unittest.TestCase):
    def test_paired_score_and_tie(self):
        # Controlled scores isolate the decision rule from sampling error.
        base = pd.Series(np.ones(100))
        self.assertEqual(choose({"OU": base, "Sinh": base - .1})[0], "Sinh")
        self.assertEqual(choose({"OU": base, "Sinh": base + .1})[0], "OU")
        noise = np.random.default_rng(42).normal(0, .1, 100)
        tie = base + noise - noise.mean() - .001
        self.assertLess(tie.mean(), base.mean())
        self.assertEqual(choose({"OU": base, "Sinh": tie})[0], "OU")

    def test_all_fail_no_validation_or_trades(self):
        values = pd.Series(simulate(dict(mu=0., sigma=1., kappa=.2), 0., 1600, 1, 19)[0])
        approved = dict(decision="Proceed", spread=values.iloc[:1200])
        screen = dict(candidates=["OU", "Sinh"], buckets={"fit": None})
        with patch("mean_reversion.diagnose", return_value=screen), \
                patch("mean_reversion.fit", side_effect=ValueError("Invalid speed")), \
                patch("mean_reversion.validate") as score:
            result = assess(approved, values.iloc[1200:1400], values.iloc[1400:])
            score.assert_not_called()
        self.assertEqual(result["decision"], "Review")
        self.assertEqual(len(result["comparison"]), 2)
        self.assertTrue(result["comparison"].reason.str.contains("Invalid speed").all())
        self.assertNotIn("model", result)
        with self.assertRaises(ValueError):
            compare_rules(result, {"base": {}})

    def test_no_supported_candidate(self):
        s = pd.Series(np.arange(1000, dtype=float))
        with patch("mean_reversion.fit") as estimate:
            result = assess(dict(decision="Proceed", spread=s[:800]), s[800:900], s[900:])
            estimate.assert_not_called()
        self.assertEqual(result["decision"], "Review")
        self.assertEqual(result["candidates"], [])

    def test_comparison_excludes_inadequate_candidate(self):
        # Force both onto the shortlist to exercise scoring and exclusion on identical dates.
        model = dict(mu=1., sigma=1.5, kappa=.15, width=5.)
        s = pd.Series(simulate(model, -3, 6000, 1, 13)[0])
        approved = dict(decision="Proceed", spread=s[:5000])
        screen = diagnose(approved["spread"])
        screen["candidates"] = ["OU", "Sinh"]
        with patch("mean_reversion.diagnose", return_value=screen):
            result = assess(approved, s[5000:5500], s[5500:])
            failed = assess(approved, s[5000:5500] + 80, s[5500:])
        for detail in result["details"].values():
            self.assertTrue(detail["scores"].index.equals(s.index[5000:5500]))
        self.assertEqual(result["comparison"].loc["OU", "decision"], "Review")
        self.assertEqual(result["selected"], "Sinh")
        self.assertEqual(failed["decision"], "Review")
        self.assertNotIn("selected", failed)
        self.assertNotIn("model", failed)
        self.assertTrue(failed["comparison"].CRPS.notna().all())

    def test_sinh_selection_and_downstream(self):
        model = dict(mu=1., sigma=1.5, kappa=.15, width=5.)
        s = pd.Series(simulate(model, -3, 6000, 1, 13)[0])
        result = assess(dict(decision="Proceed", spread=s[:5000]), s[5000:5500], s[5500:])
        self.assertEqual(result["decision"], "Proceed", result["reason"])
        self.assertEqual(result["candidates"], ["Sinh"])
        self.assertEqual(result["selected"], "Sinh")
        estimated = result["model"]
        self.assertEqual(estimated, fit(s[:5500], "Sinh"))
        for key, tolerance in dict(mu=.3, sigma=.08, kappa=.025, width=.6).items():
            self.assertAlmostEqual(estimated[key], model[key], delta=tolerance)
        current = result["current"]
        half = result["parameters"].half_life
        self.assertAlmostEqual(moments(current, half, **estimated)[0], (current+estimated["mu"])/2)
        samples, rejected = bootstrap(result["estimation"], estimated, 8, 77, current)
        self.assertIn("width", samples.index)
        self.assertLess(rejected, 8)
        rules = compare_rules(result, {"base": {}, "dynamic": {"stop": "dynamic"}}, count=500)
        self.assertEqual(rules.loc["base", "limit"], round(2*half))
        result["current"] = estimated["mu"]
        self.assertIn("skipped", compare_rules(result, {"base": {}}))
        with self.assertRaises(ValueError):
            simulate(dict(model, width=.2), 1., 5, 1, 42)

    def test_forecast_laws(self):
        for model in [dict(mu=1., sigma=1.5, kappa=.15), dict(mu=1., sigma=1.5, kappa=.15, width=5.)]:
            paths = simulate(model, -3., 10, 100000, 7)
            y = paths[:, 1]
            empirical = np.mean(abs(y)) - .5*np.mean(abs(y[:50000]-y[50000:]))
            self.assertAlmostEqual(crps(model, -3., 0.), empirical, delta=.025)
            check = forecast_comparison(model, paths, [1, 10])
            exact, simulated = check.iloc[:, :5], check.iloc[:, 5:]
            np.testing.assert_allclose(simulated, exact, rtol=.03, atol=.05)
            for sign in (-1, 1):
                start = 1 + sign*4
                risk = horizon_risk(model, start, [10]).iloc[0]
                values = simulate(model, start, 10, 100000, 7)[:, -1]
                losses = sign*(values-start)+.3
                var = np.quantile(losses, .95)
                self.assertAlmostEqual(risk.p_loss, (losses > 0).mean(), delta=.01)
                self.assertAlmostEqual(risk.VaR, var, delta=.08)
                self.assertAlmostEqual(risk.ES, losses[losses >= var].mean(), delta=.13)


class ExecutionChecks(unittest.TestCase):
    model = dict(mu=0., kappa=.1, sigma=np.sqrt(.2))  # stationary standard deviation = 1

    def test_book_and_time_units(self):
        probability, sharpe = book_check()
        self.assertAlmostEqual(probability, .181, delta=.001)
        self.assertAlmostEqual(sharpe, .91, delta=.002)
        annual = dict(mu=1.046, kappa=16.5, sigma=28.25)
        values = simulate(annual, 12.35, 7, 50000, 13, dt=1/365)[:, -1]
        m, v = moments(12.35, 7/365, **annual)
        self.assertAlmostEqual(values.mean(), m, delta=.06)
        self.assertAlmostEqual(values.var()/v, 1, delta=.025)

    def test_scaling_costs_and_signs(self):
        # Enter at 2.2, increase at 2.4, reduce at 1.8 and exit at 0.8.
        for sign in (-1, 1):
            path = sign*np.array([[2., 2.2, 2.6, 2.4, 1.8, 1., .8, .8, .8]])
            trade = execute_paths(path, self.model, wait=0, half_lives=1, scale=True, cost=.1).iloc[0]
            self.assertAlmostEqual(trade.target, sign*1.1)
            self.assertAlmostEqual(trade.turnover, 2)
            self.assertAlmostEqual(trade.net, -.1 + .6 + .5 - .2)
            self.assertEqual(trade.reason, "target")
            self.assertEqual(trade.holding, 5)

    def test_deadline_loss_and_no_entry(self):
        paths = np.array([[2,2,2,2,2,2,2,2,2], [1,1,1,1,1,1,1,1,1],
                          [2,2,3,4,4,4,4,4,4]], float)
        result = execute_paths(paths, self.model, wait=0, half_lives=1, cost=.1)
        self.assertEqual(list(result.reason), ["time", "no_entry", "stop"])
        np.testing.assert_allclose(result.net, [-.2, 0, -2.2])
        self.assertEqual(result.holding.iloc[0], 7)
        stats = summarize_execution(result)
        self.assertEqual(stats["entries"], 2)
        self.assertEqual(stats["loss_given_entry"], 1.)
        self.assertAlmostEqual(stats["p_loss"], 2/3)
        self.assertAlmostEqual(stats["p_no_entry"], 1/3)
        self.assertAlmostEqual(stats["ES"], 2.2)
        self.assertTrue(np.isnan(summarize_execution(result.iloc[[1, 1]])["sharpe"]))

    def test_delay_and_censoring(self):
        path = np.array([[2,4,2,1,5,3,2,2,2,2]], float)
        trade = execute_paths(path, self.model, delay=2, wait=0, half_lives=1, cost=.1).iloc[0]
        self.assertEqual(trade.fill, 2)
        self.assertEqual(trade.reason, "target")
        self.assertAlmostEqual(trade.net, -1.2)
        hits = passage(np.array([[2,2,1], [2,2,2], [2,3,0]]), 0, 1, 3)
        summary = passage_summary(hits, [1, 2])
        self.assertEqual(summary.loc[1, "neither_target"], 2/3)
        self.assertEqual(summary.loc[2, "target_first"], 1/3)
        self.assertEqual(summary.loc[2, "time_given_target"], 2)
        np.testing.assert_allclose(summary[["target_first", "stop_before_target", "neither_target"]].sum(axis=1), 1)
