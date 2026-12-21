import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scipy.signal import lfilter

from data import load_pair, synthetic_pair
from spread import classify, construct_spread, curve
from mean_reversion import assess, buckets, fit, moments, passage, passage_summary, simulate
from strategy import (book_check, compare_rules, execute_paths, ledger,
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
    # Realizzazioni riproducibili, soggette all'errore dei test statistici.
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
        raw = synthetic_pair()
        train = load_pair(raw, end="2021-07-01")
        valid = load_pair(raw, start="2021-07-02", end="2023-06-01")
        result = construct_spread(train)
        recent = curve(valid)
        analysis = assess(result, recent)
        self.assertEqual(analysis["decision"], "Proceed")
        self.assertEqual(analysis["current"], recent.iloc[-1])
        self.assertEqual(analysis["model"], fit(result["spread"]))
        for bad in (recent * 2, recent.iloc[1:], recent.drop(recent.index[15])):
            assessment = assess(result, bad)
            self.assertEqual(assessment["decision"], "Review")
            self.assertNotIn("model", assessment)

    def test_cleaning_report(self):
        raw = synthetic_pair().iloc[:40].copy()
        raw.iloc[5, 0] = np.inf
        raw.iloc[10, 0] = 9000
        raw.iloc[15:22, 1] = 1.
        raw.iloc[:, 1] /= 100
        dirty = pd.concat([raw.drop(raw.index[2]), raw.iloc[[0]]])
        clean, report = load_pair(dirty, unit={"10Y": "bp", "2Y": "percent"}, return_report=True)
        self.assertEqual(report["sedute assenti"], [raw.index[2]])
        self.assertEqual(report["duplicati esclusi"], [raw.index[0]])
        self.assertEqual(report["10Y non validi"], [raw.index[5]])
        self.assertEqual(report["10Y scala da verificare"], [raw.index[10]])
        self.assertIn(raw.index[20], report["2Y invariati per 5 sedute"])
        self.assertEqual(clean.loc[raw.index[10], "10Y"], 9000)
        self.assertEqual(clean.loc[raw.index[20], "2Y"], 1)
        self.assertEqual(construct_spread(clean)["decision"], "Review")
        later, checks = load_pair(raw, start=raw.index[24], return_report=True)
        self.assertFalse(any(checks.values()))
        self.assertEqual(tuple(later.index), later.attrs["sessions"])


class ExecutionChecks(unittest.TestCase):
    model = dict(mu=0., kappa=.1, sigma=np.sqrt(.2))  # sigma infinito = 1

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
        # Entrata a 2.2, aumento a 2.4, riduzione a 1.8, uscita a 0.8.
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
