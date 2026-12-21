import unittest

import numpy as np
import pandas as pd

from data import load_pair
from mean_reversion import buckets, fit, moments, passage, simulate
from strategy import ledger, trade, walk_forward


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
