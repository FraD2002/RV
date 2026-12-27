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
import execution
import models
import pca


TREASURY = "US_Treasury_2000-2025.csv"
REFERENCE_DATES = (date(2005, 1, 3), date(2025, 12, 31))
FORECAST_COLUMNS = ["Expected level", "Expected change", "Std. dev.", "P(increase)", "P(decrease)"]
SHARPE_COLUMNS = ["Sharpe ratio", "Annualized Sharpe ratio"]
SIX_QUOTES = b"date,x\n2024-01-02,1\n2024-01-03,2\n2024-01-05,4\n2024-01-06,3\n2024-01-09,2\n2024-01-10,1"
STATIONARY = ((-4, 0, .01, "", True), (.1, 0, .10, ">", False))
TIED_LEVELS = pd.DataFrame([[2, 2, 1], [2, -2, -1], [-2, -2, 1], [-2, 2, -1]])


def dashboard():
    return AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=20).run()


def select(app, label, value):
    box = next(box for box in app.selectbox if box.label.startswith(label))
    box.select(value).run()


def click(app, key):
    app.button(key=key).click().run()
    if app.exception:
        raise AssertionError(app.exception[0].value)


def custom_dates(app, dates):
    click(app, "spread")
    app.selectbox(key="analysis_period").select("Custom dates").run()
    app.date_input(key="dates").set_value(dates).run()
    if app.exception:
        raise AssertionError(app.exception[0].value)


def seed_spread(app, series):
    """Start at the confirmed-position boundary to isolate the Chapter 2 screens."""
    series.attrs.update(declared_frequency=True, source="PCA")
    levels = series.to_frame()
    panel = dict(levels=levels, later=levels.iloc[:0], unit=series.attrs["unit"],
                 frequency=series.attrs["frequency"], market="Other", ordered=False, mode="Levels",
                 equal_time=True, digests={}, asof=series.index[-1])
    identity = (series.name, panel["unit"], panel["frequency"], tuple(series.items()))
    position = dict(series=series, identity=identity, view="Existing portfolio", legs=list(levels),
                    external=None, weights=pd.Series(1., index=levels.columns), summary=series.name)
    state = app.session_state
    state["panel"], state["draft"], state["confirmed"] = panel, position, position
    state["page"] = "spread"
    app.run()
    if app.exception:
        raise AssertionError(app.exception[0].value)
    return app


def confirm_portfolio(app, weights):
    click(app, "idea")
    app.selectbox(key="pc_view").select("Existing portfolio").run()
    click(app, "next_hedge")
    app.multiselect(key="pc_legs").set_value(list(weights)).run()
    for name, value in weights.items():
        app.number_input(key=f"pc_weight_Signed quote weight_{name}").set_value(value)
    app.run()
    click(app, "stability")
    click(app, "pc_confirm")


def blocked(app, *pages):
    return all(app.button(key=page).disabled for page in pages)


RESEARCH_PAGES = ("diagnostics", "estimation", "precision", "distributions", "passage", "execution")


def plotted(chart):
    return next(iter(chart.datasets.values()))


def observed(chart):
    frame = plotted(chart)
    return pd.Series(frame.value.to_numpy(), index=pd.to_datetime(frame.iloc[:, 0], unit="ms"))


class ExecutionChecks(unittest.TestCase):
    def test_pathwise_costs_exits_and_scaling(self):
        paths = np.array([[10., 8., 11., 13., 0.], [10., 7., 8., 10., 17.],
                          [10., 10., 10., 10., 10.], [10., 11., 9., 8., 12.]])
        for side in (1, -1):
            rules = [dict(target=None, stop=None, moving=False, scaled=False),
                     dict(target=12*side, stop=7*side, moving=False, scaled=True)]
            change = paths[:, -1] - paths[:, 0]
            hold = execution._account(side*paths, rules[:1], np.zeros(4), side, 1.5, 0., 0.)
            np.testing.assert_allclose(hold["pnl"][0], change)
            result = execution._account(side*paths, rules, np.zeros(4), side, 1.5, .2, .1)
            np.testing.assert_allclose(result["pnl"][0], change + 4*.2 - 2*.1)
            # Path 1 holds 1, 1.5, 0.5 units, exits at 13 and stays flat on the last move.
            np.testing.assert_allclose(result["pnl"][1], [3.8, -3., .6, 5.])
            np.testing.assert_allclose(result["drawdown"][1], [1.95, 3., .1, 2.2])
            np.testing.assert_array_equal(result["turnover"][1], [3., 2., 2., 4.])
            np.testing.assert_array_equal(result["peak"][1], [1.5, 1., 1., 1.5])
            np.testing.assert_array_equal(result["event"][1], [1, -1, 0, 1])
            np.testing.assert_array_equal(result["holding"][1], [3, 1, 4, 4])
        moving = dict(target=12., stop=None, moving=True, scaled=False)
        out = execution._account(np.array([[10., 11., 10.8, 15.]]), [moving], [9., 10.9, 11.], 1, 2, 0., 0.)
        self.assertAlmostEqual(out["pnl"][0, 0], .8)
        self.assertEqual(out["event"][0, 0], -1)

    def test_same_paths_for_forecast_passage_and_execution(self):
        series, fit, n, h = [12.35], ModelChecks.book_fit(365), 4000, 10
        paths = next(models.path_batches(series, fit, h, n))
        pnl = series[0] - paths[:, -1]
        hits = models.monitored_passages(series, fit, [7., 8.35, 16.35], h, n)["times"]
        for target, stop in ((7., None), (7., 16.35), (8.35, 16.35)):
            with patch.object(execution, "_account", wraps=execution._account) as account:
                result = execution.evaluate(series, fit, h, 365, -1, simulations=n, target=target,
                                            stop_type="Fixed level" if stop else "No stop", stop=stop,
                                            size_rule="One unit")
            account.assert_called_once()
            np.testing.assert_array_equal(account.call_args.args[0], paths)
            self.assertEqual([r["rule"] for r in result["rows"]], ["Your plan", "Hold to horizon"])
            plan, hold = result["rows"]
            self.assertEqual((plan["target"], plan["stop"]), (target, stop))
            np.testing.assert_allclose([hold["mean"], hold["sd"]], [pnl.mean(), pnl.std(ddof=1)])
            self.assertLess(abs(hold["mean"] - (series[0] - result["mean"][-1])), 5 * hold["se"])
            self.assertAlmostEqual(hold["sd"], result["sd"][-1], delta=.06 * result["sd"][-1])
            if stop is None:
                self.assertEqual(plan["target_first"], (hits[target] <= h).mean())
            else:
                order = models.exit_order(hits[target], hits[stop], [h])[0]
                np.testing.assert_array_equal([plan[k] for k in ("target_first", "stop_first", "time_exit")], order)

    def test_execution_units_and_common_costs(self):
        def evaluate(scale):
            series = np.array([-.4, -.5]) * scale
            p = dict(m=.5*scale, r0=.75, omega=.01*scale**2, alpha=.08, beta=.82, q=.01, nu=6.)
            fit = dict(mean="linear", params=p, scale=scale, change=[.225*scale], h=[.04*scale**2])
            result = execution.evaluate(series, fit, 12, 252, 1, target=.1*scale, stop=-.9*scale,
                                        stop_type="Fixed level", size_rule="Capped scaling", cap=1.5,
                                        carry=.21*scale, cost=.02*scale, simulations=500)
            plan, hold = result["rows"]
            self.assertTrue(plan["scaled"])
            self.assertLessEqual(plan["peak"], 1.5)
            paths = next(models.path_batches(series, fit, 12, 500))
            pnl = paths[:, -1] - series[-1] + scale * (.21*12/252 - 2*.02)
            np.testing.assert_allclose([hold["mean"], hold["sd"]], [pnl.mean(), pnl.std(ddof=1)])
            return plan, hold

        for a, b in zip(evaluate(1.), evaluate(100.)):
            for key in ("ratio", "loss", "target_first", "stop_first", "time_exit", "peak", "turnover"):
                self.assertAlmostEqual(a[key], b[key])
            for key in ("mean", "sd", "drawdown"):
                self.assertAlmostEqual(100*a[key], b[key])

    def test_moving_stop_and_independent_pilot(self):
        fit = dict(mean="threshold", params=dict(m=1., r0=.5, r1=.4, omega=.04, nu=3.), scale=1., change=[0.], h=[.04])
        pilot = np.array([[0., 5., y] for y in (1.25, 1.3, 1.35, 1.4)])
        market = np.array([[0., -.2, 1.], [0., .9, 1.1], [0., .6, 1.4], [0., 1.2, 1.6]])
        plan = dict(stop_type="Moving 2 SD band", size_rule="One unit", simulations=4)
        with patch.object(models, "path_batches", side_effect=[[pilot], [market]]) as paths:
            result = execution.evaluate([0., 0.], fit, 2, 252, 1, **plan)
        self.assertEqual([call.kwargs.get("stream", 0) for call in paths.call_args_list], [1, 0])
        np.testing.assert_allclose(result["mean"], [.5, 1.325])
        np.testing.assert_allclose(result["band"], [.1, 1.325 - 2*pilot[:, -1].std(ddof=1)])
        trade, hold = result["rows"]
        self.assertEqual((trade["stop_first"], hold["stop_first"]), (.5, 0.))
        with patch.object(models, "path_batches", return_value=[pilot]) as paths:
            with self.assertRaisesRegex(ValueError, "crosses the target"):
                execution.evaluate([0., 0.], fit, 2, 252, 1, target=1., **plan)
            paths.assert_called_once()  # Pilot only.

    def test_hold_alone_and_drawdown(self):
        fit = dict(mu=1., k=.1, v=.2)
        # Summing the successive changes would give slightly different final P&Ls.
        paths = np.array([[0., -2., .2], [0., .5, .2]])
        for side in (-1, 1):
            with patch.object(models, "path_batches", return_value=[side * paths]) as market:
                result = execution.evaluate([0.], fit, 2, 252, side, stop_type="No stop", size_rule="One unit",
                                            simulations=2, limit=1., tolerance=.25)
            market.assert_called_once()
            row, = result["rows"]
            self.assertEqual((row["mean"], row["ratio"], row["time_exit"]), (.2, None, 1.))
            self.assertEqual((row["breach"], row["status"]), (.5, "Drawdown limit exceeded"))
            with patch.object(models, "path_batches", return_value=[side * paths]):
                result = execution.evaluate([0.], fit, 2, 252, side, stop_type="Fixed level", stop=-side,
                                            size_rule="One unit", simulations=2)
            trade, hold = result["rows"]
            self.assertEqual((trade["mean"], trade["stop_first"]), (-.9, .5))
            self.assertEqual(hold["status"], "Undefined ratio")

    def test_invalid_plans_do_not_simulate(self):
        settings = dict(direction=1, steps=2, stop_type="No stop", size_rule="One unit")
        invalid = [dict(direction=None), dict(stop_type=None), dict(size_rule=None), dict(steps=0), dict(steps=.5),
                   dict(target=0.), dict(target=-1.), dict(direction=-1, target=1.), dict(stop=1.),
                   dict(stop_type="Fixed level"), dict(stop_type="Moving 2 SD band", stop=-1.),
                   dict(stop_type="Fixed level", stop=0.), dict(stop_type="Fixed level", stop=1.),
                   dict(direction=-1, stop_type="Fixed level", stop=-1.), dict(target=np.inf),
                   dict(size_rule="Capped scaling", cap=2.), dict(size_rule="Capped scaling", target=1.),
                   dict(size_rule="Capped scaling", target=1., cap=.9)]
        with patch.object(models, "path_batches", side_effect=AssertionError):
            for bad in invalid:
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    execution.evaluate([0.], {}, periods=252, **(settings | bad))


class PCADataChecks(unittest.TestCase):
    def test_short_period_preserves_sampling_and_resets_base(self):
        files = ["EUR_CHF.csv", "EUR_GBP.csv"]
        if not all((data.RAW_DIR / name).is_file() for name in files):
            self.skipTest("Local FX data unavailable")
        app = dashboard()
        app.selectbox(key="pca_market").select("FX").run()
        app.multiselect(key="pca_files").set_value(files).run()
        app.selectbox(key="pca_unit").select("decimal").run()
        app.date_input(key="pca_start").set_value(date(2023, 4, 1))
        app.date_input(key="pca_asof").set_value(date(2024, 12, 31))
        app.checkbox(key="pca_rebase").check().run()
        app.date_input(key="pca_start").set_value(date(2024, 12, 20)).run()
        panel = app.session_state["panel"]
        self.assertEqual(panel["base"], pd.Timestamp("2024-12-20"))
        self.assertEqual(app.selectbox(key="pca_base").options, ["2024-12-20", "2024-12-27", "2024-12-31"])
        np.testing.assert_allclose(panel["levels"].iloc[0], 1)
        click(app, "structure")
        self.assertEqual(app.dataframe[0].value.columns[1], "Eigenvalue")
        self.assertEqual(list(app.dataframe[1].value.index), list(panel["levels"]))
        click(app, "sources")
        app.date_input(key="pca_start").set_value(date(2024, 12, 30)).run()
        self.assertNotIn("panel", app.session_state)
        self.assertTrue(blocked(app, "structure", "spread"))

    def test_selected_columns_and_edits_survive_navigation(self):
        csv = (b"date,DGS10,DGS7,DGS2\n2024-01-01,4,1,1\n2024-01-08,4.1,2,2"
               b"\n2024-01-15,4.3,1,1\n2024-01-22,4.2,3,3")
        with (patch.object(data, "local_files", return_value=["curve.csv"]),
              patch.object(data, "read_local", return_value=csv) as read):
            app = dashboard()
            self.assertNotIn("construction", [w.key for w in app.radio])
            app.multiselect(key="pca_files").set_value(["curve.csv"]).run()
            self.assertIn("Duplicate series", app.warning[0].value)
            app.multiselect(key="pca_columns").set_value(["DGS10", "DGS7"]).run()
            self.assertNotIn("pca_frequency", [w.key for w in app.selectbox])
            self.assertFalse(next(e for e in app.expander if e.label == "Edit instruments").proto.expanded)
            editor = app.data_editor[0].key
            app.session_state[editor] = {"edited_rows": {1: {"Label": "Seven", "Unit": "bp"}},
                                         "added_rows": [], "deleted_rows": []}
            app.run()
            panel = app.session_state["panel"]
            self.assertEqual(panel["frequency"], "Weekly")
            np.testing.assert_array_equal(panel["levels"].iloc[0], [1, 400])
            self.assertEqual(list(panel["levels"]), ["Seven", "DGS10"])
            summary = app.container(key="instrument_summary").dataframe[0].value
            self.assertEqual(list(summary.Maturity), ["7Y", "10Y"])
            self.assertEqual(list(summary["Source unit"]), ["bp", "%"])
            self.assertEqual(list(summary["Analysis unit"]), ["bp", "bp"])
            click(app, "individual")
            click(app, "sources")
            self.assertEqual(app.session_state["panel"]["identity"], panel["identity"])
            app.selectbox(key="pca_unit").select("bp").run()
            np.testing.assert_array_equal(app.session_state["panel"]["levels"].iloc[0], [1, 4])
            read.return_value = csv.replace(b"DGS7", b"DGS5")
            app.run()
            self.assertIn("DGS7", app.warning[0].value)
            self.assertNotIn("panel", app.session_state)

    def test_gap_override_belongs_to_the_observation_schedule(self):
        csv = (b"date,DGS2,DGS5\n2024-01-01,4,1\n2024-01-08,4.1,2"
               b"\n2024-01-15,4.3,1\n2024-01-29,4.2,3")
        with (patch.object(data, "local_files", return_value=["curve.csv"]),
              patch.object(data, "read_local", return_value=csv) as read):
            app = dashboard()
            app.multiselect(key="pca_files").set_value(["curve.csv"]).run()
            click(app, "factors")
            descriptive = app.dataframe[0].value
            self.assertEqual(list(descriptive), ["Current (bp)", "Std. dev. (bp)", "Z-score"])
            self.assertIn("three observations", app.info[0].value)
            self.assertFalse(app.number_input)
            click(app, "sources")
            app.checkbox(key="pca_equal_time").check().run()
            self.assertTrue(app.session_state["panel"]["equal_time"])
            click(app, "factors")
            summary = app.dataframe[0].value
            self.assertIn("Half-life (observations)", summary)
            pd.testing.assert_frame_equal(summary[descriptive.columns], descriptive)
            click(app, "sources")
            read.return_value = csv.replace(b"2024-01-29", b"2024-01-22")
            app.run()
            self.assertNotIn("pca_equal_time", [w.key for w in app.checkbox])
            self.assertFalse(app.session_state["panel"]["equal_time"])
            read.return_value = csv
            app.run()
            self.assertFalse(app.checkbox(key="pca_equal_time").value)

            # Two dates identify one factor and leave the observation frequency unknown.
            read.return_value = b"\n".join(csv.splitlines()[:3])
            app.run()
            self.assertFalse(app.session_state["panel"]["frequency"])
            click(app, "factors")
            self.assertEqual(app.dataframe[0].value.shape, (1, 3))
            self.assertFalse(app.number_input)
            click(app, "next_idea")
            self.assertEqual(list(app.dataframe[0].value), ["Z-score", "View"])
            self.assertIsNone(app.selectbox(key="pc_view").value)

    def test_trade_idea_with_tied_factors_and_unavailable_ou(self):
        levels = TIED_LEVELS.set_axis(["DGS2", "DGS5", "DGS7"], axis=1)
        levels.index = pd.date_range("2024-01-05", periods=4, freq="W-FRI", name="date")
        with (patch.object(data, "local_files", return_value=["quotes.csv"]),
              patch.object(data, "read_local", return_value=levels.to_csv().encode())):
            app = dashboard()
            app.selectbox(key="pca_market").select("Other").run()
            app.multiselect(key="pca_files").set_value(["quotes.csv"]).run()
            click(app, "idea")
            self.assertEqual(app.selectbox(key="pc_view").options, ["Factor 3", "Existing portfolio"])
            table = app.dataframe[0].value
            self.assertEqual(list(table.index), ["Factor 3"])
            self.assertTrue(pd.isna(table.at["Factor 3", "Half-life (weeks)"]))
            app.selectbox(key="pc_view").select("PC3").run()
            app.selectbox(key="pc_direction").select("Increase").run()
            chart = app.echarts_chart(key="pc_idea_chart")
            self.assertEqual(chart.spec["yAxis"]["name"], "Quote change (percentage points)")
            self.assertEqual(list(plotted(chart).iloc[:, 0]), list(levels))
            self.assertEqual(len(app.dataframe), 1)
            self.assertEqual(app.button(key="next_maturities").label, "Asset Selection")
            click(app, "next_maturities")
            self.assertFalse(app.dataframe)
            app.multiselect(key="pc_legs").set_value(list(levels)).run()
            click(app, "next_hedge")
            self.assertIsNone(app.selectbox(key="pc_anchor").value)
            app.selectbox(key="pc_anchor").select("DGS7").run()
            app.number_input(key="pc_size").set_value(-2.).run()
            self.assertEqual(list(app.dataframe[0].value), ["Instrument", "Quote coefficient"])
            self.assertIn(r"P_t = -2\tilde q_{\text{DGS7},t}", app.latex[0].value)
            self.assertIn("expressed in %", app.caption[-1].value)
            click(app, "next_exposure")
            self.assertEqual(list(app.dataframe[1].value), ["Factor", "PCA-neutral R²", "Parallel-neutral R²"])
            self.assertEqual(app.dataframe[1].value.Factor.tolist(), ["Factor 3"])
            self.assertEqual(len(app.echarts_chart), 3)

            click(app, "sources")
            app.selectbox(key="pca_market").select("Yield curve").run()
            click(app, "idea")
            app.selectbox(key="pc_view").select("PC3").run()
            app.selectbox(key="pc_direction").select("Increase").run()
            yields = app.dataframe[1].value
            self.assertEqual(yields["Bond price"].tolist(), ["—", "—", "↓"])
            np.testing.assert_array_equal(yields["Yield change"].iloc[:2], [0, 0])

    def test_alignment_cutoff_and_units(self):
        x = b"date,x\n2024-01-04,4.18\n2024-01-05,4.2\n2024-01-10,-.01\n2024-01-12,5"
        y = b"date,y\n2024-01-04,.0418\n2024-01-10,.0421\n2024-01-12,.05"
        raw = b"date,x,y\n2024-01-04,4.18,.0418\n2024-01-05,4.2,\n2024-01-10,-.01,.0421\n2024-01-12,5,.05"
        cutoff = pd.Timestamp("2024-01-10")
        wide = data.parse_csv(raw, "curve.csv")
        series = {k: data.asof_quotes(wide, i, None, cutoff)[0] for i, k in wide.labels.items()}
        separate = {k: data.asof_quotes(data.parse_csv(b, k + ".csv"), 1, None, cutoff)[0]
                    for k, b in {"x": x, "y": y}.items()}
        levels = data.common_quotes(series, True)
        pd.testing.assert_frame_equal(levels, data.common_quotes(separate, True))
        self.assertEqual(list(levels.index.day), [4, 10])
        meta = pd.DataFrame({"Unit": ["%", "decimal"]}, index=["x", "y"])
        bp, _, _, unit = data.transform(levels, levels.iloc[:0], meta, "Yield curve")
        self.assertEqual(unit, "bp")
        np.testing.assert_array_equal(bp, [[418, 418], [-1, 421]])
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            data.transform(levels, levels.iloc[:0], meta, "Other")
        with self.assertRaisesRegex(ValueError, "missing column"):
            data.asof_quotes(wide, 4, "%", cutoff)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            data.asof_quotes(data.parse_csv(x + b"\n2024-01-04,0", "x.csv"), 1, "%", cutoff)

    def test_publication_timing_and_weekly_gaps(self):
        raw = (b"date,publication_date,v\n2024-01-01,2024-01-02,1\n2024-01-08,2024-02-01,9"
               b"\n2024-01-15,2024-01-16,3\n2024-01-22,2024-01-23,5")
        def dated(content):
            return data.asof_quotes(data.parse_csv(content, "v.csv"), 2, None, pd.Timestamp("2024-01-24"))
        eligible, _, _ = dated(raw)
        changed, later, _ = dated(raw + b"\n2024-01-26,2024-01-26,55")
        pd.testing.assert_series_equal(eligible, changed)
        self.assertEqual(eligible.attrs["digest"], changed.attrs["digest"])
        self.assertEqual(later.tolist(), [55])
        self.assertEqual(eligible.tolist(), [1, 3, 5])
        bounded, _, _ = data.asof_quotes(data.parse_csv(raw, "v.csv"), 2, None, pd.Timestamp("2024-01-23"),
                                         start=date(2024, 1, 8))
        pd.testing.assert_series_equal(bounded, eligible.iloc[1:])
        self.assertFalse(data.regular(eligible.index, "Weekly"))
        self.assertTrue(data.regular(eligible.index[1:], "Weekly"))
        eligible.attrs.update(declared_frequency=True, frequency="Weekly")
        self.assertEqual(data.date_span(eligible, *eligible.index[1:]).attrs["frequency"], "Weekly")

    def test_forward_intervals_and_cds_maturities(self):
        meta = pd.DataFrame(dict(File="quotes.csv", Column=["B", "A"], Unit="bp",
                                 Start=[1., 0.], End=[2., 1.]), index=["B", "A"])
        forward = data.coordinates(meta, "Swap forwards")
        self.assertEqual(list(forward.index), ["A", "B"])
        with self.assertRaisesRegex(ValueError, "consecutive"):
            data.coordinates(meta.assign(Start=[1.5, 0.]), "Swap forwards")
        cds = meta.assign(Maturity=5.)
        pd.testing.assert_frame_equal(data.coordinates(cds, "Sovereign CDS"), cds)
        with self.assertRaisesRegex(ValueError, "CDS"):
            data.coordinates(cds.assign(Maturity=[5., 10.]), "Sovereign CDS")


    def test_optional_volatility_loadings(self):
        file = "Swaptions_USD_5Y5Y_5Y10Y.csv"
        if not (data.RAW_DIR / file).is_file():
            self.skipTest("Local swaption data unavailable")
        app = dashboard()
        app.selectbox(key="pca_market").select("Volatility surface").run()
        app.multiselect(key="pca_files").set_value([file]).run()
        app.selectbox(key="pca_unit").select("volatility points").run()
        click(app, "structure")
        self.assertEqual([e.label for e in app.main.expander], ["Loading surface", "Loading pairs"])
        self.assertFalse(app.main.selectbox)
        basis = app.session_state["basis"]
        app.session_state["pc_loading_surface"] = app.session_state["pc_loading_pairs"] = True
        app.run()
        app.selectbox(key="pc_surface").select("PC2").run()
        grid = app.expander(key="pc_loading_surface").dataframe[0].value
        np.testing.assert_allclose(grid.loc[5, ["5Y", "10Y"]], basis["loadings"].PC2)
        pairs = plotted(app.echarts_chart(key="pc_loading_pair"))
        np.testing.assert_allclose(pairs.iloc[:, 1:], basis["loadings"])
        click(app, "sources")
        app.date_input(key="pca_start").set_value(basis["levels"].index[-2].date()).run()
        click(app, "structure")
        self.assertEqual([e.label for e in app.main.expander], ["Loading surface"])

    def test_surface_and_fixed_quote_scales(self):
        labels = ["USD_5Y10Y", "1M5Y"]
        surface = pd.DataFrame([data.instrument(k, "Volatility surface") for k in labels], index=labels)
        surface["File"], surface["Column"], surface["Unit"] = "vol.csv", surface.index, "bp"
        ordered = data.coordinates(surface, "Volatility surface")
        np.testing.assert_allclose(ordered[["Expiry", "Underlying"]], [[1/12, 5], [5, 10]])
        quotes = pd.DataFrame({"x": [2., 4., 8.], "y": [4., 2., 1.]})
        meta = pd.DataFrame({"Unit": ["USD", "USD"], "Direction": ["As quoted", "Reciprocal"]},
                            index=quotes.columns)
        levels, later, record, unit = data.transform(quotes.iloc[:2], quotes.iloc[2:], meta, "FX", 0)
        self.assertEqual(unit, "dimensionless")
        np.testing.assert_array_equal(levels, [[1, 1], [2, 2]])
        np.testing.assert_array_equal(later, [[4, 4]])
        np.testing.assert_array_equal(record.Base, [2, 4])
        np.testing.assert_array_equal(record.Scale, [.5, 4])


class DataChecks(unittest.TestCase):
    def test_require_panel(self):
        with (patch.object(data, "local_files", return_value=["a.csv"]),
              patch.object(data, "read_local", return_value=SIX_QUOTES),
              patch.object(diag, "stationarity") as tests):
            app = dashboard()
            self.assertEqual(app.title[0].value, "Sources")
            self.assertNotIn("construction", app.session_state)
            self.assertFalse(any(box.label == "Construction" for box in app.radio))
            app.multiselect(key="pca_files").set_value(["a.csv"]).run()
            self.assertEqual([msg.value for msg in app.info], ["Select at least two comparable series for PCA."])
            self.assertTrue(blocked(app, "spread", *RESEARCH_PAGES))
            self.assertNotIn("panel", app.session_state)
            tests.assert_not_called()

    def test_short_spread(self):
        series, _ = data.clean(data.parse_csv(SIX_QUOTES, "a.csv"), 1, "bp")
        series.attrs["frequency"] = "Daily"
        with patch.object(diag, "stationarity", wraps=diag.stationarity) as tests:
            app = seed_spread(dashboard(), series)
        for key, call, expected in zip(("full_history", "changes"), tests.call_args_list,
                                       (series, diag.changes(series)), strict=True):
            np.testing.assert_array_equal(observed(app.echarts_chart(key=key)), expected)
            np.testing.assert_array_equal(call.args[0], expected)
        self.assertEqual(app.selectbox(key="analysis_period").options, ["Full selected period", "Custom dates"])
        self.assertEqual(app.selectbox(key="analysis_period").value, "Full selected period")
        self.assertNotIn("markLine", app.echarts_chart(key="full_history").spec["series"][0])
        self.assertIn("150", app.session_state["detector_error"])
        self.assertEqual(app.dataframe[0].value["p-value"].tolist(), ["0.41468", "p > 0.10"])
        self.assertIn("Inconclusive", [t.value for t in app.main.text])
        self.assertTrue(blocked(app, *RESEARCH_PAGES))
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
        levels = data.common_quotes({"x": x, "y": y})
        meta = pd.DataFrame({"Unit": ["%", "decimal"]}, index=levels.columns)
        bp, _, _, unit = data.transform(levels, levels.iloc[:0], meta, "Yield curve")
        self.assertEqual(unit, "bp")
        np.testing.assert_allclose(bp.x - bp.y, [71, 72])
        np.testing.assert_allclose(diag.changes(bp.x - bp.y), [1])
        self.assertEqual((len(x), len(y)), (3, 2))
        meta.loc["y", "Unit"] = "USD"
        with self.assertRaises(ValueError):
            data.transform(levels, levels.iloc[:0], meta, "Other")
        meta.loc["x", "Unit"] = "USD"
        self.assertEqual(data.transform(levels, levels.iloc[:0], meta, "Other")[3], "USD")

    def test_as_quoted_and_explicit_units(self):
        raw = b"date,a,b,c\n2024-01-02,4.18%,3.47,1\n2024-01-03,4.20%,3.48,2"
        file = data.parse_csv(raw, "rates.csv")
        x, _ = data.clean(file, 1)
        self.assertEqual(x.attrs["unit"], "%")
        self.assertEqual(x.iloc[0], 4.18)
        self.assertEqual(data.clean(file, 2)[0].attrs["unit"], data.AS_QUOTED)
        self.assertEqual(data.clean(file, 2, "%")[0].attrs["unit"], "%")
        with self.assertRaisesRegex(ValueError, "Percent signs"):
            data.clean(file, 1, "bp")

    def test_shared_dates_independent_numbers(self):
        raw = b"date;x;y\n01/02/2024;1.222;1,002\n02/02/2024;1.201;1,010\n03/02/2024;1.199;1,020"
        with patch.object(data, "local_files", return_value=["a.csv"]), patch.object(data, "read_local", return_value=raw):
            app = dashboard()
            app.selectbox(key="pca_market").select("Other").run()
            app.multiselect(key="pca_files").set_value(["a.csv"]).run()
            app.selectbox(key="pca_unit").select("%").run()
            app.selectbox(key="pca_a.csv_date_format").select("Day first").run()
            app.selectbox(key="pca_x_decimal").select(".").run()
            app.selectbox(key="pca_y_decimal").select(",").run()
            app.checkbox(key="pca_weekly").uncheck().run()
            levels = app.session_state["panel"]["levels"]
            np.testing.assert_allclose(levels.x - levels.y, [.22, .191, .179])
            click(app, "individual")
            for name in levels:
                app.selectbox(key="pc_individual").select(name).run()
                self.assertEqual(len(app.echarts_chart), 2)
                for key, expected in (("levels", levels[name]), ("changes", diag.changes(levels[name]))):
                    np.testing.assert_allclose(observed(app.echarts_chart(key=key)), expected)
                    self.assertIn(diag.summary(expected), [t.value for t in app.text])
                self.assertEqual(app.echarts_chart(key="levels").spec["xAxis"], app.echarts_chart(key="changes").spec["xAxis"])
            click(app, "sources")
            pd.testing.assert_frame_equal(app.session_state["panel"]["levels"], levels)
            self.assertTrue(blocked(app, "spread", *RESEARCH_PAGES))
            click(app, "next_structure")
            self.assertEqual(app.title[0].value, "Factor Structure")
            confirm_portfolio(app, {"x": 1., "y": -1.})
            self.assertEqual(app.title[0].value, "Spread")
            delta = levels.x - levels.y
            np.testing.assert_allclose(observed(app.echarts_chart(key="full_history")), delta - delta.mean())
            self.assertTrue(blocked(app, *RESEARCH_PAGES))

    def test_file_first_refresh_and_failed_read(self):
        files = {"a.csv": b"date,note,DGS2,DGS5,empty\n2024-01-01,a,0,3,.\n2024-01-08,b,-1,2,"}
        with (patch.object(data, "local_files", lambda: sorted(files)),
              patch.object(data, "read_local", side_effect=lambda name: files[name]) as read):
            app = dashboard()
            read.assert_not_called()
            app.multiselect(key="pca_files").set_value(["a.csv"]).run()
            read.assert_called_once_with("a.csv")
            self.assertEqual(app.multiselect(key="pca_columns").options, ["DGS2", "DGS5"])
            self.assertEqual(app.session_state["panel"]["levels"].DGS2.tolist(), [0, -100])
            files["a.csv"] = b"bad"
            app.run()
            self.assertTrue(app.error or app.warning)
            self.assertFalse(app.echarts_chart or app.exception)
            self.assertNotIn("panel", app.session_state)
            files["b.csv"] = b"date,y\n2024-01-01,0"
            app.run()
            self.assertIn("b.csv", app.multiselect(key="pca_files").options)
            app.multiselect(key="pca_files").set_value(["b.csv"]).run()
            del files["b.csv"]
            read.side_effect = FileNotFoundError("b.csv")
            app.run()
            self.assertTrue(app.warning)
            self.assertFalse(app.echarts_chart or app.exception)

    def test_date_range_and_reset(self):
        levels = pd.Series([1., 3., 6., 0.], name="Basket",
                           index=pd.to_datetime(["2024-01-02", "2024-01-04", "2024-01-05", "2024-01-08"]))
        levels.attrs.update(unit="bp", frequency="Daily")
        app = seed_spread(dashboard(), levels)
        period = (date(2024, 1, 3), date(2024, 1, 5))
        custom_dates(app, period[:1])
        full = plotted(app.echarts_chart(key="full_history"))
        self.assertEqual(full.value.tolist(), levels.tolist())
        self.assertTrue(app.button(key="diagnostics").disabled)
        app.date_input(key="dates").set_value(period).run()
        pd.testing.assert_frame_equal(plotted(app.echarts_chart(key="full_history")), full)
        self.assertEqual(plotted(app.echarts_chart(key="changes")).value.tolist(), [3])
        self.assertIn(diag.summary(pd.Series([3, 6])), [t.value for t in app.text])
        app.date_input(key="dates").set_value((date(2024, 1, 6), date(2024, 1, 7))).run()
        self.assertFalse(app.exception or app.dataframe)
        pd.testing.assert_frame_equal(plotted(app.echarts_chart(key="full_history")), full)
        app.date_input(key="dates").set_value((period[1], period[1])).run()
        for table in app.dataframe:
            self.assertTrue(table.value["Decision at 5%"].isna().all())
        self.assertIn("Inconclusive", [t.value for t in app.main.text])
        app.selectbox(key="analysis_period").select("Full selected period").run()
        self.assertFalse(app.date_input)
        self.assertEqual(app.session_state["bounds"], (0, 4))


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
        with self.assertRaisesRegex(ValueError, "requires 150 spread observations"):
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
        (mean, caption), (sd, note) = diag.estimates(levels, table)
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
        empirical = list(diag.estimates(levels, table))
        fitted = list(diag.estimates(levels, table, fit=fit))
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
            mean, sd = [f["series"][1] for f, _ in diag.estimates(levels, table, fit=fit)]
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
            for figure, caption in diag.estimates(spread, table):
                self.assertNotIn("FIGURE", caption.upper())
                points = figure["dataset"]["source"]
                self.assertEqual(points["count"].tolist(), expected)
                np.testing.assert_array_equal(points.level, table.index)

    @unittest.skipUnless("T10Y2Y.csv" in data.local_files(), "Local CSV unavailable")
    def test_inconclusive_spread(self):
        full, _ = data.clean(data.parse_csv(data.read_local("T10Y2Y.csv"), "T10Y2Y.csv"), 1, "bp")
        sample = full.loc["2024"]
        sample.attrs["frequency"] = "Daily"
        app = seed_spread(dashboard(), sample)
        self.assertIn("First differences", [x.label for x in app.expander])
        tests, differences = [t.value for t in app.dataframe if "Test" in t.value]
        self.assertEqual(tests.Test.tolist(), ["ADF", "KPSS (AR(1) prewhitening)"])
        np.testing.assert_allclose(tests.Statistic, [-.198316703, .0333007636762])
        self.assertEqual(tests["Lags / bandwidth"].tolist(), [2, 5])
        self.assertEqual(tests["p-value"].tolist(), ["0.93872", "p > 0.10"])
        self.assertEqual(tests["Decision at 5%"].tolist(), ["Do not reject H0", "Do not reject H0"])
        np.testing.assert_allclose(differences.Statistic, [-12.75521255, .149389474396])
        self.assertEqual(differences["Lags / bandwidth"].tolist(), [1, 4])
        self.assertIn("Inconclusive", [t.value for t in app.main.text])
        self.assertTrue(blocked(app, *RESEARCH_PAGES))
        self.assertNotIn("fit", app.session_state)

    @unittest.skipUnless("T10Y2Y.csv" in data.local_files(), "Local CSV unavailable")
    def test_change_and_coefficient_views(self):
        # Exercise the numerical references independently of the statistical gate.
        file = data.parse_csv(data.read_local("T10Y2Y.csv"), "T10Y2Y.csv")
        series = data.clean(file, 1, "bp")[0].loc["2024"] / 100  # Percent reference values.
        series.attrs["unit"] = "%"
        starts, fit = series.iloc[:-1], models.fit_ou(series)
        annual = models.annualize(fit, 252)
        table = diag.buckets(series)
        fitted = list(diag.estimates(series, table, fit=fit))
        for i, (chart, _) in enumerate(fitted):
            x, y = np.array(chart["series"][1]["data"]).T
            np.testing.assert_allclose(x, [starts.min(), starts.max()])
            expected = (1 - fit["b"]) * (fit["mu"] - x) if i == 0 else np.sqrt(fit["v"])
            np.testing.assert_allclose(y, expected)
        charts = [c for c, _ in diag.estimates(series, table, annual=annual)]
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

    def test_variance_changes_leave_menu_unchanged(self):
        observations = sunspots.load_pandas().data.iloc[-220:]
        levels = observations.SUNACTIVITY.copy()
        levels.index = pd.to_datetime(observations.YEAR.astype(int).astype(str) + "-12-31")
        levels.attrs.update(unit="count", frequency="Annual")
        detect = self.enterContext(patch.object(breaks, "level_breaks", return_value=()))
        app = seed_spread(dashboard(), levels)
        self.assertFalse(app.session_state["splits"])
        self.assertEqual(app.selectbox(key="analysis_period").options, ["Full selected period", "Custom dates"])
        self.assertEqual(app.selectbox(key="analysis_period").value, "Full selected period")
        self.assertEqual(len(app.echarts_chart(key="full_history").spec["series"][0]["markLine"]["data"]), 1)
        self.assertEqual(len(app.dataframe), 2)

        # A fresh source defaults to its latest period and stays there even when the tests fail.
        app.selectbox(key="analysis_period").select("Custom dates").run()
        detect.return_value = (110,)
        seed_spread(app, levels.rename("New position"))
        self.assertEqual(app.session_state["bounds"], (110, 220))
        self.assertEqual(len(app.session_state["tests"]), 2)
        self.assertTrue(blocked(app, *RESEARCH_PAGES))
        click(app, "spread")
        self.assertEqual(app.selectbox(key="analysis_period").value, "1899-12-31 to 2008-12-31")
        self.assertTrue(any("insufficient evidence" in t.value for t in [*app.text, *app.warning]))
        self.assertEqual(detect.call_count, 2)

    def test_periods_and_gate(self):
        observations = macrodata.load_pandas().data
        levels = observations.infl.copy()
        dates = observations[["year"]].assign(month=3 * observations.quarter, day=1)
        levels.index = pd.to_datetime(dates) + pd.offsets.MonthEnd()
        levels.attrs.update(unit="%", frequency="Quarterly")
        detect = self.enterContext(patch.object(breaks, "level_breaks", return_value=(58, 94)))
        app = seed_spread(dashboard(), levels)
        self.assertEqual(app.session_state["bounds"], (94, 203))
        self.assertFalse(app.button(key="diagnostics").disabled)
        click(app, "spread")
        periods = app.selectbox(key="analysis_period")
        self.assertEqual(periods.value, "1982-09-30 to 2009-09-30")
        self.assertEqual(periods.options, ["Full selected period", "1959-03-31 to 1973-06-30",
                                          "1973-09-30 to 1982-06-30", "1982-09-30 to 2009-09-30", "Custom dates"])
        periods.select("Full selected period").run()
        self.assertEqual(app.dataframe[1].value["Decision at 5%"].tolist(), ["Reject H0", "Do not reject H0"])
        self.assertTrue(blocked(app, *RESEARCH_PAGES))
        self.assertTrue(any("one estimated segment" in t.value for t in [*app.text, *app.warning]))
        full = observed(app.echarts_chart(key="full_history"))
        table = app.dataframe[0].value
        self.assertEqual(table.Observations.tolist(), [58, 36, 109])
        groups = [full.iloc[:58], full.iloc[58:94], full.iloc[94:]]
        np.testing.assert_allclose(table.Mean, [g.mean() for g in groups])
        np.testing.assert_allclose(table["Std. dev."], [g.std() for g in groups])
        dates = plotted(app.echarts_chart(key="full_history")).iloc[:, 0]
        marks = app.echarts_chart(key="full_history").spec["series"][0]["markLine"]["data"]
        self.assertEqual([m["xAxis"] for m in marks if isinstance(m, dict)], dates.iloc[[58, 94]].tolist())
        means = [[p["coord"] for p in m] for m in marks if isinstance(m, list)]
        np.testing.assert_allclose(means, [[[dates.iloc[a], g.mean()], [dates.iloc[b], g.mean()]]
                                           for a, b, g in zip([0, 58, 94], [57, 93, 202], groups)])
        app.selectbox(key="analysis_period").select(periods.options[2]).run()
        self.assertFalse(app.button(key="diagnostics").disabled)
        self.assertFalse(app.button(key="estimation").disabled)
        self.assertTrue(blocked(app, *RESEARCH_PAGES[2:]))
        self.assertNotIn("fit", app.session_state)
        click(app, "diagnostics")
        self.assertEqual(app.dataframe[0].value.Observations.sum(), 35)
        click(app, "estimation")
        click(app, "estimate")
        selection = app.session_state["selection"]
        self.assertAlmostEqual(selection["ou"]["b"], .55524855879213)
        details = next(x for x in app.expander if x.label == "Model selection details")
        self.assertEqual(details.label, "Model selection details")
        self.assertFalse(details.proto.expanded)
        self.assertEqual(len(details.dataframe[0].value), len(selection["rows"]))
        click(app, "precision")
        if "fit" not in app.session_state:
            click(app, "use_ou")
        self.assertIs(app.session_state["fit"], selection["ou"])
        self.assertTrue(any("1982-06-30" in t.value for t in app.caption))
        click(app, "distributions")
        self.assertTrue(any("1982-06-30" in t.value for t in app.text))
        self.assertEqual(app.echarts_chart(key="densities").spec["series"][-1]["markLine"]["data"],
                         [{"xAxis": 10.39}])
        click(app, "passage")
        self.assertIsNone(app.number_input(key="passage_target").value)
        app.number_input(key="passage_target").set_value(9.5).run()
        app.number_input(key="passage_stop").set_value(0.).run()
        click(app, "spread")
        self.assertEqual(app.selectbox(key="analysis_period").value, periods.options[2])
        app.session_state["simulation"] = app.session_state["passage_result"] = {}
        app.selectbox(key="analysis_period").select(periods.options[1]).run()
        self.assertTrue(blocked(app, *RESEARCH_PAGES))
        for key in ("selection", "active_model", "fit", "view", "simulation",
                    "passage_result", "passage_target", "passage_stop"):
            self.assertNotIn(key, app.session_state)
        pd.testing.assert_series_equal(observed(app.echarts_chart(key="full_history")), full)
        line = app.echarts_chart(key="full_history").spec["series"][0]
        self.assertEqual(line["markLine"]["data"], marks)
        self.assertEqual(line["markArea"]["data"], [[{"xAxis": dates.iloc[0]}, {"xAxis": dates.iloc[57]}]])
        pd.testing.assert_frame_equal(app.dataframe[0].value, table)
        pd.testing.assert_series_equal(observed(app.echarts_chart(key="changes")), groups[0].diff().iloc[1:])
        # A different calendar range retaining exactly the same observations reuses the tests.
        cached = app.session_state["tests"].copy()
        custom_dates(app, (date(1959, 3, 31), date(1973, 7, 1)))
        self.assertEqual(len(app.session_state["tests"]), 8)
        for key, result in cached.items():
            self.assertIs(app.session_state["tests"][key], result)
        app.date_input(key="dates").set_value((date(1973, 6, 30), date(1982, 6, 30))).run()
        self.assertTrue(any("one estimated segment" in t.value for t in [*app.text, *app.warning]))
        self.assertTrue(blocked(app, *RESEARCH_PAGES))
        for page in RESEARCH_PAGES:
            app.session_state["page"] = page
            app.run()
            self.assertTrue(any("Spread" in msg.value for msg in app.info))
            self.assertFalse(app.echarts_chart or app.exception)
        detect.assert_called_once()
        np.testing.assert_array_equal(detect.call_args.args[0], full)

    @unittest.skipUnless({TREASURY, "DGS10.csv", "T10Y2Y.csv"} <= set(data.local_files()), "Local CSVs unavailable")
    def test_treasury_workflow(self):
        app = dashboard()
        app.multiselect(key="pca_files").set_value([TREASURY]).run()
        self.assertEqual(len(app.multiselect(key="pca_columns").options), 8)
        app.multiselect(key="pca_columns").set_value(["DGS10", "DGS2"]).run()
        app.checkbox(key="pca_weekly").uncheck().run()
        wide = app.session_state["panel"]["levels"]
        self.assertEqual(list(wide), ["DGS2", "DGS10"])
        self.assertEqual(diag.buckets(wide.DGS10, 3)["count"].tolist(), [2258, 3359, 884])
        self.assertAlmostEqual((wide.DGS10 - wide.DGS2).iloc[-1], 71)
        self.assertTrue(blocked(app, "spread", *RESEARCH_PAGES))

        # Combine two files and use explicit weights at their common dates.
        app.multiselect(key="pca_files").set_value(["DGS10.csv", TREASURY]).run()
        ten = "DGS10 (DGS10.csv)"
        app.multiselect(key="pca_columns").set_value([ten, "DGS2"]).run()
        app.checkbox(key="pca_weekly").uncheck().run()
        app.checkbox(key="pca_equal_time").check().run()
        levels = app.session_state["panel"]["levels"]
        self.assertEqual(app.session_state["panel"]["frequency"], "Daily")
        np.testing.assert_array_equal(levels.index, wide.index)
        np.testing.assert_allclose(levels, wide)
        confirm_portfolio(app, {ten: 1., "DGS2": -1.})
        full = observed(app.echarts_chart(key="full_history"))
        raw = levels[ten] - levels.DGS2
        np.testing.assert_allclose(full, raw - raw.mean(), atol=1e-12)
        self.assertEqual(diag.buckets(full)["count"].sum(), len(full) - 1)
        custom_dates(app, REFERENCE_DATES)
        pd.testing.assert_series_equal(observed(app.echarts_chart(key="full_history")), full)
        span = slice(*map(pd.Timestamp, REFERENCE_DATES))
        pair = full.loc[span]
        self.assertEqual(len(pair), 5253)
        np.testing.assert_allclose(observed(app.echarts_chart(key="changes")), pair.diff().iloc[1:], atol=1e-12)
        tests, differences = [t.value for t in app.dataframe if "Test" in t.value]
        np.testing.assert_allclose(tests.Statistic, [-1.54138482, .0797110423075])
        self.assertEqual(tests["Lags / bandwidth"].tolist(), [26, 22])
        np.testing.assert_allclose(differences.Statistic, [-13.43173623, .107174195050])
        self.assertEqual(differences["Lags / bandwidth"].tolist(), [25, 22])
        self.assertIn("Inconclusive", [t.value for t in app.text])
        self.assertTrue(blocked(app, *RESEARCH_PAGES))
        self.assertNotIn("fit", app.session_state)
        # Compare the fixed projection with the published, uncentred spread.
        supplied = data.clean(data.parse_csv(data.read_local("T10Y2Y.csv"), "T10Y2Y.csv"), 1, "bp")[0].loc[span]
        np.testing.assert_array_equal(pair.index, supplied.index)
        np.testing.assert_allclose(pair + raw.mean(), supplied, atol=1e-12)
        app.date_input(key="dates").set_value((date(2025, 4, 1), date(2025, 6, 30))).run()
        click(app, "estimation")
        with patch.object(models, "select_model", wraps=models.select_model) as fit:
            click(app, "estimate")
            sample, = fit.call_args.args
            expected = pair.loc["2025-04":"2025-06"]
            np.testing.assert_array_equal(sample.index, expected.index)
            np.testing.assert_array_equal(sample, expected)
            self.assertEqual(sample.attrs["unit"], "bp")
            self.assertAlmostEqual(app.session_state["selection"]["ou"]["b"], .7143844926422788)
            # Carry the actual optimizer output through all four downstream pages.
            winner = app.session_state["selection"]["winner"]
            self.assertFalse(models.is_ou(winner))
            click(app, "precision")
            if "fit" not in app.session_state:
                select(app, "Active model", "Selected model")
            self.assertIs(app.session_state["fit"], winner)
            for page, key, count, run, result in (
                ("precision", "simulations", 3, "run", "simulation"),
                ("distributions", "forward_count", 200, "run_forecast", "forecast"),
                ("passage", "passage_count", 200, "run_passage", "passage_result"),
            ):
                if page != "precision":
                    click(app, page)
                app.number_input(key=key).set_value(count).run()
                click(app, run)
                self.assertIn(result, app.session_state)
                self.assertIs(app.session_state["fit"], winner)
            click(app, "execution")
            self.assertTrue(app.button(key="evaluate").disabled)
            select(app, "Direction", "Short spread")
            select(app, "Stop type", "Moving 2 SD band")
            select(app, "Size rule", "One unit")
            click(app, "evaluate")
            self.assertIs(app.session_state["fit"], winner)
            self.assertEqual(app.dataframe[0].value.Plan.tolist(), ["Your plan", "Hold to horizon"])
            fit.assert_called_once()
        click(app, "individual")
        self.assertEqual(len(plotted(app.echarts_chart(key="levels"))), len(levels))
        click(app, "sources")
        app.multiselect(key="pca_files").set_value(["T10Y2Y.csv"]).run()
        self.assertTrue(blocked(app, "spread", *RESEARCH_PAGES))
        self.assertNotIn("selection", app.session_state)
        self.assertNotIn("execution_result", app.session_state)
        self.assertFalse(app.exception or app.error)


class BondChecks(unittest.TestCase):
    def setUp(self):
        self.date = pd.Timestamp("2025-01-03")
        self.weights = pd.Series([.5, -1.], index=["2Y", "5Y"])
        self.quotes = pd.DataFrame(dict(Curve=["5Y", "2Y", "2Y"], ID=["B", "A", "C"], Quote=self.date,
                                        Currency="EUR", Maturity=["2030-01-05", "2027-01-01", "2027-03-04"],
                                        Spread=[1., -2., 3.], Use=[True, True, False]))
        self.terms = self.select().assign(BPV=[.02, 5.], Face=[100., 10_000.], Lot=np.nan)

    def select(self, **edits):
        return pca.bond_issues(self.quotes.assign(**edits), self.weights.index, self.date, "EUR")

    def test_selected_issues(self):
        self.assertEqual(self.terms["ID"].tolist(), ["A", "B"])
        for column, value in [("Currency", "USD"), ("Quote", self.date - pd.Timedelta(days=1)),
                              ("Spread", np.nan), ("ID", "A"), ("Use", False)]:
            with self.subTest(column=column), self.assertRaises(ValueError):
                self.select(**{column: value})

    def test_signed_face_and_scale(self):
        weights = pca.quote_weights([-80, 100, -58], [1.98, 4.86, 6.62], [100]*3, 4.86)
        np.testing.assert_allclose(weights, [.326, -1, .790], atol=.0005)
        with self.assertRaises(ValueError):
            pca.quote_weights([1], [np.nan], [100], 1)
        with self.assertRaises(ValueError):
            pca.bond_size(self.weights, self.terms, None, 100)
        for side in (-1, 1):
            scale, bonds = pca.bond_size(self.weights, self.terms, side, 200_000, "5Y")
            self.assertEqual(scale, 100)
            np.testing.assert_allclose(bonds["Ideal"], [-side*250_000, side*200_000])
            np.testing.assert_allclose(bonds["Exposure"], side*self.weights)
            _, same = pca.bond_size(2*self.weights, self.terms, side, scale/2)
            np.testing.assert_allclose(same["Traded"], bonds["Ideal"])
        for field in ("Face", "BPV", "Lot"):
            with self.assertRaises(ValueError):
                pca.bond_size(self.weights, self.terms.assign(**{field: 0}), 1, 10)

    def test_traded_carry(self):
        _, positions = pca.bond_size(self.weights, self.terms.assign(Lot=[300_000, 10_000]), 1, 100)
        np.testing.assert_allclose(positions["Exposure"], [.6, -1.])
        end = pca.carry_date(self.date, 12, "Weekly")
        self.assertEqual((end - self.date).days, 84)
        quotes = positions.assign(Horizon=end, Entry=[100, 10_000], Roll=[100.5, 10_005],
                                  Flows=[1., 0.], Funding=[20., -15.])
        np.testing.assert_allclose(pca.bond_carry(positions, end, quotes), [-4480., 85.])
        np.testing.assert_equal(pca.bond_carry(positions, self.date, None).to_numpy(), [0., 0.])
        for bad in (dict(Horizon=self.date), dict(Traded=1), dict(Funding=np.nan), dict(Face=100)):
            with self.assertRaises(ValueError):
                pca.bond_carry(positions, end, quotes.assign(**bad))
        with self.assertRaisesRegex(ValueError, "redemption"):
            pca.bond_carry(positions, positions["Maturity"].min(), quotes)
        with self.assertRaises(ValueError):
            pca.carry_date(self.date, 5, "Daily")
        self.assertEqual(pca.carry_date(self.date, 5, "Daily", date(2025, 1, 10)), self.date + pd.Timedelta(7, "D"))
        _, rounded = pca.bond_size(self.weights, self.terms.assign(Lot=[600_000, 10_000]), 1, 100)
        np.testing.assert_allclose(rounded["Exposure"], [0., -1.])
        with self.assertRaisesRegex(ValueError, "rounded to zero"):
            pca.bond_carry(rounded, end, quotes.assign(Traded=rounded["Traded"]))

    def test_reference_horizons(self):
        def stats(t):
            return models.passage_statistics(t, 10, [10], discrete=True)
        paths: dict = dict(reference=3, grid={3: stats([1]*9 + [np.inf])}, bridge={3: stats([.5, .7])})
        restricted, mean, slow = pca.carry_horizons(paths, True)
        self.assertEqual((restricted["mean"], mean, slow), (1.9, None, 1.))
        self.assertEqual(pca.carry_horizons(paths, False)[1:], (.6, .7))
        paths["grid"][3] = stats([1]*8 + [np.inf]*2)
        self.assertEqual(pca.carry_horizons(paths, True)[1:], (None, np.inf))


class PrecisionChecks(unittest.TestCase):
    inflation = macrodata.load_pandas().data.infl.to_numpy()

    def test_fixed_nonlinear_likelihood(self):
        x = self.inflation
        fit: dict = dict(mean="threshold", variance="garch", student=True, scale=12.,
                   params=dict(m=3., r0=.6, r1=.3, omega=5., alpha=.1, beta=.6, nu=6.))
        with (patch.object(models, "_optimize", side_effect=AssertionError),
              patch.object(models, "_starts", wraps=models._starts) as starts):
            estimate = models.refit(x, fit)
        p = estimate["params"]
        self.assertEqual(p.keys(), fit["params"].keys())
        self.assertEqual(estimate["scale"], x[:-1].std())
        self.assertNotIn("half_life", estimate)
        _, warm, initial = starts.call_args.args
        self.assertAlmostEqual(warm["m"], (3. - x[:-1].mean()) / estimate["scale"])
        self.assertAlmostEqual(warm["omega"], 5. / estimate["scale"]**2)
        v = models.fit_ou(x)["v"]
        self.assertAlmostEqual(initial, v / estimate["scale"]**2)
        change = (np.where(x[:-1] < p["m"], p["r0"], p["r1"]) - 1) * (x[:-1] - p["m"])
        e = np.diff(x) - change
        h = []
        for last in np.r_[v, e[:-1]**2]:
            h.append(p["omega"] + p["alpha"] * last + p["beta"] * (h[-1] if h else v))
        np.testing.assert_allclose(estimate["h"], h)
        nu = p["nu"]
        ll = t.logpdf(e, nu, scale=np.sqrt(np.array(h)*(nu-2)/nu)).sum()
        self.assertAlmostEqual(estimate["ll"], ll)

    def test_student_refit_retains_best_valid_start(self):
        from scipy.optimize import OptimizeResult

        x = self.inflation
        v = models.fit_ou(x)["v"]
        p = dict(m=3., r0=.6, omega=.2, alpha=.1, beta=.6, nu=6.)
        fit = dict(mean="linear", variance="garch", student=True, params=p)

        # Control optimizer outcomes while evaluating the actual Student-t likelihood.
        def solve(loss, start, *, bounds, **kwargs):
            retry = start[-1] == bounds[-1][1]
            if retry and case == "exception":
                raise RuntimeError("Failed retry")
            params = dict(p, **trial) if retry else p
            theta = list(models._encode(params, v).values())
            theta[0] = start[0]  # The centre is already in sample units.
            return OptimizeResult(x=theta, fun=loss(theta), success=not (retry and case == "nonconvergence"))

        for case, trial, expected in (
            ("worse", dict(omega=.05), .2),
            ("exception", {}, .2),
            ("nonconvergence", dict(omega=1.), .2),
            ("unidentified", dict(omega=v, alpha=0., beta=0.), .2),
            ("better", dict(omega=1.), 1.),
            ("boundary", dict(omega=1., alpha=0.), 1.),
        ):
            with self.subTest(case=case), patch.object(models, "minimize", side_effect=solve):
                result = models.refit(x, fit)
                self.assertAlmostEqual(result["params"]["omega"], expected)
                self.assertEqual(result["status"], "Boundary" if case == "boundary" else "Fitted")
                self.assertAlmostEqual(result["params"]["nu"], 6.)

    def test_precision_history_and_derived_values(self):
        x = self.inflation
        fit = dict(mean="linear", variance="garch", student=True, scale=x[:-1].std(),
                   params=dict(m=3., r0=.6, omega=1., alpha=.1, beta=.6, nu=6.))
        initial = models.fit_ou(x)["v"]
        updates = []
        with (patch.object(models, "refit", wraps=models.refit) as refit,
              patch.object(models, "select_model", side_effect=AssertionError),
              patch.object(models, "linearity_test", side_effect=AssertionError),
              patch.object(breaks, "level_breaks", side_effect=AssertionError),
              patch.object(diag, "stationarity", side_effect=AssertionError)):
            result = models.precision(x, fit, 3, initial=initial, progress=updates.append)
        paths = np.array([call.args[0] for call in refit.call_args_list])
        self.assertEqual(paths.shape, (3, len(x)))
        self.assertTrue(all(call.args[1] is fit for call in refit.call_args_list))
        np.testing.assert_array_equal(paths[:, 0], np.repeat(x[0], 3))
        z = np.random.default_rng([42, 3, 1]).standard_t(6., 3) * np.sqrt(4/6)
        np.testing.assert_allclose(paths[:, 1], x[0] + .4*(3. - x[0]) + np.sqrt(1 + .7*initial)*z)
        self.assertEqual(updates[-1], 1.)
        self.assertEqual(sum(result["status"].values()), 3)
        self.assertEqual(len(result["refits"]), 3)
        draws = dict(zip(result["parameters"], result["refits"].T))
        np.testing.assert_allclose(draws["half_life"], np.log(.5)/np.log(draws["r0"]))
        self.assertAlmostEqual(result["summary"][-1, 0], draws["half_life"].std(ddof=1))

    def test_precision_partial_and_failed_refits(self):
        x = self.inflation[58:94]
        fit = dict(mean="linear", variance="constant", student=True, scale=1.,
                   params=dict(m=8., r0=.55, omega=6., nu=6.))
        self.assertTrue(np.isnan(models.refit(x, fit)["params"]["nu"]))
        with patch.object(models, "path_batches", return_value=[np.stack([x, x+1, np.ones_like(x)])]):
            result = models.precision(x, fit, 3)
        self.assertEqual(result["status"]["Failed"], 1)
        self.assertEqual(result["status"]["Gaussian limit"], 2)
        self.assertEqual(result["counts"].tolist(), [2, 2, 2, 0, 2])
        self.assertTrue(np.isnan(result["summary"][3]).all())
        self.assertAlmostEqual(result["summary"][0, 0], np.sqrt(.5), places=3)
        with patch.object(models, "refit", side_effect=models._Unidentified("Unsupported slopes")):
            result = models.precision(x, fit, 2)
        self.assertEqual(result["status"]["Unidentified"], 2)
        self.assertIsNone(result["summary"])
        self.assertEqual(result["refits"].shape, (0, 5))

    def test_exact_ou_winner_bootstrap(self):
        x = self.inflation
        ou = models.fit_ou(x)
        winner = dict(mean="linear", variance="constant", student=False,
                      params=dict(m=ou["mu"], r0=ou["b"], omega=ou["v"]))
        np.testing.assert_array_equal(models.precision(x, winner, 8)["refits"],
                                      models.precision(x, ou, 8)["refits"])


class ModelChecks(unittest.TestCase):
    @unittest.skipUnless({TREASURY, "DGS10.csv"} <= set(data.local_files()), "Local CSVs unavailable")
    def test_treasury_ou_references(self):
        file = data.parse_csv(data.read_local(TREASURY), TREASURY)
        columns = {label: pos for pos, label in file.labels.items()}
        x, y = [data.clean(file, columns[name], "%")[0] for name in ("DGS10", "DGS2")]
        both = data.common_quotes({"DGS10": x, "DGS2": y})
        full = (both.DGS10 - both.DGS2) * 100
        annual = models.annualize(models.fit_ou(full), 252)
        np.testing.assert_allclose(list(annual.values()), [115.29012802, .0008625848455 * 252,
                                   3.915011845 * np.sqrt(252), 803.56985656, 803.56985656 / 252])
        file = data.parse_csv(data.read_local("DGS10.csv"), "DGS10.csv")
        both = data.common_quotes({"DGS10": data.clean(file, 1, "%")[0], "DGS2": y})
        pair = (both.DGS10 - both.DGS2).loc[slice(*map(pd.Timestamp, REFERENCE_DATES))] * 100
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
        result, variance = models.conditional_distributions(fit, x, steps)
        result.update(models.trade_ratios(result, steps, 252, 1))
        np.testing.assert_allclose([result["change"][0], result["sd"][0]], models.moments(fit, x))
        self.assertAlmostEqual(variance, fit["sigma"]**2 / (2 * fit["k"]))
        np.testing.assert_allclose(result["mean"][1:], [(x + fit["mu"]) / 2, fit["mu"]])
        np.testing.assert_allclose(result["sd"][1:]**2, [.75 * variance, variance])

        bp, bp_variance = models.conditional_distributions(models.fit_ou(100 * levels), 100 * x, steps)
        bp.update(models.trade_ratios(bp, steps, 252, 1))
        self.assertAlmostEqual(bp_variance, 10000 * variance)
        for key in result:
            scale = 100 if key in ("mean", "change", "sd") else 1
            np.testing.assert_allclose(bp[key], scale * result[key])

    def test_direction_and_small_tails(self):
        fit = dict(mu=0, k=np.log(2), v=1)
        for x, side in ((-20, 1), (0, None), (20, -1)):
            result, _ = models.conditional_distributions(fit, x, 1)
            ratios = models.trade_ratios(result, 1, 52, side)
            expected = abs(x) / 2 if side else np.nan
            np.testing.assert_allclose([r[0] for r in ratios.values()], [expected, expected * np.sqrt(52)])
            up, down = result["increase"][0], result["decrease"][0]
            self.assertAlmostEqual(up + down, 1)
            self.assertEqual(np.sign(result["change"][0]), -np.sign(x))
            self.assertEqual(np.sign(up - .5), -np.sign(x))
            if x:
                np.testing.assert_allclose(min(up, down), 7.61985302416047e-24)  # Ten standard deviations.
            else:
                self.assertEqual((up, down), (.5, .5))

    @staticmethod
    def book_fit(year):
        # Published EUR minus GBP 5Y5Y calibration, converted to observation steps.
        k = 16.5 / year
        return dict(mu=1.046, k=k, v=28.25**2 * -np.expm1(-2 * k) / (2 * 16.5))

    def test_book_convergence_sharpe(self):
        year = data.FREQUENCIES["Daily"]
        steps = [5, 21, 63, year]
        result, _ = models.conditional_distributions(self.book_fit(year), 12.35, steps)
        ratios = models.trade_ratios(result, steps, year, -1)
        raw, annual = ratios["sharpe"], ratios["annualized_sharpe"]
        np.testing.assert_allclose(raw, -result["change"] / result["sd"])
        # Trading-day horizons only approximate the calendar fractions used below.
        np.testing.assert_allclose(raw[:3], [.91, 1.78, 2.26], rtol=.02)
        np.testing.assert_allclose(annual[:3], [6.56, 6.12, 4.50], rtol=.02)
        self.assertTrue(np.all(np.diff(raw) > 0))
        self.assertTrue(np.all(np.diff(annual) < 0))
        self.assertEqual(raw[-1], annual[-1])

    def test_book_calendar_calibration(self):
        from scipy.integrate import quad
        from scipy.special import erfcx

        year, x = 365, 12.35
        fit = self.book_fit(year)
        mu, k = fit["mu"], fit["k"]
        self.assertAlmostEqual(np.log(2) / k, 15.3332558124)
        steps = year / np.array([52., 12., 4.])
        values, _ = models.conditional_distributions(fit, x, steps)
        ratios = models.trade_ratios(values, steps, year, -1)
        np.testing.assert_allclose(values["increase"], [.18094526, .03793832, .01185550], atol=1e-8)
        np.testing.assert_allclose(ratios["sharpe"], [.91176865, 1.77512874, 2.26177989], atol=1e-8)
        np.testing.assert_allclose(ratios["annualized_sharpe"], [6.57485721, 6.14922634, 4.52355978], atol=1e-8)

        # Exact continuous OU hitting times in calendar days, from the backward equation.
        scale = np.sqrt(16.5) / 28.25
        hi = (x - mu) * scale
        exact = {}
        for level, expected in ((7., 11.3167982163), (mu, 34.1655930252)):
            exact[level] = quad(erfcx, (level - mu) * scale, hi)[0] * np.sqrt(np.pi) / k
            self.assertAlmostEqual(exact[level], expected)

        # The path reaches 7 before the mean, so this survival integral bounds both omitted tails.
        def survival(t):
            return math.erf(hi * math.exp(-k*t) / math.sqrt(-math.expm1(-2*k*t)))

        tail = quad(survival, year, np.inf, epsabs=1e-12)[0]
        self.assertLess(tail, 1e-5)
        for seed, step in ((42, year / 1008), (43, year / 2016)):
            times = models.first_passage_times(fit, x, exact, year, year, 5000, seed, max_step=step)
            for level, reference in exact.items():
                stats = models.passage_statistics(times[level], year, [year])
                # Allow one grid step because hits are recorded at the right endpoint.
                self.assertAlmostEqual(stats["mean"], reference, delta=5 * stats["se"] + step + tail)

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
        year, x, paths = 365, 12.35, 20_000
        fit = self.book_fit(year)
        mu, k, sigma = fit["mu"], fit["k"], 28.25 / np.sqrt(year)
        # A path ending at or below 7 on day five has hit 7 by that date.
        terminal, _ = models.conditional_distributions(fit, x, 5)
        p5 = .5 * math.erfc((terminal["mean"][0] - 7) / (np.sqrt(2) * terminal["sd"][0]))
        self.assertAlmostEqual(p5, .150831, places=6)
        self.assertGreater(p5, .131)  # Book's reported day-five hit probability.
        sample = np.concatenate(list(models.path_batches([x], fit, 5, paths, seed=207)))
        hits = models.monitored_passages([x], fit, [7.], 5, paths, seed=207)["times"][7.]
        below = sample[:, -1] <= 7
        self.assertTrue(np.all(hits[below] <= 5))
        self.assertAlmostEqual(below.mean(), p5, delta=5 * np.sqrt(p5 * (1 - p5) / paths))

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
            elif barrier == 7.:
                for hit in (p[0], q[0]):
                    se = np.sqrt((hit * (1 - hit) + p5 * (1 - p5)) / paths)
                    self.assertLessEqual(below.mean(), hit + 5 * se)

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


class ForecastChecks(unittest.TestCase):
    levels = np.array([-2.5, 1.])

    @staticmethod
    def fit(mean="linear", variance="combined", student=True, c=1.):
        p = dict(m=-c, r0=.6, omega=.4*c**2)
        if mean != "linear":
            p["r1"] = .3
        if variance in ("garch", "combined"):
            p.update(alpha=.05, beta=.3)
        if variance in ("quadratic", "combined"):
            p["q"] = .04
        if student:
            p["nu"] = 8.
        return dict(mean=mean, variance=variance, student=student, params=p,
                    scale=1.5*c, change=[.5*c], h=[.7*c**2])

    def test_common_shocks_and_ou_reduction(self):
        fit = self.fit(variance="constant", student=False)
        shocks = np.array([-.25, .6, .3, -.4])
        for r in (1., .8, .25):  # Random walk and two strengths of mean reversion.
            fit["params"]["r0"] = r
            level = 1.
            for z in shocks:
                next_level, _, _ = models._advance(fit, level, 0., 0., z)
                self.assertAlmostEqual(next_level - np.sqrt(.4)*z, -1 + r*(level+1))
                level = next_level
            if r == 1:
                self.assertAlmostEqual(level, 1 + np.sqrt(.4)*shocks.sum())
        ou = dict(mu=-1., k=-math.log(.25), v=.4)
        moments = models.forecast_moments(self.levels, ou, 8)
        np.testing.assert_allclose(models.forecast_moments(self.levels, fit, 8), moments)
        paths = next(models.path_batches(self.levels, fit, 8, 24))
        np.testing.assert_allclose(paths, next(models.path_batches(self.levels, ou, 8, 24)))
        grid, pdf = models.normal_grid(moments[0][-1], np.sqrt(moments[1][-1]))
        self.assertAlmostEqual(models.trapezoid(pdf, grid), 1., delta=1e-4)

    def test_all_one_step_laws(self):
        # Last shock = 1 - (-2.5) - 0.5 = 3. Starting distance is 2 in a fixed scale of 1.5.
        u = 2/1.5
        weights = dict(linear=0., threshold=1., cubic=u**2/9, smooth=1-math.exp(-.65*u**2))
        past, level = .05*9 + .3*.7, .04*4
        effects = dict(constant=0., garch=past, quadratic=level, combined=past+level)
        with patch.object(models, "stationary_sample", return_value=dict(samples=None)):
            for mean, w in weights.items():
                m = -1 + 2*(.6 - .3*w)
                for variance, effect in effects.items():
                    h = .4 + effect
                    for student in (False, True):
                        fit = self.fit(mean, variance, student)
                        result = models.forecast(self.levels, fit, [1], 12)
                        values = result["values"]
                        self.assertAlmostEqual(values["mean"][0], m)
                        self.assertAlmostEqual(values["sd"][0]**2, h)
                        rng = np.random.default_rng([42, 0, 1])
                        if student:
                            z = np.sqrt(6/8)*rng.standard_t(8, 12)
                            above = t.sf(1., 8., loc=m, scale=np.sqrt(h*6/8))
                        else:
                            z = rng.standard_normal(12)
                            above = .5*math.erfc((1-m)/np.sqrt(2*h))
                        np.testing.assert_allclose(result["samples"][:, 0], m + np.sqrt(h)*z)
                        self.assertAlmostEqual(values["increase"][0], above)
                        self.assertAlmostEqual(values["decrease"][0], 1-above)
                        grid, pdf = result["curves"][0]
                        self.assertAlmostEqual(models.trapezoid(pdf, grid), 1., delta=.0003)

    def test_linear_recursion_and_simulation(self):
        fit = self.fit()
        mean, variance = models.forecast_moments(self.levels, fit, 10)
        np.testing.assert_allclose(mean, -1 + 2*.6**np.arange(1, 11))
        np.testing.assert_allclose(variance[:2], [1.22, 1.3726])
        draws = np.concatenate(list(models.path_batches(self.levels, fit, 10, 16384)))[:, 1:]
        # Estimate Monte Carlo error from 64 independent batches for both moments.
        for samples, expected in ((draws, mean), ((draws-mean)**2, variance)):
            batches = samples.reshape(64, -1, 10).mean(axis=1)
            np.testing.assert_array_less(abs(batches.mean(axis=0)-expected), 5*batches.std(axis=0, ddof=1)/8)
        with self.assertRaises(ValueError):
            models.forecast(self.levels, fit, [1.5])
        with patch.object(models, "_innovations", return_value=np.array([0., np.inf])):
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                next(models.path_batches(self.levels, fit, 2, 2))
        low, high = models.binomial_interval([0, 10], 10)
        np.testing.assert_allclose(low, [0., .7224672])
        np.testing.assert_allclose(high, [.2775328, 1.])

    def test_stationary_checks(self):
        stable = models.stationary_sample(self.fit())
        self.assertAlmostEqual(stable["mean"], -1., delta=.05)
        target_sd = math.sqrt(.4/((1-.6**2)*.65 - .04))
        self.assertAlmostEqual(stable["samples"].std(), target_sd, delta=.05)
        asymmetric = models.stationary_sample(self.fit("threshold"))
        self.assertLess(asymmetric["mean"], -1.1)  # Distinct from the zero-drift level.
        slow = self.fit(variance="constant")
        slow["params"]["r0"] = .999999
        unavailable = models.stationary_sample(slow)
        self.assertIsNone(unavailable["samples"])
        self.assertIsNone(unavailable["mean"])
        self.assertTrue(unavailable["reason"])

    def test_nonlinear_terminal_samples_and_units(self):
        fit = self.fit("smooth")
        steps = [1, 4, 9]
        result = models.forecast(self.levels, fit, steps, 512)
        values, samples = result["values"], result["samples"]
        paths = next(models.path_batches(self.levels, fit, 9, 512))
        mean, sd = result["path"]
        np.testing.assert_allclose(mean[1:], paths[:, 2:].mean(axis=0))
        np.testing.assert_allclose(sd[1:], paths[:, 2:].std(axis=0, ddof=1))
        np.testing.assert_array_equal(samples, paths[:, steps])
        np.testing.assert_allclose(values["mean"][1:], samples[:, 1:].mean(axis=0))
        np.testing.assert_allclose(values["sd"][1:], samples[:, 1:].std(axis=0, ddof=1))
        np.testing.assert_allclose(result["se"], samples.std(axis=0, ddof=1)/np.sqrt(512))
        np.testing.assert_allclose(values["increase"][1:], (samples[:, 1:] > 1).mean(axis=0))
        ratios = models.trade_ratios(values, steps, 252, -1, .2, .03)
        peaks = []
        for width in (.5, 2.):
            grid, pdf = models.kernel_density(samples[:, -1], width)
            self.assertAlmostEqual(models.trapezoid(pdf, grid), 1.)
            peaks.append(pdf.max())
        self.assertGreater(peaks[0], peaks[1])
        np.testing.assert_array_equal(samples, paths[:, steps])
        self.assertIsNone(models.kernel_density(np.ones(40)))
        self.assertIsNone(models.kernel_density(samples[:3, -1]))
        bp = models.forecast(100*self.levels, self.fit("smooth", c=100), steps, 512)["values"]
        for key in ("increase", "decrease"):
            np.testing.assert_allclose(bp[key], values[key])
        adjusted = models.trade_ratios(bp, steps, 252, -1, 20., 3.)
        for key in ratios:
            np.testing.assert_allclose(adjusted[key], ratios[key])

    def test_signed_ratios_and_zero_risk(self):
        values = dict(change=np.array([-1., 1.]), sd=np.array([.5, 0.]))
        ratios = models.trade_ratios(values, [21, 63], 252, 1, carry=1.2, cost=.15)
        self.assertAlmostEqual(ratios["sharpe"][0], -2.)
        self.assertAlmostEqual(ratios["annualized_sharpe"][0], -2*np.sqrt(12))
        self.assertAlmostEqual(ratios["adjusted"][0], -2.4)
        self.assertAlmostEqual(ratios["adjusted_annual"][0], -2.4*np.sqrt(12))
        self.assertTrue(all(np.isnan(v[1]) for v in ratios.values()))
        self.assertTrue(np.isnan(models.trade_ratios(values, [21, 63], 252, None)["sharpe"]).all())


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


@unittest.skipUnless((data.RAW_DIR / TREASURY).is_file(), "Local Treasury data unavailable")
class PCAWorkflowChecks(unittest.TestCase):
    start, end = date(2023, 4, 1), date(2024, 12, 31)
    legs = ["DGS2", "DGS5", "DGS7"]

    def treasury(self, start=None):
        self.rows = data.read_local(TREASURY).splitlines()
        self.enterContext(patch.object(data, "local_files", return_value=[TREASURY]))
        self.read = self.enterContext(patch.object(data, "read_local", return_value=b"\n".join(self.rows)))
        app = dashboard()
        self.assertNotIn("construction", [widget.key for widget in app.radio])
        app.multiselect(key="pca_files").set_value([TREASURY]).run()
        app.multiselect(key="pca_columns").set_value(self.legs + ["DGS10"]).run()
        app.date_input(key="pca_asof").set_value(self.end).run()
        app.date_input(key="pca_start").set_value(start or self.start).run()
        return app

    def panel(self, start=None, legs=None, *, changes=False):
        app = self.treasury(start)
        if changes:
            app.selectbox(key="pca_mode").select("Changes").run()
        click(app, "next_structure")
        self.assertEqual(len(plotted(app.echarts_chart(key="pc_variance"))), 4)
        click(app, "next_factors")
        self.assertNotIn("pc_view", [w.key for w in app.selectbox])
        click(app, "next_idea")
        self.assertIsNone(app.selectbox(key="pc_view").value)
        self.assertNotIn("fit", app.session_state)
        app.selectbox(key="pc_view").select("PC3").run()
        self.assertIsNone(app.selectbox(key="pc_direction").value)
        app.selectbox(key="pc_direction").select("Decrease").run()
        click(app, "next_maturities")
        self.assertFalse(app.multiselect(key="pc_legs").value)
        self.assertNotIn("side", app.session_state)
        app.multiselect(key="pc_legs").set_value(legs or self.legs).run()
        click(app, "hedge")
        return app

    def test_trade_idea(self):
        app = self.treasury()
        state = app.session_state
        b = state["basis"]
        scores, loadings = b["scores"].copy(), b["loadings"].copy()
        self.assertNotIn("pc_summary", state)
        headings = ["**Data**", "**Principal Component Analysis**", "**Trade Construction**",
                    "**Mean Reversion**", "**Trade Implementation**"]
        pages = [w.key for w in app.sidebar.button]
        self.assertFalse(app.sidebar.expander)
        self.assertEqual([h.value for h in app.sidebar.markdown], headings)
        click(app, "idea")
        summary = state["pc_summary"].copy()
        self.assertFalse(app.sidebar.expander)
        self.assertEqual([h.value for h in app.sidebar.markdown], headings)
        self.assertEqual([w.key for w in app.sidebar.button], pages)
        self.assertEqual([w.key for w in app.sidebar.button if w.proto.type == "primary"], ["idea"])
        self.assertEqual(pages[2:10],
                         ["structure", "factors", "external", "idea", "maturities", "hedge", "exposure", "stability"])
        self.assertIsNone(app.selectbox(key="pc_view").value)
        self.assertTrue(app.dataframe[0].value.View.eq("No view").all())
        self.assertFalse(app.main.button or app.echarts_chart)
        app.selectbox(key="pc_view").select("PC3").run()
        self.assertIsNone(app.selectbox(key="pc_direction").value)
        self.assertFalse(app.main.button or app.echarts_chart)
        self.assertTrue(blocked(app, "hedge", "exposure", "stability"))
        click(app, "maturities")
        self.assertTrue(app.echarts_chart(key="pc_residuals"))
        self.assertFalse(app.multiselect or app.main.button)
        app.selectbox(key="pc_retain").select(4).run()
        state["pc_history"] = True
        app.run()
        self.assertTrue(app.dataframe[0].value["Relative value"].eq("Neutral").all())
        np.testing.assert_array_equal(app.dataframe[1].value.iloc[0, :2], [0., 0.])
        self.assertTrue(pd.isna(app.dataframe[1].value.at[0, "Z-score"]))
        click(app, "external")
        click(app, "next_idea")
        self.assertEqual(app.selectbox(key="pc_view").value, "PC3")

        self.assertAlmostEqual(summary.at["PC3", "SD"], 2.642, places=3)
        app.selectbox(key="pc_direction").select("Decrease").run()
        chart = app.echarts_chart(key="pc_idea_chart")
        self.assertEqual(chart.spec["yAxis"]["name"], "Yield change (bp)")
        bars = plotted(chart)
        self.assertEqual(list(bars.Maturity), ["2Y", "5Y", "7Y", "10Y"])
        np.testing.assert_allclose(bars["Factor 3"], [.83, -1.97, -.28, 1.53], atol=.005)
        np.testing.assert_allclose(bars["Factor 3"], -loadings.PC3 * scores.PC3.std())
        self.assertEqual(app.dataframe[0].value.View.tolist(), ["No view", "No view", "Decrease", "No view"])
        yields = app.dataframe[1].value
        self.assertEqual(list(yields), ["Maturity", "Eigenvector", "Yield change", "Bond price"])
        self.assertEqual(yields.Maturity.tolist(), bars.Maturity.tolist())
        np.testing.assert_array_equal(yields.Eigenvector, loadings.PC3)
        np.testing.assert_array_equal(yields["Yield change"], bars["Factor 3"])
        self.assertEqual(yields["Bond price"].tolist(), ["↓", "↑", "↑", "↓"])
        app.selectbox(key="pc_direction").select("Increase").run()
        np.testing.assert_array_equal(plotted(app.echarts_chart(key="pc_idea_chart"))["Factor 3"], -bars["Factor 3"])
        reverse = app.dataframe[1].value
        np.testing.assert_array_equal(reverse.Eigenvector, yields.Eigenvector)
        np.testing.assert_array_equal(reverse["Yield change"], -yields["Yield change"])
        self.assertEqual(reverse["Bond price"].tolist(), ["↑", "↓", "↓", "↑"])
        app.selectbox(key="pc_direction").select(None).run()
        self.assertEqual(len(app.dataframe), 1)
        self.assertFalse(app.main.button or app.echarts_chart)
        self.assertTrue(app.dataframe[0].value.View.eq("No view").all())
        app.selectbox(key="pc_direction").select("Increase").run()
        app.selectbox(key="pc_view").select("PC1").run()
        self.assertIsNone(app.selectbox(key="pc_direction").value)
        app.selectbox(key="pc_direction").select("Decrease").run()
        self.assertTrue(any("No earlier factors" in text.value for text in app.markdown))
        app.selectbox(key="pc_view").select(None).run()
        self.assertNotIn("pc_direction", state)
        self.assertFalse(app.main.button or app.echarts_chart)
        self.assertIs(state["basis"], b)
        pd.testing.assert_frame_equal(state["pc_summary"], summary)
        pd.testing.assert_frame_equal(b["scores"], scores)
        pd.testing.assert_frame_equal(b["loadings"], loadings)

        for route, legs in [("Directional bond selection", ["DGS2"]), ("Residual after three factors", list(b["x"]))]:
            app.selectbox(key="pc_view").select(route).run()
            self.assertNotIn("pc_direction", [w.key for w in app.selectbox])
            self.assertFalse(app.echarts_chart)
            click(app, "next_maturities")
            self.assertFalse(app.multiselect(key="pc_legs").value)
            app.multiselect(key="pc_legs").set_value(legs).run()
            click(app, "next_hedge")
            if len(legs) == 4:
                app.selectbox(key="pc_anchor").select("DGS5").run()
            self.assertEqual(len(app.dataframe[1].value.columns), 4 if len(legs) == 4 else 2)
            self.assertIsNone(app.selectbox(key="side").value)
            self.assertFalse(any("Suggested" in m.value for m in app.markdown))
            click(app, "idea")

    def test_two_factor_residuals(self):
        app = self.panel()
        click(app, "stability")
        click(app, "pc_confirm")
        state = app.session_state
        b, confirmed = state["basis"], state["confirmed"]
        click(app, "maturities")
        self.assertTrue(any("Factor 3 · Decrease · Butterfly · Hedge Factors 1 and 2" in m.value for m in app.markdown))
        self.assertEqual(app.subheader[0].value, "Two-factor residuals")
        self.assertEqual(len(app.echarts_chart), 1)
        table = app.dataframe[0].value
        self.assertEqual(table.Maturity.tolist(), ["2Y", "5Y", "7Y", "10Y"])
        self.assertEqual(table["Relative value"].tolist(), ["Rich", "Cheap", "Cheap", "Rich"])
        np.testing.assert_allclose(table["Residual (bp)"], [-1.41, 3.25, .62, -2.66], atol=.005)
        chart = app.echarts_chart(key="pc_residuals")
        self.assertEqual(chart.spec["series"][0]["type"], "bar")
        np.testing.assert_array_equal(plotted(chart).Residual, table["Residual (bp)"])

        fitted = b["x"].mean() + b["scores"].iloc[:, :2] @ b["loadings"].iloc[:, :2].T
        residual = b["x"].DGS5 - fitted.DGS5
        with patch.object(pca, "reconstruct", side_effect=AssertionError):
            state["pc_curves"] = state["pc_history"] = True
            app.run()
            app.selectbox(key="pc_residual_history").select("DGS5").run()
            for date in (residual.index[-1], residual.index[0]):
                app.selectbox(key="pc_display_date").select(date).run()
                curves = plotted(app.echarts_chart(key="pc_curve"))
                np.testing.assert_allclose(curves.Observed, b["x"].loc[date])
                np.testing.assert_allclose(curves.Reconstructed, fitted.loc[date])
                history = app.echarts_chart(key="pc_history_chart")
                np.testing.assert_allclose(plotted(history).iloc[:, 1], residual)
                line = history.spec["series"][0]
                self.assertEqual(line["markLine"]["data"][0]["yAxis"], 0)
                value, sd = residual.at[date], residual.std(ddof=1)
                np.testing.assert_allclose(line["markPoint"]["data"][0]["coord"], [date.timestamp() * 1000, value])
                np.testing.assert_allclose(app.dataframe[1].value.iloc[0], [value, sd, (value - residual.mean()) / sd])
        self.assertIs(state["basis"], b)
        self.assertIs(state["confirmed"], confirmed)
        self.assertEqual((state["pc_view"], state["pc_direction"]), ("PC3", "Decrease"))

    def test_factor_view_and_spread_direction(self):
        legs = ["DGS2", "DGS5", "DGS10"]
        app = self.panel(legs=legs)
        state = app.session_state
        weights = state["draft"]["weights"].copy()
        spread = state["draft"]["series"].copy()
        risk = state["draft"]["risk"]
        self.assertAlmostEqual(risk.at["PC3", "Exposure"], -1.25147, places=5)
        self.assertAlmostEqual(state["pc_summary"].at["PC3", "SD"], 2.64170, places=5)
        self.assertAlmostEqual(-risk.at["PC3", "1 SD"], 3.306, places=3)
        self.assertEqual(app.caption[0].value, "Factor 3 · Decrease · 2Y–5Y–10Y Butterfly")
        self.assertEqual([s.value for s in app.subheader],
                         ["PCA-neutral weights", "Factor sensitivities", "Spread definition"])
        self.assertIn("one-unit increase", app.subheader[1].proto.help)
        settings, = app.main.expander
        self.assertEqual(settings.label, "Advanced settings")
        self.assertFalse(settings.proto.expanded)
        self.assertEqual([c.key for c in settings.checkbox], ["pc_restrict", "pc_external_on"])
        self.assertEqual(settings.number_input[0].value, 1.)
        self.assertFalse(app.echarts_chart)
        self.assertIsNone(app.selectbox(key="side").value)
        self.assertTrue(app.dataframe[0].value["Bond position"].eq("—").all())
        np.testing.assert_allclose(weights[legs], [.39224, -1., .66197], atol=.000005)
        sensitivities = app.dataframe[1].value
        self.assertEqual(list(sensitivities), ["Maturity", "Factor 1", "Factor 2", "Factor 3"])
        self.assertEqual(sensitivities.Maturity.tolist(), ["2Y", "5Y", "10Y", "Total"])
        v = state["basis"]["loadings"].loc[legs].iloc[:, :3]
        np.testing.assert_allclose(sensitivities.iloc[:-1, 1:], v.mul(weights[legs], axis=0))
        np.testing.assert_allclose(sensitivities.iloc[-1, 1:].astype(float), weights[legs] @ v, atol=1e-14)
        formula = app.latex[0].value
        self.assertIn(r"P_t = 0.39224\tilde y_{\text{2Y},t} -\tilde y_{\text{5Y},t} "
                      r"+0.66197\tilde y_{\text{10Y},t}", formula)
        suggestion = next(m for m in app.markdown if "Suggested" in m.value)
        self.assertIn("Long spread", suggestion.value)
        self.assertIn("+3.306 bp", suggestion.proto.help)
        for side, positions in [("Long spread", ["Short", "Long", "Short"]),
                                ("Short spread", ["Long", "Short", "Long"])]:
            with patch.object(pca, "fit", side_effect=AssertionError):
                select(app, "Direction", side)
            table = app.dataframe[0].value
            self.assertEqual(table["Bond position"].tolist(), positions)
            np.testing.assert_array_equal(table["Yield coefficient"], weights[legs])
            pd.testing.assert_frame_equal(app.dataframe[1].value, sensitivities)
            self.assertEqual(app.latex[0].value, formula)
            pd.testing.assert_series_equal(state["draft"]["series"], spread)
            self.assertEqual(any("opposite exposure" in c.value for c in app.caption), side == "Short spread")

        app.checkbox(key="pc_restrict").check().run()
        self.assertIsNone(app.selectbox(key="side").value)
        self.assertIn("+3.305 bp", next(m.proto.help for m in app.markdown if "Suggested" in m.value))
        restricted = state["draft"]["weights"][legs]
        self.assertTrue(any("original PCA" in c.value for c in app.caption))
        np.testing.assert_allclose(app.dataframe[1].value.iloc[-1, 1:].astype(float), restricted @ v)
        app.number_input(key="pc_size").set_value(0.).run()
        self.assertTrue(app.warning)
        self.assertNotIn("draft", state)
        self.assertTrue(blocked(app, "exposure"))
        app.number_input(key="pc_size").set_value(2.).run()
        np.testing.assert_allclose(app.dataframe[0].value["Yield coefficient"], 2 * restricted)
        self.assertIn(r"-2\tilde y_{\text{5Y},t}", app.latex[0].value)
        click(app, "idea")
        app.selectbox(key="pc_direction").select("Increase").run()
        click(app, "next_maturities")
        app.multiselect(key="pc_legs").set_value(legs).run()
        click(app, "next_hedge")
        pd.testing.assert_series_equal(state["draft"]["weights"], weights)
        self.assertTrue(any("Suggested · Short spread" in m.value for m in app.markdown))
        state["draft"]["risk"].at["PC3", "1 SD"] = 0.
        app.run()
        self.assertFalse(any("Suggested" in m.value for m in app.markdown))

    def test_curve_comparison_and_factor_tables(self):
        app = dashboard()
        app.multiselect(key="pca_files").set_value([TREASURY]).run()
        app.date_input(key="pca_start").set_value(self.start)
        app.date_input(key="pca_asof").set_value(self.end)
        for mode, months in (("Levels", 6), ("Changes", 3)):
            with self.subTest(mode=mode):
                app.selectbox(key="pca_mode").select(mode).run()
                self.check_curve_and_factors(app)
                self.check_factor_histories(app, months)
                click(app, "sources")

    def check_curve_and_factors(self, app):
        panel, b = app.session_state["panel"], app.session_state["basis"]
        levels = panel["levels"]
        click(app, "individual")
        dates = app.selectbox(key="pc_curve_date")
        self.assertEqual(dates.options, list(levels.index[::-1].strftime("%Y-%m-%d")))
        for day in (levels.index[-1], levels.index[0]):
            if day == levels.index[0]:
                dates.select(day).run()
            chart = app.echarts_chart(key="pc_observed_curve")
            self.assertEqual(chart.spec["xAxis"]["type"], "value")
            self.assertEqual(chart.spec["yAxis"]["name"], "Yield (%)")
            curve = plotted(chart)
            np.testing.assert_allclose(curve.Years, panel["meta"].Maturity)
            np.testing.assert_allclose(curve.Yield, levels.loc[day] / 100)
        series = levels.iloc[:, 0]
        for key, expected in (("levels", series), ("changes", diag.changes(series))):
            pd.testing.assert_series_equal(observed(app.echarts_chart(key=key)), expected, check_names=False)
            self.assertIn(diag.summary(expected), [t.value for t in app.text])
        matrix, comparison = app.main.expander
        self.assertEqual(matrix.label, "Correlation matrix")
        self.assertFalse(matrix.proto.expanded)
        self.assertEqual(comparison.label, "Compare two series")
        self.assertFalse(comparison.proto.expanded)
        app.session_state["pc_correlations"] = app.session_state["pc_compare"] = True
        app.run()
        pd.testing.assert_frame_equal(app.expander(key="pc_correlations").dataframe[0].value, b["x"].corr())
        app.selectbox(key="pc_quotes_x").select("DGS2").run()
        self.assertNotIn("DGS2", app.selectbox(key="pc_quotes_y").options)
        app.selectbox(key="pc_quotes_y").select("DGS10").run()
        chart = app.echarts_chart(key="pc_quote_pair")
        points, = chart.spec["series"]
        self.assertEqual(points["type"], "scatter")
        self.assertFalse(points.get("label", {}).get("show"))
        self.assertEqual(points["encode"]["itemName"], 0)
        self.assertEqual(points["encode"]["tooltip"], [1, 2])
        quotes = plotted(chart)
        self.assertEqual(len(quotes), len(levels) - b["changes"])
        self.assertEqual(list(quotes.iloc[:, 0]), list(b["x"].index.strftime("%Y-%m-%d")))
        np.testing.assert_allclose(quotes.iloc[:, 1:], b["x"][["DGS2", "DGS10"]])
        self.assertEqual(app.selectbox(key="pc_curve_date").value, levels.index[0])
        self.assertEqual(app.selectbox(key="pc_individual").value, series.name)
        self.assertIs(b, app.session_state["basis"])
        click(app, "structure")
        self.assertEqual([w.key for w in app.selectbox], ["pc_extra"])
        self.assertFalse(app.main.expander or app.success or app.warning)
        self.assertFalse(any("Box 3.1" in c.value for c in app.caption))
        self.assertEqual(list(app.dataframe[1].value), ["Factor 1", "Factor 2", "Factor 3"])
        app.selectbox(key="pc_extra").select("PC6").run()
        variance, loadings = [t.value for t in app.dataframe]
        self.assertEqual(list(variance), ["Factor", "Eigenvalue (bp²)", "Explained variance",
                                          "Cumulative explained variance"])
        np.testing.assert_allclose(variance.iloc[:, 1], b["values"])
        np.testing.assert_allclose(variance.iloc[:, 2], 100 * b["shares"])
        np.testing.assert_allclose(variance.iloc[:, 3], 100 * b["shares"].cumsum())
        self.assertEqual(f"{variance.iloc[-1, 3]:.3f}%", "100.000%")
        bars = plotted(app.echarts_chart(key="pc_variance"))
        self.assertEqual(list(bars.iloc[:, 0]), [str(i + 1) for i in range(len(bars))])
        self.assertEqual(list(variance.Factor), [f"Factor {i + 1}" for i in range(len(bars))])
        np.testing.assert_allclose(bars["Explained variance"], variance.iloc[:, 2])
        self.assertEqual(list(loadings.index), list(curve.Tenor))
        self.assertEqual(list(loadings), ["Factor 1", "Factor 2", "Factor 3", "Factor 6"])
        np.testing.assert_allclose(loadings, b["loadings"][["PC1", "PC2", "PC3", "PC6"]])
        pd.testing.assert_frame_equal(plotted(app.echarts_chart(key="pc_loadings_chart")), loadings.reset_index())

    def check_factor_histories(self, app, months):
        b = app.session_state["basis"]
        with (patch.object(pca, "fit", side_effect=AssertionError),
              patch.object(breaks, "level_breaks", side_effect=AssertionError),
              patch.object(diag, "stationarity", side_effect=AssertionError),
              patch.object(pca, "rolling_factors", wraps=pca.rolling_factors) as roll):
            click(app, "factors")
            scores = b["scores"][b["factors"]]
            chart = app.echarts_chart(key="pc_histories_chart")
            np.testing.assert_allclose(plotted(chart).iloc[:, 1:], scores.iloc[:, :3])
            self.assertEqual(chart.spec["series"][2]["yAxisIndex"], 1)
            summary, matrix = [t.value for t in app.dataframe]
            current = "Latest change" if b["changes"] else "Current"
            columns = [f"{current} (bp)", "Std. dev. (bp)", "Z-score"]
            if not b["changes"]:
                columns += ["OU mean (bp)", "Half-life (weeks)"]
            self.assertEqual(list(summary), columns)
            np.testing.assert_allclose(summary.iloc[:, 0], scores.iloc[-1])
            self.assertEqual(app.number_input(key="pc_roll_months").value, months)
            recent = scores.loc[scores.index > scores.index[-1] - pd.DateOffset(months=months)]
            np.testing.assert_allclose(matrix, recent.corr())
            roll.assert_not_called()
            app.selectbox(key="pc_solo").select("PC4").run()
            np.testing.assert_allclose(plotted(app.echarts_chart(key="pc_histories_chart")).iloc[:, 1], scores.PC4)
            app.session_state["pc_roll"] = True
            app.run()
            app.selectbox(key="pc_rolling_x").select("PC3").run()
            self.assertNotIn("Factor 3", app.selectbox(key="pc_rolling_y").options)
            app.selectbox(key="pc_rolling_y").select("PC2").run()
            app.number_input(key="pc_roll_months").set_value(3).run()
            chart = app.echarts_chart(key="pc_rolling_chart")
            self.assertEqual([chart.spec["yAxis"][k] for k in ("min", "max")], [-1, 1])
            recent = scores.loc[scores.index > scores.index[-1] - pd.DateOffset(months=3)]
            r = recent.PC3.corr(recent.PC2)
            self.assertAlmostEqual(plotted(chart).iloc[-1, 1], r)
            self.assertAlmostEqual(app.dataframe[1].value.loc["Factor 3", "Factor 2"], r)
            pd.testing.assert_frame_equal(app.dataframe[0].value, summary)
            self.assertNotIn("pc_view", [w.key for w in app.selectbox])
            click(app, "next_idea")
            self.assertIsNone(app.selectbox(key="pc_view").value)
            self.assertTrue(app.dataframe[0].value.View.eq("No view").all())
            pd.testing.assert_series_equal(app.dataframe[0].value["Z-score"], summary["Z-score"])
            self.assertIs(app.session_state["basis"], b)
            self.assertNotIn("draft", app.session_state)

    def test_failed_decomposition_and_recovery(self):
        app = self.panel()
        click(app, "stability")
        click(app, "pc_confirm")
        click(app, "sources")
        with patch.object(np.linalg, "eigh", side_effect=np.linalg.LinAlgError):
            app.selectbox(key="pca_mode").select("Changes").run()
        self.assertFalse(app.exception)
        warning, = app.warning
        self.assertIn("did not converge", warning.value)
        self.assertIn("Check", warning.value)
        self.assertTrue(blocked(app, "individual", "structure", "factors", "idea", "spread"))
        for key in ("panel", "basis", "draft", "confirmed", "tests"):
            self.assertNotIn(key, app.session_state)
        app.selectbox(key="pca_mode").select("Levels").run()
        self.assertFalse(app.warning)
        click(app, "next_structure")
        self.assertEqual(len(app.dataframe), 2)
        self.assertFalse(app.warning or app.main.expander)

    def test_factor_exposure(self):
        legs = ["DGS2", "DGS5", "DGS10"]
        app = self.panel(legs=legs)
        select(app, "Direction", "Long spread")
        click(app, "next_exposure")
        self.assertEqual(app.caption[0].value, "Factor 3 · Decrease · 2Y–5Y–10Y Butterfly")
        self.assertEqual([h.value for h in app.subheader],
                         ["Historical butterfly", "Factor regressions", "Explained variance"])
        self.assertEqual([h.value for h in app.main.markdown], ["**PCA-neutral**", "**DV01-neutral**"])
        self.assertIn("two wings", app.main.markdown[1].proto.help)
        history = plotted(app.echarts_chart(key="pc_position_history"))
        self.assertEqual(len(history), 92)
        summary, shares = (table.value for table in app.dataframe)
        self.assertEqual(list(summary), ["Current (bp)", "Mean (bp)", "Std. dev. (bp)", "Z-score"])
        np.testing.assert_allclose(summary.iloc[0], [-5.565067, 0, 3.310726, -1.680920], atol=1e-6)
        self.assertEqual(list(shares), ["Factor", "PCA-neutral R²", "DV01-neutral R²"])
        self.assertEqual(shares.Factor.tolist(), [f"Factor {i}" for i in range(1, 5)])
        np.testing.assert_allclose(shares["PCA-neutral R²"], [0, 0, .99714979, .00285021], atol=1e-8)
        np.testing.assert_allclose(shares["DV01-neutral R²"], [.05539078, .60185937, .34069319, .00205666], atol=1e-8)
        np.testing.assert_allclose(shares.iloc[:, 1:].sum(), 1.)
        for pc in ("PC1", "PC2"):
            self.assertEqual(app.echarts_chart(key=f"pc_exposure_P_{pc}").spec["title"]["subtext"],
                             "y = 0.000 · R² = 0.000")
        with (patch.object(pca, "fit", side_effect=AssertionError),
              patch.object(pca, "regressions", side_effect=AssertionError)):
            app.multiselect(key="pc_regression_factors").set_value(["PC1", "PC2", "PC3", "PC4"]).run()
            self.assertEqual(len(app.echarts_chart), 9)
            click(app, "hedge")
            select(app, "Direction", "Short spread")
            click(app, "next_exposure")
            pd.testing.assert_frame_equal(history, plotted(app.echarts_chart(key="pc_position_history")))
            pd.testing.assert_frame_equal(summary, app.dataframe[0].value)
            pd.testing.assert_frame_equal(shares, app.dataframe[1].value)

        click(app, "hedge")
        app.checkbox(key="pc_restrict").check().run()
        click(app, "next_exposure")
        original = app.dataframe[1].value["Restricted hedge R²"]
        np.testing.assert_allclose(original.iloc[:2], [6.27294e-6, 1.499363e-5], rtol=1e-6)
        self.assertIn("-0.000122x", app.echarts_chart(key="pc_exposure_P_PC1").spec["title"]["subtext"])
        self.assertEqual(app.main.expander[0].label, "Restricted PCA factors")
        np.testing.assert_allclose(app.dataframe[2].value["R²"], [0., 0., 1.], atol=1e-14)

        click(app, "idea")
        app.selectbox(key="pc_view").select("PC4").run()
        app.selectbox(key="pc_direction").select("Increase").run()
        click(app, "next_maturities")
        app.multiselect(key="pc_legs").set_value(self.legs + ["DGS10"]).run()
        click(app, "next_hedge")
        app.selectbox(key="pc_anchor").select("DGS5").run()
        click(app, "next_exposure")
        self.assertIn("PC4", app.multiselect(key="pc_regression_factors").value)
        self.assertEqual(len(app.echarts_chart), 9)
        self.assertTrue(app.echarts_chart(key="pc_exposure_P_PC4"))
        click(app, "next_stability")
        self.assertFalse(app.selectbox)
        self.assertEqual(len(app.echarts_chart), 8)
        self.assertTrue(app.echarts_chart(key="pc_stability_P_recent_PC4"))

    def test_butterfly_comparisons_and_dates(self):
        app = self.panel()
        state = app.session_state
        panel, b = state["panel"], state["basis"]
        levels = panel["levels"]
        self.assertEqual(len(levels), 92)
        self.assertEqual(levels.index[0].date(), date(2023, 4, 7))
        self.assertEqual(levels.index[-1].date(), self.end)
        pd.testing.assert_frame_equal(b["levels"], levels)
        pd.testing.assert_index_equal(b["scores"].index, levels.index)
        for wing in ("DGS7", "DGS10"):
            legs = ["DGS2", "DGS5", wing]
            if wing != "DGS7":
                click(app, "maturities")
                app.multiselect(key="pc_legs").set_value(legs).run()
                self.assertNotIn("confirmed", state)
                click(app, "hedge")
            click(app, "exposure")
            draft = state["draft"]
            self.assertEqual(len(app.echarts_chart), 7)
            np.testing.assert_allclose(plotted(app.echarts_chart[0]).iloc[:, 1], draft["position"])
            self.assertEqual(draft["legs"], legs)
            self.assertEqual(draft["weights"]["DGS5"], -1.)
            np.testing.assert_allclose(draft["benchmark"][legs], [.5, -1, .5])
            conventional = pca.project(b["levels"], b["center"], pca.weights(b, draft["benchmark"]))
            for pc in ("PC1", "PC2", "PC3"):
                limits = []
                for tag, y in (("P", draft["position"]), ("C", conventional)):
                    chart = app.echarts_chart(key=f"pc_exposure_{tag}_{pc}")
                    limits.append(chart.spec["yAxis"])
                    points = plotted(chart)
                    np.testing.assert_allclose(points.iloc[:, 1], b["scores"][pc])
                    np.testing.assert_allclose(points.iloc[:, 2], y.loc[b["scores"].index])
                self.assertEqual(*limits)
            click(app, "stability")
            self.assertNotIn("pc_roll", [e.key for e in app.expander])
            months = app.number_input(key="pc_roll_months").value
            dates, _ = pca.recent_correlations(b["scores"], months)
            for key, index in (("full", levels.index), ("recent", dates)):
                points = plotted(app.echarts_chart(key=f"pc_stability_P_{key}_PC1"))
                np.testing.assert_allclose(points.iloc[:, 1], b["scores"].PC1.loc[index])
            click(app, "pc_confirm")
            pd.testing.assert_index_equal(state["confirmed"]["series"].index, levels.index)
            self.assertEqual(state["bounds"], (0, 92))
            self.assertEqual(app.selectbox(key="analysis_period").value, "Full selected period")
            self.assertTrue(blocked(app, *RESEARCH_PAGES))

        click(app, "idea")
        app.selectbox(key="pc_direction").select("Increase").run()
        self.assertEqual(state["pc_direction"], "Increase")
        self.assertTrue(blocked(app, "hedge", "exposure", "stability", "spread"))
        for key in ("pc_legs", "draft", "confirmed", "tests", "bounds", "side"):
            self.assertNotIn(key, state)

    def test_hedge_stability(self):
        for changes in (False, True):
            app = self.panel(legs=["DGS2", "DGS5", "DGS10"], changes=changes)
            state = app.session_state
            draft, b = state["draft"], state["basis"]
            select(app, "Direction", "Long spread")
            click(app, "next_exposure")
            self.assertEqual(app.main.expander[-1].label, "Scenarios")
            self.assertFalse(app.radio)
            click(app, "next_stability")
            self.assertEqual(app.segmented_control(key="pc_stability_view").value, "Spread correlations")
            self.assertFalse(app.main.expander or app.dataframe)
            selector = app.multiselect(key="pc_regression_factors")
            self.assertEqual(selector.options, b["factors"])
            self.assertEqual(selector.value, ["PC1", "PC2", "PC3"])
            self.assertNotIn("blocks", draft)
            self.assertEqual([c.key for c in app.echarts_chart],
                             [f"pc_stability_P_{period}_PC{i}" for i in (1, 2, 3) for period in ("full", "recent")])
            self.assertEqual([m.value for m in app.main.markdown][:2], ["**Full sample**", "**Last 6 months**"])
            self.assertEqual([c.value for c in app.caption if c.value.endswith(" observations")],
                             [("14 Apr 2023 – 31 Dec 2024 · 91" if changes else "7 Apr 2023 – 31 Dec 2024 · 92")
                              + " observations", "5 Jul 2024 – 31 Dec 2024 · 27 observations"])

            def factor_two():
                return (app.echarts_chart(key=f"pc_stability_P_{period}_PC2") for period in ("full", "recent"))

            left, right = factor_two()
            full, recent = plotted(left), plotted(right)
            for chart, data in ((left, full), (right, recent)):
                line = np.asarray(chart.spec["series"][1]["data"])
                for i, axis in enumerate(("xAxis", "yAxis")):
                    values = np.r_[data.iloc[:, i + 1], line[:, i]]
                    pad = np.ptp(values) * .06
                    np.testing.assert_allclose([chart.spec[axis][k] for k in ("min", "max")],
                                               [values.min() - pad, values.max() + pad])
                self.assertEqual(chart.spec["series"][0]["markPoint"]["data"][0]["coord"],
                                 recent.iloc[-1, 1:3].tolist())
            self.assertEqual((len(full), len(recent)), (91 if changes else 92, 27))
            self.assertEqual(recent.Label.iloc[[0, -1]].tolist(), ["2024-07-05", "2024-12-31"])
            pd.testing.assert_frame_equal(full.loc[full.Recent == 1].reset_index(drop=True), recent)
            np.testing.assert_array_equal(full.iloc[:, 1], b["scores"].PC2)
            y = draft["position"]
            np.testing.assert_array_equal(full.iloc[:, 2], y.diff().iloc[1:] if changes else y)
            self.assertEqual(full.columns[2], "Butterfly change (bp)" if changes else "Butterfly (bp)")
            intercept = f"{y.diff().mean():.3g}" if changes else "0.000"
            self.assertEqual(left.spec["title"]["subtext"], f"y = {intercept} · R² = 0.000 · Correlation = 0.000")
            equation = right.spec["title"]["subtext"]
            with (patch.object(pca, "fit", side_effect=AssertionError),
                  patch.object(pca, "regressions", side_effect=AssertionError)):
                selector.set_value(b["factors"]).run()
                self.assertEqual(len(app.echarts_chart), 8)
                self.assertTrue(app.echarts_chart(key="pc_stability_P_recent_PC4"))
            if changes:
                self.assertIn("Correlation = +0.404", equation)
            else:
                self.assertEqual(right.spec["title"]["text"], "Butterfly vs Factor 2 · Last 6 months")
                self.assertEqual(equation, "y = 0.249x + 6.073 · R² = 0.722 · Correlation = +0.850")
                for months, n, expected in [(6, 27, [.849661, .248828, .721923]),
                                            (3, 14, [.588268, .160142, .346059]),
                                            (12, 53, [.614642, .113951, .377785])]:
                    with (patch.object(pca, "fit", side_effect=AssertionError),
                          patch.object(pca, "regressions", wraps=pca.regressions) as regressions):
                        app.number_input(key="pc_roll_months").set_value(months).run()
                        self.assertEqual(regressions.call_count, int(months != 6))
                    current, window = factor_two()
                    self.assertEqual(current.spec["series"][1], left.spec["series"][1])
                    self.assertEqual(current.spec["title"], left.spec["title"])
                    all_points, subset = plotted(current), plotted(window)
                    self.assertEqual((len(all_points), len(subset)), (92, n))
                    pd.testing.assert_frame_equal(all_points[all_points.Recent == 1].reset_index(drop=True), subset)
                    x, y_window = subset.iloc[:, 1], subset.iloc[:, 2]
                    corr = x.corr(y_window)
                    slope, intercept = np.polyfit(x, y_window, 1)
                    np.testing.assert_allclose([corr, slope, corr**2], expected, atol=1e-6)
                    self.assertEqual(window.spec["title"]["subtext"], f"y = {slope:.3f}x + {intercept:.3f} · "
                                     f"R² = {corr**2:.3f} · Correlation = {corr:+.3f}")
                    self.assertEqual(app.main.markdown[1].value, f"**Last {months} months**")
                click(app, "factors")
                self.assertEqual(app.number_input(key="pc_roll_months").value, 12)
                app.number_input(key="pc_roll_months").set_value(6).run()
                click(app, "stability")
                self.assertEqual(app.number_input(key="pc_roll_months").value, 6)

            app.segmented_control(key="pc_stability_view").set_value("Eigenvectors over time").run()
            self.assertFalse(app.exception)
            selector, = app.selectbox
            self.assertEqual((selector.label, selector.value), ("Factor to check", "PC1"))
            selector.select("PC2").run()
            self.assertEqual([c.key for c in app.echarts_chart], ["pc_blocks_chart"])
            self.assertFalse(app.number_input)
            self.assertEqual(len(app.segmented_control), 1)
            summary, details = [t.value for t in app.dataframe]
            self.assertEqual(summary.Period.tolist(), ["Full sample", "Apr–Dec 2023", "2024"])
            self.assertEqual(summary.Observations.tolist(), [91, 38, 52] if changes else [92, 39, 53])
            self.assertEqual(summary.shape[1], 3)
            expected = ([[-.041177, -.325109], [.032139, .158901]] if changes else
                        [[-.131130, -2.157302], [.158039, 2.515043]])
            actual = np.column_stack([details.Exposure, summary.iloc[:, 2]])
            np.testing.assert_allclose(actual, [[0., 0.], *expected], atol=1e-6)
            with patch.object(pca, "fit", side_effect=AssertionError):
                app.selectbox(key="pc_stability_factor").select("PC3").run()
                bars = plotted(app.echarts_chart(key="pc_blocks_chart"))
                self.assertEqual(list(bars)[1:], ["2Y", "5Y", "7Y", "10Y"])
                self.assertTrue((bars.iloc[:, 1:].to_numpy() @ b["loadings"].PC3.to_numpy() > 0).all())
            app.segmented_control(key="pc_stability_view").set_value("Spread correlations").run()
            self.assertEqual(app.multiselect(key="pc_regression_factors").value, b["factors"])
            self.assertIs(b, state["basis"])
            self.assertIs(draft, state["draft"])
            self.assertEqual((state["pc_view"], state["pc_direction"], state["side"]),
                             ("PC3", "Decrease", "Long spread"))
            click(app, "hedge")
            select(app, "Direction", "Short spread")
            click(app, "stability")
            _, window = factor_two()
            self.assertEqual(window.spec["title"]["subtext"], equation)
            pd.testing.assert_frame_equal(plotted(window), recent)
            click(app, "pc_confirm")
            pd.testing.assert_series_equal(state["confirmed"]["series"], y)

    def test_display_all_or_selected_factors(self):
        self.legs = ["DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7"]
        self.end = date(2025, 12, 31)
        app = self.treasury(date(2000, 1, 1))
        click(app, "idea")
        app.selectbox(key="pc_view").select("PC3").run()
        app.selectbox(key="pc_direction").select("Decrease").run()
        click(app, "maturities")
        app.multiselect(key="pc_legs").set_value(["DGS2", "DGS5", "DGS10"]).run()
        click(app, "hedge")
        select(app, "Direction", "Long spread")
        click(app, "exposure")
        factors = [f"PC{i}" for i in range(1, 9)]
        app.multiselect(key="pc_regression_factors").set_value(factors).run()
        self.assertEqual(len(app.echarts_chart), 17)
        click(app, "stability")
        self.assertEqual(len(app.echarts_chart), 16)
        with (patch.object(pca, "fit", side_effect=AssertionError),
              patch.object(pca, "regressions", side_effect=AssertionError)):
            app.multiselect(key="pc_regression_factors").set_value(["PC8", "PC4", "PC7"]).run()
            self.assertEqual([c.key for c in app.echarts_chart],
                             [f"pc_stability_P_{k}_PC{i}" for i in (4, 7, 8) for k in ("full", "recent")])
            self.assertEqual([m.value for m in app.main.markdown][:2], ["**Full sample**", "**Last 6 months**"])
            app.multiselect(key="pc_regression_factors").set_value([]).run()
            self.assertFalse(app.exception or app.echarts_chart)

    def test_short_stability_windows(self):
        app = self.panel(date(2024, 12, 1), changes=True)
        click(app, "stability")
        self.assertFalse(app.number_input)
        self.assertEqual([c.key for c in app.echarts_chart], [f"pc_stability_P_full_PC{i}" for i in (1, 2, 3)])
        self.assertFalse(app.dataframe)
        self.assertEqual(len(app.info), 1)
        app.segmented_control(key="pc_stability_view").set_value("Eigenvectors over time").run()
        self.assertFalse(app.exception or app.echarts_chart)
        self.assertEqual(len(app.info), 1)
        click(app, "pc_confirm")

    def test_shared_window_after_source_change(self):
        app = self.treasury()
        click(app, "factors")
        app.number_input(key="pc_roll_months").set_value(12).run()
        click(app, "sources")
        app.date_input(key="pca_start").set_value(date(2024, 9, 1)).run()
        click(app, "factors")
        self.assertEqual(app.number_input(key="pc_roll_months").value, 3)
        click(app, "sources")
        app.date_input(key="pca_start").set_value(date(2024, 10, 1)).run()
        click(app, "factors")
        self.assertEqual(app.number_input(key="pc_roll_months").value, 2)

    def test_calendar_grouping_is_lazy(self):
        app = self.panel(date(2018, 1, 1))
        click(app, "stability")
        draft = app.session_state["draft"]
        app.segmented_control(key="pc_stability_view").set_value("Eigenvectors over time").run()
        self.assertEqual(list(draft["blocks"]), [1])
        app.segmented_control(key="pc_years").set_value(5).run()
        self.assertEqual(list(draft["blocks"]), [1, 5])
        self.assertEqual(app.dataframe[0].value.Observations.iloc[1:].sum(), len(draft["position"]))
        app.segmented_control(key="pc_stability_view").set_value("Spread correlations").run()
        self.assertEqual(app.number_input(key="pc_roll_months").value, 6)

    def test_short_history_gate_and_draft(self):
        with patch.object(breaks, "level_breaks", wraps=breaks.level_breaks) as detect:
            app = self.panel(date(2022, 3, 4))
            state = app.session_state
            self.assertTrue(blocked(app, "spread"))
            self.assertFalse(app.button(key="bonds").disabled)
            detect.assert_not_called()
            click(app, "stability")
            click(app, "pc_confirm")
            self.assertEqual(state["bounds"], (0, 149))
            self.assertIsNone(state["splits"])
            self.assertIn("AR mBIC requires 150 spread observations. The selected period contains 149.",
                          [w.value for w in app.warning])
            self.assertTrue(blocked(app, *RESEARCH_PAGES))
            calls = detect.call_count
            click(app, "structure")
            app.selectbox(key="pc_extra").select("PC4").run()
            click(app, "maturities")
            app.selectbox(key="pc_display_date").select(state["basis"]["x"].index[3]).run()
            self.assertIn("confirmed", state)
            app.multiselect(key="pc_legs").set_value(["DGS2", "DGS5", "DGS10"]).run()
            self.assertNotIn("confirmed", state)
            self.assertEqual(detect.call_count, calls)
            click(app, "hedge")
            click(app, "stability")
            click(app, "pc_confirm")
            self.assertEqual(state["bounds"], (0, 149))
            click(app, "sources")
            app.date_input(key="pca_start").set_value(date(2022, 2, 25)).run()
            for key in ("confirmed", "draft", "analysis_period", "bounds", "tests"):
                self.assertNotIn(key, state)
            detect.reset_mock()
            confirm_portfolio(app, {"DGS2": -1., "DGS5": 1.})
            history = state["confirmed"]["series"]
            self.assertEqual(len(history), 150)
            detect.assert_called_once()
            pd.testing.assert_series_equal(detect.call_args.args[0], history)
            self.assertIsNotNone(state["splits"])
            self.assertTrue(blocked(app, *RESEARCH_PAGES))
            click(app, "sources")
            app.date_input(key="pca_asof").set_value(date(2024, 12, 27)).run()
            self.assertNotIn("confirmed", state)
            self.assertEqual(len(state["panel"]["levels"]), 149)
            app.date_input(key="pca_asof").set_value(date(2022, 2, 24)).run()
            self.assertNotIn("basis", state)
            self.assertTrue(blocked(app, "structure", "spread"))

    def test_factor_scenarios_by_mode(self):
        app = self.treasury()
        for mode in ("Changes", "Levels"):
            app.selectbox(key="pca_mode").select(mode).run()
            click(app, "idea")
            self.assertIsNone(app.selectbox(key="pc_view").value)
            self.assertNotIn("pc_direction", app.session_state)
            b = app.session_state["basis"]
            changes = mode == "Changes"
            labels = ["Positive shock (+1 SD)", "Negative shock (−1 SD)"] if changes else ["Increase", "Decrease"]
            column = "Yield contribution (bp)" if changes else "Yield change"
            for pc in ("PC3", "PC4"):
                app.selectbox(key="pc_view").select(pc).run()
                direction = app.selectbox(key="pc_direction")
                self.assertIsNone(direction.value)
                self.assertEqual(direction.options, labels)
                direction.select("Decrease").run()
                self.assertEqual(app.dataframe[0].value.View.at[f"Factor {pc[2:]}"], labels[1])
                yields = app.dataframe[1].value
                self.assertEqual(list(yields), ["Maturity", "Eigenvector", column, "Bond price"])
                expected = -b["loadings"][pc] * np.sqrt(b["values"][pc])
                np.testing.assert_array_equal(yields.Eigenvector, b["loadings"][pc])
                np.testing.assert_allclose(yields[column], expected)
                np.testing.assert_array_equal(yields[column], plotted(app.echarts_chart(key="pc_idea_chart")).iloc[:, 1])
                arrows = ["↑" if x < 0 else "↓" if x > 0 else "—" for x in expected]
                self.assertEqual(yields["Bond price"].tolist(), arrows)
            click(app, "next_maturities")
            self.assertEqual(any("Relative value" in t.value for t in app.dataframe), not changes)
            self.assertTrue(any(labels[1] in m.value for m in app.markdown))
            click(app, "sources")

    def test_changes_and_existing_portfolio(self):
        app = self.panel()
        click(app, "sources")
        app.selectbox(key="pca_mode").select("Changes").run()
        click(app, "factors")
        self.assertEqual([n.key for n in app.number_input], ["pc_roll_months"])
        click(app, "next_idea")
        self.assertIsNone(app.selectbox(key="pc_view").value)
        self.assertEqual(list(app.dataframe[0].value), ["Z-score", "View"])
        self.assertNotIn("pc_direction", app.session_state)
        app.selectbox(key="pc_view").select("PC2").run()
        app.selectbox(key="pc_direction").select("Increase").run()
        b = app.session_state["basis"]
        chart = app.echarts_chart(key="pc_idea_chart")
        self.assertEqual(chart.spec["yAxis"]["name"], "Contribution to change (bp)")
        self.assertEqual(app.dataframe[0].value.View.at["Factor 2"], "Positive shock (+1 SD)")
        np.testing.assert_array_equal(app.dataframe[1].value["Yield contribution (bp)"], plotted(chart)["Factor 2"])
        np.testing.assert_allclose(plotted(chart)["Factor 2"], b["loadings"].PC2 * np.sqrt(b["values"].PC2))
        click(app, "next_maturities")
        self.assertFalse(app.dataframe)
        app.multiselect(key="pc_legs").set_value(self.legs[:2]).run()
        click(app, "next_hedge")
        click(app, "next_exposure")
        levels = plotted(app.echarts_chart[0]).iloc[:, 1]
        self.assertEqual(len(levels), 92)
        chart = app.echarts_chart(key="pc_exposure_P_PC2")
        self.assertEqual(chart.spec["xAxis"]["name"], "Factor 2 change (bp)")
        self.assertEqual(chart.spec["yAxis"]["name"], "Spread change (bp)")
        np.testing.assert_allclose(plotted(chart).iloc[:, 1], b["scores"].PC2)
        np.testing.assert_allclose(plotted(chart).iloc[:, 2], levels.diff().iloc[1:])
        click(app, "idea")
        app.selectbox(key="pc_view").select("Existing portfolio").run()
        self.assertNotIn("pc_direction", [w.key for w in app.selectbox])
        self.assertFalse(app.echarts_chart)
        click(app, "next_hedge")
        app.multiselect(key="pc_legs").set_value(self.legs[:2]).run()
        for name, value in zip(self.legs, (-1., 2.)):
            app.number_input(key=f"pc_weight_Signed quote weight_{name}").set_value(value).run()
        self.assertFalse(any("Suggested" in m.value for m in app.markdown))
        self.assertIsNone(app.selectbox(key="side").value)
        click(app, "exposure")
        self.assertEqual(len(app.echarts_chart), 4)
        self.assertEqual(list(app.dataframe[1].value), ["Factor", "Portfolio R²"])
        np.testing.assert_allclose(plotted(app.echarts_chart[0]).iloc[:, 1], app.session_state["draft"]["position"])
        click(app, "stability")
        click(app, "pc_confirm")
        state = app.session_state
        b, levels = state["basis"], state["panel"]["levels"]
        self.assertEqual(len(b["scores"]), 91)
        pd.testing.assert_frame_equal(b["x"], levels.diff().iloc[1:])
        y = 2 * levels.DGS5 - levels.DGS2
        expected = y - y.mean()
        np.testing.assert_allclose(state["confirmed"]["series"], expected, atol=1e-12)
        self.assertIsNone(state["side"])
        click(app, "sources")
        app.selectbox(key="pca_unit").select("bp").run()
        self.assertNotIn("confirmed", state)
        self.assertNotIn("tests", state)

    def test_external_residual(self):
        app = self.panel()
        state = app.session_state
        b = state["basis"]
        select(app, "Direction", "Long spread")
        app.checkbox(key="pc_external_on").check().run()
        self.assertIsNone(app.selectbox(key="side").value)
        self.assertFalse(any("Suggested" in m.value for m in app.markdown))
        app.selectbox(key="pc_external_files").select(TREASURY).run()
        app.selectbox(key="pc_external_columns").select("DGS1").run()
        self.assertNotIn("confirmed", state)
        click(app, "stability")
        self.assertNotIn("pc_confirm", [btn.key for btn in app.button])
        click(app, "hedge")
        app.checkbox(key="pc_residual").check().run()
        self.assertFalse(any("Suggested" in m.value for m in app.markdown))
        self.assertFalse(app.echarts_chart)
        self.assertTrue(blocked(app, "bonds"))
        click(app, "exposure")
        np.testing.assert_allclose(plotted(app.echarts_chart[-1]).iloc[:, 1], state["draft"]["series"])
        self.assertTrue(any("Final residual" in h.value for h in app.subheader))
        state["pc_scenarios"] = True
        app.run()
        self.assertTrue(any("internal basket P only" in c.value for c in app.caption))
        self.assertFalse(any("futures" in c.value for c in app.caption))
        click(app, "stability")
        app.number_input(key="pc_roll_months").set_value(1).run()
        self.assertEqual(len(app.echarts_chart), 12)
        self.assertFalse(app.dataframe)
        self.assertEqual([m.value for m in app.main.markdown].count("**Last month**"), 2)
        residual = plotted(app.echarts_chart(key="pc_stability_e_recent_PC1"))
        self.assertEqual(len(residual), 5)
        np.testing.assert_allclose(plotted(app.echarts_chart(key="pc_stability_e_full_PC1")).iloc[:, 2],
                                   state["draft"]["series"])
        click(app, "pc_confirm")
        position = state["confirmed"]
        y = pca.project(state["panel"]["levels"], b["center"], position["weights"])
        raw = data.parse_csv(self.read.return_value, TREASURY)
        x, _ = data.clean(raw, next(i for i, name in raw.labels.items() if name == "DGS1"))
        result = pca.external_hedge(y, x.loc[str(self.start):str(self.end)])
        pd.testing.assert_series_equal(position["series"], result["series"])
        self.assertAlmostEqual(position["external"]["slope"], result["slope"])
        self.assertTrue(any("Engle" in c.value for c in app.caption))
        later = pca.observed_path(state["panel"], b, position, 52)
        levels = state["panel"]["later"]
        projected = pca.project(levels, b["center"], position["weights"])
        expected = projected - result["intercept"] - result["slope"] * x.reindex(levels.index)
        np.testing.assert_allclose(later, expected.iloc[:52].dropna())
        # A single file can supply both the panel and external hedge.
        self.read.return_value = b"\n".join(line for line in self.rows if line[:10] < b"2025-01-06"
                                          or line[:10] > b"2025-01-10")
        click(app, "exposure")
        self.assertEqual(state["page"], "sources")
        click(app, "exposure")
        self.assertEqual(state["page"], "hedge")
        self.assertIs(position, state["confirmed"])
        self.assertNotIn(pd.Timestamp("2025-01-10"), position["external"]["later"].index)
        app.selectbox(key="pc_external_columns").select("DGS3").run()
        self.assertNotIn("confirmed", state)
        self.assertIs(b, state["basis"])

    def test_confirmed_position_and_later_observations(self):
        # Isolate the Chapter 2 handoff. The actual history may fail the project gate.
        detect = self.enterContext(patch.object(breaks, "level_breaks", return_value=(40,)))
        tests = self.enterContext(patch.object(diag, "stationarity", return_value=STATIONARY))
        select_model = self.enterContext(patch.object(models, "select_model", side_effect=WorkflowChecks.ou_selection))
        app = self.panel(date(2021, 1, 1))
        state = app.session_state
        self.assertIsNone(app.selectbox(key="side").value)
        select(app, "Direction", "Long spread")
        click(app, "stability")
        click(app, "pc_confirm")
        self.assertEqual(state["side"], "Long spread")
        confirmed = state["confirmed"]
        history = confirmed["series"]
        selector = app.selectbox(key="analysis_period")
        self.assertEqual(len(selector.options), 4)
        self.assertEqual(selector.value, selector.options[2])
        pd.testing.assert_series_equal(detect.call_args.args[0], history)
        basis = state["basis"]
        selector.select(selector.options[1]).run()
        pd.testing.assert_series_equal(tests.call_args_list[-2].args[0], history.iloc[:40])
        self.assertTrue(any("Retrospective" in w.value for w in app.warning))
        self.assertIs(basis, state["basis"])
        self.assertIs(confirmed, state["confirmed"])
        custom_dates(app, (self.start, self.end))
        sample = history.loc[str(self.start):]
        pd.testing.assert_series_equal(tests.call_args_list[-2].args[0], sample)
        self.assertEqual(sample.attrs["frequency"], "Weekly")
        click(app, "hedge")
        self.assertIsNone(app.selectbox(key="side").value)
        select(app, "Direction", "Long spread")
        click(app, "diagnostics")
        self.assertEqual(len(app.echarts_chart), 2)
        click(app, "estimation")
        click(app, "estimate")
        pd.testing.assert_series_equal(select_model.call_args.args[0], sample)
        click(app, "precision")
        click(app, "distributions")
        self.assertEqual(app.selectbox(key="side").value, "Long spread")
        self.assertNotIn("Observed", plotted(app.echarts_chart(key="conditional_path")).set_index("index"))
        app.checkbox(key="pc_overlay").check().run()
        path = plotted(app.echarts_chart(key="conditional_path")).set_index("index")
        mean, var = models.forecast_moments(sample, state["fit"], 52)
        np.testing.assert_allclose(path.History.dropna(), sample)
        self.assertEqual(path.History.loc[0], path.Mean.loc[0])
        np.testing.assert_allclose(path.Mean.loc[1:], mean)
        np.testing.assert_allclose(path["+2 SD"].loc[1:], mean + 2 * np.sqrt(var))
        click(app, "passage")
        app.number_input(key="passage_count").set_value(100).run()
        click(app, "run_passage")
        click(app, "next_bonds")
        self.assertEqual(app.title[0].value, "Bond Selection & Carry")
        self.assertEqual(app.selectbox(key="side").value, "Long spread")
        click(app, "execution")
        self.assertEqual(app.selectbox(key="side").value, "Long spread")
        app.number_input(key="carry").set_value(.5).run()
        select(app, "Stop type", "No stop")
        select(app, "Size rule", "One unit")
        click(app, "evaluate")
        click(app, "passage")
        click(app, "run_passage")
        self.assertIn("execution_result", state)
        # Withhold the Friday in the entry week and the entire following week.
        self.read.return_value = b"\n".join(r for r in self.rows if not b"2025-01-01" <= r[:10] <= b"2025-01-10")
        click(app, "sources")
        click(app, "distributions")
        app.checkbox(key="pc_overlay").check().run()
        updated = plotted(app.echarts_chart(key="conditional_path")).set_index("index")
        self.assertTrue(np.isnan(updated.Observed.loc[1]))
        self.assertTrue(np.isfinite(path.Observed.loc[1]))
        pd.testing.assert_series_equal(path.Mean, updated.Mean)
        self.assertEqual(state["confirmed"]["identity"], confirmed["identity"])
        click(app, "individual")
        app.selectbox(key="pc_curve_date").select(history.index[0]).run()
        state["pc_compare"] = True
        app.run()
        app.selectbox(key="pc_quotes_y").select("DGS10").run()
        fit, result = state["fit"], state["execution_result"]
        calls = tests.call_count
        click(app, "factors")
        app.number_input(key="pc_roll_months").set_value(3).run()
        click(app, "next_idea")
        self.assertEqual(app.selectbox(key="pc_view").value, "PC3")
        self.assertEqual(app.selectbox(key="pc_direction").value, "Decrease")
        self.assertEqual(state["side"], "Long spread")
        self.assertEqual(tests.call_count, calls)
        self.assertIs(fit, state["fit"])
        self.assertIs(result, state["execution_result"])
        self.assertIs(basis, state["basis"])
        self.assertIs(confirmed, state["confirmed"])
        detect.assert_called_once()
        select_model.assert_called_once()
        self.assertIn("execution_result", state)
        click(app, "maturities")
        app.selectbox(key="pc_display_date").select(state["basis"]["x"].index[4]).run()
        click(app, "stability")
        self.assertEqual(app.number_input(key="pc_roll_months").value, 3)
        app.number_input(key="pc_roll_months").set_value(12).run()
        app.segmented_control(key="pc_stability_view").set_value("Eigenvectors over time").run()
        app.selectbox(key="pc_stability_factor").select("PC4").run()
        self.assertEqual(app.button(key="next_spread").label, "View spread")
        self.assertIs(state["execution_result"], result)
        self.assertIs(state["confirmed"], confirmed)
        self.assertIs(state["fit"], fit)
        click(app, "hedge")
        self.assertEqual(state["carry"], .5)
        select(app, "Direction", "Short spread")
        self.assertNotIn("execution_result", state)
        self.assertNotIn("carry", state)
        self.assertIs(state["confirmed"], confirmed)
        self.assertIs(state["fit"], fit)
        click(app, "distributions")
        self.assertEqual(app.selectbox(key="side").value, "Short spread")
        click(app, "hedge")
        app.checkbox(key="pc_restrict").check().run()
        self.assertIsNone(app.selectbox(key="side").value)
        for key in ("confirmed", "tests", "fit", "selection", "passage_result", "execution_result"):
            self.assertNotIn(key, state)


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
        return dict(ou=ou, winner=winner, test=test, rows=[], warning="", provisional=False)

    def setUp(self):
        # Keep the actual estimation, forecasts and trading controls on six retained observations.
        self.detect = self.enterContext(patch.object(breaks, "level_breaks", return_value=()))
        self.tests = self.enterContext(patch.object(diag, "stationarity", return_value=STATIONARY))
        self.selection = self.enterContext(patch.object(models, "select_model", side_effect=self.ou_selection))
        self.app = dashboard()

    def spread(self, frequency="Weekly", unit="bp", last=1.):
        freq = {"Daily": "D", "Weekly": "W", "Monthly": "MS", "Quarterly": "QS", "Annual": "YS"}
        dates = pd.date_range("2024-01-01", periods=6, freq=freq[frequency])
        series = pd.Series([1., 2., 4., 3., 2., last], name="Basket", index=dates)
        series.attrs.update(frequency=frequency, unit=unit)
        return seed_spread(self.app, series)

    def test_screen_versions_reset_selection_and_results(self):
        app = self.spread()
        for module, key in [(breaks, "SPECIFICATION"), (diag, "STATIONARITY_SPECIFICATION")]:
            custom_dates(app, (date(2024, 1, 7), date(2024, 2, 4)))
            app.session_state["fit"] = app.session_state["passage_result"] = {}
            self.detect.reset_mock()
            self.tests.reset_mock()
            with patch.object(module, key, "changed"):
                app.run()
                self.assertEqual(app.selectbox(key="analysis_period").value, "Full selected period")
                self.assertNotIn("fit", app.session_state)
                self.assertNotIn("passage_result", app.session_state)
                self.detect.assert_called_once()
                self.assertEqual([len(c.args[0]) for c in self.tests.call_args_list], [6, 5])

    def test_frequency_follows_the_retained_dates(self):
        app = self.spread()
        state = app.session_state
        panel = state["panel"]
        # A missing sampling period needs the declared equal-time convention or a regular interval.
        levels = state["confirmed"]["series"].drop(state["confirmed"]["series"].index[1])
        seed_spread(app, levels)
        state["panel"]["equal_time"] = False
        app.run()
        self.assertTrue(blocked(app, *RESEARCH_PAGES))
        custom_dates(app, (levels.index[1].date(), levels.index[-1].date()))
        self.assertFalse(app.button(key="estimation").disabled)
        self.assertEqual(state["confirmed"]["series"].attrs["frequency"], panel["frequency"])
        app = self.spread("Monthly")
        click(app, "estimation")
        click(app, "estimate")
        self.assertEqual(app.dataframe[0].value.Unit["half_life"], "months")

    def test_sharpe_annualization_by_frequency(self):
        for frequency in data.FREQUENCIES:
            with self.subTest(frequency=frequency):
                app = self.spread(frequency)
                click(app, "estimation")
                click(app, "estimate")
                click(app, "distributions")
                self.assertIsNone(app.selectbox(key="side").value)
                select(app, "Direction", "Long spread")
                table = app.dataframe[0].value
                weeks = [252/5, 252/10] if frequency == "Daily" else [52, 26]
                factors = np.sqrt([*weeks, 12, 6, 4, 2, 4/3, 1])
                raw = table["Expected change"] / table["Std. dev."]
                np.testing.assert_allclose(table["Sharpe ratio"], raw)
                np.testing.assert_allclose(table["Annualized Sharpe ratio"], raw * factors)
                select(app, "Direction", None)

    def test_distributions_and_sample_change(self):
        app = self.spread("Monthly")
        self.assertTrue(blocked(app, "distributions"))
        click(app, "estimation")
        click(app, "estimate")
        fit = app.session_state["selection"]["ou"]
        with patch.object(models, "fit_ou") as refit, patch.object(models, "precision") as simulate:
            click(app, "distributions")
            refit.assert_not_called()
            simulate.assert_not_called()
        self.assertNotIn("simulation", app.session_state)
        self.assertTrue(any("between observations" in c.value for c in app.caption))
        table, = app.dataframe
        rows = table.value
        self.assertEqual(rows.columns.tolist(), ["Horizon", *FORECAST_COLUMNS])
        self.assertIsNone(app.selectbox(key="side").value)
        labels = ["1W", "2W", "1M", "2M", "3M", "6M", "9M", "1Y"]
        self.assertEqual(rows.Horizon.tolist(), labels)
        n = np.array([12/52, 24/52, 1, 2, 3, 6, 9, 12])
        np.testing.assert_allclose(rows["Expected level"], fit["mu"] + (1 - fit["mu"]) * fit["b"]**n)
        month = rows.set_index("Horizon").loc["1M", ["Expected change", "Std. dev."]]
        np.testing.assert_allclose(month, models.moments(fit, 1))

        chart = app.echarts_chart(key="densities")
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

        select(app, "Direction", "Long spread")
        long = app.dataframe[0].value
        self.assertEqual(long.columns.tolist(), [*rows.columns, *SHARPE_COLUMNS])
        # Reflect the fitted mean with the chosen position unchanged, then choose the other side.
        app.session_state["selection"]["ou"] = dict(fit, mu=2 - fit["mu"])
        app.run()
        np.testing.assert_allclose(app.dataframe[0].value[SHARPE_COLUMNS], -long[SHARPE_COLUMNS])
        select(app, "Direction", "Short spread")
        short = app.dataframe[0].value
        np.testing.assert_allclose(short[SHARPE_COLUMNS], long[SHARPE_COLUMNS])
        np.testing.assert_allclose(short["Expected change"], -rows["Expected change"])
        np.testing.assert_allclose(short["P(decrease)"], rows["P(increase)"])
        app.session_state["selection"]["ou"] = dict(fit, mu=1)
        select(app, "Direction", None)
        self.assertEqual(app.dataframe[0].value.columns.tolist(), rows.columns.tolist())
        select(app, "Direction", "Short spread")
        np.testing.assert_array_equal(app.dataframe[0].value[SHARPE_COLUMNS].to_numpy(), 0)

        custom_dates(app, (date(2024, 1, 1), date(2024, 5, 1)))
        self.assertNotIn("selection", app.session_state)
        self.assertNotIn("side", app.session_state)
        self.assertTrue(blocked(app, "distributions"))

    def test_passage_workflow(self):
        app = self.spread("Monthly")
        self.assertTrue(blocked(app, "passage"))
        click(app, "estimation")
        click(app, "estimate")
        fit = app.session_state["selection"]["ou"]
        with (patch.object(models, "first_passage_times", wraps=models.first_passage_times) as simulate,
              patch.object(models, "fit_ou") as refit):
            click(app, "passage")
            self.assertEqual(app.button(key="passage").label, "First Passage Times")
            for key, value in (("passage_target", None), ("passage_stop", None), ("passage_steps", 12),
                               ("passage_count", 10_000), ("passage_seed", 42)):
                self.assertEqual(app.number_input(key=key).value, value)
            app.number_input(key="passage_count").set_value(300).run()
            simulate.assert_not_called()
            click(app, "run_passage")
            self.assertEqual(app.segmented_control(key="passage_view").value, "Density")
            self.assertEqual(len(app.echarts_chart), 1)
            summary, probabilities = [table.value for table in app.dataframe[:2]]
            self.assertIn("Mean hitting time", summary.columns)
            self.assertEqual(summary.Level.tolist(), ["Long-run mean"])
            self.assertEqual(probabilities.columns.tolist(), ["Horizon", "Long-run mean"])
            self.assertIsNone(app.selectbox(key="side").value)
            self.assertEqual(len(probabilities), 8)
            app.segmented_control(key="passage_view").set_value("Cumulative probability").run()
            self.assertEqual(app.echarts_chart(key="passage_plot").spec["yAxis"]["max"], 100)
            click(app, "distributions")
            forecasts = app.dataframe[0].value
            click(app, "precision")
            app.number_input(key="simulations").set_value(20).run()
            click(app, "run")
            precision = app.session_state["simulation"]
            click(app, "passage")
            simulate.assert_called_once()
            pd.testing.assert_frame_equal(app.dataframe[1].value, probabilities)
            for key, value in [("passage_target", fit["mu"]), ("passage_stop", -1e6),
                               ("passage_count", 200), ("passage_steps", 6)]:
                app.number_input(key=key).set_value(value).run()
                self.assertFalse(app.echarts_chart or app.dataframe)
                click(app, "run_passage")
            self.assertEqual(len(app.echarts_chart(key="passage_plot").spec["series"]), 1)
            app.selectbox(key="passage_level").select("All levels").run()
            self.assertEqual(len(app.echarts_chart(key="passage_plot").spec["series"]), 2)
            summary, probabilities = [table.value for table in app.dataframe[:2]]
            self.assertIn("Mean hitting time", summary.columns)
            self.assertEqual(summary["Restricted mean through H"].iloc[-1], 6.)
            self.assertTrue(pd.isna(summary["Mean hitting time"].iloc[-1]))
            self.assertEqual(summary.Median.iloc[-1], "> 6 months")
            self.assertEqual(probabilities.Horizon.tolist(), ["1W", "2W", "1M", "2M", "3M", "6M"])
            self.assertTrue(probabilities.iloc[:, -1].eq(0).all())
            app.number_input(key="passage_steps").set_value(24).run()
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
        self.spread("Weekly")
        self.assertNotIn("passage_result", app.session_state)

    def test_fit_precision_and_navigation(self):
        app = self.spread("Daily")
        with (patch.object(models, "fit_ou", wraps=models.fit_ou) as ou,
              patch.object(models, "precision", wraps=models.precision) as simulate):
            self.assertTrue(blocked(app, "precision"))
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
            estimate = app.session_state["selection"]["ou"]
            self.assertEqual(app.segmented_control(key="view").value, "Observed and fitted changes")
            distance = plotted(app.echarts_chart[2])
            np.testing.assert_allclose(distance.change, [1, 2, -1, -1, -1])
            np.testing.assert_allclose(distance.distance, estimate["mu"] - np.array([1, 2, 4, 3, 2]))
            for chart, bars in zip(app.echarts_chart[:2], whiskers, strict=True):
                self.assertEqual(bars["type"], "lines")
                self.assertEqual(chart.spec["series"][-1], bars)
            self.assertEqual(app.dataframe[0].value.Unit["half_life"], "observations")
            self.assertTrue(any("252" in c.value and "weekend" in c.value.lower() for c in app.caption))
            observed = app.dataframe[0].value.Estimate
            np.testing.assert_allclose(observed, list(models.annualize(estimate, 252).values()))
            click(app, "precision")
            self.assertIs(app.session_state["fit"], estimate)
            self.assertEqual(app.number_input(key="simulations").value, 10_000)
            app.number_input(key="simulations").set_value(20).run()
            simulate.assert_not_called()
            click(app, "run")
            self.assertIn("11 valid refits · 20 attempted", app.main.text[-1].value)
            self.assertIn("biased", app.warning[0].value)
            raw = app.session_state["simulation"]["refits"]
            for i, key in enumerate(observed.index):
                draws = raw[:, min(i, 3)] * [1, 252, np.sqrt(252), 1, 1/252][i]
                app.selectbox(key="parameter").select(key).run()
                row = app.dataframe[0].value.loc[key]
                expected = [draws.std(ddof=1), *np.quantile(draws, [.025, .975])]
                np.testing.assert_allclose(row.iloc[-3:].astype(float), expected)
                chart = app.echarts_chart[0]
                self.assertEqual(plotted(chart)["count"].sum(), 11)
                self.assertEqual(chart.spec["series"][0]["markLine"]["data"][0]["xAxis"], observed[key])
            click(app, "distributions")
            self.assertIs(app.session_state["simulation"]["refits"], raw)
            click(app, "estimation")
            app.segmented_control(key="view").set_value("Drift and diffusion").run()
            click(app, "diagnostics")
            app.number_input(key="buckets").set_value(3).run()
            click(app, "estimation")
            self.assertEqual(app.segmented_control(key="view").value, "Drift and diffusion")
            pd.testing.assert_series_equal(observed, app.dataframe[0].value.Estimate)
            click(app, "precision")
            self.assertTrue(app.echarts_chart)
            app.number_input(key="simulations").set_value(2).run()
            self.assertFalse(app.dataframe or app.echarts_chart)
            ou.assert_called_once()
            self.selection.assert_called_once()
            simulate.assert_called_once()
            click(app, "run")
            self.assertTrue(app.info)
            self.assertFalse(app.dataframe or app.echarts_chart)
            self.spread("Weekly")
            for key in ("simulation", "fit", "selection", "view"):
                self.assertNotIn(key, app.session_state)
            self.assertTrue(blocked(app, "distributions"))
            click(app, "estimation")
            click(app, "estimate")
            weekly = app.dataframe[0].value.Estimate
            np.testing.assert_allclose(weekly, observed * [1, 52/252, np.sqrt(52/252), 1, 252/52])

    def nonlinear_fit(self, mean="threshold", m=None, frequency="Weekly", nu=None):
        app = self.spread(frequency)
        click(app, "estimation")

        def choose(sample):
            result = self.ou_selection(sample)
            result["test"].update(pvalue=.01, reject=True)
            winner = result["winner"]
            winner["mean"] = mean
            if m is not None:
                winner["params"]["m"] = m
            if nu is not None:
                winner["student"] = True
                winner["params"]["nu"] = nu
            winner["params"]["r1"] = .8
            winner.pop("half_life")
            winner["change"] = models.expected_change(sample.to_numpy()[:-1], mean, winner["params"], winner["scale"])
            return result

        self.selection.side_effect = choose
        click(app, "estimate")
        return app

    def test_selected_model_and_ou_benchmark(self):
        app = self.nonlinear_fit()
        selection = app.session_state["selection"]
        estimates = app.dataframe[0].value
        self.assertCountEqual(estimates.index, ["m", "r0", "r1", "omega"])
        self.assertEqual(estimates.Parameter["m"], "Zero-drift level")
        self.assertFalse(app.segmented_control)
        click(app, "precision")
        self.assertEqual(app.number_input(key="simulations").value, 500)
        app.number_input(key="simulations").set_value(3).run()
        click(app, "run")
        self.assertEqual(app.session_state["simulation"]["attempted"], 3)
        click(app, "distributions")
        self.assertIs(app.session_state["fit"], selection["winner"])
        app.number_input(key="forward_count").set_value(200).run()
        click(app, "run_forecast")
        forecasts = app.dataframe[0].value
        self.assertEqual(forecasts.Horizon.tolist(), ["1W", "2W", "1M", "2M", "3M", "6M", "9M", "1Y"])
        self.assertIn("Exact density", [s.get("name") for s in app.echarts_chart[-1].spec["series"]])
        with patch.object(models, "path_batches", side_effect=AssertionError):
            with patch.object(models, "kernel_density", side_effect=AssertionError):
                select(app, "Density detail", "2W")
                self.assertEqual([s.get("type") for s in app.echarts_chart[-1].spec["series"]], ["bar", "line"])
            select(app, "Bandwidth multiplier", 2.)
            pd.testing.assert_frame_equal(app.dataframe[0].value, forecasts)
            select(app, "Direction", "Short spread")
            np.testing.assert_allclose(app.dataframe[0].value["Sharpe ratio"],
                                       -forecasts["Expected change"] / forecasts["Std. dev."])
            self.assertLess(app.dataframe[0].value["Sharpe ratio"].iloc[0], 0)
            select(app, "Direction", "Long spread")
            app.number_input(key="carry").set_value(-2.).run()
            app.number_input(key="cost").set_value(.2).run()
            adjusted = app.dataframe[0].value
            np.testing.assert_allclose(adjusted["Adjusted Sharpe"].iloc[-1],
                                       (forecasts["Expected change"].iloc[-1]-2.4)/forecasts["Std. dev."].iloc[-1])
        click(app, "passage")
        app.number_input(key="passage_count").set_value(200).run()
        app.number_input(key="passage_target").set_value(1.5).run()
        app.number_input(key="passage_stop").set_value(-.5).run()
        click(app, "run_passage")
        self.assertEqual(app.segmented_control(key="passage_view").value, "Probability mass")
        exits = app.dataframe[2].value
        np.testing.assert_allclose(exits.sum(axis=1), 1)
        click(app, "execution")
        self.assertEqual(app.number_input(key="carry").value, -2.)
        select(app, "Stop type", "Fixed level")
        select(app, "Size rule", "One unit")
        self.assertEqual(app.number_input(key="passage_stop").value, -.5)
        click(app, "evaluate")
        result = app.session_state["execution_result"]
        fixed = result["rows"][0]
        np.testing.assert_allclose(exits.iloc[-1], [fixed["target_first"], fixed["stop_first"], fixed["time_exit"]])
        with patch.object(models, "path_batches", side_effect=AssertionError):
            click(app, "diagnostics")
            app.number_input(key="buckets").set_value(6).run()
            click(app, "execution")
            self.assertIs(app.session_state["execution_result"], result)
            select(app, "Direction", "Short spread")
            self.assertTrue(app.button(key="evaluate").disabled)
            self.assertIsNone(app.number_input(key="carry").value)
            self.assertEqual(app.number_input(key="cost").value, .2)
            self.assertNotIn("execution_result", app.session_state)
            self.assertIn("forecast", app.session_state)
            select(app, "Active model", "OU benchmark")
            for key in ("simulation", "forecast", "passage_result", "execution_result"):
                self.assertNotIn(key, app.session_state)
            self.assertEqual(app.selectbox(key="side").value, "Short spread")
            for key in ("stop_type", "size_rule"):
                self.assertIsNone(app.selectbox(key=key).value)
            self.assertIsNone(app.number_input(key="passage_target").value)
            for page in ("passage", "precision", "distributions", "execution"):
                click(app, page)
                self.assertIn("OU benchmark", [item.value for item in app.main.subheader])
                self.assertIs(app.session_state["fit"], selection["ou"])
            select(app, "Active model", "Selected model")
            self.assertIs(app.session_state["fit"], selection["winner"])
            click(app, "estimation")
        self.selection.assert_called_once()
        self.assertIs(app.session_state["selection"], selection)
        pd.testing.assert_frame_equal(app.dataframe[0].value, estimates)

    def test_threshold_trade_reference(self):
        app = self.nonlinear_fit(m=0.)
        click(app, "distributions")
        app.number_input(key="forward_count").set_value(200).run()
        stationary = dict(mean=2., samples=np.linspace(1., 3., 200), window=512, reason="")
        with patch.object(models, "stationary_sample", return_value=stationary):
            click(app, "run_forecast")
        forecast = app.session_state["forecast"]
        original = app.dataframe[0].value
        self.assertFalse(app.checkbox(key="use_stationary").value)
        with patch.object(models, "forecast", side_effect=AssertionError):
            app.checkbox(key="use_stationary").check().run()
            self.assertIsNone(app.selectbox(key="side").value)
            pd.testing.assert_frame_equal(app.dataframe[0].value, original)
            click(app, "passage")
            self.assertIsNone(app.number_input(key="passage_target").value)
            app.number_input(key="passage_count").set_value(200).run()
            click(app, "run_passage")
            self.assertEqual(app.dataframe[0].value.Level.tolist(), ["Stationary mean"])
            self.assertIsNone(app.segmented_control(key="passage_direction").value)
            select(app, "Direction", "Long spread")
            click(app, "distributions")
            app.number_input(key="carry").set_value(-2.).run()
            signed = app.dataframe[0].value
            self.assertLess(signed["Sharpe ratio"].iloc[0], 0)
            app.checkbox(key="use_stationary").uncheck().run()
            self.assertNotIn("passage_result", app.session_state)
            pd.testing.assert_frame_equal(app.dataframe[0].value, signed)
            click(app, "execution")
            self.assertEqual(app.selectbox(key="side").value, "Long spread")
            self.assertEqual(app.number_input(key="carry").value, -2.)
            app.number_input(key="passage_target").set_value(1.5).run()
            app.checkbox(key="use_stationary").check().run()
            self.assertEqual(app.number_input(key="passage_target").value, 1.5)
            click(app, "distributions")
            self.assertIs(app.session_state["forecast"], forecast)
            app.checkbox(key="show_sharpe").check().run()
            select(app, "Direction", None)
            self.assertIsNone(app.number_input(key="carry").value)
            self.assertEqual(len(app.echarts_chart), 3)
            self.assertTrue(app.echarts_chart(key="conditional_path"))
            pd.testing.assert_frame_equal(app.dataframe[0].value, original)
            app.number_input(key="forward_seed").set_value(44).run()
            self.assertNotIn("use_stationary", app.session_state)
            click(app, "passage")
            self.assertIsNone(app.selectbox(key="side").value)
            self.assertEqual(app.number_input(key="passage_target").value, 1.5)
        self.selection.assert_called_once()

    def test_symmetric_centre_and_threshold_equality(self):
        for mean in ("cubic", "smooth", "threshold"):
            app = self.nonlinear_fit(mean, m=1., frequency="Daily")
            click(app, "distributions")
            app.number_input(key="forward_count").set_value(200).run()
            click(app, "run_forecast")
            self.assertFalse(any("one-step" in c.value for c in app.main.caption))
            self.assertEqual(any(c.key == "use_stationary" for c in app.checkbox), mean == "threshold")
            table = app.dataframe[0].value
            self.assertEqual(table.columns.tolist(), ["Horizon", *FORECAST_COLUMNS])
            select(app, "Direction", "Short spread")
            np.testing.assert_allclose(app.dataframe[0].value["Sharpe ratio"],
                                       -table["Expected change"] / table["Std. dev."])
            select(app, "Direction", None)

    def test_passage_labels_follow_explicit_side_only(self):
        app = self.nonlinear_fit(m=0.)
        click(app, "passage")
        for key, value in (("passage_target", .5), ("passage_stop", 1.75), ("passage_count", 200)):
            app.number_input(key=key).set_value(value).run()
        click(app, "run_passage")
        paths = app.session_state["passage_result"]
        exits = app.dataframe[2].value
        self.assertEqual(exits.columns.tolist(), ["Upper first", "Lower first", "Neither"])
        with patch.object(models, "path_batches", side_effect=AssertionError):
            select(app, "Direction", "Short spread")
            self.assertEqual(app.dataframe[2].value.columns.tolist(), ["Target first", "Stop first", "Neither"])
            np.testing.assert_array_equal(app.dataframe[2].value, exits.iloc[:, [1, 0, 2]])
            select(app, "Direction", "Long spread")
            pd.testing.assert_frame_equal(app.dataframe[2].value, exits)
            self.assertIs(app.session_state["passage_result"], paths)
            click(app, "execution")
            select(app, "Stop type", "Fixed level")
            select(app, "Size rule", "One unit")
            self.assertTrue(app.button(key="evaluate").disabled)
            self.assertEqual(app.number_input(key="passage_target").value, .5)
            self.assertEqual(app.number_input(key="passage_stop").value, 1.75)
        click(app, "passage")
        app.number_input(key="passage_target").set_value(1.).run()
        click(app, "run_passage")
        np.testing.assert_array_equal(app.session_state["passage_result"]["times"][1.], 0.)

    def test_manual_execution(self):
        app = self.nonlinear_fit(m=2., frequency="Daily", nu=3.)
        click(app, "execution")
        for key in ("side", "stop_type", "size_rule"):
            self.assertIsNone(app.selectbox(key=key).value)
        self.assertFalse(app.dataframe or app.echarts_chart)
        self.assertFalse({"size_cap", "passage_stop"} & {box.key for box in app.number_input})
        with patch.object(execution, "evaluate", wraps=execution.evaluate) as evaluate:
            select(app, "Direction", "Long spread")
            select(app, "Stop type", "No stop")
            self.assertTrue(app.button(key="evaluate").disabled)
            select(app, "Size rule", "One unit")
            for key, value in (("drawdown_limit", 0.), ("cost", .1), ("passage_steps", 2), ("passage_count", 40)):
                app.number_input(key=key).set_value(value).run()
            evaluate.assert_not_called()
            click(app, "evaluate")
            evaluate.assert_called_once()
            table = app.dataframe[0].value
            self.assertEqual(table.Plan.tolist(), ["Your plan"])
            self.assertEqual(table["P(breach)"].iloc[0], 1.)
            self.assertIn("exceeded", table.Status.iloc[0])
            self.assertEqual(len(app.echarts_chart), 1)
        select(app, "Size rule", "Capped scaling")
        self.assertFalse(app.dataframe or app.echarts_chart)
        self.assertTrue(app.button(key="evaluate").disabled)
        app.number_input(key="size_cap").set_value(1.5).run()
        app.number_input(key="passage_target").set_value(2.).run()
        click(app, "evaluate")
        self.assertEqual(app.dataframe[0].value.Plan.tolist(), ["Your plan", "Hold to horizon"])
        select(app, "Direction", None)
        self.assertFalse(app.dataframe or app.echarts_chart)
        self.assertNotIn("execution_result", app.session_state)
        self.assertEqual(app.number_input(key="cost").value, .1)


    def test_exploratory_use_requires_a_choice(self):
        app = self.spread("Weekly")
        click(app, "estimation")
        for model in ("linear", "threshold", None):
            def provisional(sample, model=model):
                result = self.ou_selection(sample)
                result.update(provisional=True, warning="Linearity test unavailable")
                result["test"].update(pvalue=None, reject=None, valid=0, statistic=None, reason="Unsupported knots")
                if model is None:
                    result["winner"] = None
                elif model == "threshold":
                    result["winner"]["mean"] = model
                    result["winner"]["params"]["r1"] = .5
                return result

            self.selection.side_effect = provisional
            click(app, "estimate")
            for page in ("precision", "passage", "distributions", "execution"):
                click(app, page)
                self.assertNotIn("fit", app.session_state)
                self.assertTrue(app.warning)
                self.assertFalse(app.number_input or app.echarts_chart or app.dataframe)
            if model == "threshold":
                select(app, "Active model", "Selected model")
            else:
                click(app, "explore" if model else "use_ou")
            self.assertIn("fit", app.session_state)
            click(app, "estimation")
        self.spread("Monthly")
        for key in ("selection", "active_model", "fit"):
            self.assertNotIn(key, app.session_state)

    def test_nonparametric_segments_follow_buckets(self):
        app = self.spread()
        click(app, "diagnostics")
        self.assertEqual(len(app.dataframe[0].value), 10)
        app.checkbox(key="steps").check().run()
        app.number_input(key="buckets").set_value(6).run()
        table = app.dataframe[0].value
        self.assertEqual(len(table), 6)
        for chart, field in zip(app.echarts_chart, ("Mean change", "Std. dev.")):
            rows = table.dropna(subset=[field])
            expected = [[[r["Lower bound"], r[field]], [r["Upper bound"], r[field]]] for _, r in rows.iterrows()]
            self.assertEqual([s["coords"] for s in chart.spec["series"][1]["data"]], expected)
        self.assertNotIn("fit", app.session_state)

    def test_inputs_and_failed_estimates_clear_results(self):
        app = self.spread("Daily")
        click(app, "estimation")
        click(app, "estimate")
        click(app, "precision")
        app.number_input(key="simulations").set_value(20).run()
        click(app, "run")
        click(app, "estimation")
        with patch.object(models, "fit_ou", side_effect=ValueError("Invalid slope.")):
            click(app, "estimate")
        self.assertIn("slope", app.warning[0].value)
        self.assertFalse(app.dataframe)
        self.assertEqual(len(app.echarts_chart), 2)
        for key in ("fit", "selection", "view", "simulation"):
            self.assertNotIn(key, app.session_state)
        self.assertTrue(blocked(app, *RESEARCH_PAGES[2:]))
        click(app, "estimate")
        self.spread("Weekly", unit="%")
        self.assertNotIn("fit", app.session_state)
        self.assertNotIn("selection", app.session_state)
        click(app, "estimation")
        click(app, "estimate")
        self.assertTrue(app.dataframe)
        self.tests.return_value = (None, None)
        self.spread("Weekly", unit="%", last=1.5)
        self.assertEqual(app.title[0].value, "Spread")
        self.assertEqual(self.detect.call_count, 3)  # Original, changed unit and changed contents.
        self.assertTrue(blocked(app, *RESEARCH_PAGES))
        self.assertNotIn("fit", app.session_state)
        self.assertNotIn("selection", app.session_state)


class PassageChecks(unittest.TestCase):
    def test_observation_hits_and_exit_order(self):
        # Entry is 10. Include an overshoot, both exit orders, a final-date hit and no exit.
        paths = np.array([[10., 14., 6., 10.], [10., 7., 8., 13.],
                          [10., 9., 11., 10.], [10., 10., 11., 12.]])
        with patch.object(models, "path_batches", return_value=(paths[:1], paths[1:])):
            result = models.monitored_passages([10.], {}, [10., 12., 8., 13., 12.], 3, 4)
        hits = result["times"]
        np.testing.assert_array_equal(hits[10], 0.)
        np.testing.assert_array_equal(hits[12], [1., 3., np.inf, 3.])
        np.testing.assert_array_equal(hits[8], [2., 1., np.inf, np.inf])
        self.assertTrue(np.all(hits[13] >= hits[12]))
        np.testing.assert_array_equal(result["minimum"], [6., 7., 9., 10.])
        np.testing.assert_array_equal(result["maximum"], [14., 13., 11., 12.])
        order = models.exit_order(hits[12], hits[8], [1, 2, 3])
        np.testing.assert_array_equal(order, [[.25, .25, .5], [.25, .25, .5], [.5, .25, .25]])
        np.testing.assert_array_equal(order.sum(axis=1), 1)
        self.assertEqual(models.passage_interval(hits[12], 1, 3), .5)

    def test_discrete_mass_censoring_and_inverse_stops(self):
        hits = [1., 1., 3., np.inf]
        r = models.passage_statistics(hits, 3, [0, 1, 2, 3, 4], discrete=True)
        self.assertEqual((r["mode"], r["sd"], r["density"]), (None, None, None))
        self.assertEqual(r["mean"], 2.)
        self.assertAlmostEqual(r["se"], np.std([1., 1., 3., 3.], ddof=1) / 2)
        np.testing.assert_allclose(r["probabilities"], [0., .5, .5, .75, np.nan])
        chart = diag.passage_chart({"Target": r}, 3, "weeks")
        self.assertEqual(chart["series"][0]["type"], "scatter")
        self.assertEqual(chart["dataset"][0]["source"].probability.sum(), 75.)
        cdf = diag.passage_chart({"Target": r}, 3, "weeks", True)
        self.assertTrue(cdf["dataset"][0]["source"].probability.is_monotonic_increasing)
        self.assertEqual(cdf["series"][0]["step"], "end")
        self.assertEqual(models.passage_statistics([1, 1, 2], 3, [], discrete=True)["mode"], 1.)
        self.assertIsNone(models.passage_statistics([1, 2], 3, [], discrete=True)["mode"])
        paths = dict(maximum=np.array([0., 1., 1., 2.]), minimum=np.array([-2., 0., 0., 0.]))
        self.assertEqual(models.inverse_stop(paths, 0., .5, True), (1., .75))
        self.assertEqual(models.inverse_stop(paths, 0., .5, False), (None, .25))
        self.assertEqual(models.inverse_stop(paths, 0., .25, False), (-.5, .25))

    def test_observation_scale_and_terminal_probability(self):
        fit: dict = dict(mean="linear", params=dict(m=.8, r0=.75, omega=.1, q=.05, nu=5.),
                   scale=.5, change=np.array([.2]), h=np.array([.1]))
        levels = np.array([-.5, 0.])
        paths = next(models.path_batches(levels, fit, 20, 200))
        base = models.monitored_passages(levels, fit, [.5], 20, 200)
        self.assertTrue(np.all((paths[:, -1] < .5) | (base["times"][.5] <= 20)))
        scaled = dict(fit, params=dict(fit["params"], m=80., omega=1000.), scale=50.,
                      change=100*fit["change"], h=10000*fit["h"])
        bp = models.monitored_passages(100*levels, scaled, [50.], 20, 200)
        np.testing.assert_array_equal(bp["times"][50.], base["times"][.5])
        np.testing.assert_allclose(bp["maximum"], 100*base["maximum"])


class PCAChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A fixed matrix of quarterly observations for algebra and calendar checks.
        source = macrodata.load_pandas().data
        source.index = pd.date_range("1959-01-01", periods=len(source), freq="QS")
        cls.levels = source[["infl", "tbilrate", "unemp", "pop"]]
        cls.index = source.realdpi
        cls.legs = list(cls.levels.columns[:3])

    def test_covariance_rank_and_reconstruction(self):
        y = self.levels
        b = pca.fit(y)
        v, f, values = (b[k] for k in ("loadings", "scores", "values"))
        np.testing.assert_allclose(f.mean(), 0, atol=1e-12)
        np.testing.assert_allclose(v.T @ v, np.eye(4), atol=1e-14)
        np.testing.assert_allclose(b["cov"], y.cov())
        np.testing.assert_allclose(y.cov() @ v, v * values)
        self.assertTrue(values.is_monotonic_decreasing)
        self.assertAlmostEqual(b["shares"].sum(), 1)
        for k in range(5):
            fitted, residual = pca.reconstruct(b, k)
            np.testing.assert_allclose(fitted + residual, y, atol=1e-12)
            np.testing.assert_allclose(residual, f.iloc[:, k:] @ v.iloc[:, k:].T, atol=1e-12)
        rank_one = pca.fit(y.iloc[:2])
        self.assertEqual(rank_one["factors"], ["PC1"])
        tied = pca.fit(pd.DataFrame([[0, 1], [1, 0], [0, -1], [-1, 0]]))
        self.assertEqual(tied["tied"], ["PC1", "PC2"])
        self.assertFalse(tied["factors"])
        with self.assertRaises(ValueError):
            pca.reconstruct(tied, 1)
        partial = pca.fit(TIED_LEVELS)
        self.assertEqual(partial["factors"], ["PC3"])
        neutral = pca.hedge(partial, [0, 1, 2], 2, target="PC3")
        np.testing.assert_allclose(neutral, [0, 0, 1])
        with self.assertRaisesRegex(ValueError, "flat"):
            pca.fit(y.assign(flat=1 + y.infl * 1e-17))

    def test_weights_hedges_and_restricted_basis(self):
        b = pca.fit(self.levels)
        for size in (2, 3, 4):
            legs = self.levels.columns[:size]
            w = pca.hedge(b, legs, "tbilrate", -1, f"PC{size}")
            self.assertEqual(w["tbilrate"], -1)
            self.assertFalse(w.iloc[size:].any())
            table = pca.exposures(b, w)
            np.testing.assert_allclose(table["Exposure"].iloc[:size-1], 0, atol=1e-12)
            np.testing.assert_allclose(table["Exposure"], table["Slope"], atol=1e-11)
            np.testing.assert_allclose(table["Share"], table["R²"], atol=1e-11)
            self.assertAlmostEqual(table["Share"].sum(), 1)
            s = pca.project(self.levels, b["center"], w)
            np.testing.assert_allclose(s, pca.reconstruct(b, size-1)[1] @ w, atol=1e-12)
        local = pca.fit(self.levels[self.legs])
        w = pca.hedge(local, self.legs, "tbilrate", -1)
        self.assertAlmostEqual(pca.exposures(local, w).loc["PC3", "R²"], 1.)
        self.assertGreater(pca.exposures(b, w).loc["PC4", "Share"], 0.)
        reference = pca.benchmark(self.legs, "tbilrate", -1)
        np.testing.assert_allclose(reference, [.5, -1, .5])
        self.assertNotAlmostEqual(pca.exposures(b, reference).loc["PC1", "Exposure"], 0.)
        np.testing.assert_allclose(pca._solve([[.84, 3.51], [-1.66, 1.91]], [-2.69, .22]),
                                   [-.79533, -.57605], atol=5e-6)
        for args in ((b, self.legs * 2, "infl"), (b, self.legs, "infl", 1, "PC2"),
                     (pca.fit(self.levels.iloc[:2]), self.legs, "infl")):
            with self.assertRaises(ValueError):
                pca.hedge(*args)
        with self.assertRaises(ValueError):
            pca._solve([[1, 1], [1, 1 + 1e-14]], [1, 1])

    def test_orientation_column_order_and_frozen_projection(self):
        y = self.levels
        b = pca.fit(y.iloc[:-4])
        w = pca.hedge(b, self.legs, "tbilrate", -1)
        s = pca.project(y, b["center"], w)
        permuted = pca.fit(y.iloc[:-4, ::-1])
        np.testing.assert_allclose(permuted["scores"], b["scores"], atol=1e-11)
        reverse = pca.hedge(permuted, self.legs[::-1], "tbilrate", -1)
        np.testing.assert_allclose(pca.project(y.iloc[:, ::-1], permuted["center"], reverse), s)
        with self.assertRaises(ValueError):
            pca.project(y, b["center"], reverse)
        b["loadings"]["PC1"] *= -1
        b["scores"]["PC1"] *= -1
        np.testing.assert_allclose(pca.hedge(b, self.legs, "tbilrate", -1), w)
        np.testing.assert_allclose(pca.reconstruct(b, 2)[1] @ w, s.iloc[:-4], atol=1e-12)
        np.testing.assert_allclose(pca.project(y, b["center"], 2*w), 2*s)

    def test_change_basis_keeps_level_origin_and_both_endpoints(self):
        y = self.levels
        b = pca.fit(y, changes=True)
        w = pca.hedge(b, self.legs, "tbilrate", -1)
        s = pca.project(y, b["center"], w)
        pd.testing.assert_series_equal(b["center"], y.mean())
        pd.testing.assert_frame_equal(b["x"], y.diff().iloc[1:])
        np.testing.assert_allclose(s.diff().iloc[1:], b["x"] @ w, atol=1e-12)
        ds = s.diff().dropna()
        np.testing.assert_allclose(ds - ds.mean(), pca.reconstruct(b, 2)[1] @ w, atol=1e-12)
        np.testing.assert_allclose(pca.exposures(b, w)["Slope"], b["loadings"].T @ w, atol=1e-11)
        self.assertTrue((pca.regressions(b, s.drop(s.index[10]))["N"] == len(y) - 3).all())
        fits = {}
        pca.regressions(b, s.drop(s.index[-3]), months=18, fits=fits)
        # Six quarters, excluding both changes that touch the missing level.
        dates = s.index[[-6, -5, -4, -1]]
        pd.testing.assert_index_equal(fits["PC2"]["x"].index, dates)
        np.testing.assert_allclose(fits["PC2"]["x"], b["scores"].PC2.loc[dates])
        np.testing.assert_allclose(fits["PC2"]["y"], ds.loc[dates])
        with patch.object(models, "fit_ou", side_effect=AssertionError):
            summary = pca.monitor(b)
        self.assertEqual(list(summary), ["Current", "SD", "Z"])
        np.testing.assert_allclose(summary["Current"], b["scores"].iloc[-1])
        np.testing.assert_allclose(summary["SD"], np.sqrt(b["values"]))

    def test_factor_monitoring_and_stability(self):
        b = pca.fit(self.levels)
        with patch.object(models, "conditional_distributions", side_effect=AssertionError):
            monitor = pca.monitor(b)
        with patch.object(models, "fit_ou", side_effect=AssertionError):
            descriptive = pca.monitor(b, estimate_ou=False)
        pd.testing.assert_frame_equal(descriptive, monitor[["Current", "SD", "Z"]])
        scores = b["scores"]
        self.assertEqual(list(monitor.index), b["factors"])
        np.testing.assert_allclose(monitor["Current"], scores.iloc[-1])
        np.testing.assert_allclose(monitor["SD"], np.sqrt(b["values"]))
        np.testing.assert_allclose(monitor["Z"], (scores.iloc[-1] - scores.mean()) / scores.std(ddof=1))
        self.assertTrue(monitor.loc["PC1", "Reason"])
        self.assertTrue(monitor.loc["PC1", ["OU mean", "Half-life"]].isna().all())
        f = scores["PC3"]
        ou = models.fit_ou(f)
        self.assertNotAlmostEqual(ou["mu"], 0.)
        self.assertAlmostEqual(monitor.loc["PC3", "OU mean"], ou["mu"])
        self.assertAlmostEqual(monitor.loc["PC3", "Half-life"], math.log(.5) / math.log(ou["b"]))
        w = pca.weights(b, {"infl": 1, "tbilrate": -1})
        s = pca.project(self.levels, b["center"], w)
        fits = {}
        recent = pca.regressions(b, s, months=6, fits=fits).loc["PC3"]
        self.assertEqual((recent["Start"], recent["N"]), (s.index[-2], 2))
        self.assertTrue(recent["Reason"])
        self.assertTrue(recent[["Correlation", "Slope", "R²"]].isna().all())
        self.assertNotIn("slope", fits["PC3"])
        np.testing.assert_array_equal(fits["PC3"]["x"], f.iloc[-2:])
        np.testing.assert_array_equal(fits["PC3"]["y"], s.iloc[-2:])
        figure = diag.scatter(**fits["PC3"], xlabel="Factor", ylabel="Spread", recent=f.index[-2:])
        self.assertEqual([item["type"] for item in figure["series"]], ["scatter"])
        self.assertEqual(figure["dataset"]["source"].Recent.tolist(), [1, 1])
        self.assertAlmostEqual(pca.rolling(f, s, 12).iloc[-1], f.iloc[-12:].corr(s))
        rows, profiles = pca.stability(b, w, 5)
        first = rows.iloc[0]
        self.assertGreaterEqual(first["Alignment"], 0)
        self.assertAlmostEqual(first["Exposure"], w @ profiles[first["Block"]]["PC1"])
        blocks = rows.drop_duplicates("Block")
        self.assertEqual(blocks.Start.tolist(), s.index[::20].tolist())
        self.assertEqual(blocks.End.tolist(), [*s.index[19::20], s.index[-1]])
        self.assertEqual(blocks.N.tolist(), [20] * 10 + [3])
        self.assertEqual(blocks.Partial.tolist(), [False] * 10 + [True])
        self.assertNotIn("PC4", profiles[blocks.Block.iat[-1]])

    def test_tied_block_keeps_joint_risk(self):
        levels = TIED_LEVELS.set_axis(self.levels.index[:4])
        rows, profiles = pca.stability(pca.fit(levels), {0: 1}, 1)
        self.assertEqual(list(profiles[rows.Block.iat[0]]), ["PC3"])
        tied = rows.set_index("Factor").loc[["PC1", "PC2"]]
        self.assertTrue(tied[["Exposure", "1 SD", "Alignment"]].isna().all().all())
        self.assertTrue(tied.Note.str.contains("tied", case=False).all())
        self.assertAlmostEqual(tied.at["PC1", "Joint risk"], levels[0].std())
        self.assertTrue(np.isnan(tied.at["PC2", "Joint risk"]))

    def test_factor_correlation_windows(self):
        scores = pca.fit(self.levels)["scores"]
        self.assertIsNone(pca.window_bounds(scores.index[:3]))
        self.assertEqual(pca.window_bounds(scores.index[:4]), (7, 9))
        self.assertIsNone(pca.window_bounds(pd.date_range("2024-01-01", periods=20)))
        self.assertEqual(pca.window_bounds(pd.date_range("2024-02-29", periods=4, freq="ME")), (3, 3))
        dates, matrix = pca.recent_correlations(scores, 6)
        self.assertEqual(len(dates), 2)  # Quarterly, excluding the lower boundary.
        self.assertIsNone(matrix)
        self.assertTrue(pca.rolling_factors(scores.iloc[:, :2], 6).isna().all())
        for freq, end in (("D", "2024-08-31"), ("W-FRI", "2024-07-26")):
            levels = self.levels.set_axis(pd.date_range(end=end, periods=len(scores), freq=freq))
            b = pca.fit(levels)
            scores = b["scores"]
            lower = scores.index - pd.DateOffset(months=6)
            self.assertIn(lower[-1], scores.index)
            recent = scores.loc[scores.index > lower[-1]]
            spread = levels.infl - levels.tbilrate
            fit = pca.regressions(b, spread, months=6).loc["PC3"]
            self.assertEqual((fit["Start"], fit["N"]), (recent.index[0], len(recent)))
            self.assertAlmostEqual(fit["Correlation"], spread.corr(recent.PC3))
            dates, matrix = pca.recent_correlations(scores, 6)
            pd.testing.assert_index_equal(dates, recent.index)
            pd.testing.assert_frame_equal(matrix, recent.corr())
            rolling = pca.rolling_factors(scores[["PC1", "PC2"]], 6)
            pd.testing.assert_index_equal(rolling.index, scores.index[lower >= scores.index[0]])
            self.assertAlmostEqual(rolling.iloc[-1], matrix.loc["PC1", "PC2"])
            self.assertIsNone(pca.recent_correlations(recent, 6)[1])
            self.assertTrue(pca.rolling_factors(recent.iloc[:, :2], 6).empty)

        scores.loc[dates, "PC1"] = 1.
        scores.loc[dates[-1], "PC1"] = np.nextafter(1., 2.)
        fits = {}
        self.assertTrue(pca.regressions(b, spread, months=6, fits=fits).loc["PC1", "Reason"])
        self.assertNotIn("slope", fits["PC1"])
        pd.testing.assert_index_equal(fits["PC1"]["x"].index, dates)
        self.assertTrue(np.isnan(pca.rolling(scores.PC1, spread, len(dates)).iloc[-1]))
        _, matrix = pca.recent_correlations(scores, 6)
        self.assertTrue(matrix.PC1.isna().all() and matrix.loc["PC1"].isna().all())
        self.assertAlmostEqual(matrix.loc["PC2", "PC3"], recent.PC2.corr(recent.PC3))
        rolling = pca.rolling_factors(scores[["PC1", "PC2"]], 6)
        self.assertTrue(np.isfinite(rolling.iloc[-2]) and np.isnan(rolling.iloc[-1]))

    def test_scenarios_surface_and_matched_external_regression(self):
        y = self.levels
        b = pca.fit(y)
        v = b["loadings"]
        pure = pca.scenario(b, {"infl": -2}, ["PC2"])
        np.testing.assert_allclose(pure, -2 * v.PC2 / v.loc["infl", "PC2"])
        move = v.iloc[:, :3] @ np.array([3, -1, 2])
        np.testing.assert_allclose(pca.scenario(b, move.iloc[:3], b["factors"][:3]), move)
        expiry = pd.Series([1, 1, 2, 3], index=y.columns)
        tenor = pd.Series([2, 7, 7, 10], index=y.columns)
        grid = pca.surface(v.PC1, expiry, tenor)
        self.assertEqual(grid.loc[2, 7], v.PC1["unemp"])
        self.assertTrue(np.isnan(grid.loc[1, 10]))
        index = self.index.drop(self.index.index[25])
        for changes in (True, False):
            implied, slopes = pca.external_shock(pca.fit(y, changes), index, 2.)
            dx = index.reindex(y.index).diff()
            np.testing.assert_allclose(implied, 2 * y.diff().apply(lambda z: z.cov(dx)) / dx.var())
        w = pca.hedge(b, self.legs, "tbilrate", -1)
        s = pca.project(y, b["center"], w)
        start = y.index[20]
        fit = pca.external_hedge(s, index, start)
        self.assertNotAlmostEqual(fit["slope"], pca.regress(b["scores"]["PC3"], index, start)["slope"])
        self.assertEqual(fit["n"], len(y) - 21)
        residual = fit["series"].loc[start:]
        self.assertAlmostEqual(residual.mean(), 0)
        self.assertAlmostEqual(residual.cov(index), 0)
        pd.testing.assert_series_equal(b["center"], y.mean())
        for invalid in (index.iloc[:-1], s, index * 0):
            with self.assertRaises(ValueError):
                pca.external_hedge(s, invalid)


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
