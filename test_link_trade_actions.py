"""Regression checks for candle execution, causal features and one-position accounting."""

import unittest
from dataclasses import asdict

import numpy as np
import pandas as pd

from link_trade_actions import HOLD_DAYS, make_spot_features, net_return, paper_portfolio, simulate_exit


class TradeActionTests(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2020-01-02", periods=HOLD_DAYS)
        self.path = pd.DataFrame({
            "open": 10.0, "high": 10.25, "low": 9.75, "close": 10.0, "volume": 100,
        }, index=dates)

    def test_both_barriers_are_resolved_at_stop(self):
        self.path.loc[self.path.index[1], ["high", "low"]] = [12.5, 8.5]
        trade = simulate_exit(self.path, 1, 1, 2)
        self.assertEqual(trade.day, self.path.index[1])
        self.assertEqual(trade.reason, "both_stop_first")
        self.assertEqual(trade.price, 9.0)

    def test_gap_below_stop_exits_at_open(self):
        self.path.loc[self.path.index[1], ["open", "low"]] = [8.25, 8.0]
        trade = simulate_exit(self.path, 1, 1, 2)
        self.assertEqual(trade.reason, "stop_gap")
        self.assertEqual(trade.price, 8.25)

    def test_time_exit_uses_twentieth_close_and_both_costs(self):
        self.path.iloc[-1, self.path.columns.get_loc("close")] = 10.1
        trade = simulate_exit(self.path, 1, 0, 0)
        self.assertEqual(trade.day, self.path.index[-1])
        self.assertAlmostEqual(net_return(10.0, trade.price, 20), 10.1 * .998 / (10 * 1.002) - 1)
        self.assertLess(net_return(10, 10, 20), 0)

    def test_later_candles_do_not_change_decision_features(self):
        dates = pd.date_range("2020-01-01", periods=90)
        close = 10 + np.sin(np.arange(len(dates)))
        data = pd.DataFrame({"open": close, "high": close + .2, "low": close - .2, "close": close}, index=dates)
        pivot = dates[70]
        changed = data.copy()
        changed.loc[changed.index > pivot] *= 1.5
        a, atr_a = make_spot_features(data)
        b, atr_b = make_spot_features(changed)
        pd.testing.assert_series_equal(a.loc[pivot], b.loc[pivot])
        self.assertEqual(atr_a.at[pivot], atr_b.at[pivot])

    def test_second_position_is_blocked_until_exit(self):
        days = self.path.index
        closed = asdict(simulate_exit(self.path, 1, 0, 0))
        choices = pd.DataFrame({"decision": [days[0] - pd.Timedelta(days=1), days[0]], "action": "fixed"})
        row = dict(entry=days[0], entry_price=10.0, exit=closed["day"], exit_price=closed["price"],
                   reason=closed["reason"], net_return_pct=net_return(10, 10, 20)*100)
        outcomes = choices.assign(**row)
        nav, trades, blocked = paper_portfolio(choices, outcomes, self.path, days[0], days[-1], 20)
        self.assertEqual(len(trades), 1)
        self.assertEqual(blocked, 1)
        self.assertAlmostEqual(nav.iloc[-1], 100 * (1 + net_return(10, 10, 20)))
