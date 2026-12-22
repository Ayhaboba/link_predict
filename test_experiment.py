"""Regression checks for the time split and paired inputs."""
import unittest

import numpy as np
import pandas as pd

from experiment import paired_interval, train_before
from forecast_models import sequence_with_regime
from market_data import REGIME_WINDOW, WINDOW, btc_regime, build_examples


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2020-01-01", periods=60)
        days = np.arange(len(dates))
        self.prices = pd.DataFrame(
            {"btc": np.exp(days / 400), "link": np.exp(days**2 / 100_000)},
            index=dates,
        )

    def test_features_use_only_closed_days(self):
        dates, x = build_examples(self.prices)
        changed = self.prices.copy()
        changed.iloc[WINDOW + 1:] *= 2
        modified, changed_x = build_examples(changed)
        np.testing.assert_array_equal(x[0], changed_x[0])
        self.assertNotEqual(dates.actual_bps.iloc[0], modified.actual_bps.iloc[0])
        self.assertEqual(dates.forecast_candle_date.iloc[0], self.prices.index[WINDOW])
        self.assertEqual(dates.target_candle_date.iloc[0], self.prices.index[WINDOW + 1])

    def test_missing_day_invalidates_windows(self):
        gap = self.prices.index[22]
        dates, _ = build_examples(self.prices.drop(gap))
        invalid_through = gap + pd.Timedelta(days=WINDOW + 1)
        self.assertFalse(dates.target_candle_date.between(gap, invalid_through).any())
        self.assertIn(invalid_through + pd.Timedelta(days=1), dates.target_candle_date.values)

    def test_first_test_outcome_never_enters_training(self):
        dates, _ = build_examples(self.prices)
        test_indices = np.arange(10, 20)
        train = train_before(dates, test_indices)
        np.testing.assert_array_equal(train, np.arange(10))
        self.assertEqual(dates.target_candle_date.iloc[train[-1]],
                         dates.forecast_candle_date.iloc[test_indices[0]])

    def test_paired_bootstrap_preserves_constant_delta(self):
        dates = self.prices.index
        errors = np.arange(len(dates))
        np.testing.assert_array_equal(paired_interval(dates, errors, errors + 3, 10), [3, 3])

    def test_btc_regime_respects_thresholds_and_completed_candle(self):
        days = pd.date_range("2020-01-01", periods=REGIME_WINDOW + 2)
        for close, expected in ((95, -1), (96, 0), (104, 0), (105, 1)):
            with self.subTest(close=close):
                prices = pd.Series([100] * REGIME_WINDOW + [close, 250], index=days)
                state = btc_regime(prices)
                self.assertTrue(state.iloc[:REGIME_WINDOW].isna().all())
                self.assertEqual(state.iloc[REGIME_WINDOW], expected)
                prices.iloc[-1] = 50
                self.assertEqual(btc_regime(prices).iloc[REGIME_WINDOW], expected)
                self.assertTrue(pd.isna(btc_regime(prices.drop(days[2])).iloc[REGIME_WINDOW]))

    def test_sequence_keeps_existing_channels_and_attaches_only_today(self):
        x = np.arange(2 * WINDOW * 2).reshape(2, WINDOW, 2)
        state = np.array([-1, 1])
        values = sequence_with_regime(x, state)
        np.testing.assert_array_equal(values[:, :, 1:], x)
        np.testing.assert_array_equal(values[:, :-1, 0], np.zeros((2, WINDOW - 1)))
        np.testing.assert_array_equal(values[:, -1, 0], state)


if __name__ == "__main__":
    unittest.main()
