"""Regression checks for the 20-day target and the causal feature measurements."""

import unittest

import numpy as np
import pandas as pd

from link_20d import HORIZON, VARIANTS, build_dataset, training_rows


class Link20DayTests(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2020-01-01", periods=130)
        changes = 1 + np.sin(np.arange(len(dates))) / 100
        self.closes = pd.Series(100 * np.cumprod(changes), index=dates, name="link")

    def test_features_use_only_closes_available_at_entry(self):
        altered = self.closes.copy()
        pivot = self.closes.index[88]
        altered.loc[altered.index > pivot] *= 1.15
        original = build_dataset(self.closes)
        changed = build_dataset(altered)
        pd.testing.assert_series_equal(original.loc[pivot, list(VARIANTS["all"])],
                                       changed.loc[pivot, list(VARIANTS["all"])])
        self.assertNotEqual(original.loc[pivot, "actual_return_pct"], changed.loc[pivot, "actual_return_pct"])

    def test_twenty_day_label_has_elapsed_before_it_can_train(self):
        data = build_dataset(self.closes)
        cutoff = self.closes.index[105]
        train = training_rows(data, cutoff)
        origin = cutoff - pd.Timedelta(days=HORIZON)
        self.assertEqual(train.index[-1], origin)
        self.assertEqual(train.target_date.iloc[-1], cutoff)
        self.assertAlmostEqual(train.actual_return_pct.iloc[-1],
                               (self.closes.loc[cutoff] / self.closes.loc[origin] - 1) * 100)
        self.assertTrue(pd.isna(data.actual_return_pct.iloc[-1]))

    def test_missing_close_is_not_filled(self):
        removed = self.closes.index[63]
        data = build_dataset(self.closes.drop(removed))
        self.assertNotIn(removed, data.index)
        self.assertNotIn(removed + pd.Timedelta(days=21), data.index)


if __name__ == "__main__":
    unittest.main()
