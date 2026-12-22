"""Regression checks for LINK-only probabilities and chronological updates."""

from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from market_data import append_current_link_closes
from markov_link import close_to_close_counts, make_observations, markov_matrix, stationary, walk_forward


class MarkovTests(TestCase):
    def test_video_uses_sum_of_simple_returns(self):
        dates = pd.date_range("2020-01-01", periods=21)
        close = pd.Series(100 * 1.003 ** np.arange(21), index=dates)
        last = make_observations(close).iloc[-1]
        self.assertAlmostEqual(last.momentum_bps, 600)
        self.assertAlmostEqual(last.return_bps, 30)
        self.assertEqual(last.state, 2)

    def test_transition_does_not_cross_missing_dates(self):
        example = pd.DataFrame(
            {"state": [0, 0, 2], "return_bps": [0, -20, 50]},
            index=pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-04"]),
        )
        counts, totals, rising = close_to_close_counts(example)
        self.assertEqual(counts.sum(), 1)
        self.assertEqual(counts[0, 0], 1)
        self.assertEqual(totals[0], -20)
        self.assertEqual(rising.sum(), 0)

    def test_multi_day_probabilities_and_stationary_mix(self):
        matrix = markov_matrix(np.array([[5, 1, 0], [1, 6, 1], [0, 1, 5]]))
        two_day = np.linalg.matrix_power(matrix, 2)
        np.testing.assert_allclose(two_day.sum(axis=1), 1)
        self.assertGreater(two_day[0, 0], matrix[0, 0] ** 2)
        mix = stationary(matrix)
        np.testing.assert_allclose(mix @ matrix, mix)
        self.assertAlmostEqual(mix.sum(), 1)

    def test_observed_transitions_available_before_forecast_only(self):
        index = pd.date_range("2020-01-01", periods=380)
        daily = 200 * np.sin(np.arange(len(index)) / 5)
        closes = pd.Series(100 * np.cumprod(1 + daily / 10_000), index=index)
        refit_dates = []

        class FakeHMM:
            fit_date = None

            def update(self, observation, adjacent):
                pass

            def predict(self, horizon):
                return np.repeat(1 / 3, 3), 0.0, 0.5

        def fit(history):
            model = FakeHMM()
            model.fit_date = history.index[-1]
            refit_dates.append(model.fit_date)
            return model

        # Give the training history just over the minimum number of observations.
        preface_idx = pd.date_range(index[0] - pd.Timedelta(days=20), periods=20)
        prepended = pd.concat([pd.Series(closes.iloc[0], index=preface_idx), closes])
        data = make_observations(prepended)
        with patch("markov_link.GaussianFilter.fit", side_effect=fit):
            full, _ = walk_forward(data, index[370])
            cut, _ = walk_forward(data.iloc[:375], index[370])
        self.assertEqual(refit_dates[0], index[369])
        first = full.loc[full.forecast_date_utc.eq(index[374]) & full.model.eq("markov")].iloc[0]
        last_cut = cut.loc[cut.model.eq("markov")].iloc[-1]
        np.testing.assert_allclose(
            first[["p_bear", "p_sideways", "p_bull"]].to_numpy(dtype=float),
            last_cut[["p_bear", "p_sideways", "p_bull"]].to_numpy(dtype=float),
        )
        self.assertTrue(pd.isna(last_cut.actual_state))

    def test_refresh_uses_link_and_only_requested_completed_dates(self):
        initial = pd.Series([7.0], index=pd.DatetimeIndex(["2026-12-21"]), name="link")
        reply = (b"asset,time,PriceUSD\nlink,2026-12-22T00:00:00Z,7.1\n"
                 b"btc,2026-12-22T00:00:00Z,43200\nlink,2026-12-23T00:00:00Z,7.2\n")
        with patch("market_data.urlopen", return_value=BytesIO(reply)) as mocked:
            refreshed = append_current_link_closes(initial, pd.Timestamp("2026-12-22"))
        self.assertIn("assets=link&", mocked.call_args.args[0].full_url)
        np.testing.assert_array_equal(refreshed.to_numpy(), [7.0, 7.1])
        self.assertEqual(refreshed.index[-1], pd.Timestamp("2026-12-22"))
