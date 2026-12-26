"""Causal local-linear-trend Kalman filter."""

import numpy as np
import pandas as pd

from quant.kalman import local_linear_trend_tstat


def test_kalman_tstat_is_positive_on_a_steady_uptrend():
    dates = pd.date_range("2020-01-01", periods=180)
    closes = pd.Series(100 * np.exp(np.linspace(0, 0.4, 180)), index=dates)
    frame = local_linear_trend_tstat(closes)
    live = frame["kalman_trend_tstat"].dropna()
    assert len(live) > 50
    assert live.iloc[-20:].mean() > 0
    assert frame["kalman_slope"].dropna().iloc[-1] > 0


def test_kalman_filter_does_not_use_future_closes():
    dates = pd.date_range("2020-01-01", periods=120)
    rng = np.random.default_rng(3)
    closes = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 120))), index=dates)
    pivot = dates[80]
    changed = closes.copy()
    changed.iloc[81:] *= 1.5
    original = local_linear_trend_tstat(closes)
    altered = local_linear_trend_tstat(changed)
    pd.testing.assert_series_equal(
        original.loc[:pivot, "kalman_trend_tstat"],
        altered.loc[:pivot, "kalman_trend_tstat"],
    )
