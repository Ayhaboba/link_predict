"""Optional flags keep published defaults and expose the new labels."""

import numpy as np
import pandas as pd

from link_20d import build_dataset, score
from link_trade_actions import build_outcomes, make_spot_features
from market_data import btc_regime
from markov_link import make_observations
from quant.labeling import binary_direction_target


def test_default_btc_and_markov_regimes_keep_fixed_thresholds():
    dates = pd.date_range("2020-01-01", periods=40)
    closes = pd.Series(np.r_[np.full(20, 100.0), np.full(20, 106.0)], index=dates)
    default = btc_regime(closes)
    explicit = btc_regime(closes, threshold_mode="fixed")
    pd.testing.assert_series_equal(default, explicit)
    observations = make_observations(closes)
    assert set(observations.state.unique()).issubset({0, 1, 2})


def test_vol_normalized_score_reports_precision_lift():
    dates = pd.date_range("2020-01-01", periods=6)
    predictions = pd.DataFrame({
        "forecast_date": dates,
        "actual_return_pct": [1.0, -0.2, 0.4, 0.05, 2.0, -1.0],
        "p_up": [0.7, 0.4, 0.6, 0.55, 0.8, 0.2],
        "estimate_pct": [0.5, -0.1, 0.2, 0.0, 1.0, -0.4],
        "model": "XGBoost",
        "variant": "base",
        "quarter": "2020Q1",
    })
    vol = pd.Series(1.0, index=dates)
    _, metrics = score(predictions, target_mode="vol_normalized", vol_k=0.1, volatility=vol)
    assert {"accuracy", "brier", "precision", "precision_lift", "base_rate"} <= set(metrics.columns)
    labels = binary_direction_target(
        pd.Series(predictions.actual_return_pct.to_numpy(), index=dates), vol, mode="vol_normalized", k=0.1
    )
    assert labels.tolist() == [True, False, True, False, True, False]


def test_build_outcomes_writes_triple_barrier_labels():
    dates = pd.date_range("2020-01-01", periods=90)
    close = 10 + np.sin(np.arange(len(dates)) / 3)
    candles = pd.DataFrame({
        "open": close, "high": close + 0.3, "low": close - 0.3, "close": close, "volume": 100,
    }, index=dates)
    features, atr = make_spot_features(candles)
    outcomes = build_outcomes(candles, features, atr, 20)
    assert "barrier_label" in outcomes.columns
    assert set(outcomes.barrier_label.dropna().unique()).issubset({-1, 0, 1})
    default = build_dataset(pd.Series(close, index=dates, name="link"))
    assert "regime_20d" in default.columns
    assert "kaufman_er_20" not in default.columns
