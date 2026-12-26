"""LINK–BTC hedge ratios, Engle–Granger diagnostics and spread rules."""

import numpy as np
import pandas as pd

from quant.cointegration import (
    adf_statistic,
    causal_half_life_window,
    engle_granger,
    mackinnon_critical_values,
    ols_hedge_ratio,
    ou_half_life,
    rolling_spread_features,
    spread_trading_signals,
    tls_hedge_ratio,
)


def _pair(n=300, seed=5, beta=1.4):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n)
    btc = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    residual = np.zeros(n)
    for i in range(1, n):
        residual[i] = 0.85 * residual[i - 1] + rng.normal(0, 0.01)
    link = np.exp(0.2 + beta * np.log(btc) + residual)
    return pd.Series(link, index=dates), pd.Series(btc, index=dates)


def test_ols_and_tls_recover_a_known_hedge_ratio():
    link, btc = _pair()
    ols = ols_hedge_ratio(link, btc)
    tls = tls_hedge_ratio(link, btc)
    assert abs(ols["hedge_ratio"] - 1.4) < 0.15
    assert abs(tls["hedge_ratio"] - 1.4) < 0.2


def test_engle_granger_detects_a_stationary_residual():
    link, btc = _pair()
    result = engle_granger(link, btc)
    critical = mackinnon_critical_values(result["n"], n_series=2)
    assert result["adf_stat"] < critical["5pct"]
    assert result["cointegrated_5pct"]
    assert result["half_life"] > 0


def test_half_life_and_clamped_window():
    rng = np.random.default_rng(1)
    spread = [0.0]
    for _ in range(200):
        spread.append(0.9 * spread[-1] + rng.normal(0, 0.1))
    half = ou_half_life(pd.Series(spread))
    assert np.isfinite(half) and half > 0
    assert causal_half_life_window(2) == 20
    assert causal_half_life_window(80) == 120
    assert causal_half_life_window(10) == 30


def test_rolling_zscore_and_rules_are_causal():
    link, btc = _pair(n=260)
    features = rolling_spread_features(link, btc, estimation_window=80)
    pivot = link.index[180]
    changed_link = link.copy()
    changed_link.iloc[181:] *= 1.3
    altered = rolling_spread_features(changed_link, btc, estimation_window=80)
    pd.testing.assert_series_equal(features.loc[:pivot, "spread_z"], altered.loc[:pivot, "spread_z"])
    signals = spread_trading_signals(features["spread_z"], features["half_life"])
    assert set(signals["position"].unique()).issubset({-1, 0, 1})
    z = pd.Series([0, 2.1, 2.2, 0.4, 0.0, -2.2, -3.6])
    half = pd.Series([10] * len(z))
    path = spread_trading_signals(z, half)
    assert path["position"].iloc[1] == -1
    assert path["reason"].iloc[3] == "exit"
    assert path["reason"].iloc[6] == "stop"


def test_adf_rejects_a_random_walk_less_often_than_white_noise():
    rng = np.random.default_rng(9)
    noise = pd.Series(rng.normal(size=250))
    walk = noise.cumsum()
    assert adf_statistic(noise)["adf_stat"] < adf_statistic(walk)["adf_stat"]
