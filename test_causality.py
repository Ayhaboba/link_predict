"""Tail-truncation look-ahead checks for features, regimes, signals and backtests."""

import numpy as np
import pandas as pd

from link_20d import VARIANTS, build_dataset
from link_trade_actions import HOLD_DAYS, make_spot_features, paper_portfolio, simulate_exit
from markov_link import make_observations
from quant.causality import assert_prefix_equal, truncate_tail
from quant.cointegration import rolling_spread_features, spread_trading_signals
from quant.kalman import local_linear_trend_tstat
from quant.regime import apply_hysteresis, regime_feature_frame
from quant.validation import tail_truncation_check


def _link_closes(n=520):
    dates = pd.date_range("2020-01-01", periods=n)
    changes = 1 + np.sin(np.arange(n) / 7) / 80
    return pd.Series(100 * np.cumprod(changes), index=dates, name="link")


def test_link_20d_features_survive_tail_truncation():
    closes = _link_closes()
    cutoff = closes.index[430]
    tail_truncation_check(build_dataset, closes, cutoff, fields=list(VARIANTS["all"]))
    extra = build_dataset(closes, extra_features=True, percentile_window=60)
    extra_cut = build_dataset(truncate_tail(closes, cutoff), extra_features=True, percentile_window=60)
    fields = [column for column in extra.columns if column not in {"target_date", "actual_return_pct"}]
    assert_prefix_equal(extra[fields], extra_cut[fields], cutoff)


def test_regime_kalman_and_spread_are_prefix_stable():
    closes = _link_closes()
    btc = closes * 1.1 + 3
    cutoff = closes.index[280]
    tail_truncation_check(regime_feature_frame, closes, cutoff)
    tail_truncation_check(lambda series: local_linear_trend_tstat(series), closes, cutoff)
    full = rolling_spread_features(closes, btc)
    cut = rolling_spread_features(truncate_tail(closes, cutoff), truncate_tail(btc, cutoff))
    assert_prefix_equal(full, cut, cutoff)
    signals = spread_trading_signals(full["spread_z"], full["half_life"])
    signals_cut = spread_trading_signals(cut["spread_z"], cut["half_life"])
    assert_prefix_equal(signals[["position"]], signals_cut[["position"]], cutoff)


def test_hysteresis_and_markov_observations_are_causal():
    closes = _link_closes()
    momentum = closes.pct_change(fill_method=None).mul(100).rolling(20).sum()
    cutoff = closes.index[250]
    full = apply_hysteresis(momentum, entry_high=6, exit_high=4, entry_low=-6, exit_low=-4, min_duration=5)
    cut = apply_hysteresis(
        truncate_tail(momentum, cutoff), entry_high=6, exit_high=4, entry_low=-6, exit_low=-4, min_duration=5
    )
    assert_prefix_equal(full, cut, cutoff)
    observed = make_observations(closes)
    observed_cut = make_observations(truncate_tail(closes, cutoff))
    assert_prefix_equal(observed[["state"]], observed_cut[["state"]], cutoff)


def test_spot_features_and_completed_backtest_prefix_match_after_truncation():
    dates = pd.date_range("2020-01-01", periods=120)
    close = 10 + np.sin(np.arange(len(dates)))
    candles = pd.DataFrame({"open": close, "high": close + 0.2, "low": close - 0.2, "close": close}, index=dates)
    cutoff = dates[90]
    features, atr = make_spot_features(candles)
    cut_features, cut_atr = make_spot_features(truncate_tail(candles, cutoff))
    assert_prefix_equal(features, cut_features, cutoff)
    assert_prefix_equal(atr, cut_atr, cutoff)

    path = candles.iloc[40:40 + HOLD_DAYS]
    trade = simulate_exit(path, float(atr.iloc[39]), 0, 0)
    choices = pd.DataFrame({"decision": [dates[39]], "action": ["fixed"]})
    outcomes = choices.assign(
        entry=path.index[0], entry_price=path.open.iloc[0], exit=trade.day, exit_price=trade.price,
        reason=trade.reason, net_return_pct=0.0,
    )
    nav, trades, _ = paper_portfolio(choices, outcomes, candles, dates[40], dates[90], 20)
    nav_cut, trades_cut, _ = paper_portfolio(
        choices, outcomes, truncate_tail(candles, dates[90]), dates[40], dates[90], 20
    )
    pd.testing.assert_series_equal(nav, nav_cut)
    assert trades[0]["gain"] == trades_cut[0]["gain"]
