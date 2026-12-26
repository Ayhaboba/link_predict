"""Threshold-crossing entries and causal position sizing."""

import numpy as np
import pandas as pd
import pytest

from link_trade_actions import choose_actions, paper_portfolio, simulate_exit
from quant.execution import entry_mask, threshold_crossings
from quant.sizing import causal_asset_volatility, fixed_risk_fraction, position_fraction, volatility_target_fraction


def test_default_prediction_rule_matches_sign_threshold():
    signal = pd.Series([-0.2, 0.0, 0.1, 0.4])
    mask = entry_mask(signal, mode="prediction_pct", threshold=0.0, crossing_only=False)
    assert list(mask) == [False, False, True, True]


def test_crossing_only_does_not_reenter_while_signal_stays_high():
    signal = pd.Series([0.2, 0.6, 0.7, 0.4, 0.8])
    crossed = threshold_crossings(signal, 0.5)
    assert list(crossed) == [False, True, False, False, True]
    mask = entry_mask(signal, mode="probability", threshold=0.5, crossing_only=True)
    assert list(mask) == list(crossed)


def test_choose_actions_keeps_published_default():
    forecasts = pd.DataFrame({
        "model": ["XGBoost", "XGBoost"],
        "strategy": ["fixed", "fixed"],
        "decision": pd.to_datetime(["2020-01-01", "2020-01-02"]),
        "action": ["fixed", "fixed"],
        "prediction_pct": [0.4, -0.1],
    })
    chosen = choose_actions(forecasts)
    assert list(chosen.action) == ["fixed", "wait"]


def test_volatility_target_and_fixed_risk_fractions():
    fraction = volatility_target_fraction(0.02, target_vol=0.15, max_exposure=1.0)
    assert 0 < fraction <= 1
    risk = fixed_risk_fraction(100, 10, 9, risk_fraction=0.01, max_exposure=1.0)
    assert risk == pytest.approx(0.1)
    assert position_fraction(mode="full", signal=1.0) == 1.0
    dates = pd.date_range("2020-01-01", periods=40)
    closes = pd.Series(np.linspace(10, 12, 40), index=dates)
    vol = causal_asset_volatility(closes)
    changed = closes.copy()
    changed.iloc[30:] *= 1.5
    assert causal_asset_volatility(changed).iloc[29] == vol.iloc[29]


def test_paper_portfolio_default_sizing_matches_full_equity():
    dates = pd.date_range("2020-01-02", periods=20)
    path = pd.DataFrame({"open": 10.0, "high": 10.25, "low": 9.75, "close": 10.0, "volume": 100}, index=dates)
    closed = simulate_exit(path, 1, 0, 0)
    choices = pd.DataFrame({"decision": [dates[0] - pd.Timedelta(days=1)], "action": ["fixed"]})
    outcomes = choices.assign(
        entry=dates[0], entry_price=10.0, exit=closed.day, exit_price=closed.price,
        reason=closed.reason, net_return_pct=0.0, stop_atr=0.0,
    )
    nav, trades, blocked = paper_portfolio(choices, outcomes, path, dates[0], dates[-1], 20)
    nav_sized, trades_sized, _ = paper_portfolio(
        choices, outcomes, path, dates[0], dates[-1], 20, sizing="full"
    )
    pd.testing.assert_series_equal(nav, nav_sized)
    assert trades[0]["gain"] == trades_sized[0]["gain"]
    assert blocked == 0
    atr = pd.Series(1.0, index=pd.Index([dates[0] - pd.Timedelta(days=1)]))
    nav_risk, trades_risk, _ = paper_portfolio(
        choices, outcomes, path, dates[0], dates[-1], 20, sizing="fixed_risk", atr=atr
    )
    assert trades_risk[0]["fraction"] == pytest.approx(0.1)
    assert nav_risk.iloc[-1] != nav.iloc[-1] or trades_risk[0]["fraction"] == 1.0
