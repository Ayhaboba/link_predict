"""Causal regime indicators, percentiles and hysteresis."""

import numpy as np
import pandas as pd
import pytest

from market_data import btc_regime
from quant.regime import (
    adx,
    apply_hysteresis,
    atr_percent,
    causal_rolling_percentile,
    kaufman_efficiency_ratio,
    lo_mackinlay_variance_ratio,
    percentile_regime,
)


def _closes(n=400, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    return pd.Series(price, index=dates, name="close")


def test_kaufman_er_is_one_on_a_straight_line():
    dates = pd.date_range("2020-01-01", periods=40)
    closes = pd.Series(np.linspace(10, 20, 40), index=dates)
    er = kaufman_efficiency_ratio(closes, window=20)
    assert er.iloc[:20].isna().all()
    np.testing.assert_allclose(er.iloc[20:], 1.0)


def test_variance_ratio_near_one_for_iid_noise():
    rng = np.random.default_rng(11)
    dates = pd.date_range("2020-01-01", periods=400)
    closes = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400))), index=dates)
    vr = lo_mackinlay_variance_ratio(closes)
    assert vr.iloc[:124].isna().all()
    assert 0.5 < float(vr.dropna().median()) < 1.5


def test_adx_and_atr_percent_are_causal_and_positive():
    closes = _closes()
    high = closes * 1.01
    low = closes * 0.99
    adx_values = adx(high, low, closes)
    atr = atr_percent(closes, high, low)
    assert adx_values.dropna().gt(0).all()
    assert atr.dropna().gt(0).all()
    pivot = closes.index[80]
    changed = closes.copy()
    changed.iloc[81:] *= 1.4
    assert adx(changed * 1.01, changed * 0.99, changed).at[pivot] == adx_values.at[pivot]
    assert atr_percent(changed, changed * 1.01, changed * 0.99).at[pivot] == atr.at[pivot]


def test_rolling_percentile_uses_only_trailing_window():
    values = pd.Series(np.arange(10, dtype=float))
    q = causal_rolling_percentile(values, window=5, quantile=1.0)
    assert q.iloc[:4].isna().all()
    assert q.iloc[4] == 4
    changed = values.copy()
    changed.iloc[7:] = 100
    assert causal_rolling_percentile(changed, window=5, quantile=1.0).iloc[6] == q.iloc[6]


def test_percentile_regime_and_default_btc_regime_stay_separate():
    dates = pd.date_range("2020-01-01", periods=80)
    closes = pd.Series(np.r_[np.full(40, 100.0), np.linspace(100, 130, 40)], index=dates)
    fixed = btc_regime(closes)
    percentile = btc_regime(closes, threshold_mode="percentile", percentile_window=20)
    assert fixed.dropna().isin([-1, 0, 1]).all()
    assert percentile.dropna().isin([-1, 0, 1]).all()
    momentum = np.log(closes).diff().rolling(20).sum()
    coded = percentile_regime(momentum, window=20)
    pd.testing.assert_series_equal(percentile.dropna(), coded.dropna().rename("btc_regime"), check_dtype=False)


def test_hysteresis_requires_confirmation_and_wider_entry():
    values = pd.Series([0, 0, 7, 7, 7, 7, 7, 3, 3, 3, 3, 3, -7, -7, -7, -7, -7], dtype=float)
    state = apply_hysteresis(
        values, entry_high=6, exit_high=4, entry_low=-6, exit_low=-4, min_duration=5
    )
    assert list(state.iloc[:6]) == [0, 0, 0, 0, 0, 0]
    assert state.iloc[6] == 1
    assert state.iloc[10] == 1
    assert state.iloc[11] == 0
    with pytest.raises(ValueError):
        apply_hysteresis(values, entry_high=4, exit_high=6, entry_low=-6, exit_low=-4)
