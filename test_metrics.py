"""Expanded trade and Sharpe diagnostics."""

import numpy as np
import pytest

from quant.metrics import (
    circular_permutation_test,
    deflated_sharpe_ratio,
    effective_sample_size,
    expanded_trade_metrics,
    minimum_track_record_length,
    probabilistic_sharpe_ratio,
    trade_expectancy,
)


def test_expectancy_payoff_and_breakeven():
    returns = np.array([0.02, 0.02, -0.01, -0.01, 0.02])
    stats = trade_expectancy(returns)
    assert stats["win_rate"] == pytest.approx(0.6)
    assert stats["payoff_ratio"] == pytest.approx(2.0)
    assert stats["expectancy"] == pytest.approx(0.6 * 0.02 - 0.4 * 0.01)
    assert stats["breakeven_win_rate"] == pytest.approx(1 / 3)


def test_psr_and_min_track_record_increase_with_sample():
    rng = np.random.default_rng(2)
    short = rng.normal(0.002, 0.01, 40)
    long = rng.normal(0.002, 0.01, 400)
    assert probabilistic_sharpe_ratio(long) > probabilistic_sharpe_ratio(short)
    assert minimum_track_record_length(long) < len(long) or np.isnan(minimum_track_record_length(short))
    assert 0 <= deflated_sharpe_ratio(long, n_trials=8) <= 1


def test_effective_sample_size_falls_with_autocorrelation():
    rng = np.random.default_rng(8)
    iid = rng.normal(size=300)
    ar = np.zeros(300)
    for i in range(1, 300):
        ar[i] = 0.8 * ar[i - 1] + rng.normal()
    assert effective_sample_size(ar) < effective_sample_size(iid)


def test_circular_permutation_detects_aligned_signal():
    rng = np.random.default_rng(1)
    returns = rng.normal(0, 0.01, 120)
    aligned = np.sign(returns)
    noise = rng.choice([-1.0, 1.0], size=120)
    strong = circular_permutation_test(aligned, returns, n_perm=200, seed=1)
    weak = circular_permutation_test(noise, returns, n_perm=200, seed=1)
    assert strong["p_value"] < weak["p_value"]
    summary = expanded_trade_metrics(returns, n_perm=50)
    assert "psr" in summary and "dsr" in summary and "expectancy" in summary
    listed = expanded_trade_metrics(
        [{"net_return_pct": 2.0}, {"net_return_pct": -1.0}, {"net_return_pct": 1.5}],
        n_perm=20,
    )
    assert listed["n_trades"] == 3
    assert listed["win_rate"] == 2 / 3
