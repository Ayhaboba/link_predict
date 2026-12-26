"""Drawdown envelopes, CUSUM calibration and rolling alpha intervals."""

import numpy as np
import pandas as pd

from quant.degradation import (
    calibrate_cusum_threshold,
    cusum_path,
    monitor_degradation,
    rolling_alpha_ci,
)


def test_cusum_resets_at_zero_and_accumulates_only_excess():
    path = cusum_path([0.2, 0.2, -1.0, 0.4], k=0.1)
    np.testing.assert_allclose(path, [0.1, 0.2, 0.0, 0.3])


def test_bootstrap_cusum_threshold_is_positive():
    rng = np.random.default_rng(6)
    values = rng.normal(0, 1, 80)
    calibrated = calibrate_cusum_threshold(values, n_boot=100, seed=6)
    assert calibrated["threshold"] > 0
    assert "observed_peak" in calibrated


def test_monitor_runs_on_returns_and_r_multiples():
    rng = np.random.default_rng(12)
    returns = rng.normal(0.001, 0.02, 60)
    r_multiples = returns / 0.01
    report = monitor_degradation(returns, r_multiples=r_multiples, n_boot=80, seed=12)
    assert {"drawdowns", "equity_bands", "cusum"} <= set(report["returns"])
    assert "dd_p90" in report["returns"]["drawdowns"].columns
    assert "eq_p95" in report["r_multiples"]["equity_bands"].columns
    alpha = rolling_alpha_ci(pd.Series(returns), pd.Series(np.zeros(60)), window=10)
    assert alpha["alpha"].iloc[:9].isna().all()
    assert alpha["alpha_low"].dropna().le(alpha["alpha"].dropna()).all()
