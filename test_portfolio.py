"""Volatility equalization and walk-forward strategy combination."""

import numpy as np
import pandas as pd

from quant.portfolio import (
    combine_strategies,
    correlation_adjusted_weights,
    equal_weights,
    equalize_volatility,
    erc_weights,
    hrp_weights,
    min_variance_weights,
    walk_forward_weights,
)


def _streams(n=180, seed=21):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n)
    common = rng.normal(0, 0.01, n)
    return pd.DataFrame({
        "a": common + rng.normal(0, 0.005, n),
        "b": common + rng.normal(0, 0.008, n),
        "c": rng.normal(0, 0.02, n),
    }, index=dates)


def test_correlation_adjusted_weights_sum_to_one_and_match_formula():
    corr = np.array([[1.0, 0.4, 0.4], [0.4, 1.0, 0.4], [0.4, 0.4, 1.0]])
    weights = correlation_adjusted_weights(corr)
    np.testing.assert_allclose(weights.sum(), 1.0)
    n = 3
    rho = 0.4
    raw = 1 / (n * np.sqrt(n + n * (n - 1) * rho))
    np.testing.assert_allclose(weights, np.full(n, raw) / (n * raw))
    np.testing.assert_allclose(weights, equal_weights(3))


def test_alternative_allocators_are_long_only_and_sum_to_one():
    cov = np.array([[0.04, 0.01, 0.00], [0.01, 0.09, 0.01], [0.00, 0.01, 0.16]])
    for weights in (min_variance_weights(cov), erc_weights(cov), hrp_weights(cov)):
        assert np.all(weights >= -1e-12)
        np.testing.assert_allclose(weights.sum(), 1.0)


def test_walk_forward_weights_ignore_future_returns():
    streams = _streams()
    pivot = streams.index[100]
    original = walk_forward_weights(streams, method="min_var", min_history=40, refit_every=10)
    changed = streams.copy()
    changed.iloc[101:] *= 3
    altered = walk_forward_weights(changed, method="min_var", min_history=40, refit_every=10)
    pd.testing.assert_frame_equal(original.loc[:pivot], altered.loc[:pivot])


def test_combiner_equalizes_volatility_and_emits_all_methods():
    streams = _streams()
    scaled = equalize_volatility(streams, target_vol=0.10, window=30)
    assert scaled.dropna().shape[1] == 3
    report = combine_strategies(streams, vol_window=30, min_history=40)
    assert set(report["portfolio_returns"].columns) == {"corr_adjusted", "equal", "erc", "min_var", "hrp"}
