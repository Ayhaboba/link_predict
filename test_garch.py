"""GARCH(1,1)-t estimation, causality and pipeline integration."""

import numpy as np
import pandas as pd
import pytest

from forecast_models import SEED, append_garch_feature, fit_predict
from garch_features import compute_garch_volatility, garch_feature_frame
from link_20d import VARIANTS, build_dataset, variant_map
from quant.causality import assert_prefix_equal, truncate_tail


def simulate_garch_t(n=1200, omega=0.05, alpha=0.08, beta=0.90, nu=8.0, seed=419):
    rng = np.random.default_rng(seed)
    variance = np.empty(n)
    returns = np.empty(n)
    variance[0] = omega / (1 - alpha - beta)
    scale = np.sqrt((nu - 2) / nu)
    for t in range(n):
        shock = rng.standard_t(nu) * scale
        returns[t] = np.sqrt(variance[t]) * shock
        if t + 1 < n:
            variance[t + 1] = omega + alpha * returns[t] ** 2 + beta * variance[t]
    dates = pd.date_range("2018-01-01", periods=n)
    return pd.Series(returns, index=dates, name="return"), pd.Series(np.sqrt(variance), index=dates)


def test_garch_tracks_known_conditional_volatility():
    returns, true_vol = simulate_garch_t()
    estimated = compute_garch_volatility(
        returns, horizon=1, min_obs=250, refit_every=20, dist="t", scale=1.0
    )
    aligned = pd.concat([estimated, true_vol], axis=1, keys=["est", "true"]).dropna()
    corr = float(aligned["est"].corr(aligned["true"]))
    assert corr > 0.7
    from arch import arch_model

    fitted = arch_model(returns, vol="Garch", p=1, q=1, dist="t", rescale=False).fit(disp="off")
    assert fitted.params["alpha[1]"] == pytest.approx(0.08, abs=0.08)
    assert fitted.params["beta[1]"] == pytest.approx(0.90, abs=0.12)


def test_garch_prefix_is_unchanged_after_tail_truncation():
    returns, _ = simulate_garch_t(n=400)
    cutoff = returns.index[320]
    full = compute_garch_volatility(returns, min_obs=80, refit_every=10, scale=1.0)
    cut = compute_garch_volatility(truncate_tail(returns, cutoff), min_obs=80, refit_every=10, scale=1.0)
    assert_prefix_equal(full, cut, cutoff)


def test_garch_nan_before_min_obs_and_scale_roundtrip():
    dates = pd.date_range("2020-01-01", periods=90)
    decimal = pd.Series(np.sin(np.arange(90)) / 50, index=dates)
    vol = compute_garch_volatility(decimal, min_obs=40, refit_every=5)
    assert vol.iloc[:39].isna().all()
    assert vol.iloc[40:].notna().all()
    percent = decimal * 100
    vol_pct = compute_garch_volatility(percent, min_obs=40, refit_every=5, scale=1.0)
    np.testing.assert_allclose(vol.dropna() * 100, vol_pct.dropna(), rtol=1e-6, atol=1e-8)


def test_link_20d_garch_features_are_optional_and_causal():
    dates = pd.date_range("2020-01-01", periods=180)
    closes = pd.Series(100 * np.cumprod(1 + np.sin(np.arange(180)) / 80), index=dates, name="link")
    default = build_dataset(closes)
    assert "garch_vol_1d" not in default.columns
    assert list(VARIANTS) == ["base", "regime", "momentum", "risk", "all"]
    data = build_dataset(closes, garch_features=True, garch_min_obs=60, garch_refit_every=10)
    assert {"garch_vol_1d", "garch_vol_20d"} <= set(data.columns)
    variants = variant_map(garch_features=True)
    assert "garch" in variants
    assert "garch_vol_1d" in variants["all"]
    pivot = data.index[40]
    altered = closes.copy()
    altered.loc[altered.index > pivot] *= 1.2
    changed = build_dataset(altered, garch_features=True, garch_min_obs=60, garch_refit_every=10)
    pd.testing.assert_series_equal(
        data.loc[pivot, ["garch_vol_1d", "garch_vol_20d"]],
        changed.loc[pivot, ["garch_vol_1d", "garch_vol_20d"]],
    )


def test_forecast_models_accept_optional_garch_column():
    rng = np.random.default_rng(SEED)
    x_train = rng.normal(size=(40, 3))
    x_test = rng.normal(size=(8, 3))
    y_train = x_train[:, 0] + 0.1 * rng.normal(size=40)
    garch_train = np.abs(rng.normal(size=40))
    garch_test = np.abs(rng.normal(size=8))
    stacked = append_garch_feature(x_train, garch_train)
    assert stacked.shape == (40, 4)
    pred = fit_predict(
        "Ridge", {"alpha": 10.0}, x_train, y_train, x_test, garch=(garch_train, garch_test)
    )
    assert pred.shape == (8,)
    assert np.isfinite(pred).all()
    frame = garch_feature_frame(pd.Series(rng.normal(0, 0.02, 120)), min_obs=40, refit_every=10)
    assert list(frame.columns) == ["garch_vol_1d", "garch_vol_20d"]
