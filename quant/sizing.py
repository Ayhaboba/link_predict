"""Causal volatility targeting and fixed-fractional risk position sizing."""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_TARGET_VOL = 0.15
DEFAULT_VOL_WINDOW = 20
DEFAULT_RISK_FRACTION = 0.01
DEFAULT_MAX_EXPOSURE = 1.0
ANNUALIZATION = 365.0


def causal_asset_volatility(closes: pd.Series, window: int = DEFAULT_VOL_WINDOW) -> pd.Series:
    """Trailing close-to-close volatility known at each completed bar."""
    returns = pd.Series(closes, copy=False).astype(float).pct_change(fill_method=None)
    return returns.rolling(window, min_periods=window).std(ddof=0).rename("asset_vol")


def volatility_target_fraction(
    asset_vol: float,
    *,
    target_vol: float = DEFAULT_TARGET_VOL,
    signal: float = 1.0,
    max_exposure: float = DEFAULT_MAX_EXPOSURE,
    annualization: float = ANNUALIZATION,
) -> float:
    """``notional / equity = signal * (target_vol / asset_vol)`` with a cap."""
    if not np.isfinite(asset_vol) or asset_vol <= 0:
        return 0.0
    annual_vol = asset_vol * np.sqrt(annualization)
    raw = float(signal) * (target_vol / annual_vol)
    return float(np.clip(raw, -max_exposure, max_exposure))


def fixed_risk_fraction(
    equity: float,
    entry_price: float,
    stop_price: float,
    *,
    risk_fraction: float = DEFAULT_RISK_FRACTION,
    max_exposure: float = DEFAULT_MAX_EXPOSURE,
) -> float:
    """Size so that a stop-out loses ``risk_fraction`` of current equity."""
    if equity <= 0 or entry_price <= 0:
        return 0.0
    stop_distance = abs(entry_price - stop_price) / entry_price
    if stop_distance <= 0:
        return 0.0
    raw = risk_fraction / stop_distance
    return float(np.clip(raw, 0.0, max_exposure))


def position_fraction(
    *,
    mode: str = "full",
    signal: float = 1.0,
    asset_vol: float | None = None,
    target_vol: float = DEFAULT_TARGET_VOL,
    equity: float = 100.0,
    entry_price: float | None = None,
    stop_price: float | None = None,
    risk_fraction: float = DEFAULT_RISK_FRACTION,
    max_exposure: float = DEFAULT_MAX_EXPOSURE,
) -> float:
    """Dispatch the published 100%-equity baseline or an optional sizing rule."""
    if mode == "full":
        return float(np.clip(signal, -max_exposure, max_exposure))
    if mode == "vol_target":
        if asset_vol is None:
            raise ValueError("asset_vol is required for volatility targeting")
        return volatility_target_fraction(
            asset_vol, target_vol=target_vol, signal=signal, max_exposure=max_exposure
        )
    if mode == "fixed_risk":
        if entry_price is None or stop_price is None:
            raise ValueError("entry_price and stop_price are required for fixed-risk sizing")
        fraction = fixed_risk_fraction(
            equity, entry_price, stop_price, risk_fraction=risk_fraction, max_exposure=max_exposure
        )
        return float(np.sign(signal) * fraction) if signal != 0 else 0.0
    raise ValueError(f"Unknown sizing mode: {mode}")
