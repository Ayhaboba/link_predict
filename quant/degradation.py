"""Alpha-decay monitors for trade returns and R-multiples."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _as_returns(values) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return array[np.isfinite(array)]


def equity_curve(returns) -> np.ndarray:
    values = _as_returns(returns)
    return np.cumprod(1 + values) if values.size else np.array([])


def drawdown_curve(returns) -> np.ndarray:
    equity = equity_curve(returns)
    if equity.size == 0:
        return equity
    peaks = np.maximum.accumulate(equity)
    return 1 - equity / peaks


def block_bootstrap_indices(n: int, block: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        return np.empty((n_boot, 0), dtype=int)
    width = min(block, n)
    starts = rng.integers(0, n - width + 1, size=(n_boot, (n + width - 1) // width))
    samples = (starts[:, :, None] + np.arange(width)).reshape(n_boot, -1)[:, :n]
    return np.clip(samples, 0, n - 1)


def bootstrap_drawdown_envelopes(
    returns,
    *,
    block: int = 5,
    n_boot: int = 500,
    quantiles: tuple[float, ...] = (0.90, 0.95),
    seed: int = 419,
) -> pd.DataFrame:
    """Block-bootstrapped drawdown envelopes indexed by trade count."""
    values = _as_returns(returns)
    rng = np.random.default_rng(seed)
    draws = block_bootstrap_indices(len(values), block, n_boot, rng)
    curves = np.vstack([drawdown_curve(values[index]) for index in draws]) if len(values) else np.empty((n_boot, 0))
    frame = pd.DataFrame({"trade": np.arange(1, len(values) + 1), "drawdown": drawdown_curve(values)})
    for quantile in quantiles:
        frame[f"dd_p{int(quantile * 100)}"] = np.quantile(curves, quantile, axis=0) if len(values) else []
    return frame


def monte_carlo_equity_bands(
    returns,
    *,
    n_boot: int = 500,
    block: int = 5,
    quantiles: tuple[float, ...] = (0.05, 0.50, 0.95),
    seed: int = 419,
) -> pd.DataFrame:
    values = _as_returns(returns)
    rng = np.random.default_rng(seed)
    draws = block_bootstrap_indices(len(values), block, n_boot, rng)
    curves = np.vstack([equity_curve(values[index]) for index in draws]) if len(values) else np.empty((n_boot, 0))
    frame = pd.DataFrame({"trade": np.arange(1, len(values) + 1), "equity": equity_curve(values)})
    for quantile in quantiles:
        frame[f"eq_p{int(quantile * 100)}"] = np.quantile(curves, quantile, axis=0) if len(values) else []
    return frame


def cusum_path(values, k: float) -> np.ndarray:
    """One-sided CUSUM S_t = max(0, S_{t-1} + z_t - K)."""
    series = _as_returns(values)
    path = np.zeros(len(series))
    current = 0.0
    for i, value in enumerate(series):
        current = max(0.0, current + value - k)
        path[i] = current
    return path


def calibrate_cusum_threshold(
    values,
    *,
    k: float | None = None,
    n_boot: int = 500,
    quantile: float = 0.95,
    seed: int = 419,
) -> dict[str, float]:
    """Bootstrap the CUSUM peak under a recentred null and take a high quantile."""
    series = _as_returns(values)
    if series.size == 0:
        return {"k": np.nan, "threshold": np.nan, "observed_peak": np.nan}
    scale = series.std(ddof=1) if series.size > 1 else 1.0
    z = (series - series.mean()) / scale if scale > 0 else series * 0
    allowance = 0.5 if k is None else float(k)
    observed = float(cusum_path(-z, allowance).max()) if series.size else np.nan
    rng = np.random.default_rng(seed)
    peaks = []
    for _ in range(n_boot):
        sample = rng.choice(z, size=len(z), replace=True)
        peaks.append(cusum_path(-sample, allowance).max())
    threshold = float(np.quantile(peaks, quantile))
    return {
        "k": allowance,
        "threshold": threshold,
        "observed_peak": observed,
        "breached": bool(observed > threshold) if np.isfinite(observed) else False,
    }


def rolling_alpha_ci(
    strategy,
    benchmark,
    *,
    window: int = 20,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Causal rolling mean excess return and a normal confidence interval."""
    excess = pd.Series(strategy, copy=False).astype(float) - pd.Series(benchmark, copy=False).astype(float)
    mean = excess.rolling(window, min_periods=window).mean()
    std = excess.rolling(window, min_periods=window).std(ddof=1)
    z = float(pd.Series([1 - alpha / 2]).map(lambda _: 1.959963984540054).iloc[0])
    half = z * std / np.sqrt(window)
    return pd.DataFrame({"alpha": mean, "alpha_low": mean - half, "alpha_high": mean + half})


def monitor_degradation(
    trade_returns,
    *,
    r_multiples=None,
    benchmark=None,
    block: int = 5,
    n_boot: int = 400,
    seed: int = 419,
) -> dict:
    """Run the monitor on trade returns and, optionally, on R-multiples."""
    report = {
        "returns": _monitor_one(trade_returns, benchmark=benchmark, block=block, n_boot=n_boot, seed=seed),
    }
    if r_multiples is not None:
        report["r_multiples"] = _monitor_one(r_multiples, benchmark=None, block=block, n_boot=n_boot, seed=seed)
    return report


def _monitor_one(values, *, benchmark, block, n_boot, seed) -> dict:
    series = pd.Series(values, copy=False).astype(float)
    payload = {
        "drawdowns": bootstrap_drawdown_envelopes(series, block=block, n_boot=n_boot, seed=seed),
        "equity_bands": monte_carlo_equity_bands(series, block=block, n_boot=n_boot, seed=seed),
        "cusum": calibrate_cusum_threshold(series, n_boot=n_boot, seed=seed),
    }
    if benchmark is not None:
        payload["rolling_alpha"] = rolling_alpha_ci(series, benchmark)
    return payload
