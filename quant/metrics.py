"""Trade-level expectancy and Sharpe-ratio diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EULER_MASCHERONI = 0.5772156649015329


def _finite(values) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return array[np.isfinite(array)]


def trade_expectancy(returns) -> dict[str, float]:
    """Per-trade EV after costs, payoff ratio and breakeven win rate."""
    values = _finite(returns)
    if values.size == 0:
        return {
            "n_trades": 0, "win_rate": np.nan, "avg_win": np.nan, "avg_loss": np.nan,
            "payoff_ratio": np.nan, "expectancy": np.nan, "breakeven_win_rate": np.nan,
        }
    wins = values[values > 0]
    losses = values[values < 0]
    win_rate = float(len(wins) / values.size)
    loss_rate = float(len(losses) / values.size)
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(-losses.mean()) if len(losses) else 0.0
    payoff = avg_win / avg_loss if avg_loss > 0 else np.nan
    expectancy = win_rate * avg_win - loss_rate * avg_loss
    breakeven = avg_loss / (avg_win + avg_loss) if (avg_win + avg_loss) > 0 else np.nan
    return {
        "n_trades": int(values.size),
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff_ratio": payoff,
        "expectancy": float(expectancy),
        "breakeven_win_rate": float(breakeven) if np.isfinite(breakeven) else np.nan,
    }


def sharpe_ratio(returns, *, periods: float = 365.0) -> float:
    values = _finite(returns)
    if values.size < 2:
        return np.nan
    scale = values.std(ddof=1)
    if scale == 0:
        return np.nan
    return float(np.sqrt(periods) * values.mean() / scale)


def _moments(returns) -> tuple[np.ndarray, float, float, float]:
    values = _finite(returns)
    if values.size < 3:
        return values, np.nan, np.nan, np.nan
    sr = float(values.mean() / values.std(ddof=1)) if values.std(ddof=1) > 0 else np.nan
    skew = float(stats.skew(values, bias=False))
    kurt = float(stats.kurtosis(values, fisher=False, bias=False))
    return values, sr, skew, kurt


def probabilistic_sharpe_ratio(returns, *, benchmark: float = 0.0) -> float:
    """Bailey and López de Prado PSR using sample skewness and kurtosis."""
    values, sr, skew, kurt = _moments(returns)
    if values.size < 3 or not np.isfinite(sr):
        return np.nan
    numerator = (sr - benchmark) * np.sqrt(values.size - 1)
    variance = 1 - skew * sr + ((kurt - 1) / 4.0) * sr ** 2
    if variance <= 0:
        return np.nan
    return float(stats.norm.cdf(numerator / np.sqrt(variance)))


def minimum_track_record_length(returns, *, benchmark: float = 0.0, alpha: float = 0.05) -> float:
    """Observations needed for PSR to exceed ``1 - alpha`` versus ``benchmark``."""
    values, sr, skew, kurt = _moments(returns)
    if values.size < 3 or not np.isfinite(sr) or sr <= benchmark:
        return np.nan
    z = float(stats.norm.ppf(1 - alpha))
    variance = 1 - skew * sr + ((kurt - 1) / 4.0) * sr ** 2
    if variance <= 0:
        return np.nan
    return float(1 + variance * (z / (sr - benchmark)) ** 2)


def effective_sample_size(returns, *, max_lag: int | None = None) -> float:
    """Autocorrelation-adjusted sample size using the Bartlett lag window."""
    values = _finite(returns)
    n = values.size
    if n < 3:
        return float(n)
    centered = values - values.mean()
    variance = float(centered @ centered)
    if variance == 0:
        return float(n)
    lag_limit = max_lag if max_lag is not None else min(n - 1, int(np.floor(n ** 0.5)))
    rho_sum = 0.0
    for lag in range(1, lag_limit + 1):
        rho = float(centered[lag:] @ centered[:-lag] / variance)
        weight = 1 - lag / (lag_limit + 1)
        rho_sum += weight * rho
    inflation = 1 + 2 * rho_sum
    if inflation <= 0:
        return float(n)
    return float(n / inflation)


def expected_max_sharpe(n_trials: int, sr_std: float) -> float:
    """Expected maximum Sharpe under the Bailey–López de Prado null."""
    if n_trials < 1 or not np.isfinite(sr_std) or sr_std <= 0:
        return 0.0
    if n_trials == 1:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * np.e))
    return float(sr_std * ((1 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2))


def deflated_sharpe_ratio(returns, *, n_trials: int = 1, sr_std: float | None = None) -> float:
    """DSR as PSR versus the expected maximum Sharpe from ``n_trials``."""
    values, sr, _, _ = _moments(returns)
    if values.size < 3 or not np.isfinite(sr):
        return np.nan
    if sr_std is None:
        sr_std = float(1 / np.sqrt(values.size - 1))
    benchmark = expected_max_sharpe(n_trials, sr_std)
    return probabilistic_sharpe_ratio(values, benchmark=benchmark)


def circular_permutation_test(
    signals,
    returns,
    *,
    n_perm: int = 1000,
    seed: int = 419,
    statistic: str = "mean",
) -> dict[str, float]:
    """Shift-permutation test that keeps the signal's serial dependence intact."""
    signal = np.asarray(signals, dtype=float)
    ret = np.asarray(returns, dtype=float)
    if signal.shape != ret.shape:
        raise ValueError("signals and returns must have the same length")
    mask = np.isfinite(signal) & np.isfinite(ret)
    signal, ret = signal[mask], ret[mask]
    if signal.size < 3:
        return {"observed": np.nan, "p_value": np.nan, "n_perm": n_perm}

    def score(sig):
        pnl = sig * ret
        if statistic == "sharpe":
            return sharpe_ratio(pnl, periods=1.0)
        return float(np.mean(pnl))

    observed = score(signal)
    rng = np.random.default_rng(seed)
    beat = 0
    for _ in range(n_perm):
        shift = int(rng.integers(1, signal.size))
        if score(np.roll(signal, shift)) >= observed:
            beat += 1
    p_value = (beat + 1) / (n_perm + 1)
    return {"observed": float(observed), "p_value": float(p_value), "n_perm": int(n_perm)}


def expanded_trade_metrics(trades, nav=None, *, n_trials: int = 1, n_perm: int = 200, seed: int = 419) -> dict:
    """Collect the expanded metrics used by the optional evaluation helpers."""
    if isinstance(trades, pd.DataFrame):
        frame = trades
    elif isinstance(trades, list) and trades and isinstance(trades[0], dict):
        frame = pd.DataFrame(trades)
    else:
        frame = None
    if frame is not None:
        if "net_return_pct" in frame.columns:
            returns = frame["net_return_pct"].to_numpy(dtype=float) / 100
        elif "gain" in frame.columns:
            returns = frame["gain"].to_numpy(dtype=float)
        else:
            raise ValueError("trades must contain net_return_pct or gain")
    else:
        returns = np.asarray(trades, dtype=float)
    summary = trade_expectancy(returns)
    equity_returns = None
    if nav is not None:
        series = pd.Series(nav, copy=False).astype(float)
        equity_returns = series.pct_change(fill_method=None).dropna().to_numpy()
    sample = equity_returns if equity_returns is not None and len(equity_returns) else returns
    summary.update({
        "sharpe": sharpe_ratio(sample),
        "psr": probabilistic_sharpe_ratio(sample),
        "min_track_record": minimum_track_record_length(sample),
        "effective_n": effective_sample_size(sample),
        "dsr": deflated_sharpe_ratio(sample, n_trials=n_trials),
    })
    if len(returns) >= 3:
        signals = np.sign(returns)
        perm = circular_permutation_test(signals, returns, n_perm=n_perm, seed=seed)
        summary["perm_p_value"] = perm["p_value"]
        summary["perm_observed"] = perm["observed"]
    else:
        summary["perm_p_value"] = np.nan
        summary["perm_observed"] = np.nan
    return summary
