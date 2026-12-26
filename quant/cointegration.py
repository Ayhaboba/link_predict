"""LINK–BTC hedge ratios, cointegration diagnostics and causal spread rules."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# MacKinnon (1991) response-surface coefficients for a constant, no-trend
# cointegration test. N is the number of series in the cointegrating regression.
_MACKINNON = {
    1: {
        0.01: (-3.4336, -5.999, -29.25),
        0.05: (-2.8621, -2.738, -8.36),
        0.10: (-2.5671, -1.438, -4.48),
    },
    2: {
        0.01: (-3.9001, -10.534, -30.03),
        0.05: (-3.3377, -5.967, -8.98),
        0.10: (-3.0462, -4.069, -5.73),
    },
}

HALF_LIFE_MIN = 20
HALF_LIFE_MAX = 120
ENTRY_Z = 2.0
EXIT_Z = 0.5
STOP_Z = 3.5


def _aligned_logs(link: pd.Series, btc: pd.Series) -> pd.DataFrame:
    frame = pd.DataFrame({"link": link, "btc": btc}).astype(float).dropna()
    if (frame <= 0).any().any():
        raise ValueError("Cointegration inputs must be positive prices")
    return np.log(frame)


def ols_hedge_ratio(link: pd.Series, btc: pd.Series) -> dict[str, float]:
    """OLS of log(LINK) on a constant and log(BTC)."""
    logs = _aligned_logs(link, btc)
    x = np.column_stack([np.ones(len(logs)), logs["btc"].to_numpy()])
    y = logs["link"].to_numpy()
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    fitted = x @ beta
    residual = y - fitted
    return {
        "intercept": float(beta[0]),
        "hedge_ratio": float(beta[1]),
        "residual_std": float(residual.std(ddof=1)),
        "n": int(len(logs)),
    }


def tls_hedge_ratio(link: pd.Series, btc: pd.Series) -> dict[str, float]:
    """Total-least-squares hedge ratio from the first principal component."""
    logs = _aligned_logs(link, btc)
    centered = logs - logs.mean()
    _, _, vt = np.linalg.svd(centered.to_numpy(), full_matrices=False)
    direction = vt[0]
    if abs(direction[1]) < 1e-15:
        raise ValueError("TLS hedge ratio is undefined for a degenerate BTC series")
    hedge = float(direction[0] / direction[1])
    intercept = float(logs["link"].mean() - hedge * logs["btc"].mean())
    residual = logs["link"] - intercept - hedge * logs["btc"]
    return {
        "intercept": intercept,
        "hedge_ratio": hedge,
        "residual_std": float(residual.std(ddof=1)),
        "n": int(len(logs)),
    }


def mackinnon_critical_values(n_obs: int, n_series: int = 2) -> dict[str, float]:
    """Finite-sample MacKinnon critical values for the Engle–Granger statistic."""
    if n_series not in _MACKINNON:
        raise ValueError("MacKinnon tables are implemented for one or two series")
    if n_obs < 10:
        raise ValueError("MacKinnon approximation needs at least 10 observations")
    values = {}
    for level, (c0, c1, c2) in _MACKINNON[n_series].items():
        values[f"{int(level * 100)}pct"] = c0 + c1 / n_obs + c2 / n_obs ** 2
    return values


def adf_statistic(series: pd.Series, lags: int | None = None) -> dict[str, float]:
    """Augmented Dickey–Fuller t-statistic with a constant and optional lags."""
    y = pd.Series(series, copy=False).astype(float).dropna()
    if lags is None:
        lags = int(np.floor((len(y) - 1) ** (1 / 3)))
    if len(y) < lags + 8:
        raise ValueError("ADF sample is too short for the requested lag length")
    delta = y.diff()
    frame = pd.DataFrame({"delta": delta, "lag_level": y.shift(1)})
    for lag in range(1, lags + 1):
        frame[f"lag_{lag}"] = delta.shift(lag)
    frame = frame.dropna()
    x = np.column_stack([np.ones(len(frame)), frame.drop(columns="delta").to_numpy()])
    target = frame["delta"].to_numpy()
    beta, *_ = np.linalg.lstsq(x, target, rcond=None)
    residual = target - x @ beta
    dof = len(target) - x.shape[1]
    sigma2 = float(residual @ residual / dof)
    xtx_inv = np.linalg.inv(x.T @ x)
    se = np.sqrt(np.maximum(np.diag(xtx_inv) * sigma2, 0.0))
    t_stat = float(beta[1] / se[1]) if se[1] > 0 else np.nan
    return {"adf_stat": t_stat, "lags": int(lags), "n": int(len(frame)), "gamma": float(beta[1])}


def engle_granger(link: pd.Series, btc: pd.Series, *, method: str = "ols") -> dict:
    """Engle–Granger residual test with MacKinnon critical values."""
    fit = ols_hedge_ratio(link, btc) if method == "ols" else tls_hedge_ratio(link, btc)
    logs = _aligned_logs(link, btc)
    residual = logs["link"] - fit["intercept"] - fit["hedge_ratio"] * logs["btc"]
    adf = adf_statistic(residual)
    critical = mackinnon_critical_values(adf["n"], n_series=2)
    return {
        "method": method,
        **fit,
        **adf,
        "critical_values": critical,
        "cointegrated_5pct": bool(adf["adf_stat"] < critical["5pct"]),
        "half_life": ou_half_life(residual),
        "residual": residual,
    }


def ou_half_life(spread: pd.Series) -> float:
    """Ornstein–Uhlenbeck half-life from Δs_t = a + b s_{t-1} + e_t."""
    series = pd.Series(spread, copy=False).astype(float).dropna()
    lagged = series.shift(1)
    delta = series.diff()
    frame = pd.DataFrame({"delta": delta, "lag": lagged}).dropna()
    if len(frame) < 8:
        return np.nan
    x = np.column_stack([np.ones(len(frame)), frame["lag"].to_numpy()])
    beta, *_ = np.linalg.lstsq(x, frame["delta"].to_numpy(), rcond=None)
    phi = 1.0 + float(beta[1])
    if phi <= 0 or phi >= 1:
        return np.nan
    return float(-np.log(2) / np.log(phi))


def causal_half_life_window(half_life: float, *, minimum: int = HALF_LIFE_MIN, maximum: int = HALF_LIFE_MAX) -> int:
    """Window length 3 × half-life, clamped to the configured day range."""
    if not np.isfinite(half_life) or half_life <= 0:
        return minimum
    return int(np.clip(round(3 * half_life), minimum, maximum))


def rolling_spread_features(
    link: pd.Series,
    btc: pd.Series,
    *,
    estimation_window: int = 120,
    method: str = "ols",
) -> pd.DataFrame:
    """Causal rolling hedge ratio, residual, half-life and z-score.

    At date t every estimate uses prices dated t or earlier. The z-score window
    is ``clamp(3 * half_life, 20, 120)`` using the half-life known at t.
    """
    logs = _aligned_logs(link, btc)
    hedge = np.full(len(logs), np.nan)
    intercept = np.full(len(logs), np.nan)
    residual = np.full(len(logs), np.nan)
    half_life = np.full(len(logs), np.nan)
    zscore = np.full(len(logs), np.nan)
    window_used = np.full(len(logs), np.nan)
    values = logs.to_numpy()
    fit_fn = ols_hedge_ratio if method == "ols" else tls_hedge_ratio

    for i in range(estimation_window - 1, len(logs)):
        sl = slice(i - estimation_window + 1, i + 1)
        sample_link = pd.Series(np.exp(values[sl, 0]))
        sample_btc = pd.Series(np.exp(values[sl, 1]))
        fit = fit_fn(sample_link, sample_btc)
        hedge[i] = fit["hedge_ratio"]
        intercept[i] = fit["intercept"]
        residual[i] = values[i, 0] - fit["intercept"] - fit["hedge_ratio"] * values[i, 1]
        past_residual = pd.Series(
            values[sl, 0] - fit["intercept"] - fit["hedge_ratio"] * values[sl, 1]
        )
        half_life[i] = ou_half_life(past_residual)
        width = causal_half_life_window(half_life[i])
        window_used[i] = width
        if i + 1 >= width:
            trail = residual[i - width + 1:i + 1]
            if np.isfinite(trail).sum() == width:
                scale = trail.std(ddof=1)
                if scale > 0:
                    zscore[i] = (residual[i] - trail.mean()) / scale

    return pd.DataFrame(
        {
            "hedge_ratio": hedge,
            "intercept": intercept,
            "spread": residual,
            "half_life": half_life,
            "z_window": window_used,
            "spread_z": zscore,
        },
        index=logs.index,
    )


def spread_trading_signals(
    zscore: pd.Series,
    half_life: pd.Series,
    *,
    entry: float = ENTRY_Z,
    exit: float = EXIT_Z,
    stop: float = STOP_Z,
) -> pd.DataFrame:
    """Causal z-score rules: enter |z|>2, exit 0.5, stop 3.5, time-stop 3×half-life."""
    z = pd.Series(zscore, copy=False).astype(float)
    hl = pd.Series(half_life, index=z.index).astype(float)
    position = 0
    held = 0
    positions = np.zeros(len(z), dtype=int)
    reasons = np.array([""] * len(z), dtype=object)
    for i, (value, life) in enumerate(zip(z.to_numpy(), hl.to_numpy())):
        if not np.isfinite(value):
            positions[i] = position
            continue
        time_stop = causal_half_life_window(life) if np.isfinite(life) else HALF_LIFE_MAX
        if position == 0:
            if value >= entry:
                position = -1
                held = 0
                reasons[i] = "enter_short_spread"
            elif value <= -entry:
                position = 1
                held = 0
                reasons[i] = "enter_long_spread"
        else:
            held += 1
            if abs(value) >= stop:
                reasons[i] = "stop"
                position = 0
                held = 0
            elif abs(value) <= exit:
                reasons[i] = "exit"
                position = 0
                held = 0
            elif held >= time_stop:
                reasons[i] = "time_stop"
                position = 0
                held = 0
        positions[i] = position
    return pd.DataFrame({"position": positions, "reason": reasons, "spread_z": z}, index=z.index)
