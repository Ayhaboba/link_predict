"""Walk-forward correlation-adjusted combination of strategy return streams."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

ANNUALIZATION = 365.0


def _as_frame(returns) -> pd.DataFrame:
    frame = pd.DataFrame(returns).astype(float)
    if frame.shape[1] < 1:
        raise ValueError("Need at least one strategy return stream")
    return frame


def causal_annualized_vol(returns: pd.Series, window: int = 60) -> pd.Series:
    vol = returns.rolling(window, min_periods=window).std(ddof=1)
    return vol * np.sqrt(ANNUALIZATION)


def equalize_volatility(
    returns,
    *,
    target_vol: float = 0.10,
    window: int = 60,
) -> pd.DataFrame:
    """Scale each stream by trailing volatility known at the previous close."""
    frame = _as_frame(returns)
    scaled = pd.DataFrame(index=frame.index, columns=frame.columns, dtype=float)
    for column in frame.columns:
        vol = causal_annualized_vol(frame[column], window).shift(1)
        scaled[column] = frame[column] * (target_vol / vol.replace(0, np.nan))
    return scaled


def average_pairwise_correlation(corr: np.ndarray) -> float:
    n = corr.shape[0]
    if n < 2:
        return 0.0
    mask = ~np.eye(n, dtype=bool)
    values = corr[mask]
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else 0.0


def correlation_adjusted_weights(corr: np.ndarray) -> np.ndarray:
    """``w_i = 1 / (n * sqrt(n + n(n-1) max(0, rho_bar)))``, then normalised."""
    n = corr.shape[0]
    rho = max(0.0, average_pairwise_correlation(corr))
    raw = 1.0 / (n * np.sqrt(n + n * (n - 1) * rho))
    weights = np.full(n, raw)
    total = weights.sum()
    return weights / total if total else np.full(n, 1 / n)


def equal_weights(n: int) -> np.ndarray:
    return np.full(n, 1 / n)


def min_variance_weights(cov: np.ndarray) -> np.ndarray:
    n = cov.shape[0]
    try:
        inv = np.linalg.pinv(cov)
    except np.linalg.LinAlgError:
        return equal_weights(n)
    raw = inv @ np.ones(n)
    raw = np.clip(raw, 0, None)
    total = raw.sum()
    return raw / total if total else equal_weights(n)


def erc_weights(cov: np.ndarray, *, steps: int = 250) -> np.ndarray:
    """Long-only equal-risk-contribution weights by cyclical coordinate updates."""
    n = cov.shape[0]
    weights = equal_weights(n)
    for _ in range(steps):
        sigma = cov @ weights
        risk = weights * sigma
        target = risk.mean()
        for i in range(n):
            if cov[i, i] <= 0:
                continue
            weights[i] = weights[i] * target / risk[i] if risk[i] > 0 else weights[i]
        weights = np.clip(weights, 1e-12, None)
        weights /= weights.sum()
    return weights


def hrp_weights(cov: np.ndarray) -> np.ndarray:
    """Hierarchical risk parity using correlation distance and recursive bisection."""
    n = cov.shape[0]
    if n == 1:
        return np.array([1.0])
    vol = np.sqrt(np.clip(np.diag(cov), 1e-18, None))
    corr = cov / np.outer(vol, vol)
    corr = np.clip(corr, -1, 1)
    distance = np.sqrt(np.clip(0.5 * (1 - corr), 0, None))
    np.fill_diagonal(distance, 0)
    order = leaves_list(linkage(squareform(distance, checks=False), method="single"))
    weights = np.ones(n)
    clusters = [order.tolist()]
    while clusters:
        cluster = clusters.pop(0)
        if len(cluster) <= 1:
            continue
        split = len(cluster) // 2
        left, right = cluster[:split], cluster[split:]
        left_var = _cluster_variance(cov, left)
        right_var = _cluster_variance(cov, right)
        alloc_left = 1 - left_var / (left_var + right_var) if (left_var + right_var) else 0.5
        weights[left] *= alloc_left
        weights[right] *= 1 - alloc_left
        clusters.extend([left, right])
    weights = np.clip(weights, 0, None)
    return weights / weights.sum()


def _cluster_variance(cov: np.ndarray, members: list[int]) -> float:
    sub = cov[np.ix_(members, members)]
    inv_diag = 1 / np.clip(np.diag(sub), 1e-18, None)
    parity = inv_diag / inv_diag.sum()
    return float(parity @ sub @ parity)


def _covariance(sample: pd.DataFrame) -> np.ndarray:
    cov = sample.cov().to_numpy()
    n = cov.shape[0]
    ridge = 1e-8 * np.eye(n)
    return cov + ridge


def walk_forward_weights(
    returns,
    *,
    method: str = "corr_adjusted",
    min_history: int = 60,
    refit_every: int = 20,
) -> pd.DataFrame:
    """Estimate combination weights using only returns strictly before each date."""
    frame = _as_frame(returns)
    weights = pd.DataFrame(np.nan, index=frame.index, columns=frame.columns)
    current = equal_weights(frame.shape[1])
    for i, date in enumerate(frame.index):
        if i >= min_history and (i == min_history or (i - min_history) % refit_every == 0):
            history = frame.iloc[:i].dropna()
            if len(history) >= min_history:
                current = _weights_for(history, method)
        if i >= min_history:
            weights.loc[date] = current
    return weights


def _weights_for(history: pd.DataFrame, method: str) -> np.ndarray:
    cov = _covariance(history)
    corr = history.corr().to_numpy()
    if method == "corr_adjusted":
        return correlation_adjusted_weights(corr)
    if method == "equal":
        return equal_weights(history.shape[1])
    if method == "erc":
        return erc_weights(cov)
    if method == "min_var":
        return min_variance_weights(cov)
    if method == "hrp":
        return hrp_weights(cov)
    raise ValueError(f"Unknown portfolio method: {method}")


def combine_strategies(
    returns,
    *,
    target_vol: float = 0.10,
    vol_window: int = 60,
    min_history: int = 60,
    methods: tuple[str, ...] = ("corr_adjusted", "equal", "erc", "min_var", "hrp"),
) -> dict:
    """Equalize OOS streams to a common volatility and compare combiners."""
    scaled = equalize_volatility(returns, target_vol=target_vol, window=vol_window)
    output = {"scaled_returns": scaled, "weights": {}, "portfolio_returns": {}}
    for method in methods:
        weights = walk_forward_weights(scaled, method=method, min_history=min_history)
        combined = (weights * scaled).sum(axis=1, min_count=1)
        output["weights"][method] = weights
        output["portfolio_returns"][method] = combined
    output["portfolio_returns"] = pd.DataFrame(output["portfolio_returns"])
    return output
