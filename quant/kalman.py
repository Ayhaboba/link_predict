"""Causal Harvey local-linear-trend Kalman filter on log price."""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_VOL_WINDOW = 20
DEFAULT_LEVEL_SCALE = 0.1
DEFAULT_SLOPE_SCALE = 0.01


def local_linear_trend_tstat(
    closes: pd.Series,
    *,
    vol_window: int = DEFAULT_VOL_WINDOW,
    level_scale: float = DEFAULT_LEVEL_SCALE,
    slope_scale: float = DEFAULT_SLOPE_SCALE,
) -> pd.DataFrame:
    """Filter log-price with a local linear trend and emit slope / sd(slope).

    Observation and state noise are scaled by the trailing realized volatility
    of log returns, using only returns already observed at each date. The
    recursion is a forward filter: there is no smoother and no future residual.
    """
    prices = pd.Series(closes, copy=False).astype(float)
    if (prices <= 0).any():
        raise ValueError("Kalman trend requires strictly positive prices")
    log_price = np.log(prices)
    log_return = log_price.diff()
    realized = log_return.rolling(vol_window, min_periods=vol_window).std(ddof=0)

    n = len(prices)
    slope = np.full(n, np.nan)
    slope_sd = np.full(n, np.nan)
    tstat = np.full(n, np.nan)
    level = np.full(n, np.nan)

    # Diffuse initialisation on the first finite observation.
    state = np.zeros(2)
    covariance = np.eye(2) * 1e3
    started = False
    transition = np.array([[1.0, 1.0], [0.0, 1.0]])

    values = log_price.to_numpy()
    vols = realized.to_numpy()
    for i in range(n):
        observation = values[i]
        vol = vols[i]
        if not np.isfinite(observation):
            continue
        if not started:
            state[:] = (observation, 0.0)
            level[i] = observation
            started = True
            continue
        if not np.isfinite(vol) or vol <= 0:
            # Keep predicting with the last finite scale once the filter is live.
            vol = next((vols[j] for j in range(i - 1, -1, -1) if np.isfinite(vols[j]) and vols[j] > 0), np.nan)
            if not np.isfinite(vol):
                continue
        obs_var = vol ** 2
        process = np.diag([(level_scale * vol) ** 2, (slope_scale * vol) ** 2])
        predicted = transition @ state
        predicted_cov = transition @ covariance @ transition.T + process
        innovation = observation - predicted[0]
        innovation_var = predicted_cov[0, 0] + obs_var
        gain = predicted_cov[:, 0] / innovation_var
        state = predicted + gain * innovation
        covariance = predicted_cov - np.outer(gain, predicted_cov[0, :])
        covariance = 0.5 * (covariance + covariance.T)
        level[i] = state[0]
        slope[i] = state[1]
        slope_sd[i] = np.sqrt(max(covariance[1, 1], 0.0))
        tstat[i] = slope[i] / slope_sd[i] if slope_sd[i] > 0 else np.nan

    return pd.DataFrame(
        {
            "kalman_level": level,
            "kalman_slope": slope,
            "kalman_slope_sd": slope_sd,
            "kalman_trend_tstat": tstat,
        },
        index=prices.index,
    )
