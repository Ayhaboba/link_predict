"""Causal expanding-window GARCH(1,1) volatility forecasts."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

DEFAULT_MIN_OBS = 252
DEFAULT_REFIT_EVERY = 1
DEFAULT_DIST = "t"


def _infer_scale(returns: pd.Series, scale: float | None) -> float:
    if scale is not None:
        if scale <= 0:
            raise ValueError("scale must be positive")
        return float(scale)
    finite = returns.dropna().abs()
    if finite.empty:
        return 1.0
    # Decimal returns are typically well below 1; percent returns are not.
    return 100.0 if float(finite.median()) < 1.0 else 1.0


def _fit_garch(history: pd.Series, dist: str, start_params=None):
    from arch import arch_model

    model = arch_model(history, mean="Constant", vol="Garch", p=1, q=1, dist=dist, rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit(disp="off", show_warning=False, starting_values=start_params)
    return result


def _apply_fixed(history: pd.Series, params: pd.Series, dist: str):
    from arch import arch_model

    model = arch_model(history, mean="Constant", vol="Garch", p=1, q=1, dist=dist, rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fix(params)


def _horizon_volatility(result, horizon: int) -> float:
    forecast = result.forecast(horizon=horizon, reindex=False)
    variance = float(forecast.variance.to_numpy()[-1, horizon - 1])
    if not np.isfinite(variance) or variance < 0:
        return np.nan
    return float(np.sqrt(variance))


def compute_garch_volatility(
    returns_series: pd.Series,
    horizon: int = 1,
    *,
    min_obs: int = DEFAULT_MIN_OBS,
    refit_every: int = DEFAULT_REFIT_EVERY,
    dist: str = DEFAULT_DIST,
    scale: float | None = None,
) -> pd.Series:
    """Walk forward a GARCH(1,1) volatility forecast with zero look-ahead.

    At each date ``t`` the model is estimated on returns up to and including
    ``t``. ``refit_every=1`` refits on every expanding window. A larger
    ``refit_every`` is a documented fast mode: parameters are refreshed every
    ``refit_every`` steps and then held fixed while the variance recursion is
    updated with returns that are already known at ``t``.

    Returns are multiplied by ``scale`` for the optimizer and the forecast
    volatility is divided by the same factor. ``scale=None`` uses 100 when the
    median absolute return is below 1 and 1 otherwise.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    if min_obs < 20:
        raise ValueError("min_obs must be at least 20")
    if refit_every < 1:
        raise ValueError("refit_every must be at least 1")

    returns = pd.Series(returns_series, copy=False).astype(float)
    output = pd.Series(np.nan, index=returns.index, name=f"garch_vol_{horizon}d")
    factor = _infer_scale(returns, scale)
    scaled = returns * factor

    last_params = None
    last_fit_pos = None
    values = scaled.to_numpy()
    for i in range(len(scaled)):
        history = pd.Series(values[: i + 1]).dropna()
        if len(history) < min_obs or not np.isfinite(values[i]):
            continue
        need_refit = last_params is None or last_fit_pos is None or (i - last_fit_pos) >= refit_every
        result = None
        if need_refit:
            try:
                fitted = _fit_garch(history, dist, start_params=last_params)
                if int(getattr(fitted, "convergence_flag", 1)) == 0:
                    result = fitted
                    last_params = fitted.params
                    last_fit_pos = i
            except Exception:
                result = None
        if result is None and last_params is not None:
            try:
                result = _apply_fixed(history, last_params, dist)
            except Exception:
                result = None
        if result is not None:
            vol = _horizon_volatility(result, horizon)
            if np.isfinite(vol):
                output.iloc[i] = vol / factor
                continue
        # Causal fallback: expanding standard deviation of observed returns.
        output.iloc[i] = float(history.std(ddof=0) / factor)
    return output


def garch_feature_frame(
    returns: pd.Series,
    *,
    min_obs: int = DEFAULT_MIN_OBS,
    refit_every: int = DEFAULT_REFIT_EVERY,
    dist: str = DEFAULT_DIST,
    scale: float | None = None,
) -> pd.DataFrame:
    """Return 1-day and 20-day causal GARCH volatility columns."""
    vol_1d = compute_garch_volatility(
        returns, horizon=1, min_obs=min_obs, refit_every=refit_every, dist=dist, scale=scale
    )
    vol_20d = compute_garch_volatility(
        returns, horizon=20, min_obs=min_obs, refit_every=refit_every, dist=dist, scale=scale
    )
    return pd.DataFrame({"garch_vol_1d": vol_1d, "garch_vol_20d": vol_20d})
