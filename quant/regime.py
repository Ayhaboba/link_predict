"""Causal regime indicators, rolling percentiles and hysteresis."""

from __future__ import annotations

import numpy as np
import pandas as pd

KER_WINDOW = 20
VARIANCE_RATIO_HORIZON = 5
VARIANCE_RATIO_WINDOW = 120
ADX_PERIOD = 14
ATR_PERIOD = 14
PERCENTILE_WINDOW = 365
DEFAULT_MIN_DURATION = 5


def _as_series(values, name: str) -> pd.Series:
    series = pd.Series(values, copy=False)
    if series.name is None:
        series = series.rename(name)
    return series


def wilder_smooth(values: pd.Series, period: int) -> pd.Series:
    """Wilder average seeded with the first complete window mean."""
    inputs = values.dropna()
    if len(inputs) < period:
        return pd.Series(np.nan, index=values.index)
    seeded = inputs.iloc[period - 1:].copy()
    seeded.iloc[0] = inputs.iloc[:period].mean()
    return seeded.ewm(alpha=1 / period, adjust=False).mean().reindex(values.index)


def kaufman_efficiency_ratio(closes: pd.Series, window: int = KER_WINDOW) -> pd.Series:
    """Kaufman Efficiency Ratio using only closes available at each date."""
    closes = _as_series(closes, "close").astype(float)
    change = closes.diff().abs()
    path = change.rolling(window, min_periods=window).sum()
    displacement = (closes - closes.shift(window)).abs()
    ratio = displacement / path.replace(0, np.nan)
    return ratio.where(path.notna()).rename("kaufman_er_20")


def lo_mackinlay_variance_ratio(
    closes: pd.Series,
    horizon: int = VARIANCE_RATIO_HORIZON,
    window: int = VARIANCE_RATIO_WINDOW,
) -> pd.Series:
    """Lo–MacKinlay overlapping variance ratio Var(q) / (q Var(1)).

    Variances are sample variances of overlapping log returns inside a trailing
    ``window`` that ends on the current bar.
    """
    log_price = np.log(_as_series(closes, "close").astype(float))
    one = log_price.diff()
    multi = log_price.diff(horizon)
    var_1 = one.rolling(window, min_periods=window).var(ddof=1)
    var_q = multi.rolling(window, min_periods=window).var(ddof=1)
    ratio = var_q / (horizon * var_1.replace(0, np.nan))
    return ratio.rename("variance_ratio_5_120")


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    previous = close.shift()
    ranges = pd.concat(
        [high - low, (high - previous).abs(), (low - previous).abs()],
        axis=1,
    )
    return ranges.max(axis=1)


def atr_percent(
    close: pd.Series,
    high: pd.Series | None = None,
    low: pd.Series | None = None,
    period: int = ATR_PERIOD,
) -> pd.Series:
    """Average true range as a percent of the current close."""
    close = _as_series(close, "close").astype(float)
    high = close if high is None else _as_series(high, "high").astype(float)
    low = close if low is None else _as_series(low, "low").astype(float)
    atr = wilder_smooth(true_range(high, low, close), period)
    return (100 * atr / close).rename("atr_pct")


def adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = ADX_PERIOD,
) -> pd.Series:
    """Wilder ADX. Uses only bars up to and including the current date."""
    high = _as_series(high, "high").astype(float)
    low = _as_series(low, "low").astype(float)
    close = _as_series(close, "close").astype(float)
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = true_range(high, low, close)
    atr = wilder_smooth(tr, period)
    plus_di = 100 * wilder_smooth(plus_dm, period) / atr.replace(0, np.nan)
    minus_di = 100 * wilder_smooth(minus_dm, period) / atr.replace(0, np.nan)
    denom = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / denom
    return wilder_smooth(dx, period).rename("adx_14")


def causal_rolling_percentile(
    values: pd.Series,
    window: int = PERCENTILE_WINDOW,
    quantile: float = 0.5,
) -> pd.Series:
    """Trailing quantile that includes the current observation and no future bars."""
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be in [0, 1]")
    series = _as_series(values, "value").astype(float)
    return series.rolling(window, min_periods=window).quantile(quantile).rename(
        f"rolling_q{quantile:g}_{window}"
    )


def causal_rolling_percentile_rank(values: pd.Series, window: int = PERCENTILE_WINDOW) -> pd.Series:
    """Share of the trailing window that is less than or equal to the current value."""
    series = _as_series(values, "value").astype(float)

    def rank(window_values: np.ndarray) -> float:
        current = window_values[-1]
        if not np.isfinite(current):
            return np.nan
        finite = window_values[np.isfinite(window_values)]
        if finite.size == 0:
            return np.nan
        return float(np.mean(finite <= current))

    return series.rolling(window, min_periods=window).apply(rank, raw=True).rename("percentile_rank")


def percentile_regime(
    momentum: pd.Series,
    *,
    window: int = PERCENTILE_WINDOW,
    lower_q: float = 0.05,
    upper_q: float = 0.95,
) -> pd.Series:
    """Three-state regime from causal rolling percentile thresholds.

    The lower and upper cut-offs are trailing quantiles of the same momentum
    series, so the published ±5% rule can be swapped without look-ahead.
    """
    momentum = _as_series(momentum, "momentum").astype(float)
    lower = causal_rolling_percentile(momentum, window, lower_q)
    upper = causal_rolling_percentile(momentum, window, upper_q)
    regime = pd.Series(0, index=momentum.index, dtype="Int8", name="regime")
    ready = momentum.notna() & lower.notna() & upper.notna()
    regime = regime.where(ready)
    distinct = ready & lower.lt(upper)
    regime.loc[distinct & momentum.le(lower)] = -1
    regime.loc[distinct & momentum.ge(upper)] = 1
    return regime


def apply_hysteresis(
    values: pd.Series,
    *,
    entry_high: float | pd.Series,
    exit_high: float | pd.Series,
    entry_low: float | pd.Series,
    exit_low: float | pd.Series,
    min_duration: int = DEFAULT_MIN_DURATION,
) -> pd.Series:
    """Assign a three-state regime with hysteresis and a minimum confirmation length.

    Entry thresholds sit strictly outside the corresponding exit thresholds.
    A candidate state is accepted only after it has been proposed for
    ``min_duration`` consecutive bars. The scan is strictly left-to-right.
    """
    if min_duration < 1:
        raise ValueError("min_duration must be at least 1")
    series = _as_series(values, "value").astype(float)
    entry_high = _broadcast(entry_high, series.index)
    exit_high = _broadcast(exit_high, series.index)
    entry_low = _broadcast(entry_low, series.index)
    exit_low = _broadcast(exit_low, series.index)
    if (entry_high <= exit_high).fillna(False).any() or (entry_low >= exit_low).fillna(False).any():
        raise ValueError("Hysteresis requires entry thresholds outside exit thresholds")

    state = 0
    pending = 0
    pending_count = 0
    output = np.full(len(series), np.nan)
    for i, value in enumerate(series.to_numpy()):
        if not np.isfinite(value) or not np.isfinite(
            [entry_high.iloc[i], exit_high.iloc[i], entry_low.iloc[i], exit_low.iloc[i]]
        ).all():
            output[i] = np.nan
            continue
        proposed = _propose_state(
            state, value, entry_high.iloc[i], exit_high.iloc[i], entry_low.iloc[i], exit_low.iloc[i]
        )
        if proposed == state:
            pending = state
            pending_count = 0
        elif proposed == pending:
            pending_count += 1
        else:
            pending = proposed
            pending_count = 1
        if pending != state and pending_count >= min_duration:
            state = pending
            pending_count = 0
        output[i] = state
    return pd.Series(output, index=series.index, name="regime_hysteresis")


def _broadcast(threshold: float | pd.Series, index: pd.Index) -> pd.Series:
    if np.isscalar(threshold):
        return pd.Series(float(threshold), index=index)
    return pd.Series(threshold, index=index).astype(float)


def _propose_state(state, value, entry_high, exit_high, entry_low, exit_low) -> int:
    if state == 1:
        if value <= entry_low:
            return -1
        if value < exit_high:
            return 0
        return 1
    if state == -1:
        if value >= entry_high:
            return 1
        if value > exit_low:
            return 0
        return -1
    if value >= entry_high:
        return 1
    if value <= entry_low:
        return -1
    return 0


def regime_feature_frame(
    closes: pd.Series,
    *,
    high: pd.Series | None = None,
    low: pd.Series | None = None,
    percentile_window: int = PERCENTILE_WINDOW,
) -> pd.DataFrame:
    """Collect the causal regime indicators used by the optional feature set."""
    closes = _as_series(closes, "close").astype(float)
    high = closes if high is None else high
    low = closes if low is None else low
    momentum = closes.pct_change(fill_method=None).mul(100).rolling(20, min_periods=20).sum()
    frame = pd.DataFrame({
        "kaufman_er_20": kaufman_efficiency_ratio(closes),
        "variance_ratio_5_120": lo_mackinlay_variance_ratio(closes),
        "adx_14": adx(high, low, closes),
        "atr_pct": atr_percent(closes, high, low),
        "momentum_pctile": causal_rolling_percentile_rank(momentum, percentile_window),
        "regime_percentile": percentile_regime(momentum, window=percentile_window),
    })
    return frame
