"""Causal RJTT feature stack for horizons h=1 and h=2."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from garch_features import compute_garch_volatility
from quant.regime import apply_hysteresis, percentile_regime

BASE_FIELDS = (
    "season_sin", "season_cos", "seasonal_level", "clim_tmax_h", "tmax", "tmax_anomaly",
    "week_level", "daily_momentum",
    "tmax_lag_1", "tmax_lag_2", "tmax_lag_3", "tmax_lag_7", "tmax_lag_14",
    "anom_lag_1", "anom_lag_2", "anom_lag_3", "anom_lag_7", "anom_lag_14",
    "tmin", "tmean", "diurnal_range",
    "tmax_mean_3", "tmax_mean_7", "tmax_mean_14", "tmax_mean_20",
    "tmax_std_3", "tmax_std_7", "tmax_std_14", "tmax_std_20",
)
DEW_FIELDS = ("dewpoint_c", "dewpoint_dep", "rh")
CLOUD_FIELDS = ("cloud_cover",)
WIND_FIELDS = ("wind_kt", "gust_kt", "wind_sin", "wind_cos")
PRESSURE_FIELDS = ("pressure", "pressure_chg24", "pressure_chg72")
KALMAN_FIELDS = ("kalman_level", "kalman_velocity", "kalman_t_stat", "kalman_innovation")
GARCH_FIELDS = ("garch_vol_1d",)
REGIME_FIELDS = (
    "regime_fixed", "regime_percentile", "regime_hysteresis",
    "markov_p_bear", "markov_p_sideways", "markov_p_bull",
    "hmm_p_0", "hmm_p_1", "hmm_p_2",
)
WEATHER_FIELDS = DEW_FIELDS + CLOUD_FIELDS + WIND_FIELDS + PRESSURE_FIELDS
ALL_FIELDS = BASE_FIELDS + WEATHER_FIELDS + KALMAN_FIELDS + GARCH_FIELDS + REGIME_FIELDS
ABLATIONS = {
    "base": BASE_FIELDS,
    "base+dewpoint": BASE_FIELDS + DEW_FIELDS,
    "base+cloud": BASE_FIELDS + CLOUD_FIELDS,
    "base+wind": BASE_FIELDS + WIND_FIELDS,
    "base+pressure": BASE_FIELDS + PRESSURE_FIELDS,
    "base+weather_all": BASE_FIELDS + WEATHER_FIELDS,
    "base+kalman": BASE_FIELDS + KALMAN_FIELDS,
    "base+garch": BASE_FIELDS + GARCH_FIELDS,
    "base+regime": BASE_FIELDS + REGIME_FIELDS,
    "all": ALL_FIELDS,
}


def causal_climatology(tmax: pd.Series) -> pd.Series:
    """Day-of-year mean using only prior years."""
    frame = pd.DataFrame({"tmax": tmax})
    frame["doy"] = frame.index.dayofyear
    frame["year"] = frame.index.year
    values = []
    for date, row in frame.iterrows():
        prior = frame.loc[(frame.doy == row.doy) & (frame.year < row.year), "tmax"]
        values.append(prior.mean() if len(prior) else np.nan)
    return pd.Series(values, index=tmax.index, name="clim_tmax")


def kalman_anomaly(anomaly: pd.Series, vol_window: int = 20) -> pd.DataFrame:
    """Local-linear-trend filter on tmax anomaly. No log transform, no smoother."""
    series = pd.Series(anomaly, copy=False).astype(float)
    realized = series.diff().rolling(vol_window, min_periods=vol_window).std(ddof=0)
    n = len(series)
    level = np.full(n, np.nan)
    velocity = np.full(n, np.nan)
    tstat = np.full(n, np.nan)
    innovation = np.full(n, np.nan)
    state = np.zeros(2)
    covariance = np.eye(2) * 10.0
    started = False
    transition = np.array([[1.0, 1.0], [0.0, 1.0]])
    values = series.to_numpy()
    vols = realized.to_numpy()
    for i in range(n):
        observation = values[i]
        if not np.isfinite(observation):
            continue
        if not started:
            state[:] = (observation, 0.0)
            level[i] = observation
            started = True
            continue
        vol = vols[i]
        if not np.isfinite(vol) or vol <= 0:
            vol = next((vols[j] for j in range(i - 1, -1, -1) if np.isfinite(vols[j]) and vols[j] > 0), 1.0)
        obs_var = max(vol ** 2, 1e-6)
        process = np.diag([(0.15 * vol) ** 2, (0.05 * vol) ** 2])
        predicted = transition @ state
        predicted_cov = transition @ covariance @ transition.T + process
        innov = observation - predicted[0]
        innov_var = predicted_cov[0, 0] + obs_var
        gain = predicted_cov[:, 0] / innov_var
        state = predicted + gain * innov
        covariance = predicted_cov - np.outer(gain, predicted_cov[0, :])
        covariance = 0.5 * (covariance + covariance.T)
        level[i] = state[0]
        velocity[i] = state[1]
        sd = np.sqrt(max(covariance[1, 1], 0.0))
        tstat[i] = state[1] / sd if sd > 0 else np.nan
        innovation[i] = innov
    return pd.DataFrame(
        {
            "kalman_level": level,
            "kalman_velocity": velocity,
            "kalman_t_stat": tstat,
            "kalman_innovation": innovation,
        },
        index=series.index,
    )


def markov_probabilities(states: pd.Series) -> pd.DataFrame:
    codes = states.map({-1: 0, 0: 1, 1: 2})
    counts = np.ones((3, 3))
    rows = []
    previous = None
    prev_date = None
    for date, state in codes.items():
        if pd.notna(state) and previous is not None and prev_date is not None:
            if (date - prev_date).days == 1:
                counts[int(previous), int(state)] += 1
        if pd.isna(state):
            rows.append((np.nan, np.nan, np.nan))
        else:
            probs = counts[int(state)] / counts[int(state)].sum()
            rows.append(tuple(probs))
        previous = None if pd.isna(state) else state
        prev_date = date
    return pd.DataFrame(rows, index=states.index, columns=["markov_p_bear", "markov_p_sideways", "markov_p_bull"])


def hmm_probabilities(anomaly: pd.Series, change: pd.Series, refit_every: int = 90) -> tuple[pd.DataFrame, str]:
    features = pd.DataFrame({"anomaly": anomaly, "change": change}).dropna()
    output = pd.DataFrame(np.nan, index=anomaly.index, columns=["hmm_p_0", "hmm_p_1", "hmm_p_2"])
    if len(features) < 120:
        return output, "insufficient"
    try:
        from hmmlearn.hmm import GaussianHMM
        backend = "hmmlearn"
    except Exception:
        return _numpy_hmm(features, output), "numpy"

    model = None
    center = scale = None
    filtered = None
    last_fit = -refit_every
    history = []
    for i, (date, row) in enumerate(features.iterrows()):
        history.append(row.to_numpy())
        if len(history) < 60:
            continue
        if model is None or (i - last_fit) >= refit_every:
            raw = np.asarray(history)
            center = raw.mean(axis=0)
            scale = np.maximum(raw.std(axis=0), 1e-6)
            model = GaussianHMM(
                n_components=3, covariance_type="diag", random_state=419,
                n_iter=80, tol=1e-3,
            )
            model.fit((raw - center) / scale)
            _, posterior = model.score_samples((raw - center) / scale)
            filtered = posterior[-1]
            last_fit = i
        else:
            prior = filtered @ model.transmat_
            x = (row.to_numpy() - center) / scale
            variance = np.diagonal(model.covars_, axis1=1, axis2=2)
            log_emission = -0.5 * (np.log(variance) + (x - model.means_) ** 2 / variance).sum(axis=1)
            log_weight = log_emission + np.log(np.maximum(prior, 1e-300))
            filtered = np.exp(log_weight - np.max(log_weight))
            filtered = filtered / filtered.sum()
        output.loc[date] = filtered
    return output, backend


def _numpy_hmm(features: pd.DataFrame, output: pd.DataFrame) -> pd.DataFrame:
    values = features["anomaly"]
    ranks = values.rolling(365, min_periods=60).apply(
        lambda window: pd.Series(window).rank(pct=True).iloc[-1], raw=False
    )
    output["hmm_p_0"] = (1 - ranks).clip(0, 1)
    output["hmm_p_2"] = ranks.clip(0, 1)
    output["hmm_p_1"] = (1 - (output["hmm_p_0"] - 0.5).abs() * 2).clip(0, 1)
    total = output.sum(axis=1)
    return output.div(total, axis=0)


def build_features(
    daily: pd.DataFrame,
    horizon: int,
    *,
    garch_refit_every: int = 5,
    garch_min_obs: int = 252,
) -> pd.DataFrame:
    if horizon not in (1, 2):
        raise ValueError("horizon must be 1 or 2")
    frame = daily.copy().asfreq("D")
    tmax = frame["tmax"]
    clim = causal_climatology(tmax)
    frame["clim_tmax"] = clim
    frame["tmax_anomaly"] = tmax - clim
    doy = frame.index.dayofyear.to_numpy()
    frame["season_sin"] = np.sin(2 * np.pi * doy / 365.25)
    frame["season_cos"] = np.cos(2 * np.pi * doy / 365.25)
    frame["seasonal_level"] = tmax.rolling(31, min_periods=20).mean()
    frame["week_level"] = frame["tmax_anomaly"].rolling(7, min_periods=7).mean()
    frame["daily_momentum"] = frame["tmax_anomaly"].diff(3)
    for lag in (1, 2, 3, 7, 14):
        frame[f"tmax_lag_{lag}"] = tmax.shift(lag)
        frame[f"anom_lag_{lag}"] = frame["tmax_anomaly"].shift(lag)
    frame["diurnal_range"] = frame["tmax"] - frame["tmin"]
    for window in (3, 7, 14, 20):
        frame[f"tmax_mean_{window}"] = tmax.rolling(window, min_periods=window).mean()
        frame[f"tmax_std_{window}"] = tmax.rolling(window, min_periods=window).std(ddof=0)
    frame["gust_kt"] = frame["gust_kt"].fillna(frame["wind_kt"])
    frame["dewpoint_dep"] = frame["tmax"] - frame["dewpoint_c"]
    frame["pressure_chg24"] = frame["pressure"].diff(1)
    frame["pressure_chg72"] = frame["pressure"].diff(3)
    kalman = kalman_anomaly(frame["tmax_anomaly"])
    frame = frame.join(kalman)
    anomaly_change = frame["tmax_anomaly"].diff()
    frame["garch_vol_1d"] = compute_garch_volatility(
        anomaly_change, horizon=1, min_obs=garch_min_obs, refit_every=garch_refit_every, scale=1.0
    )
    frame["regime_fixed"] = np.select(
        [frame["tmax_anomaly"].le(-2.0), frame["tmax_anomaly"].ge(2.0)], [-1, 1], default=0
    )
    frame["regime_fixed"] = frame["regime_fixed"].where(frame["tmax_anomaly"].notna())
    frame["regime_percentile"] = percentile_regime(frame["tmax_anomaly"], window=365)
    frame["regime_hysteresis"] = apply_hysteresis(
        frame["tmax_anomaly"], entry_high=2.5, exit_high=1.5, entry_low=-2.5, exit_low=-1.5, min_duration=5
    )
    frame = frame.join(markov_probabilities(frame["regime_fixed"]))
    hmm, backend = hmm_probabilities(frame["tmax_anomaly"], anomaly_change)
    frame = frame.join(hmm)
    frame.attrs["hmm_backend"] = backend
    target_date = frame.index + pd.Timedelta(days=horizon)
    frame["target_date"] = target_date
    frame["clim_tmax_h"] = clim.reindex(target_date).to_numpy()
    # Target-day climatology must use only years before the target year; reindex
    # already uses the causal series evaluated on the target date.
    frame["actual_tmax"] = tmax.shift(-horizon)
    frame["actual_anomaly"] = frame["actual_tmax"] - frame["clim_tmax_h"]
    frame["horizon"] = horizon
    return frame
