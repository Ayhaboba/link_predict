"""Point, rounded and Diebold-Mariano metrics for RJTT tmax forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def score_predictions(actual, predicted) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mask = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[mask], predicted[mask]
    n = int(actual.size)
    if n == 0:
        return {key: np.nan for key in (
            "n", "mae", "rmse", "bias", "r2", "mae_0_1", "exact_0_1_pct",
            "within_0_5_pct", "within_1_0_pct", "within_2_0_pct",
        )}
    error = predicted - actual
    denom = np.sum((actual - actual.mean()) ** 2)
    rounded_actual = np.round(actual, 1)
    rounded_pred = np.round(predicted, 1)
    rounded_error = rounded_pred - rounded_actual
    abs_round = np.abs(rounded_error)
    return {
        "n": n,
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "bias": float(np.mean(error)),
        "r2": float(1 - np.sum(error ** 2) / denom) if denom else np.nan,
        "mae_0_1": float(np.mean(abs_round)),
        "exact_0_1_pct": float(np.mean(abs_round < 1e-6) * 100),
        "within_0_5_pct": float(np.mean(np.abs(error) <= 0.5) * 100),
        "within_1_0_pct": float(np.mean(np.abs(error) <= 1.0) * 100),
        "within_2_0_pct": float(np.mean(np.abs(error) <= 2.0) * 100),
    }


def diebold_mariano(actual, pred_a, pred_b, *, lag: int = 1) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    loss_a = np.abs(np.asarray(pred_a, dtype=float) - actual)
    loss_b = np.abs(np.asarray(pred_b, dtype=float) - actual)
    diff = loss_a - loss_b
    mask = np.isfinite(diff)
    diff = diff[mask]
    n = diff.size
    if n < 10:
        return {"dm_stat": np.nan, "p_value": np.nan, "n": n}
    mean = diff.mean()
    centered = diff - mean
    gamma0 = np.dot(centered, centered) / n
    variance = gamma0
    for k in range(1, min(lag, n - 1) + 1):
        weight = 1 - k / (lag + 1)
        gamma = np.dot(centered[k:], centered[:-k]) / n
        variance += 2 * weight * gamma
    if variance <= 0:
        return {"dm_stat": np.nan, "p_value": np.nan, "n": n}
    stat = mean / np.sqrt(variance / n)
    p_value = float(2 * (1 - stats.norm.cdf(abs(stat))))
    return {"dm_stat": float(stat), "p_value": p_value, "n": int(n)}


def summarize_frame(predictions: pd.DataFrame, reference: pd.Series, ridge_base: pd.Series) -> pd.DataFrame:
    rows = []
    for (horizon, model, variant, target_space), group in predictions.groupby(
        ["horizon", "model", "variant", "target_space"], sort=False
    ):
        metrics = score_predictions(group["actual_tmax"], group["predicted_tmax"])
        persist = diebold_mariano(group["actual_tmax"], group["predicted_tmax"], reference.loc[group.index], lag=int(horizon))
        ridge = diebold_mariano(group["actual_tmax"], group["predicted_tmax"], ridge_base.loc[group.index], lag=int(horizon))
        rows.append({
            "horizon": int(horizon), "model": model, "variant": variant, "target_space": target_space,
            **metrics,
            "dm_persistence": persist["dm_stat"], "p_persistence": persist["p_value"],
            "dm_ridge_base": ridge["dm_stat"], "p_ridge_base": ridge["p_value"],
        })
    return pd.DataFrame(rows)
