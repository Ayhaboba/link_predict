"""Target construction and discrete outcome labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

TAKE_REASONS = frozenset({"take", "take_gap"})
STOP_REASONS = frozenset({"stop", "stop_gap", "both_stop_first"})
TIME_REASONS = frozenset({"time"})
DEFAULT_VOL_K = 0.1


def binary_direction_target(
    actual_return_pct: pd.Series,
    volatility_20d: pd.Series | None = None,
    *,
    mode: str = "sign",
    k: float = DEFAULT_VOL_K,
) -> pd.Series:
    """Binary label for the 20-day LINK experiment.

    ``mode="sign"`` keeps the published target ``actual_return_pct > 0``.
    ``mode="vol_normalized"`` requires the realized move to exceed
    ``k * volatility_20d``, where volatility is the causal 20-day standard
    deviation already known on the forecast date.
    """
    returns = pd.Series(actual_return_pct, copy=False)
    if mode == "sign":
        labels = returns.gt(0)
    elif mode == "vol_normalized":
        if volatility_20d is None:
            raise ValueError("volatility_20d is required for the volatility-normalized target")
        vol = pd.Series(volatility_20d, index=returns.index)
        labels = returns.gt(k * vol)
    else:
        raise ValueError(f"Unknown target mode: {mode}")
    return labels.where(returns.notna()).rename("direction_target")


def precision_lift(y_true, y_pred) -> dict[str, float]:
    """Precision of predicted positives and lift over the base class rate."""
    truth = np.asarray(y_true, dtype=bool)
    pred = np.asarray(y_pred, dtype=bool)
    if truth.size == 0:
        return {"precision": np.nan, "base_rate": np.nan, "precision_lift": np.nan, "n_predicted": 0}
    base_rate = float(truth.mean())
    n_predicted = int(pred.sum())
    precision = float(truth[pred].mean()) if n_predicted else np.nan
    lift = precision / base_rate if n_predicted and base_rate > 0 else np.nan
    return {
        "precision": precision,
        "base_rate": base_rate,
        "precision_lift": lift,
        "n_predicted": n_predicted,
    }


def barrier_label_from_reason(reason: str) -> int:
    """Map a ``simulate_exit`` reason onto a triple-barrier class.

    ``+1`` take-profit, ``-1`` stop-loss, ``0`` time or expiry exit.
    """
    if reason in TAKE_REASONS:
        return 1
    if reason in STOP_REASONS:
        return -1
    if reason in TIME_REASONS:
        return 0
    raise ValueError(f"Unknown exit reason: {reason}")


def triple_barrier_labels(reasons: pd.Series) -> pd.Series:
    """Vectorized triple-barrier labels derived from existing exit reasons."""
    mapped = reasons.map(lambda value: barrier_label_from_reason(value) if pd.notna(value) else np.nan)
    return mapped.astype("Int8").rename("barrier_label")
