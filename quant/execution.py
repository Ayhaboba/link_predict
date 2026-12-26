"""Probability-threshold and crossing-only entry rules."""

from __future__ import annotations

import numpy as np
import pandas as pd


def threshold_crossings(signal: pd.Series, threshold: float, *, above: bool = True) -> pd.Series:
    """True only on the bar where the signal first crosses the threshold."""
    values = pd.Series(signal, copy=False).astype(float)
    previous = values.shift(1)
    if above:
        crossed = values.ge(threshold) & previous.lt(threshold)
    else:
        crossed = values.le(threshold) & previous.gt(threshold)
    return crossed.fillna(False).rename("crossed")


def entry_mask(
    signal: pd.Series,
    *,
    mode: str = "prediction_pct",
    threshold: float = 0.0,
    crossing_only: bool = False,
) -> pd.Series:
    """Boolean entries for the existing sign rule or a probability threshold.

    ``mode="prediction_pct"`` keeps ``prediction_pct > 0`` when
    ``threshold=0`` and ``crossing_only=False``. Crossing-only entries fire
    only when the signal moves from at-or-below the threshold to above it.
    """
    values = pd.Series(signal, copy=False).astype(float)
    if mode not in {"prediction_pct", "probability"}:
        raise ValueError(f"Unknown entry mode: {mode}")
    if crossing_only:
        return threshold_crossings(values, threshold, above=True)
    if mode == "prediction_pct" and threshold == 0.0:
        return values.gt(0).rename("enter")
    return values.ge(threshold).rename("enter")


def apply_entry_rules(
    forecasts: pd.DataFrame,
    *,
    signal_column: str = "prediction_pct",
    mode: str = "prediction_pct",
    threshold: float = 0.0,
    crossing_only: bool = False,
    group_columns: tuple[str, ...] = ("model", "strategy"),
) -> pd.DataFrame:
    """Mark which forecast rows are eligible to open a new position."""
    frame = forecasts.copy()
    pieces = []
    grouped = frame.groupby(list(group_columns), sort=False) if group_columns else [(None, frame)]
    for _, group in grouped:
        ordered = group.sort_values("decision" if "decision" in group.columns else group.columns[0])
        mask = entry_mask(
            ordered[signal_column], mode=mode, threshold=threshold, crossing_only=crossing_only
        )
        ordered = ordered.copy()
        ordered["enter"] = mask.to_numpy()
        pieces.append(ordered)
    return pd.concat(pieces).sort_index()
