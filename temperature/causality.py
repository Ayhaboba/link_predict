"""Tail-truncation and single-day perturbation checks for RJTT features."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant.causality import assert_prefix_equal, truncate_tail
from temperature.features import ALL_FIELDS, build_features


FEATURE_CHECK_FIELDS = [field for field in ALL_FIELDS if field != "clim_tmax_h"]


def truncation_check(daily: pd.DataFrame, horizon: int, cutoff, **kwargs) -> dict:
    full = build_features(daily, horizon, **kwargs)
    cut = build_features(truncate_tail(daily, cutoff), horizon, **kwargs)
    exact = [field for field in FEATURE_CHECK_FIELDS if not field.startswith("hmm_")]
    hmm = [field for field in FEATURE_CHECK_FIELDS if field.startswith("hmm_")]
    assert_prefix_equal(full[exact], cut[exact], cutoff)
    left = full.loc[full.index <= cutoff, hmm]
    right = cut.loc[cut.index <= cutoff, hmm]
    max_abs = float((left - right).abs().max().max()) if len(hmm) else 0.0
    if max_abs > 1e-8:
        raise AssertionError(f"HMM prefix changed after tail truncation by {max_abs}")
    return {
        "horizon": horizon,
        "cutoff": str(pd.Timestamp(cutoff).date()),
        "matched": True,
        "hmm_max_abs_diff": max_abs,
    }


def perturbation_check(daily: pd.DataFrame, horizon: int, origin, **kwargs) -> dict:
    origin = pd.Timestamp(origin)
    future = origin + pd.Timedelta(days=1)
    altered = daily.copy()
    if future in altered.index:
        altered.loc[future, "tmax"] = altered.loc[future, "tmax"] + 5.0
        if "tmin" in altered:
            altered.loc[future, "tmin"] = altered.loc[future, "tmin"] + 5.0
    original = build_features(daily, horizon, **kwargs)
    changed = build_features(altered, horizon, **kwargs)
    left = original.loc[origin, FEATURE_CHECK_FIELDS]
    right = changed.loc[origin, FEATURE_CHECK_FIELDS]
    pd.testing.assert_series_equal(left, right, check_names=False)
    return {"horizon": horizon, "origin": str(origin.date()), "matched": True}
