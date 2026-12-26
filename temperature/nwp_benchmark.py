"""Matched walk-forward comparison of raw NWP, station RidgeCV and MOS."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from temperature.data import load_daily
from temperature.features import BASE_FIELDS, KALMAN_FIELDS, GARCH_FIELDS, REGIME_FIELDS, WEATHER_FIELDS, build_features
from temperature.metrics import diebold_mariano, score_predictions
from temperature.models import walk_forward_model
from temperature.nwp_data import (
    DAILY_PATH,
    build_nwp_daily,
    causal_bias,
    ensemble_features,
    load_nwp_daily,
)

RESULTS = HERE / "results"
STATION_FIELDS = BASE_FIELDS + WEATHER_FIELDS
QUANT_FIELDS = KALMAN_FIELDS + GARCH_FIELDS + REGIME_FIELDS
MOS_MODELS = ("RidgeCV", "Lasso", "ElasticNet", "XGBoost", "CatBoost")
WINDOW_A_MODELS = ("jma_msm", "jma_gsm", "gfs_seamless")
WINDOW_B_MODELS = ("jma_msm", "jma_gsm", "gfs_seamless", "ecmwf_ifs025")


def nwp_feature_names(models: tuple[str, ...], horizon: int, *, bias: bool) -> list[str]:
    names = [f"{model}_tmax_h{horizon}" for model in models]
    names += [
        f"nwp_mean_tmax_h{horizon}",
        f"nwp_std_tmax_h{horizon}",
        f"nwp_min_tmax_h{horizon}",
        f"nwp_max_tmax_h{horizon}",
        f"nwp_spread_tmax_h{horizon}",
    ]
    if bias:
        names += ["nwp_bias_7d", "nwp_bias_14d"]
    return names


def attach_nwp(station: pd.DataFrame, nwp: pd.DataFrame, models: tuple[str, ...], horizon: int) -> pd.DataFrame:
    ensemble = ensemble_features(nwp, models, horizon)
    target_dates = station.index + pd.Timedelta(days=horizon)
    aligned = ensemble.reindex(target_dates)
    aligned.index = station.index
    frame = station.join(aligned)
    bias = causal_bias(ensemble[f"nwp_mean_tmax_h{horizon}"], station["tmax"], horizon)
    frame = frame.join(bias)
    frame["nwp_mean_forecast"] = frame[f"nwp_mean_tmax_h{horizon}"]
    return frame


def matched_origins(frame: pd.DataFrame, models: tuple[str, ...], horizon: int, start: str, end: str) -> pd.DatetimeIndex:
    needed = (
        [f"{model}_tmax_h{horizon}" for model in models]
        + ["actual_tmax", "tmax", "nwp_mean_forecast", "nwp_bias_7d", "nwp_bias_14d"]
        + list(STATION_FIELDS)
        + list(QUANT_FIELDS)
        + nwp_feature_names(models, horizon, bias=True)
    )
    ready = frame.dropna(subset=list(dict.fromkeys(needed)))
    mask = (ready.index >= pd.Timestamp(start)) & (ready.index <= pd.Timestamp(end))
    return ready.index[mask]


def score_row(window, horizon, model, variant, actual, predicted, ridge, best_nwp):
    metrics = score_predictions(actual, predicted)
    dm_ridge = diebold_mariano(actual, predicted, ridge, lag=horizon)
    dm_nwp = diebold_mariano(actual, predicted, best_nwp, lag=horizon)
    return {
        "window": window, "horizon": horizon, "model": model, "variant": variant,
        **metrics,
        "dm_ridge": dm_ridge["dm_stat"], "p_ridge": dm_ridge["p_value"],
        "dm_best_nwp": dm_nwp["dm_stat"], "p_best_nwp": dm_nwp["p_value"],
    }


def evaluate_window(station_daily, nwp, *, window, models, horizon, start, end) -> tuple[pd.DataFrame, dict]:
    station = build_features(station_daily, horizon, garch_refit_every=5)
    frame = attach_nwp(station, nwp, models, horizon)
    origins = matched_origins(frame, models, horizon, start, end)
    actual = frame.loc[origins, "actual_tmax"]
    ridge = walk_forward_model(
        frame, origins, model_name="RidgeCV", fields=STATION_FIELDS, target_space="anomaly"
    )
    raw = {model: frame.loc[origins, f"{model}_tmax_h{horizon}"] for model in models}
    raw["nwp_mean"] = frame.loc[origins, "nwp_mean_forecast"]
    persistence = frame.loc[origins, "tmax"]
    variants = {
        "nwp_only": nwp_feature_names(models, horizon, bias=False),
        "station+nwp": list(STATION_FIELDS) + nwp_feature_names(models, horizon, bias=False),
        "station+nwp+bias": list(STATION_FIELDS) + nwp_feature_names(models, horizon, bias=True),
        "station+nwp+quant": list(STATION_FIELDS) + list(QUANT_FIELDS) + nwp_feature_names(models, horizon, bias=False),
    }
    forecasts = {("persistence", "station"): persistence, ("RidgeCV", "station_base_weather_all"): ridge}
    for name, series in raw.items():
        forecasts[(name, "raw_nwp")] = series
    for model_name in MOS_MODELS:
        for variant, fields in variants.items():
            forecasts[(model_name, variant)] = walk_forward_model(
                frame, origins, model_name=model_name, fields=fields, target_space="tmax"
            )
    common = origins
    for series in forecasts.values():
        common = common.intersection(series.dropna().index)
    actual = actual.loc[common]
    ridge = ridge.loc[common]
    raw = {name: series.loc[common] for name, series in raw.items()}
    best_name = min(raw, key=lambda name: np.nanmean(np.abs(raw[name] - actual)))
    best = raw[best_name]
    rows = []
    for (model_name, variant), series in forecasts.items():
        rows.append(score_row(window, horizon, model_name, variant, actual, series.loc[common], ridge, best))
    origins = common
    meta = {
        "window": window,
        "horizon": horizon,
        "models": list(models),
        "start": str(origins.min().date()) if len(origins) else None,
        "end": str(origins.max().date()) if len(origins) else None,
        "n": int(len(origins)),
        "best_raw_nwp": best_name,
        "best_raw_nwp_mae": float(np.nanmean(np.abs(best - actual))) if len(origins) else None,
    }
    return pd.DataFrame(rows), meta


def causality_checks(station_daily, nwp, horizon: int) -> dict:
    station = build_features(station_daily, horizon, garch_refit_every=5)
    frame = attach_nwp(station, nwp, WINDOW_A_MODELS, horizon)
    cutoff = station_daily.index[-40]
    full_bias = frame["nwp_bias_7d"]
    truncated_daily = station_daily.loc[station_daily.index <= cutoff]
    truncated_nwp = nwp.loc[nwp.index <= cutoff + pd.Timedelta(days=horizon)]
    cut_station = build_features(truncated_daily, horizon, garch_refit_every=5)
    cut = attach_nwp(cut_station, truncated_nwp, WINDOW_A_MODELS, horizon)
    left = full_bias.loc[full_bias.index <= cutoff]
    right = cut["nwp_bias_7d"].reindex(left.index)
    bias_match = bool(np.allclose(left.to_numpy(), right.to_numpy(), equal_nan=True))
    origin = station_daily.index[-80]
    altered = station_daily.copy()
    future = origin + pd.Timedelta(days=1)
    altered.loc[future, "tmax"] = altered.loc[future, "tmax"] + 5
    changed_station = build_features(altered, horizon, garch_refit_every=5)
    changed = attach_nwp(changed_station, nwp, WINDOW_A_MODELS, horizon)
    perturb_match = bool(np.isclose(frame.loc[origin, "nwp_bias_7d"], changed.loc[origin, "nwp_bias_7d"], equal_nan=True))
    return {
        "horizon": horizon,
        "cutoff": str(cutoff.date()),
        "bias_truncation_matched": bias_match,
        "bias_perturbation_matched": perturb_match,
        "origin": str(origin.date()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-nwp", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    station = load_daily()
    station = station.loc[station["n_obs"].ge(24)]
    if args.refresh_nwp or not DAILY_PATH.exists():
        nwp, coverage = build_nwp_daily()
    else:
        nwp = load_nwp_daily()
        from temperature.nwp_data import coverage_table
        coverage = coverage_table(nwp)
    tables = []
    windows = []
    checks = []
    for horizon in (1, 2):
        end_a = "2026-12-24" if horizon == 1 else "2026-12-23"
        metrics_a, meta_a = evaluate_window(
            station, nwp, window="A", models=WINDOW_A_MODELS, horizon=horizon,
            start="2022-01-01", end=end_a,
        )
        metrics_b, meta_b = evaluate_window(
            station, nwp, window="B", models=WINDOW_B_MODELS, horizon=horizon,
            start="2024-02-01", end=end_a,
        )
        tables.extend([metrics_a, metrics_b])
        windows.extend([meta_a, meta_b])
        checks.append(causality_checks(station, nwp, horizon))
        print(meta_a, flush=True)
        print(meta_b, flush=True)
    summary = pd.concat(tables, ignore_index=True)
    summary.to_csv(RESULTS / "rjtt-nwp-metrics.csv", index=False, float_format="%.10g")
    payload = {"coverage": coverage, "windows": windows, "causality": checks, "min_hours": 20}
    (RESULTS / "rjtt-nwp-run.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
