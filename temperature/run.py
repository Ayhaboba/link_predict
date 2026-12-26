"""Run the RJTT tmax walk-forward evaluation and write compact summaries."""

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

from temperature.causality import perturbation_check, truncation_check
from temperature.data import DAILY_PATH, build_daily_dataset, load_daily
from temperature.features import ABLATIONS, ALL_FIELDS, BASE_FIELDS, build_features
from temperature.metrics import diebold_mariano, score_predictions
from temperature.models import (
    ABLATION_MODELS,
    BOOST_MODELS,
    LINEAR_MODELS,
    baseline_predictions,
    walk_forward_model,
    walk_forward_xlstm,
)

RESULTS = HERE / "results"


def test_origins(frame: pd.DataFrame, start: str) -> pd.DatetimeIndex:
    ready = frame.dropna(subset=["tmax", "actual_tmax", "clim_tmax_h"])
    origins = ready.index[ready.index >= pd.Timestamp(start)]
    return origins


def collect_row(horizon, model, variant, target_space, actual, predicted, persistence, ridge_base):
    metrics = score_predictions(actual, predicted)
    persist = diebold_mariano(actual, predicted, persistence, lag=horizon)
    ridge = diebold_mariano(actual, predicted, ridge_base, lag=horizon)
    return {
        "horizon": horizon, "model": model, "variant": variant, "target_space": target_space,
        **metrics,
        "dm_persistence": persist["dm_stat"], "p_persistence": persist["p_value"],
        "dm_ridge_base": ridge["dm_stat"], "p_ridge_base": ridge["p_value"],
    }


def evaluate_horizon(daily: pd.DataFrame, horizon: int, test_start: str, garch_refit_every: int) -> tuple[pd.DataFrame, dict]:
    frame = build_features(daily, horizon, garch_refit_every=garch_refit_every)
    origins = test_origins(frame, test_start)
    actual = frame.loc[origins, "actual_tmax"]
    baselines = baseline_predictions(frame)
    ridge_base = walk_forward_model(
        frame, origins, model_name="RidgeCV", fields=BASE_FIELDS, target_space="anomaly"
    )
    rows = []
    prediction_store = {}
    for name, series in baselines.items():
        pred = series.loc[origins]
        prediction_store[(name, "base", "baseline")] = pred
        rows.append(collect_row(
            horizon, name, "base", "baseline", actual, pred,
            baselines["persistence"].loc[origins], ridge_base,
        ))
    for target_space in ("tmax", "anomaly"):
        for model_name in (*LINEAR_MODELS, *BOOST_MODELS):
            pred = walk_forward_model(
                frame, origins, model_name=model_name, fields=ALL_FIELDS, target_space=target_space
            )
            prediction_store[(model_name, "all", target_space)] = pred
            rows.append(collect_row(
                horizon, model_name, "all", target_space, actual, pred,
                baselines["persistence"].loc[origins], ridge_base,
            ))
        try:
            pred = walk_forward_xlstm(frame, origins, ALL_FIELDS, target_space)
            model_name = "xLSTM"
            prediction_store[(model_name, "all", target_space)] = pred
            rows.append(collect_row(
                horizon, model_name, "all", target_space, actual, pred,
                baselines["persistence"].loc[origins], ridge_base,
            ))
        except Exception as error:
            rows.append({
                "horizon": horizon, "model": "xLSTM", "variant": "all", "target_space": target_space,
                "n": 0, "error": str(error),
            })
    for model_name in ABLATION_MODELS:
        for variant, fields in ABLATIONS.items():
            pred = walk_forward_model(
                frame, origins, model_name=model_name, fields=fields, target_space="anomaly"
            )
            rows.append(collect_row(
                horizon, model_name, variant, "anomaly", actual, pred,
                baselines["persistence"].loc[origins], ridge_base,
            ))
    cutoff = daily.index[-40]
    origin = origins[len(origins) // 2]
    checks = {
        "truncation": truncation_check(daily, horizon, cutoff, garch_refit_every=garch_refit_every),
        "perturbation": perturbation_check(daily, horizon, origin, garch_refit_every=garch_refit_every),
        "hmm_backend": frame.attrs.get("hmm_backend"),
        "garch_refit_every": garch_refit_every,
        "test_start": str(origins.min().date()),
        "test_end": str(origins.max().date()),
        "n_origins": int(len(origins)),
    }
    return pd.DataFrame(rows), checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=2016)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--test-start", default="2022-01-01")
    parser.add_argument("--garch-refit-every", type=int, default=5)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.refresh or not DAILY_PATH.exists():
        daily, coverage = build_daily_dataset(args.start_year, args.end_year)
        daily = daily.loc[daily["n_obs"].ge(24)]
    else:
        daily = load_daily()
        daily = daily.loc[daily["n_obs"].ge(24)]
        coverage = {
            "daily_rows": int(len(daily)),
            "daily_start": str(daily.index.min().date()),
            "daily_end": str(daily.index.max().date()),
            "daily_tmax_coverage": float(daily["tmax"].notna().mean()),
            "tgroup_daily_coverage": float(daily["tgroup_tmax"].notna().mean()),
            "mslp_daily_coverage": float(daily["mslp"].notna().mean()) if "mslp" in daily else None,
            "pressure_daily_coverage": float(daily["pressure"].notna().mean()),
        }
    tables = []
    checks = {}
    for horizon in (1, 2):
        print(f"evaluating horizon {horizon}", flush=True)
        metrics, horizon_checks = evaluate_horizon(daily, horizon, args.test_start, args.garch_refit_every)
        tables.append(metrics)
        checks[f"h{horizon}"] = horizon_checks
        print(metrics.loc[metrics.variant.eq("all") | metrics.model.isin(["persistence", "climatology", "anomaly_persistence", "kalman"])].to_string(index=False), flush=True)
    summary = pd.concat(tables, ignore_index=True)
    summary.to_csv(RESULTS / "rjtt-metrics.csv", index=False, float_format="%.10g")
    payload = {
        "station": "RJTT",
        "coverage": coverage,
        "test_start": args.test_start,
        "garch_refit_every": args.garch_refit_every,
        "checks": checks,
    }
    (RESULTS / "rjtt-run.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
