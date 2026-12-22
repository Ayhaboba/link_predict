"""Run a paired expanding-window comparison on previously unseen quarters."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import traceback

# With one worker per model, nested BLAS threads only add contention.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

from forecast_models import MODEL_GRIDS, SEED, fit_predict
from market_data import (
    ARCHIVE_COMMIT, REGIME_THRESHOLD, REGIME_WINDOW, WINDOW,
    btc_regime, build_examples, load_archive, load_prices,
)

VARIANTS = {
    "pred_link_bps": slice(-1, None),
    "pred_link_btc_bps": slice(None),
    "pred_link_btc_regime_bps": slice(None),
}
BOOTSTRAP_REPEATS = 3000
BLOCK_DAYS = 7


def train_before(examples: pd.DataFrame, test_indices: np.ndarray) -> np.ndarray:
    first_forecast = examples["forecast_candle_date"].iloc[test_indices[0]]
    return np.flatnonzero(examples["target_candle_date"].le(first_forecast))


def validation_folds(initial_indices: np.ndarray) -> tuple[np.ndarray, ...]:
    # The last 270 eligible observations of the initial span form three folds.
    if len(initial_indices) < 400:
        raise ValueError("Insufficient initial history for chronological validation")
    return tuple(np.split(initial_indices[-270:], 3))


def select_config(name, examples, x, y, folds):
    trials = []
    for params in MODEL_GRIDS[name]:
        errors = []
        for validation in folds:
            train = train_before(examples, validation)
            prediction = fit_predict(name, params, x[train, :, -1:], y[train],
                                     x[validation, :, -1:])
            if not np.isfinite(prediction).all():
                raise ValueError(f"{name}: nonfinite validation forecast")
            errors.append(np.abs(y[validation] - prediction))
        trials.append({"params": params, "validation_mae_bps": float(np.concatenate(errors).mean())})
    return min(trials, key=lambda trial: trial["validation_mae_bps"])["params"], trials


def run_model(name, examples, x, y, regimes, validation, quarters):
    params, trials = select_config(name, examples, x, y, validation)
    print(f"{name} selected {params}", flush=True)
    records = []
    for quarter, indices in quarters.items():
        train = train_before(examples, indices)
        rows = examples.iloc[indices].copy()
        rows["quarter"] = str(quarter)
        rows["model"] = name
        rows["n_train"] = len(train)
        rows["last_train_target"] = examples["target_candle_date"].iloc[train[-1]]
        for column, channels in VARIANTS.items():
            state = (regimes[train], regimes[indices]) if column == "pred_link_btc_regime_bps" else None
            forecasts = fit_predict(name, params, x[train, :, channels], y[train],
                                    x[indices, :, channels], regimes=state)
            if not np.isfinite(forecasts).all():
                raise ValueError(f"{name}: nonfinite forecast for {quarter} and {column}")
            rows[column] = forecasts
        records.append(rows)
        if quarter.quarter == 4 or quarter == next(reversed(quarters)):
            print(f"{name} completed {quarter}", flush=True)
    return pd.concat(records, ignore_index=True), {"selected": params, "trials": trials}


def paired_interval(dates, errors_without, errors_with, seed):
    differences = np.asarray(errors_with) - np.asarray(errors_without)
    n = len(differences)
    block = min(BLOCK_DAYS, n)
    day_numbers = np.asarray(dates, dtype="datetime64[D]").astype("int64")
    starts = np.flatnonzero(day_numbers[block - 1:] - day_numbers[:n - block + 1] == block - 1)
    if n < 2 * BLOCK_DAYS or not len(starts):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = rng.choice(starts, size=(BOOTSTRAP_REPEATS, (n + block - 1) // block))
    samples = (draws[:, :, None] + np.arange(block)).reshape(BOOTSTRAP_REPEATS, -1)[:, :n]
    return np.quantile(differences[samples].mean(axis=1), [0.025, 0.975])


def summarize(predictions):
    output = []
    for (model, quarter), rows in predictions.groupby(["model", "quarter"], sort=False):
        rows = rows.sort_values("target_candle_date")
        actual = rows["actual_bps"].to_numpy()
        err_link = np.abs(rows["pred_link_bps"].to_numpy() - actual)
        err_both = np.abs(rows["pred_link_btc_bps"].to_numpy() - actual)
        err_regime = np.abs(rows["pred_link_btc_regime_bps"].to_numpy() - actual)
        dates = rows["target_candle_date"]
        low, high = paired_interval(dates, err_link, err_both, SEED)
        regime_low, regime_high = paired_interval(dates, err_both, err_regime, SEED)
        period = pd.Period(quarter, freq="Q")
        output.append(dict(
            model=model, quarter=quarter, n=len(rows), n_train=rows["n_train"].iloc[0],
            partial_quarter=len(rows) < (period.end_time.normalize() - period.start_time).days + 1,
            mae_zero_bps=np.abs(actual).mean(),
            mae_link_bps=err_link.mean(), mae_link_btc_bps=err_both.mean(),
            mae_link_btc_regime_bps=err_regime.mean(),
            rmse_link_bps=np.sqrt(np.mean(err_link**2)),
            rmse_link_btc_bps=np.sqrt(np.mean(err_both**2)),
            rmse_link_btc_regime_bps=np.sqrt(np.mean(err_regime**2)),
            delta_mae_bps=(err_both - err_link).mean(), delta_p025_bps=low, delta_p975_bps=high,
            regime_delta_mae_bps=(err_regime - err_both).mean(),
            regime_delta_p025_bps=regime_low, regime_delta_p975_bps=regime_high,
        ))
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prices = load_prices(args.cache)
    examples, x = build_examples(prices)
    btc_archive = load_archive(args.cache, "btc")
    btc_warmup = btc_archive.loc[btc_archive.index < prices.index[0]].tail(REGIME_WINDOW)
    btc_closes = pd.concat([btc_warmup, prices["btc"]])
    state = btc_regime(btc_closes).reindex(examples["forecast_candle_date"])
    valid = state.notna().to_numpy()
    regimes = state.dropna().to_numpy(dtype=np.int8)
    examples = examples.loc[valid].reset_index(drop=True).assign(btc_regime=regimes)
    x = x[valid]
    y = examples["actual_bps"].to_numpy()
    anniversary = prices.index[0] + pd.DateOffset(years=2)
    boundary = anniversary.to_period("Q")
    if boundary.start_time < anniversary:
        boundary += 1
    test_start = boundary.start_time
    initial = train_before(examples, np.flatnonzero(examples["target_candle_date"].ge(test_start)))
    folds = validation_folds(initial)
    dates = examples.loc[examples["target_candle_date"].ge(test_start), "target_candle_date"]
    quarters = {quarter: group.index.to_numpy() for quarter, group in dates.groupby(dates.dt.to_period("Q"))}
    print(f"Prices {prices.index[0]:%F} to {prices.index[-1]:%F}, tests {dates.iloc[0]:%F} "
          f"to {dates.iloc[-1]:%F}, {len(dates)} dates, {len(quarters)} quarters", flush=True)

    completed, errors = {}, {}
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {executor.submit(run_model, name, examples, x, y, regimes, folds, quarters): name
                   for name in MODEL_GRIDS}
        for future in as_completed(futures):
            name = futures[future]
            try:
                completed[name] = future.result()
            except Exception:
                errors[name] = traceback.format_exc()
                print(errors[name], flush=True)

    metadata = dict(
        archive_commit=ARCHIVE_COMMIT, source="Coin Metrics PriceUSD (daily UTC close)",
        prices_start=str(prices.index.min().date()), prices_end=str(prices.index.max().date()),
        prices_days=len(prices), price_snapshot_sha256=sha256(prices.to_csv().encode()).hexdigest(),
        forecast_start=str(dates.iloc[0].date()), forecast_end=str(dates.iloc[-1].date()),
        test_days=len(dates), test_quarters=len(quarters), history_days=WINDOW, seed=SEED,
        btc_regime={"window_days": REGIME_WINDOW, "threshold": REGIME_THRESHOLD,
                    "warmup_start": str(btc_warmup.index[0].date()) if len(btc_warmup) else None,
                    "codes": {"bear": -1, "sideways": 0, "bull": 1}},
        validation=[{"first": str(examples["target_candle_date"].iloc[fold[0]].date()),
                     "last": str(examples["target_candle_date"].iloc[fold[-1]].date()),
                     "n": len(fold)} for fold in folds],
        bootstrap={"block_days": BLOCK_DAYS, "repeats": BOOTSTRAP_REPEATS},
        models={name: completed[name][1] for name in MODEL_GRIDS if name in completed},
        failures=errors,
        versions={package: version(package) for package in
                  ("torch", "xgboost-cpu", "catboost", "xlstm", "scikit-learn", "numpy", "pandas")},
    )
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if not completed:
        raise SystemExit("All models failed. See run.json.")

    predictions = pd.concat([completed[name][0] for name in MODEL_GRIDS if name in completed])
    for name, rows in predictions.groupby("model"):
        if not np.array_equal(rows["target_candle_date"].to_numpy(), dates.to_numpy()):
            raise ValueError(f"{name}: forecast dates differ from common test dates")
    predictions.to_csv(args.output / "predictions.csv", index=False, float_format="%.15g")
    metrics = summarize(predictions)
    metrics.to_csv(args.output / "quarterly_metrics.csv", index=False, float_format="%.15g")
    quarter_dates = pd.DataFrame({"target_candle_date": dates,
                                  "quarter": dates.dt.to_period("Q").astype(str)})
    quarter_dates.to_csv(args.output / "test_dates.csv", index=False)

    from charts import render

    render(predictions, metrics, metadata, args.output)
    if errors:
        raise SystemExit("One or more models did not complete. See run.json.")


if __name__ == "__main__":
    main()
