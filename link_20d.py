"""Walk-forward LINK-only 20-day forecasts and feature-group comparisons."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from forecast_models import SEED
from garch_features import garch_feature_frame
from market_data import append_current_link_closes, load_link_prices
from quant.labeling import DEFAULT_VOL_K, binary_direction_target, precision_lift
from quant.regime import percentile_regime, regime_feature_frame

HORIZON = 20
BASE = tuple(f"return_lag_{day}" for day in range(14))
GROUPS = {
    "regime": ("regime_20d",),
    "momentum": ("roc_5d", "roc_20d", "roc_60d"),
    "risk": ("volatility_20d", "volatility_ratio_5_20", "drawdown_60d"),
}
GARCH_FIELDS = ("garch_vol_1d", "garch_vol_20d")
VARIANTS = {
    "base": BASE,
    **{name: BASE + fields for name, fields in GROUPS.items()},
    "all": BASE + tuple(field for fields in GROUPS.values() for field in fields),
}


def variant_map(*, garch_features: bool = False):
    groups = dict(GROUPS)
    if garch_features:
        groups["garch"] = GARCH_FIELDS
    return {
        "base": BASE,
        **{name: BASE + fields for name, fields in groups.items()},
        "all": BASE + tuple(field for fields in groups.values() for field in fields),
    }
MODELS = ("XGBoost", "CatBoost")
BLOCK = 40
BOOTSTRAP_REPEATS = 3000


def build_dataset(
    prices,
    *,
    extra_features: bool = False,
    regime_mode: str = "fixed",
    percentile_window: int = 365,
    garch_features: bool = False,
    garch_min_obs: int = 252,
    garch_refit_every: int = 1,
):
    closes = prices.asfreq("D")
    returns = closes.pct_change(fill_method=None) * 100
    features = pd.DataFrame({field: returns.shift(day) for day, field in enumerate(BASE)})
    momentum = returns.rolling(HORIZON).sum()
    if regime_mode == "percentile":
        features["regime_20d"] = percentile_regime(momentum, window=percentile_window)
    elif regime_mode == "fixed":
        features["regime_20d"] = np.select([momentum.le(-5 + 1e-12), momentum.ge(5 - 1e-12)], [-1, 1])
        features["regime_20d"] = features["regime_20d"].where(momentum.notna())
    else:
        raise ValueError(f"Unknown regime_mode: {regime_mode}")
    for days in (5, 20, 60):
        # The rolling count also checks that the price window has no gaps.
        rate = (closes / closes.shift(days) - 1) * 100
        features[f"roc_{days}d"] = rate.where(returns.rolling(days).count().ge(days))
    vol20 = returns.rolling(20).std(ddof=0)
    vol5 = returns.rolling(5).std(ddof=0)
    features["volatility_20d"] = vol20
    features["volatility_ratio_5_20"] = (vol5 / vol20.replace(0, np.nan)).mask(vol20.eq(0), 0)
    features["drawdown_60d"] = (closes / closes.rolling(60).max() - 1) * 100
    if garch_features:
        garch = garch_feature_frame(
            returns, min_obs=garch_min_obs, refit_every=garch_refit_every, scale=1.0
        )
        features = features.join(garch, how="left")
    if extra_features:
        extra = regime_feature_frame(closes, percentile_window=percentile_window)
        from quant.kalman import local_linear_trend_tstat

        kalman = local_linear_trend_tstat(closes)["kalman_trend_tstat"]
        features = features.join(extra.drop(columns=["regime_percentile"]), how="left")
        features["kalman_trend_tstat"] = kalman
    features = features.dropna()
    features["target_date"] = features.index + pd.Timedelta(days=HORIZON)
    features["actual_return_pct"] = (closes.shift(-HORIZON) / closes - 1).mul(100)
    return features


def training_rows(data, known_close):
    return data.loc[data.target_date.le(known_close) & data.actual_return_pct.notna()]


def fit_pair(name, x, returns, *, target_mode="sign", vol_k=DEFAULT_VOL_K, volatility=None):
    direction = binary_direction_target(
        returns, volatility, mode=target_mode, k=vol_k
    ).to_numpy()
    if name == "XGBoost":
        from xgboost import XGBClassifier, XGBRegressor

        params = dict(max_depth=2, n_estimators=80, learning_rate=0.035,
                      n_jobs=1, tree_method="hist", random_state=SEED)
        classifier = XGBClassifier(**params, eval_metric="logloss")
        regressor = XGBRegressor(**params)
    else:
        from catboost import CatBoostClassifier, CatBoostRegressor

        params = dict(depth=3, iterations=100, learning_rate=0.035, thread_count=1,
                      random_seed=SEED, verbose=False, allow_writing_files=False)
        classifier = CatBoostClassifier(**params)
        regressor = CatBoostRegressor(**params)
    classifier.fit(x, direction)
    regressor.fit(x, returns)
    return classifier, regressor


def explain(model, name, x, prediction):
    if name == "XGBoost":
        from xgboost import DMatrix

        values = model.get_booster().predict(DMatrix(x, nthread=1), pred_contribs=True)
    else:
        from catboost import Pool

        values = model.get_feature_importance(Pool(x), type="ShapValues", thread_count=1)
    raw = values.sum(axis=1)
    np.testing.assert_allclose(expit(raw), prediction, atol=2e-6, rtol=2e-6)
    return values


def run_models(name, data, forecast, *, target_mode="sign", vol_k=DEFAULT_VOL_K, variants=None):
    chunks = []
    effects = None
    variants = VARIANTS if variants is None else variants
    with threadpool_limits(limits=1):
        for quarter, test in forecast.groupby((forecast.index + pd.Timedelta(days=1)).to_period("Q")):
            train = training_rows(data, test.index[0])
            for variant, fields in variants.items():
                predictors = list(fields)
                cls, reg = fit_pair(
                    name, train[predictors], train.actual_return_pct,
                    target_mode=target_mode, vol_k=vol_k, volatility=train.volatility_20d,
                )
                x = test[predictors]
                probability = cls.predict_proba(x)[:, 1]
                estimate = reg.predict(x)
                chunks.append(pd.DataFrame({
                    "forecast_date": test.index, "target_date": test.target_date.to_numpy(),
                    "quarter": str(quarter), "model": name, "variant": variant,
                    "p_up": probability, "estimate_pct": estimate,
                    "actual_return_pct": test.actual_return_pct.to_numpy(),
                    "last_train_target": train.target_date.iloc[-1], "n_train": len(train),
                }))
                if variant == "all" and test.index[-1] == forecast.index[-1]:
                    last = x.iloc[[-1]]
                    shap = explain(cls, name, last, probability[-1:])[0]
                    # Rescale all additive log-odds contributions by the same
                    # factor so they sum to the gap in forecast probability.
                    base = float(expit(shap[-1]))
                    delta_logit = float(shap[:-1].sum())
                    scale = (probability[-1] - base) / delta_logit if abs(delta_logit) > 1e-9 else base * (1 - base)
                    effects = {
                        "p_up": float(probability[-1]), "base_p": base,
                        "features": [
                            {"name": field, "value": float(last[field].iloc[0]),
                             "log_odds": float(value), "allocated_pp": float(value * scale * 100)}
                            for field, value in zip(fields, shap[:-1])
                        ],
                    }
            if quarter.quarter == 4 or test.index[-1] == forecast.index[-1]:
                print(name, quarter, "complete", flush=True)
    return pd.concat(chunks, ignore_index=True), effects


def predict_benchmarks(data, forecast, *, target_mode="sign", vol_k=DEFAULT_VOL_K):
    output = []
    labels = binary_direction_target(
        data.actual_return_pct, data.volatility_20d, mode=target_mode, k=vol_k
    )
    for origin, value in forecast.iterrows():
        available = training_rows(data, origin)
        available_labels = labels.loc[available.index]
        matches = available.loc[available.regime_20d.eq(value.regime_20d), "actual_return_pct"]
        match_labels = available_labels.loc[matches.index]
        unconditional = (available_labels.sum() + 1) / (len(available) + 2)
        conditional = (match_labels.sum() + 1) / (len(matches) + 2)
        for variant, probability, predicted in (
            ("frequency", unconditional, available.actual_return_pct.mean()),
            ("regime_frequency", conditional, matches.mean()),
            ("zero", 0.5, 0.0),
        ):
            output.append({
                "forecast_date": origin, "target_date": value.target_date,
                "quarter": str((origin + pd.Timedelta(days=1)).to_period("Q")),
                "model": "Baseline", "variant": variant, "p_up": probability,
                "estimate_pct": predicted, "actual_return_pct": value.actual_return_pct,
                "last_train_target": available.target_date.iloc[-1], "n_train": len(available),
            })
    return pd.DataFrame(output)


def score(predictions, *, target_mode="sign", vol_k=DEFAULT_VOL_K, volatility=None):
    scored = predictions.dropna(subset=["actual_return_pct"]).copy()
    if target_mode == "sign":
        scored["close_up"] = scored.actual_return_pct.gt(0)
    else:
        if volatility is None:
            raise ValueError("volatility is required to score the volatility-normalized target")
        vol = pd.Series(volatility)
        aligned = scored["forecast_date"].map(vol) if "forecast_date" in scored.columns else vol.reindex(scored.index)
        scored["close_up"] = binary_direction_target(
            scored.actual_return_pct.reset_index(drop=True),
            pd.Series(aligned.to_numpy()),
            mode=target_mode, k=vol_k,
        ).to_numpy()
    scored["hit"] = scored.p_up.gt(0.5).eq(scored.close_up).astype(float).mask(scored.p_up.eq(0.5), 0.5)
    scored["brier"] = (scored.p_up - scored.close_up) ** 2
    scored["abs_error_pp"] = (scored.estimate_pct - scored.actual_return_pct).abs()
    scored["predicted_up"] = scored.p_up.gt(0.5)
    frames = []
    for period, group in [("all", scored), *scored.groupby("quarter")]:
        result = group.groupby(["model", "variant"], sort=False).agg(
            n=("brier", "size"), accuracy=("hit", "mean"), brier=("brier", "mean"),
            mae_pp=("abs_error_pp", "mean"),
        ).reset_index()
        lifts = []
        for _, rows in group.groupby(["model", "variant"], sort=False):
            lifts.append(precision_lift(rows.close_up, rows.predicted_up))
        result["precision"] = [item["precision"] for item in lifts]
        result["base_rate"] = [item["base_rate"] for item in lifts]
        result["precision_lift"] = [item["precision_lift"] for item in lifts]
        frames.append(result.assign(period=period))
    return scored, pd.concat(frames, ignore_index=True)


def paired_comparisons(scored, variants=None):
    variants = VARIANTS if variants is None else variants
    errors = scored.pivot(index="forecast_date", columns=["model", "variant"], values="brier")
    if errors.isna().any().any():
        raise ValueError("Different backtest days across feature sets")
    count = len(errors)
    rng = np.random.default_rng(SEED)
    origins = rng.integers(0, count, size=(BOOTSTRAP_REPEATS, (count + BLOCK - 1) // BLOCK))
    samples = ((origins[:, :, None] + np.arange(BLOCK)) % count).reshape(BOOTSTRAP_REPEATS, -1)[:, :count]
    report = []
    for model in MODELS:
        for variant, reference in (
            *((key, (model, "base")) for key in variants if key != "base"),
            ("all", ("Baseline", "frequency")),
            ("all", ("Baseline", "regime_frequency")),
        ):
            diff = (errors[(model, variant)] - errors[reference]).to_numpy()
            low, high = np.quantile(diff[samples].mean(axis=1), [0.025, 0.975])
            report.append({"model": model, "variant": variant, "reference_model": reference[0],
                           "reference_variant": reference[1], "delta_brier": float(diff.mean()),
                           "low": float(low), "high": float(high)})
    return pd.DataFrame(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("results/link-20d"))
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--target-mode", choices=("sign", "vol_normalized"), default="sign")
    parser.add_argument("--vol-k", type=float, default=DEFAULT_VOL_K)
    parser.add_argument("--regime-mode", choices=("fixed", "percentile"), default="fixed")
    parser.add_argument("--percentile-window", type=int, default=365)
    parser.add_argument("--extra-features", action="store_true")
    parser.add_argument("--garch-features", action="store_true")
    parser.add_argument("--garch-min-obs", type=int, default=252)
    parser.add_argument("--garch-refit-every", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prices = load_link_prices(args.cache)
    if args.refresh:
        last_closed = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None) - pd.Timedelta(days=1)
        prices = append_current_link_closes(prices, last_closed)
    data = build_dataset(
        prices, extra_features=args.extra_features, regime_mode=args.regime_mode,
        percentile_window=args.percentile_window, garch_features=args.garch_features,
        garch_min_obs=args.garch_min_obs, garch_refit_every=args.garch_refit_every,
    )
    variants = variant_map(garch_features=args.garch_features)
    if data.empty or data.index[-1] != prices.index[-1]:
        raise ValueError("LINK feature history is incomplete at the last closed day")
    anniversary = prices.index[0] + pd.DateOffset(years=2)
    first_quarter = anniversary.to_period("Q")
    if first_quarter.start_time < anniversary:
        first_quarter += 1
    forecast = data.loc[data.index >= first_quarter.start_time - pd.Timedelta(days=1)]
    with ProcessPoolExecutor(max_workers=2) as workers:
        tasks = [workers.submit(run_models, name, data, forecast,
                                target_mode=args.target_mode, vol_k=args.vol_k,
                                variants=variants) for name in MODELS]
        results = [task.result() for task in tasks]
    predictions = pd.concat(
        [*(rows for rows, _ in results),
         predict_benchmarks(data, forecast, target_mode=args.target_mode, vol_k=args.vol_k)],
        ignore_index=True,
    )
    scored, metrics = score(
        predictions, target_mode=args.target_mode, vol_k=args.vol_k,
        volatility=data.volatility_20d,
    )
    comparison = paired_comparisons(scored, variants=variants)
    explanations = {name: result[1] for name, result in zip(MODELS, results)}
    recent = predictions.loc[predictions.forecast_date.eq(prices.index[-1])].copy()
    latest = {
        "forecast_date_utc": str(prices.index[-1].date()),
        "target_date_utc": str(recent.target_date.iloc[0].date()),
        "reference_price_usd": float(prices.iloc[-1]),
        "test_origins": int(scored.forecast_date.nunique()),
        "first_test_origin": str(scored.forecast_date.min().date()),
        "last_test_origin": str(scored.forecast_date.max().date()),
        "last_test_outcome": str(scored.target_date.max().date()),
        "feature_values": {key: float(data[key].iloc[-1]) for key in variants["all"]},
        "full_explanations": explanations,
        "latest_predictions": recent[["model", "variant", "p_up", "estimate_pct"]].to_dict("records"),
    }
    predictions.to_csv(args.output / "link-20d-predictions.csv", index=False, float_format="%.10g")
    metrics.to_csv(args.output / "link-20d-metrics.csv", index=False, float_format="%.10g")
    comparison.to_csv(args.output / "link-20d-ablation.csv", index=False, float_format="%.10g")
    (args.output / "link-20d-latest.json").write_text(json.dumps(latest, indent=2, allow_nan=False) + "\n")
    from link_20d_report import render
    render(metrics, comparison, latest, args.output / "link-20d.html")
    print(metrics.loc[metrics.period.eq("all")].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
