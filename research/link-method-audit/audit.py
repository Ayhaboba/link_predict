"""Audit LINK artifacts and run the sole joint test in protocol.md. No model selection."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRED = ROOT / "results" / "predictions.csv"
OUT = HERE / "audit.json"
ALPHA = 0.05
LAGS = 20
BPS = 10_000
DAY = pd.Timedelta(days=1)
START = "2025-12-01"
END = "2026-11-30"
COLUMNS = ["forecast_candle_date", "target_candle_date", "last_train_target"]
INPUTS = [
    "intraday_features.parquet", "intraday_leakage_check.csv", "intraday_model_metrics.csv",
    "intraday_cost_sensitivity.csv", "regime_conditional_experts.csv",
    "regime_interaction_test.csv", "regime_dsr.csv", "regime_pbo.csv",
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_daily():
    pred = pd.read_csv(PRED, parse_dates=COLUMNS)
    key = ["model", "target_candle_date"]
    require(not pred.duplicated(key).any(), "duplicate model/date")
    require((pred.target_candle_date - pred.forecast_candle_date == DAY).all(), "not one day ahead")
    require((pred.last_train_target <= pred.forecast_candle_date).all(), "future training label")
    require(pred.btc_regime.isin([-1, 0, 1]).all(), "invalid regime")
    models = pred.model.unique()
    require(len(models) == 6 and len(pred) == 6 * 2639, "unexpected forecast panel")
    g = pred.groupby("target_candle_date")
    fixed = ["btc_regime", "actual_bps", "n_train", "last_train_target", "quarter"]
    require((g.size() == len(models)).all() and (g[fixed].nunique() == 1).all().all(),
            "models disagree about dates, facts, state or training set")
    return pred.sort_values(key).reset_index(drop=True)


def daily_vol(x):
    expected = pd.date_range(START, pd.Timestamp(END) + DAY, freq="min", inclusive="left", tz="UTC")
    require(x.index.equals(expected), "duplicate, missing, unsorted or misaligned minutes")
    require(np.isfinite(x.close).all() and (x.close > 0).all(), "invalid minute close")
    r = np.log(x.close).diff() * BPS
    np.testing.assert_allclose(x.ret_1m_bps, r, rtol=1e-8, atol=1e-8, equal_nan=True)
    daily = r.pow(2).resample("D").sum(min_count=1440).pow(0.5)
    require(daily.isna().sum() == 1 and pd.isna(daily.iloc[0]), "unexpected incomplete day")
    return daily.iloc[1:].tz_localize(None)


def regime_test(rv, pred):
    # RV(t) and the BTC code are known at the previous day's close.
    want = pd.date_range(pd.Timestamp(START) + DAY, END, freq="D")
    require(rv.index.equals(want) and np.isfinite(rv).all() and (rv > 0).all(), "invalid RV calendar")
    dates = rv.index[1:]
    table = pred.loc[pred.model == "XGBoost"].set_index("target_candle_date").loc[dates]
    require(pd.DatetimeIndex(table.forecast_candle_date).equals(rv.index[:-1]), "wrong origin")
    z = table.btc_regime.to_numpy()
    a = np.log(rv.to_numpy())
    X = np.column_stack((np.ones(len(z)), a[:-1], z == -1, z == 1))
    require(np.linalg.matrix_rank(X) == 4, "unidentified design")
    beta = np.linalg.lstsq(X, a[1:], rcond=None)[0]
    scores = X * (a[1:] - X @ beta)[:, None]
    meat = scores.T @ scores
    for lag in range(1, LAGS + 1):
        gamma = scores[lag:].T @ scores[:-lag]
        meat += (1.0 - lag / (LAGS + 1)) * (gamma + gamma.T)
    bread = np.linalg.inv(X.T @ X)
    cov = (bread @ meat @ bread.T)[2:, 2:]
    require(np.linalg.eigvalsh(cov).min() > 0, "singular HAC covariance")
    w = float(beta[2:] @ np.linalg.solve(cov, beta[2:]))
    p = float(chi2.sf(w, df=2))
    return dict(
        test="Joint Wald for both BTC regime indicators, log RV(t+1) conditional on log RV(t)",
        specification="BTC trailing 20d at ±5%, UTC minute close-to-close, HAC Bartlett",
        first_target=str(dates[0].date()), last_target=str(dates[-1].date()), n=len(z),
        counts={str(i): int((z == i).sum()) for i in [-1, 0, 1]},
        regime_runs=int(1 + (np.diff(z) != 0).sum()),
        coef=dict(zip(["intercept", "log_rv_today", "down", "up"], beta.tolist())),
        geometric_difference_pct_vs_neutral=dict(zip(["down", "up"], (100*np.expm1(beta[2:])).tolist())),
        hac_lags=LAGS, hac_cov_regime=cov.tolist(), wald=w, df=2, p=p, alpha=ALPHA,
        reject_joint_null=p < ALPHA, status="exploratory, in-sample association only",
    )


def vif(X):
    # With a constant, diag(inverse(correlation)) is the ordinary linear VIF.
    require(np.isfinite(X).all(), "non-finite regressors")
    c = np.corrcoef(X, rowvar=False)
    require(np.linalg.matrix_rank(c) == len(c), "singular feature matrix")
    return np.diag(np.linalg.inv(c))


def audit_minutes(folder, x):
    leak = pd.read_csv(folder / "intraday_leakage_check.csv")
    f = leak.feature.to_list()
    require(len(f) == len(set(f)) == 16 and set(f).issubset(x.columns), "incorrect features")
    require((leak.checked_cutoffs == 4).all(), "changed leakage report")
    metrics = pd.read_csv(folder / "intraday_model_metrics.csv")
    costs = pd.read_csv(folder / "intraday_cost_sensitivity.csv")
    require(len(costs) == 16 and not costs.duplicated(["model", "horizon", "cost_multiplier"]).any(),
            "invalid cost rows")
    np.testing.assert_allclose(costs.mean_cost_bps, costs.mean_base_cost_bps * costs.cost_multiplier,
                               atol=1e-7, rtol=0)
    np.testing.assert_allclose(costs.mean_net_pnl_bps, costs.mean_gross_pnl_bps - costs.mean_cost_bps,
                               atol=1e-7, rtol=0)
    diagnostic_vif = vif(x[f].dropna().to_numpy())
    out = dict(n_minutes=len(x), start=str(x.index[0]), end=str(x.index[-1]),
               max_reported_future_trim_change=float(leak.max_abs_diff_after_removing_future.max()),
               reported_trim_cutoffs_per_feature=4,
               spread_proxy_zero_fraction=float((x.spread_proxy_bps == 0).mean()),
               descriptive_full_sample_vif_max=float(diagnostic_vif.max()),
               descriptive_full_sample_vif_feature=f[int(diagnostic_vif.argmax())],
               grid="UTC minute divisible by horizon. Reconstructed, no execution ledger.",
               costs="12 + abs(funding_rate_bps)*minutes/480 matches reported averages. Scenario only.",
               summaries=[], pbo=[], cost_sensitivity=[])
    for h in (1, 5):
        name = f"target_{h}m_bps"
        np.testing.assert_allclose(x[name], BPS * (x.close.shift(-h) / x.close - 1),
                                   rtol=0, atol=1e-8, equal_nan=True)
        a = x.dropna(subset=f + [name])
        frame = metrics[metrics.horizon == f"{h}m"]
        folds = frame[frame.record_type == "cpcv_fold"]
        require(folds.groupby("model").size().eq(15).all()
                and folds.groupby("model").n_test.sum().eq(5 * len(a)).all(), "bad CPCV coverage")
        for kind in ("cpcv_summary", "walk_forward"):
            summary = frame.loc[frame.record_type == kind].set_index("model")
            require(sorted(summary.index) == ["logistic", "xgboost"], "missing or duplicate model")
            subset = a if kind == "cpcv_summary" else a.tail(86401)
            labels = subset[name]
            trades = subset.loc[subset.index.minute % h == 0]
            r = trades[name]
            cost = 12 + trades.funding_rate_bps.abs() * h / 480
            require(summary.n_test.eq(len(labels)).all() and summary.n_trades.eq(len(r)).all(),
                    "test or trade counts differ")
            np.testing.assert_allclose(summary.mean_base_cost_bps, cost.mean(), atol=1e-7, rtol=0)
            np.testing.assert_allclose(summary.net_pnl_bps_per_trade_base,
                                       summary.gross_pnl_bps_per_trade - cost.mean(), atol=1e-7, rtol=0)
            short_correct = int((labels <= 0).sum())
            # Alternative 5m phases are a grid ambiguity check, never optimized or traded.
            phase_abs = labels.abs().groupby(subset.index.minute % h).mean()
            record = dict(horizon_minutes=h, source=kind, first_label=str(labels.index[0]),
                          last_label=str(labels.index[-1]), n_labels=len(labels), n_trades=len(r),
                          zeros=int((labels == 0).sum()), down=int((labels < 0).sum()),
                          up=int((labels > 0).sum()), constant_nonrise_accuracy=short_correct / len(labels),
                          down_fraction_among_nonzero=float((labels < 0).sum() / (labels != 0).sum()),
                          always_short_gross_bps=float(-r.mean()), always_short_net_bps=float((-r-cost).mean()),
                          mean_cost_bps=float(cost.mean()), perfect_direction_gross_bps=float(r.abs().mean()),
                          perfect_direction_net_bps=float((r.abs()-cost).mean()),
                          break_even_move_weighted_hit_rate=float((1 + cost.mean()/r.abs().mean())/2),
                          abs_move_range_over_grid_offsets_bps=[float(phase_abs.min()), float(phase_abs.max())],
                          models={})
            for model, row in summary.iterrows():
                record["models"][model] = dict(
                    accuracy=row.accuracy, correct_minus_constant=int(round(row.accuracy*len(labels))) - short_correct,
                    brier=row.brier, auc=row.auc, gross_bps=row.gross_pnl_bps_per_trade,
                    net_bps=row.net_pnl_bps_per_trade_base, reported_net_p_one_sided=row.p_value_one_sided,
                    implied_move_weighted_hit_rate=float((1 + row.gross_pnl_bps_per_trade/r.abs().mean())/2),
                )
                if kind != "cpcv_summary":
                    continue
                record["models"][model].update(reported_dsr=float(row.dsr),
                                               reported_dsr_p=float(row.dsr_p_value),
                                               trials=int(row.n_trials))
                panel = costs[(costs.horizon == f"{h}m") & (costs.model == model)]
                np.testing.assert_allclose(panel.mean_gross_pnl_bps, row.gross_pnl_bps_per_trade, atol=1e-7)
                np.testing.assert_allclose(panel.mean_base_cost_bps, cost.mean(), atol=1e-7)
                require(panel.n_trades.eq(len(r)).all(), "cost sample mismatch")
                for c in panel.itertuples():
                    item = dict(minutes=h, model=model, multiplier=c.cost_multiplier, net_bps=c.mean_net_pnl_bps)
                    if h == 1 and model == "logistic":
                        short = -r - c.cost_multiplier * cost
                        diffs = np.array([short.mean() - c.mean_net_pnl_bps,
                                          short.median() - c.median_net_pnl_bps,
                                          (short > 0).mean() - c.win_rate])
                        item["max_abs_diff_always_short_mean_median_win_rate"] = float(abs(diffs).max())
                    out["cost_sensitivity"].append(item)
            out["summaries"].append(record)
    for row in metrics[metrics.record_type == "pbo"].itertuples():
        out["pbo"].append(dict(metric=row.pbo_metric, pbo=row.pbo, models=int(row.n_models),
                               blocks=int(row.n_blocks), combinations=int(row.n_combinations)))
    return out


def audit_regime_summaries(folder):
    dsr = pd.read_csv(folder / "regime_dsr.csv")
    pbo = pd.read_csv(folder / "regime_pbo.csv").set_index("metric")
    require(len(dsr) == 16 and dsr.n_trials.eq(8).all() and dsr.n_days.eq(2639).all(), "DSR inputs")
    results = {}
    for metric, group in dsr.groupby("metric"):
        require(group.variant.nunique() == len(group) == 8, "trial count")
        s = group.sharpe_daily
        np.testing.assert_allclose(s, group.mean_edge / group.std_edge, atol=1e-9)
        np.testing.assert_allclose(group.sharpe_annualized, np.sqrt(252)*s, atol=1e-8)
        n = len(group)
        factor = (1 - np.euler_gamma)*norm.ppf(1-1/n) + np.euler_gamma*norm.ppf(1-1/(n*np.e))
        # Diagnostic reconstruction only. Per-series SE is not the cross-trial dispersion.
        se = np.sqrt((1 - group["skew"]*s + (group["kurtosis"]-1)*s*s/4) / (group.n_days-1))
        err = abs(group.expected_max_sharpe_daily - factor * se)
        score_err = abs(group.dsr - norm.cdf((s - factor*se) / se))
        v = pbo.loc[metric]
        results[metric] = dict(
            mean_gain_pooled_minus_expert=dict(zip(group.variant, group.mean_edge)),
            n_better=int(group.mean_edge.gt(0).sum()), max_reported_dsr=float(group.dsr.max()),
            max_abs_error_expected_sr_using_own_se=float(err.max()),
            max_abs_error_reported_dsr_using_own_se=float(score_err.max()),
            reported_expected_sr_range=[group.expected_max_sharpe_daily.min(), group.expected_max_sharpe_daily.max()],
            common_expected_sr_if_independent_using_sample_std=float(factor * s.std(ddof=1)),
            reported_pbo=float(v.pbo), splits=int(v.n_combinations), below_median=int(round(v.pbo*v.n_combinations)),
        )
    return results


def audit_daily(folder, cache, pred, x):
    # Reuse the repository's original input builder and verify its pinned snapshot.
    sys.path.insert(0, str(ROOT))
    from market_data import load_prices, load_archive, build_examples, btc_regime
    meta = json.loads((ROOT / "results/run.json").read_text())
    prices = load_prices(cache)
    require(hashlib.sha256(prices.to_csv().encode()).hexdigest() == meta["price_snapshot_sha256"],
            "wrong price snapshot")
    dates, windows = build_examples(prices)
    hist = load_archive(cache, "btc")
    btc = pd.concat([hist[hist.index < prices.index[0]].tail(20), prices.btc])
    state = btc_regime(btc).reindex(dates.forecast_candle_date).to_numpy(float)
    require(np.isfinite(state).all(), "incomplete regime")
    design = np.column_stack((windows.reshape(len(windows), -1), state))
    r = pred[pred.model == "XGBoost"].reset_index(drop=True)
    loc = pd.Index(dates.target_candle_date).get_indexer(r.target_candle_date)
    require((loc >= 0).all() and (np.diff(loc) == 1).all(), "daily series gap")
    np.testing.assert_allclose(dates.actual_bps.to_numpy()[loc], r.actual_bps, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(state[loc], r.btc_regime)
    experts = pd.read_csv(folder / "regime_conditional_experts.csv")
    archived = experts[experts.family == "threshold"].pivot(index="quarter", columns="state", values="n_train")
    require(archived.shape == (29, 3) and len(r.quarter.unique()) == 29, "unexpected quarter count")
    vif_max = dict(link=0., link_btc=0., link_btc_regime=0.)
    splits = []
    baseline = np.full(len(r), np.nan)
    for quarter, data in r.groupby("quarter"):
        origin = data.forecast_candle_date.min()
        n = int((dates.target_candle_date <= origin).sum())
        require(data.n_train.eq(n).all() and data.last_train_target.eq(origin).all(), "training dates")
        baseline[data.index] = (dates.actual_bps.iloc[:n] > 0).mean()
        counts = np.bincount(state[:n].astype(int)+1, minlength=3).tolist()
        other = archived.loc[quarter, [-1, 0, 1]].astype(int).tolist()
        require(sum(other) == n, "threshold training count")
        splits.append(dict(quarter=quarter, original_btc=counts, expert_threshold=other))
        for key, features in (("link", design[:n, 1:28:2]), ("link_btc", design[:n, :28]),
                              ("link_btc_regime", design[:n])):
            vif_max[key] = max(vif_max[key], float(vif(features).max()))
        changed = btc.copy()
        changed.loc[changed.index > origin] *= 3
        require(btc_regime(changed).loc[origin] == data.btc_regime.iloc[0], "BTC regime looks ahead")
    brier_ref = float(np.mean((baseline - (r.actual_bps > 0).to_numpy())**2))
    it = pd.read_csv(folder / "regime_interaction_test.csv")
    require(len(it) == 1 and int(it.n.iloc[0]) == len(r), "interaction sample")
    it = it.iloc[0]
    np.testing.assert_allclose([it.mae_improvement_bps, it.brier_improvement],
                               [it.mae_pooled_bps-it.mae_interactions_bps, it.brier_pooled-it.brier_interactions],
                               atol=1e-7, rtol=0)
    by_model = {}
    for model, subset in pred.groupby("model"):
        cols = ["pred_link_bps", "pred_link_btc_bps", "pred_link_btc_regime_bps"]
        by_model[model] = dict(mae_bps={c: float((subset[c]-subset.actual_bps).abs().mean()) for c in cols},
                               n_changed_by_regime=int((subset[cols[1]] != subset[cols[2]]).sum()))
    np.testing.assert_allclose(it.mae_pooled_bps, by_model["XGBoost"]["mae_bps"]["pred_link_btc_bps"],
                               rtol=0, atol=1e-7)
    minutes = x.close.resample("D").last().tz_localize(None)
    rel_gap = abs(minutes / prices.link.loc[minutes.index] - 1)
    return dict(
        source=meta["source"], n=len(r), quarters=len(splits), first=meta["forecast_start"], last=meta["forecast_end"],
        zero_forecast_mae_bps=float(r.actual_bps.abs().mean()), models=by_model,
        brier_ref_expanding_quarterly_up_frequency=brier_ref,
        bss_if_same_targets_and_reference=float(1 - it.brier_pooled/brier_ref),
        interaction_reported=it.to_dict(), max_vif=vif_max, checked_btc_quarter_origins=len(splits),
        thresholds_differ_in_quarters=sum(i["original_btc"] != i["expert_threshold"] for i in splits),
        train_state_counts_minus_neutral_plus=splits, median_daily_relative_close_gap=float(rel_gap.median()),
        minute_vs_daily_dates=len(minutes), regimes=audit_regime_summaries(folder),
    )


def replay(path, pred):
    report = json.loads(path.read_text())
    require(digest(PRED) == report["sha256"]["predictions.csv"], "changed daily forecasts")
    rv = pd.Series(report["daily_rv_bps"], dtype=float)
    rv.index = pd.to_datetime(rv.index)
    test = regime_test(rv, pred)
    saved = report["joint_test"]
    for field in ("wald", "p", "hac_cov_regime"):
        np.testing.assert_allclose(test[field], saved[field], rtol=1e-9, atol=1e-12)
    for field in ("coef", "geometric_difference_pct_vs_neutral"):
        for key, value in test[field].items():
            np.testing.assert_allclose(value, saved[field][key], rtol=1e-9, atol=1e-12)
    for field in ("n", "counts", "regime_runs", "first_target", "last_target", "alpha", "reject_joint_null"):
        require(test[field] == saved[field], f"replay mismatch in {field}")
    return test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, help="directory with the eight original artifacts")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache", help="Coin Metrics cache")
    parser.add_argument("--output", type=Path, default=OUT, help="single audit JSON to write or replay")
    args = parser.parse_args()
    pred = read_daily()
    if args.inputs is None:
        print(json.dumps(replay(args.output, pred), indent=2))
        return
    files = [args.inputs / name for name in INPUTS]
    for path in files:
        require(path.is_file(), f"missing {path.name}")
    require(args.output.suffix == ".json" and (not args.output.exists() or args.output.resolve() == OUT),
            "output must be audit.json or a new JSON path")
    x = pd.read_parquet(files[0])
    rv = daily_vol(x)
    test = regime_test(rv, pred)
    report = dict(
        protocol="protocol.md", sha256={p.name: digest(p) for p in [PRED, *files]},
        joint_test=test, intraday=audit_minutes(args.inputs, x),
        daily=audit_daily(args.inputs, args.cache, pred, x),
        daily_rv_bps={str(k.date()): v for k, v in rv.items()},
    )
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    args.output.write_text(text + "\n", encoding="utf-8")
    print(json.dumps(test, indent=2))


if __name__ == "__main__":
    main()
