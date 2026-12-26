"""Learn simulated spot LINK-USD action values from candle paths."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from forecast_models import fit_predict
from link_20d import BASE
from link_spot_candles import load_spot_candles
from quant.execution import apply_entry_rules
from quant.labeling import triple_barrier_labels
from quant.metrics import expanded_trade_metrics
from quant.sizing import causal_asset_volatility, position_fraction

HOLD_DAYS = 20
DEFAULT_COST_BPS = 20.0
MODELS = {
    "XGBoost": {"max_depth": 2, "n_estimators": 80},
    "CatBoost": {"depth": 3, "iterations": 100},
}
ACTIONS = {"fixed": (0.0, 0.0), "atr_1_2": (1.0, 2.0), "atr_2_4": (2.0, 4.0)}
STRATEGIES = {
    "fixed": ("fixed",),
    "actions": tuple(ACTIONS),
    "video_actions": tuple(ACTIONS),
}
VIDEO_FIELDS = (
    "rsi_14", "atr_pct", "ma20_slope_pct", "ma50_slope_pct", "distance_ma20_pct",
    "distance_ma50_pct", "ma_spread_pct", "ma_spread_change_pp",
)


def wilder(values: pd.Series, period: int) -> pd.Series:
    inputs = values.dropna()
    if len(inputs) < period:
        return pd.Series(np.nan, index=values.index)
    seeded = inputs.iloc[period - 1:].copy()
    seeded.iloc[0] = inputs.iloc[:period].mean()
    return seeded.ewm(alpha=1 / period, adjust=False).mean().reindex(values.index)


def make_spot_features(candles):
    close = candles.close
    daily = close.pct_change(fill_method=None) * 100
    features = pd.DataFrame({field: daily.shift(day) for day, field in enumerate(BASE)})
    previous_close = close.shift()
    true_range = pd.concat(
        [candles.high - candles.low, (candles.high - previous_close).abs(), (candles.low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = wilder(true_range, 14)
    delta = close.diff()
    gains = wilder(delta.clip(lower=0), 14)
    losses = wilder(-delta.clip(upper=0), 14)
    rsi = (100 * gains / (gains + losses)).where((gains + losses).gt(0), 50)
    ma20 = close.rolling(20).mean()
    ma50 = close.rolling(50).mean()
    spread = (ma20 - ma50) / close
    features["rsi_14"] = rsi
    features["atr_pct"] = atr / close * 100
    features["ma20_slope_pct"] = ma20.pct_change(fill_method=None) * 100
    features["ma50_slope_pct"] = ma50.pct_change(fill_method=None) * 100
    features["distance_ma20_pct"] = (close / ma20 - 1) * 100
    features["distance_ma50_pct"] = (close / ma50 - 1) * 100
    features["ma_spread_pct"] = 100 * spread
    features["ma_spread_change_pp"] = 100 * spread.diff()
    return features.dropna(), atr


@dataclass(frozen=True)
class Exit:
    day: pd.Timestamp
    price: float
    reason: str


def simulate_exit(path, atr, stop_multiple, take_multiple):
    """Simulate a long entered at the first open in a completed price path."""
    if len(path) != HOLD_DAYS:
        raise ValueError(f"Expected {HOLD_DAYS} complete sessions")
    entry = path.open.iloc[0]
    if stop_multiple > 0 and take_multiple > 0:
        stop = entry - stop_multiple * atr
        take = entry + take_multiple * atr
        for day, candle in zip(path.index, path.itertuples(index=False)):
            if candle.open <= stop:
                return Exit(day, candle.open, "stop_gap")
            if candle.open >= take:
                return Exit(day, take, "take_gap")
            stop_hit = candle.low <= stop
            take_hit = candle.high >= take
            if stop_hit:
                return Exit(day, stop, "both_stop_first" if take_hit else "stop")
            if take_hit:
                return Exit(day, take, "take")
    return Exit(path.index[-1], path.close.iloc[-1], "time")


def net_return(entry, exit_price, bps):
    cost = bps / 10_000
    return exit_price * (1 - cost) / (entry * (1 + cost)) - 1


def build_outcomes(candles, features, atr, bps):
    records = []
    for decision, index in zip(features.index, candles.index.get_indexer(features.index)):
        path = candles.iloc[index + 1:index + 1 + HOLD_DAYS]
        if len(path) != HOLD_DAYS:
            break
        for action, (stop, take) in ACTIONS.items():
            closed = simulate_exit(path, atr.at[decision], stop, take)
            records.append({
                "decision": decision, "action": action, "entry": path.index[0],
                "entry_price": path.open.iloc[0], "exit": closed.day, "exit_price": closed.price,
                "reason": closed.reason, "target_known": path.index[-1],
                "stop_atr": stop, "take_atr": take,
                "net_return_pct": 100 * net_return(path.open.iloc[0], closed.price, bps),
            })
    outcomes = pd.DataFrame(records).merge(features, left_on="decision", right_index=True, validate="many_to_one")
    outcomes["barrier_label"] = triple_barrier_labels(outcomes["reason"])
    return outcomes


def fit_action_values(name, data, test):
    forecasts = []
    with threadpool_limits(limits=1):
        for quarter, rows in test.groupby(test.entry.dt.to_period("Q")):
            trained = data.loc[data.target_known.le(rows.decision.min())]
            for strategy, actions in STRATEGIES.items():
                source = trained.loc[trained.action.isin(actions)]
                future = rows.loc[rows.action.isin(actions)]
                fields = [*BASE, "stop_atr", "take_atr"]
                if strategy == "video_actions":
                    fields.extend(VIDEO_FIELDS)
                estimate = fit_predict(name, MODELS[name], source[fields].to_numpy(),
                                       source.net_return_pct.to_numpy(), future[fields].to_numpy())
                ranked = future[["decision", "action", "entry", "exit", "reason", "net_return_pct"]].copy()
                ranked["prediction_pct"] = estimate
                ranked["train_mean_pct"] = ranked.action.map(source.groupby("action").net_return_pct.mean())
                ranked["model"] = name
                ranked["strategy"] = strategy
                ranked["train_target_end"] = source.target_known.max()
                forecasts.append(ranked)
            if quarter.quarter == 4 or rows.decision.max() == test.decision.max():
                print(name, quarter, "complete", flush=True)
    return pd.concat(forecasts, ignore_index=True)


def choose_actions(
    forecasts,
    *,
    entry_mode: str = "prediction_pct",
    threshold: float = 0.0,
    crossing_only: bool = False,
    signal_column: str | None = None,
):
    ordered = forecasts.sort_values("prediction_pct", ascending=False, kind="stable")
    preferred = ordered.drop_duplicates(["model", "strategy", "decision"]).copy()
    column = signal_column or ("p_up" if entry_mode == "probability" and "p_up" in preferred.columns else "prediction_pct")
    if entry_mode == "prediction_pct" and threshold == 0.0 and not crossing_only and column == "prediction_pct":
        preferred["action"] = preferred.action.where(preferred.prediction_pct.gt(0), "wait")
        return preferred.sort_values(["model", "strategy", "decision"])
    marked = apply_entry_rules(
        preferred.sort_values(["model", "strategy", "decision"]),
        signal_column=column, mode=entry_mode, threshold=threshold, crossing_only=crossing_only,
    )
    marked["action"] = marked.action.where(marked.enter, "wait")
    return marked.sort_values(["model", "strategy", "decision"])


def paper_portfolio(
    choices, outcomes, candles, start, end, bps,
    *,
    sizing: str = "full",
    target_vol: float = 0.15,
    risk_fraction: float = 0.01,
    max_exposure: float = 1.0,
    vol_window: int = 20,
    atr: pd.Series | None = None,
):
    options = outcomes.set_index(["decision", "action"])
    nav = pd.Series(np.nan, index=candles.loc[start:end].index)
    open_until = pd.Timestamp.min
    capital = 100.0
    trades = []
    blocked = 0
    asset_vol = causal_asset_volatility(candles.close, vol_window) if sizing == "vol_target" else None
    for selected in choices.sort_values("decision").itertuples(index=False):
        if selected.decision < open_until:
            blocked += selected.action != "wait"
            continue
        if selected.action == "wait":
            continue
        trade = options.loc[(selected.decision, selected.action)]
        if trade.entry < start or trade.exit > end:
            raise ValueError("Trade crossed the simulated accounting window")
        fraction = 1.0
        if sizing != "full":
            stop_price = None
            if atr is not None:
                stop_multiple = float(trade.stop_atr) if float(trade.stop_atr) > 0 else 1.0
                stop_price = trade.entry_price - stop_multiple * float(atr.at[selected.decision])
            fraction = position_fraction(
                mode=sizing, signal=1.0,
                asset_vol=None if asset_vol is None else float(asset_vol.get(selected.decision, np.nan)),
                target_vol=target_vol, equity=capital, entry_price=float(trade.entry_price),
                stop_price=stop_price, risk_fraction=risk_fraction, max_exposure=max_exposure,
            )
        prices = candles.loc[trade.entry:trade.exit, "close"].copy()
        prices.iloc[-1] = trade.exit_price
        path_return = net_return(trade.entry_price, prices, bps)
        nav.loc[prices.index] = capital * (1 + fraction * path_return)
        gain = capital * fraction * trade.net_return_pct / 100
        capital += gain
        trades.append({
            **{key: trade[key] for key in ("entry", "exit", "entry_price", "exit_price", "reason", "net_return_pct")},
            "decision": selected.decision, "action": selected.action, "gain": gain,
            **({"fraction": fraction} if sizing != "full" else {}),
        })
        open_until = trade.exit
    return nav.ffill().fillna(100.0), trades, blocked


def summarize(nav, trades, blocked, *, expanded: bool = False):
    peaks = np.maximum(100, np.maximum.accumulate(nav.to_numpy()))
    summary = {
        "return_pct": nav.iloc[-1] - 100, "max_drawdown_pct": 100 * (1 - (nav / peaks).min()),
        "trades": len(trades), "skipped_while_open": int(blocked),
        "win_rate": np.mean([item["gain"] > 0 for item in trades]) if trades else np.nan,
        "both_stop_first": sum(item["reason"] == "both_stop_first" for item in trades),
    }
    if expanded:
        extra = expanded_trade_metrics(trades, nav)
        summary.update({key: extra[key] for key in extra if key not in summary})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/coinbase"))
    parser.add_argument("--output", type=Path, default=Path("results/link-actions"))
    parser.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS, help="All-in cost per side in basis points")
    parser.add_argument("--entry-mode", choices=("prediction_pct", "probability"), default="prediction_pct")
    parser.add_argument("--entry-threshold", type=float, default=0.0)
    parser.add_argument("--crossing-only", action="store_true")
    parser.add_argument("--sizing", choices=("full", "vol_target", "fixed_risk"), default="full")
    parser.add_argument("--target-vol", type=float, default=0.15)
    parser.add_argument("--risk-fraction", type=float, default=0.01)
    parser.add_argument("--expanded-metrics", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.cost_bps < 1000:
        parser.error("--cost-bps must be in [0, 1000)")
    args.output.mkdir(parents=True, exist_ok=True)
    candles = load_spot_candles(args.cache)
    features, atr = make_spot_features(candles)
    outcomes = build_outcomes(candles, features, atr, args.cost_bps)
    anniversary = candles.index[0] + pd.DateOffset(years=2)
    quarter = anniversary.to_period("Q")
    start = (quarter if anniversary == quarter.start_time else quarter + 1).start_time
    test = outcomes.loc[outcomes.entry.ge(start)]
    if test.empty:
        raise ValueError("Not enough candles for a walk-forward comparison")
    with ProcessPoolExecutor(max_workers=2) as workers:
        jobs = [workers.submit(fit_action_values, name, outcomes, test) for name in MODELS]
        action_values = pd.concat([job.result() for job in jobs], ignore_index=True)
    choices = choose_actions(
        action_values, entry_mode=args.entry_mode, threshold=args.entry_threshold,
        crossing_only=args.crossing_only,
    )
    decisions = pd.Series(test.decision.drop_duplicates().sort_values().to_list())
    end = candles.index[-1]
    bench = {
        "always_fixed": pd.DataFrame({"decision": decisions, "action": "fixed"}),
        "always_atr": pd.DataFrame({"decision": decisions, "action": "atr_2_4"}),
        "cash": pd.DataFrame({"decision": decisions, "action": "wait"}),
    }
    navs = {}
    all_trades = []
    metrics = []
    for (model, strategy), picks in choices.groupby(["model", "strategy"], sort=False):
        key = f"{model}/{strategy}"
        nav, trades, blocked = paper_portfolio(
            picks, test, candles, start, end, args.cost_bps,
            sizing=args.sizing, target_vol=args.target_vol, risk_fraction=args.risk_fraction, atr=atr,
        )
        navs[key] = nav
        all_trades.extend({"strategy": key, **trade} for trade in trades)
        metrics.append({"strategy": key, **summarize(nav, trades, blocked, expanded=args.expanded_metrics)})
    for name, picks in bench.items():
        nav, trades, blocked = paper_portfolio(
            picks, test, candles, start, end, args.cost_bps,
            sizing=args.sizing, target_vol=args.target_vol, risk_fraction=args.risk_fraction, atr=atr,
        )
        navs[name] = nav
        all_trades.extend({"strategy": name, **trade} for trade in trades)
        metrics.append({"strategy": name, **summarize(nav, trades, blocked, expanded=args.expanded_metrics)})

    hold = candles.loc[start:end, "close"]
    hold_entry = candles.open.at[start]
    hold_nav = 100 * (1 + net_return(hold_entry, hold, args.cost_bps))
    navs["buy_hold"] = hold_nav
    buy_hold = {
        "strategy": "buy_hold", "decision": start - pd.Timedelta(days=1), "entry": start, "exit": end,
        "entry_price": hold_entry, "exit_price": hold.iloc[-1], "reason": "time",
        "net_return_pct": hold_nav.iloc[-1] - 100, "action": "buy_hold", "gain": hold_nav.iloc[-1] - 100,
    }
    all_trades.append(buy_hold)
    metrics.append({"strategy": "buy_hold", **summarize(hold_nav, [buy_hold], 0, expanded=args.expanded_metrics)})

    equity = pd.DataFrame(navs).rename_axis("candle_date_utc")
    metrics = pd.DataFrame(metrics)
    example_day = decisions.iloc[-1]
    example = test.loc[test.decision.eq(example_day), ["action", "entry", "exit", "net_return_pct", "reason"]].copy()
    metadata = {
        "source": "Coinbase Exchange LINK-USD daily OHLCV",
        "price_start": str(candles.index[0].date()), "price_end": str(end.date()),
        "first_test_entry": str(start.date()), "last_test_entry": str(test.entry.max().date()),
        "test_decisions": len(decisions), "horizon_days": HOLD_DAYS, "cost_bps_per_side": args.cost_bps,
        "ambiguous_candidates": int(test.reason.eq("both_stop_first").sum()),
    }
    (args.output / "link-actions-run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    action_values.to_csv(args.output / "link-actions-predictions.csv", index=False, float_format="%.10g")
    pd.DataFrame(all_trades).to_csv(args.output / "link-actions-trades.csv", index=False, float_format="%.10g")
    metrics.to_csv(args.output / "link-actions-metrics.csv", index=False, float_format="%.10g")
    equity.to_csv(args.output / "link-actions-equity.csv", float_format="%.10g")
    from link_trade_report import render
    render(metrics, equity, example, metadata, args.output / "link-actions.html")
    print(metrics.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
