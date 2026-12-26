"""Optional causal research helpers that sit beside the published LINK experiments."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from market_data import load_prices
from quant.causality import truncate_tail
from quant.cointegration import engle_granger, rolling_spread_features, spread_trading_signals
from quant.degradation import monitor_degradation
from quant.kalman import local_linear_trend_tstat
from quant.metrics import expanded_trade_metrics
from quant.portfolio import combine_strategies
from quant.regime import apply_hysteresis, regime_feature_frame
from quant.validation import markov_filter_benchmark, tail_truncation_check


def build_research_frame(prices: pd.DataFrame) -> pd.DataFrame:
    features = regime_feature_frame(prices["link"])
    kalman = local_linear_trend_tstat(prices["link"])
    spread = rolling_spread_features(prices["link"], prices["btc"])
    hysteresis = apply_hysteresis(
        prices["link"].pct_change(fill_method=None).mul(100).rolling(20).sum(),
        entry_high=6.0, exit_high=4.0, entry_low=-6.0, exit_low=-4.0, min_duration=5,
    )
    frame = features.join(kalman).join(spread).join(hysteresis.rename("regime_hysteresis"))
    signals = spread_trading_signals(spread["spread_z"], spread["half_life"])
    return frame.join(signals[["position", "reason"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("results/quant"))
    parser.add_argument("--markov-trials", type=int, default=1000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prices = load_prices(args.cache)
    frame = build_research_frame(prices)
    cutoff = prices.index[-40]
    tail_truncation_check(lambda data: build_research_frame(data), prices, cutoff)
    truncated = build_research_frame(truncate_tail(prices, cutoff))
    if not frame.loc[:cutoff, "kaufman_er_20"].equals(truncated["kaufman_er_20"]):
        raise AssertionError("Tail truncation changed a causal feature")

    eg = engle_granger(prices["link"], prices["btc"])
    residual = eg.pop("residual")
    candidate = frame["regime_percentile"].eq(1).fillna(False).astype(int)
    link_returns = prices["link"].pct_change(fill_method=None).reindex(candidate.index)
    benchmark = markov_filter_benchmark(candidate, link_returns.fillna(0), n_trials=args.markov_trials)
    benchmark.pop("null_metrics")
    trades = link_returns.loc[candidate.eq(1)].dropna()
    metrics = expanded_trade_metrics(trades.to_numpy())
    monitor = monitor_degradation(trades.to_numpy(), n_boot=200)
    streams = pd.DataFrame({
        "link": prices["link"].pct_change(fill_method=None),
        "btc": prices["btc"].pct_change(fill_method=None),
        "spread": residual.reindex(prices.index).diff(),
    }).dropna()
    combined = combine_strategies(streams)
    def numeric(value):
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, np.integer)):
            return int(value)
        if isinstance(value, (float, np.floating)):
            number = float(value)
            return None if not np.isfinite(number) else number
        return value

    latest = {
        "price_end": str(prices.index[-1].date()),
        "engle_granger": {key: numeric(value) for key, value in eg.items() if key != "critical_values"},
        "engle_granger_critical_values": eg["critical_values"],
        "markov_filter": {key: numeric(value) for key, value in benchmark.items()},
        "trade_metrics": {key: numeric(value) for key, value in metrics.items()},
        "cusum": monitor["returns"]["cusum"],
        "portfolio_last_weights": {
            method: combined["weights"][method].dropna().iloc[-1].to_dict()
            for method in combined["weights"]
        },
    }
    frame.to_csv(args.output / "link-quant-features.csv", float_format="%.10g")
    combined["portfolio_returns"].to_csv(args.output / "link-quant-portfolio.csv", float_format="%.10g")
    (args.output / "link-quant-latest.json").write_text(json.dumps(latest, indent=2, default=str) + "\n")
    print(json.dumps({key: latest[key] for key in ("engle_granger", "markov_filter", "trade_metrics")}, indent=2))


if __name__ == "__main__":
    main()
