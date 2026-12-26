"""Evaluate GARCH(1,1)-t volatility forecasts against rolling and EWMA baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from garch_features import compute_garch_volatility
from market_data import load_prices

HORIZON = 1
MIN_OBS = 252
EWMA_LAMBDA = 0.94
ROLLING_WINDOW = 20


def realized_proxy(returns: pd.Series) -> pd.Series:
    """Next-day squared return as the realized variance proxy."""
    return returns.shift(-1) ** 2


def rolling_vol(returns: pd.Series, window: int = ROLLING_WINDOW) -> pd.Series:
    return returns.rolling(window, min_periods=window).std(ddof=0)


def ewma_vol(returns: pd.Series, decay: float = EWMA_LAMBDA) -> pd.Series:
    variance = returns.pow(2).ewm(alpha=1 - decay, adjust=False).mean()
    return np.sqrt(variance)


def qlike(realized_var: np.ndarray, forecast_var: np.ndarray) -> float:
    mask = np.isfinite(realized_var) & np.isfinite(forecast_var) & (forecast_var > 0) & (realized_var >= 0)
    if not mask.any():
        return np.nan
    ratio = realized_var[mask] / forecast_var[mask]
    return float(np.mean(ratio - np.log(ratio) - 1))


def r_squared(realized_var: np.ndarray, forecast_var: np.ndarray) -> float:
    mask = np.isfinite(realized_var) & np.isfinite(forecast_var)
    if mask.sum() < 3:
        return np.nan
    y = realized_var[mask]
    yhat = forecast_var[mask]
    denom = np.sum((y - y.mean()) ** 2)
    if denom == 0:
        return np.nan
    return float(1 - np.sum((y - yhat) ** 2) / denom)


def score_forecasts(realized_var: pd.Series, forecast_vol: pd.Series) -> dict[str, float]:
    aligned = pd.concat([realized_var.rename("rv"), forecast_vol.rename("vol")], axis=1).dropna()
    realized = aligned["rv"].to_numpy()
    forecast_var = aligned["vol"].to_numpy() ** 2
    mse = float(np.mean((realized - forecast_var) ** 2)) if len(aligned) else np.nan
    return {
        "n": int(len(aligned)),
        "mse": mse,
        "qlike": qlike(realized, forecast_var),
        "r2": r_squared(realized, forecast_var),
        "start": str(aligned.index.min().date()) if len(aligned) else None,
        "end": str(aligned.index.max().date()) if len(aligned) else None,
    }


def evaluate_asset(prices: pd.Series, *, refit_every: int, min_obs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    returns = np.log(prices.asfreq("D")).diff()
    garch = compute_garch_volatility(
        returns, horizon=HORIZON, min_obs=min_obs, refit_every=refit_every, dist="t", scale=100.0
    )
    forecasts = pd.DataFrame({
        "return": returns,
        "realized_var_next": realized_proxy(returns),
        "garch_vol": garch,
        "rolling_vol": rolling_vol(returns),
        "ewma_vol": ewma_vol(returns),
    })
    rows = []
    for name in ("garch_vol", "rolling_vol", "ewma_vol"):
        rows.append({"model": name, **score_forecasts(forecasts["realized_var_next"], forecasts[name])})
    return forecasts, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("results/garch"))
    parser.add_argument("--refit-every", type=int, default=1)
    parser.add_argument("--min-obs", type=int, default=MIN_OBS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prices = load_prices(args.cache)
    metrics = []
    forecasts = []
    for asset in ("link", "btc"):
        asset_forecasts, asset_metrics = evaluate_asset(
            prices[asset], refit_every=args.refit_every, min_obs=args.min_obs
        )
        forecasts.append(asset_forecasts.assign(asset=asset).rename_axis("candle_date_utc"))
        metrics.append(asset_metrics.assign(asset=asset))
    forecast_table = pd.concat(forecasts)
    metric_table = pd.concat(metrics, ignore_index=True)
    metadata = {
        "source": "Coin Metrics PriceUSD (daily UTC close)",
        "prices_start": str(prices.index[0].date()),
        "prices_end": str(prices.index[-1].date()),
        "prices_days": int(len(prices)),
        "return": "daily log return",
        "horizon": HORIZON,
        "min_obs": args.min_obs,
        "refit_every": args.refit_every,
        "dist": "t",
        "rolling_window": ROLLING_WINDOW,
        "ewma_lambda": EWMA_LAMBDA,
        "realized_proxy": "next-day squared log return",
    }
    forecast_table.to_csv(args.output / "garch-forecasts.csv", float_format="%.10g")
    metric_table.to_csv(args.output / "garch-metrics.csv", index=False, float_format="%.10g")
    (args.output / "garch-run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metric_table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
