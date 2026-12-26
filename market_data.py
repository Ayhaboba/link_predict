"""Load matching Coin Metrics end-of-day USD reference prices."""
from io import BytesIO
from pathlib import Path
from time import sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

ARCHIVE_COMMIT = "f1a36afb962731c387bb03982758ab0103063da5"
ARCHIVE = f"https://raw.githubusercontent.com/coinmetrics/data/{ARCHIVE_COMMIT}/csv"
LAST_CLOSE = "2026-12-21"
WINDOW = 14
REGIME_WINDOW = 20
REGIME_THRESHOLD = 0.05
CHANNELS = ["btc", "link"]  # The causal variate mixer needs BTC before the LINK output.


def download(url: str, destination: Path) -> None:
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "link-predict-research/1.0"})
            with urlopen(request, timeout=60) as response:
                payload = response.read()
            temporary = destination.with_suffix(".tmp")
            temporary.write_bytes(payload)
            temporary.replace(destination)
            return
        except OSError:
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def load_archive(cache: Path, symbol: str) -> pd.Series:
    path = cache / f"coinmetrics-{symbol}.csv"
    download(f"{ARCHIVE}/{symbol}.csv", path)
    archive = pd.read_csv(path, usecols=["time", "PriceUSD"], parse_dates=["time"])
    return archive.set_index("time")["PriceUSD"].dropna().sort_index()


def _append_bundled_tail(old: pd.DataFrame) -> pd.DataFrame:
    tail = pd.read_csv(Path(__file__).parent / "data" / "coinmetrics-tail.csv")
    tail = tail.loc[tail["asset"].isin(old.columns)].copy()
    tail["time"] = pd.to_datetime(tail["time"], utc=True).dt.tz_localize(None)
    tail = tail.pivot(index="time", columns="asset", values="PriceUSD")[old.columns].dropna()
    shared_dates = old.index.intersection(tail.index)
    if len(shared_dates) < 14:
        raise ValueError(f"Only {len(shared_dates)} overlap dates to verify Coin Metrics data")
    np.testing.assert_allclose(old.loc[shared_dates], tail.loc[shared_dates], rtol=1e-8)
    prices = pd.concat([old, tail.loc[tail.index > old.index.max()]])
    prices = prices.sort_index().loc[:LAST_CLOSE]
    if prices.index[-1] != pd.Timestamp(LAST_CLOSE) or not prices.index.is_unique:
        raise ValueError("Unexpected coverage or duplicate price dates")
    if not (np.isfinite(prices.to_numpy()) & (prices.to_numpy() > 0)).all():
        raise ValueError("Prices must be finite and positive")
    return prices.rename_axis("candle_date_utc")


def load_prices(cache: Path) -> pd.DataFrame:
    archives = {symbol: load_archive(cache, symbol) for symbol in CHANNELS}
    return _append_bundled_tail(pd.DataFrame(archives).dropna())


def load_link_prices(cache: Path) -> pd.Series:
    return _append_bundled_tail(load_archive(cache, "link").to_frame("link"))["link"]


def append_current_link_closes(prices: pd.Series, last_closed_day: pd.Timestamp) -> pd.Series:
    if last_closed_day <= prices.index[-1]:
        return prices
    requested = pd.date_range(prices.index[-1] + pd.Timedelta(days=1), last_closed_day,
                              name=prices.index.name)
    endpoint = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
    query = urlencode({
        "assets": "link", "metrics": "PriceUSD", "frequency": "1d",
        "start_time": requested[0].date().isoformat(),
        "end_time": requested[-1].date().isoformat(), "page_size": 10000, "format": "csv",
    })
    request = Request(f"{endpoint}?{query}", headers={"User-Agent": "link-markov-research/1.0"})
    with urlopen(request, timeout=60) as response:
        rows = pd.read_csv(BytesIO(response.read()))
    rows = rows.loc[rows.asset.eq("link")]
    dates = pd.to_datetime(rows["time"], utc=True).dt.tz_localize(None)
    values = pd.Series(rows["PriceUSD"].to_numpy(), index=dates, name=prices.name)
    fresh = values.reindex(requested)
    if not (np.isfinite(fresh.to_numpy()) & (fresh.to_numpy() > 0)).all():
        raise ValueError(f"Coin Metrics has not returned every completed LINK close through {last_closed_day.date()}")
    return pd.concat([prices, fresh.rename(prices.name)])


def build_examples(prices: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    # Reindex before differencing. A missing close invalidates adjacent returns and windows.
    log_returns = np.log(prices[CHANNELS].asfreq("D")).diff() * 10_000
    windows = np.lib.stride_tricks.sliding_window_view(
        log_returns.to_numpy()[:-1], WINDOW, axis=0
    ).transpose(0, 2, 1)
    target_dates = log_returns.index[WINDOW:]
    actual = log_returns.loc[target_dates, "link"].to_numpy()
    valid = np.isfinite(windows).all(axis=(1, 2)) & np.isfinite(actual)
    dates = pd.DataFrame({
        "forecast_candle_date": target_dates[valid] - pd.Timedelta(days=1),
        "target_candle_date": target_dates[valid],
        "actual_bps": actual[valid],
    })
    return dates, windows[valid]


def btc_regime(
    btc_closes: pd.Series,
    *,
    threshold_mode: str = "fixed",
    percentile_window: int = 365,
    lower_q: float = 0.05,
    upper_q: float = 0.95,
) -> pd.Series:
    """Classify each completed close using the preceding 20 realized daily returns.

    The default ``threshold_mode="fixed"`` keeps the published ±5% cuts.
    ``threshold_mode="percentile"`` replaces those cuts with causal trailing
    quantiles of the same 20-day log-sum.
    """
    daily_changes = np.log(btc_closes.asfreq("D")).diff()
    trailing = daily_changes.rolling(REGIME_WINDOW).sum()
    if threshold_mode == "percentile":
        from quant.regime import percentile_regime

        regime = percentile_regime(
            trailing, window=percentile_window, lower_q=lower_q, upper_q=upper_q
        )
        return regime.rename("btc_regime")
    if threshold_mode != "fixed":
        raise ValueError(f"Unknown threshold_mode: {threshold_mode}")
    regime = pd.Series(0, index=trailing.index, name="btc_regime", dtype="Int8")
    # Tolerance keeps exact ±5% closes on the correct side after taking logarithms.
    regime.loc[trailing.ge(np.log1p(REGIME_THRESHOLD) - 1e-12)] = 1
    regime.loc[trailing.le(np.log1p(-REGIME_THRESHOLD) + 1e-12)] = -1
    return regime.where(trailing.notna())
