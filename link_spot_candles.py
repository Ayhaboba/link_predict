"""Public Coinbase Exchange hourly or daily candles for spot LINK-USD."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from market_data import download

PRODUCT = "LINK-USD"
URL = f"https://api.exchange.coinbase.com/products/{PRODUCT}/candles"
FIRST_REQUEST = "2019-06-01"
LAST_COMPLETE = "2026-12-21"
FIELDS = ["time", "low", "high", "open", "close", "volume"]


def _window(cache: Path, start: pd.Timestamp, stop: pd.Timestamp) -> pd.DataFrame:
    query = urlencode({
        "start": start.strftime("%Y-%m-%dT00:00:00Z"),
        "end": stop.strftime("%Y-%m-%dT00:00:00Z"),
        "granularity": 86400,
    })
    path = cache / f"coinbase-link-usd-1d-{start.date()}-{stop.date()}.json"
    download(f"{URL}?{query}", path)
    rows = pd.read_json(path)
    if rows.empty:
        return pd.DataFrame(columns=FIELDS[1:])
    rows.columns = FIELDS
    dates = pd.to_datetime(rows.pop("time"), unit="s", utc=True).dt.tz_localize(None)
    rows.index = dates
    return rows.loc[(dates >= start).to_numpy() & (dates < stop).to_numpy()]


def load_spot_candles(cache: Path) -> pd.DataFrame:
    first = pd.Timestamp(FIRST_REQUEST)
    end = pd.Timestamp(LAST_COMPLETE) + pd.Timedelta(days=1)
    if end > pd.Timestamp.now(tz="UTC").normalize().tz_localize(None):
        raise ValueError("The snapshot includes a day that has not closed in UTC")
    bounds = list(pd.date_range(first, end, freq="270D")) + [end]
    windows = list(zip(bounds[:-1], bounds[1:]))
    with ThreadPoolExecutor(max_workers=3) as pool:
        parts = list(pool.map(lambda span: _window(cache, *span), windows))
    candles = pd.concat(parts).sort_index().rename_axis("candle_date_utc")
    if candles.empty or candles.index[-1] != end - pd.Timedelta(days=1):
        raise ValueError("The final LINK-USD daily candle was unavailable")
    expected = pd.date_range(candles.index[0], candles.index[-1])
    if not candles.index.equals(expected):
        raise ValueError("Unexpected gaps or duplicate candles in LINK-USD daily history")
    if not np.isfinite(candles.to_numpy()).all():
        raise ValueError("Nonfinite LINK-USD candle values")
    if (candles.low <= 0).any() or (candles.volume < 0).any():
        raise ValueError("Invalid LINK-USD market prices or volume")
    if (candles.low > candles[["open", "close"]].min(axis=1)).any() or (
        candles.high < candles[["open", "close"]].max(axis=1)
    ).any():
        raise ValueError("Inconsistent LINK-USD candle ranges")
    return candles
