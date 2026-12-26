"""Fetch and aggregate Open-Meteo Previous Runs NWP forecasts for RJTT."""

from __future__ import annotations

import json
from pathlib import Path
from time import sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

API = "https://previous-runs-api.open-meteo.com/v1/forecast"
USER_AGENT = "RJTT-temperature-research/1.0 (personal research)"
LATITUDE = 35.5533
LONGITUDE = 139.7811
TIMEZONE = "Asia/Tokyo"
MODELS = ("jma_msm", "jma_gsm", "gfs_seamless", "ecmwf_ifs025", "icon_seamless", "ecmwf_aifs025")
HOURLY_FIELDS = (
    "temperature_2m_previous_day1",
    "temperature_2m_previous_day2",
    "cloud_cover_previous_day1",
    "cloud_cover_previous_day2",
    "wind_speed_10m_previous_day1",
    "wind_speed_10m_previous_day2",
    "wind_direction_10m_previous_day1",
    "wind_direction_10m_previous_day2",
    "pressure_msl_previous_day1",
    "pressure_msl_previous_day2",
    "dew_point_2m_previous_day1",
    "dew_point_2m_previous_day2",
)
# Previous Runs returns 24 local hours per day for these slugs.
MIN_HOURS = 20
DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_DIR = DATA_DIR / "raw" / "nwp"
DAILY_PATH = DATA_DIR / "rjtt-nwp-daily.csv"


def forecast_url(model: str, start: str, end: str) -> str:
    query = urlencode({
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "timezone": TIMEZONE,
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(HOURLY_FIELDS),
        "models": model,
    })
    return f"{API}?{query}"


def download_chunk(model: str, start: str, end: str, destination: Path, pause: float = 0.8) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 50:
        return destination
    url = forecast_url(model, start, end)
    last_error = None
    for attempt in range(5):
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=120) as response:
                payload = response.read()
            parsed = json.loads(payload.decode())
            if "hourly" not in parsed:
                raise ValueError(parsed.get("reason", "missing hourly block"))
            destination.write_bytes(payload)
            sleep(pause)
            return destination
        except Exception as error:
            last_error = error
            sleep(2 ** attempt)
    raise RuntimeError(f"Failed to download {model} {start}..{end}: {last_error}")


def load_hourly(model: str, start_year: int = 2018, end_year: int = 2026, end_date: str = "2026-12-25") -> pd.DataFrame:
    frames = []
    for year in range(start_year, end_year + 1):
        start = f"{year}-01-01"
        end = end_date if year == end_year else f"{year}-12-31"
        path = download_chunk(model, start, end, RAW_DIR / f"{model}-{year}.json")
        payload = json.loads(path.read_text())
        hourly = pd.DataFrame(payload["hourly"])
        hourly["time"] = pd.to_datetime(hourly["time"])
        hourly["model"] = model
        frames.append(hourly)
    return pd.concat(frames, ignore_index=True).drop_duplicates("time").sort_values("time")


def aggregate_daily_model(hourly: pd.DataFrame, model: str) -> pd.DataFrame:
    frame = hourly.set_index("time").sort_index()
    daily = pd.DataFrame(index=pd.DatetimeIndex(sorted(frame.index.normalize().unique()), name="date"))
    for horizon in (1, 2):
        temp = frame[f"temperature_2m_previous_day{horizon}"]
        counts = temp.groupby(temp.index.normalize()).count()
        tmax = temp.groupby(temp.index.normalize()).max()
        tmax = tmax.where(counts >= MIN_HOURS)
        daily[f"{model}_tmax_h{horizon}"] = tmax
        daily[f"{model}_n_h{horizon}"] = counts
        for field, how in (
            ("cloud_cover", "mean"),
            ("wind_speed_10m", "mean"),
            ("pressure_msl", "mean"),
            ("dew_point_2m", "mean"),
        ):
            series = frame[f"{field}_previous_day{horizon}"]
            grouped = series.groupby(series.index.normalize())
            values = grouped.mean() if how == "mean" else grouped.max()
            daily[f"{model}_{field}_h{horizon}"] = values.where(counts >= MIN_HOURS)
        direction = frame[f"wind_direction_10m_previous_day{horizon}"]
        radians = np.deg2rad(direction)
        daily[f"{model}_wind_sin_h{horizon}"] = np.sin(radians).groupby(direction.index.normalize()).mean().where(counts >= MIN_HOURS)
        daily[f"{model}_wind_cos_h{horizon}"] = np.cos(radians).groupby(direction.index.normalize()).mean().where(counts >= MIN_HOURS)
    return daily


def coverage_table(daily: pd.DataFrame) -> list[dict]:
    rows = []
    for model in MODELS:
        for horizon in (1, 2):
            column = f"{model}_tmax_h{horizon}"
            if column not in daily:
                continue
            series = daily[column].dropna()
            rows.append({
                "model": model,
                "horizon": horizon,
                "n_days": int(series.shape[0]),
                "start": str(series.index.min().date()) if len(series) else None,
                "end": str(series.index.max().date()) if len(series) else None,
                "coverage": float(daily[column].notna().mean()),
            })
    return rows


def build_nwp_daily(start_year: int = 2018, end_year: int = 2026, end_date: str = "2026-12-25") -> tuple[pd.DataFrame, list[dict]]:
    pieces = []
    for model in MODELS:
        hourly = load_hourly(model, start_year, end_year, end_date)
        pieces.append(aggregate_daily_model(hourly, model))
    daily = pd.concat(pieces, axis=1).sort_index()
    daily = daily.loc[:, ~daily.columns.duplicated()]
    daily.to_csv(DAILY_PATH, float_format="%.4f")
    return daily, coverage_table(daily)


def load_nwp_daily(path: Path = DAILY_PATH) -> pd.DataFrame:
    daily = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    return daily.asfreq("D")


def ensemble_features(nwp: pd.DataFrame, models: tuple[str, ...], horizon: int) -> pd.DataFrame:
    columns = [f"{model}_tmax_h{horizon}" for model in models]
    block = nwp[columns]
    out = block.copy()
    out[f"nwp_mean_tmax_h{horizon}"] = block.mean(axis=1, skipna=False)
    out[f"nwp_std_tmax_h{horizon}"] = block.std(axis=1, skipna=False, ddof=0)
    out[f"nwp_min_tmax_h{horizon}"] = block.min(axis=1, skipna=False)
    out[f"nwp_max_tmax_h{horizon}"] = block.max(axis=1, skipna=False)
    out[f"nwp_spread_tmax_h{horizon}"] = out[f"nwp_max_tmax_h{horizon}"] - out[f"nwp_min_tmax_h{horizon}"]
    return out


def causal_bias(forecast_on_target: pd.Series, actual_tmax: pd.Series, horizon: int) -> pd.DataFrame:
    """Bias known at origin t from realized target days <= t.

    ``forecast_on_target`` is indexed by the valid/target date. The error for
    valid date d is known only after day d closes, so the origin-t feature uses
    errors dated t and earlier, never t+h.
    """
    error = forecast_on_target - actual_tmax.reindex(forecast_on_target.index)
    # Shift so the value stored on origin t is the mean of errors realized by t.
    bias7 = error.rolling(7, min_periods=7).mean()
    bias14 = error.rolling(14, min_periods=14).mean()
    return pd.DataFrame({"nwp_bias_7d": bias7, "nwp_bias_14d": bias14})
