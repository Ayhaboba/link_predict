"""Fetch, normalize and aggregate RJTT ASOS/METAR observations."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from time import sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

STATION = "RJTT"
ASOS = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
USER_AGENT = "RJTT-temperature-research/1.0 (personal research)"
FIELDS = (
    "tmpf", "dwpf", "relh", "drct", "sknt", "gust", "mslp", "alti", "vsby",
    "skyc1", "skyc2", "skyc3", "skyc4", "metar",
)
CLOUD_MAP = {
    "CLR": 0.0, "SKC": 0.0, "CAVOK": 0.0, "NSC": 0.0, "NCD": 0.0,
    "FEW": 0.25, "SCT": 0.5, "BKN": 0.75, "OVC": 1.0, "VV": 1.0,
}
DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_DIR = DATA_DIR / "raw"
DAILY_PATH = DATA_DIR / "rjtt-daily.csv"


def fahrenheit_to_celsius(values: pd.Series) -> pd.Series:
    return (pd.to_numeric(values, errors="coerce") - 32.0) * 5.0 / 9.0


def cloud_fraction(code) -> float:
    if pd.isna(code):
        return np.nan
    text = str(code).strip().upper()
    if not text:
        return np.nan
    if text.startswith("VV"):
        return 1.0
    return CLOUD_MAP.get(text, np.nan)


def parse_tgroup(metar) -> tuple[float, float]:
    if pd.isna(metar):
        return np.nan, np.nan
    match = pd.Series([str(metar)]).str.extract(r"T(\d{8})", expand=True).iloc[0]
    if match.isna().any():
        return np.nan, np.nan
    digits = match.iloc[0]
    temp = int(digits[1:4]) / 10.0
    dew = int(digits[5:8]) / 10.0
    if digits[0] == "1":
        temp = -temp
    if digits[4] == "1":
        dew = -dew
    return temp, dew


def parse_qnh_hpa(metar) -> float:
    if pd.isna(metar):
        return np.nan
    text = str(metar)
    q = pd.Series([text]).str.extract(r"\sQ(\d{4})", expand=False).iloc[0]
    if pd.notna(q):
        return float(q)
    a = pd.Series([text]).str.extract(r"\sA(\d{4})", expand=False).iloc[0]
    if pd.notna(a):
        return float(a) / 100.0 * 33.8638866667
    return np.nan


def asos_url(start: pd.Timestamp, end: pd.Timestamp) -> str:
    query = [
        ("station", STATION),
        *[("data", field) for field in FIELDS],
        ("year1", start.year), ("month1", start.month), ("day1", start.day),
        ("year2", end.year), ("month2", end.month), ("day2", end.day),
        ("tz", "Asia/Tokyo"), ("format", "onlycomma"), ("latlon", "yes"),
        ("elev", "yes"), ("missing", "empty"), ("trace", "T"), ("direct", "yes"),
    ]
    return f"{ASOS}?{urlencode(query)}"


def download_year(year: int, destination: Path, pause: float = 1.5) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 100:
        return destination
    start = pd.Timestamp(year=year, month=1, day=1)
    end = pd.Timestamp(year=year + 1, month=1, day=1)
    url = asos_url(start, end)
    last_error = None
    for attempt in range(5):
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=120) as response:
                payload = response.read()
            if b"station" not in payload[:200] and b"RJTT" not in payload[:400]:
                raise ValueError(f"Unexpected ASOS payload for {year}")
            destination.write_bytes(payload)
            sleep(pause)
            return destination
        except Exception as error:
            last_error = error
            sleep(2 ** attempt)
    raise RuntimeError(f"Failed to download RJTT {year}: {last_error}")


def load_raw_observations(start_year: int = 2016, end_year: int = 2026) -> pd.DataFrame:
    frames = []
    for year in range(start_year, end_year + 1):
        path = download_year(year, RAW_DIR / f"rjtt-asos-{year}.csv")
        frame = pd.read_csv(path, na_values=["", "M", "null"])
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    raw["valid"] = pd.to_datetime(raw["valid"])
    raw = raw.drop_duplicates(["station", "valid"]).sort_values("valid")
    return raw.reset_index(drop=True)


def normalize_observations(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["temp_c"] = fahrenheit_to_celsius(frame["tmpf"])
    frame["dewpoint_c"] = fahrenheit_to_celsius(frame["dwpf"])
    direction = pd.to_numeric(frame["drct"], errors="coerce")
    radians = np.deg2rad(direction)
    frame["wind_sin"] = np.sin(radians)
    frame["wind_cos"] = np.cos(radians)
    clouds = pd.concat(
        [frame[column].map(cloud_fraction) for column in ("skyc1", "skyc2", "skyc3", "skyc4")],
        axis=1,
    )
    frame["cloud_frac"] = clouds.max(axis=1, skipna=True)
    tgroup = frame["metar"].map(parse_tgroup)
    frame["tgroup_temp_c"] = [item[0] for item in tgroup]
    frame["tgroup_dew_c"] = [item[1] for item in tgroup]
    mslp = pd.to_numeric(frame["mslp"], errors="coerce") if "mslp" in frame else pd.Series(np.nan, index=frame.index)
    qnh = frame["metar"].map(parse_qnh_hpa) if "metar" in frame else pd.Series(np.nan, index=frame.index)
    alti = (
        pd.to_numeric(frame["alti"], errors="coerce") * 33.8638866667
        if "alti" in frame else pd.Series(np.nan, index=frame.index)
    )
    frame["pressure_hpa"] = mslp.fillna(qnh).fillna(alti)
    frame["mslp_hpa"] = mslp
    return frame


def aggregate_daily(observations: pd.DataFrame) -> pd.DataFrame:
    frame = observations.set_index("valid").sort_index()
    grouped = frame.resample("D")
    daily = pd.DataFrame({
        "tmax": grouped["temp_c"].max(),
        "tmin": grouped["temp_c"].min(),
        "tmean": grouped["temp_c"].mean(),
        "n_obs": grouped["temp_c"].count(),
        "dewpoint_c": grouped["dewpoint_c"].mean(),
        "rh": grouped["relh"].mean(),
        "wind_kt": grouped["sknt"].mean(),
        "gust_kt": grouped["gust"].max(),
        "pressure": grouped["pressure_hpa"].mean(),
        "mslp": grouped["mslp_hpa"].mean(),
        "cloud_cover": grouped["cloud_frac"].mean(),
        "wind_sin": grouped["wind_sin"].mean(),
        "wind_cos": grouped["wind_cos"].mean(),
        "tgroup_tmax": grouped["tgroup_temp_c"].max(),
        "tgroup_tmin": grouped["tgroup_temp_c"].min(),
        "tgroup_n": grouped["tgroup_temp_c"].count(),
    })
    daily = daily.asfreq("D")
    daily.index.name = "date"
    return daily


def coverage_report(observations: pd.DataFrame, daily: pd.DataFrame) -> dict:
    return {
        "hourly_rows": int(len(observations)),
        "hourly_start": str(observations["valid"].min()),
        "hourly_end": str(observations["valid"].max()),
        "tgroup_hourly_coverage": float(observations["tgroup_temp_c"].notna().mean()),
        "mslp_hourly_coverage": float(pd.to_numeric(observations["mslp"], errors="coerce").notna().mean()),
        "pressure_hourly_coverage": float(observations["pressure_hpa"].notna().mean()),
        "daily_rows": int(len(daily)),
        "daily_start": str(daily.index.min().date()),
        "daily_end": str(daily.index.max().date()),
        "daily_tmax_coverage": float(daily["tmax"].notna().mean()),
        "tgroup_daily_coverage": float(daily["tgroup_tmax"].notna().mean()),
        "mslp_daily_coverage": float(daily["mslp"].notna().mean()),
        "pressure_daily_coverage": float(daily["pressure"].notna().mean()),
    }


def build_daily_dataset(start_year: int = 2016, end_year: int = 2026, refresh: bool = False) -> tuple[pd.DataFrame, dict]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw_observations(start_year, end_year)
    observations = normalize_observations(raw)
    daily = aggregate_daily(observations)
    daily.to_csv(DAILY_PATH, float_format="%.4f")
    report = coverage_report(observations, daily)
    report["start_year"] = start_year
    report["end_year"] = end_year
    return daily, report


def load_daily(path: Path = DAILY_PATH) -> pd.DataFrame:
    daily = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    return daily.asfreq("D")
