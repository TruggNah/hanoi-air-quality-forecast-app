"""Fetch historical Hanoi air quality and weather data from Open-Meteo APIs.

Both Open-Meteo endpoints are FREE and require NO API key:
  - Air Quality: https://air-quality-api.open-meteo.com/v1/air-quality
  - Weather Archive: https://archive-api.open-meteo.com/v1/archive

If no internet is available (or --synthetic is passed), generates a realistic
Hanoi hourly dataset preserving seasonality, monsoon rain washout, and diurnal
traffic peaks so the full pipeline can run offline for testing/demo.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

from src.config import (
    AIR_QUALITY_VARS,
    HANOI_LAT,
    HANOI_LON,
    OPEN_METEO_AIR_QUALITY_URL,
    OPEN_METEO_WEATHER_ARCHIVE_URL,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TIMEZONE,
    WEATHER_VARS,
)


def _fetch_open_meteo(url: str, params: dict, timeout: int = 30) -> pd.DataFrame:
    resp = requests.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise ValueError(f"Unexpected API response from {url}")
    df = pd.DataFrame(hourly)
    df["timestamp"] = pd.to_datetime(df["time"])
    df = df.drop(columns=["time"]).sort_values("timestamp").reset_index(drop=True)
    return df


def fetch_real_data(
    start_date: str,
    end_date: str,
    output_path: Path = RAW_DATA_PATH,
) -> pd.DataFrame:
    """Download and merge hourly air quality + weather data for Hanoi."""
    aq_params = {
        "latitude": HANOI_LAT,
        "longitude": HANOI_LON,
        "hourly": ",".join(AIR_QUALITY_VARS),
        "start_date": start_date,
        "end_date": end_date,
        "timezone": TIMEZONE,
    }
    weather_vars_safe = [v for v in WEATHER_VARS if v != "boundary_layer_height"]
    wx_params = {
        "latitude": HANOI_LAT,
        "longitude": HANOI_LON,
        "hourly": ",".join(weather_vars_safe),
        "start_date": start_date,
        "end_date": end_date,
        "timezone": TIMEZONE,
    }

    print(f"[fetch] Downloading Open-Meteo Air Quality ({start_date} -> {end_date})...")
    aq_df = _fetch_open_meteo(OPEN_METEO_AIR_QUALITY_URL, aq_params)
    print(f"[fetch] Downloading Open-Meteo Weather Archive ({start_date} -> {end_date})...")
    wx_df = _fetch_open_meteo(OPEN_METEO_WEATHER_ARCHIVE_URL, wx_params)

    merged = pd.merge(aq_df, wx_df, on="timestamp", how="inner")
    merged = merged.sort_values("timestamp").reset_index(drop=True)

    # Interpolate small gaps safely
    num_cols = [c for c in merged.columns if c != "timestamp"]
    merged[num_cols] = merged[num_cols].interpolate(method="linear", limit=6).bfill().ffill()
    merged["data_source"] = "open-meteo-real"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)
    print(f"[fetch] Saved {len(merged):,} REAL hourly rows -> {output_path}")
    return merged


def generate_synthetic_data(
    days: int = 730,
    end_date: Optional[date] = None,
    output_path: Path = RAW_DATA_PATH,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Generate realistic synthetic hourly Hanoi air quality + weather data."""
    rng = np.random.default_rng(seed)
    end_dt = end_date or date.today()
    start_dt = end_dt - timedelta(days=days - 1)
    ts = pd.date_range(
        start=pd.Timestamp(start_dt),
        end=pd.Timestamp(end_dt) + pd.Timedelta(hours=23),
        freq="h",
    )
    n = len(ts)
    doy = ts.dayofyear.to_numpy()
    hour = ts.hour.to_numpy()
    dow = ts.dayofweek.to_numpy()

    # Hanoi climate seasonality
    seasonal_temp = 24.0 - 7.5 * np.cos(2 * np.pi * (doy - 20) / 365.0)
    diurnal_temp = 3.5 * np.sin(2 * np.pi * (hour - 9) / 24.0)
    temperature_2m = np.clip(seasonal_temp + diurnal_temp + rng.normal(0, 1.8, n), 7, 41)

    seasonal_hum = 76.0 + 10.0 * np.sin(2 * np.pi * (doy - 50) / 365.0)
    diurnal_hum = -9.0 * np.sin(2 * np.pi * (hour - 9) / 24.0)
    relative_humidity_2m = np.clip(seasonal_hum + diurnal_hum + rng.normal(0, 5.5, n), 32, 99)

    # Monsoon rain probability peaks Jun-Aug
    rain_prob = np.clip(0.06 + 0.16 * np.exp(-((doy - 205) / 65.0) ** 2), 0.02, 0.28)
    is_raining = rng.random(n) < rain_prob
    precipitation = np.where(is_raining, rng.gamma(1.5, 2.2, n), 0.0)

    # Wind speed (calm winter nights trap pollutants)
    wind_base = 2.8 + 1.2 * np.sin(2 * np.pi * (doy - 100) / 365.0)
    wind_speed_10m = np.clip(wind_base + rng.gamma(2.0, 0.7, n) - 0.8, 0.3, 14.0)
    # Winter NE monsoon (~45 deg) vs Summer SE monsoon (~145 deg)
    wind_dir_base = 95.0 - 50.0 * np.cos(2 * np.pi * (doy - 15) / 365.0)
    wind_direction_10m = (wind_dir_base + rng.normal(0, 35, n)) % 360.0

    surface_pressure = (
        1012.0 + 7.5 * np.cos(2 * np.pi * (doy - 15) / 365.0) + rng.normal(0, 2.2, n)
    )

    # PM2.5 AR(1) + seasonality + diurnal traffic + weather effects
    winter_factor = 1.0 + 0.85 * np.cos(2 * np.pi * (doy - 15) / 365.0)  # High Dec-Jan
    traffic_factor = (
        1.0
        + 0.22 * np.exp(-((hour - 8) / 2.2) ** 2)
        + 0.28 * np.exp(-((hour - 19) / 2.5) ** 2)
    )
    weekend_factor = np.where(dow >= 5, 0.90, 1.0)
    equilibrium_pm25 = (
        34.0 * winter_factor * traffic_factor * weekend_factor
        - 2.6 * wind_speed_10m
        + 0.14 * (relative_humidity_2m - 70.0)
        - 3.5 * np.log1p(precipitation)
    )
    equilibrium_pm25 = np.clip(equilibrium_pm25, 8.0, 210.0)

    # Smooth AR(1) persistence so lag features carry strong realistic signal
    pm2_5 = np.zeros(n)
    pm2_5[0] = equilibrium_pm25[0]
    noise = rng.normal(0, 4.5, n)
    for i in range(1, n):
        pm2_5[i] = 0.86 * pm2_5[i - 1] + 0.14 * equilibrium_pm25[i] + noise[i]
    pm2_5 = np.clip(pm2_5, 5.0, 280.0)

    # Multi-day winter pollution episodes
    for start_idx in rng.choice(np.arange(0, n - 72), size=max(1, days // 35), replace=False):
        if ts[start_idx].month in (10, 11, 12, 1, 2, 3):
            bump = rng.uniform(25, 65) * np.hanning(72)
            pm2_5[start_idx : start_idx + 72] += bump

    pm2_5 = np.clip(pm2_5, 5.0, 320.0)
    pm10 = np.clip(pm2_5 * rng.uniform(1.35, 1.75, n) + rng.normal(0, 3, n), pm2_5, 450.0)
    nitrogen_dioxide = np.clip(0.55 * pm2_5 + 14 * traffic_factor + rng.normal(0, 4, n), 5, 180)
    carbon_monoxide = np.clip(10.5 * pm2_5 + 220 * traffic_factor + rng.normal(0, 60, n), 150, 4000)
    sulphur_dioxide = np.clip(0.22 * pm2_5 + rng.normal(0, 2.5, n), 2, 80)
    ozone = np.clip(
        42.0 + 28.0 * np.sin(2 * np.pi * (hour - 9) / 24.0) - 0.12 * pm2_5 + rng.normal(0, 6, n),
        6,
        160,
    )

    df = pd.DataFrame(
        {
            "timestamp": ts,
            "pm2_5": np.round(pm2_5, 2),
            "pm10": np.round(pm10, 2),
            "carbon_monoxide": np.round(carbon_monoxide, 1),
            "nitrogen_dioxide": np.round(nitrogen_dioxide, 2),
            "sulphur_dioxide": np.round(sulphur_dioxide, 2),
            "ozone": np.round(ozone, 2),
            "temperature_2m": np.round(temperature_2m, 2),
            "relative_humidity_2m": np.round(relative_humidity_2m, 2),
            "precipitation": np.round(precipitation, 2),
            "surface_pressure": np.round(surface_pressure, 2),
            "wind_speed_10m": np.round(wind_speed_10m, 2),
            "wind_direction_10m": np.round(wind_direction_10m, 1),
            "data_source": "synthetic-demo",
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[fetch] Saved {len(df):,} SYNTHETIC demo hourly rows -> {output_path}")
    return df


def load_or_fetch_data(
    days: int = 730,
    synthetic: bool = False,
    allow_fallback: bool = True,
    output_path: Path = RAW_DATA_PATH,
) -> pd.DataFrame:
    """Fetch real Open-Meteo data, optionally falling back to synthetic demo data."""
    if synthetic:
        return generate_synthetic_data(days=days, output_path=output_path)

    end_dt = date.today() - timedelta(days=2)  # Archive API lags ~1-2 days
    start_dt = end_dt - timedelta(days=days - 1)
    try:
        return fetch_real_data(start_dt.isoformat(), end_dt.isoformat(), output_path=output_path)
    except Exception as exc:
        if not allow_fallback:
            raise
        print(f"[fetch] Warning: Could not download live Open-Meteo data ({exc}).")
        print("[fetch] Falling back to realistic synthetic Hanoi dataset for demo run.")
        return generate_synthetic_data(days=days, output_path=output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Hanoi air quality & weather data.")
    parser.add_argument("--days", type=int, default=730, help="Number of historical days.")
    parser.add_argument("--synthetic", action="store_true", help="Generate offline demo data.")
    parser.add_argument("--no-fallback", action="store_true", help="Fail if API is unreachable.")
    args = parser.parse_args()
    load_or_fetch_data(
        days=args.days,
        synthetic=args.synthetic,
        allow_fallback=not args.no_fallback,
    )


if __name__ == "__main__":
    main()
