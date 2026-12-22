"""Fetch 7-day weather forecast from Open-Meteo (free, no API key).

Using forecasted future meteorology (wind speed, humidity, precipitation, temperature)
as known covariates for t+1..t+7 is one of the highest-impact upgrades for real-world
air quality forecasting, because future weather drives dispersion and rain washout.
"""

from __future__ import annotations

import pandas as pd
import requests

from src.config import HANOI_LAT, HANOI_LON, OPEN_METEO_WEATHER_FORECAST_URL, OUTPUTS_DIR, TIMEZONE


def fetch_7day_weather_forecast() -> pd.DataFrame:
    """Download next 7 days daily weather forecast for Hanoi from Open-Meteo."""
    params = {
        "latitude": HANOI_LAT,
        "longitude": HANOI_LON,
        "daily": ",".join(
            [
                "temperature_2m_mean",
                "temperature_2m_max",
                "temperature_2m_min",
                "precipitation_sum",
                "wind_speed_10m_max",
                "wind_direction_10m_dominant",
            ]
        ),
        "timezone": TIMEZONE,
        "forecast_days": 7,
    }
    resp = requests.get(OPEN_METEO_WEATHER_FORECAST_URL, params=params, timeout=20)
    resp.raise_for_status()
    df = pd.DataFrame(resp.json()["daily"])
    df = df.rename(columns={"time": "date"})
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUTS_DIR / "weather_forecast_7days.csv", index=False)
    return df


if __name__ == "__main__":
    print(fetch_7day_weather_forecast().to_string(index=False))
