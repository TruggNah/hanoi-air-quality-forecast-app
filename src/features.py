"""Feature engineering for daily multi-horizon PM2.5 forecasting (t+1 .. t+7)."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from src.config import DAILY_FEATURES_PATH, FORECAST_HORIZON_DAYS, RAW_DATA_PATH, TARGET_COL


def aggregate_hourly_to_daily(hourly_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly pollutant & weather readings to daily level with wind vectors."""
    df = hourly_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.floor("D")

    # Decompose wind speed/direction into orthogonal u/v components before averaging
    rad = np.deg2rad(df["wind_direction_10m"])
    df["wind_u"] = -df["wind_speed_10m"] * np.sin(rad)
    df["wind_v"] = -df["wind_speed_10m"] * np.cos(rad)

    agg_spec = {
        "pm2_5": ["mean", "max", "min", "std"],
        "pm10": ["mean"],
        "carbon_monoxide": ["mean"],
        "nitrogen_dioxide": ["mean"],
        "sulphur_dioxide": ["mean"],
        "ozone": ["mean"],
        "temperature_2m": ["mean", "min", "max"],
        "relative_humidity_2m": ["mean"],
        "precipitation": ["sum"],
        "surface_pressure": ["mean"],
        "wind_speed_10m": ["mean"],
        "wind_u": ["mean"],
        "wind_v": ["mean"],
    }
    available_spec = {k: v for k, v in agg_spec.items() if k in df.columns}
    daily = df.groupby("date").agg(available_spec)
    daily.columns = [
        f"{col}_{stat}" if not (col == "pm2_5" and stat == "mean") else "pm2_5"
        for col, stat in daily.columns
    ]
    daily = daily.reset_index().sort_values("date").reset_index(drop=True)
    if "data_source" in df.columns:
        daily["data_source"] = df["data_source"].iloc[0]
    return daily


def build_features(
    daily_df: pd.DataFrame,
    horizon_days: int = FORECAST_HORIZON_DAYS,
    add_targets: bool = True,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Create leak-free lag, rolling, cyclical calendar, and interaction features.

    All features at row t only use observations at <= t.
    Targets target_t1 .. target_t{horizon} are pm2_5 shifted by -1 .. -horizon.
    """
    df = daily_df.copy().sort_values("date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])

    # Cyclical calendar features
    dow = df["date"].dt.dayofweek
    month = df["date"].dt.month
    doy = df["date"].dt.dayofyear
    df["is_weekend"] = (dow >= 5).astype(int)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    df["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.0)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.0)

    # Meteorological domain interactions
    if "relative_humidity_2m_mean" in df.columns and "wind_speed_10m_mean" in df.columns:
        df["stagnation_index"] = df["relative_humidity_2m_mean"] / (df["wind_speed_10m_mean"] + 1.0)
    if "temperature_2m_max" in df.columns and "temperature_2m_min" in df.columns:
        df["temp_range"] = df["temperature_2m_max"] - df["temperature_2m_min"]
    if "precipitation_sum" in df.columns:
        df["rain_sum_3d"] = df["precipitation_sum"].rolling(3, min_periods=1).sum()
        df["rain_sum_7d"] = df["precipitation_sum"].rolling(7, min_periods=1).sum()

    # Target lags & rolling statistics (using values up to t, inclusive)
    for lag in (1, 2, 3, 7, 14):
        df[f"pm2_5_lag_{lag}"] = df[TARGET_COL].shift(lag)

    df["pm2_5_diff_1"] = df[TARGET_COL] - df[TARGET_COL].shift(1)
    df["pm2_5_diff_7"] = df[TARGET_COL] - df[TARGET_COL].shift(7)

    for window in (3, 7, 14):
        df[f"pm2_5_roll_mean_{window}"] = df[TARGET_COL].rolling(window).mean()
        df[f"pm2_5_roll_std_{window}"] = df[TARGET_COL].rolling(window).std()
    df["pm2_5_roll_max_7"] = df[TARGET_COL].rolling(7).max()
    df["pm2_5_roll_min_7"] = df[TARGET_COL].rolling(7).min()

    # Weather lags and deltas
    for col in ("temperature_2m_mean", "relative_humidity_2m_mean", "wind_speed_10m_mean", "surface_pressure_mean"):
        if col in df.columns:
            df[f"{col}_lag_1"] = df[col].shift(1)
            df[f"{col}_diff_1"] = df[col] - df[col].shift(1)
            df[f"{col}_roll_mean_3"] = df[col].rolling(3).mean()

    # Pollutant ratios (source apportionment hint: combustion vs dust)
    if "pm10_mean" in df.columns:
        df["pm25_pm10_ratio"] = df[TARGET_COL] / (df["pm10_mean"] + 1e-5)

    target_cols: List[str] = []
    if add_targets:
        for h in range(1, horizon_days + 1):
            t_col = f"target_t{h}"
            df[t_col] = df[TARGET_COL].shift(-h)
            target_cols.append(t_col)

    exclude_cols = {"date", "data_source", *target_cols}
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    # Save full engineered dataframe (including latest row for forecasting)
    DAILY_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DAILY_FEATURES_PATH, index=False)
    return df, feature_cols, target_cols


def load_and_build_features(raw_path=RAW_DATA_PATH) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Convenience helper: load raw hourly CSV and produce engineered daily dataset."""
    hourly_df = pd.read_csv(raw_path, parse_dates=["timestamp"])
    daily_df = aggregate_hourly_to_daily(hourly_df)
    return build_features(daily_df)


if __name__ == "__main__":
    df, feat_cols, targ_cols = load_and_build_features()
    print(f"[features] Built {len(df)} daily rows | {len(feat_cols)} features | {len(targ_cols)} horizons")
