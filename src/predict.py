"""Generate 7-day ahead PM2.5 & AQI forecast with 80% uncertainty intervals."""

from __future__ import annotations

import json
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd

from src.aqi import pm25_to_aqi
from src.config import (
    DAILY_FEATURES_PATH,
    FORECAST_PATH,
    MODELS_DIR,
    REPORT_PATH,
)


def _model_name_to_path(model_name: str):
    safe = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    return MODELS_DIR / f"{safe}.joblib"


def _predict_with_ensemble(latest_row: pd.DataFrame):
    ens_path = MODELS_DIR / "weighted_ensemble.joblib"
    if not ens_path.exists():
        return None
    ens = joblib.load(ens_path)
    weights = ens["weights"]
    feature_cols = ens["feature_cols"]
    q_low = ens["q_low"]
    q_high = ens["q_high"]

    X = latest_row[feature_cols]
    pred = np.zeros(len(ens["target_cols"]), dtype=float)
    for name, w in weights.items():
        if w <= 1e-6:
            continue
        bundle = joblib.load(_model_name_to_path(name))
        pred += w * np.clip(bundle["model"].predict(X)[0], 0.0, 500.0)

    low = np.clip(pred + q_low, 0.0, 500.0)
    high = np.clip(pred + q_high, 0.0, 500.0)
    return pred, low, high, "Weighted Ensemble"


def generate_7day_forecast(model_name: str | None = None) -> pd.DataFrame:
    """Predict next 7 days using Weighted Ensemble (preferred) or best saved model."""
    daily_df = pd.read_csv(DAILY_FEATURES_PATH, parse_dates=["date"])
    latest_row = daily_df.iloc[[-1]].copy()
    last_date = pd.to_datetime(latest_row["date"].iloc[0])

    ens_out = _predict_with_ensemble(latest_row) if model_name in (None, "Weighted Ensemble") else None
    if ens_out is not None:
        preds, lows, highs, used_name = ens_out
    else:
        if model_name is None and REPORT_PATH.exists():
            report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
            for entry in sorted(report["models"], key=lambda m: m["overall"]["rmse"]):
                if _model_name_to_path(entry["model"]).exists():
                    model_name = entry["model"]
                    break
        used_name = model_name or "HistGradientBoosting"
        bundle = joblib.load(_model_name_to_path(used_name))
        preds = np.clip(bundle["model"].predict(latest_row[bundle["feature_cols"]])[0], 0.0, 500.0)
        lows = np.clip(preds * 0.85, 0.0, 500.0)
        highs = np.clip(preds * 1.15, 0.0, 500.0)

    forecast_rows = []
    for h, (pm25_val, lo, hi) in enumerate(zip(preds, lows, highs), start=1):
        aqi_val, category, color = pm25_to_aqi(float(pm25_val))
        forecast_rows.append(
            {
                "horizon_day": h,
                "date": (last_date + timedelta(days=h)).date().isoformat(),
                "model_used": used_name,
                "pred_pm2_5": round(float(pm25_val), 1),
                "pm2_5_p10": round(float(lo), 1),
                "pm2_5_p90": round(float(hi), 1),
                "pred_aqi": aqi_val,
                "category": category,
                "color_hex": color,
            }
        )

    forecast_df = pd.DataFrame(forecast_rows)
    FORECAST_PATH.parent.mkdir(parents=True, exist_ok=True)
    forecast_df.to_csv(FORECAST_PATH, index=False)
    print(f"[predict] Saved 7-day forecast using '{used_name}' -> {FORECAST_PATH}")
    return forecast_df


if __name__ == "__main__":
    print(generate_7day_forecast().to_string(index=False))
