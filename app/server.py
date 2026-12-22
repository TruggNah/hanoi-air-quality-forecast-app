"""Lightweight interactive web server for Hanoi 7-Day Air Quality Forecast.

Requires NO extra packages beyond the core ML environment (no Streamlit needed).
Run:
    python app/server.py
Then open:
    http://localhost:8050
"""

from __future__ import annotations

import json
import sys
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aqi import pm25_to_aqi
from src.config import (
    DAILY_FEATURES_PATH,
    FORECAST_PATH,
    METRICS_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    REPORT_PATH,
)

INDEX_HTML_PATH = Path(__file__).resolve().parent / "index.html"


def _load_bundle():
    """Load saved ensemble weights, base models, and latest feature row."""
    daily_df = pd.read_csv(DAILY_FEATURES_PATH, parse_dates=["date"])
    latest = daily_df.iloc[[-1]].copy()
    ens = joblib.load(MODELS_DIR / "weighted_ensemble.joblib")
    models = {}
    for name, w in ens["weights"].items():
        if w > 1e-6:
            safe = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
            models[name] = joblib.load(MODELS_DIR / f"{safe}.joblib")["model"]
    return daily_df, latest, ens, models


def _simulate_forecast(payload: dict) -> dict:
    """Run live what-if simulation using the trained Weighted Ensemble."""
    daily_df, latest, ens, models = _load_bundle()
    row = latest.copy()

    # Override user-adjusted meteorological & air quality inputs
    if "pm2_5" in payload:
        new_pm = float(payload["pm2_5"])
        row["pm2_5"] = new_pm
        row["pm2_5_diff_1"] = new_pm - float(daily_df["pm2_5"].iloc[-2]) if len(daily_df) > 1 else 0.0
    if "wind_speed" in payload:
        row["wind_speed_10m_mean"] = max(0.1, float(payload["wind_speed"]))
    if "humidity" in payload:
        row["relative_humidity_2m_mean"] = float(payload["humidity"])
    if "precipitation" in payload:
        rain = max(0.0, float(payload["precipitation"]))
        row["precipitation_sum"] = rain
        if "rain_sum_3d" in row.columns:
            row["rain_sum_3d"] = rain + float(daily_df["precipitation_sum"].tail(2).sum())
    if "temperature" in payload:
        row["temperature_2m_mean"] = float(payload["temperature"])

    if "stagnation_index" in row.columns:
        row["stagnation_index"] = row["relative_humidity_2m_mean"] / (row["wind_speed_10m_mean"] + 1.0)

    X = row[ens["feature_cols"]]
    pred = np.zeros(len(ens["target_cols"]), dtype=float)
    for name, model in models.items():
        w = ens["weights"][name]
        pred += w * np.clip(model.predict(X)[0], 0.0, 500.0)

    low = np.clip(pred + ens["q_low"], 0.0, 500.0)
    high = np.clip(pred + ens["q_high"], 0.0, 500.0)
    last_date = pd.to_datetime(latest["date"].iloc[0])

    days = []
    for h, (p, lo, hi) in enumerate(zip(pred, low, high), start=1):
        aqi, category, color = pm25_to_aqi(float(p))
        days.append(
            {
                "horizon_day": h,
                "date": (last_date + timedelta(days=h)).date().isoformat(),
                "model_used": "Weighted Ensemble (Simulated)",
                "pred_pm2_5": round(float(p), 1),
                "pm2_5_p10": round(float(lo), 1),
                "pm2_5_p90": round(float(hi), 1),
                "pred_aqi": aqi,
                "category": category,
                "color_hex": color,
            }
        )
    return {"forecast": days}


def _get_dashboard_data() -> dict:
    daily_df = pd.read_csv(DAILY_FEATURES_PATH, parse_dates=["date"])
    latest = daily_df.iloc[-1]

    forecast = pd.read_csv(FORECAST_PATH).to_dict(orient="records") if FORECAST_PATH.exists() else []
    metrics = pd.read_csv(METRICS_PATH).fillna(0).to_dict(orient="records") if METRICS_PATH.exists() else []
    cv_path = OUTPUTS_DIR / "cv_scores.csv"
    cv_scores = pd.read_csv(cv_path).to_dict(orient="records") if cv_path.exists() else []
    imp_path = MODELS_DIR / "feature_importance_t1.csv"
    feat_imp = pd.read_csv(imp_path).head(12).to_dict(orient="records") if imp_path.exists() else []
    tp_path = OUTPUTS_DIR / "test_predictions_ensemble.csv"
    test_preds = pd.read_csv(tp_path).to_dict(orient="records") if tp_path.exists() else []
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8")) if REPORT_PATH.exists() else {}

    ens_weights = {}
    ens_path = MODELS_DIR / "weighted_ensemble.joblib"
    if ens_path.exists():
        ens_weights = joblib.load(ens_path)["weights"]

    hist = daily_df.tail(120)[["date", "pm2_5", "pm2_5_roll_mean_7"]].copy()
    hist["date"] = hist["date"].dt.date.astype(str)
    history = hist.fillna(0).to_dict(orient="records")

    return {
        "forecast": forecast,
        "metrics": metrics,
        "cv_scores": cv_scores,
        "feature_importance": feat_imp,
        "test_predictions": test_preds,
        "history": history,
        "report": report,
        "ensemble_weights": ens_weights,
        "latest_conditions": {
            "date": pd.to_datetime(latest["date"]).date().isoformat(),
            "pm2_5": round(float(latest["pm2_5"]), 1),
            "wind_speed": round(float(latest.get("wind_speed_10m_mean", 2.5)), 1),
            "humidity": round(float(latest.get("relative_humidity_2m_mean", 75.0)), 1),
            "precipitation": round(float(latest.get("precipitation_sum", 0.0)), 1),
            "temperature": round(float(latest.get("temperature_2m_mean", 20.0)), 1),
        },
    }


class DashboardHandler(BaseHTTPRequestHandler):
    def _send_json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            html = INDEX_HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if path == "/api/dashboard":
            try:
                self._send_json(_get_dashboard_data())
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return
        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/simulate":
            try:
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                self._send_json(_simulate_forecast(payload))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return
        self._send_json({"error": "Not found"}, status=404)

    def log_message(self, format: str, *args) -> None:
        # Keep console output tidy
        print(f"[server] {self.address_string()} - {format % args}")


def main(host: str = "127.0.0.1", port: int = 8050) -> None:
    server = ThreadingHTTPServer((host, port), DashboardHandler)
    print(f"Hanoi Air Quality Interactive App running at: http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[server] Stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
