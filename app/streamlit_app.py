"""Interactive Streamlit Dashboard for Hanoi 7-Day Air Quality Forecast."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    DAILY_FEATURES_PATH,
    FORECAST_PATH,
    METRICS_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    REPORT_PATH,
)

st.set_page_config(
    page_title="Hanoi Air Quality Forecast (7-Day)",
    page_icon="🌫️",
    layout="wide",
)

st.title("Hanoi 7-Day Air Quality Forecast (PM2.5 & AQI)")
st.caption("Weighted Ensemble + Conformal 80% Intervals + TimeSeriesSplit CV — Data Scientist Intern Portfolio Project.")

if not (FORECAST_PATH.exists() and METRICS_PATH.exists() and DAILY_FEATURES_PATH.exists()):
    st.warning("Outputs not found yet. Run `python run_pipeline.py` first.")
    st.stop()

forecast_df = pd.read_csv(FORECAST_PATH)
metrics_df = pd.read_csv(METRICS_PATH)
daily_df = pd.read_csv(DAILY_FEATURES_PATH, parse_dates=["date"])
report = json.loads(REPORT_PATH.read_text(encoding="utf-8")) if REPORT_PATH.exists() else {}

data_source = report.get("data_source", "unknown")
if data_source == "synthetic-demo":
    st.info("Currently displaying **synthetic demo data** (offline mode). Run `python run_pipeline.py` with internet to pull real Open-Meteo data.")
else:
    st.success(f"Data source: **{data_source}** | Test window: **{report.get('test_days', '-')} days**")

# Top KPI cards
col1, col2, col3, col4 = st.columns(4)
best_row = metrics_df.iloc[0]
next_day = forecast_df.iloc[0]
col1.metric("Best Model", str(best_row["model"]))
col2.metric("Overall RMSE (µg/m³)", f"{best_row['overall_rmse']:.2f}")
col3.metric("Tomorrow PM2.5", f"{next_day['pred_pm2_5']:.1f} µg/m³")
col4.metric("Tomorrow AQI", f"{int(next_day['pred_aqi'])} ({next_day['category']})")

st.divider()

# 7-day forecast section with uncertainty intervals
st.subheader("7-Day Ahead Forecast (with 80% Prediction Interval)")
left, right = st.columns([1.2, 1.0])
with left:
    chart_cols = [c for c in ["pm2_5_p10", "pred_pm2_5", "pm2_5_p90"] if c in forecast_df.columns]
    st.line_chart(forecast_df.set_index("date")[chart_cols])
with right:
    display_cols = [c for c in ["horizon_day", "date", "pred_pm2_5", "pm2_5_p10", "pm2_5_p90", "pred_aqi", "category"] if c in forecast_df.columns]
    st.dataframe(forecast_df[display_cols], use_container_width=True, hide_index=True)

st.divider()

# Actual vs Predicted on hold-out test set
test_pred_path = OUTPUTS_DIR / "test_predictions_ensemble.csv"
if test_pred_path.exists():
    st.subheader("Hold-out Test: Actual vs Predicted (t+1)")
    tp_df = pd.read_csv(test_pred_path, parse_dates=["date"]).set_index("date")
    st.line_chart(tp_df[["actual_t1", "pred_t1", "low_t1", "high_t1"]])
    st.divider()

# Historical trend
st.subheader("Historical Daily PM2.5 (Last 180 Days)")
recent_df = daily_df.tail(180).set_index("date")
st.line_chart(recent_df[["pm2_5", "pm2_5_roll_mean_7"]].dropna())

st.divider()

# Model comparison, CV scores, & Feature Importance
st.subheader("Model Benchmark, CV Stability & Explainability")
c1, c2 = st.columns([1.3, 1.0])
with c1:
    st.markdown("**Hold-out Test Metrics (Chronological Split)**")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    cv_path = OUTPUTS_DIR / "cv_scores.csv"
    if cv_path.exists():
        st.markdown("**TimeSeriesSplit CV (4 Folds)**")
        st.dataframe(pd.read_csv(cv_path), use_container_width=True, hide_index=True)

with c2:
    imp_path = MODELS_DIR / "feature_importance_t1.csv"
    if imp_path.exists():
        st.markdown("**Top 12 Feature Importances (Random Forest, t+1)**")
        imp_df = pd.read_csv(imp_path).head(12).set_index("feature")
        st.bar_chart(imp_df["importance"])
    else:
        st.caption("Feature importance file not generated yet.")
