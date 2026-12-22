"""End-to-end runner for Hanoi 7-Day Air Quality Forecast project.

Includes:
  - Free Open-Meteo historical air quality & weather ingestion (+ offline demo fallback)
  - Leak-free lag, rolling, wind vector (u/v), and stagnation feature engineering
  - 3-way chronological split (Train 65% / Val 15% / Test 20%)
  - Log1p target transform + TimeSeriesSplit CV across diverse ML & NN models
  - Validation-optimal Weighted Ensemble + Conformal 80% Prediction Intervals (P10-P90)
  - Optional PyTorch LSTM sequence-to-multi-horizon forecaster

Usage:
    python run_pipeline.py              # Try live Open-Meteo API, fallback to demo data
    python run_pipeline.py --synthetic  # Force offline realistic demo dataset
    python run_pipeline.py --days 1095  # Fetch 3 years of historical data
    python run_pipeline.py --no-log     # Disable log1p target transform (for ablation)
"""

from __future__ import annotations

import argparse

from src.evaluate import save_comparison_report
from src.features import aggregate_hourly_to_daily, build_features
from src.fetch_data import load_or_fetch_data
from src.predict import generate_7day_forecast
from src.train_dl import train_pytorch_lstm
from src.train_ensemble import train_full_suite


def run_pipeline(
    days: int = 730,
    synthetic: bool = False,
    no_fallback: bool = False,
    use_log_target: bool = True,
) -> None:
    print("=" * 76)
    print("HANOI 7-DAY AIR QUALITY FORECAST (PM2.5 & AQI) — ADVANCED PIPELINE")
    print("=" * 76)

    # 1. Data ingestion
    hourly_df = load_or_fetch_data(
        days=days,
        synthetic=synthetic,
        allow_fallback=not no_fallback,
    )
    data_source = str(hourly_df["data_source"].iloc[0])

    # 2. Daily aggregation & leak-free feature engineering
    daily_df = aggregate_hourly_to_daily(hourly_df)
    feat_df, feature_cols, target_cols = build_features(daily_df)
    print(
        f"[pipeline] Engineered {len(feat_df)} daily rows | "
        f"{len(feature_cols)} features | horizons={target_cols}"
    )

    # 3. 3-way split, TimeSeriesSplit CV, log1p models, Weighted Ensemble & P10-P90 bands
    results, weights, cv_df, test_pred_df = train_full_suite(
        feat_df,
        feature_cols,
        target_cols,
        use_log_target=use_log_target,
    )

    # 4. Optional PyTorch LSTM
    lstm_res, lstm_msg = train_pytorch_lstm(feat_df, feature_cols, target_cols)
    if lstm_res is not None:
        results.append(lstm_res)
    else:
        print(f"[dl] Skipped PyTorch LSTM: {lstm_msg}")

    # 5. Save & display comparison reports
    summary_df = save_comparison_report(results, data_source=data_source, test_days=len(test_pred_df))
    print("\n" + "-" * 76)
    print("TIMESERIES SPLIT CV RMSE (Train+Val, 4 folds)")
    print("-" * 76)
    print(cv_df.to_string(index=False))

    print("\n" + "-" * 76)
    print("HOLD-OUT TEST COMPARISON (Sorted by Overall RMSE, lower is better)")
    print("-" * 76)
    print(summary_df.to_string(index=False))
    print(f"\n[ensemble] Optimal weights (Val split): {weights}")

    # 6. Generate 7-day forecast with 80% uncertainty intervals
    print("\n" + "-" * 76)
    print("7-DAY AHEAD PM2.5 & AQI FORECAST (WITH 80% PREDICTION INTERVAL)")
    print("-" * 76)
    forecast_df = generate_7day_forecast()
    print(forecast_df.to_string(index=False))
    print("\n[done] Artifacts saved in data/processed/, models/, and outputs/.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hanoi Air Quality Forecast pipeline.")
    parser.add_argument("--days", type=int, default=730, help="Historical days to use.")
    parser.add_argument("--synthetic", action="store_true", help="Use offline demo dataset.")
    parser.add_argument("--no-fallback", action="store_true", help="Fail if live API unavailable.")
    parser.add_argument("--no-log", action="store_true", help="Disable log1p target transform.")
    args = parser.parse_args()
    run_pipeline(
        days=args.days,
        synthetic=args.synthetic,
        no_fallback=args.no_fallback,
        use_log_target=not args.no_log,
    )


if __name__ == "__main__":
    main()
