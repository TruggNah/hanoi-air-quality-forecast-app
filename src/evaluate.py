"""Evaluation metrics and model comparison utilities."""

from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import METRICS_PATH, REPORT_PATH

UNHEALTHY_THRESHOLD = 55.5  # US EPA PM2.5 (µg/m³) "Unhealthy" lower bound


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute regression + domain-specific high-pollution detection metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    denom = np.where(np.abs(y_true) < 1e-6, 1.0, np.abs(y_true))
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

    # Recall on unhealthy days (important for public health early-warning systems)
    actual_high = y_true >= UNHEALTHY_THRESHOLD
    pred_high = y_pred >= UNHEALTHY_THRESHOLD
    if actual_high.sum() > 0:
        high_recall = float((actual_high & pred_high).sum() / actual_high.sum())
    else:
        high_recall = float("nan")

    return {
        "rmse": round(rmse, 3),
        "mae": round(mae, 3),
        "r2": round(r2, 3),
        "mape_pct": round(mape, 2),
        "unhealthy_recall": round(high_recall, 3) if not np.isnan(high_recall) else None,
    }


def evaluate_multi_horizon(
    model_name: str,
    y_true_df: pd.DataFrame,
    y_pred_arr: np.ndarray,
    target_cols: List[str],
) -> Dict:
    """Evaluate predictions across horizons t+1..t+7 and overall average."""
    per_horizon = {}
    for idx, t_col in enumerate(target_cols):
        horizon_label = t_col.replace("target_", "")
        per_horizon[horizon_label] = regression_metrics(
            y_true_df[t_col].to_numpy(),
            y_pred_arr[:, idx],
        )

    overall = regression_metrics(
        y_true_df[target_cols].to_numpy().ravel(),
        y_pred_arr.ravel(),
    )
    return {
        "model": model_name,
        "overall": overall,
        "per_horizon": per_horizon,
    }


def save_comparison_report(results: List[Dict], data_source: str, test_days: int) -> pd.DataFrame:
    """Save overall + per-horizon metrics table (CSV) and detailed JSON report."""
    rows = []
    for res in results:
        row = {
            "model": res["model"],
            "overall_rmse": res["overall"]["rmse"],
            "overall_mae": res["overall"]["mae"],
            "overall_r2": res["overall"]["r2"],
            "overall_mape_pct": res["overall"]["mape_pct"],
            "unhealthy_recall": res["overall"]["unhealthy_recall"],
            "t1_rmse": res["per_horizon"].get("t1", {}).get("rmse"),
            "t3_rmse": res["per_horizon"].get("t3", {}).get("rmse"),
            "t7_rmse": res["per_horizon"].get("t7", {}).get("rmse"),
        }
        rows.append(row)

    summary_df = pd.DataFrame(rows).sort_values("overall_rmse").reset_index(drop=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(METRICS_PATH, index=False)

    report = {
        "data_source": data_source,
        "test_days": test_days,
        "best_model": summary_df.iloc[0]["model"],
        "models": results,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return summary_df
