"""Enhanced modeling utilities: log1p target transform, CV, ensemble, and uncertainty intervals.

Why these methods improve 7-day PM2.5 forecasting accuracy:
1. Log1p target transform: PM2.5 is strongly right-skewed with sharp winter spikes.
   Training in log-space stabilizes variance and prevents extreme outliers from
   dominating gradients/splits.
2. TimeSeriesSplit CV: Evaluates model stability across multiple chronological folds
   instead of relying on a single split.
3. Non-negative weighted Ensemble: Blends diverse model families (Linear + Tree + NN)
   using weights optimized strictly on the validation split (zero test leakage).
4. Conformal / residual-based Prediction Intervals (P10 - P90): Quantifies forecast
   uncertainty that naturally widens from t+1 to t+7.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, OUTPUTS_DIR, RANDOM_STATE
from src.evaluate import evaluate_multi_horizon


def safe_expm1(z: np.ndarray) -> np.ndarray:
    """Invert log1p safely without overflow when pickling/predicting."""
    return np.clip(np.expm1(np.clip(z, -2.0, 6.5)), 0.0, 500.0)


def _wrap_log_target(estimator):
    """Wrap regressor to predict log1p(y) and invert with expm1 safely."""
    return TransformedTargetRegressor(
        regressor=estimator,
        func=np.log1p,
        inverse_func=safe_expm1,
    )


def build_candidate_models(use_log_target: bool = True) -> Dict[str, object]:
    """Build diverse candidate regressors (linear, tree ensembles, neural net)."""
    base_models: Dict[str, object] = {
        "Ridge Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=10.0)),
            ]
        ),
        "Random Forest": MultiOutputRegressor(
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "reg",
                        RandomForestRegressor(
                            n_estimators=220,
                            max_depth=12,
                            min_samples_leaf=3,
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            )
        ),
        "HistGradientBoosting": MultiOutputRegressor(
            HistGradientBoostingRegressor(
                learning_rate=0.05,
                max_iter=300,
                max_depth=6,
                min_samples_leaf=15,
                l2_regularization=1.5,
                random_state=RANDOM_STATE,
            )
        ),
        "Neural Net (MLP)": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "reg",
                    MLPRegressor(
                        hidden_layer_sizes=(128, 64),
                        activation="relu",
                        alpha=2e-2,
                        learning_rate_init=1e-3,
                        max_iter=450,
                        early_stopping=True,
                        n_iter_no_change=20,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }

    # Optional boosting libraries
    try:
        from lightgbm import LGBMRegressor

        base_models["LightGBM"] = MultiOutputRegressor(
            LGBMRegressor(
                n_estimators=350,
                learning_rate=0.04,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_STATE,
                verbose=-1,
            )
        )
    except ImportError:
        pass

    try:
        from xgboost import XGBRegressor

        base_models["XGBoost"] = MultiOutputRegressor(
            XGBRegressor(
                n_estimators=350,
                learning_rate=0.04,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_STATE,
                verbosity=0,
            )
        )
    except ImportError:
        pass

    if use_log_target:
        return {name: _wrap_log_target(model) for name, model in base_models.items()}
    return base_models


def compute_cv_rmse(
    model,
    X: pd.DataFrame,
    y: pd.DataFrame,
    n_splits: int = 4,
) -> Tuple[float, float]:
    """Run chronological TimeSeriesSplit CV and return (mean_rmse, std_rmse)."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    for tr_idx, va_idx in tscv.split(X):
        est = clone(model)
        est.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        pred = np.clip(est.predict(X.iloc[va_idx]), 0.0, 500.0)
        rmse = float(np.sqrt(mean_squared_error(y.iloc[va_idx].to_numpy(), pred)))
        scores.append(rmse)
    return round(float(np.mean(scores)), 3), round(float(np.std(scores)), 3)


def _optimize_ensemble_weights(
    val_preds: Dict[str, np.ndarray],
    y_val: np.ndarray,
) -> Dict[str, float]:
    """Find non-negative simplex weights minimizing validation RMSE."""
    names = list(val_preds.keys())
    stack = np.stack([val_preds[n] for n in names], axis=0)  # (M, N, H)
    m = len(names)

    def loss(w):
        blend = np.tensordot(w, stack, axes=(0, 0))
        return float(np.sqrt(np.mean((blend - y_val) ** 2)))

    res = minimize(
        loss,
        x0=np.ones(m) / m,
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    weights = res.x if res.success else np.ones(m) / m
    return {name: round(float(w), 4) for name, w in zip(names, weights)}


def _compute_conformal_quantiles(
    y_val: np.ndarray,
    val_pred: np.ndarray,
    alpha_low: float = 0.10,
    alpha_high: float = 0.90,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-horizon empirical residual quantiles for 80% prediction intervals."""
    residuals = y_val - val_pred  # shape (N, H)
    q_low = np.quantile(residuals, alpha_low, axis=0)
    q_high = np.quantile(residuals, alpha_high, axis=0)
    return q_low, q_high


def train_full_suite(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_cols: List[str],
    val_ratio: float = 0.15,
    test_ratio: float = 0.20,
    use_log_target: bool = True,
) -> Tuple[List[Dict], Dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Train baselines + log-target models + weighted ensemble with 3-way split.

    Chronological split:
      [---- Train (65%) ----][-- Val (15%) --][--- Test (20%) ---]
    - Train fits base models.
    - Val optimizes ensemble weights & calibrates 80% prediction intervals.
    - Test is strictly untouched until final reporting.
    """
    clean_df = df.dropna(subset=target_cols + ["pm2_5_lag_14"]).reset_index(drop=True)
    n = len(clean_df)
    test_start = int(n * (1.0 - test_ratio))
    val_start = int(n * (1.0 - test_ratio - val_ratio))

    train_df = clean_df.iloc[:val_start].copy()
    val_df = clean_df.iloc[val_start:test_start].copy()
    test_df = clean_df.iloc[test_start:].copy()
    train_val_df = clean_df.iloc[:test_start].copy()

    print(
        f"[train] 3-way split | train={len(train_df)} | val={len(val_df)} | test={len(test_df)} days "
        f"(test: {test_df['date'].min().date()} -> {test_df['date'].max().date()})"
    )

    X_train, y_train = train_df[feature_cols], train_df[target_cols]
    X_val, y_val = val_df[feature_cols], val_df[target_cols]
    X_test, y_test = test_df[feature_cols], test_df[target_cols]
    X_tv, y_tv = train_val_df[feature_cols], train_val_df[target_cols]

    results: List[Dict] = []

    # 1. Baselines
    persistence_pred = np.repeat(test_df[["pm2_5"]].to_numpy(), len(target_cols), axis=1)
    results.append(evaluate_multi_horizon("Baseline (Persistence)", y_test, persistence_pred, target_cols))

    ma7_pred = np.repeat(test_df[["pm2_5_roll_mean_7"]].to_numpy(), len(target_cols), axis=1)
    results.append(evaluate_multi_horizon("Baseline (7-Day MA)", y_test, ma7_pred, target_cols))

    # 2. Candidate ML + Neural Net models (with optional log1p target transform)
    candidates = build_candidate_models(use_log_target=use_log_target)
    val_preds: Dict[str, np.ndarray] = {}
    test_preds: Dict[str, np.ndarray] = {}
    cv_summary: List[Dict] = []

    for name, model in candidates.items():
        print(f"[train] CV + fitting {name} (log1p={use_log_target})...")
        cv_mean, cv_std = compute_cv_rmse(model, X_tv, y_tv, n_splits=4)
        cv_summary.append({"model": name, "cv_rmse_mean": cv_mean, "cv_rmse_std": cv_std})

        # Fit on train to get unbiased validation predictions for ensembling
        val_model = clone(model)
        val_model.fit(X_train, y_train)
        val_preds[name] = np.clip(val_model.predict(X_val), 0.0, 500.0)

        # Refit on train+val for final test evaluation & deployment artifact
        final_model = clone(model)
        final_model.fit(X_tv, y_tv)
        pred_test = np.clip(final_model.predict(X_test), 0.0, 500.0)
        test_preds[name] = pred_test

        res = evaluate_multi_horizon(name, y_test, pred_test, target_cols)
        res["cv_rmse_mean"] = cv_mean
        res["cv_rmse_std"] = cv_std
        results.append(res)

        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(
            {
                "model": final_model,
                "feature_cols": feature_cols,
                "target_cols": target_cols,
                "use_log_target": use_log_target,
            },
            MODELS_DIR / f"{safe_name}.joblib",
        )

    # Save Random Forest feature importance (t+1)
    if (MODELS_DIR / "random_forest.joblib").exists():
        rf_bundle = joblib.load(MODELS_DIR / "random_forest.joblib")
        rf_obj = rf_bundle["model"]
        rf_inner = rf_obj.regressor_ if hasattr(rf_obj, "regressor_") else rf_obj
        first_rf = rf_inner.estimators_[0].named_steps["reg"]
        imp_df = (
            pd.DataFrame({"feature": feature_cols, "importance": first_rf.feature_importances_})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        imp_df.to_csv(MODELS_DIR / "feature_importance_t1.csv", index=False)

    # 3. Weighted Ensemble optimized on validation split (zero test leakage)
    weights = _optimize_ensemble_weights(val_preds, y_val.to_numpy())
    print(f"[ensemble] Validation-optimal weights: {weights}")

    ens_val_pred = np.zeros_like(next(iter(val_preds.values())))
    ens_test_pred = np.zeros_like(next(iter(test_preds.values())))
    for name, w in weights.items():
        ens_val_pred += w * val_preds[name]
        ens_test_pred += w * test_preds[name]

    ens_res = evaluate_multi_horizon("Weighted Ensemble", y_test, ens_test_pred, target_cols)
    results.append(ens_res)

    # 4. Calibrate 80% prediction intervals on validation residuals
    q_low, q_high = _compute_conformal_quantiles(y_val.to_numpy(), ens_val_pred, 0.10, 0.90)
    joblib.dump(
        {
            "weights": weights,
            "feature_cols": feature_cols,
            "target_cols": target_cols,
            "q_low": q_low,
            "q_high": q_high,
        },
        MODELS_DIR / "weighted_ensemble.joblib",
    )

    # Measure empirical test coverage of the 80% interval (target ~0.80)
    low_band = np.clip(ens_test_pred + q_low, 0.0, 500.0)
    high_band = np.clip(ens_test_pred + q_high, 0.0, 500.0)
    y_test_arr = y_test.to_numpy()
    coverage = float(np.mean((y_test_arr >= low_band) & (y_test_arr <= high_band)))
    print(f"[ensemble] 80% prediction interval empirical test coverage: {coverage * 100:.1f}%")

    # Save test predictions CSV for plotting Actual vs Predicted in Streamlit/Notebooks
    pred_records = []
    for idx, dt in enumerate(test_df["date"]):
        pred_records.append(
            {
                "date": pd.to_datetime(dt).date().isoformat(),
                "actual_t1": round(float(y_test_arr[idx, 0]), 2),
                "pred_t1": round(float(ens_test_pred[idx, 0]), 2),
                "low_t1": round(float(low_band[idx, 0]), 2),
                "high_t1": round(float(high_band[idx, 0]), 2),
                "actual_t7": round(float(y_test_arr[idx, -1]), 2),
                "pred_t7": round(float(ens_test_pred[idx, -1]), 2),
            }
        )
    test_pred_df = pd.DataFrame(pred_records)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    test_pred_df.to_csv(OUTPUTS_DIR / "test_predictions_ensemble.csv", index=False)

    # Save CV scores
    cv_df = pd.DataFrame(cv_summary).sort_values("cv_rmse_mean").reset_index(drop=True)
    cv_df.to_csv(OUTPUTS_DIR / "cv_scores.csv", index=False)

    return results, weights, cv_df, test_pred_df
