"""Train baseline & tabular ML models for 7-day Hanoi PM2.5 forecasting.

Uses a strict chronological train/test split (no random shuffling) to prevent
temporal data leakage. Automatically includes LightGBM and XGBoost if installed.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, RANDOM_STATE
from src.evaluate import evaluate_multi_horizon


def _build_ml_models() -> Dict[str, object]:
    """Return dictionary of multi-output sklearn-compatible regressors."""
    models: Dict[str, object] = {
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
                            n_estimators=200,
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
                l2_regularization=1.0,
                random_state=RANDOM_STATE,
            )
        ),
    }

    # Optional boosting libraries for stronger tabular performance
    try:
        from lightgbm import LGBMRegressor

        models["LightGBM"] = MultiOutputRegressor(
            LGBMRegressor(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                subsample_for_bin=50000,
                random_state=RANDOM_STATE,
                verbose=-1,
            )
        )
    except ImportError:
        pass

    try:
        from xgboost import XGBRegressor

        models["XGBoost"] = MultiOutputRegressor(
            XGBRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_STATE,
                verbosity=0,
            )
        )
    except ImportError:
        pass

    return models


def train_and_evaluate_ml(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_cols: List[str],
    test_ratio: float = 0.2,
) -> Tuple[List[Dict], Dict[str, object], pd.DataFrame]:
    """Train baselines + ML models on chronological split and save artifacts."""
    clean_df = df.dropna(subset=target_cols + ["pm2_5_lag_14"]).reset_index(drop=True)
    split_idx = int(len(clean_df) * (1.0 - test_ratio))

    train_df = clean_df.iloc[:split_idx].copy()
    test_df = clean_df.iloc[split_idx:].copy()

    X_train, y_train = train_df[feature_cols], train_df[target_cols]
    X_test, y_test = test_df[feature_cols], test_df[target_cols]

    print(
        f"[ml] Chronological split: train={len(train_df)} days "
        f"({train_df['date'].min().date()} -> {train_df['date'].max().date()}) | "
        f"test={len(test_df)} days "
        f"({test_df['date'].min().date()} -> {test_df['date'].max().date()})"
    )

    results: List[Dict] = []
    fitted_models: Dict[str, object] = {}

    # 1. Persistence baseline: predict every future day = today's PM2.5
    persistence_pred = np.repeat(test_df[["pm2_5"]].to_numpy(), len(target_cols), axis=1)
    results.append(
        evaluate_multi_horizon("Baseline (Persistence)", y_test, persistence_pred, target_cols)
    )

    # 2. Moving-average baseline: predict every future day = 7-day rolling mean
    ma7_pred = np.repeat(test_df[["pm2_5_roll_mean_7"]].to_numpy(), len(target_cols), axis=1)
    results.append(
        evaluate_multi_horizon("Baseline (7-Day MA)", y_test, ma7_pred, target_cols)
    )

    # 3. Train ML models
    for name, model in _build_ml_models().items():
        print(f"[ml] Training {name}...")
        model.fit(X_train, y_train)
        preds = np.clip(model.predict(X_test), 0.0, 500.0)
        res = evaluate_multi_horizon(name, y_test, preds, target_cols)
        results.append(res)
        fitted_models[name] = model

        # Save model artifact
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(
            {"model": model, "feature_cols": feature_cols, "target_cols": target_cols},
            MODELS_DIR / f"{safe_name}.joblib",
        )

    # Save top feature importances from Random Forest if available (for interview / dashboard)
    if "Random Forest" in fitted_models:
        rf_multi = fitted_models["Random Forest"]
        first_horizon_rf = rf_multi.estimators_[0].named_steps["reg"]
        imp_df = (
            pd.DataFrame(
                {"feature": feature_cols, "importance": first_horizon_rf.feature_importances_}
            )
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        imp_df.to_csv(MODELS_DIR / "feature_importance_t1.csv", index=False)

    return results, fitted_models, test_df
