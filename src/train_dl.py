"""Deep Learning / Neural Network models for 7-day Hanoi PM2.5 forecasting.

1. Always trains an MLP Neural Network (scikit-learn) as a fast, zero-extra-dep benchmark.
2. If PyTorch (`torch`) is installed, also trains a genuine sequence-to-multi-horizon
   LSTM model using the past 14 days of multivariate observations to predict t+1..t+7.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, RANDOM_STATE
from src.evaluate import evaluate_multi_horizon


def train_mlp_neural_net(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_cols: List[str],
    test_ratio: float = 0.2,
) -> Tuple[Dict, object]:
    """Train a multi-output MLP Neural Network with early stopping."""
    clean_df = df.dropna(subset=target_cols + ["pm2_5_lag_14"]).reset_index(drop=True)
    split_idx = int(len(clean_df) * (1.0 - test_ratio))
    train_df = clean_df.iloc[:split_idx]
    test_df = clean_df.iloc[split_idx:]

    print("[dl] Training Neural Net (MLP)...")
    mlp = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "reg",
                MLPRegressor(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    alpha=1e-2,
                    learning_rate_init=1e-3,
                    max_iter=400,
                    early_stopping=True,
                    n_iter_no_change=20,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    mlp.fit(train_df[feature_cols], train_df[target_cols])
    preds = np.clip(mlp.predict(test_df[feature_cols]), 0.0, 500.0)
    res = evaluate_multi_horizon("Neural Net (MLP)", test_df[target_cols], preds, target_cols)

    joblib.dump(
        {"model": mlp, "feature_cols": feature_cols, "target_cols": target_cols},
        MODELS_DIR / "neural_net_mlp.joblib",
    )
    return res, mlp


def _create_sequences(
    X: np.ndarray,
    y: np.ndarray,
    seq_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(seq_len - 1, len(X)):
        xs.append(X[i - seq_len + 1 : i + 1])
        ys.append(y[i])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def train_pytorch_lstm(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_cols: List[str],
    seq_len: int = 14,
    epochs: int = 40,
    batch_size: int = 32,
    test_ratio: float = 0.2,
) -> Tuple[Dict | None, str]:
    """Train a PyTorch LSTM forecaster if torch is installed."""
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        return None, "PyTorch not installed (optional). Run `pip install torch` to enable LSTM."

    torch.manual_seed(RANDOM_STATE)
    clean_df = df.dropna(subset=target_cols + ["pm2_5_lag_14"]).reset_index(drop=True)
    split_idx = int(len(clean_df) * (1.0 - test_ratio))

    imputer = SimpleImputer(strategy="median")
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    X_train_raw = x_scaler.fit_transform(imputer.fit_transform(clean_df.iloc[:split_idx][feature_cols]))
    X_test_raw = x_scaler.transform(imputer.transform(clean_df.iloc[split_idx:][feature_cols]))
    y_train_raw = y_scaler.fit_transform(clean_df.iloc[:split_idx][target_cols].to_numpy())
    y_test_orig = clean_df.iloc[split_idx:][target_cols].to_numpy()

    X_train_seq, y_train_seq = _create_sequences(X_train_raw, y_train_raw, seq_len)
    X_test_seq, _ = _create_sequences(X_test_raw, np.zeros((len(X_test_raw), len(target_cols))), seq_len)
    y_test_aligned = clean_df.iloc[split_idx + seq_len - 1 :][target_cols]

    class LSTMForecaster(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int, out_dim: int):
            super().__init__()
            self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=2, dropout=0.2, batch_first=True)
            self.head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, out_dim))

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMForecaster(len(feature_cols), hidden_dim=64, out_dim=len(target_cols)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_seq), torch.from_numpy(y_train_seq)),
        batch_size=batch_size,
        shuffle=False,
    )

    print(f"[dl] Training PyTorch LSTM (seq_len={seq_len}, epochs={epochs}, device={device})...")
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        pred_scaled = model(torch.from_numpy(X_test_seq).to(device)).cpu().numpy()
    preds = np.clip(y_scaler.inverse_transform(pred_scaled), 0.0, 500.0)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": len(feature_cols),
            "out_dim": len(target_cols),
            "seq_len": seq_len,
            "feature_cols": feature_cols,
        },
        MODELS_DIR / "pytorch_lstm.pt",
    )

    res = evaluate_multi_horizon("PyTorch LSTM", y_test_aligned, preds, target_cols)
    return res, "ok"
