from __future__ import annotations

from dataclasses import dataclass
from typing import List

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import PINN_MODEL_FILE, PINN_SCALER_FILE, RANDOM_SEED


PINN_FEATURE_COLUMNS: List[str] = [
    "lat",
    "lon",
    "wind_speed",
    "wind_deg",
    "temperature",
    "humidity",
    "pressure",
    "stagnation_index",
    "dispersion_factor",
    "wind_influence",
    "aqi_lag_1",
    "aqi_lag_3",
    "aqi_rolling_6",
    "hour",
    "dow",
    "month",
    "rush_hour",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]

TARGET_COLUMN = "aqi"


class PINNRegressor(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class PINNArtifacts:
    model: PINNRegressor
    scaler: StandardScaler
    metrics: dict


def _set_seed() -> None:
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)


def train_pinn(df: pd.DataFrame, epochs: int = 120, batch_size: int = 256, lr: float = 1e-3) -> PINNArtifacts:
    _set_seed()

    data = df.dropna(subset=PINN_FEATURE_COLUMNS + [TARGET_COLUMN]).copy()
    X_raw = data[PINN_FEATURE_COLUMNS].values.astype(np.float32)
    y = data[TARGET_COLUMN].values.astype(np.float32)

    memory_target = (0.7 * data["aqi_lag_1"].values + 0.3 * data["aqi_rolling_6"].values).astype(np.float32)

    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw).astype(np.float32)

    x_t = torch.from_numpy(X)
    y_t = torch.from_numpy(y).unsqueeze(1)
    memory_t = torch.from_numpy(memory_target).unsqueeze(1)

    dataset = TensorDataset(x_t, y_t, memory_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = PINNRegressor(in_dim=len(PINN_FEATURE_COLUMNS))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()

    idx_wind = PINN_FEATURE_COLUMNS.index("wind_speed")
    idx_stagn = PINN_FEATURE_COLUMNS.index("stagnation_index")

    model.train()
    for _ in range(epochs):
        for xb, yb, mb in loader:
            xb = xb.clone().detach().requires_grad_(True)
            pred = model(xb)

            data_loss = mse(pred, yb)

            grad = torch.autograd.grad(
                outputs=pred.sum(),
                inputs=xb,
                create_graph=True,
                retain_graph=True,
            )[0]

            # Physics priors:
            # 1) AQI should not increase with stronger wind speed.
            # 2) AQI should not decrease with higher stagnation.
            wind_constraint = torch.relu(grad[:, idx_wind]).mean()
            stagn_constraint = torch.relu(-grad[:, idx_stagn]).mean()
            memory_constraint = mse(pred, mb)

            loss = data_loss + 0.12 * wind_constraint + 0.12 * stagn_constraint + 0.16 * memory_constraint

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        pred = model(x_t).squeeze(1).cpu().numpy()

    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    mae = float(np.mean(np.abs(pred - y)))

    PINN_MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": len(PINN_FEATURE_COLUMNS),
            "feature_columns": PINN_FEATURE_COLUMNS,
        },
        PINN_MODEL_FILE,
    )
    joblib.dump(scaler, PINN_SCALER_FILE)

    return PINNArtifacts(
        model=model,
        scaler=scaler,
        metrics={"pinn_rmse": rmse, "pinn_mae": mae, "pinn_rows": int(len(data))},
    )


def _load_pinn_model() -> tuple[PINNRegressor, StandardScaler]:
    checkpoint = torch.load(PINN_MODEL_FILE, map_location="cpu")
    feature_columns = checkpoint["feature_columns"]
    model = PINNRegressor(in_dim=checkpoint["input_dim"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    scaler = joblib.load(PINN_SCALER_FILE)

    if feature_columns != PINN_FEATURE_COLUMNS:
        raise ValueError("PINN feature schema mismatch.")

    return model, scaler


def predict_pinn(df: pd.DataFrame) -> np.ndarray:
    model, scaler = _load_pinn_model()
    X = df[PINN_FEATURE_COLUMNS].values.astype(np.float32)
    X_scaled = scaler.transform(X).astype(np.float32)
    x_t = torch.from_numpy(X_scaled)
    with torch.no_grad():
        pred = model(x_t).squeeze(1).cpu().numpy()
    return pred
