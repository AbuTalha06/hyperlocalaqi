from __future__ import annotations

from dataclasses import dataclass
from typing import List

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from .config import META_MODEL_FILE, RANDOM_SEED


FEATURE_COLUMNS: List[str] = [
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
    "pinn_pred",
    "tft_pred",
]

TARGET_COLUMN = "aqi"


@dataclass
class TrainArtifacts:
    model: lgb.LGBMRegressor
    metrics: dict


def train_meta_learner(df: pd.DataFrame) -> TrainArtifacts:
    data = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).copy()

    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )

    model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=10,
        num_leaves=48,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=RANDOM_SEED,
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    metrics = {
        "meta_mae": float(mean_absolute_error(y_test, preds)),
        "meta_rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "meta_r2": float(r2_score(y_test, preds)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }

    META_MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, META_MODEL_FILE)
    return TrainArtifacts(model=model, metrics=metrics)


def load_meta_model() -> lgb.LGBMRegressor:
    return joblib.load(META_MODEL_FILE)


def predict_meta(model: lgb.LGBMRegressor, frame: pd.DataFrame) -> np.ndarray:
    x = frame[FEATURE_COLUMNS]
    return model.predict(x)
