from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FEATURE_FILE, METRICS_FILE, PREDICTIONS_FILE
from .data import DataConfig, fetch_live_seed_and_expand, generate_synthetic_data
from .features import add_physics_features
from .model import TrainArtifacts, load_meta_model, predict_meta, train_meta_learner
from .pinn import predict_pinn, train_pinn
from .tft_model import predict_tft_frame, train_tft


def _train_from_feature_frame(
    features: pd.DataFrame,
    pinn_epochs: int = 120,
    tft_epochs: int = 12,
) -> TrainArtifacts:
    pinn_artifacts = train_pinn(features, epochs=pinn_epochs)
    pinn_pred = predict_pinn(features)

    tft_artifacts, tft_pred_df = train_tft(features, max_epochs=tft_epochs)
    merged = features.merge(tft_pred_df, on=["grid_id", "time_idx"], how="left")

    merged["pinn_pred"] = pinn_pred
    merged["tft_pred"] = merged["tft_pred"].fillna(merged["aqi_lag_1"])

    meta_artifacts = train_meta_learner(merged)

    metrics = {}
    metrics.update(pinn_artifacts.metrics)
    metrics.update(tft_artifacts.metrics)
    metrics.update(meta_artifacts.metrics)
    METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    merged["predicted_aqi"] = predict_meta(meta_artifacts.model, merged)
    PREDICTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(PREDICTIONS_FILE, index=False)

    return TrainArtifacts(model=meta_artifacts.model, metrics=metrics)


def build_training_frame(use_live_seed: bool = True, cfg: DataConfig | None = None) -> pd.DataFrame:
    if use_live_seed:
        raw = fetch_live_seed_and_expand(cfg)
    else:
        raw = generate_synthetic_data(cfg)

    features = add_physics_features(raw)
    FEATURE_FILE.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(FEATURE_FILE, index=False)
    return features


def train_pipeline(
    use_live_seed: bool = True,
    cfg: DataConfig | None = None,
    pinn_epochs: int = 120,
    tft_epochs: int = 12,
) -> TrainArtifacts:
    features = build_training_frame(use_live_seed=use_live_seed, cfg=cfg)
    return _train_from_feature_frame(features, pinn_epochs=pinn_epochs, tft_epochs=tft_epochs)


def _load_station_coords() -> dict[str, tuple[float, float]]:
    try:
        from station_config import station_coords  # type: ignore
    except Exception:
        return {}
    return station_coords if isinstance(station_coords, dict) else {}


def _prepare_from_delhi_csv(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Training CSV not found: {path}")

    raw = pd.read_csv(path, low_memory=False)
    if "Station" not in raw.columns:
        raise ValueError("Input CSV must contain 'Station' column.")
    if "PM2.5 (µg/m³)" not in raw.columns:
        raise ValueError("Input CSV must contain 'PM2.5 (µg/m³)' column.")

    ts_col = "TimestampHour" if "TimestampHour" in raw.columns else "Timestamp"
    if ts_col not in raw.columns:
        raise ValueError("Input CSV must contain 'Timestamp' or 'TimestampHour' column.")

    def _series_or_nan(column: str) -> pd.Series:
        if column in raw.columns:
            return pd.to_numeric(raw[column], errors="coerce")
        return pd.Series(np.nan, index=raw.index)

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(raw[ts_col], errors="coerce"),
            "grid_id": raw["Station"].astype(str),
            "pm25": pd.to_numeric(raw["PM2.5 (µg/m³)"], errors="coerce"),
            "wind_speed": _series_or_nan("WS (m/s)"),
            "wind_deg": _series_or_nan("WD (deg)"),
            "temperature": _series_or_nan("AT (°C)"),
            "humidity": _series_or_nan("RH (%)"),
            "pressure": _series_or_nan("BP (mmHg)"),
        }
    )

    # Convert mmHg to hPa when needed.
    if df["pressure"].dropna().median() < 200:
        df["pressure"] = df["pressure"] * 1.33322

    coords = _load_station_coords()
    df["lat"] = df["grid_id"].map(lambda s: coords.get(s, (np.nan, np.nan))[0])
    df["lon"] = df["grid_id"].map(lambda s: coords.get(s, (np.nan, np.nan))[1])

    # Fallback pseudo-coordinates when station coordinates are unavailable.
    code = pd.factorize(df["grid_id"])[0]
    df["lat"] = df["lat"].fillna(28.40 + (code % 25) * 0.01)
    df["lon"] = df["lon"].fillna(76.90 + ((code // 25) % 25) * 0.01)

    for col in ["wind_speed", "wind_deg", "temperature", "humidity", "pressure"]:
        med = df[col].median(skipna=True)
        if pd.isna(med):
            med = 0.0
        df[col] = df[col].fillna(med)

    df = df.dropna(subset=["timestamp", "pm25"]).copy()
    df = df.sort_values(["grid_id", "timestamp"]).reset_index(drop=True)

    features = add_physics_features(df)
    FEATURE_FILE.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(FEATURE_FILE, index=False)
    return features


def train_pipeline_from_csv(
    csv_path: str | Path,
    pinn_epochs: int = 120,
    tft_epochs: int = 12,
) -> TrainArtifacts:
    features = _prepare_from_delhi_csv(csv_path)
    return _train_from_feature_frame(features, pinn_epochs=pinn_epochs, tft_epochs=tft_epochs)


def predict_latest_grid(df_features: pd.DataFrame) -> pd.DataFrame:
    frame = df_features.copy()
    frame["pinn_pred"] = predict_pinn(frame)
    tft_pred = predict_tft_frame(frame)
    frame = frame.merge(tft_pred, on=["grid_id", "time_idx"], how="left")
    frame["tft_pred"] = frame["tft_pred"].fillna(frame["aqi_lag_1"])

    model = load_meta_model()
    frame["predicted_aqi"] = predict_meta(model, frame)

    latest_ts = frame["timestamp"].max()
    latest = frame[frame["timestamp"] == latest_ts].copy()
    return latest.sort_values("predicted_aqi", ascending=False).reset_index(drop=True)
