from __future__ import annotations

import shutil
from dataclasses import dataclass

import joblib
import lightning.pytorch as pl
import numpy as np
import pandas as pd
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.metrics import RMSE

from .config import RANDOM_SEED, TFT_CHECKPOINT_FILE, TFT_PARAMS_FILE


STATIC_REALS = ["lat", "lon"]
KNOWN_REALS = [
    "wind_speed",
    "wind_deg",
    "temperature",
    "humidity",
    "pressure",
    "stagnation_index",
    "dispersion_factor",
    "wind_influence",
    "hour",
    "dow",
    "month",
    "rush_hour",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]


def _prepare_tft_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out = out.sort_values(["grid_id", "timestamp"]).reset_index(drop=True)
    out["grid_id"] = out["grid_id"].astype(str)
    if "time_idx" not in out.columns:
        out["time_idx"] = out.groupby("grid_id").cumcount()

    cols = STATIC_REALS + KNOWN_REALS + ["aqi", "time_idx"]
    for c in cols:
        if c != "time_idx":
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=STATIC_REALS + KNOWN_REALS + ["aqi"]).copy()
    out["time_idx"] = out["time_idx"].astype(int)
    return out


def _predictions_to_frame(raw_pred: object) -> pd.DataFrame:
    if isinstance(raw_pred, tuple) and len(raw_pred) == 2:
        pred, idx = raw_pred
    elif hasattr(raw_pred, "output") and hasattr(raw_pred, "index"):
        pred = raw_pred.output
        idx = raw_pred.index
    else:
        raise ValueError("Unexpected TFT prediction output format.")

    pred_np = np.asarray(pred)
    if pred_np.ndim == 3:
        pred_np = pred_np[:, 0, 0]
    elif pred_np.ndim == 2:
        pred_np = pred_np[:, 0]

    index_df = pd.DataFrame(idx).reset_index(drop=True)

    grid_col = "grid_id"
    if grid_col not in index_df.columns:
        candidates = [c for c in index_df.columns if "grid_id" in c]
        if not candidates:
            raise ValueError("Unable to resolve grid_id column from TFT index output.")
        grid_col = candidates[0]

    time_col = "time_idx"
    if time_col not in index_df.columns:
        for candidate in ["decoder_time_idx", "time_idx_first_prediction"]:
            if candidate in index_df.columns:
                time_col = candidate
                break

    mapped = pd.DataFrame(
        {
            "grid_id": index_df[grid_col].astype(str).values,
            "time_idx": index_df[time_col].astype(int).values,
            "tft_pred": pred_np.astype(float),
        }
    )
    return mapped


@dataclass
class TFTArtifacts:
    checkpoint_path: str
    metrics: dict


def train_tft(df: pd.DataFrame, max_encoder_length: int = 24, max_epochs: int = 12) -> tuple[TFTArtifacts, pd.DataFrame]:
    pl.seed_everything(RANDOM_SEED, workers=True)

    frame = _prepare_tft_frame(df)

    cutoff = int(frame["time_idx"].max() - 6)
    if cutoff < max_encoder_length:
        cutoff = max_encoder_length
    train_frame = frame[frame["time_idx"] <= cutoff]

    training = TimeSeriesDataSet(
        train_frame,
        time_idx="time_idx",
        target="aqi",
        group_ids=["grid_id"],
        min_encoder_length=max_encoder_length // 2,
        max_encoder_length=max_encoder_length,
        min_prediction_length=1,
        max_prediction_length=1,
        static_reals=STATIC_REALS,
        time_varying_known_reals=KNOWN_REALS,
        time_varying_unknown_reals=["aqi"],
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training,
        frame,
        min_prediction_idx=cutoff + 1,
        stop_randomization=True,
    )

    train_loader = training.to_dataloader(train=True, batch_size=128, num_workers=0)
    val_loader = validation.to_dataloader(train=False, batch_size=256, num_workers=0)

    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=0.02,
        hidden_size=24,
        attention_head_size=4,
        dropout=0.1,
        hidden_continuous_size=12,
        output_size=1,
        loss=RMSE(),
    )

    checkpoint_cb = pl.callbacks.ModelCheckpoint(
        dirpath=TFT_CHECKPOINT_FILE.parent,
        filename="tft_aqi",
        save_top_k=1,
        monitor="val_loss",
        mode="min",
    )

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator="cpu",
        devices=1,
        gradient_clip_val=0.1,
        callbacks=[checkpoint_cb],
        logger=False,
        enable_model_summary=False,
    )
    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)

    checkpoint_path = checkpoint_cb.best_model_path
    if checkpoint_path:
        tft = TemporalFusionTransformer.load_from_checkpoint(checkpoint_path)
        shutil.copyfile(checkpoint_path, TFT_CHECKPOINT_FILE)
        checkpoint_path = str(TFT_CHECKPOINT_FILE)
    else:
        checkpoint_path = str(TFT_CHECKPOINT_FILE)
        trainer.save_checkpoint(checkpoint_path)

    joblib.dump(training.get_parameters(), TFT_PARAMS_FILE)

    full_dataset = TimeSeriesDataSet.from_dataset(training, frame, stop_randomization=True)
    full_loader = full_dataset.to_dataloader(train=False, batch_size=256, num_workers=0)
    raw_pred = tft.predict(full_loader, mode="prediction", return_index=True)
    pred_df = _predictions_to_frame(raw_pred)

    merged = frame[["grid_id", "time_idx"]].copy().merge(pred_df, on=["grid_id", "time_idx"], how="left")
    merged["tft_pred"] = merged["tft_pred"].fillna(frame["aqi_lag_1"].values)

    rmse = float(np.sqrt(np.mean((merged["tft_pred"].values - frame["aqi"].values) ** 2)))
    mae = float(np.mean(np.abs(merged["tft_pred"].values - frame["aqi"].values)))

    return (
        TFTArtifacts(
            checkpoint_path=checkpoint_path,
            metrics={"tft_rmse": rmse, "tft_mae": mae, "tft_rows": int(len(frame))},
        ),
        merged,
    )


def predict_tft_frame(df: pd.DataFrame) -> pd.DataFrame:
    frame = _prepare_tft_frame(df)
    params = joblib.load(TFT_PARAMS_FILE)
    dataset = TimeSeriesDataSet.from_parameters(params, frame, stop_randomization=True)
    loader = dataset.to_dataloader(train=False, batch_size=256, num_workers=0)

    model = TemporalFusionTransformer.load_from_checkpoint(str(TFT_CHECKPOINT_FILE), map_location="cpu")
    raw_pred = model.predict(loader, mode="prediction", return_index=True)
    pred_df = _predictions_to_frame(raw_pred)

    merged = frame[["grid_id", "time_idx"]].copy().merge(pred_df, on=["grid_id", "time_idx"], how="left")
    merged["tft_pred"] = merged["tft_pred"].fillna(frame["aqi_lag_1"].values)
    return merged


def predict_tft(df: pd.DataFrame) -> np.ndarray:
    return predict_tft_frame(df)["tft_pred"].values
