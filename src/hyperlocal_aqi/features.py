from __future__ import annotations

import numpy as np
import pandas as pd


def pm25_to_aqi(pm25: float) -> float:
    # US EPA PM2.5 breakpoints approximation.
    breakpoints = [
        (0.0, 12.0, 0, 50),
        (12.1, 35.4, 51, 100),
        (35.5, 55.4, 101, 150),
        (55.5, 150.4, 151, 200),
        (150.5, 250.4, 201, 300),
        (250.5, 350.4, 301, 400),
        (350.5, 500.4, 401, 500),
    ]

    p = float(np.clip(pm25, 0, 500.4))
    for c_low, c_high, i_low, i_high in breakpoints:
        if c_low <= p <= c_high:
            return ((i_high - i_low) / (c_high - c_low)) * (p - c_low) + i_low
    return 500.0


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out = out.sort_values(["grid_id", "timestamp"]).reset_index(drop=True)

    out["aqi"] = out["pm25"].apply(pm25_to_aqi)

    # Physics-guided proxies.
    out["stagnation_index"] = 1.0 / np.clip(out["wind_speed"], 0.1, None)
    out["dispersion_factor"] = np.clip(out["wind_speed"] * (1 - out["humidity"] / 120.0), 0, None)

    # Directional influence (east-west + north-south blend).
    theta = np.deg2rad(out["wind_deg"])
    out["wind_influence"] = np.cos(theta) * 0.5 + np.sin(theta) * 0.5

    # Lag pollution memory per grid.
    out["aqi_lag_1"] = out.groupby("grid_id")["aqi"].shift(1)
    out["aqi_lag_3"] = out.groupby("grid_id")["aqi"].shift(3)
    out["aqi_rolling_6"] = (
        out.groupby("grid_id")["aqi"].rolling(6, min_periods=1).mean().reset_index(level=0, drop=True)
    )

    out["hour"] = out["timestamp"].dt.hour
    out["dow"] = out["timestamp"].dt.dayofweek
    out["month"] = out["timestamp"].dt.month

    out["rush_hour"] = out["hour"].isin([7, 8, 9, 10, 17, 18, 19, 20, 21]).astype(int)

    # TFT-like temporal encodings.
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["dow_sin"] = np.sin(2 * np.pi * out["dow"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["dow"] / 7.0)

    out["time_idx"] = out.groupby("grid_id").cumcount().astype(int)

    out[["aqi_lag_1", "aqi_lag_3"]] = out[["aqi_lag_1", "aqi_lag_3"]].fillna(out["aqi"])
    return out
