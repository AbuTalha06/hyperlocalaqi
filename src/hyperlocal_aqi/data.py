from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from .config import RAW_FILE, ROOT, RANDOM_SEED

load_dotenv(ROOT / ".env")


@dataclass
class DataConfig:
    city: str = "Hyderabad"
    hours: int = 72
    grid_cells: int = 30


def _generate_grid(grid_cells: int) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    base_lat, base_lon = 17.385, 78.4867
    lat_offsets = rng.uniform(-0.08, 0.08, grid_cells)
    lon_offsets = rng.uniform(-0.08, 0.08, grid_cells)

    grid = pd.DataFrame(
        {
            "grid_id": [f"g_{i:03d}" for i in range(grid_cells)],
            "lat": base_lat + lat_offsets,
            "lon": base_lon + lon_offsets,
        }
    )
    return grid


def generate_synthetic_data(cfg: Optional[DataConfig] = None) -> pd.DataFrame:
    cfg = cfg or DataConfig()
    rng = np.random.default_rng(RANDOM_SEED)

    grid = _generate_grid(cfg.grid_cells)
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    timestamps = [now - timedelta(hours=i) for i in range(cfg.hours)][::-1]

    rows = []
    for ts in timestamps:
        hour = ts.hour
        is_rush = int(7 <= hour <= 10 or 17 <= hour <= 21)

        for _, cell in grid.iterrows():
            wind_speed = max(0.1, rng.normal(3.8, 1.5))
            wind_dir = rng.uniform(0, 360)
            temperature = rng.normal(28, 5)
            humidity = np.clip(rng.normal(58, 15), 20, 98)
            pressure = rng.normal(1008, 7)

            local_source = rng.uniform(0.7, 1.2)
            seasonal_bias = 8.0 * np.sin(2 * np.pi * ts.timetuple().tm_yday / 365.25)
            rush_effect = 18 if is_rush else 0
            stagnation = (1.0 / wind_speed) * 20
            pm25 = np.clip(
                rng.normal(55, 16) * local_source + seasonal_bias + rush_effect + stagnation,
                8,
                380,
            )

            rows.append(
                {
                    "timestamp": ts,
                    "city": cfg.city,
                    "grid_id": cell["grid_id"],
                    "lat": cell["lat"],
                    "lon": cell["lon"],
                    "pm25": pm25,
                    "wind_speed": wind_speed,
                    "wind_deg": wind_dir,
                    "temperature": temperature,
                    "humidity": humidity,
                    "pressure": pressure,
                }
            )

    return pd.DataFrame(rows)


def _fetch_weather(city: str, api_key: str) -> Optional[dict]:
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"q": city, "appid": api_key, "units": "metric"}
    r = requests.get(url, params=params, timeout=15)
    if r.ok:
        return r.json()
    return None


def _fetch_aqi(city: str) -> Optional[float]:
    # Public OpenAQ endpoint can be unstable or schema-changing; we keep this optional.
    url = "https://api.openaq.org/v3/locations"
    params = {"city": city, "limit": 50}
    r = requests.get(url, params=params, timeout=15)
    if not r.ok:
        return None

    payload = r.json()
    results = payload.get("results", [])
    values = []

    for item in results:
        sensors = item.get("sensors", [])
        for s in sensors:
            if str(s.get("parameter", "")).lower() in {"pm25", "pm2.5"}:
                summary = s.get("summary") or {}
                latest = summary.get("latest")
                if latest is not None:
                    try:
                        values.append(float(latest))
                    except (TypeError, ValueError):
                        pass

    if not values:
        return None
    return float(np.mean(values))


def fetch_live_seed_and_expand(cfg: Optional[DataConfig] = None) -> pd.DataFrame:
    cfg = cfg or DataConfig()
    weather_api_key = os.getenv("OPENWEATHER_API_KEY", "").strip()

    seed_pm25 = _fetch_aqi(cfg.city)
    weather = _fetch_weather(cfg.city, weather_api_key) if weather_api_key else None

    df = generate_synthetic_data(cfg)

    if seed_pm25 is not None:
        ratio = max(0.4, min(2.5, seed_pm25 / max(df["pm25"].mean(), 1.0)))
        df["pm25"] = np.clip(df["pm25"] * ratio, 5, 500)

    if weather:
        main = weather.get("main", {})
        wind = weather.get("wind", {})
        if "temp" in main:
            df["temperature"] = df["temperature"] * 0.6 + float(main["temp"]) * 0.4
        if "humidity" in main:
            df["humidity"] = df["humidity"] * 0.6 + float(main["humidity"]) * 0.4
        if "speed" in wind:
            df["wind_speed"] = np.clip(df["wind_speed"] * 0.6 + float(wind["speed"]) * 0.4, 0.1, None)

    RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_FILE, index=False)
    return df
