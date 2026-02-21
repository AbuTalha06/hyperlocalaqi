from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.hyperlocal_aqi.config import (
    FEATURE_FILE,
    META_MODEL_FILE,
    METRICS_FILE,
    PINN_MODEL_FILE,
    PINN_SCALER_FILE,
    TFT_CHECKPOINT_FILE,
    TFT_PARAMS_FILE,
)
from src.hyperlocal_aqi.data import DataConfig
from src.hyperlocal_aqi.exposure import full_health_output
from src.hyperlocal_aqi.pipeline import predict_latest_grid, train_pipeline

st.set_page_config(page_title="Hyperlocal AQI Intelligence", layout="wide")


@st.cache_data(show_spinner=False)
def load_features() -> pd.DataFrame:
    if not FEATURE_FILE.exists():
        return pd.DataFrame()
    return pd.read_csv(FEATURE_FILE, parse_dates=["timestamp"])


def ensure_model_and_features(
    city: str,
    hours: int,
    grid_cells: int,
    live_seed: bool,
    pinn_epochs: int,
    tft_epochs: int,
) -> pd.DataFrame:
    required = [
        FEATURE_FILE,
        META_MODEL_FILE,
        PINN_MODEL_FILE,
        PINN_SCALER_FILE,
        TFT_CHECKPOINT_FILE,
        TFT_PARAMS_FILE,
    ]
    if not all(p.exists() for p in required):
        with st.spinner("Building dataset and training model..."):
            train_pipeline(
                use_live_seed=live_seed,
                cfg=DataConfig(city=city, hours=hours, grid_cells=grid_cells),
                pinn_epochs=pinn_epochs,
                tft_epochs=tft_epochs,
            )
    return load_features()


st.title("Hyperlocal AQI Prediction + Exposure Intelligence")
st.caption("PINN + TFT + LightGBM Meta-Ensemble")

with st.sidebar:
    st.header("Configuration")
    city = st.text_input("City", value="Hyderabad")
    hours = st.slider("Training history (hours)", min_value=48, max_value=240, value=96, step=24)
    grid_cells = st.slider("Grid cells", min_value=12, max_value=100, value=40, step=4)
    pinn_epochs = st.slider("PINN epochs", min_value=20, max_value=240, value=120, step=20)
    tft_epochs = st.slider("TFT epochs", min_value=2, max_value=30, value=12, step=1)
    live_seed = st.toggle("Use live API seed if available", value=True)

    retrain = st.button("Retrain Model")

if retrain:
    train_pipeline(
        use_live_seed=live_seed,
        cfg=DataConfig(city=city, hours=hours, grid_cells=grid_cells),
        pinn_epochs=pinn_epochs,
        tft_epochs=tft_epochs,
    )
    st.cache_data.clear()

frame = ensure_model_and_features(city, hours, grid_cells, live_seed, pinn_epochs, tft_epochs)

if frame.empty:
    st.error("No feature data available.")
    st.stop()

latest = predict_latest_grid(frame)

col1, col2, col3 = st.columns(3)
with col1:
    avg = latest["predicted_aqi"].mean()
    st.metric("Average Hyperlocal AQI", f"{avg:.1f}")
with col2:
    peak = latest["predicted_aqi"].max()
    st.metric("Peak Street AQI", f"{peak:.1f}")
with col3:
    hotspot = latest.iloc[0]["grid_id"]
    st.metric("Highest Risk Grid", hotspot)

st.subheader("AQI Heatmap")
fig = px.scatter_mapbox(
    latest,
    lat="lat",
    lon="lon",
    color="predicted_aqi",
    size="predicted_aqi",
    hover_data=["grid_id", "temperature", "humidity", "wind_speed"],
    color_continuous_scale="Turbo",
    zoom=10,
    height=520,
)
fig.update_layout(mapbox_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0))
st.plotly_chart(fig, use_container_width=True)

st.subheader("Personalized Exposure Intelligence")
selected_grid = st.selectbox("Select Grid", options=latest["grid_id"].tolist())
outdoor_minutes = st.slider("Expected outdoor duration (minutes)", 10, 240, 60, 10)

selected_row = latest[latest["grid_id"] == selected_grid].iloc[0]
result = full_health_output(float(selected_row["predicted_aqi"]), outdoor_minutes)

r1, r2, r3 = st.columns(3)
r1.metric("Predicted AQI", result["aqi"])
r2.metric("Risk Level", result["risk_level"])
r3.metric("Exposure Score", f"{result['exposure_score']} ({result['exposure_level']})")
st.info(result["recommendation"])

st.subheader("Top Risk Streets")
st.dataframe(
    latest[
        ["grid_id", "predicted_aqi", "pinn_pred", "tft_pred", "temperature", "humidity", "wind_speed"]
    ].head(12),
    use_container_width=True,
)

if METRICS_FILE.exists():
    st.subheader("Model Metrics")
    metrics = json.loads(Path(METRICS_FILE).read_text(encoding="utf-8"))
    st.json(metrics)
