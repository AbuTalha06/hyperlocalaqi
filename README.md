# Hyperlocal AQI Prediction System

This project now implements the requested stacked hybrid architecture:

1. PINN module (physics-informed neural network with physics constraints in loss)
2. TFT module (Temporal Fusion Transformer using `pytorch-forecasting`)
3. LightGBM meta-learner on top of PINN + TFT outputs + engineered features

## Architecture

`Data -> Physics Features -> PINN + TFT -> LightGBM Meta-Ensemble -> Dashboard + Exposure Intelligence`

## What it does
- Street-level AQI prediction over hyperlocal grids
- Physics-informed learning constraints (wind/stagnation/memory priors) in PINN
- Sequence forecasting with Temporal Fusion Transformer
- Ensemble stacking with LightGBM meta-learner
- Exposure score, health risk level, recommendation
- Streamlit map dashboard

## Stack
- Python
- PyTorch
- PyTorch Lightning
- PyTorch Forecasting (TFT)
- LightGBM
- Streamlit
- OpenAQ API (optional live seed)
- OpenWeather API (optional live weather seed)

## Project layout
- `/Users/shaikabutalha/Downloads/hyperlocal/app.py`: Streamlit dashboard
- `/Users/shaikabutalha/Downloads/hyperlocal/train.py`: train full stack
- `/Users/shaikabutalha/Downloads/hyperlocal/src/hyperlocal_aqi/pinn.py`: PINN model + physics loss
- `/Users/shaikabutalha/Downloads/hyperlocal/src/hyperlocal_aqi/tft_model.py`: TFT model train/infer
- `/Users/shaikabutalha/Downloads/hyperlocal/src/hyperlocal_aqi/model.py`: LightGBM meta-learner
- `/Users/shaikabutalha/Downloads/hyperlocal/src/hyperlocal_aqi/pipeline.py`: orchestration

## Setup
```bash
cd /Users/shaikabutalha/Downloads/hyperlocal
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Optional `.env` keys:
- `OPENWEATHER_API_KEY`
- `OPENAQ_API_KEY`

## Train full stack
```bash
python train.py --city Hyderabad --hours 120 --grid-cells 40 --pinn-epochs 120 --tft-epochs 12
```

Quick run:
```bash
python train.py --synthetic-only --hours 72 --grid-cells 24 --pinn-epochs 40 --tft-epochs 4
```

## Run dashboard
```bash
streamlit run app.py
```

## Included datasets (compressed)
Large datasets are committed as compressed files to stay within GitHub file-size limits:
- `/Users/shaikabutalha/Downloads/hyperlocal/Delhi_Final_Cleaned_Dataset.csv.gz`
- `/Users/shaikabutalha/Downloads/hyperlocal/Delhi_Training_Input_With_Traffic.csv.gz`

Decompress:
```bash
gunzip -k Delhi_Final_Cleaned_Dataset.csv.gz
gunzip -k Delhi_Training_Input_With_Traffic.csv.gz
```
