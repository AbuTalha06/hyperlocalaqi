from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

RAW_FILE = DATA_DIR / "raw_observations.csv"
FEATURE_FILE = DATA_DIR / "features.csv"
PREDICTIONS_FILE = DATA_DIR / "predictions.csv"

PINN_MODEL_FILE = MODELS_DIR / "pinn_aqi.pt"
PINN_SCALER_FILE = MODELS_DIR / "pinn_scaler.pkl"

TFT_CHECKPOINT_FILE = MODELS_DIR / "tft_aqi.ckpt"
TFT_PARAMS_FILE = MODELS_DIR / "tft_dataset_params.pkl"

META_MODEL_FILE = MODELS_DIR / "meta_lgbm.pkl"
METRICS_FILE = MODELS_DIR / "metrics.json"

GRID_SIZE_METERS = 500
RANDOM_SEED = 42
