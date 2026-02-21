from __future__ import annotations

from pathlib import Path

import pandas as pd


INPUT_FILE = Path("Delhi_Final_Cleaned_Dataset.csv")
OUTPUT_FILE = Path("Delhi_Training_Input_With_Traffic.csv")


def add_traffic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create local traffic proxy features from timestamp."""
    out = df.copy()

    out["Timestamp"] = pd.to_datetime(out["Timestamp"], errors="coerce")
    out = out.dropna(subset=["Timestamp"]).copy()

    out["TimestampHour"] = out["Timestamp"].dt.floor("h")
    out["Hour"] = out["TimestampHour"].dt.hour

    high_mask = out["Hour"].isin([7, 8, 9, 10, 11, 17, 18, 19, 20, 21])
    medium_mask = out["Hour"].isin([12, 13, 14, 15, 16])

    out["TrafficIndex"] = 0
    out.loc[medium_mask, "TrafficIndex"] = 1
    out.loc[high_mask, "TrafficIndex"] = 2

    # Numeric class kept for model usage and traceability.
    out["TrafficLevel"] = out["TrafficIndex"]
    out["IsRushHour"] = (out["TrafficIndex"] == 2).astype(int)

    return out


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing input file: {INPUT_FILE.resolve()}")

    df = pd.read_csv(INPUT_FILE, low_memory=False)
    if "Timestamp" not in df.columns:
        raise ValueError("Input dataset must contain 'Timestamp' column.")

    prepared = add_traffic_features(df)
    prepared = prepared.sort_values(["TimestampHour", "Station"]).reset_index(drop=True)

    prepared.to_csv(OUTPUT_FILE, index=False)

    print(f"Saved training input: {OUTPUT_FILE.resolve()}")
    print(f"Final dataset shape: {prepared.shape}")
    print(f"Total missing values: {int(prepared.isna().sum().sum())}")
    print(prepared[["Timestamp", "Station", "Hour", "TrafficIndex", "IsRushHour"]].head())


if __name__ == "__main__":
    main()
