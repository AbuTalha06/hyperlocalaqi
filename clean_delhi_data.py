from __future__ import annotations

from pathlib import Path

import pandas as pd


# Columns expected from CPCB-like station CSV files.
KEEP_COLUMNS = [
    "Timestamp",
    "PM2.5 (µg/m³)",
    "PM10 (µg/m³)",
    "NO2 (µg/m³)",
    "NOx (ppb)",
    "SO2 (µg/m³)",
    "CO (mg/m³)",
    "Ozone (µg/m³)",
    "AT (°C)",
    "RH (%)",
    "WS (m/s)",
    "WD (deg)",
    "BP (mmHg)",
]

PM25_COLUMN = "PM2.5 (µg/m³)"
TIMESTAMP_COLUMN = "Timestamp"
STATION_COLUMN = "Station"

WEATHER_COLUMNS = ["AT (°C)", "RH (%)", "WS (m/s)", "WD (deg)", "BP (mmHg)"]
POLLUTANT_COLUMNS = [
    "PM10 (µg/m³)",
    "NO2 (µg/m³)",
    "NOx (ppb)",
    "SO2 (µg/m³)",
    "CO (mg/m³)",
    "Ozone (µg/m³)",
]

MISSING_THRESHOLD = 30.0


def _load_station_file(file_path: Path) -> pd.DataFrame | None:
    """Read one CSV safely and keep only required columns that exist."""
    # Read only header first so large files can be loaded with usecols efficiently.
    header_df = pd.read_csv(file_path, nrows=0)
    available_cols = set(header_df.columns)

    selected_cols = [col for col in KEEP_COLUMNS if col in available_cols]

    if PM25_COLUMN not in selected_cols:
        print(f"Skipping {file_path.name}: missing target column '{PM25_COLUMN}'.")
        return None

    df = pd.read_csv(file_path, usecols=selected_cols, low_memory=False)

    # Safe datetime parsing; invalid values become NaT.
    if TIMESTAMP_COLUMN in df.columns:
        df[TIMESTAMP_COLUMN] = pd.to_datetime(df[TIMESTAMP_COLUMN], errors="coerce")

    # Add station metadata from filename.
    df[STATION_COLUMN] = file_path.stem
    return df


def _print_missing_percentages(df: pd.DataFrame, title: str) -> None:
    missing_pct = (df.isna().mean() * 100).round(2).sort_values(ascending=False)
    print(title)
    print(missing_pct.to_string())


def main() -> None:
    data_dir = Path.cwd() / "data"
    output_file = Path.cwd() / "Delhi_Final_Cleaned_Dataset.csv"

    if not data_dir.exists():
        raise FileNotFoundError(f"Folder not found: {data_dir}")

    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {data_dir}")

    frames: list[pd.DataFrame] = []
    for csv_file in csv_files:
        station_df = _load_station_file(csv_file)
        if station_df is not None and not station_df.empty:
            frames.append(station_df)

    if not frames:
        raise ValueError("No valid station data loaded. Check input CSV schemas.")

    # Combine all station files.
    df = pd.concat(frames, ignore_index=True)

    # Ensure datetime conversion again after concat (safe no-op for parsed rows).
    if TIMESTAMP_COLUMN in df.columns:
        df[TIMESTAMP_COLUMN] = pd.to_datetime(df[TIMESTAMP_COLUMN], errors="coerce")

    # Drop rows where PM2.5 target is missing.
    df = df.dropna(subset=[PM25_COLUMN]).copy()

    # Column-level missing percentage check and automatic dropping (>30%).
    missing_pct_before = df.isna().mean() * 100
    protected_cols = {TIMESTAMP_COLUMN, PM25_COLUMN, STATION_COLUMN}
    drop_cols = [
        c
        for c, pct in missing_pct_before.items()
        if pct > MISSING_THRESHOLD and c not in protected_cols
    ]

    if drop_cols:
        print(f"Columns dropped (> {MISSING_THRESHOLD}% missing): {drop_cols}")
        df = df.drop(columns=drop_cols)
    else:
        print(f"No columns dropped (threshold: {MISSING_THRESHOLD}%).")

    # Weather missing handling: forward fill then backward fill.
    existing_weather = [c for c in WEATHER_COLUMNS if c in df.columns]
    if existing_weather:
        df[existing_weather] = df[existing_weather].ffill().bfill()

    # Pollutant missing handling: fill with column mean.
    existing_pollutants = [c for c in POLLUTANT_COLUMNS if c in df.columns]
    if existing_pollutants:
        mean_values = df[existing_pollutants].mean(numeric_only=True)
        df[existing_pollutants] = df[existing_pollutants].fillna(mean_values)

    # Timestamp is required for sorting and time feature creation.
    if TIMESTAMP_COLUMN in df.columns:
        invalid_ts = int(df[TIMESTAMP_COLUMN].isna().sum())
        if invalid_ts > 0:
            print(f"Dropping {invalid_ts} rows with invalid/missing Timestamp.")
            df = df.dropna(subset=[TIMESTAMP_COLUMN]).copy()

        # Time-based engineered features.
        df["Hour"] = df[TIMESTAMP_COLUMN].dt.hour
        df["Day"] = df[TIMESTAMP_COLUMN].dt.day
        df["Month"] = df[TIMESTAMP_COLUMN].dt.month
        df["Weekday"] = df[TIMESTAMP_COLUMN].dt.weekday
        df["IsWeekend"] = (df["Weekday"] >= 5).astype(int)

        # Sort by Timestamp for temporal consistency.
        df = df.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)

    # Final reporting.
    total_missing = int(df.isna().sum().sum())
    print(f"Total missing values remaining: {total_missing}")
    print(f"Final dataset shape: {df.shape}")
    _print_missing_percentages(df, "Missing percentage per column (final):")

    # Save final cleaned dataset.
    df.to_csv(output_file, index=False)
    print(f"Saved cleaned dataset: {output_file}")


if __name__ == "__main__":
    main()
