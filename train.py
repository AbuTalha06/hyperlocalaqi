from __future__ import annotations

import argparse

from src.hyperlocal_aqi.pipeline import train_pipeline_from_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Train hyperlocal AQI model from prepared Delhi CSV")
    parser.add_argument("--input-csv", default="Delhi_Training_Input_With_Traffic.csv")
    parser.add_argument("--pinn-epochs", type=int, default=120)
    parser.add_argument("--tft-epochs", type=int, default=12)

    args = parser.parse_args()
    artifacts = train_pipeline_from_csv(
        csv_path=args.input_csv,
        pinn_epochs=args.pinn_epochs,
        tft_epochs=args.tft_epochs,
    )

    print("Training complete")
    print(f"PINN MAE:  {artifacts.metrics['pinn_mae']:.2f}")
    print(f"TFT MAE:   {artifacts.metrics['tft_mae']:.2f}")
    print(f"META MAE:  {artifacts.metrics['meta_mae']:.2f}")
    print(f"META RMSE: {artifacts.metrics['meta_rmse']:.2f}")
    print(f"META R2:   {artifacts.metrics['meta_r2']:.3f}")


if __name__ == "__main__":
    main()
