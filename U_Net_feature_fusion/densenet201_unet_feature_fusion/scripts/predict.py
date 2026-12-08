#!/usr/bin/env python
"""CLI entry point for segmentation inference."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from segmentation.config import load_config
from segmentation.inference import predict_image


def main():
    parser = argparse.ArgumentParser(description="Predict a binary segmentation mask.")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--image", required=True)
    parser.add_argument("--numerical-csv", required=True)
    parser.add_argument("--row-index", type=int, default=0)
    parser.add_argument("--model", default="models/segmentation_model.keras")
    parser.add_argument("--scaler", default="models/numerical_scaler.joblib")
    parser.add_argument("--output", default="outputs/predictions")
    args = parser.parse_args()

    config = load_config(args.config)
    mask, comparison = predict_image(
        image_path=args.image,
        numerical_csv=args.numerical_csv,
        row_index=args.row_index,
        model_path=args.model,
        scaler_path=args.scaler,
        output_dir=args.output,
        image_size=(config["image_height"], config["image_width"]),
        metadata_columns=config["metadata_columns"],
        threshold=config.get("threshold", 0.5),
    )
    print(f"Mask saved to: {mask}")
    print(f"Comparison saved to: {comparison}")


if __name__ == "__main__":
    main()
