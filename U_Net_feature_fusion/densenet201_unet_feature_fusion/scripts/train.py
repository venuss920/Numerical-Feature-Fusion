#!/usr/bin/env python
"""CLI entry point for model training."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from segmentation.config import load_config
from segmentation.train import train


def main():
    parser = argparse.ArgumentParser(description="Train DenseNet201-U-Net feature fusion model.")
    parser.add_argument("--config", default="configs/default.json", help="Path to JSON config.")
    args = parser.parse_args()
    config = load_config(args.config)
    train(config)


if __name__ == "__main__":
    main()
