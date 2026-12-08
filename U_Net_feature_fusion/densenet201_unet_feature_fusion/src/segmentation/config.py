"""Configuration loading and validation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    required = [
        "train_images", "train_masks", "train_numerical_csv",
        "val_images", "val_masks", "val_numerical_csv",
        "metadata_columns", "image_height", "image_width",
        "batch_size", "epochs", "learning_rate",
    ]
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Missing configuration keys: {', '.join(missing)}")

    if config["image_height"] % 32 or config["image_width"] % 32:
        raise ValueError("Image height and width must be divisible by 32 for this encoder.")

    return config
