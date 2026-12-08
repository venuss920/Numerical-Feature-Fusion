"""Command-line training entry point."""

import argparse
from pathlib import Path
import yaml
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.metrics import BinaryAccuracy, Precision, Recall, MeanIoU
from tensorflow.keras.optimizers import Adam

from numerical_feature_fusion.data import (
    fit_numerical_scaler,
    transform_numerical_features,
    make_dataset,
)
from numerical_feature_fusion.losses import dice_loss
from numerical_feature_fusion.model import build_model


def load_config(path):
    with open(path, "r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def train(config):
    seed = int(config.get("seed", 42))
    tf.keras.utils.set_random_seed(seed)

    data_cfg = config["data"]
    train_features, scaler = fit_numerical_scaler(
        data_cfg["train_numerical_csv"],
        config["outputs"]["scaler"],
        expected_features=data_cfg.get("numerical_features", 12),
    )
    val_features = transform_numerical_features(
        data_cfg["validation_numerical_csv"],
        scaler,
        expected_features=data_cfg.get("numerical_features", 12),
    )

    image_size = tuple(data_cfg.get("image_size", [256, 256]))
    batch_size = int(config["training"].get("batch_size", 3))

    train_ds = make_dataset(
        data_cfg["train_image_dir"], data_cfg["train_mask_dir"], train_features,
        image_size=image_size, batch_size=batch_size, training=True, seed=seed,
    )
    val_ds = make_dataset(
        data_cfg["validation_image_dir"], data_cfg["validation_mask_dir"], val_features,
        image_size=image_size, batch_size=batch_size, training=False, seed=seed,
    )

    model = build_model(
        image_shape=(*image_size, 3),
        numerical_shape=(16, 16, data_cfg.get("numerical_features", 12)),
        base_filters=int(config["model"].get("base_filters", 64)),
    )
    model.compile(
        optimizer=Adam(learning_rate=float(config["training"].get("learning_rate", 1e-5))),
        loss=dice_loss,
        metrics=[
            BinaryAccuracy(threshold=0.5, name="binary_accuracy"),
            Precision(name="precision"),
            Recall(name="recall"),
            MeanIoU(num_classes=2, name="mean_iou"),
        ],
    )
    model.summary()

    checkpoint_path = Path(config["outputs"]["checkpoint"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=int(config["training"].get("early_stopping_patience", 10)),
            restore_best_weights=True,
        ),
        ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=int(config["training"].get("epochs", 50)),
        callbacks=callbacks,
    )

    history_path = Path(config["outputs"].get("history_csv", "outputs/history.csv"))
    history_path.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    pd.DataFrame(history.history).to_csv(history_path, index=False)
    return history


def main():
    parser = argparse.ArgumentParser(description="Train the Numerical Feature Fusion U-Net.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML configuration.")
    args = parser.parse_args()
    train(load_config(args.config))


if __name__ == "__main__":
    main()
