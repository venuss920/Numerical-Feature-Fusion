"""Training orchestration and experiment artifact management."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

from .data import (
    load_split, fit_numerical_scaler, expand_numerical_features,
    make_dataset, save_scaler,
)
from .losses import dice_loss, dice_coefficient, ThresholdedMeanIoU
from .model import build_model


def _compile(model, learning_rate, threshold):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=dice_loss,
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="binary_accuracy", threshold=threshold),
            tf.keras.metrics.Precision(name="precision", thresholds=threshold),
            tf.keras.metrics.Recall(name="recall", thresholds=threshold),
            ThresholdedMeanIoU(threshold=threshold),
            dice_coefficient,
        ],
    )


def _save_history(history, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            {key: [float(value) for value in values] for key, values in history.history.items()},
            file, indent=2,
        )


def _plot_history(history, output_dir, stage):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for metric in ("loss", "mean_iou", "dice_coefficient"):
        if metric not in history.history:
            continue
        plt.figure(figsize=(8, 5))
        plt.plot(history.history[metric], label=f"train_{metric}")
        val_key = f"val_{metric}"
        if val_key in history.history:
            plt.plot(history.history[val_key], label=f"val_{metric}")
        plt.xlabel("Epoch")
        plt.ylabel(metric)
        plt.title(f"{stage}: {metric}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"{stage}_{metric}.png", dpi=150)
        plt.close()


def train(config: dict):
    seed = int(config.get("seed", 42))
    tf.keras.utils.set_random_seed(seed)

    image_size = (int(config["image_height"]), int(config["image_width"]))
    train_images, train_masks, train_numbers, train_names = load_split(
        config["train_images"], config["train_masks"], config["train_numerical_csv"],
        image_size, int(config["metadata_columns"]),
    )
    val_images, val_masks, val_numbers, val_names = load_split(
        config["val_images"], config["val_masks"], config["val_numerical_csv"],
        image_size, int(config["metadata_columns"]),
    )

    if train_numbers.shape[1] != val_numbers.shape[1]:
        raise ValueError("Training and validation numerical feature counts do not match.")

    train_numbers, val_numbers, scaler = fit_numerical_scaler(train_numbers, val_numbers)
    train_maps = expand_numerical_features(train_numbers)
    val_maps = expand_numerical_features(val_numbers)

    batch_size = int(config["batch_size"])
    train_ds = make_dataset(
        train_images, train_masks, train_maps, batch_size,
        training=bool(config.get("augmentation", True)), seed=seed,
    )
    val_ds = make_dataset(val_images, val_masks, val_maps, batch_size, training=False)

    model = build_model(
        image_shape=(image_size[0], image_size[1], 3),
        numerical_features=train_numbers.shape[1],
        pretrained=True,
    )

    checkpoint_dir = Path(config.get("checkpoint_dir", "outputs/checkpoints"))
    history_dir = Path(config.get("history_dir", "outputs/history"))
    model_dir = Path(config.get("model_dir", "models"))
    for directory in (checkpoint_dir, history_dir, model_dir):
        directory.mkdir(parents=True, exist_ok=True)

    threshold = float(config.get("threshold", 0.5))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_dir / "stage1_best.keras"),
            monitor="val_loss", save_best_only=True,
        ),
        tf.keras.callbacks.CSVLogger(str(history_dir / "stage1_log.csv")),
    ]

    # Stage 1: frozen DenseNet201 encoder.
    backbone_names = getattr(model, "backbone_layer_names", set())
    for layer in model.layers:
        if layer.name in backbone_names:
            layer.trainable = False
    _compile(model, float(config["learning_rate"]), threshold)
    history_1 = model.fit(
        train_ds, validation_data=val_ds, epochs=int(config["epochs"]), callbacks=callbacks
    )
    _save_history(history_1, history_dir / "stage1_history.json")
    _plot_history(history_1, history_dir, "stage1")

    # Stage 2: fine-tune the requested tail of the DenseNet201 encoder.
    fine_tune_epochs = int(config.get("fine_tune_epochs", 0))
    if fine_tune_epochs > 0:
        backbone_layers = [layer for layer in model.layers if layer.name in backbone_names]
        start = int(config.get("fine_tune_from_layer", 40))
        for index, layer in enumerate(backbone_layers):
            layer.trainable = index >= start

        _compile(model, float(config.get("fine_tune_learning_rate", 1e-4)), threshold)
        callbacks_2 = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_dir / "stage2_best.keras"),
                monitor="val_loss", save_best_only=True,
            ),
            tf.keras.callbacks.CSVLogger(str(history_dir / "stage2_log.csv")),
        ]
        history_2 = model.fit(
            train_ds, validation_data=val_ds, epochs=fine_tune_epochs, callbacks=callbacks_2
        )
        _save_history(history_2, history_dir / "stage2_history.json")
        _plot_history(history_2, history_dir, "stage2")

    final_model_path = model_dir / "segmentation_model.keras"
    model.save(final_model_path)
    save_scaler(scaler, model_dir / "numerical_scaler.joblib")

    print(f"Training images: {len(train_names)}")
    print(f"Validation images: {len(val_names)}")
    print(f"Numerical features per image: {train_numbers.shape[1]}")
    print(f"Saved model: {final_model_path}")
    print(f"Saved scaler: {model_dir / 'numerical_scaler.joblib'}")
    return model
