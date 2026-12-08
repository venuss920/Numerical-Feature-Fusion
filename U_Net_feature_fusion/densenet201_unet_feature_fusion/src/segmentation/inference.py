"""Single-image segmentation inference."""
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt

from .data import load_scaler, expand_numerical_features
from .losses import dice_loss, dice_coefficient, ThresholdedMeanIoU


def predict_image(
    image_path,
    numerical_csv,
    row_index,
    model_path,
    scaler_path,
    output_dir,
    image_size=(256, 256),
    metadata_columns=2,
    threshold=0.5,
):
    image_path = Path(image_path)
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")
    original_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    height, width = image_size
    resized = cv2.resize(original_rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    image_tensor = (resized.astype(np.float32) / 255.0)[np.newaxis, ...]

    frame = pd.read_csv(numerical_csv, header=None)
    if row_index < 0 or row_index >= len(frame):
        raise IndexError(f"row-index {row_index} is outside the numerical CSV.")
    values = frame.iloc[[row_index], metadata_columns:].apply(
        pd.to_numeric, errors="raise"
    ).to_numpy(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Selected numerical row contains NaN or infinite values.")

    scaler = load_scaler(scaler_path)
    if values.shape[1] != scaler.n_features_in_:
        raise ValueError(
            f"Expected {scaler.n_features_in_} numerical features after metadata columns, "
            f"received {values.shape[1]}."
        )
    scaled = scaler.transform(values).astype(np.float32)
    numerical_map = expand_numerical_features(scaled)

    model = tf.keras.models.load_model(
        model_path,
        custom_objects={
            "dice_loss": dice_loss,
            "dice_coefficient": dice_coefficient,
            "ThresholdedMeanIoU": ThresholdedMeanIoU,
        },
        compile=False,
    )
    prediction = model.predict([image_tensor, numerical_map], verbose=0)[0, ..., 0]
    binary_mask = (prediction >= threshold).astype(np.uint8) * 255
    full_mask = cv2.resize(
        binary_mask, (original_rgb.shape[1], original_rgb.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_path = output_dir / f"{image_path.stem}_mask.png"
    comparison_path = output_dir / f"{image_path.stem}_comparison.png"
    cv2.imwrite(str(mask_path), full_mask)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(original_rgb)
    axes[0].set_title("Input image")
    axes[1].imshow(full_mask, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Predicted mask")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(comparison_path, dpi=150)
    plt.close(figure)

    return mask_path, comparison_path
