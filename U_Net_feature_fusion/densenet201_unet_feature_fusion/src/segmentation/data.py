"""Dataset pairing, preprocessing, numerical scaling and tf.data pipelines."""
from __future__ import annotations

from pathlib import Path
import cv2
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _index_images(directory: str | Path) -> dict[str, Path]:
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    paths = sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: p.name.lower(),
    )
    if not paths:
        raise ValueError(f"No supported images found in: {directory}")
    result = {}
    for path in paths:
        if path.stem in result:
            raise ValueError(f"Duplicate image filename stem '{path.stem}' in {directory}")
        result[path.stem] = path
    return result


def pair_image_masks(image_dir: str | Path, mask_dir: str | Path):
    images = _index_images(image_dir)
    masks = _index_images(mask_dir)
    if images.keys() != masks.keys():
        missing_masks = sorted(images.keys() - masks.keys())
        missing_images = sorted(masks.keys() - images.keys())
        raise ValueError(
            "Image/mask filenames do not match. "
            f"Missing masks: {missing_masks[:8]}; missing images: {missing_images[:8]}"
        )
    stems = sorted(images, key=str.lower)
    return [images[s] for s in stems], [masks[s] for s in stems], stems


def load_numerical_csv(csv_path: str | Path, expected_rows: int, metadata_columns: int):
    frame = pd.read_csv(csv_path, header=None)
    if len(frame) != expected_rows:
        raise ValueError(
            f"{csv_path}: found {len(frame)} numerical rows for {expected_rows} images. "
            "Rows must correspond to images in sorted filename order."
        )
    if frame.shape[1] <= metadata_columns:
        raise ValueError(
            f"{csv_path}: expected numerical features after {metadata_columns} metadata columns."
        )
    values = frame.iloc[:, metadata_columns:].apply(pd.to_numeric, errors="raise").to_numpy(np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{csv_path}: numerical features contain NaN or infinite values.")
    return values


def load_split(image_dir, mask_dir, numerical_csv, image_size, metadata_columns):
    image_paths, mask_paths, stems = pair_image_masks(image_dir, mask_dir)
    numerical = load_numerical_csv(numerical_csv, len(image_paths), metadata_columns)
    height, width = image_size

    images, masks = [], []
    for image_path, mask_path in zip(image_paths, mask_paths):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        if mask is None:
            raise ValueError(f"Could not read mask: {mask_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

        images.append(image.astype(np.float32) / 255.0)
        masks.append((mask > 0).astype(np.float32)[..., np.newaxis])

    return (
        np.stack(images),
        np.stack(masks),
        numerical,
        stems,
    )


def fit_numerical_scaler(train_values: np.ndarray, val_values: np.ndarray):
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_values).astype(np.float32)
    val_scaled = scaler.transform(val_values).astype(np.float32)
    return train_scaled, val_scaled, scaler


def expand_numerical_features(values: np.ndarray, spatial_size: int = 16):
    """Repeat one numerical vector at every location of the bottleneck map."""
    return np.tile(values[:, np.newaxis, np.newaxis, :], (1, spatial_size, spatial_size, 1)).astype(np.float32)


def _augment_pair(image, mask):
    """Apply identical random geometric transforms to an image and its mask."""
    if tf.random.uniform(()) > 0.5:
        image, mask = tf.image.flip_left_right(image), tf.image.flip_left_right(mask)
    if tf.random.uniform(()) > 0.5:
        image, mask = tf.image.flip_up_down(image), tf.image.flip_up_down(mask)

    # Small paired translations/rotations are deliberately not introduced here:
    # this keeps the augmentation deterministic in geometry and avoids extra dependencies.
    image = tf.image.random_brightness(image, max_delta=0.08)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, mask


def make_dataset(images, masks, numerical_maps, batch_size, training=False, seed=42):
    dataset = tf.data.Dataset.from_tensor_slices(((images, numerical_maps), masks))
    if training:
        dataset = dataset.shuffle(len(images), seed=seed, reshuffle_each_iteration=True)
        def augment(inputs, mask):
            image, mask = _augment_pair(inputs[0], mask)
            return (image, inputs[1]), mask

        dataset = dataset.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset


def save_scaler(scaler, path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, path)


def load_scaler(path: str | Path):
    return joblib.load(path)
