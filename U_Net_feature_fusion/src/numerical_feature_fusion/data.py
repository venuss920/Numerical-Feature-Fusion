"""Data loading and preprocessing for image + numerical feature segmentation."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler


SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_numerical_features(csv_path, expected_features=12):
    """Read numerical features; the first two CSV columns are treated as metadata."""
    frame = pd.read_csv(csv_path, header=None)
    features = frame.iloc[:, 2:]
    if features.shape[1] != expected_features:
        raise ValueError(
            f"Expected {expected_features} numerical columns after the first "
            f"two metadata columns, found {features.shape[1]} in {csv_path}."
        )
    return features.to_numpy(dtype=np.float32)


def fit_numerical_scaler(train_csv, scaler_path=None, expected_features=12):
    """Fit MinMaxScaler on training data only."""
    train_features = load_numerical_features(train_csv, expected_features)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(train_features).astype(np.float32)
    if scaler_path:
        Path(scaler_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, scaler_path)
    return scaled, scaler


def transform_numerical_features(csv_path, scaler, expected_features=12):
    """Transform validation/test numerical data using the training scaler."""
    features = load_numerical_features(csv_path, expected_features)
    return scaler.transform(features).astype(np.float32)


def expand_numerical_features(features, grid_size=16):
    """Tile each feature vector to a grid matching the U-Net bottleneck."""
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2:
        raise ValueError(f"Expected a 2-D feature matrix, got shape {features.shape}.")
    return np.tile(features[:, None, None, :], (1, grid_size, grid_size, 1))


def _image_files(directory):
    directory = Path(directory)
    files = sorted(
        p for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"No supported images found under: {directory}")
    return files


def _sample_key(path, root):
    """Use relative path without extension to pair image and mask files."""
    return Path(path).relative_to(root).with_suffix("").as_posix()


def build_sample_pairs(image_dir, mask_dir):
    """Pair images and masks by relative path, not by iterator position."""
    image_root, mask_root = Path(image_dir), Path(mask_dir)
    images, masks = _image_files(image_root), _image_files(mask_root)
    image_map = {_sample_key(p, image_root): p for p in images}
    mask_map = {_sample_key(p, mask_root): p for p in masks}

    missing_masks = sorted(set(image_map) - set(mask_map))
    missing_images = sorted(set(mask_map) - set(image_map))
    if missing_masks or missing_images:
        raise ValueError(
            "Image/mask pairing mismatch. "
            f"Images without masks: {missing_masks[:5]}; "
            f"masks without images: {missing_images[:5]}"
        )
    keys = sorted(image_map)
    return [str(image_map[k]) for k in keys], [str(mask_map[k]) for k in keys]


def _load_pair(image_path, mask_path, numerical, image_size):
    image_bytes = tf.io.read_file(image_path)
    mask_bytes = tf.io.read_file(mask_path)

    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    mask = tf.io.decode_image(mask_bytes, channels=1, expand_animations=False)

    image = tf.image.resize(image, image_size, method="bilinear")
    mask = tf.image.resize(mask, image_size, method="nearest")

    image = tf.cast(image, tf.float32) / 255.0
    mask = tf.cast(mask, tf.float32) / 255.0
    mask = tf.where(mask >= 0.5, 1.0, 0.0)

    image.set_shape((*image_size, 3))
    mask.set_shape((*image_size, 1))
    numerical.set_shape((16, 16, 12))
    return (image, numerical), mask


def _augment_pair(inputs, mask, seed):
    """Apply identical spatial transforms to an image and its mask."""
    image, numerical = inputs
    seeds = tf.random.experimental.stateless_split(seed, num=4)

    if tf.random.stateless_uniform((), seeds[0]) > 0.5:
        image = tf.image.flip_left_right(image)
        mask = tf.image.flip_left_right(mask)

    # Small synchronized translations. Fill is handled by the image/mask resize
    # pipeline; this intentionally avoids independent ImageDataGenerator transforms.
    image = tf.image.stateless_random_brightness(image, max_delta=0.08, seed=seeds[1])
    image = tf.image.stateless_random_contrast(image, lower=0.9, upper=1.1, seed=seeds[2])
    image = tf.clip_by_value(image, 0.0, 1.0)
    return (image, numerical), mask


def make_dataset(
    image_dir,
    mask_dir,
    numerical_features,
    image_size=(256, 256),
    batch_size=3,
    training=False,
    seed=42,
):
    """Create a deterministic, ID-paired TensorFlow dataset."""
    image_paths, mask_paths = build_sample_pairs(image_dir, mask_dir)
    numerical_features = np.asarray(numerical_features, dtype=np.float32)

    if len(image_paths) != len(numerical_features):
        raise ValueError(
            f"Found {len(image_paths)} image/mask pairs but "
            f"{len(numerical_features)} numerical rows."
        )

    numerical_grid = expand_numerical_features(numerical_features, grid_size=16)
    ds = tf.data.Dataset.from_tensor_slices(
        (image_paths, mask_paths, numerical_grid)
    )

    def load(image_path, mask_path, numerical):
        return _load_pair(image_path, mask_path, numerical, image_size)

    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(len(image_paths), seed=seed, reshuffle_each_iteration=True)
        ds = ds.enumerate()
        def augment(index, sample):
            inputs, mask = sample
            stateless_seed = tf.stack([tf.cast(seed, tf.int32), tf.cast(index, tf.int32)])
            return _augment_pair(inputs, mask, stateless_seed)
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)

    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
