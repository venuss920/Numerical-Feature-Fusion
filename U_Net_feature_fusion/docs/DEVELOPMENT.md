# Developer Guide

## Project structure

- `src/numerical_feature_fusion/data.py`: CSV loading, train-fitted scaling, image/mask pairing, preprocessing and TensorFlow datasets.
- `src/numerical_feature_fusion/model.py`: U-Net encoder-decoder and numerical feature fusion.
- `src/numerical_feature_fusion/losses.py`: Dice loss.
- `src/numerical_feature_fusion/train.py`: configuration-driven training entry point.
- `configs/default.yaml`: paths and training parameters.
- `tests/`: basic tensor-shape tests.

## Tensor contracts

| Tensor | Shape |
|---|---|
| RGB image | `(B, 256, 256, 3)` |
| Numerical features | `(B, 16, 16, 12)` |
| Binary mask | `(B, 256, 256, 1)` |
| Prediction | `(B, 256, 256, 1)` |

With the default `base_filters=64`, the image bottleneck has 1024 channels. Concatenating the 12 numerical channels yields a fused bottleneck with 1036 channels.

## Data assumptions

The CSV files are read without a header. The first two columns are treated as metadata and removed; the remaining 12 columns are numerical features. The scaler is fitted on training data and reused for validation data.

Images and masks are paired by their relative paths (without extensions). The directory structures below the image and mask roots must therefore correspond. Each numerical CSV row must match the corresponding sorted image/mask sample order. For robust datasets, add a shared sample-ID manifest and join on IDs.

Masks are resized with nearest-neighbour interpolation and thresholded to binary values. Geometric augmentation is applied synchronously to images and masks.

## Run training

```bash
pip install -r requirements.txt
```

Edit `configs/default.yaml`, then run:

```bash
PYTHONPATH=src python -m numerical_feature_fusion.train --config configs/default.yaml
```

On Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m numerical_feature_fusion.train --config configs/default.yaml
```

## Tests

```bash
pip install pytest
PYTHONPATH=src pytest
```

## Notes on refactoring

This is a Python-module refactor of the supplied notebook, not a byte-for-byte export. It preserves the dual-input U-Net concept, Dice loss, default image/numerical tensor dimensions, and principal training hyperparameters. It also makes several engineering changes:

- Removes machine-specific absolute paths.
- Fits numerical scaling on training data only.
- Pairs image/mask files by relative filename.
- Applies image/mask augmentation together.
- Derives dataset lengths from available files rather than hard-coding 287 and 21 samples.
- Saves the scaler and training history with the model checkpoint.

Validate the refactored pipeline against the original experiment before treating its metrics as directly comparable. In particular, verify numerical CSV row order against image sample order and confirm the binary mask encoding.
