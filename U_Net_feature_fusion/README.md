
# Numerical Feature Fusion for Image Segmentation

A Python implementation of a U-Net-style binary segmentation model that combines RGB image information with a 12-dimensional numerical feature vector.

The network encodes the RGB image, fuses the numerical representation at the bottleneck, and decodes the combined representation using U-Net skip connections to predict a binary segmentation mask.

## Key features

- Dual-input segmentation model: RGB images + numerical features
- U-Net encoder-decoder with skip connections
- Bottleneck-level numerical feature fusion
- Dice loss for binary segmentation
- Configuration-driven training
- Separate modules for data processing, model, loss, and training
- No Jupyter Notebook required

## Architecture

```text
RGB image (256x256x3) ──> U-Net encoder ──> image bottleneck ─┐
                                                             ├─> feature fusion
Numerical features (16x16x12) ────────────────────────────────┘
                                                                  |
                                                        U-Net decoder
                                                     + skip connections
                                                                  |
                                                    Binary mask (256x256x1)
```

With the default configuration, the image bottleneck contains 1024 channels. Concatenating the 12 numerical feature channels produces a fused representation with 1036 channels.

## Repository structure

```text
Numerical-Feature-Fusion/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── default.yaml
├── docs/
│   └── DEVELOPMENT.md
├── src/
│   └── numerical_feature_fusion/
│       ├── __init__.py
│       ├── data.py
│       ├── model.py
│       ├── losses.py
│       └── train.py
└── tests/
    └── test_shapes.py
```

## Dataset format

Configure the following paths in `configs/default.yaml`:

```text
data/
├── train/
│   ├── image/
│   └── label/
├── val/
│   ├── image/
│   └── label/
└── numerical/
    ├── train.csv
    └── validation.csv
```

Each image must have a matching mask with the same relative path under the corresponding image and label roots. The CSV files are loaded without headers; the first two columns are treated as metadata and the remaining 12 columns as numerical features. Each CSV row must correspond to the sorted image/mask sample order.

Do not upload private or licensed datasets to the repository.

## Installation

Python 3.10 or later is recommended. Install dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux:

```bash
source .venv/bin/activate
```

Then:

```bash
pip install -r requirements.txt
```

## Configure and train

Edit `configs/default.yaml` to set the dataset paths and output locations.

Run:

```bash
PYTHONPATH=src python -m numerical_feature_fusion.train --config configs/default.yaml
```

Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m numerical_feature_fusion.train --config configs/default.yaml
```

Default training settings:

| Parameter | Default |
|---|---:|
| Image size | 256 × 256 |
| Numerical features | 12 |
| Numerical feature grid | 16 × 16 |
| Base filters | 64 |
| Batch size | 3 |
| Epochs | 50 |
| Learning rate | 0.00001 |
| Early stopping patience | 10 |
| Loss | Dice loss |
| Optimizer | Adam |

## Outputs

Training writes the following artifacts (paths configurable in YAML):

- `outputs/best_model.keras` – best checkpoint by validation loss
- `outputs/numerical_scaler.joblib` – fitted numerical feature scaler
- `outputs/history.csv` – training and validation metrics

## Tests

```bash
pip install pytest
PYTHONPATH=src pytest
```

## Developer documentation

See [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) for tensor contracts, data assumptions, training lifecycle, and implementation notes.

## Implementation note

This repository is a maintainable Python-module refactor of the research notebook. It preserves the main model concept and default tensor dimensions while improving data pairing, preprocessing, configuration, and training reproducibility. Validate the refactored pipeline against the original experiment before comparing reported metrics.
=======



[7] O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional Networks for Biomedical Image Segmentation,” May 2015.

>>>>>>> c6f892a82419330cf1fd0319ab2482b4759b15cc
