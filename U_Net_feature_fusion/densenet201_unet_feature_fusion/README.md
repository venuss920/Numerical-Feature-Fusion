# DenseNet201–U-Net with Numerical Feature Fusion

A modular TensorFlow/Keras implementation of the image-segmentation research code supplied with this project.

The model combines:
- RGB image features extracted by an ImageNet-pretrained DenseNet201 encoder.
- Numerical features associated with each image, scaled with a training-fitted MinMaxScaler and expanded to a spatial feature map.
- A U-Net-style decoder with skip connections and a sigmoid segmentation output.

> **Research-code note:** The supplied notebook contains hard-coded Windows paths, duplicated inference code, fixed sample counts, inconsistent numerical feature dimensions in different cells, and a flatten/reshape operation that is dimensionally inconsistent. This repository keeps the intended DenseNet201 + U-Net + numerical-feature-fusion approach, while implementing the fusion as a spatial channel concatenation at the 16×16 bottleneck. Validate this implementation against your original experiment before reporting results.

## Repository layout

```text
densenet201_unet_feature_fusion/
├── configs/
│   └── default.json
├── data/
│   ├── train/
│   │   ├── images/
│   │   └── masks/
│   └── val/
│       ├── images/
│       └── masks/
├── models/
│   └── .gitkeep
├── outputs/
│   └── .gitkeep
├── scripts/
│   ├── train.py
│   └── predict.py
├── src/
│   └── segmentation/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── losses.py
│       ├── model.py
│       ├── train.py
│       └── inference.py
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

## 1. Environment

The original notebook used TensorFlow/Keras, OpenCV, NumPy, pandas, scikit-learn and Matplotlib. A TensorFlow 2.15 environment is a reasonable starting point for this legacy Keras code.

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU training, install a TensorFlow build compatible with your CUDA/cuDNN environment. Check the TensorFlow installation guide for the exact platform-specific requirements.

## 2. Dataset structure

Images and masks are paired by filename stem. Keep matching names in each directory.

```text
data/
├── train/
│   ├── images/
│   │   ├── image_001.png
│   │   └── image_002.png
│   └── masks/
│       ├── image_001.png
│       └── image_002.png
└── val/
    ├── images/
    └── masks/
```

Supported image formats: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`.

Masks are treated as binary: zero is background and any positive pixel value is foreground. They are resized using nearest-neighbour interpolation.

### Numerical features

Provide one CSV file for training and one for validation. Each CSV must have exactly one row per corresponding image, in the same **sorted filename order** as the image files.

The first two columns are treated as metadata and excluded, matching the notebook's `[:, :, :, 2:]` feature selection. All remaining columns are used as model features.

Numerical Data feature vector handling For training and Validation set
the numerical data is of form T he 12 columns of data are (Q = Quality, hdop = Horizontal Degree of Precision, ns = nanoseconds, IMU = Inertial Measurement Unit).

<img width="637" height="110" alt="image" src="https://github.com/user-attachments/assets/3670c2dd-1ab1-4bce-8059-5094a5930d45" />


Note: The table below is an example of an image.

image.png

For example, if the CSV has 14 columns, the model receives 12 numerical features per image.

```text
data/
├── train/
│   ├── images/
│   ├── masks/
│   └── numerical_features.csv
└── val/
    ├── images/
    ├── masks/
    └── numerical_features.csv
```

If your CSV does not have two metadata columns, change `metadata_columns` in `configs/default.json`.

**Important:** Confirm that each numerical row corresponds to the image with the same sorted position. The notebook does not define a reliable image-ID join, so this repository makes the ordering requirement explicit.

## 3. Configure the experiment

Edit `configs/default.json`:

```json
{
  "train_images": "data/train/images",
  "train_masks": "data/train/masks",
  "train_numerical_csv": "data/train/numerical_features.csv",
  "val_images": "data/val/images",
  "val_masks": "data/val/masks",
  "val_numerical_csv": "data/val/numerical_features.csv",
  "metadata_columns": 2,
  "image_height": 256,
  "image_width": 256,
  "batch_size": 3,
  "epochs": 40,
  "fine_tune_epochs": 50,
  "learning_rate": 0.0002,
  "fine_tune_learning_rate": 0.0001,
  "fine_tune_from_layer": 40,
  "threshold": 0.5,
  "validation_fraction": 0.0,
  "seed": 42,
  "augmentation": true,
  "checkpoint_dir": "outputs/checkpoints",
  "history_dir": "outputs/history",
  "model_dir": "models"
}
```

The numerical feature count is inferred from the CSV after excluding the configured metadata columns. The model requires the input dimensions to be divisible by 32; the default 256×256 input meets this requirement.

## 4. Train

From the repository root:

```bash
python scripts/train.py --config configs/default.json
```

The first training stage freezes the DenseNet201 encoder. The optional fine-tuning stage unfreezes layers from `fine_tune_from_layer` onward and continues training at a lower learning rate.

Outputs include:
- Best checkpoint for each stage.
- Final Keras model.
- Fitted numerical-feature scaler (`.joblib`).
- Training history (`.json`).
- Loss and metric plots.

## 5. Predict

```bash
python scripts/predict.py \
  --config configs/default.json \
  --image path/to/image.png \
  --numerical-csv path/to/numerical_features.csv \
  --row-index 0 \
  --model models/segmentation_model.keras \
  --scaler models/numerical_scaler.joblib \
  --output outputs/predictions
```

The numerical CSV supplied to prediction must use the same column layout as training. `--row-index` selects the numerical row associated with the image.

## 6. Model inputs and output

| Input | Shape |
|---|---|
| RGB image | `(batch, 256, 256, 3)` |
| Numerical feature map | `(batch, 16, 16, number_of_features)` |
| Predicted mask | `(batch, 256, 256, 1)` |

The numerical vector is MinMax-scaled using the scaler fitted on training data, then repeated spatially to form a 16×16 feature map. It is concatenated with DenseNet201's 16×16 `pool4_relu` feature map.

## 7. Notes before publishing

- Do not commit proprietary images, numerical CSVs, trained weights, credentials, or confidential project data.
- The `.gitignore` excludes common datasets, model weights, and generated outputs.
- Add a citation to the relevant paper/publication if this implementation is based on published work.
- Record the exact TensorFlow, CUDA, GPU and dataset versions used for every reported experiment.
- The original notebook used `model_u_net_41.h5`, `model_u_net_42.h5`, `model_u_net_27.h5` and `model_u_net_21.h5` in different cells. Those files are not included; configure the correct trained model for reproduction.

## 8. Limitations / checks required

1. **Numerical feature ordering:** The original notebook uses positional CSV rows. Verify row-to-image alignment.
2. **Feature count:** Training code in the notebook uses 12 numerical features after dropping two columns, while one inference cell reshapes to 14. This project infers the feature count from training CSV and rejects inconsistent inference input.
3. **Preprocessing:** Images are RGB and scaled to `[0, 1]`, following the notebook's generator rescaling. DenseNet201's canonical ImageNet preprocessing is not applied, to preserve the notebook's input convention. Evaluate whether using `tf.keras.applications.densenet.preprocess_input` improves your results before changing the experiment.
4. **Augmentation:** Image and mask receive the same geometric transform. Masks use nearest-neighbour interpolation and are re-binarized.
5. **Architecture:** The notebook's flatten/concatenate/reshape sequence cannot produce the declared `(16, 16, 1804)` tensor from the flattened inputs. The repository uses a spatial feature-map concatenation, which matches the apparent intended bottleneck fusion.
6. **Metrics:** MeanIoU is computed after thresholding the predicted binary mask.

This is a cleaned research project scaffold, not a claim that the original experiment has been exactly reproduced. Run it on a small subset first and compare intermediate shapes, loss curves and validation metrics.
