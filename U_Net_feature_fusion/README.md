<<<<<<< HEAD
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
# Master's Thesis Overview

# Title: Detection of Windows in Outdoor RGB Images via Camera Behavior Mode.

# Motivation and Introduction:
1. Building representation according to the CityGML standard with Level-of-detail (LOD) [1].

![image](https://github.com/user-attachments/assets/ac7bc20e-c901-4801-878d-137a1ce38a4c)

2. Germany has overall LOD2
- No facade Information

3. Thesis goal: detecting the windows (glass)
- State of the art: thermal cameras,
- New: RGB cameras + Camera behavior model.


# Research Objectives:
1. Semantic analysis of the windows (Glass).

2. Use a Pre-trained model.

3. Apply State-of-the-Art Deep learning-based models.

4. Examining the mean intersection over union.

5. Semantic analysis - -with two inputs (Numerical + Image) and segmentation as output


# Experimental Setup for Data Acquisition: - https://www.iwt-bodensee.de/mobilitaet/ 

![image](https://github.com/user-attachments/assets/b67d9c0e-5bc1-4632-a4eb-5efd88cac9ca)


   
# Considerations for Object Segmentation:
1. Multi-perspective exposures and data from events [2].

2.  Fusion approach from FGT-NET [5].


3. Fusion while performing Semantic Segmentation (which is Pixel-wise classification).


4. Transfer learning and fine-tuning  for better optimization of results.

 
5. Encoder – Pre-trained model DenseNet201 [6].


6. Decoder – U_net [7].


# Implementation - Feature Fusion (Numerical information with Image Data)
![image](https://github.com/user-attachments/assets/8d71ad1c-bf2d-476c-9bed-923164cd876c)

# Proposed Approach
![image](https://github.com/user-attachments/assets/0bfdffc0-d206-433f-b44e-6d0eb8fe3f3d)



# An instance of Numerical Feature Vector data -
The 12 columns of data are 
(Q = Quality, hdop = Horizontal Degree of 
Precision, ns = nanoseconds, IMU = Inertial Measurement Unit). Note: The table below is an 
example of an image.

![image](https://github.com/user-attachments/assets/2bb1f7ce-66f5-4ebb-a228-c8e755616856)


# Custom Dataset of window glasses. 

1. Images – standard RGB images without depth information of images rather than depth information we would use different numerical data captured from the sensors, the image captured during daytime with the approach; For a better understanding of the complicated scenarios, the image data with event information (Numerical data) in addition to the multi-view perspective of the images would be captured [2]

![image](https://github.com/user-attachments/assets/1f4d58fb-0c82-48bc-928e-231c9539aea3)


# Outcomes and Discussion

- Numerical data related to images has been fused.

- Outdoor environment – Presence of sunlight and a little bit of cloudy atmosphere.

- Multi-view viewpoints of the windows in a complex scene are captured.

- Numerical data – data from events.

- Proposed Model = almost 89 percent mean intersection over union.

- Proposed model without fusion (only image) = almost 95 percent mean intersection over union.

- U_Net with fusion = almost 78 percent mean intersection over union.

- U_net only images = almost 76 percent mean intersection over union.





# References:

[1] G. Gröger, T. Kolbe, A. Czerwinski, C. Nagel, and P. Henning, “Open GIS city geography markup language (City GML) encoding standard,” Aug. 2008.


[2] L. Yu et al., “Progressive Glass Segmentation,” IEEE Transactions on Image Processing, vol. 31, pp. 2920–2933, 2022, doi: 10.1109/TIP.2022.3162709. 


[3] J. Lin, Y. H. Yeung, and R. W. H. Lau, “Depth-aware Glass Surface Detection with Cross-modal Context Mining,” Jun. 2022. 


[4] H. Mei et al., “Don’t Hit Me! Glass Detection in Real-World Scenes,” in 2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), IEEE, Jun. 2020, pp. 3684–3693. doi: 10.1109/CVPR42600.2020.00374.


[5] T. Zhang et al., “A Feature Fusion Method with Guided Training for Classification Tasks,” Comput Intell Neurosci, vol. 2021, pp. 1–11, Apr. 2021, doi: 10.1155/2021/6647220.


[6] G. Huang, Z. Liu, L. van der Maaten, and K. Q. Weinberger, “Densely Connected Convolutional Networks,” Aug. 2016.


[7] O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional Networks for Biomedical Image Segmentation,” May 2015.

>>>>>>> c6f892a82419330cf1fd0319ab2482b4759b15cc
