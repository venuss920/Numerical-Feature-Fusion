
# Proposed Model – Pre-trained DenseNet201 + U-Net Decoder

## 1. Model Architecture

The proposed model combines a pre-trained DenseNet201 architecture as the encoder with a U-Net decoder for pixel-wise window segmentation.

DenseNet201 is used to extract hierarchical image features, while the U-Net decoder progressively reconstructs the spatial resolution to generate the final segmentation mask.

The model incorporates both RGB image information and numerical features to improve window detection and segmentation performance.

## 2. Experimental Setup

| Parameter | Configuration |
|---|---|
| Total annotated images | 308 |
| Training dataset | Approximately 93% |
| Validation dataset | Approximately 7% |
| Input RGB image size | 256 × 256 × 3 |
| Ground-truth mask size | 256 × 256 × 1 |
| Numerical feature dimensions | 16 × 16 × 12 |
| Encoder | Pre-trained DenseNet201 |
| Decoder | U-Net |
| Optimizer | Adam |
| Batch size | 3 |
| Development environment | Jupyter Notebook |
| CPU | Intel Core i5-7440HQ @ 2.80 GHz |
| RAM | 8 GB |

## 3. Experiment 1 – Proposed Model Training

The first experiment evaluates the proposed DenseNet201 + U-Net architecture using RGB images and numerical data.

### Training Hyperparameters

| Hyperparameter | Value |
|---|---|
| Epochs | 40 |
| Batch size | 3 |
| Image resolution | 256 × 256 |
| Optimizer | Adam |
| Learning rate | 0.0002 |
| Encoder | Pre-trained DenseNet201 |
| Decoder | U-Net |

### Training and Validation Performance

| Metric | Training | Validation |
|---|---:|---:|
| Dice Loss | 0.0480 | 0.0645 |
| Precision | 0.9864 | 0.9759 |
| Recall | 0.9176 | 0.8781 |
| Mean IoU | 0.9378 | 0.9213 |

### Results Discussion

The training and validation Dice Loss decreased as the number of epochs increased, indicating that the model progressively learned meaningful segmentation features.

The proposed architecture achieved a validation Mean IoU of **0.9213**, demonstrating its ability to accurately segment windows from the input RGB images and numerical features.

The difference between training and validation performance indicates a certain degree of overfitting. Nevertheless, the validation results demonstrate strong segmentation performance.

## 4. Experiment 2 – Fine-Tuning the Proposed Model

In the second experiment, the pre-trained DenseNet201 encoder was fine-tuned by freezing its first 40 layers. The remaining trainable layers were adapted to the window segmentation dataset.

### Fine-Tuning Hyperparameters

| Hyperparameter | Value |
|---|---|
| Maximum epochs | 50 |
| Best epoch | 19 |
| Batch size | 3 |
| Image resolution | 256 × 256 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Frozen encoder layers | First 40 |
| Encoder | Pre-trained DenseNet201 |
| Decoder | U-Net |

### Training and Validation Performance

| Metric | Training | Validation |
|---|---:|---:|
| Dice Loss | 0.0369 | 0.0598 |
| Precision | 0.9933 | 0.9740 |
| Recall | 0.9207 | 0.9072 |
| Mean IoU | 0.9450 | 0.9160 |

### Results Discussion

Fine-tuning improved the training performance, achieving a Mean IoU of 0.9450 and a Dice Loss of 0.0369.

On the validation dataset, the model achieved a Mean IoU of **0.9160** and a Dice Loss of 0.0598.

Although fine-tuning improved the validation recall from 0.8781 to 0.9072, the validation Mean IoU decreased slightly compared with the original proposed model.

This suggests that fine-tuning improved the detection of window pixels but did not improve overall segmentation generalization.

## 5. Comparison of Proposed Model Experiments

| Evaluation Metric | Original Training | Fine-Tuned Model |
|---|---:|---:|
| Best Epoch | 40 | 19 |
| Training Dice Loss | 0.0480 | 0.0369 |
| Validation Dice Loss | 0.0645 | 0.0598 |
| Training Precision | 0.9864 | 0.9933 |
| Validation Precision | 0.9759 | 0.9740 |
| Training Recall | 0.9176 | 0.9207 |
| Validation Recall | 0.8781 | 0.9072 |
| Training Mean IoU | 0.9378 | 0.9450 |
| Validation Mean IoU | 0.9213 | 0.9160 |

## 6. Conclusion

The experiments demonstrate the effectiveness of the proposed DenseNet201 encoder and U-Net decoder architecture for pixel-wise window segmentation.

The original proposed model achieved the highest validation Mean IoU of **0.9213**, while the fine-tuned model achieved a validation Mean IoU of 0.9160.

Despite the improvement in training metrics after fine-tuning, the original pre-trained model demonstrated slightly better overall validation segmentation performance.

These results indicate that the pre-trained DenseNet201 feature representations provide a strong foundation for window segmentation when combined with a U-Net decoder and numerical feature fusion.

## 7. Results Directory

Training and validation visualizations are stored in the following directory:

```text
results/
└── proposed_model/
    ├── README.md
    ├── dice_loss.png
    ├── mean_iou.png
    ├── fine_tuned_dice_loss.png
    └── fine_tuned_mean_iou.png
```
