# Baseline Model – U-Net Architecture

## 1. Model Architecture

The third experiment evaluates a U-Net architecture for pixel-wise window segmentation using RGB images and numerical data.

Unlike the proposed DenseNet201 + U-Net architecture, this experiment uses the U-Net architecture as the segmentation network without the pre-trained DenseNet201 encoder.

The U-Net architecture follows an encoder-decoder structure. The encoder extracts image features at different spatial resolutions, while the decoder progressively reconstructs the segmentation output. Skip connections transfer spatial information from the encoder to the corresponding decoder layers.

The model incorporates RGB image information and numerical features to investigate their contribution to window segmentation.

## 2. Experimental Setup

| Parameter | Configuration |
|---|---|
| Total annotated images | 308 |
| Training dataset | Approximately 93% |
| Validation dataset | Approximately 7% |
| Input RGB image size | 256 × 256 × 3 |
| Ground-truth mask size | 256 × 256 × 1 |
| Numerical feature dimensions | 16 × 16 × 12 |
| Architecture | U-Net |
| Optimizer | Adam |
| Batch size | 3 |
| Development environment | Jupyter Notebook |
| CPU | Intel Core i5-7440HQ @ 2.80 GHz |
| RAM | 8 GB |

## 3. Training Hyperparameters

After several experiments, the following hyperparameters were selected for training the U-Net architecture.

| Hyperparameter | Value |
|---|---|
| Epochs | 50 |
| Batch size | 3 |
| Image resolution | 256 × 256 |
| Optimizer | Adam |
| Learning rate | 0.00001 |
| Training data | RGB images + numerical data |

## 4. Training and Validation Performance

The following table summarizes the evaluation metrics obtained at the end of the 50th epoch.

| Evaluation Metric | Training | Validation |
|---|---:|---:|
| Dice Loss | 0.1073 | 0.1129 |
| Precision | 0.9324 | 0.9225 |
| Recall | 0.8816 | 0.8505 |
| Mean IoU | 0.8308 | 0.8378 |

## 5. Results Discussion

The training and validation Dice Loss curves show a gradual decrease as the number of epochs increases. The relatively smooth learning curves indicate stable optimization throughout the training process.

The training and validation performance remain relatively close, suggesting that the model does not exhibit a substantial gap between its training and validation behaviour.

The U-Net architecture achieved a validation Mean IoU of **0.8378**, with a validation Dice Loss of 0.1129.

Although the model demonstrates relatively stable generalization behaviour, its overall segmentation performance is lower than that of the proposed DenseNet201 + U-Net architecture.

These results indicate that a conventional U-Net architecture can learn meaningful window segmentation features, but incorporating a pre-trained DenseNet201 encoder can provide stronger feature representations for this task.

## 6. Comparison with the Proposed Architecture

The following table compares the validation performance of the standalone U-Net architecture with the proposed DenseNet201 + U-Net architecture.

| Evaluation Metric | U-Net | DenseNet201 + U-Net |
|---|---:|---:|
| Validation Dice Loss | 0.1129 | 0.0645 |
| Validation Precision | 0.9225 | 0.9759 |
| Validation Recall | 0.8505 | 0.8781 |
| Validation Mean IoU | 0.8378 | 0.9213 |

### Key Observations

- The proposed DenseNet201 + U-Net architecture achieved a higher validation Mean IoU of 0.9213 compared with 0.8378 for the standalone U-Net.
- The proposed architecture achieved higher validation precision and recall.
- The validation Dice Loss was lower for the DenseNet201-based architecture.
- The standalone U-Net demonstrated relatively stable training and validation behaviour but achieved lower overall segmentation accuracy.

## 7. Conclusion

The experimental results demonstrate that the standalone U-Net architecture provides a reasonable baseline for window segmentation using RGB images and numerical features.

However, the proposed DenseNet201 + U-Net architecture achieves considerably better segmentation performance.

The validation Mean IoU improves from 0.8378 to 0.9213, corresponding to an improvement of approximately 8.35 percentage points.

This comparison highlights the benefits of using transfer learning with a pre-trained DenseNet201 encoder combined with a U-Net decoder for pixel-wise window segmentation.

## 8. Results Directory

Training and validation visualizations are stored in the following directory:

```text
results/
└── unet_model/
    ├── README.md
    ├── dice_loss.png
    └── mean_iou.png
```
