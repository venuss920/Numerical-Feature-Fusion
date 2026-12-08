"""Segmentation loss and metrics."""
import tensorflow as tf


def dice_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """Global soft Dice loss, following the supplied notebook's formulation."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    smooth = tf.constant(1e-5, dtype=tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    denominator = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred)
    dice = (2.0 * intersection + smooth) / (denominator + smooth)
    return 1.0 - dice


def dice_coefficient(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    smooth = tf.constant(1e-5, dtype=tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    denominator = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred)
    return (2.0 * intersection + smooth) / (denominator + smooth)


class ThresholdedMeanIoU(tf.keras.metrics.MeanIoU):
    """MeanIoU for a sigmoid output, thresholded into binary classes."""

    def __init__(self, threshold: float = 0.5, name: str = "mean_iou", **kwargs):
        super().__init__(num_classes=2, name=name, **kwargs)
        self.threshold = threshold

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_pred = tf.cast(y_pred >= self.threshold, tf.int32)
        y_true = tf.cast(y_true >= 0.5, tf.int32)
        return super().update_state(y_true, y_pred, sample_weight)
