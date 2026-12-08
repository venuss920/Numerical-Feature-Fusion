"""Loss functions for binary image segmentation."""

import tensorflow as tf


def dice_loss(y_true, y_pred, smooth=1e-5):
    """Global soft Dice loss, matching the supplied notebook formulation."""
    y_true = tf.cast(y_true, y_pred.dtype)
    intersection = tf.reduce_sum(y_true * y_pred)
    denominator = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred)
    dice = (2.0 * intersection + smooth) / (denominator + smooth)
    return 1.0 - dice
