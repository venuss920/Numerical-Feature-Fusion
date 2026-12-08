"""U-Net encoder-decoder with numerical feature fusion at the bottleneck."""

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPool2D,
    Conv2DTranspose,
    Flatten,
    Reshape,
    Concatenate,
)


def convolutional_block(inputs, filters, pooling=True):
    x = Conv2D(
        filters, 3, activation="relu", strides=1, padding="same",
        kernel_initializer="he_normal",
    )(inputs)
    x = Conv2D(
        filters, 3, activation="relu", strides=1, padding="same",
        kernel_initializer="he_normal",
    )(x)
    return MaxPool2D((2, 2))(x) if pooling else x


def decoder_block(inputs, skip, filters):
    x = Conv2DTranspose(filters, 3, strides=2, padding="same")(inputs)
    x = Concatenate(axis=-1)([x, skip])
    x = Conv2D(
        filters, 3, activation="relu", padding="same",
        kernel_initializer="he_normal",
    )(x)
    x = Conv2D(
        filters, 3, activation="relu", padding="same",
        kernel_initializer="he_normal",
    )(x)
    return x


def build_model(
    image_shape=(256, 256, 3),
    numerical_shape=(16, 16, 12),
    base_filters=64,
):
    """Build the dual-input segmentation network.

    The default architecture follows the supplied research notebook:
    4 encoder blocks, a 16x16 bottleneck, flattened feature concatenation,
    and 4 decoder stages with U-Net skip connections.
    """
    image_input = Input(shape=image_shape, name="rgb_image")
    numerical_input = Input(shape=numerical_shape, name="numerical_features")

    enc1 = convolutional_block(image_input, base_filters, pooling=True)       # 128
    enc2 = convolutional_block(enc1, base_filters * 2, pooling=True)          # 64
    enc3 = convolutional_block(enc2, base_filters * 4, pooling=True)           # 32
    enc4 = convolutional_block(enc3, base_filters * 8, pooling=True)           # 16
    bottleneck = convolutional_block(enc4, base_filters * 16, pooling=False)  # 16

    image_vector = Flatten(name="flatten_image_bottleneck")(bottleneck)
    numerical_vector = Flatten(name="flatten_numerical_features")(numerical_input)
    fused_vector = Concatenate(axis=-1, name="feature_fusion")(
        [image_vector, numerical_vector]
    )

    bottleneck_channels = base_filters * 16 + numerical_shape[-1]
    fused = Reshape(
        (numerical_shape[0], numerical_shape[1], bottleneck_channels),
        name="reshape_fused_features",
    )(fused_vector)

    dec1 = decoder_block(fused, enc3, bottleneck_channels // 2)
    dec2 = decoder_block(dec1, enc2, bottleneck_channels // 4)
    dec3 = decoder_block(dec2, enc1, bottleneck_channels // 8)
    dec4 = decoder_block(dec3, image_input, bottleneck_channels // 16)

    x = Conv2D(
        bottleneck_channels // 32, 3, activation="relu", padding="same",
        kernel_initializer="he_normal",
    )(dec4)
    output = Conv2D(1, 1, activation="sigmoid", padding="same", name="segmentation_mask")(x)

    return Model(
        inputs=[image_input, numerical_input],
        outputs=output,
        name="numerical_feature_fusion_unet",
    )
