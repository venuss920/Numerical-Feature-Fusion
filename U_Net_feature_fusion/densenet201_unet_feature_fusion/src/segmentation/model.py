"""DenseNet201 encoder + U-Net decoder with numerical feature fusion."""
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input, Conv2D, Conv2DTranspose, BatchNormalization,
    Concatenate, Activation,
)
from tensorflow.keras.applications import DenseNet201


def conv_block(inputs, filters: int, name: str):
    x = Conv2D(
        filters, 3, padding="same", kernel_initializer="he_normal",
        use_bias=False, name=f"{name}_conv1",
    )(inputs)
    x = BatchNormalization(name=f"{name}_bn1")(x)
    x = Activation("relu", name=f"{name}_relu1")(x)
    x = Conv2D(
        filters, 3, padding="same", kernel_initializer="he_normal",
        use_bias=False, name=f"{name}_conv2",
    )(x)
    x = BatchNormalization(name=f"{name}_bn2")(x)
    return Activation("relu", name=f"{name}_relu2")(x)


def decoder_block(inputs, skip, filters: int, name: str):
    x = Conv2DTranspose(
        filters, kernel_size=2, strides=2, padding="same",
        name=f"{name}_upsample",
    )(inputs)
    x = Concatenate(name=f"{name}_skip_concat")([x, skip])
    return conv_block(x, filters, name)


def build_model(image_shape=(256, 256, 3), numerical_features=12, pretrained=True):
    if image_shape[0] % 32 or image_shape[1] % 32:
        raise ValueError("Image dimensions must be divisible by 32.")
    image_input = Input(shape=image_shape, name="rgb_image")
    numerical_input = Input(
        shape=(16, 16, numerical_features), name="numerical_feature_map"
    )

    encoder = DenseNet201(
        include_top=False,
        weights="imagenet" if pretrained else None,
        input_tensor=image_input,
    )

    # These feature maps correspond to 128, 64, 32 and 16 pixel resolutions
    # for a 256x256 input. pool4_relu is the 16x16 fusion bottleneck.
    skip_1 = image_input
    skip_2 = encoder.get_layer("conv1/relu").output
    skip_3 = encoder.get_layer("pool2_relu").output
    skip_4 = encoder.get_layer("pool3_relu").output
    bottleneck = encoder.get_layer("pool4_relu").output

    fused = Concatenate(axis=-1, name="numerical_feature_fusion")(
        [bottleneck, numerical_input]
    )

    x = decoder_block(fused, skip_4, 512, "decoder_1")
    x = decoder_block(x, skip_3, 256, "decoder_2")
    x = decoder_block(x, skip_2, 128, "decoder_3")
    x = decoder_block(x, skip_1, 64, "decoder_4")

    x = Conv2D(32, 3, padding="same", activation="relu", name="segmentation_refine")(x)
    output = Conv2D(1, 1, activation="sigmoid", name="segmentation_mask")(x)
    model = Model(
        inputs=[image_input, numerical_input],
        outputs=output,
        name="densenet201_unet_feature_fusion",
    )
    # The application model is connected through input_tensor, so its layers are
    # flattened into the outer Functional model rather than exposed as a nested model.
    model.backbone_layer_names = {layer.name for layer in encoder.layers}
    return model
