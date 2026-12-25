# unet.py
# Pipeline F model: U-Net in TensorFlow / Keras (architecture and prediction)
# Training is in train.py


import logging
import os
from functools import lru_cache

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # hide information messages
# TensorFlow warns on Windows that it has no GPU support; the project runs on the CPU
logging.getLogger("tensorflow").setLevel(logging.ERROR)
# oneDNN makes training about 2x faster on a CPU, but with TensorFlow 2.22 on Windows it
# needs 10 s for ONE image (0.1 s without it). train.py turns it on, prediction does not.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import keras
import tensorflow as tf
from keras import layers

from src.config import WORK_SIZE, project_path

MODEL_PATH = project_path("models") / "pipeline_f_unet.keras"


def double_conv(x, channels):
    """Two 3x3 convolutions (zero padding), each with batch normalization and ReLU."""
    for _ in range(2):
        x = layers.Conv2D(channels, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.ReLU()(x)
    return x


def build_unet(base_channels, dropout):
    """U-Net with 4 down-sampling steps and skip connections; outputs probabilities."""
    width, height = WORK_SIZE
    inputs = keras.Input((height, width, 3))
    skips, x = [], inputs
    for level in range(4):                                  # encoder
        x = double_conv(x, base_channels * 2 ** level)
        skips.append(x)
        x = layers.MaxPooling2D(2)(x)
    x = double_conv(x, base_channels * 16)                  # bottleneck
    x = layers.SpatialDropout2D(dropout)(x)
    for level in reversed(range(4)):                        # decoder
        x = layers.Conv2DTranspose(base_channels * 2 ** level, 2, strides=2)(x)
        x = layers.Concatenate()([skips[level], x])
        x = double_conv(x, base_channels * 2 ** level)
    outputs = layers.Conv2D(1, 1, activation="sigmoid")(x)
    return keras.Model(inputs, outputs, name="unet")


def scale_images(images):
    """Turn uint8 images into float32 values in [-1, 1]."""
    return tf.cast(images, tf.float32) / 127.5 - 1.0


@lru_cache(maxsize=1)
def load_model():
    """Load the trained model once and compile its forward pass into a graph."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Train it with src/train.py")
    model = keras.saving.load_model(MODEL_PATH, compile=False)
    return tf.function(lambda images: model(images, training=False))


def predict_probability(images, model):
    """Return the (N, H, W) float32 polyp probabilities of N uint8 RGB images."""
    return model(scale_images(images))[..., 0].numpy()
