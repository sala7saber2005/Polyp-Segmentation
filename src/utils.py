# utils.py
# Small image helpers shared by the processing modules


import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# Border names used in this project -> np.pad modes. They match the OpenCV borders
# BORDER_REFLECT_101, BORDER_REPLICATE and BORDER_CONSTANT (0).
BORDER_MODES = {"reflect": "reflect", "replicate": "edge", "zero": "constant"}


def to_grayscale(image):
    """Return a 2D uint8 image from an RGB or grayscale uint8 image."""
    if image.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 image, got {image.dtype}")
    if image.ndim == 2:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    raise ValueError(f"Expected a grayscale or RGB image, got shape {image.shape}")


def to_uint8(values):
    """Round to the nearest integer and clip to uint8 0-255."""
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def apply_channelwise(image, function):
    """Apply a 2D function to a grayscale image or to every channel of an RGB image."""
    if image.ndim == 2:
        return function(image)
    return np.stack([function(image[..., i]) for i in range(image.shape[2])], axis=-1)


def check_odd_size(size, minimum=3):
    """Return size if it is an odd integer >= minimum, otherwise raise ValueError."""
    if not isinstance(size, (int, np.integer)) or size < minimum or size % 2 == 0:
        raise ValueError(f"Size must be an odd integer >= {minimum}, got {size!r}")
    return int(size)


def extract_windows(channel, size, border="reflect"):
    """
    Return the size x size neighbourhood of every pixel, shape (H, W, size, size).
    Padding P = (F - 1) / 2 and stride S = 1 keep the size: (N - F + 2P) / S + 1 = N.
    """
    if border not in BORDER_MODES:
        raise ValueError(f"border must be one of {list(BORDER_MODES)}, got {border!r}")
    padded = np.pad(channel, check_odd_size(size) // 2, mode=BORDER_MODES[border])
    return sliding_window_view(padded, (size, size))
