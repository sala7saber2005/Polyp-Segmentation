# morphology.py
# Binary morphology, hole filling, object selection, measurement and the decision rule
#
# Input and output masks: uint8 0/1
# NumPy versions are checked against OpenCV in tests/test_numpy_operations.py


import cv2
import numpy as np

from src.utils import check_odd_size

KERNEL_SHAPES = {
    "rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE, "cross": cv2.MORPH_CROSS,
}
OP_ORDERS = {
    "none": (),
    "erode": (cv2.MORPH_ERODE,),
    "dilate": (cv2.MORPH_DILATE,),
    "open": (cv2.MORPH_OPEN,),
    "close": (cv2.MORPH_CLOSE,),
    "open_then_close": (cv2.MORPH_OPEN, cv2.MORPH_CLOSE),
    "close_then_open": (cv2.MORPH_CLOSE, cv2.MORPH_OPEN),
}


def make_kernel(shape, size):
    """Create a size x size structuring element: rect, ellipse or cross."""
    if shape not in KERNEL_SHAPES:
        raise ValueError(f"shape must be one of {list(KERNEL_SHAPES)}, got {shape!r}")
    size = check_odd_size(size, minimum=1)
    return cv2.getStructuringElement(KERNEL_SHAPES[shape], (size, size))


# NumPy implementations


def erosion_numpy(mask, shape="rect", size=3):
    """
    Pixel = 1 if ALL pixels under the kernel are 1.
    Outside the image counts as 1, as in OpenCV, so objects at the border survive.
    """
    kernel = make_kernel(shape, size)
    height, width = mask.shape
    padded = np.pad(mask > 0, size // 2, constant_values=True)
    result = np.ones(mask.shape, dtype=bool)
    for row, column in np.argwhere(kernel):
        result &= padded[row:row + height, column:column + width]
    return result.astype(np.uint8)


def dilation_numpy(mask, shape="rect", size=3):
    """Pixel = 1 if ANY pixel under the kernel is 1. Outside the image counts as 0."""
    kernel = make_kernel(shape, size)
    height, width = mask.shape
    padded = np.pad(mask > 0, size // 2, constant_values=False)
    result = np.zeros(mask.shape, dtype=bool)
    for row, column in np.argwhere(kernel):
        result |= padded[row:row + height, column:column + width]
    return result.astype(np.uint8)


def opening_numpy(mask, shape="rect", size=3):
    """Erosion then dilation: removes small objects."""
    return dilation_numpy(erosion_numpy(mask, shape, size), shape, size)


def closing_numpy(mask, shape="rect", size=3):
    """Dilation then erosion: fills small gaps."""
    return erosion_numpy(dilation_numpy(mask, shape, size), shape, size)


# Mask refinement


def fill_mask_holes(mask):
    """Fill background regions that are not connected to the image border."""
    padded = np.pad(mask, 1)
    outside = padded.copy()
    cv2.floodFill(outside, None, (0, 0), 2)     # 2 = background reached from the border
    return (outside != 2).astype(np.uint8)[1:-1, 1:-1]


def remove_small_objects(mask, min_area):
    """Remove 8-connected objects with fewer than min_area pixels."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False                             # label 0 is the background
    return keep[labels].astype(np.uint8)


def keep_largest_object(mask):
    """Keep only the largest 8-connected object (the first one if two are equal)."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count == 1:
        return np.zeros_like(mask)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8)


def keep_most_confident_object(mask, probability):
    """
    Keep only the 8-connected object with the highest mean probability, an option
    for Pipelines D and F: the largest object is not always the polyp.
    """
    count, labels = cv2.connectedComponents(mask, connectivity=8)
    if count == 1:
        return np.zeros_like(mask)
    means = [probability[labels == label].mean() for label in range(1, count)]
    return (labels == 1 + int(np.argmax(means))).astype(np.uint8)


def refine_mask(mask, op_order="open_then_close", shape="ellipse", size=3, min_area=0,
                fill_holes=False, keep_largest=False):
    """Morphology, then hole filling, small-object removal and largest-object choice."""
    if op_order not in OP_ORDERS:
        raise ValueError(f"op_order must be one of {list(OP_ORDERS)}, got {op_order!r}")
    refined = (np.asarray(mask) > 0).astype(np.uint8)
    kernel = make_kernel(shape, size)
    for operation in OP_ORDERS[op_order]:
        refined = cv2.morphologyEx(refined, operation, kernel)
    if fill_holes:
        refined = fill_mask_holes(refined)
    if min_area > 1:
        refined = remove_small_objects(refined, min_area)
    if keep_largest:
        refined = keep_largest_object(refined)
    return refined


# Measurement and decision


def measure_objects(mask):
    """Return object count, total and largest area (pixels) and the box (x, y, w, h)."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count == 1:
        return {"count": 0, "total_area_px": 0, "largest_area_px": 0, "bbox": None}
    areas = stats[1:, cv2.CC_STAT_AREA]
    return {
        "count": count - 1,
        "total_area_px": int(areas.sum()),
        "largest_area_px": int(areas.max()),
        "bbox": tuple(int(value) for value in cv2.boundingRect(binary)),
    }


def decide(measurement):
    """Decision rule: a polyp is detected if the mask contains at least one object."""
    return "polyp detected" if measurement["count"] > 0 else "no polyp detected"
