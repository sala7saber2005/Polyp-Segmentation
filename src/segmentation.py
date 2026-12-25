# segmentation.py
# Edge, point and line detection, Hough transform, thresholding and the region of interest
#
# Input: uint8 0-255 (RGB images are converted to gray)
# Output: response maps uint8 0-255, masks uint8 0/1
# NumPy versions are checked against OpenCV in tests/test_numpy_operations.py


import cv2
import numpy as np

from src.enhancement import gaussian_smoothing
from src.utils import check_odd_size, extract_windows, to_grayscale, to_uint8

LINE_KERNELS = {
    "horizontal": [[-1, -1, -1], [2, 2, 2], [-1, -1, -1]],
    "vertical": [[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]],
    "diag_45": [[-1, -1, 2], [-1, 2, -1], [2, -1, -1]],
    "diag_135": [[2, -1, -1], [-1, 2, -1], [-1, -1, 2]],
}


# Shared helpers


def convolve_numpy(gray, kernel, border="reflect"):
    """NumPy correlation of a 2D image with an odd square kernel (float64 output)."""
    kernel = np.asarray(kernel, dtype=np.float64)
    windows = extract_windows(gray.astype(np.float64), kernel.shape[0], border)
    return np.einsum("ijkl,kl->ij", windows, kernel)


def scale_response(response):
    """Scale the absolute response linearly so that its maximum becomes 255."""
    response = np.abs(response).astype(np.float64)
    return to_uint8(response / max(response.max(), 1e-12) * 255.0)


# Edge detectors


def roberts_gradient(image):
    """Roberts cross gradient magnitude (2x2 diagonal differences, replicate border)."""
    p = np.pad(to_grayscale(image).astype(np.float64), (0, 1), mode="edge")
    return scale_response(np.hypot(p[:-1, :-1] - p[1:, 1:], p[:-1, 1:] - p[1:, :-1]))


def prewitt_gradient(image):
    """Prewitt gradient magnitude, reflect border."""
    gray = to_grayscale(image)
    kernel = np.array([[-1, 0, 1]] * 3)
    return scale_response(
        np.hypot(convolve_numpy(gray, kernel), convolve_numpy(gray, kernel.T))
    )


def sobel_gradient(image):
    """OpenCV Sobel gradient magnitude, reflect border."""
    gray = to_grayscale(image)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return scale_response(np.sqrt(gx ** 2 + gy ** 2))


def sobel_gradient_numpy(image, border="reflect"):
    """NumPy Sobel: return (Gx, Gy, magnitude) as float64."""
    gray = to_grayscale(image)
    kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    gx = convolve_numpy(gray, kernel, border)
    gy = convolve_numpy(gray, kernel.T, border)
    return gx, gy, np.sqrt(gx ** 2 + gy ** 2)


def laplacian_detector(image):
    """Second-order Laplacian response, reflect border."""
    return scale_response(cv2.Laplacian(to_grayscale(image), cv2.CV_64F, ksize=3))


def log_detector(image, blur_size=5, sigma=1.2):
    """Laplacian of Gaussian: smooth first, because the Laplacian amplifies noise."""
    return laplacian_detector(gaussian_smoothing(to_grayscale(image), blur_size, sigma))


def canny_edges(image, blur_size=5, sigma=1.0):
    """
    Canny edges 0/255: non-maximum suppression and edge linking by hysteresis.
    The two thresholds are 0.67 and 1.33 times the median gray level.
    """
    gray = gaussian_smoothing(to_grayscale(image), blur_size, sigma)
    median = float(np.median(gray))
    return cv2.Canny(gray, int(0.67 * median), int(min(255, 1.33 * median)))


EDGE_DETECTORS = {
    "roberts": roberts_gradient,
    "prewitt": prewitt_gradient,
    "sobel": sobel_gradient,
    "laplacian": laplacian_detector,
    "log": log_detector,
    "canny": canny_edges,
}


# Points, lines and circles


def detect_points(image):
    """Response of the isolated-point mask (centre 8, neighbours -1)."""
    kernel = np.full((3, 3), -1)
    kernel[1, 1] = 8
    return scale_response(convolve_numpy(to_grayscale(image), kernel))


def detect_lines(image):
    """Strongest response of the four directional line masks."""
    gray = to_grayscale(image)
    responses = [np.abs(convolve_numpy(gray, k)) for k in LINE_KERNELS.values()]
    return scale_response(np.max(responses, axis=0))


def hough_lines(edges, threshold=50, min_length=30, max_gap=10):
    """Probabilistic Hough transform: return a 0/1 mask with the detected segments."""
    mask = np.zeros(edges.shape, np.uint8)
    segments = cv2.HoughLinesP(
        (edges > 0).astype(np.uint8) * 255, 1, np.pi / 180, threshold,
        minLineLength=min_length, maxLineGap=max_gap,
    )
    if segments is not None:
        for x1, y1, x2, y2 in segments.reshape(-1, 4).tolist():
            cv2.line(mask, (x1, y1), (x2, y2), 1, thickness=2)
    return mask


def hough_circles(image, min_radius=20, max_radius=180):
    """Hough circle transform: return a 0/1 mask with the detected discs filled."""
    gray = gaussian_smoothing(to_grayscale(image), 9, 2.0)
    mask = np.zeros(gray.shape, np.uint8)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=60, param1=100, param2=35,
        minRadius=min_radius, maxRadius=max_radius,
    )
    if circles is not None:
        for x, y, radius in np.rint(circles).astype(int).reshape(-1, 3).tolist():
            cv2.circle(mask, (x, y), radius, 1, thickness=-1)
    return mask


# Thresholding


def global_threshold(image, threshold=127):
    """1 where gray > threshold, else 0."""
    gray = to_grayscale(image)
    return cv2.threshold(gray, threshold, 1, cv2.THRESH_BINARY)[1]


def global_threshold_numpy(gray, threshold=127):
    """NumPy global threshold."""
    return np.where(gray > threshold, 1, 0).astype(np.uint8)


def otsu_threshold(image, valid=None):
    """
    Otsu threshold. Return (threshold, 0/1 mask).
    If a valid region (0/1) is given, the threshold is computed from its pixels only,
    so the black image border does not pull it down, and pixels outside it become 0.
    """
    gray = to_grayscale(image)
    if valid is None:
        valid = np.ones(gray.shape, np.uint8)
    inside = gray[valid > 0]
    if inside.size == 0:
        return 0, np.zeros(gray.shape, np.uint8)
    threshold, _ = cv2.threshold(
        inside.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return int(threshold), ((gray > threshold) & (valid > 0)).astype(np.uint8)


def otsu_threshold_numpy(image):
    """NumPy Otsu: maximize w0 * w1 * (mu0 - mu1)^2. Return (threshold, 0/1 mask)."""
    gray = to_grayscale(image)
    share = np.bincount(gray.ravel(), minlength=256) / gray.size
    w0 = np.cumsum(share)
    w1 = 1.0 - w0
    mean = np.cumsum(share * np.arange(256))
    valid = (w0 > 0) & (w1 > 0)
    variance = np.zeros(256)
    variance[valid] = (mean[-1] * w0[valid] - mean[valid]) ** 2 / (w0[valid] * w1[valid])
    # Several levels can share the maximum; their average is used
    best = np.flatnonzero(np.isclose(variance, variance.max(), rtol=0, atol=1e-12))
    threshold = int(best.mean())
    return threshold, (gray > threshold).astype(np.uint8)


def adaptive_threshold(image, block_size=101, c=-5):
    """1 where gray > Gaussian-weighted local mean - c (block_size x block_size)."""
    return cv2.adaptiveThreshold(
        to_grayscale(image), 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        check_odd_size(block_size), c,
    )


def edge_based_segmentation(image, detector="sobel", close_size=7):
    """Edges -> Otsu -> closing of small gaps -> filled outer contours (0/1 mask)."""
    if detector not in EDGE_DETECTORS:
        raise ValueError(f"detector must be one of {list(EDGE_DETECTORS)}")
    _, edges = otsu_threshold(EDGE_DETECTORS[detector](image))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(np.zeros_like(closed), contours, -1, 1, thickness=-1)


# Region of interest


def roi_mask(image, config):
    """
    Return the valid region (1 = use, 0 = ignore) of a raw endoscopy image.
    The black border (gray <= roi_dark_thresh) is removed and the region is eroded to
    drop the border edge. Specular highlights are removed if exclude_highlights is on.
    """
    gray = to_grayscale(image)
    valid = np.ones(gray.shape, np.uint8)
    if config["use_roi"]:
        size = config["roi_erode_size"]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        valid = cv2.erode((gray > config["roi_dark_thresh"]).astype(np.uint8), kernel)
    if config["exclude_highlights"]:
        valid[gray >= config["highlight_thresh"]] = 0
    return valid
