"""
NumPy implementations against OpenCV (same input, same border) and against small
examples worked by hand.
"""

import unittest

import cv2
import numpy as np

from src import enhancement, frequency, morphology, restoration, segmentation

RNG = np.random.default_rng(0)
NOISE = RNG.integers(0, 256, (48, 64), dtype=np.uint8)
SMOOTH = cv2.GaussianBlur(NOISE, (9, 9), 0)
MASK = (SMOOTH > np.median(SMOOTH)).astype(np.uint8)


def max_difference(first, second):
    """Largest absolute difference of two arrays."""
    return float(np.abs(np.asarray(first, float) - np.asarray(second, float)).max())


class TestEnhancement(unittest.TestCase):

    def test_equalization_by_hand(self):
        # Counts 50 x4, 100 x4, 200 x1; CDF - min: 0, 4, 5; scale 255 / 5 -> 0, 204, 255
        patch = np.array([[50, 50, 50], [50, 100, 100], [100, 100, 200]], np.uint8)
        expected = [[0, 0, 0], [0, 204, 204], [204, 204, 255]]
        result = enhancement.histogram_equalization_numpy(patch)
        np.testing.assert_array_equal(result, expected)

    def test_laplacian_by_hand(self):
        # Centre: 60 + (4 * 60 - 4 * 50) = 100
        spot = np.full((3, 3), 50, np.uint8)
        spot[1, 1] = 60
        self.assertEqual(enhancement.laplacian_sharpening_numpy(spot)[1, 1], 100)

    def test_numpy_matches_opencv(self):
        for image in (NOISE, SMOOTH):
            np.testing.assert_array_equal(
                enhancement.histogram_equalization_numpy(image),
                enhancement.histogram_equalization(image),
            )
            np.testing.assert_array_equal(
                enhancement.laplacian_sharpening_numpy(image),
                enhancement.laplacian_sharpening(image),
            )
            np.testing.assert_array_equal(
                enhancement.gradient_sharpening_numpy(image),
                enhancement.gradient_sharpening(image),
            )


class TestRestoration(unittest.TestCase):

    def test_filters_by_hand(self):
        # Sorted window: 10 20 30 40 60 70 80 90 255
        patch = np.array([[10, 20, 30], [40, 255, 60], [70, 80, 90]], np.uint8)
        expected = {
            restoration.median_filter_numpy: 60,
            restoration.alpha_trimmed_mean_filter: 56,      # 390 / 7
            restoration.arithmetic_mean_filter_numpy: 73,   # 655 / 9
            restoration.max_filter: 255,
            restoration.min_filter: 10,
            restoration.midpoint_filter: 132,               # 265 / 2 = 132.5, to even
        }
        for function, value in expected.items():
            with self.subTest(filter=function.__name__):
                self.assertEqual(function(patch)[1, 1], value)

    def test_numpy_matches_opencv(self):
        for size in (3, 5, 7):
            np.testing.assert_array_equal(
                restoration.median_filter_numpy(NOISE, size),
                restoration.median_filter(NOISE, size),
            )
            difference = max_difference(
                restoration.arithmetic_mean_filter_numpy(NOISE, size),
                restoration.arithmetic_mean_filter(NOISE, size),
            )
            self.assertLessEqual(difference, 1)     # rounding only

    def test_contraharmonic_special_cases(self):
        # Q = 0 is the arithmetic mean and Q = -1 is the harmonic mean
        image = np.maximum(SMOOTH, 1)
        for q, function in ((0, lambda w: w.mean(axis=-1)),
                            (-1, lambda w: w.shape[-1] / (1 / w).sum(axis=-1))):
            np.testing.assert_array_equal(
                restoration.contraharmonic_mean_filter(image, 3, q),
                restoration.filter_windows(image, 3, function),
            )

    def test_wiener_reduces_blur(self):
        # The filter assumes a circular border, so the test image is blurred like that
        wrapped = np.pad(SMOOTH, 2, mode="wrap")
        blurred = cv2.GaussianBlur(wrapped, (5, 5), 0)[2:-2, 2:-2]
        restored = restoration.wiener_filter(blurred, restoration.gaussian_psf(5))
        before = np.mean((blurred.astype(float) - SMOOTH) ** 2)
        after = np.mean((restored.astype(float) - SMOOTH) ** 2)
        self.assertLess(after, before)


class TestFrequency(unittest.TestCase):

    def test_dft_by_hand(self):
        # A constant 4x4 patch of 10 has F(0, 0) = 160 and 0 everywhere else
        spectrum = frequency.dft_matrix_numpy(np.full((4, 4), 10))
        expected = np.zeros((4, 4))
        expected[0, 0] = 160
        np.testing.assert_allclose(spectrum, expected, atol=1e-9)

    def test_dft_matches_opencv(self):
        planes = cv2.dft(NOISE.astype(np.float64), flags=cv2.DFT_COMPLEX_OUTPUT)
        reference = np.fft.fftshift(planes[..., 0] + 1j * planes[..., 1])
        np.testing.assert_allclose(frequency.compute_dft(NOISE), reference, atol=1e-6)
        np.testing.assert_allclose(
            np.fft.fftshift(frequency.dft_matrix_numpy(NOISE)), reference, atol=1e-6
        )
        np.testing.assert_allclose(frequency.compute_idft(reference), NOISE, atol=1e-9)

    def test_transfer_functions_by_hand(self):
        # 5x5, D0 = 2: centre D = 0, point (2, 4) has D = 2, corner has D = sqrt(8)
        at_cutoff = {"ideal": 1.0, "butterworth": 0.5, "gaussian": np.exp(-0.5)}
        for family, value in at_cutoff.items():
            low = frequency.create_frequency_filter((5, 5), family, 2.0, 2)
            high = frequency.create_frequency_filter((5, 5), family, 2.0, 2, True)
            with self.subTest(family=family):
                self.assertAlmostEqual(low[2, 2], 1.0)
                self.assertAlmostEqual(low[2, 4], value)
                np.testing.assert_allclose(low + high, 1.0)
        self.assertEqual(frequency.create_frequency_filter((5, 5), "ideal", 2.0)[0, 0], 0)


class TestSegmentation(unittest.TestCase):

    def test_sobel_by_hand(self):
        # Vertical step of 100: Gx = (1 + 2 + 1) * 100 = 400 and Gy = 0
        step = np.array([[0, 0, 100]] * 3, np.uint8)
        gx, gy, magnitude = segmentation.sobel_gradient_numpy(step, "replicate")
        self.assertEqual((gx[1, 1], gy[1, 1], magnitude[1, 1]), (400, 0, 400))

    def test_otsu_by_hand(self):
        patch = np.array([[20, 20, 200, 200]] * 4, np.uint8)
        expected = [[0, 0, 1, 1]] * 4
        np.testing.assert_array_equal(segmentation.otsu_threshold_numpy(patch)[1], expected)
        np.testing.assert_array_equal(segmentation.otsu_threshold(patch)[1], expected)

    def test_otsu_ignores_invalid_pixels(self):
        patch = np.array([[0, 0, 100, 100, 200, 200]] * 4, np.uint8)
        valid = (patch > 0).astype(np.uint8)
        _, mask = segmentation.otsu_threshold(patch, valid)
        np.testing.assert_array_equal(mask, [[0, 0, 0, 0, 1, 1]] * 4)

    def test_numpy_matches_opencv(self):
        gx, gy, _ = segmentation.sobel_gradient_numpy(NOISE)
        np.testing.assert_array_equal(gx, cv2.Sobel(NOISE, cv2.CV_64F, 1, 0, ksize=3))
        np.testing.assert_array_equal(gy, cv2.Sobel(NOISE, cv2.CV_64F, 0, 1, ksize=3))
        np.testing.assert_array_equal(
            segmentation.global_threshold_numpy(NOISE, 127),
            segmentation.global_threshold(NOISE, 127),
        )
        for image in (NOISE, SMOOTH):
            self.assertEqual(
                segmentation.otsu_threshold_numpy(image)[0],
                segmentation.otsu_threshold(image)[0],
            )


class TestMorphology(unittest.TestCase):

    def test_erosion_and_dilation_by_hand(self):
        block = np.zeros((5, 5), np.uint8)
        block[1:4, 1:4] = 1
        eroded = np.zeros((5, 5))
        eroded[2, 2] = 1
        cross = np.ones((5, 5))
        cross[[0, 0, 4, 4], [0, 4, 0, 4]] = 0
        np.testing.assert_array_equal(morphology.erosion_numpy(block), eroded)
        np.testing.assert_array_equal(morphology.dilation_numpy(block), np.ones((5, 5)))
        np.testing.assert_array_equal(morphology.dilation_numpy(block, "cross"), cross)

    def test_opening_and_closing_by_hand(self):
        block = np.zeros((5, 5), np.uint8)
        block[1:4, 1:4] = 1
        speck = block.copy()
        speck[0, 4] = 1
        np.testing.assert_array_equal(morphology.opening_numpy(speck), block)
        gap = np.ones((5, 5), np.uint8)
        gap[2, 2] = 0
        np.testing.assert_array_equal(morphology.closing_numpy(gap), np.ones((5, 5)))

    def test_numpy_matches_opencv(self):
        operations = (
            (morphology.erosion_numpy, cv2.MORPH_ERODE),
            (morphology.dilation_numpy, cv2.MORPH_DILATE),
            (morphology.opening_numpy, cv2.MORPH_OPEN),
            (morphology.closing_numpy, cv2.MORPH_CLOSE),
        )
        for shape in morphology.KERNEL_SHAPES:
            for size in (3, 5, 9):
                kernel = morphology.make_kernel(shape, size)
                for function, operation in operations:
                    with self.subTest(function=function.__name__, shape=shape, size=size):
                        np.testing.assert_array_equal(
                            function(MASK, shape, size),
                            cv2.morphologyEx(MASK, operation, kernel),
                        )

    def test_hole_filling(self):
        # The closed hole is filled; the notch connected to the border stays open
        mask = np.zeros((7, 7), np.uint8)
        mask[1:6, 1:6] = 1
        mask[4, 4] = 0
        mask[0:4, 2] = 0
        filled = morphology.fill_mask_holes(mask)
        self.assertEqual((filled[4, 4], filled[2, 2]), (1, 0))

    def test_object_selection_and_measurement(self):
        mask = np.zeros((8, 9), np.uint8)
        mask[1:3, 1:3] = 1              # 4 pixels
        mask[4:7, 5:7] = 1              # 6 pixels
        largest = morphology.keep_largest_object(mask)
        self.assertEqual(largest.sum(), 6)
        np.testing.assert_array_equal(morphology.remove_small_objects(mask, 5), largest)
        self.assertEqual(morphology.measure_objects(mask), {
            "count": 2, "total_area_px": 10, "largest_area_px": 6, "bbox": (1, 1, 6, 6),
        })
        empty = morphology.measure_objects(np.zeros((4, 4)))
        self.assertEqual(morphology.decide(empty), "no polyp detected")


if __name__ == "__main__":
    unittest.main()
