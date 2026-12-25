"""Metrics against examples worked by hand."""

import unittest

import numpy as np

from src.metrics import (
    calculate_iou,
    calculate_mse,
    calculate_psnr,
    count_error,
    segmentation_scores,
)


class TestImageQuality(unittest.TestCase):

    def test_mse_and_psnr(self):
        # Differences 0, 2, 3, 4 -> (0 + 4 + 9 + 16) / 4 = 7.25
        original, processed = np.array([0, 10, 20, 30]), np.array([0, 12, 23, 34])
        self.assertAlmostEqual(calculate_mse(original, processed), 7.25)
        self.assertAlmostEqual(calculate_psnr(original, processed), 39.527424, places=5)

    def test_identical_images(self):
        image = np.full((3, 3), 50)
        self.assertEqual(calculate_psnr(image, image), float("inf"))

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError):
            calculate_mse(np.zeros((2, 2)), np.zeros((3, 3)))


class TestSegmentationScores(unittest.TestCase):

    def test_hand_worked_example(self):
        # TP = 2, FP = 2, FN = 1
        predicted = np.array([[1, 1, 0], [0, 1, 1]])
        truth = np.array([[1, 0, 0], [1, 1, 0]])
        scores = segmentation_scores(predicted, truth)
        self.assertAlmostEqual(scores["iou"], 2 / 5)
        self.assertAlmostEqual(scores["dice"], 4 / 7)
        self.assertAlmostEqual(scores["precision"], 2 / 4)
        self.assertAlmostEqual(scores["recall"], 2 / 3)

    def test_count_error(self):
        self.assertEqual(count_error(1, 3), 2)
        self.assertEqual(count_error(4, 1), 3)

    def test_empty_and_disjoint_masks(self):
        empty = np.zeros((5, 5))
        self.assertEqual(calculate_iou(empty, empty), 1.0)
        self.assertEqual(calculate_iou([1, 1, 0, 0], [0, 0, 1, 1]), 0.0)


if __name__ == "__main__":
    unittest.main()
