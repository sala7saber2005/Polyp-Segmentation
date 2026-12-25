"""The pipelines, the learned models, the configuration files and the data split."""

import json
import unittest

import numpy as np

from src import logistic_regression, unet
from src.config import CONFIG_DIR, load_final_config, load_pipeline_config, project_path
from src.data import (
    get_external_pairs,
    get_image_mask_pairs,
    image_fingerprints,
    split_dev_test,
    split_train_val,
)
from src.pipeline import BASELINES, PIPELINES, probability_to_mask
from src.run_pipeline import process_image
from src.train import augment, iou

RANDOM_IMAGE = np.random.default_rng(0).integers(0, 256, (200, 300, 3), dtype=np.uint8)


class TestPipelines(unittest.TestCase):

    def test_mask_format(self):
        """Every pipeline returns a 0/1 uint8 mask of the input size, even for black."""
        for name, function in {**BASELINES, **PIPELINES}.items():
            for image in (RANDOM_IMAGE, np.zeros_like(RANDOM_IMAGE)):
                with self.subTest(pipeline=name):
                    result = function(image)
                    self.assertEqual(result["mask"].shape, (200, 300))
                    self.assertEqual(result["mask"].dtype, np.uint8)
                    self.assertLessEqual(result["mask"].max(), 1)
                    self.assertEqual(list(result["stages"]), list(result["times_ms"]))

    def test_raw_image_of_any_size(self):
        """The entry point returns a mask of the input size, a measurement and a decision."""
        result = process_image(RANDOM_IMAGE)
        self.assertEqual(result["mask"].shape, (200, 300))
        self.assertIn(result["decision"], ("polyp detected", "no polyp detected"))
        self.assertIn("resize", result["times_ms"])

    def test_input_is_not_changed(self):
        for name, function in PIPELINES.items():
            image = RANDOM_IMAGE.copy()
            function(image)
            with self.subTest(pipeline=name):
                np.testing.assert_array_equal(image, RANDOM_IMAGE)

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            PIPELINES["pipeline_a"](RANDOM_IMAGE, {"enhancement": "unknown"})

    def test_probability_threshold(self):
        config = {"probability_threshold": 0.5, "refine": False}
        probability = np.array([[0.2, 0.9], [0.2, 0.9]], np.float32)
        mask = probability_to_mask(probability, (2, 2), config)
        np.testing.assert_array_equal(mask, [[0, 1], [0, 1]])

    def test_most_confident_object(self):
        """A large weak object and a small sure one: each choice keeps its own object."""
        probability = np.zeros((8, 8), np.float32)
        probability[:, :4] = 0.6        # large object, mean 0.6
        probability[2:4, 6:8] = 0.95    # small object, mean 0.95
        config = {**load_pipeline_config("pipeline_f"), "probability_threshold": 0.5,
                  "op_order": "none", "min_area": 0, "fill_holes": False}
        largest = probability_to_mask(probability, (8, 8), config)
        confident = probability_to_mask(probability, (8, 8),
                                        {**config, "object_choice": "confident"})
        self.assertEqual((largest.sum(), largest[0, 0]), (32, 1))
        self.assertEqual((confident.sum(), confident[2, 6]), (4, 1))

    def test_prefilter_stage(self):
        """The median prefilter of F is off by default and adds a stage when on."""
        self.assertNotIn("prefilter", PIPELINES["pipeline_f"](RANDOM_IMAGE)["stages"])
        result = PIPELINES["pipeline_f"](RANDOM_IMAGE, {"prefilter": True})
        self.assertEqual(list(result["stages"])[0], "prefilter")


class TestConfiguration(unittest.TestCase):

    def test_inherited_values(self):
        """C uses the parameters of A and B unless its own file changes them."""
        first, last = load_pipeline_config("pipeline_a"), load_pipeline_config("pipeline_c")
        self.assertEqual(first["channel"], last["channel"])
        self.assertNotEqual(first["exclude_highlights"], last["exclude_highlights"])

    def test_final_config_is_current(self):
        """final.json holds the same parameters as the file of its pipeline."""
        name, config = load_final_config()
        self.assertEqual(config, load_pipeline_config(name))

    def test_files_are_valid_json(self):
        for path in CONFIG_DIR.glob("*.json"):
            with self.subTest(file=path.name):
                json.loads(path.read_text(encoding="utf-8"))


class TestLogisticRegression(unittest.TestCase):

    def test_prediction_by_hand(self):
        # z = ((3 - 1) / 2, (2 - 2) / 1) = (1, 0); w . z + b = 2 - 2 = 0 -> p = 0.5
        model = {"mean": np.array([1, 2]), "scale": np.array([2, 1]),
                 "coef": np.array([2, 5]), "intercept": -2}
        probability = logistic_regression.predict_probability(np.array([3, 2]), model)
        self.assertAlmostEqual(probability, 0.5)

    def test_features(self):
        config = load_pipeline_config("pipeline_d")
        valid = np.ones((200, 300), np.uint8)
        features = logistic_regression.extract_features(RANDOM_IMAGE, valid, config)
        self.assertEqual(features.shape, (200, 300, len(logistic_regression.FEATURE_NAMES)))
        self.assertTrue(np.isfinite(features).all())


class TestUnetTraining(unittest.TestCase):

    def test_iou_by_hand(self):
        # TP = 1, FP = 1, FN = 2 -> IoU = 1 / 4
        predicted = np.float32([[1, 1, 0], [0, 0, 0]])[None, ..., None]
        truth = np.float32([[1, 0, 1], [1, 0, 0]])[None, ..., None]
        result = iou(unet.tf.constant(truth), unet.tf.constant(predicted))
        self.assertAlmostEqual(float(result[0]), 0.25)

    def test_mask_follows_image(self):
        """The augmentation moves the image and its mask together."""
        settings = json.loads((CONFIG_DIR / "pipeline_f.json").read_text())["training"]
        mask = np.zeros((4, 256, 256, 1), np.float32)
        mask[:, 80:150, 100:180] = 1
        images, masks = augment(
            unet.tf.constant(np.repeat(mask * 2 - 1, 3, axis=-1)), unet.tf.constant(mask),
            settings["augmentation"],
        )
        bright, moved = images.numpy().mean(axis=-1) > 0, masks.numpy()[..., 0] > 0.5
        self.assertTrue(moved.any())
        self.assertGreater((bright == moved).mean(), 0.99)


@unittest.skipUnless(project_path("images").exists(), "the dataset is not prepared")
class TestSplit(unittest.TestCase):

    def test_no_leakage(self):
        """No image, and no near copy of one, is shared by train, validation and test."""
        train_pairs, val_pairs = split_train_val()
        parts = {"train": train_pairs, "val": val_pairs, "test": split_dev_test()[1]}
        self.assertEqual(len(parts["test"]), 300)
        vectors = {name: image_fingerprints(pairs) for name, pairs in parts.items()}
        for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
            names = [{image.stem for image, _ in parts[part]} for part in (first, second)]
            with self.subTest(parts=(first, second)):
                self.assertFalse(names[0] & names[1])
                self.assertLessEqual((vectors[first] @ vectors[second].T).max(), 0.98)


@unittest.skipUnless(project_path("external_images").exists(), "no second dataset")
class TestExternalDataset(unittest.TestCase):

    def test_not_a_copy_of_kvasir(self):
        """No image of the second dataset is a near copy of a Kvasir-SEG image."""
        external = image_fingerprints(get_external_pairs())
        kvasir = image_fingerprints(get_image_mask_pairs())
        self.assertEqual(len(external), 612)
        self.assertLessEqual((external @ kvasir.T).max(), 0.98)


if __name__ == "__main__":
    unittest.main()
