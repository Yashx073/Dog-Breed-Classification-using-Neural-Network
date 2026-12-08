import csv
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "requires the optional training dependencies")
class TrainingTests(unittest.TestCase):
    def test_metrics_with_absent_validation_classes(self):
        from evaluation_metrics import evaluate_predictions

        result = evaluate_predictions([0, 0], [0, 1], [[.7, .2, .1], [.3, .6, .1]], ["a", "b", "c"])
        self.assertEqual(result["confusion_matrix"].shape, (3, 3))
        self.assertTrue(np.isfinite(result["log_loss"]))
        self.assertIn("c", result["classification_report"])

    def test_reload_local_model_and_legacy_labels(self):
        import tensorflow as tf
        from classifier import TrainedClassifier

        with TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.keras"
            labels_path = Path(tmp) / "labels.npy"
            model = tf.keras.Sequential([
                tf.keras.Input((224, 224, 3)), tf.keras.layers.GlobalAveragePooling2D(),
                tf.keras.layers.Dense(2, activation="softmax"),
            ])
            model.save(model_path)
            np.save(labels_path, np.array(["a", "b"], dtype=object))
            classifier = TrainedClassifier(model_path, labels_path)
            scores = classifier.predict(Image.new("RGB", (50, 40))).matches
            self.assertEqual({label for label, _ in scores}, {"a", "b"})
            self.assertAlmostEqual(sum(score for _, score in scores), 1.0)
            np.save(labels_path, ["a", "b", "c"], allow_pickle=False)
            with self.assertRaisesRegex(ValueError, "different training runs"):
                TrainedClassifier(model_path, labels_path)

    def test_repeatable_validation_split(self):
        from training_data import load_split

        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "train").mkdir()
            with (directory / "labels.csv").open("w", newline="") as stream:
                rows = csv.writer(stream)
                rows.writerow(["id", "breed"])
                for i in range(10):
                    rows.writerow([i, "b" if i % 2 else "a"])
                    Image.new("RGB", (8, 8)).save(directory / "train" / f"{i}.jpg")
            names, (train, valid, _, _) = load_split(directory, 8)
            self.assertEqual(names.tolist(), ["a", "b"])
            self.assertFalse(set(train) & set(valid))
            self.assertEqual(load_split(directory, 8)[1][1], valid)
            (directory / "train" / "3.jpg").unlink()
            with self.assertRaisesRegex(ValueError, "Missing training photograph"):
                load_split(directory)


if __name__ == "__main__":
    unittest.main()
