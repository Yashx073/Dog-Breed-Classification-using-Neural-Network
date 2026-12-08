import hashlib
import unittest
from io import BytesIO
from unittest.mock import patch

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from classifier import ASSETS, ROOT, SAMPLE, BuiltInClassifier, ranked_matches, read_photo


class ClassifierTests(unittest.TestCase):
    def test_bundled_model_and_sample(self):
        digest = hashlib.sha256((ASSETS / "squeezenet1.1-7.onnx").read_bytes()).hexdigest()
        self.assertEqual(digest, "1eeff551a67ae8d565ca33b572fc4b66e3ef357b0eb2863bb9ff47a918cc4088")
        model = BuiltInClassifier()
        self.assertEqual(len(model.labels), 118)
        matches = model.predict(read_photo(SAMPLE.read_bytes())[0])
        self.assertTrue(matches.dog_is_top_class)
        self.assertEqual(matches.matches[0][0], "golden retriever")
        self.assertEqual(len(matches.matches), 5)
        scores = [score for _, score in matches.matches]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertLess(sum(scores), 1)

    def test_oriented_grayscale_upload(self):
        raw = BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("L", (32, 48)).save(raw, format="JPEG", exif=exif)
        photo, kind = read_photo(raw.getvalue())
        self.assertEqual((photo.size, photo.mode, kind), ((48, 32), "RGB", "JPEG"))

    def test_bad_uploads(self):
        with self.assertRaisesRegex(ValueError, "could not be read"):
            read_photo(b"invalid")
        with patch("classifier.MAX_PIXELS", 100), self.assertRaisesRegex(ValueError, "megapixels"):
            read_photo(SAMPLE.read_bytes())
        with patch("classifier.MAX_BYTES", 8), self.assertRaisesRegex(ValueError, "12 MB"):
            read_photo(b"123456789")
        gif = BytesIO()
        Image.new("RGB", (10, 10)).save(gif, format="GIF")
        with self.assertRaisesRegex(ValueError, "JPEG or PNG"):
            read_photo(gif.getvalue())

    def test_invalid_model_outputs(self):
        with self.assertRaisesRegex(ValueError, "outputs"):
            ranked_matches(["beagle"], np.array([.1, .9]))
        with self.assertRaisesRegex(ValueError, "probabilities"):
            ranked_matches(["beagle"], np.array([np.nan]))

    def test_first_run_without_training(self):
        with patch("classifier.MODEL_PATH", ROOT / "absent.keras"), patch("classifier.LABELS_PATH", ROOT / "absent.npy"):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertIn("Built-in", app.radio[0].value)
            self.assertIn("Golden retriever", " ".join(block.proto.body for block in app.get("html")))


if __name__ == "__main__":
    unittest.main()
