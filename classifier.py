"""Local inference and upload handling for the breed identifier."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
MODEL_PATH = ROOT / "dog_breed_model.keras"
LABELS_PATH = ROOT / "dog_breeds.npy"
SAMPLE = ASSETS / "golden-retriever.jpg"
MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 24_000_000
FIRST_DOG_INDEX = 151  # Index of Chihuahua in the ILSVRC 2012 class ordering.


def read_photo(data: bytes) -> tuple[Image.Image, str]:
    if len(data) > MAX_BYTES:
        raise ValueError("Choose an image smaller than 12 MB.")
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format not in {"JPEG", "PNG"}:
                raise ValueError("Choose a JPEG or PNG photograph.")
            if source.width * source.height > MAX_PIXELS:
                raise ValueError("Resize your image to 24 megapixels or fewer.")
            kind = source.format
            oriented = ImageOps.exif_transpose(source)
            return oriented.convert("RGB"), kind
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("This image could not be read. Try another JPEG or PNG.") from exc


@dataclass(frozen=True)
class Prediction:
    matches: list[tuple[str, float]]
    dog_is_top_class: bool = True


def ranked_matches(labels: list[str], scores: np.ndarray) -> list[tuple[str, float]]:
    if scores.shape != (len(labels),) or not len(labels):
        raise ValueError("The number of model outputs must match the breed labels.")
    if not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1):
        raise ValueError("The classifier returned invalid probabilities.")
    order = np.argsort(-scores, kind="stable")[:5]
    return [(labels[i].replace("_", " "), float(scores[i])) for i in order]


class BuiltInClassifier:
    name = "SqueezeNet 1.1"

    def __init__(self):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(ASSETS / "squeezenet1.1-7.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.labels = (ASSETS / "imagenet-dogs.txt").read_text(encoding="utf-8").splitlines()

    def predict(self, image: Image.Image) -> Prediction:
        # Center-crop the same field as resizing the short edge to 256 then cropping to 224.
        crop = ImageOps.fit(image, (224, 224), Image.Resampling.BILINEAR, bleed=0.0625)
        pixels = np.asarray(crop, dtype=np.float32) / 255
        pixels -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
        pixels /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
        batch = pixels.transpose(2, 0, 1)[None, ...]
        output = self.session.run(None, {self.session.get_inputs()[0].name: batch})[0]
        logits = output.reshape(1000)
        exp = np.exp(logits - logits.max())
        probabilities = exp / exp.sum()
        end = FIRST_DOG_INDEX + len(self.labels)
        matches = ranked_matches(self.labels, probabilities[FIRST_DOG_INDEX:end])
        return Prediction(matches, FIRST_DOG_INDEX <= int(logits.argmax()) < end)


def load_trained_model(path: Path = MODEL_PATH):
    import tensorflow as tf
    import tensorflow_hub as hub

    return tf.keras.models.load_model(path, custom_objects={"KerasLayer": hub.KerasLayer}, compile=False)


def read_breed_labels(path: Path = LABELS_PATH) -> list[str]:
    # Earlier local training runs saved an object array. See README before using legacy artifacts.
    labels = np.load(path, allow_pickle=True)
    if labels.ndim != 1 or not len(labels) or not all(isinstance(s, str) and s.strip() for s in labels):
        raise ValueError("Expected a one-dimensional array of breed names.")
    if len(set(labels)) != len(labels):
        raise ValueError("The breed label file contains duplicate entries.")
    return labels.tolist()


class TrainedClassifier:
    name = "MobileNetV2"

    def __init__(self, model_path: Path = MODEL_PATH, labels_path: Path = LABELS_PATH):
        self.model = load_trained_model(model_path)
        self.labels = read_breed_labels(labels_path)
        if self.model.output_shape[-1] != len(self.labels):
            raise ValueError("The model and breed labels come from different training runs.")

    def predict(self, image: Image.Image) -> Prediction:
        import tensorflow as tf
        from training_data import resize_rgb

        pixels = resize_rgb(tf.convert_to_tensor(np.asarray(image)))
        scores = self.model(pixels[None, ...], training=False).numpy()[0]
        return Prediction(ranked_matches(self.labels, scores))
