"""Shared Kaggle data loading, validation split and TensorFlow preprocessing."""

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from classifier import ROOT

DATA_DIR = ROOT / "dog-breed-identification"
IMG_SIZE = 224
BATCH_SIZE = 32


def resize_rgb(image: tf.Tensor, img_size: int = IMG_SIZE) -> tf.Tensor:
    return tf.image.resize(tf.image.convert_image_dtype(image, tf.float32), [img_size, img_size])


def process_image(image_path: tf.Tensor, img_size: int = IMG_SIZE) -> tf.Tensor:
    return resize_rgb(tf.image.decode_jpeg(tf.io.read_file(image_path), channels=3), img_size)


def create_data_batches(X, Y=None, batch_size=BATCH_SIZE, valid_data=False, test_data=False):
    paths = tf.constant(X)
    if test_data:
        dataset = tf.data.Dataset.from_tensor_slices(paths).map(process_image)
    else:
        dataset = tf.data.Dataset.from_tensor_slices((paths, tf.constant(Y)))
        if not valid_data:
            dataset = dataset.shuffle(len(X), seed=42)
        dataset = dataset.map(lambda path, label: (process_image(path), label),
                              num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def load_split(data_dir: Path = DATA_DIR, num_images: int | None = None):
    csv_path = data_dir / "labels.csv"
    if not csv_path.is_file():
        raise ValueError(f"Place the Kaggle labels.csv and train/ folder in {data_dir}.")
    frame = pd.read_csv(csv_path, dtype=str)
    if not {"id", "breed"}.issubset(frame.columns):
        raise ValueError("labels.csv must contain id and breed columns.")
    if frame[["id", "breed"]].isna().any().any() or frame["id"].duplicated().any():
        raise ValueError("Every image needs a unique id and a breed label.")
    breeds, encoded = np.unique(frame["breed"].to_numpy(dtype=str), return_inverse=True)
    if num_images is not None and num_images < 2:
        raise ValueError("--num-images must be at least 2.")
    rows = frame.iloc[:num_images]
    if len(rows) < 2 or len(breeds) < 2:
        raise ValueError("Training and validation need at least two images and two breeds.")
    paths = [str(data_dir / "train" / f"{image_id}.jpg") for image_id in rows["id"]]
    for path in paths:
        if not Path(path).is_file():
            raise ValueError(f"Missing training photograph: {path}")
    labels = np.eye(len(breeds), dtype=np.float32)[encoded[:len(rows)]]
    split = train_test_split(paths, labels, test_size=0.2, random_state=42)
    return breeds, split
