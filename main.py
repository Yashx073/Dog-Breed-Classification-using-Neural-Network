"""Train a MobileNetV2 classifier and export its ordered breed labels."""

import argparse
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tensorflow as tf

from classifier import LABELS_PATH, MODEL_PATH, ROOT
from training_data import DATA_DIR, IMG_SIZE, create_data_batches, load_split


def create_model(output_shape: int) -> tf.keras.Model:
    inputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    # The public input stays in [0, 1]; MobileNetV2 expects [-1, 1].
    normalized = tf.keras.layers.Rescaling(2.0, offset=-1.0)(inputs)
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, pooling="avg", weights="imagenet",
    )
    backbone.trainable = False
    features = backbone(normalized, training=False)
    outputs = tf.keras.layers.Dense(output_shape, activation="softmax")(features)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--num-images", type=int, help="Use the first N rows of labels.csv.")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    try:
        breeds, (x_train, x_val, y_train, y_val) = load_split(args.data_dir, args.num_images)
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")

    tf.keras.utils.set_random_seed(42)
    print(f"Training on {len(x_train)} photos, validating on {len(x_val)}; {len(breeds)} breeds.")
    model = create_model(len(breeds))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.output_dir / "logs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    model.fit(
        create_data_batches(x_train, y_train),
        validation_data=create_data_batches(x_val, y_val, valid_data=True),
        epochs=args.epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
            tf.keras.callbacks.TensorBoard(log_dir=str(log_dir)),
        ],
    )
    # Finish writing both exports before replacing artifacts from an earlier run.
    with TemporaryDirectory(dir=args.output_dir) as tmp:
        model_file = Path(tmp) / MODEL_PATH.name
        labels_file = Path(tmp) / LABELS_PATH.name
        model.save(model_file)
        np.save(labels_file, breeds, allow_pickle=False)
        model_file.replace(args.output_dir / MODEL_PATH.name)
        labels_file.replace(args.output_dir / LABELS_PATH.name)
    print(f"Saved {MODEL_PATH.name} and {LABELS_PATH.name} to {args.output_dir}.")


if __name__ == "__main__":
    main()
