"""Evaluation helpers for the dog breed classifier.

This module can load the saved Keras model, build a validation dataset,
and report accuracy, precision, recall, F1 score, log loss, and a
confusion matrix.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from classifier import LABELS_PATH, MODEL_PATH, ROOT, load_trained_model, read_breed_labels
from training_data import DATA_DIR, create_data_batches, load_split


def prepare_validation_dataset(num_images=None, data_dir=DATA_DIR):
    breeds, (_, paths, _, labels) = load_split(Path(data_dir), num_images)
    return create_data_batches(paths, labels, valid_data=True), breeds


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    target_names: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Return core classification metrics for multi-class predictions.

    Parameters
    ----------
    y_true:
        Ground-truth class indices.
    y_pred:
        Predicted class indices.
    y_prob:
        Optional predicted class probabilities. Required for log loss.
    target_names:
        Optional class names used in the classification report.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    class_count = len(target_names) if target_names is not None else None
    if y_prob is not None:
        y_prob = np.asarray(y_prob)
        if y_prob.ndim != 2 or (class_count is not None and y_prob.shape[1] != class_count):
            raise ValueError("The prediction columns must match the breed labels.")
        class_count = y_prob.shape[1]
    classes = np.arange(class_count) if class_count is not None else None

    metrics: Dict[str, Any] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, labels=classes, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, labels=classes, average="macro", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes),
    }

    if y_prob is not None:
        metrics["log_loss"] = log_loss(y_true, y_prob, labels=classes)

    if target_names is not None:
        metrics["classification_report"] = classification_report(
            y_true,
            y_pred,
            target_names=list(target_names),
            labels=classes,
            zero_division=0,
        )

    return metrics


def print_evaluation_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    target_names: Optional[np.ndarray] = None,
) -> None:
    """Print accuracy and precision metrics in a readable format."""

    metrics = evaluate_predictions(y_true, y_pred, y_prob=y_prob, target_names=target_names)

    print_summary(metrics)


def print_summary(metrics: Dict[str, Any]) -> None:
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"Precision (weighted): {metrics['precision_weighted']:.4f}")
    print(f"Recall (macro): {metrics['recall_macro']:.4f}")
    print(f"Recall (weighted): {metrics['recall_weighted']:.4f}")
    print(f"F1 score (macro): {metrics['f1_macro']:.4f}")
    print(f"F1 score (weighted): {metrics['f1_weighted']:.4f}")

    if "log_loss" in metrics:
        print(f"Log loss: {metrics['log_loss']:.4f}")

    report = metrics.get("classification_report")
    if report:
        print("\nClassification report:\n")
        print(report)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Optional[np.ndarray] = None,
    normalize: bool = False,
) -> None:
    """Plot a confusion matrix for the classifier outputs."""

    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    labels = list(target_names) if target_names is not None else None
    classes = np.arange(len(labels)) if labels is not None else None
    cm = confusion_matrix(y_true, y_pred, labels=classes, normalize="true" if normalize else None)

    fig, ax = plt.subplots(figsize=(12, 12))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    display.plot(ax=ax, xticks_rotation=90, colorbar=True)
    title = "Normalized confusion matrix" if normalize else "Confusion matrix"
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


def evaluate_model_on_dataset(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    target_names: Optional[np.ndarray] = None,
    plot: bool = False,
) -> Dict[str, Any]:
    """Evaluate a Keras model directly on a TensorFlow dataset."""

    y_true_batches = []
    y_prob_batches = []

    for images, labels in dataset:
        batch_probs = model(images, training=False).numpy()
        y_prob_batches.append(batch_probs)
        y_true_batches.append(labels.numpy())

    y_prob = np.concatenate(y_prob_batches, axis=0)
    y_true_one_hot = np.concatenate(y_true_batches, axis=0)

    y_true = np.argmax(y_true_one_hot, axis=1)
    y_pred = np.argmax(y_prob, axis=1)

    metrics = evaluate_predictions(y_true, y_pred, y_prob=y_prob, target_names=target_names)
    print_summary(metrics)
    if plot:
        plot_confusion_matrix(y_true, y_pred, target_names=target_names)
    return metrics


def main() -> None:
    """Load the saved model and evaluate it on the validation dataset."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=ROOT)
    parser.add_argument("--num-images", type=int, help="Match the limit used during training.")
    parser.add_argument("--plot", action="store_true", help="Open a confusion matrix plot.")
    args = parser.parse_args()
    model_file = args.model_dir / MODEL_PATH.name
    labels_file = args.model_dir / LABELS_PATH.name
    if not model_file.is_file() or not labels_file.is_file():
        parser.exit(2, "Train a model with main.py or supply its directory with --model-dir.\n")
    try:
        dataset, breeds = prepare_validation_dataset(args.num_images, args.data_dir)
        labels = read_breed_labels(labels_file)
        if labels != breeds.tolist():
            raise ValueError("Saved labels do not match the dataset's breed order.")
        model = load_trained_model(model_file)
        if model.output_shape[-1] != len(labels):
            raise ValueError("Model output count does not match the saved labels.")
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")
    evaluate_model_on_dataset(model, dataset, target_names=breeds, plot=args.plot)


if __name__ == "__main__":
    main()
