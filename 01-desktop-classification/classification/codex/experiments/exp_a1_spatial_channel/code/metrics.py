"""Dependency-light classification metrics and artifact writers."""

from __future__ import print_function

import csv
import json
import math
import os
from pathlib import Path

from runtime_bootstrap import bootstrap_windows_conda_dlls

bootstrap_windows_conda_dlls()

import numpy as np
import torch
import torch.nn.functional as functional


def safe_divide(numerator, denominator):
    return float(numerator) / float(denominator) if denominator else 0.0


def confusion_matrix(true_labels, predicted_labels, num_classes=2):
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    if len(true_labels) != len(predicted_labels):
        raise ValueError("Label and prediction lengths differ")
    for true_value, predicted_value in zip(true_labels, predicted_labels):
        true_value = int(true_value)
        predicted_value = int(predicted_value)
        if not (0 <= true_value < num_classes):
            raise ValueError("Invalid true label: {}".format(true_value))
        if not (0 <= predicted_value < num_classes):
            raise ValueError("Invalid predicted label: {}".format(predicted_value))
        matrix[true_value][predicted_value] += 1
    return matrix


def metrics_from_confusion(matrix):
    array = np.asarray(matrix, dtype=np.int64)
    if array.shape != (2, 2):
        raise ValueError("EXP-A1 expects a 2x2 confusion matrix")
    support = array.sum(axis=1)
    predicted_support = array.sum(axis=0)
    total = int(array.sum())
    correct = int(np.trace(array))
    per_class = []
    for class_id in (0, 1):
        true_positive = int(array[class_id, class_id])
        false_positive = int(predicted_support[class_id] - true_positive)
        false_negative = int(support[class_id] - true_positive)
        precision = safe_divide(true_positive, true_positive + false_positive)
        recall = safe_divide(true_positive, true_positive + false_negative)
        f1 = safe_divide(2.0 * precision * recall, precision + recall)
        per_class.append(
            {
                "class_id": class_id,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": int(support[class_id]),
                "tp": true_positive,
                "fp": false_positive,
                "fn": false_negative,
            }
        )
    return {
        "accuracy": safe_divide(correct, total),
        "correct": correct,
        "total": total,
        "confusion_matrix_true_rows_pred_columns": array.tolist(),
        "class_0": per_class[0],
        "class_1": per_class[1],
        "positive_class_id": 1,
        "precision": per_class[1]["precision"],
        "recall": per_class[1]["recall"],
        "f1": per_class[1]["f1"],
        "macro_precision": float(
            (per_class[0]["precision"] + per_class[1]["precision"]) / 2.0
        ),
        "macro_recall": float(
            (per_class[0]["recall"] + per_class[1]["recall"]) / 2.0
        ),
        "macro_f1": float((per_class[0]["f1"] + per_class[1]["f1"]) / 2.0),
    }


def metrics_from_predictions(true_labels, predicted_labels):
    return metrics_from_confusion(confusion_matrix(true_labels, predicted_labels))


class WeightedCrossEntropyAccumulator(object):
    """Aggregate sum(w_y * NLL) / sum(w_y), independent of batch splitting."""

    def __init__(self):
        self.numerator = 0.0
        self.denominator = 0.0

    def update_from_logits(self, logits, targets, class_weights):
        per_sample = functional.cross_entropy(
            logits, targets, weight=class_weights, reduction="none"
        )
        denominator = class_weights[targets]
        # Reporting uses float64 accumulation so the epoch statistic does not
        # depend on how the same per-sample terms are partitioned into batches.
        self.numerator += float(per_sample.detach().to(torch.float64).sum().item())
        self.denominator += float(denominator.detach().to(torch.float64).sum().item())
        # Backprop retains the accepted float32/AMP weighted-mean definition.
        return per_sample.sum() / denominator.sum()

    def value(self):
        return safe_divide(self.numerator, self.denominator)


def select_best_epoch(epoch_rows):
    """Select highest integer correct count; ties keep the earliest epoch."""
    if not epoch_rows:
        raise ValueError("No epoch rows")
    best = epoch_rows[0]
    for row in epoch_rows[1:]:
        if int(row["val_correct"]) > int(best["val_correct"]):
            best = row
    return best


def atomic_write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
    os.replace(str(temporary), str(path))


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    rows = list(rows)
    if fieldnames is None:
        if not rows:
            raise ValueError("fieldnames are required for an empty CSV")
        fieldnames = list(rows[0].keys())
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(str(temporary), str(path))


def read_csv(path):
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def summarize_latencies_ms(values):
    if not values:
        raise ValueError("No latency observations")
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean_ms": float(array.mean()),
        "median_ms": float(np.median(array)),
        "p95_ms": float(np.percentile(array, 95)),
        "min_ms": float(array.min()),
        "max_ms": float(array.max()),
    }


def plot_training_curves(csv_path, output_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_csv(csv_path)
    epochs = [int(row["epoch"]) for row in rows]
    train_loss = [float(row["train_loss"]) for row in rows]
    val_loss = [float(row["val_loss"]) for row in rows]
    train_acc = [float(row["train_accuracy"]) for row in rows]
    val_acc = [float(row["val_accuracy"]) for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, train_loss, label="train")
    axes[0].plot(epochs, val_loss, label="validation")
    axes[0].set_title("Weighted cross-entropy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[1].plot(epochs, train_acc, label="train")
    axes[1].plot(epochs, val_acc, label="validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(str(output_path), dpi=180)
    plt.close(figure)


def plot_confusion(matrix, output_path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    array = np.asarray(matrix, dtype=np.int64)
    figure, axis = plt.subplots(figsize=(4.5, 4.0))
    image = axis.imshow(array, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set_xticks([0, 1])
    axis.set_yticks([0, 1])
    axis.set_xticklabels(["0/non-vortex", "1/vortex"])
    axis.set_yticklabels(["0/non-vortex", "1/vortex"])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title(title)
    threshold = float(array.max()) / 2.0 if array.size else 0.0
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                str(int(array[row, column])),
                ha="center",
                va="center",
                color="white" if array[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(str(output_path), dpi=180)
    plt.close(figure)


def assert_finite_metrics(value, prefix="root"):
    if isinstance(value, dict):
        for key, child in value.items():
            assert_finite_metrics(child, prefix + "." + str(key))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            assert_finite_metrics(child, prefix + "[{}]".format(index))
    elif isinstance(value, float) and not math.isfinite(value):
        raise RuntimeError("Non-finite metric at {}".format(prefix))
