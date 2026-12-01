from __future__ import print_function

import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from metrics import (
    WeightedCrossEntropyAccumulator,
    metrics_from_predictions,
    plot_confusion,
    plot_training_curves,
    select_best_epoch,
    write_csv,
)
from integrity import TEMPORARY_ROOT


class MetricsTests(unittest.TestCase):
    def test_hand_computed_binary_metrics(self):
        metrics = metrics_from_predictions(
            [0, 0, 0, 0, 1, 1], [0, 0, 1, 1, 1, 1]
        )
        self.assertEqual(metrics["confusion_matrix_true_rows_pred_columns"], [[2, 2], [0, 2]])
        self.assertAlmostEqual(metrics["accuracy"], 2.0 / 3.0)
        self.assertAlmostEqual(metrics["class_0"]["precision"], 1.0)
        self.assertAlmostEqual(metrics["class_0"]["recall"], 0.5)
        self.assertAlmostEqual(metrics["class_0"]["f1"], 2.0 / 3.0)
        self.assertAlmostEqual(metrics["class_1"]["precision"], 0.5)
        self.assertAlmostEqual(metrics["class_1"]["recall"], 1.0)
        self.assertAlmostEqual(metrics["class_1"]["f1"], 2.0 / 3.0)
        self.assertAlmostEqual(metrics["macro_precision"], 0.75)
        self.assertAlmostEqual(metrics["macro_recall"], 0.75)
        self.assertAlmostEqual(metrics["macro_f1"], 2.0 / 3.0)

    def test_zero_division_is_zero(self):
        metrics = metrics_from_predictions([0, 0], [0, 0])
        self.assertEqual(metrics["class_1"]["precision"], 0.0)
        self.assertEqual(metrics["class_1"]["recall"], 0.0)
        self.assertEqual(metrics["class_1"]["f1"], 0.0)

    def test_weighted_ce_aggregate_is_batch_partition_invariant(self):
        logits = torch.tensor([[2.0, 0.0], [0.1, 0.9], [0.5, 0.2], [0.0, 1.0]])
        targets = torch.tensor([0, 1, 1, 0])
        weights = torch.tensor([1.2, 0.8])
        whole = WeightedCrossEntropyAccumulator()
        whole.update_from_logits(logits, targets, weights)
        split = WeightedCrossEntropyAccumulator()
        split.update_from_logits(logits[:1], targets[:1], weights)
        split.update_from_logits(logits[1:], targets[1:], weights)
        self.assertAlmostEqual(whole.value(), split.value(), places=7)

    def test_best_epoch_tie_keeps_earliest(self):
        rows = [
            {"epoch": 1, "val_correct": 800},
            {"epoch": 2, "val_correct": 810},
            {"epoch": 3, "val_correct": 810},
        ]
        self.assertEqual(select_best_epoch(rows)["epoch"], 2)

    def test_required_plots_can_be_rendered(self):
        TEMPORARY_ROOT.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="plot_test_", dir=str(TEMPORARY_ROOT)))
        try:
            curves = directory / "curves.csv"
            write_csv(
                curves,
                [
                    {
                        "epoch": 1,
                        "train_loss": 0.7,
                        "val_loss": 0.8,
                        "train_accuracy": 0.5,
                        "val_accuracy": 0.4,
                    },
                    {
                        "epoch": 2,
                        "train_loss": 0.6,
                        "val_loss": 0.7,
                        "train_accuracy": 0.6,
                        "val_accuracy": 0.5,
                    },
                ],
            )
            curve_png = directory / "curves.png"
            confusion_png = directory / "confusion.png"
            plot_training_curves(curves, curve_png)
            plot_confusion([[2, 1], [1, 2]], confusion_png, "test")
            self.assertGreater(curve_png.stat().st_size, 0)
            self.assertGreater(confusion_png.stat().st_size, 0)
        finally:
            shutil.rmtree(str(directory))


if __name__ == "__main__":
    unittest.main()
