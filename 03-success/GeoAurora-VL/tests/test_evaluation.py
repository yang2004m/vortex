"""Unit tests for the audited localisation / detection metrics.

Covers the cases demanded by the task book:
  * all predictions positive
  * all predictions negative
  * class imbalance
  * multi-target images
  * empty predictions
  * one prediction box must not match several GT boxes
  * incomplete annotation (instance AP must refuse to report a number)

Run:  python -m pytest tests/test_evaluation.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluation.detection_metrics import binary_metrics, confusion_samples
from evaluation.localization_metrics import (
    ImagePrediction,
    best_iou_at_k,
    greedy_match,
    image_detection_confusion,
    instance_ap,
    iou,
    pointing_at_k,
    proposal_oracle_iou,
    recall_at_k,
    select_threshold_f1,
)

GT = [10.0, 10.0, 30.0, 30.0]          # 20x20 box
PERFECT = [10.0, 10.0, 30.0, 30.0]
HALF = [10.0, 10.0, 20.0, 30.0]        # IoU = 0.5
FAR = [100.0, 100.0, 120.0, 120.0]


def test_iou_identity_and_disjoint():
    assert iou(PERFECT, GT) == pytest.approx(1.0)
    assert iou(FAR, GT) == pytest.approx(0.0)
    assert iou(HALF, GT) == pytest.approx(0.5)


def test_greedy_match_one_to_one():
    """One prediction overlapping two GT boxes may match only one of them."""
    gts = [[10, 10, 30, 30], [12, 12, 32, 32]]
    matches, up, ug = greedy_match([PERFECT], gts, 0.3)
    assert len(matches) == 1
    assert up == []
    assert len(ug) == 1  # the second GT stays unmatched


def test_greedy_match_empty():
    assert greedy_match([], [[0, 0, 1, 1]], 0.3) == ([], [], [0])
    assert greedy_match([[0, 0, 1, 1]], [], 0.3) == ([], [0], [])


def test_recall_at_k_all_positive():
    preds = {f"i{i}": ImagePrediction(f"i{i}", [PERFECT], [1.0]) for i in range(5)}
    gt = {f"i{i}": [GT] for i in range(5)}
    assert all(recall_at_k(preds, gt, 5, 0.3).values())


def test_recall_at_k_all_negative():
    preds = {f"i{i}": ImagePrediction(f"i{i}", [FAR], [0.9]) for i in range(5)}
    gt = {f"i{i}": [GT] for i in range(5)}
    hits = recall_at_k(preds, gt, 5, 0.3)
    assert not any(hits.values())
    assert set(hits) == set(gt)  # denominator must still be every GT image


def test_recall_at_k_empty_prediction_counts_as_miss():
    preds = {"i0": ImagePrediction("i0", [], [])}
    gt = {"i0": [GT]}
    assert recall_at_k(preds, gt, 1, 0.3)["i0"] is False
    assert best_iou_at_k(preds, gt, 1)["i0"] == 0.0


def test_recall_at_k_rank_matters():
    preds = {"i0": ImagePrediction("i0", [FAR, PERFECT], [0.9, 0.5])}
    gt = {"i0": [GT]}
    assert recall_at_k(preds, gt, 1, 0.3)["i0"] is False
    assert recall_at_k(preds, gt, 2, 0.3)["i0"] is True


def test_multi_target_image():
    gts = {"i0": [[10, 10, 30, 30], [100, 100, 120, 120]]}
    preds = {"i0": ImagePrediction("i0", [[10, 10, 30, 30], [100, 100, 120, 120]], [0.9, 0.8])}
    m, up, ug = greedy_match(preds["i0"].boxes, gts["i0"], 0.3)
    assert len(m) == 2 and not up and not ug
    # instance-level recall: both instances found
    assert len(m) / len(gts["i0"]) == pytest.approx(1.0)


def test_pointing_game():
    preds = {"i0": ImagePrediction("i0", [[15, 15, 45, 45]], [1.0])}   # centre (30,30) inside GT
    assert pointing_at_k(preds, {"i0": [GT]}, 1)["i0"] is True
    preds2 = {"i0": ImagePrediction("i0", [[40, 40, 70, 70]], [1.0])}  # centre (55,55) outside
    assert pointing_at_k(preds2, {"i0": [GT]}, 1)["i0"] is False


def test_proposal_oracle():
    assert proposal_oracle_iou([FAR, HALF], [GT]) == pytest.approx(0.5)
    assert proposal_oracle_iou([], [GT]) == 0.0


def test_image_detection_confusion_and_ids():
    pos = {"p1": 0.9, "p2": 0.2}
    neg = {"n1": 0.8, "n2": 0.1, "n3": 0.05}
    c = image_detection_confusion(pos, neg, 0.5)
    assert (c.tp, c.fn, c.fp, c.tn) == (1, 1, 1, 2)
    assert c.tp_ids == ["p1"] and c.fp_ids == ["n1"]
    row = c.as_row()
    assert row["precision"] == pytest.approx(0.5)
    assert row["recall"] == pytest.approx(0.5)


def test_image_detection_confusion_imbalanced():
    """1 positive vs 20 negatives: accuracy looks high, FPR exposes the failure."""
    pos = {"p1": 0.9}
    neg = {f"n{i}": 0.9 for i in range(20)}
    c = image_detection_confusion(pos, neg, 0.5)
    row = c.as_row()
    assert row["recall"] == 1.0 and row["false_positive_rate"] == 1.0
    assert row["accuracy"] == pytest.approx(1 / 21, abs=1e-3)


def test_select_threshold_no_negatives():
    thr = select_threshold_f1({"p1": 0.5}, {})
    assert isinstance(thr, float)


def test_binary_metrics_all_positive_predictions():
    y = np.array([1, 0, 0, 1])
    s = np.array([0.9, 0.9, 0.9, 0.9])
    m = binary_metrics(y, s, 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 2, 0, 0)
    assert m["false_positive_rate"] == 1.0


def test_binary_metrics_all_negative_predictions():
    y = np.array([1, 0])
    s = np.array([0.1, 0.1])
    m = binary_metrics(y, s, 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (0, 0, 1, 1)
    assert m["recall"] == 0.0


def test_confusion_sample_ids():
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, 0.2, 0.8, 0.1])
    out = confusion_samples(y, s, ["a", "b", "c", "d"], 0.5)
    assert out["tp"] == ["a"] and out["fn"] == ["b"] and out["fp"] == ["c"] and out["tn"] == ["d"]


def test_instance_ap_refuses_incomplete_annotation():
    preds = {"i0": ImagePrediction("i0", [PERFECT], [0.9])}
    out = instance_ap(preds, {"i0": [GT]}, 0.5, n_pos=1, annotation_complete=False)
    assert np.isnan(out["ap"])
    assert "annotation_complete" in out["reason"]


def test_instance_ap_perfect_when_complete():
    preds = {"i0": ImagePrediction("i0", [PERFECT], [0.9])}
    out = instance_ap(preds, {"i0": [GT]}, 0.5, n_pos=1, annotation_complete=True)
    assert out["ap"] == pytest.approx(1.0)
