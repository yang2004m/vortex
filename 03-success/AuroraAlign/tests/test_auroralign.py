"""Unit tests for AuroraAlign building blocks.

Covers: adapter identity/scale behaviour, loss shapes and gradients, prototype
sources, NMS, threshold selection, region metrics and the localisation wrapper.
Run:  python -m pytest tests -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from losses.bbox_loss import box_loss, giou_loss  # noqa: E402
from losses.consistency import consistency_loss  # noqa: E402
from losses.contrastive import align_loss  # noqa: E402
from losses.preservation import preservation_loss  # noqa: E402
from losses.ranking import margin_ranking_loss  # noqa: E402
from models.dual_adapter import DualAdapter  # noqa: E402
from models.image_adapter import ImageAdapter, l2n  # noqa: E402
from models.prototype_head import LearnablePrototypes, random_prototypes  # noqa: E402
from models.text_adapter import TextAdapter  # noqa: E402


def test_image_adapter_starts_near_identity():
    a = ImageAdapter(dim=64, hidden=16, dropout=0.0, gamma_init=0.1)
    z = l2n(torch.randn(7, 64))
    out = a(z)
    assert out.shape == z.shape
    assert torch.allclose(out.norm(dim=-1), torch.ones(7), atol=1e-4)
    # with a small initial gamma the adapted vector is close to the input
    assert (out - z).norm(dim=-1).mean() < 0.5


def test_text_adapter_normalises():
    a = TextAdapter(dim=32, hidden=8, dropout=0.0)
    t = torch.randn(5, 32)
    out = a(t)
    assert torch.allclose(out.norm(dim=-1), torch.ones(5), atol=1e-4)


def test_dual_adapter_scores_and_params():
    m = DualAdapter(dim=64, hidden=16, dropout=0.0, dual_side=True)
    z = torch.randn(6, 64)
    tp = torch.randn(3, 64)
    tn = torch.randn(4, 64)
    r = m(z, tp, tn)
    assert r["score"].shape == (6,)
    assert r["s_pos"].shape == (6,) and r["s_neg"].shape == (6,)
    p = m.n_params()
    assert p["image_adapter"] > 0 and p["text_adapter"] > 0
    assert p["total"] == p["image_adapter"] + p["text_adapter"] + 1


def test_image_only_adapter_keeps_text_frozen():
    m = DualAdapter(dim=32, hidden=8, dropout=0.0, dual_side=False)
    t = l2n(torch.randn(4, 32))
    assert torch.allclose(m.project_text(t), t, atol=1e-5)


def test_prototypes():
    pos, neg = random_prototypes(dim=64, k=12, seed=0)
    assert pos.shape == (12, 64) and neg.shape == (12, 64)
    assert np.allclose(np.linalg.norm(pos, axis=1), 1.0, atol=1e-5)
    lp = LearnablePrototypes(64, k=12, seed=0)
    p, n = lp()
    assert p.shape == (12, 64)
    assert lp.n_params() == 2 * 12 * 64


def test_align_loss_gradient():
    s_pos = torch.tensor([2.0, -1.0], requires_grad=True)
    s_neg = torch.tensor([-2.0, 1.0], requires_grad=True)
    y = torch.tensor([1, 1])
    loss = align_loss(s_pos, s_neg, y)
    loss.backward()
    assert s_pos.grad is not None and float(loss) >= 0


def test_margin_ranking_prefers_separation():
    good = margin_ranking_loss(torch.tensor([1.0, 1.0]), torch.tensor([-1.0, -0.5]))
    bad = margin_ranking_loss(torch.tensor([0.0, 0.0]), torch.tensor([0.5, 0.9]))
    assert float(good) < float(bad)


def test_preservation_and_consistency():
    z = l2n(torch.randn(5, 16))
    assert float(preservation_loss(z, z)) == pytest.approx(0.0, abs=1e-6)
    la = torch.tensor([[0.0, 3.0], [3.0, 0.0]])
    assert float(consistency_loss(la, la)) == pytest.approx(0.0, abs=1e-6)
    assert float(consistency_loss(la, torch.zeros_like(la))) > 0


def test_bbox_losses():
    pred = torch.tensor([[10.0, 10.0, 20.0, 20.0]])
    tgt = torch.tensor([[10.0, 10.0, 20.0, 20.0]])
    assert float(giou_loss(pred, tgt)) == pytest.approx(0.0, abs=1e-5)
    assert float(box_loss(pred, tgt)) == pytest.approx(0.0, abs=1e-4)
    bad = torch.tensor([[30.0, 30.0, 10.0, 10.0]])
    assert float(box_loss(bad, tgt)) > 0


def test_nms_and_threshold():
    from localization.patch_generator import nms
    from localization.postprocess import choose_threshold, topk_boxes

    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [50, 50, 60, 60]], float)
    scores = np.array([0.9, 0.8, 0.1])
    keep = nms(boxes, scores, 0.3)
    assert keep[0] == 0 and len(keep) == 2
    b, s = topk_boxes(boxes, scores, k=1, iou=0.3)
    assert len(b) == 1 and s[0] == 0.9
    thr = choose_threshold([0.9, 0.8], [0.1, 0.2])
    assert 0.2 <= thr <= 0.8


def test_region_metrics_and_localisation_wrapper():
    from evaluation.region_metrics import region_metrics
    from evaluation.localization_metrics import ImagePrediction, localisation_metrics

    r = region_metrics([0.8, 0.7, 0.9], [0.1, 0.2, 0.0])
    assert r["region_auc"] == pytest.approx(1.0)
    preds = {"i0": ImagePrediction("i0", [[10, 10, 30, 30]], [0.9])}
    gt = {"i0": [[10, 10, 30, 30]]}
    out = localisation_metrics(preds, gt)
    assert out["recall@1_iou0.5"] == 1.0
    assert out["mean_best_iou@5"] == 1.0


def test_ap50_refuses_incomplete_annotation():
    from evaluation.localization_metrics import ImagePrediction, ap50

    preds = {"i0": ImagePrediction("i0", [[10, 10, 30, 30]], [0.9])}
    gt = {"i0": [[10, 10, 30, 30]]}
    out = ap50(preds, gt)
    assert np.isnan(out["ap"])
