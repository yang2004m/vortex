"""Unit tests for the v2 adapter, losses and localisation helpers."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models.adapter import AdapterConfig, CrossModalAdapter, ResidualProjector, l2n  # noqa: E402


def test_projector_preserves_shape_and_normalises():
    p = ResidualProjector(d_in=64, d_hidden=16, dropout=0.0)
    x = torch.randn(5, 64)
    y = p(x)
    assert y.shape == x.shape
    assert torch.allclose(y.norm(dim=-1), torch.ones(5), atol=1e-4)


def test_projector_is_identity_when_delta_is_zero():
    p = ResidualProjector(d_in=32, d_hidden=8, dropout=0.0)
    with torch.no_grad():
        p.fc2.weight.zero_()
        p.fc2.bias.zero_()
    x = l2n(torch.randn(4, 32))
    assert torch.allclose(p(x), x, atol=1e-5)


def test_class_scores_shapes_two_modes():
    for mode in ("contrastive", "prototype"):
        m = CrossModalAdapter(AdapterConfig(d_in=32, hidden=8, dropout=0.0, dual_side=True, loss_type=mode))
        z = torch.randn(6, 32)
        tp = torch.randn(3, 32); tn = torch.randn(2, 32)
        out = m(z, tp, tn)
        assert out["s_pos"].shape == (6,)
        assert out["s_neg"].shape == (6,)
        assert out["h"].shape == (6, 32)


def test_dual_side_changes_text_embedding():
    torch.manual_seed(0)
    m = CrossModalAdapter(AdapterConfig(d_in=16, hidden=4, dropout=0.0, dual_side=True))
    t = torch.randn(3, 16)
    assert not torch.allclose(m.project_text(t), l2n(t), atol=1e-4)
    m2 = CrossModalAdapter(AdapterConfig(d_in=16, hidden=4, dropout=0.0, dual_side=False))
    assert torch.allclose(m2.project_text(t), l2n(t), atol=1e-5)


def test_classification_loss_weights():
    m = CrossModalAdapter(AdapterConfig(d_in=8, hidden=4))
    s_pos = torch.tensor([2.0, -2.0]); s_neg = torch.tensor([-2.0, 2.0])
    y = torch.tensor([1, 1])
    l_uniform = m.classification_loss(s_pos, s_neg, y, torch.ones(2))
    l_hard = m.classification_loss(s_pos, s_neg, y, torch.tensor([1.0, 5.0]))
    # the second (wrong) sample gets more weight -> larger loss
    assert float(l_hard) > float(l_uniform)


def test_geometry_loss_prefers_correct_order():
    m = CrossModalAdapter(AdapterConfig(d_in=8, hidden=4, use_geometry=True))
    pred = torch.tensor([0.1, 0.9]); target = torch.tensor([0.1, 0.9])
    sp = torch.tensor([0.1, 0.9])
    good = m.geometry_loss(pred, target, torch.ones(2), None, sp, margin=0.1)
    pred_bad = torch.tensor([0.9, 0.1])
    bad = m.geometry_loss(pred_bad, target, torch.ones(2), None, sp, margin=0.1)
    assert float(good) < float(bad)


def test_rank_image_topk_and_nms():
    from eval.localize import nms, rank_image, _CandidateTable
    import pandas as pd

    idx = pd.DataFrame({
        "image_id": ["a"] * 3, "row": [0, 1, 2], "split": ["test"] * 3,
        "xmin": [0, 2, 100], "ymin": [0, 2, 100], "xmax": [50, 52, 150], "ymax": [50, 52, 150],
        "patch_id": ["p0", "p1", "p2"],
    })
    emb = np.eye(3, 8, dtype=np.float32)
    t = _CandidateTable(idx, emb)
    scores = np.array([0.9, 0.8, 0.1], dtype=np.float32)
    boxes, sc = rank_image(t, "a", scores, topk=2, nms_iou=0.3)
    assert len(boxes) == 2
    assert sc[0] >= sc[1]
    assert boxes[0][0] == 0  # highest score kept first
    # the overlapping second box is suppressed by NMS (IoU>0.3) only if same location
    assert nms(np.array([[0, 0, 10, 10], [0, 0, 10, 10]]), np.array([1.0, 0.5]), 0.3) == [0]


def test_choose_threshold_bounds():
    from eval.localize import choose_threshold, _CandidateTable
    import pandas as pd

    rows = []
    for i in range(4):
        rows.append({"image_id": f"p{i}", "row": i, "split": "val", "xmin": 0, "ymin": 0,
                     "xmax": 20, "ymax": 20, "patch_id": f"p{i}"})
    for i in range(4):
        rows.append({"image_id": f"n{i}", "row": 4 + i, "split": "val", "xmin": 0, "ymin": 0,
                     "xmax": 20, "ymax": 20, "patch_id": f"n{i}"})
    idx = pd.DataFrame(rows)
    emb = np.zeros((8, 4), dtype=np.float32)
    t = _CandidateTable(idx, emb)
    gt = {f"p{i}": [[0, 0, 20, 20]] for i in range(4)}
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.1, 0.2, 0.3, 0.4], dtype=np.float32)

    def fn(_emb):
        return scores

    thr = choose_threshold(None, t, fn, gt, "val")
    assert 0.1 <= thr <= 0.9
