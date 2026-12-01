"""Unit tests for AuroraAlign-MSP (fast, CPU only, no Qwen model)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audit.compatibility import standardize, status_counts  # noqa: E402
from audit.text_semantics import SUBTYPE_FAMILY, V01_POLARITY, parse_description  # noqa: E402
from evaluation.metrics import (best_iou_at_k, detection_metrics, iou,  # noqa: E402
                                localisation_metrics, recall_at_k,
                                select_threshold_f1, ImagePrediction)
from losses.objectives import preservation, region_ce, selective_multipos  # noqa: E402
from models.adapters import build_model  # noqa: E402
from msp_utils.common import effective_rank  # noqa: E402
from pairing.build import build_p1, build_p2, build_p2u  # noqa: E402


# ---------------------------------------------------------------------------
# text parsing
# ---------------------------------------------------------------------------
def test_spiral_requires_center_and_full():
    d = parse_description("A luminous auroral arm winds around a localized center, "
                          "forming a recognizable spiral rather than a single arc.")
    assert d["requires_full_spiral"] and d["requires_winding_center"]
    assert not d["temporal_claim"] and d["static_observable"]


def test_temporal_claim_detected():
    d = parse_description("A rotating vortex whose arm evolves over time.")
    assert d["temporal_claim"]
    assert not d["static_observable"]


def test_no_field_is_invented():
    d = parse_description("Faint grey background.")
    assert set(d["visual_requirements"].split(";")) == {"brightness_contrast",
                                                        "surrounding_context"}
    assert not d["requires_full_spiral"] and not d["requires_winding_center"]


def test_polarity_maps():
    assert V01_POLARITY["Vortex"] == "positive"
    assert V01_POLARITY["Non-Vortex"] == "negative"
    assert SUBTYPE_FAMILY["V1"] == "spiral" and SUBTYPE_FAMILY["H"] == "hard_negative"


# ---------------------------------------------------------------------------
# compatibility
# ---------------------------------------------------------------------------
def test_status_not_merged():
    df = pd.DataFrame({"region_id": ["r1"] * 4, "text_id": ["a", "b", "c", "d"],
                       "compatibility": ["Match", "Partial", "Mismatch", "Unknown"]})
    out = standardize(df)
    assert list(out["status"]) == ["M", "P", "X", "U"]
    assert status_counts(out) == {"M": 1, "P": 1, "X": 1, "U": 1}


def test_bad_status_rejected():
    df = pd.DataFrame({"region_id": ["r1"], "text_id": ["a"], "compatibility": ["maybe"]})
    with pytest.raises(ValueError):
        standardize(df)


# ---------------------------------------------------------------------------
# pairing
# ---------------------------------------------------------------------------
@pytest.fixture
def toy():
    man = pd.DataFrame({
        "region_id": ["r1", "r2", "r3", "r4"],
        "label": [1, 1, 1, 0],
        "outer_fold": [0, 1, 1, 2],
        "silver_tier": ["Silver-High", "Silver-Medium", "Unknown", "Silver-High"],
    })
    texts = [f"t{i}" for i in range(6)]
    comp = pd.DataFrame({
        "region_id": ["r1", "r1", "r2", "r2", "r3", "r4", "r1", "r2"],
        "text_id": ["t0", "t1", "t1", "t2", "t3", "t4", "t5", "t0"],
        "status": ["M", "M", "M", "M", "M", "M", "P", "X"],
    })
    return man, texts, comp


def test_p1_only_match_and_positive_regions(toy):
    man, texts, comp = toy
    p1 = build_p1(man, comp, texts)
    assert set(p1["region_id"]) == {"r1", "r2", "r3"}   # tier filtering is applied later
    assert set(p1["status"]) == {"match"}
    assert ("r1", "t5") not in set(zip(p1["region_id"], p1["text_id"]))   # partial excluded
    assert ("r4", "t4") not in set(zip(p1["region_id"], p1["text_id"]))   # negative region excluded


def test_p2_count_and_frequency_preserved(toy):
    man, texts, comp = toy
    p1 = build_p1(man, comp, texts)
    p2, info = build_p2(man, comp, texts, seed=0)
    assert info["per_region_count_preserved"] and info["text_frequency_preserved"]
    assert len(p2) == len(p1)
    assert p2.groupby("region_id").size().to_dict() == p1.groupby("region_id").size().to_dict()


def test_p2u_avoids_true_pairs(toy):
    man, texts, comp = toy
    p1 = build_p1(man, comp, texts)
    p2u, info = build_p2u(man, comp, texts, seed=0)
    true = set(zip(p1["region_id"], p1["text_id"]))
    assert not (set(zip(p2u["region_id"], p2u["text_id"])) & true)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def test_iou_basic():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert iou([0, 0, 10, 10], [10, 10, 20, 20]) == pytest.approx(0.0)


def test_recall_and_best_iou():
    preds = {"a": ImagePrediction("a", [[0, 0, 10, 10], [50, 50, 60, 60]], [0.9, 0.8])}
    gt = {"a": [[0, 0, 10, 10]]}
    assert recall_at_k(preds, gt, 1, 0.5)["a"]
    assert best_iou_at_k(preds, gt, 5)["a"] == pytest.approx(1.0)
    out = localisation_metrics(preds, gt, [0.5], [1])
    assert out["recall@1_iou0.5"] == 1.0 and out["mean_best_iou@1"] == 1.0


def test_threshold_and_fpr():
    thr = select_threshold_f1([0.9, 0.8], [0.1, 0.2])
    d = detection_metrics([0.9, 0.8], [0.1, 0.2], thr)
    assert d["tp"] == 2 and d["fp"] == 0 and d["fpr"] == 0.0


# ---------------------------------------------------------------------------
# losses / models
# ---------------------------------------------------------------------------
def test_region_loss_identity():
    h = np.array([[1.0, 0.0], [0.0, 1.0]], np.float32)
    s_pos = np.array([1.0, -1.0], np.float32)
    s_neg = np.array([-1.0, 1.0], np.float32)
    import torch
    loss = region_ce(torch.tensor(s_pos), torch.tensor(s_neg), torch.tensor([1, 0]))
    assert float(loss) < 0.2


def test_selective_loss_masks_regions_without_positives():
    import torch
    sim = torch.randn(4, 10)
    pos_idx = torch.tensor([[1, 2], [-1, -1], [3, -1], [-1, -1]])
    pos_w = torch.ones_like(pos_idx, dtype=torch.float32)
    neg_mask = torch.zeros(10, dtype=torch.bool)
    neg_mask[7:] = True
    loss = selective_multipos(sim, pos_idx, pos_w, neg_mask)
    assert np.isfinite(float(loss))
    # only regions 0 and 2 contribute: changing region 1/3 rows must not change the loss
    sim2 = sim.clone()
    sim2[1] += 100.0
    sim2[3] -= 100.0
    assert float(selective_multipos(sim2, pos_idx, pos_w, neg_mask)) == pytest.approx(float(loss), rel=1e-5)


def test_preservation_zero_for_identity():
    import torch
    z = torch.randn(5, 8)
    assert float(preservation(z, z)) == pytest.approx(0.0)


def test_adapter_starts_near_identity():
    import torch
    m = build_model("image", dim=64, hidden=16, dropout=0.0, gamma_init=0.1)
    z = torch.nn.functional.normalize(torch.randn(7, 64), dim=1)
    out = m.project_image(z)
    cos = (out * z).sum(1)
    assert float(cos.min()) > 0.90
    assert m.n_params()["total"] > 0
    d = build_model("dual", dim=64, hidden=16, dropout=0.0)
    assert d.text is not None and d.image is not None
    p = build_model("prototype", dim=64, hidden=16, dropout=0.0)
    assert p.pos.shape == (64,)


def test_effective_rank():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(50, 10))
    assert effective_rank(z) > 5
    rank1 = np.repeat(rng.normal(size=(1, 10)), 50, axis=0)
    assert effective_rank(rank1) < 1.1
