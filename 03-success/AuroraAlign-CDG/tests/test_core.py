"""Unit tests for AuroraAlign-CDG (CPU only)."""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cdg_utils.common import l2, load_config  # noqa: E402
from evaluation.metrics import iou  # noqa: E402
from losses.region_ranking import pairwise_ranking_loss  # noqa: E402
from models.differential_scorer import DifferentialScorer, logodds  # noqa: E402
from models.low_rank_metric import LowRankMetric, gradient_check  # noqa: E402
from reference.fixed_reference import apply_reference, image_mean_reference  # noqa: E402
from reference.local_reference import (iou_matrix, local_reference,  # noqa: E402
                                       random_reference, ring_indices)
from text.semantic_contrast import difference_vectors  # noqa: E402


def _boxes(n=12, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x, y = rng.integers(0, 360, size=2)
        w = rng.integers(48, 90)
        out.append([x, y, min(440, x + w), min(440, y + w)])
    return np.array(out, dtype=float)


def _emb(n=12, d=64, seed=1):
    return l2(np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32))


# 1 dimensions
def test_feature_dimensions():
    z = np.load(ROOT / "data/embedding_cache/region_emb.npz", allow_pickle=True)
    t = np.load(ROOT / "data/embedding_cache/text_emb.npy")
    assert z["emb"].shape[1] == t.shape[1] == 2048
    assert z["emb"].shape[0] == 354 and t.shape[0] == 112


# 2 normalisation
def test_normalisation():
    x = np.random.default_rng(0).normal(size=(7, 16))
    assert np.allclose(np.linalg.norm(l2(x), axis=1), 1.0)
    assert np.allclose(l2(np.zeros((1, 4))), 0.0)


# 3 fixed reference does not change linear ranking
def test_fixed_reference_ranking_invariance():
    v = l2(np.random.default_rng(2).normal(size=(9, 64)))
    r = image_mean_reference(v)
    q = l2(np.random.default_rng(3).normal(size=64))
    a = v @ q
    b = apply_reference(v, r, "raw") @ q
    assert np.array_equal(np.argsort(a), np.argsort(b))
    # norm variant is a different score and must be allowed to change the order
    c = apply_reference(v, r, "norm") @ q
    assert not np.allclose(np.sort(a), np.sort(c))


# 4 additive common bias invariance of the double difference
def test_double_difference_additive_bias_invariance():
    rng = np.random.default_rng(4)
    v, r = rng.normal(size=(6, 32)), rng.normal(size=(6, 32))
    tp, tn = rng.normal(size=32), rng.normal(size=32)
    M = np.eye(32) + 0.1 * rng.normal(size=(32, 32))
    a = np.random.default_rng(5).normal(size=32)
    c = np.random.default_rng(6).normal(size=32)
    s0 = (v - r) @ M @ (tp - tn)
    s1 = ((v + a) - (r + a)) @ M @ ((tp + c) - (tn + c))
    assert np.allclose(s0, s1, atol=1e-9)


# 5 candidate-conditioned reference changes per candidate
def test_reference_varies_with_candidate():
    b = _boxes(15, 7)
    out = local_reference(_emb(15, 32), b, load_config("differential"))
    assert out["refs"].shape == (15, 32)
    assert len({tuple(np.round(x[:4], 4)) for x in out["refs"]}) > 5
    assert out["counts"].min() >= 1


# 6 reference selection never reads GT
def test_reference_api_has_no_gt():
    args = inspect.getfullargspec(local_reference).args
    assert "gt" not in [a.lower() for a in args]
    args2 = inspect.getfullargspec(ring_indices).args
    assert "gt" not in [a.lower() for a in args2]


# 7 same seed reproducibility
def test_reference_reproducible():
    b = _boxes(10, 8)
    e = _emb(10, 32, seed=9)
    cfg = load_config("differential")
    a = random_reference(e, b, cfg, seed=3)["refs"]
    c = random_reference(e, b, cfg, seed=3)["refs"]
    assert np.allclose(a, c)


# 8 low-rank metric stays positive and conditioned
def test_low_rank_metric_stability():
    m = LowRankMetric(64, 8, bound=0.95)
    with torch.no_grad():
        m.theta.fill_(1.0)
    ev = m.eigenvalues()
    assert float(ev.min()) >= 0.05 - 1e-6
    assert m.condition_number() <= 40.0
    x = torch.randn(5, 64)
    y = torch.randn(5, 64)
    assert torch.allclose((m.apply(x) * y).sum(1), (x * m.apply(y)).sum(1), atol=1e-5)


# 9 zero initialisation still has gradients
def test_zero_init_has_gradient():
    chk = gradient_check(64, 8)
    assert chk["grad_norm"] > 0
    assert chk["grad_max"] > 0


# 10 frozen backbone is not trainable
def test_frozen_backbone_not_trainable():
    import models.frozen_qwen as fq
    spec = fq.frozen_spec()
    assert spec["trainable"] is False
    assert spec["dim"] == 2048
    # the project must not import a Qwen model class
    text = (ROOT / "src/models/adapters.py").read_text(encoding="utf-8")
    assert "transformers" not in text


# 11 random text control keeps pair count and roles
def test_random_text_control_matches_count():
    import pandas as pd
    T = pd.read_csv(ROOT / "data/text_pairs/T2.csv")
    for s in (0, 1, 2):
        R = pd.read_csv(ROOT / ("data/text_pairs/T3_seed%d.csv" % s))
        assert len(R) == len(T)
        assert (R["target_morph"].isin(["spiral", "curl"])).all()
        assert not (R["distractor_morph"] == "hook_fold").any()


# 12 all candidates of one image inherit the image fold
def test_candidates_same_fold():
    import pandas as pd
    folds = pd.read_csv(ROOT / "data/splits/fixed_cv.csv")
    inv = pd.read_csv(ROOT / "data/proposal_metadata/candidate_inventory.csv")
    m = dict(zip(folds["image_id"], folds["outer_fold"]))
    assert set(inv["image_id"]).issubset(m)
    assert folds.groupby("image_id")["outer_fold"].nunique().max() == 1


# 13 IoU / NMS consistent with the old implementation
def test_iou_matches_reference():
    rng = np.random.default_rng(11)
    for _ in range(30):
        a = rng.uniform(0, 400, 4)
        b = rng.uniform(0, 400, 4)
        a[2:] = np.maximum(a[2:], a[:2] + 1)
        b[2:] = np.maximum(b[2:], b[:2] + 1)
        # brute-force IoU
        x0, y0 = max(a[0], b[0]), max(a[1], b[1])
        x1, y1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        assert abs(iou(a, b) - inter / ua) < 1e-9


# 14 unknown candidates are not forced to be negatives
def test_ignore_unknown_region():
    ious = torch.tensor([0.02, 0.04, 0.03, 0.01])
    scores = torch.zeros(4)
    loss = pairwise_ranking_loss(scores, ious, delta=0.1, ignore_iou=0.1)
    assert float(loss) == 0.0
    ious2 = torch.tensor([0.8, 0.01, 0.02, 0.03])
    assert float(pairwise_ranking_loss(scores, ious2, delta=0.1, ignore_iou=0.1)) > 0


# 15 test fold is not used by text pairs / reference (structural)
def test_no_test_labels_in_pairs():
    import pandas as pd
    for name in ["T1.csv", "T2.csv", "T3_seed0.csv"]:
        d = pd.read_csv(ROOT / "data/text_pairs" / name)
        assert "region_id" not in d.columns
        assert "image_id" not in d.columns


# 16 oracle definition
def test_oracle_definition():
    gt = [10, 10, 50, 50]
    boxes = np.array([[10, 10, 50, 50], [100, 100, 140, 140], [12, 12, 48, 48]], float)
    vals = [iou(b, gt) for b in boxes]
    assert max(vals) == 1.0


# 17 actual per-candidate predictions exist after a run
def test_saved_predictions_exist():
    f = ROOT / "results/phase2/frozen_differential_all_candidates.csv"
    if not f.exists():
        pytest.skip("phase 2 predictions not written yet")
    import pandas as pd
    d = pd.read_csv(f)
    assert {"image_id", "xmin", "score", "candidate_rank"} <= set(d.columns)
    assert len(d) > 1000


# 18 failures are not silently replaced by cache
def test_no_stale_cache_fallback():
    text = (ROOT / "src/training/baselines.py").read_text(encoding="utf-8")
    assert "except Exception" not in text
    assert "pass" not in text.split("def train_one")[1].split("def evaluate")[0]

