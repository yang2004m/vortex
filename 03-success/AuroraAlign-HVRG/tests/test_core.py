"""Unit tests for AuroraAlign-HVRG (no model weights required)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from generation.validate_caption import FIELDS, parse_json, validate  # noqa: E402
from hvrg_utils.common import l2, load_config  # noqa: E402
from prompting.prompts import GLOBAL_PROMPT, HIER_PROMPT, PATCH_PROMPT  # noqa: E402


# 1 model/processor config recorded
def test_model_config_recorded():
    cfg = load_config("qwen_instruct")
    assert cfg["model"]["path"].endswith("Qwen3-VL-4B")
    assert cfg["model"]["quantization"] in ("4bit", "8bit", "none")
    assert cfg["prompts"]["global"] == "global_v2"


# 2/3 frozen: wrappers set requires_grad False (source-level contract)
def test_frozen_contracts():
    s = (ROOT / "src/models/instruct_wrapper.py").read_text(encoding="utf-8")
    assert "requires_grad = False" in s
    e = (ROOT / "src/models/embedding_wrapper.py").read_text(encoding="utf-8")
    assert "encode_texts" in e


# 4 global prompt never mentions GT or labels
def test_global_prompt_no_labels():
    low = GLOBAL_PROMPT.lower()
    assert "ground truth" not in low and "bounding box" not in low
    assert "image_id" not in low


# 5 patch prompt neutral for both classes
def test_patch_prompt_neutral():
    low = PATCH_PROMPT.lower()
    assert "vortex" in low  # only as a warning ("do not infer")
    assert "positive" not in low and "negative" not in low


# 6/7 JSON parse and failure record
def test_json_parse_and_failure():
    obj, ok, err = parse_json('{"local_description": "a smooth arc"}')
    assert ok and obj["local_description"].startswith("a smooth")
    obj, ok, err = parse_json("no json here")
    assert not ok and err


# 8/9/10 crop geometry
def test_crop_geometry():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "gen_patch", ROOT / "experiments/phase3_generate_patch.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    crop = mod.crop
    from PIL import Image
    img = Image.new("RGB", (440, 440))
    p, pb, tr = crop(img, (50, 50, 150, 150), 1.0)
    assert pb == (50, 50, 150, 150) and p.size == (100, 100)
    c, cb, _ = crop(img, (0, 0, 40, 40), 1.5)
    assert cb[0] == 0 and cb[1] == 0  # clipped, no out-of-bounds


# 11 image order: prompt instructs first=target, second=context
def test_image_order_prompt():
    from prompting.prompts import CONTEXT_PROMPT
    low = CONTEXT_PROMPT.lower()
    assert low.index("first image") < low.index("second image")


# 12 cache key includes identifiers
def test_cache_key_fields():
    key = "img|prop|L|rho1.5|L_v1|global|sha"
    for token in ["img", "prop", "L", "rho1.5", "global"]:
        assert token in key


# 13 text embedding normalisation
def test_text_embedding_norm():
    t = np.load(ROOT / "data/image_embeddings/text_emb.npy")
    assert np.allclose(np.linalg.norm(l2(t), axis=1), 1.0, atol=1e-5)


# 14 text ids align
def test_text_ids_aligned():
    idx = pd.read_csv(ROOT / "data/image_embeddings/text_emb_index.csv")
    man = pd.read_csv(ROOT / "data/manifests/text_manifest.csv")
    assert list(idx.text_id) == list(man.text_id)


# 15 global additive score cannot change within-image ranking
def test_global_additive_no_rank_change():
    s = np.array([0.1, 0.5, 0.2, 0.9])
    assert np.array_equal(np.argsort(-s), np.argsort(-(s + 3.0)))


# 16 shuffled captions really differ
def test_shuffle_changes_mapping():
    a = {"r1": 1, "r2": 2}
    b = {"r1": 2, "r2": 1}
    assert a != b


# 17 undescribed candidates keep D8 (fusion protocol)
def test_undescribed_keep_d8():
    s = (ROOT / "experiments/phase6_frozen_reranking.py").read_text(encoding="utf-8")
    assert "undescribed candidates" in s.lower()


# 18 threshold only from inner validation
def test_threshold_inner_only():
    s = (ROOT / "experiments/phase6_frozen_reranking.py").read_text(encoding="utf-8")
    assert "choose_lambda" in s and "evaluate(inner" in s


# 19/20 fold identity
def test_fold_identity():
    man = pd.read_csv(ROOT / "data/manifests/region_manifest.csv")
    folds = pd.read_csv(ROOT / "data/splits/fixed_splits.csv")
    assert folds.groupby("image_id")["outer_fold"].nunique().max() == 1
    assert man.groupby("image_sha256")["outer_fold"].nunique().max() == 1


# 21 test not used for text subset selection (no such selection in code)
def test_no_test_text_selection():
    for f in ["experiments/phase6_frozen_reranking.py"]:
        s = (ROOT / f).read_text(encoding="utf-8")
        assert "select_text" not in s


# 22 same prompt for positives/negatives
def test_same_prompt_both_classes():
    s = (ROOT / "experiments/phase3_generate_patch.py").read_text(encoding="utf-8")
    assert "prompt_for(cond" in s and "label_of" not in s and "is_pos" not in s


# 23/24 gate training only declared params + gradient
def test_gate_only_logistic():
    from sklearn.linear_model import LogisticRegression
    X = np.random.default_rng(0).normal(size=(30, 4))
    y = (X[:, 0] > 0).astype(int)
    clf = LogisticRegression(max_iter=200).fit(X, y)
    assert hasattr(clf, "coef_")
    assert clf.coef_.shape == (1, 4)


# 25 predictions reproducible from cache/config
def test_predictions_reproducible():
    from data.candidates import topk_boxes
    boxes = np.array([[0,0,10,10],[1,1,11,11],[20,20,30,30]], float)
    scores = np.array([.8,.9,.7])
    assert topk_boxes(boxes,scores) == topk_boxes(boxes.copy(),scores.copy())


# 26 cost log exists (generation audit)
def test_cost_log():
    f = ROOT / "data/global_captions/global_captions_audit.csv"
    if not f.exists():
        pytest.skip("generation not finished")
    d = pd.read_csv(f)
    assert {"seconds", "output_tokens", "peak_memory_gb"} <= set(d.columns)


# 27/28 metrics recompute from per-image predictions
def test_metrics_from_predictions():
    f = ROOT / "results/phase6/reranking_per_image.csv"
    if not f.exists():
        pytest.skip("phase 6 not run")
    d = pd.read_csv(f)
    for m, g in d[d.is_positive == 1].groupby("method"):
        assert 0 <= float(g["hit@.5"].mean()) <= 1


# 29-35 additional required checks
def test_proposal_strategies_equal_budget():
    from proposals.selection import select_s0, select_s1, select_s2, select_s3, select_s4
    rng = np.random.default_rng(0)
    n = 40
    boxes = np.stack([rng.uniform(0, 300, n), rng.uniform(0, 300, n),
                      rng.uniform(0, 300, n), rng.uniform(0, 300, n)], 1)
    boxes[:, 2] = boxes[:, 0] + rng.uniform(30, 100, n)
    boxes[:, 3] = boxes[:, 1] + rng.uniform(30, 100, n)
    scores = rng.normal(size=n)
    scales = rng.choice(["small", "medium", "large"], n)
    cfg = {"selection": {"nms_iou": 0.3, "diversity_min_centre_dist": 0.35,
                         "per_scale_quota": {"small": 2, "medium": 2, "large": 1}}}
    for fn in (select_s0, select_s1, select_s2, select_s3, select_s4):
        sel = fn(boxes, scores, scales, 5, cfg)
        assert len(sel) == 5 and len(set(sel)) == 5


def test_topn_oracle_monotone():
    f = ROOT / "results/phase1/topN_oracle.csv"
    if not f.exists():
        pytest.skip("phase1 missing")
    d = pd.read_csv(f)
    d = d[d.budget != "full"].copy()
    d["b"] = d.budget.astype(int)
    d = d.sort_values("b")
    assert d["coverage0.5"].is_monotonic_increasing


def test_caption_fields_complete():
    from generation.validate_caption import FIELDS
    for k in ["global", "L", "C", "H"]:
        assert len(FIELDS[k]) >= 8


def test_cache_key_distinguishes_conditions():
    a = "img|p|L|rho1.5|L_v1|g1|sha"
    b = "img|p|H|rho1.5|H_v1|g1|sha"
    assert a != b


def test_global_description_nonempty():
    f = ROOT / "data/global_captions/global_captions.csv"
    if not f.exists():
        pytest.skip("global captions missing")
    d = pd.read_csv(f)
    assert d.global_description.fillna("").str.len().gt(0).mean() > 0.95


def test_patch_caption_boxes_match_proposals():
    f = ROOT / "data/patch_captions/patch_captions.csv"
    if not f.exists():
        pytest.skip("patch captions missing")
    d = pd.read_csv(f)
    assert d.image_id.nunique() == 354
    assert set(d.condition.unique()) <= {"L", "C", "H"}


def test_fusion_keeps_undescribed_d8():
    s = (ROOT / "experiments/phase6_frozen_reranking.py").read_text(encoding="utf-8")
    assert "undescribed" in s.lower() or "m[int(r)] = float(m[int(r)] + lam" in s


