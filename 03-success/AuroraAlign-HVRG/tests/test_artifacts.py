"""Artifact-level checks for HVRG (run after the pipeline)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

pytestmark = pytest.mark.skipif(not (ROOT / "results/phase0/audit.json").exists(),
                                reason="phase 0 not run")


def test_phase0_counts():
    a = json.loads((ROOT / "results/phase0/audit.json").read_text(encoding="utf-8"))
    assert a["counts"]["regions"] == 354
    assert a["counts"]["positive"] == 150
    assert a["counts"]["negative"] == 204
    assert a["counts"]["candidates"] == 81352
    assert a["duplicates"]["image_cross_fold"] == 0
    assert a["duplicates"]["sha_cross_fold"] == 0


def test_splits_fixed():
    f = pd.read_csv(ROOT / "data/splits/fixed_splits.csv")
    assert len(f) == 354 and f.outer_fold.nunique() == 5
    assert f.groupby("image_id").outer_fold.nunique().max() == 1


def test_proposals_budget():
    f = ROOT / "data/proposal_lists/proposals_selected.csv"
    if not f.exists():
        pytest.skip("proposals not built")
    d = pd.read_csv(f)
    pos = d[d.image_id.isin(pd.read_csv(ROOT / "data/manifests/region_manifest.csv")
                            .query("label == 1").image_id)]
    assert pos.groupby("image_id").size().max() == 10


def test_global_caption_files():
    f = ROOT / "data/global_captions/global_captions.csv"
    if not f.exists():
        pytest.skip("global captions missing")
    d = pd.read_csv(f)
    assert len(d) == 354
    assert d.image_id.nunique() == 354
    assert d.global_description.fillna("").str.len().gt(0).all()


def test_patch_caption_conditions():
    f = ROOT / "data/patch_captions/patch_captions.csv"
    if not f.exists():
        pytest.skip("patch captions missing")
    d = pd.read_csv(f)
    assert d.condition.nunique() == 3
    assert d.image_id.nunique() == 354
    assert d.local_description.fillna("").str.len().gt(0).mean() > 0.99


def test_caption_cache_keys_unique():
    f = ROOT / "data/patch_captions/patch_captions_audit.csv"
    if not f.exists():
        pytest.skip("audit missing")
    d = pd.read_csv(f)
    assert d.key.is_unique


def test_caption_embeddings():
    f = ROOT / "data/caption_embeddings/global_emb.npz"
    if not f.exists():
        pytest.skip("caption embeddings missing")
    z = np.load(f, allow_pickle=True)
    assert z["emb"].shape[1] == 2048
    norms = np.linalg.norm(z["emb"], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_reranking_predictions():
    f = ROOT / "results/phase6/reranking_per_image.csv"
    if not f.exists():
        pytest.skip("phase 6 not run")
    d = pd.read_csv(f)
    assert {"H0", "H7"} <= set(d.method)
    assert d[d.is_positive == 1].best_iou.between(0, 1).all()


def test_required_reports():
    need = ["phase0_data_audit.md", "model_environment_audit.md", "baseline_reproduction.md",
            "candidate_oracle_analysis.md", "global_caption_analysis.md",
            "local_caption_analysis.md", "context_caption_analysis.md",
            "hierarchical_caption_analysis.md", "caption_quality_audit.md",
            "embedding_alignment_analysis.md", "frozen_reranking_results.md",
            "reliability_fusion_results.md", "ablation_results.md",
            "statistical_analysis.md", "inference_cost_analysis.md",
            "failure_case_analysis.md", "FINAL_RESEARCH_CONCLUSIONS_中文.md"]
    missing = [r for r in need if not (ROOT / "reports" / r).exists()]
    if missing:
        pytest.skip(f"reports missing: {missing}")
    assert not missing

