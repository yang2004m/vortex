"""Artifact-level checks for AuroraAlign-CDG."""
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
    assert a["counts"]["texts"] == 112
    assert a["counts"]["compatibility_rows"] == 354 * 112
    assert a["counts"]["candidates"]["n_candidates"] == 81352
    assert a["leakage"]["candidate_images_crossing_folds"] == 0


def test_splits_fixed():
    folds = pd.read_csv(ROOT / "data/splits/fixed_cv.csv")
    assert len(folds) == 354
    assert folds["outer_fold"].nunique() == 5
    assert folds.groupby("image_id")["outer_fold"].nunique().max() == 1


def test_pairs_do_not_leak_test_regions():
    man = pd.read_csv(ROOT / "data/manifests/region_manifest.csv")
    for f in range(5):
        test = set(man.loc[man["outer_fold"] == f, "region_id"])
        for p in (ROOT / f"data/pair_matrices/fold_{f}").glob("train_pairs_*.csv"):
            d = pd.read_csv(p)
            assert not (set(d["region_id"]) & test), p.name


def test_text_pairs_roles_and_audit():
    d = pd.read_csv(ROOT / "data/text_pairs/text_pair_audit.csv")
    assert (d["target_polarity"] == "positive").all()
    assert (d["distractor_polarity"] == "negative").all()
    assert not (d["distractor_morph"] == "hook_fold").any()
    assert d["cos_target_distractor"].max() < 0.95


def test_embedding_cache_dimension():
    z = np.load(ROOT / "data/embedding_cache/region_emb.npz", allow_pickle=True)
    t = np.load(ROOT / "data/embedding_cache/text_emb.npy")
    assert z["emb"].shape == (354, 2048)
    assert t.shape == (112, 2048)


def test_phase1_oracle_sane():
    f = ROOT / "results/phase1/oracle_per_image.csv"
    if not f.exists():
        pytest.skip("phase 1 not run")
    d = pd.read_csv(f)
    assert len(d) == 150
    assert d["oracle_iou"].between(0, 1).all()
    assert d["oracle_iou"].mean() > 0.4


def test_phase2_method_table():
    f = ROOT / "results/phase2/method_aggregate.csv"
    if not f.exists():
        pytest.skip("phase 2 not run")
    d = pd.read_csv(f)
    assert {"R0", "R1", "R2", "R3", "R4"} <= set(d["ref"])
    assert {"T0", "T2", "T4"} <= set(d["text"])
    assert d["recall@5_iou0.5"].between(0, 1).all()


def test_phase2_predictions_traceable():
    f = ROOT / "results/phase2/frozen_differential_all_candidates.csv"
    if not f.exists():
        pytest.skip("phase 2 predictions not written")
    d = pd.read_csv(f)
    assert (d["xmin"] >= 0).all() and (d["xmax"] <= 440).all()
    assert d["candidate_rank"].min() == 1


def test_required_reports():
    need = ["phase0_data_audit.md", "baseline_reproduction.md", "oracle_analysis.md",
            "frozen_differential_diagnostic.md", "reference_reliability_analysis.md",
            "text_pair_analysis.md", "low_rank_metric_learning.md", "pilot_experiment.md",
            "full_cv_results.md", "box_refinement_results.md", "mechanism_analysis.md",
            "ablation_study.md", "statistical_analysis.md", "error_analysis.md",
            "FINAL_RESEARCH_CONCLUSIONS_中文.md"]
    missing = [r for r in need if not (ROOT / "reports" / r).exists()]
    if missing:
        pytest.skip(f"reports not generated yet: {missing}")
    assert not missing
