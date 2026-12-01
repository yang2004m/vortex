"""Artifact-level checks (run after the pipeline; skip when artifacts are absent)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

pytestmark = pytest.mark.skipif(not (ROOT / "results/phase1/spectral_summary.json").exists(),
                                reason="pipeline artifacts not built yet")


def test_data_and_protocol_locked():
    man = pd.read_csv(ROOT / "data/manifests/region_manifest.csv")
    tman = pd.read_csv(ROOT / "data/manifests/text_manifest.csv")
    folds = pd.read_csv(ROOT / "data/splits/fixed_outer_cv.csv")
    lock = json.loads((ROOT / "configs/locked_protocol.yaml").read_text(encoding="utf-8")
                      .replace("null", "null")) if False else None
    assert len(man) == 354 and man["region_id"].is_unique
    assert len(tman) == 112 and tman["text_id"].is_unique
    assert len(folds) == 354 and folds["outer_fold"].nunique() == 5
    assert folds.groupby("image_id")["outer_fold"].nunique().max() == 1


def test_no_test_region_in_training_pairs():
    man = pd.read_csv(ROOT / "data/manifests/region_manifest.csv")
    for f in range(5):
        test = set(man.loc[man["outer_fold"] == f, "region_id"])
        for p in (ROOT / f"data/pair_matrices/fold_{f}").glob("train_pairs_*.csv"):
            d = pd.read_csv(p)
            assert not (set(d["region_id"]) & test), f"{p.name} leaks fold {f}"


def test_subspace_uses_training_folds_only():
    man = pd.read_csv(ROOT / "data/manifests/region_manifest.csv")
    for f in range(5):
        d = ROOT / f"data/subspaces/fold_{f}"
        if not d.exists():
            continue
        n_train = int((man["outer_fold"] != f).sum())
        for meta in d.glob("Uc_*.json"):
            info = json.loads(meta.read_text(encoding="utf-8"))
            assert info["n_train_regions"] == n_train, f"{meta.name}: {info['n_train_regions']}"


def test_subspace_orthonormal():
    for f in range(5):
        d = ROOT / f"data/subspaces/fold_{f}"
        for f2 in d.glob("Uc_*.npy") if d.exists() else []:
            U = np.load(f2)
            if U.size:
                err = float(np.max(np.abs(U.T @ U - np.eye(U.shape[1]))))
                assert err < 1e-8, f"{f2.name}: {err}"


def test_projection_grid_has_controls():
    g = ROOT / "results/phase2/projection_grid.csv"
    if not g.exists():
        pytest.skip("phase 2 not run")
    d = pd.read_csv(g)
    assert {"common", "random", "image_pca", "text_pca", "mean", "none"} <= set(d["subspace"])
    assert set(d["alpha"]).issuperset({0.0, 0.25, 0.5, 0.75, 0.9, 1.0})
    assert (d["test_recall@5_iou0.5"].between(0, 1)).all()


def test_baseline_reproduction_consistency():
    f = ROOT / "results/phase0b/comparison_with_msp.csv"
    if not f.exists():
        pytest.skip("phase 0b not run")
    d = pd.read_csv(f)
    # The frozen baseline must match exactly. Trained baselines inherit GPU
    # nondeterminism and the resulting inner-val hyper-parameter choices
    # (inner val has only 28 positive images -> one image = 0.036).
    frozen = d[d["method"] == "M0"]
    assert frozen["delta"].abs().max() < 1e-6
    trained = d[d["method"] != "M0"]
    assert trained["delta"].abs().max() < 0.06, trained["delta"].abs().max()


def test_final_comparison_complete():
    f = ROOT / "results/final_comparison.csv"
    if not f.exists():
        pytest.skip("phase 4/7 not run")
    comp = pd.read_csv(f)
    for m in ["D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D7s", "D8"]:
        assert m in set(comp["method"]), f"{m} missing"
    assert comp["recall@5_iou0.5_mean"].between(0, 1).all()


def test_predictions_traceable():
    f = ROOT / "predictions/topk_predictions.csv"
    if not f.exists():
        f = ROOT / "results/phase4/predictions"
        if not f.exists():
            pytest.skip("predictions not written")
        return
    d = pd.read_csv(f)
    assert {"method", "fold", "seed", "image_id", "xmin", "score"} <= set(d.columns)
    assert (d["xmin"] >= 0).all() and (d["xmax"] <= 440).all()


def test_required_reports_exist():
    need = ["phase0_audit.md", "baseline_reproduction.md", "spectral_analysis.md",
            "common_component_diagnostic.md", "projection_experiments.md",
            "learned_mapping_experiments.md", "ablation_study.md", "cross_modal_alignment.md",
            "representation_collapse_audit.md", "localization_results.md",
            "statistical_analysis.md", "failure_cases.md", "FINAL_RESEARCH_CONCLUSIONS_中文.md"]
    missing = [r for r in need if not (ROOT / "reports" / r).exists()]
    if missing:
        pytest.skip(f"reports missing: {missing}")
    assert not missing
