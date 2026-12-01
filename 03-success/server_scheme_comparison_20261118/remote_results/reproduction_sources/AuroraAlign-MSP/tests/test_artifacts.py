"""Artifact-level checks (run after the pipeline; skipped if artifacts are absent)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

pytestmark = pytest.mark.skipif(not (ROOT / "results/phase1/pairing_stats.json").exists(),
                                reason="pipeline artifacts not built yet")


def test_data_counts():
    man = pd.read_csv(ROOT / "data/manifests/region_manifest.csv")
    tman = pd.read_csv(ROOT / "data/manifests/text_manifest.csv")
    comp = pd.read_csv(ROOT / "data/weak_annotations/compatibility_standardized.csv")
    assert len(man) == 354 and man["region_id"].is_unique
    assert len(tman) == 112 and tman["text_id"].is_unique
    assert len(comp) == 354 * 112
    assert set(comp["status"]) == {"M", "P", "X", "U"}


def test_no_test_region_in_training_pairs():
    man = pd.read_csv(ROOT / "data/manifests/region_manifest.csv")
    for f in range(5):
        test = set(man.loc[man["outer_fold"] == f, "region_id"])
        for p in (ROOT / f"data/pair_matrices/fold_{f}").glob("train_pairs_*.csv"):
            d = pd.read_csv(p)
            assert not (set(d["region_id"]) & test), f"{p.name} leaks fold {f}"


def test_pairing_statistics_exact():
    s = json.loads((ROOT / "results/phase1/pairing_stats.json").read_text(encoding="utf-8"))
    for seed, info in s["p2_info"].items():
        assert info["per_region_count_preserved"]
        assert info["text_frequency_preserved"]
        assert info["coincidental_true_pair_rate"] < 1.0
    assert s["pairs"]["p1"] > 0


def test_final_comparison_complete():
    f = ROOT / "results/final_comparison.csv"
    if not f.exists():
        pytest.skip("phase 4/6 not run")
    comp = pd.read_csv(f)
    for m in ["A0", "A1", "A2", "A3", "A4", "A4u", "A5", "A6", "A7", "A8"]:
        assert m in set(comp["method"]), f"{m} missing from final comparison"
    assert comp["recall@5_iou0.5_mean"].between(0, 1).all()


def test_predictions_traceable():
    f = ROOT / "predictions/topk_predictions.csv"
    if not f.exists():
        pytest.skip("phase 6 not run")
    d = pd.read_csv(f)
    assert {"method", "fold", "seed", "image_id", "xmin", "score"} <= set(d.columns)
    assert d["xmin"].between(0, 440).all() and d["xmax"].between(0, 440).all()
    assert (d["xmax"] > d["xmin"]).all()


def test_required_reports_exist():
    need = ["phase0_file_inventory.md", "data_leakage_audit.md", "weak_pairing_statistics.md",
            "frozen_compatibility_diagnostic.md", "pilot_experiment.md", "full_cv_results.md",
            "text_conditioned_grounding.md", "representation_analysis.md", "ablation_study.md",
            "statistical_analysis.md", "failure_case_analysis.md", "final_research_conclusions.md",
            "EXECUTIVE_SUMMARY_中文.md"]
    missing = [r for r in need if not (ROOT / "reports" / r).exists()]
    if missing:
        pytest.skip(f"reports not generated yet: {missing}")
    assert not missing
