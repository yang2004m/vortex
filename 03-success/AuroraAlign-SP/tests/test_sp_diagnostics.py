"""Unit tests for the AuroraAlign-SP diagnostics.

The tests pin down the definitions, because every Phase 0 conclusion depends on
them: effective rank on n >> d data, anti-parallel banks, Fisher ratio, and the
difference between a fully collapsed bank and one whose centroids are merely
anti-parallel.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sp.diagnostics import (class_structure, cosine_stats, full_report,  # noqa: E402
                            spectrum)


def test_effective_rank_of_rank_one_bank():
    """12 pos + 12 neg all on one axis -> effective rank ~1 and cos ~ +/-1."""
    pos = np.tile(np.array([1.0, 0.0, 0.0] + [0.0] * 5), (12, 1))
    neg = np.tile(np.array([-1.0, 0.0, 0.0] + [0.0] * 5), (12, 1))
    sp = spectrum(np.vstack([pos, neg]), centre=True)
    assert sp["eff_rank"] == pytest.approx(1.0, abs=0.05)
    cs = class_structure(pos, neg)
    assert cs["centroid_cos"] == pytest.approx(-1.0, abs=1e-6)
    assert cs["within_scatter_pos"] == pytest.approx(0.0, abs=1e-9)
    assert cs["fisher_ratio"] > 1e6


def test_effective_rank_of_spread_bank():
    rng = np.random.default_rng(0)
    pos = rng.normal(size=(12, 64)); neg = rng.normal(size=(12, 64))
    sp = spectrum(np.vstack([pos, neg]), centre=True)
    assert sp["eff_rank"] > 5.0
    cs = class_structure(pos, neg)
    assert abs(cs["centroid_cos"]) < 0.6


def test_centred_vs_uncentred_rank_differ():
    """A bank with one dominant shared direction: uncentred rank << centred rank."""
    rng = np.random.default_rng(1)
    shared = np.ones((1, 64))
    X = shared * 5 + rng.normal(size=(24, 64)) * 0.1
    uncent = spectrum(X, centre=False)["eff_rank"]
    cent = spectrum(X, centre=True)["eff_rank"]
    assert cent > uncent


def test_cosine_stats_excludes_self():
    X = np.eye(4)[:, :8]
    s = cosine_stats(X)
    assert s["max"] == pytest.approx(0.0, abs=1e-9)   # orthogonal basis
    assert s["mean"] == pytest.approx(0.0, abs=1e-9)


def test_spectrum_large_n_uses_covariance_path():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(5000, 32))
    sp = spectrum(X, centre=True, max_samples=1000)
    assert 20 < sp["eff_rank"] <= 33        # capped by the sample count and the dim


def test_full_report_keys():
    rng = np.random.default_rng(3)
    pos = rng.normal(size=(12, 32)); neg = rng.normal(size=(12, 32))
    row, sp = full_report(pos, neg, "unit")
    for k in ["pos_pos_cos_mean", "pos_neg_cos_mean", "class_centroid_cos",
              "class_fisher_ratio", "spec_cent_eff_rank", "angular_pos_mean_deg"]:
        assert k in row
    assert "cent_eff_rank" in sp


def test_fisher_ratio_is_scale_free():
    rng = np.random.default_rng(4)
    pos = rng.normal(size=(12, 16)); neg = rng.normal(size=(12, 16))
    a = class_structure(pos, neg)["fisher_ratio"]
    b = class_structure(pos * 3, neg * 3)["fisher_ratio"]
    assert a == pytest.approx(b, rel=1e-6)
