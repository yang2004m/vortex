"""Unit tests for AuroraAlign-CSDM (CPU only, no Qwen model)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models.csdm import CSDM, RankOneMap  # noqa: E402
from subspace.shared_projector import (fusion, mean_direction_subspace,  # noqa: E402
                                       mixed_pca_subspace, orthogonality_check,
                                       orthonormalize, project, random_subspace,
                                       residual, soft_suppress)
from subspace.spectral_mapping import (FusionMapping, LearnableSpectralMapping,  # noqa: E402
                                       SpectralMapping)
from subspace.statistics import effective_rank, normalize, projection_energy  # noqa: E402


def _data(n=40, d=32, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d))


# ---- 1. dimensions ----
def test_feature_dimensions_consistent():
    data = np.load(ROOT / "data/embeddings/region_emb.npz", allow_pickle=True)
    V = data["emb"]
    T = np.load(ROOT / "data/embeddings/text_emb.npy")
    assert V.shape[1] == T.shape[1] == 2048
    assert V.shape[0] == 354 and T.shape[0] == 112


# ---- 2-5. projection algebra ----
def test_projection_idempotent_symmetric_orthogonal():
    X = _data()
    Uc = orthonormalize(_data(X.shape[1], 12, seed=3))
    C = project(X, Uc)
    # idempotent: P(P(z)) == P(z)
    assert np.allclose(project(C, Uc), C, atol=1e-9)
    # symmetric: <Px, y> == <x, Py>
    Y = _data(seed=4)
    assert np.allclose(project(X, Uc) @ Y.T, X @ project(Y, Uc).T, atol=1e-9)
    # common/residual orthogonal and exact reconstruction
    U = residual(X, Uc)
    assert np.max(np.abs(np.sum(C * U, axis=1))) < 1e-9
    assert np.allclose(C + U, X, atol=1e-9)
    chk = orthogonality_check(X, Uc)
    assert chk["max_abs_c_dot_u"] < 1e-9
    assert chk["max_orthonormality_error"] < 1e-9


# ---- 6. W = I at init ----
def test_spectral_mapping_identity_at_init():
    Uc = orthonormalize(_data(32, 8, seed=5))
    sm = SpectralMapping(Uc, a=0.8)
    z = torch.tensor(normalize(_data(20, 32, seed=6)), dtype=torch.float32)
    h = sm(z)
    assert float((h - z).abs().max()) < 1e-6


def test_fusion_identity_at_init():
    Uc = orthonormalize(_data(32, 8, seed=7))
    fm = FusionMapping(Uc, 1.0, 1.0)
    z = torch.tensor(normalize(_data(20, 32, seed=8)), dtype=torch.float32)
    assert float((fm(z) - z).abs().max()) < 1e-5


# ---- 7. no NaN / Inf ----
@pytest.mark.parametrize("variant", ["D2", "D3", "D4", "D5", "D6", "D7", "D7s", "D2I", "D2T"])
def test_no_nan_inf(variant):
    Uc = orthonormalize(_data(32, 8, seed=9))
    m = CSDM(variant, Uc, dim=32, hidden=16, dropout=0.0)
    z = torch.tensor(normalize(_data(15, 32, seed=10)), dtype=torch.float32)
    h = m.project_image(z)
    t = m.project_text(z)
    assert torch.isfinite(h).all() and torch.isfinite(t).all()
    if variant in ("D3",):
        assert torch.isfinite(m.regularization())


# ---- 8. spectral scaling condition number ----
def test_spectral_scaling_condition_number():
    Uc = orthonormalize(_data(64, 16, seed=11))
    z = _data(50, 64, seed=12)
    for delta in (-0.8, -0.4, 0.0, 0.4, 0.8):
        U = torch.tensor(Uc, dtype=torch.float64)
        W = torch.eye(64, dtype=torch.float64) + U @ torch.diag(torch.full((16,), delta, dtype=torch.float64)) @ U.T
        s = torch.linalg.svdvals(W)
        cond = float(s.max() / s.min())
        assert cond <= 10.0 and np.isfinite(cond)


# ---- 9. frozen Qwen untouched ----
def test_no_qwen_parameters_are_trainable():
    Uc = orthonormalize(_data(8, 32, seed=13))
    for variant in ("D2", "D3", "D4", "D5", "D6", "D7", "D7s"):
        m = CSDM(variant, Uc, dim=32, hidden=16)
        names = [n for n, _ in m.named_parameters()]
        assert not any("qwen" in n.lower() for n in names)
        assert all(p.requires_grad for p in m.parameters())


# ---- subspace constructions ----
def test_mixed_pca_and_mean_direction_orthonormal():
    V, T = _data(60, 32, seed=14), _data(30, 32, seed=15)
    for U in (mixed_pca_subspace(V, T, 8), mean_direction_subspace(V, T, 3),
              random_subspace(32, 8, seed=0)):
        k = U.shape[1]
        assert np.max(np.abs(U.T @ U - np.eye(k))) < 1e-9


def test_soft_suppression_energy_decreases():
    X = normalize(_data(50, 32, seed=16))
    Uc = orthonormalize(_data(32, 8, seed=17))
    e0 = projection_energy(X, Uc).mean()
    e1 = projection_energy(soft_suppress(X, Uc, 1.0, normalize_out=False), Uc).mean()
    assert e1 < e0 * 1e-6


def test_effective_rank_behaviour():
    rng = np.random.default_rng(0)
    assert effective_rank(rng.normal(size=(60, 20))) > 10
    assert effective_rank(np.repeat(rng.normal(size=(1, 20)), 60, axis=0)) < 1.1

