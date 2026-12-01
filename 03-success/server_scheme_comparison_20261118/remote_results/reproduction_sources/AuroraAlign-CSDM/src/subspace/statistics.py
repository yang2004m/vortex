"""Spectral statistics for feature matrices.

All functions are deterministic linear algebra on float64 arrays; no labels and
no random numbers are used.  ``X`` is (N, d) and is L2-normalised by the caller
when cosine geometry is intended.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def normalize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def effective_rank(X: np.ndarray, center: bool = True) -> float:
    """exp(entropy of normalised singular values).  1 = rank-one, d = isotropic."""
    X = np.asarray(X, dtype=np.float64)
    if center:
        X = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(X, compute_uv=False)
    s = s[s > 1e-12]
    if s.size == 0:
        return 0.0
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def spectrum(X: np.ndarray, center: bool = True) -> Dict[str, np.ndarray]:
    """Singular values / eigenvalues of the covariance-like matrix."""
    X = np.asarray(X, dtype=np.float64)
    if center:
        X = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(X, compute_uv=False)
    n = max(1, X.shape[0] - 1)
    eig = (s ** 2) / n
    return {"s": s, "eig": eig, "energy": s ** 2}


def spectrum_summary(X: np.ndarray, center: bool = True) -> Dict[str, float]:
    sp = spectrum(X, center)
    eig = sp["eig"]
    tot = float(eig.sum()) if eig.size else 0.0
    if eig.size == 0 or tot <= 0:
        return {"n": int(X.shape[0]), "d": int(X.shape[1]), "effective_rank": 0.0,
                "condition_number": float("nan"), "top1_energy": 0.0, "top5_energy": 0.0,
                "top10_energy": 0.0, "top32_energy": 0.0, "numerical_rank": 0}
    cum = np.cumsum(eig) / tot
    nz = eig[eig > 1e-10 * eig[0]]
    return {
        "n": int(X.shape[0]), "d": int(X.shape[1]),
        "effective_rank": round(effective_rank(X, center), 3),
        "condition_number": round(float(nz[0] / max(nz[-1], 1e-30)), 2) if nz.size else float("nan"),
        "top1_energy": round(float(cum[0]), 4),
        "top5_energy": round(float(cum[min(4, len(cum) - 1)]), 4),
        "top10_energy": round(float(cum[min(9, len(cum) - 1)]), 4),
        "top32_energy": round(float(cum[min(31, len(cum) - 1)]), 4),
        "numerical_rank": int(nz.size),
        "trace": round(float(tot), 4),
    }


def top_components(X: np.ndarray, k: int, center: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Top-k right singular vectors (d×k, orthonormal) and singular values."""
    X = np.asarray(X, dtype=np.float64)
    if center:
        X = X - X.mean(axis=0, keepdims=True)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    k = int(min(k, Vt.shape[0]))
    return Vt[:k].T.copy(), s[:k]


def gram_offdiag(X: np.ndarray) -> Dict[str, float]:
    X = normalize(X)
    G = X @ X.T
    n = G.shape[0]
    off = G[~np.eye(n, dtype=bool)]
    return {"mean": round(float(off.mean()), 4),
            "mean_abs": round(float(np.abs(off).mean()), 4),
            "rms": round(float(np.sqrt((off ** 2).mean())), 4),
            "std": round(float(off.std()), 4)}


def mean_cosine(X: np.ndarray) -> float:
    X = normalize(X)
    G = X @ X.T
    n = G.shape[0]
    return float((G.sum() - n) / (n * (n - 1))) if n > 1 else float("nan")


def principal_angles(U1: np.ndarray, U2: np.ndarray) -> np.ndarray:
    """Principal angles (radians, ascending) between two orthonormal bases."""
    U1 = np.asarray(U1, dtype=np.float64)
    U2 = np.asarray(U2, dtype=np.float64)
    s = np.linalg.svd(U1.T @ U2, compute_uv=False)
    s = np.clip(s, -1.0, 1.0)
    return np.arccos(s)


def subspace_overlap(U1: np.ndarray, U2: np.ndarray) -> Dict[str, float]:
    ang = principal_angles(U1, U2)
    cos = np.cos(ang)
    return {"min_angle_deg": round(float(np.degrees(ang.min())), 3) if ang.size else float("nan"),
            "max_angle_deg": round(float(np.degrees(ang.max())), 3) if ang.size else float("nan"),
            "mean_cos": round(float(cos.mean()), 4) if cos.size else float("nan"),
            "energy_mean": round(float((cos ** 2).mean()), 4) if cos.size else float("nan"),
            "k": int(min(U1.shape[1], U2.shape[1]))}


def projection_energy(X: np.ndarray, Uc: np.ndarray) -> np.ndarray:
    """||P_c z||^2 / ||z||^2 for every row."""
    X = normalize(X)
    return np.sum((X @ Uc) ** 2, axis=1)


def reconstruction_error(X: np.ndarray, Uc: np.ndarray) -> float:
    X = normalize(X)
    R = X - (X @ Uc) @ Uc.T
    return float(np.linalg.norm(R) / np.linalg.norm(X))
