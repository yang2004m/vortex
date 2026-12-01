"""Shared projector: common subspace, projection / residual and the three
common-direction constructions (C1 mixed PCA, C2 modal intersection, C3 mean).

Everything is label-free.  When used inside a fold, the caller passes only the
training-fold regions (and the fixed text library).
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from .statistics import normalize, top_components


# ---------------------------------------------------------------------------
# subspace constructions
# ---------------------------------------------------------------------------
def mixed_pca_subspace(V: np.ndarray, T: np.ndarray, k: int,
                       image_weight: float = 1.0, text_weight: float = 1.0) -> np.ndarray:
    """C1: PCA of the two modalities after putting equal total weight on each."""
    V, T = normalize(V), normalize(T)
    Vc = V - V.mean(0, keepdims=True)
    Tc = T - T.mean(0, keepdims=True)
    # per-sample weights so that each modality contributes `weight` in total
    wv = np.sqrt(image_weight / max(len(Vc), 1))
    wt = np.sqrt(text_weight / max(len(Tc), 1))
    Z = np.vstack([Vc * wv, Tc * wt])
    U, _ = top_components(Z, k, center=False)
    return orthonormalize(U)


def image_pca_subspace(V: np.ndarray, k: int) -> np.ndarray:
    return orthonormalize(top_components(normalize(V), k, center=True)[0])


def text_pca_subspace(T: np.ndarray, k: int) -> np.ndarray:
    return orthonormalize(top_components(normalize(T), k, center=True)[0])


def random_subspace(d: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return orthonormalize(rng.normal(size=(d, int(k))))


def intersection_subspace(V: np.ndarray, T: np.ndarray, k: int, r_image: int = 32,
                          r_text: int = 32, min_cosine: float = 0.30) -> np.ndarray:
    """C2: directions of the image principal subspace that are also supported by
    the text principal subspace (principal-angle overlap), ranked by alignment."""
    Uv = image_pca_subspace(V, r_image)
    Ut = text_pca_subspace(T, r_text)
    cross = Uv.T @ Ut                     # (rv, rt)
    A, S, Bt = np.linalg.svd(cross, full_matrices=False)
    dirs, cosines = [], []
    for j in range(min(len(S), int(k))):
        if S[j] < float(min_cosine):
            continue
        dirs.append(Uv @ A[:, j])
        cosines.append(float(S[j]))
    if not dirs:
        return np.zeros((V.shape[1], 0))
    U = orthonormalize(np.stack(dirs, axis=1))
    return U[:, :min(U.shape[1], int(k))]


def mean_direction_subspace(V: np.ndarray, T: np.ndarray, k: int = 3) -> np.ndarray:
    """C3: normalised modality means plus residual mean directions."""
    V, T = normalize(V), normalize(T)
    mu_v, mu_t = V.mean(0), T.mean(0)
    dirs = []
    d0 = mu_v + mu_t
    if np.linalg.norm(d0) > 1e-12:
        dirs.append(d0 / np.linalg.norm(d0))
    # residual means after removing the first direction
    rv = mu_v - (mu_v @ dirs[0]) * dirs[0]
    rt = mu_t - (mu_t @ dirs[0]) * dirs[0]
    if np.linalg.norm(rv + rt) > 1e-12:
        dirs.append((rv + rt) / np.linalg.norm(rv + rt))
    # third: the mean difference direction (image minus text), also a "shared axis"
    d2 = mu_v - mu_t
    if np.linalg.norm(d2) > 1e-12:
        dirs.append(d2 / np.linalg.norm(d2))
    U = orthonormalize(np.stack(dirs, axis=1)) if dirs else np.zeros((V.shape[1], 0))
    return U[:, :min(U.shape[1], int(k))]


def orthonormalize(U: np.ndarray) -> np.ndarray:
    if U is None or U.size == 0:
        return np.zeros((0, 0))
    Q, R = np.linalg.qr(U)
    sign = np.sign(np.diag(R))
    sign[sign == 0] = 1.0
    return Q * sign


def build_common_subspace(V: np.ndarray, T: np.ndarray, method: str, k: int,
                          cfg: Dict = None, seed: int = 0) -> np.ndarray:
    cfg = cfg or {}
    method = method.upper()
    if method in ("C1", "MIXED"):
        return mixed_pca_subspace(V, T, k,
                                  image_weight=float(cfg.get("image_weight", 1.0)),
                                  text_weight=float(cfg.get("text_weight", 1.0)))
    if method in ("C2", "INTERSECTION"):
        return intersection_subspace(V, T, k,
                                     r_image=int(cfg.get("r_image", 32)),
                                     r_text=int(cfg.get("r_text", 32)),
                                     min_cosine=float(cfg.get("min_cosine", 0.30)))
    if method in ("C3", "MEAN"):
        return mean_direction_subspace(V, T, k)
    if method == "RANDOM":
        return random_subspace(V.shape[1], k, seed)
    if method == "IMAGE_PCA":
        return image_pca_subspace(V, k)
    if method == "TEXT_PCA":
        return text_pca_subspace(T, k)
    raise ValueError(method)


# ---------------------------------------------------------------------------
# projection operators
# ---------------------------------------------------------------------------
def project(z: np.ndarray, Uc: np.ndarray) -> np.ndarray:
    """P_c z."""
    return (np.asarray(z) @ Uc) @ Uc.T


def residual(z: np.ndarray, Uc: np.ndarray) -> np.ndarray:
    """(I - P_c) z."""
    return np.asarray(z) - project(z, Uc)


def soft_suppress(z: np.ndarray, Uc: np.ndarray, alpha: float,
                  normalize_out: bool = True) -> np.ndarray:
    """(I - alpha P_c) z, optionally L2-normalised."""
    z = np.asarray(z, dtype=np.float64)
    out = z - float(alpha) * project(z, Uc)
    if normalize_out:
        out = out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)
    return out


def fusion(z: np.ndarray, Uc: np.ndarray, gamma: float, beta: float,
           normalize_out: bool = True) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    out = float(gamma) * project(z, Uc) + float(beta) * residual(z, Uc)
    if normalize_out:
        out = out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)
    return out


def orthogonality_check(z: np.ndarray, Uc: np.ndarray) -> Dict[str, float]:
    c = project(z, Uc)
    u = residual(z, Uc)
    dot = np.sum(c * u, axis=1)
    return {"max_abs_c_dot_u": float(np.max(np.abs(dot))),
            "max_reconstruction_error": float(np.max(np.abs(c + u - np.asarray(z)))),
            "max_orthonormality_error": float(np.max(np.abs(Uc.T @ Uc - np.eye(Uc.shape[1]))))}
