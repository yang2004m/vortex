"""Full-dimensional representation diagnostics for AuroraAlign-SP (Phase 0).

Every metric is reported twice:
    *normalised*  – computed on L2-normalised vectors (what the scorer actually uses)
    *centred*     – computed after removing the mean of the analysed set

The distinction matters: a bank can have anti-parallel class centroids while its
individual members still occupy a wide cone, and vice versa.  Claiming "collapse"
from the centroid cosine alone would be wrong, so the audit reports:
    intra-class cosine distribution (mean / min / max / quantiles)
    pairwise Euclidean distances
    covariance spectrum (eigenvalues, effective rank, participation ratio)
    intra-class scatter, between-class scatter, Fisher ratio
    angular distance to the class centroid
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
def _pairwise(M: np.ndarray) -> np.ndarray:
    M = M.astype(np.float64)
    sq = (M ** 2).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2 * (M @ M.T)
    return np.sqrt(np.clip(d2, 0, None))


def cosine_stats(A: np.ndarray, B: Optional[np.ndarray] = None,
                 exclude_self: bool = True, quantiles=(0.05, 0.25, 0.5, 0.75, 0.95)) -> Dict[str, float]:
    S = A @ (B if B is not None else A).T
    if B is None and exclude_self:
        np.fill_diagonal(S, np.nan)
    v = S[np.isfinite(S)]
    if v.size == 0:
        # a single vector (or a 1x1 bank): fall back to the full matrix so the
        # diagonal self-similarity is used instead of an empty distribution
        S2 = A @ (B if B is not None else A).T
        v = S2[np.isfinite(S2)]
    if v.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"),
                "max": float("nan"), "q05": float("nan"), "q25": float("nan"),
                "q50": float("nan"), "q75": float("nan"), "q95": float("nan")}
    out = {"mean": float(v.mean()), "std": float(v.std()),
           "min": float(v.min()), "max": float(v.max())}
    for q in quantiles:
        out[f"q{int(q * 100):02d}"] = float(np.quantile(v, q))
    return out


def spectrum(M: np.ndarray, centre: bool = True, max_samples: int | None = None) -> Dict[str, float]:
    X = M.astype(np.float64)
    if max_samples is not None and len(X) > max_samples:
        rng = np.random.default_rng(0)
        X = X[rng.choice(len(X), size=max_samples, replace=False)]
    if centre:
        X = X - X.mean(axis=0, keepdims=True)
    # choose the cheaper side: for n >> d use the d x d covariance, otherwise the n x n Gram
    if X.shape[0] > X.shape[1]:
        C = (X.T @ X) / max(len(X) - 1, 1)
        ev = np.linalg.eigvalsh(C)
    else:
        ev = np.linalg.eigvalsh(X @ X.T)
    ev = np.sort(np.clip(ev, 0, None))[::-1]
    # numerical floor: keep only eigenvalues above 1e-9 of the largest, so that a
    # large sample count (e.g. 82k windows) cannot inflate the entropy with noise
    floor = max(ev[0] * 1e-9, 1e-12) if ev.size else 1e-12
    ev = ev[ev > floor]
    if ev.size == 0:
        ev = np.array([1.0])
    p = ev / ev.sum()
    eff_rank = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
    pr = float(ev.sum() ** 2 / (ev ** 2).sum())
    out = {"eff_rank": eff_rank, "participation_ratio": pr,
           "top1_var": float(p[0]), "top5_var": float(p[:5].sum()),
           "n": int(len(M)), "dim": int(M.shape[1])}
    for k in range(min(8, len(ev))):
        out[f"sv_{k}"] = float(np.sqrt(ev[k]))
    return out


def class_structure(pos: np.ndarray, neg: np.ndarray) -> Dict[str, float]:
    """Centroid geometry + within/between scatter + Fisher ratio (normalised space)."""
    mu_p = pos.mean(axis=0); mu_n = neg.mean(axis=0)
    cp = mu_p / max(np.linalg.norm(mu_p), 1e-9)
    cn = mu_n / max(np.linalg.norm(mu_n), 1e-9)
    within_p = float(((pos - mu_p) ** 2).sum(axis=1).mean())
    within_n = float(((neg - mu_n) ** 2).sum(axis=1).mean())
    between = float(((mu_p - mu_n) ** 2).sum())
    return {"centroid_cos": float(cp @ cn),
            "centroid_distance": float(np.linalg.norm(mu_p - mu_n)),
            "within_scatter_pos": within_p, "within_scatter_neg": within_n,
            "between_scatter": between,
            "fisher_ratio": between / max((within_p + within_n) / 2, 1e-12),
            "n_pos": int(len(pos)), "n_neg": int(len(neg))}


def angular_to_centroid(X: np.ndarray) -> Dict[str, float]:
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    mu = Xn.mean(axis=0); mu /= max(np.linalg.norm(mu), 1e-9)
    ang = np.degrees(np.arccos(np.clip(Xn @ mu, -1, 1)))
    return {"mean_deg": float(ang.mean()), "std_deg": float(ang.std()),
            "max_deg": float(ang.max())}


def distance_stats(M: np.ndarray) -> Dict[str, float]:
    D = _pairwise(M)
    iu = np.triu_indices(len(M), 1)
    v = D[iu]
    return {"mean": float(v.mean()), "std": float(v.std()),
            "min": float(v.min()), "max": float(v.max())}


# ---------------------------------------------------------------------------
def full_report(pos: np.ndarray, neg: np.ndarray, tag: str) -> Tuple[Dict, Dict]:
    """Return (summary row, spectrum row) for one representation of one bank."""
    pos = pos.astype(np.float64); neg = neg.astype(np.float64)
    row = {"representation": tag}
    for name, val in [("pos_pos", cosine_stats(pos)), ("neg_neg", cosine_stats(neg)),
                      ("pos_neg", cosine_stats(pos, neg, exclude_self=False))]:
        for k, v in val.items():
            row[f"{name}_cos_{k}"] = v
    row.update({f"class_{k}": v for k, v in class_structure(pos, neg).items()})
    row.update({f"angular_pos_{k}": v for k, v in angular_to_centroid(pos).items()})
    row.update({f"angular_neg_{k}": v for k, v in angular_to_centroid(neg).items()})
    row.update({f"dist_pos_{k}": v for k, v in distance_stats(pos).items()})
    row.update({f"dist_neg_{k}": v for k, v in distance_stats(neg).items()})
    allv = np.vstack([pos, neg])
    sp_norm = spectrum(allv, centre=False)
    sp_cent = spectrum(allv, centre=True)
    row.update({f"spec_norm_{k}": v for k, v in sp_norm.items()})
    row.update({f"spec_cent_{k}": v for k, v in sp_cent.items()})
    return row, {"representation": tag, **{f"norm_{k}": v for k, v in sp_norm.items()},
                 **{f"cent_{k}": v for k, v in sp_cent.items()}}
