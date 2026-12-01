"""Candidate-conditioned local references (R2) and robust references (R3).

The reference for candidate *i* is built **only** from the geometry of the
candidate table of the same image: the boxes and their frozen embeddings.
No ground-truth box and no test-fold weak label is ever read.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from cdg_utils.common import l2


def centres_sizes(boxes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    b = np.asarray(boxes, dtype=np.float64)
    cx = (b[:, 0] + b[:, 2]) / 2
    cy = (b[:, 1] + b[:, 3]) / 2
    w = b[:, 2] - b[:, 0]
    h = b[:, 3] - b[:, 1]
    return np.stack([cx, cy], axis=1), np.maximum(np.maximum(w, h), 1.0)


def iou_matrix(boxes: np.ndarray) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64)
    x0 = np.maximum(b[:, None, 0], b[None, :, 0])
    y0 = np.maximum(b[:, None, 1], b[None, :, 1])
    x1 = np.minimum(b[:, None, 2], b[None, :, 2])
    y1 = np.minimum(b[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    a = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = a[:, None] + a[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def ring_indices(boxes: np.ndarray, k: int, radius_min: float, radius_max: float,
                 max_iou: float, min_centre_dist_frac: float,
                 rng: Optional[np.random.Generator] = None,
                 random_pick: bool = False) -> List[np.ndarray]:
    """For every candidate, neighbouring candidate indices forming a context ring.

    A neighbour must be
      * at centre distance in [radius_min, radius_max] × max(box_w, box_h) of i,
      * at centre distance >= min_centre_dist_frac × size_i,
      * have IoU < max_iou with the candidate (so it is *context*, not the target),
      * not be the candidate itself.
    ``random_pick`` replaces the nearest-k rule by a random draw of the same
    size from the eligible ring (negative control).
    """
    b = np.asarray(boxes, dtype=np.float64)
    n = len(b)
    out: List[np.ndarray] = []
    if n == 0:
        return out
    centres, sizes = centres_sizes(b)
    ious = iou_matrix(b)
    for i in range(n):
        d = np.hypot(centres[:, 0] - centres[i, 0], centres[:, 1] - centres[i, 1])
        s = sizes[i]
        ok = ((d >= radius_min * s) & (d <= radius_max * s)
              & (d >= min_centre_dist_frac * s) & (ious[i] < max_iou))
        ok[i] = False
        idx = np.where(ok)[0]
        if len(idx) == 0:
            # fall back to the nearest non-overlapping box at any distance
            ok2 = (ious[i] < max_iou) & (d > 1e-6)
            ok2[i] = False
            idx = np.where(ok2)[0]
            if len(idx) == 0:
                out.append(np.array([], dtype=int))
                continue
            idx = idx[np.argsort(d[idx])]
            out.append(idx[: max(1, k)])
            continue
        if random_pick and rng is not None:
            take = rng.choice(idx, size=min(k, len(idx)), replace=False)
            out.append(np.asarray(take, dtype=int))
        else:
            idx = idx[np.argsort(d[idx])]
            out.append(idx[: min(k, len(idx))].astype(int))
    return out


def _trimmed_or_median(vectors: np.ndarray, mode: str, trim_frac: float) -> np.ndarray:
    if len(vectors) == 0:
        return np.zeros(vectors.shape[1], dtype=np.float64)
    if mode == "median":
        return np.median(vectors, axis=0)
    if mode == "trimmed" and len(vectors) >= 3:
        med = np.median(vectors, axis=0)
        sims = l2(vectors) @ l2(med[None, :])[0]
        order = np.argsort(sims)
        drop = int(np.floor(trim_frac * len(vectors)))
        keep = order[drop: len(vectors) - drop] if drop > 0 else order
        if len(keep) == 0:
            keep = order
        return vectors[keep].mean(axis=0)
    return vectors.mean(axis=0)


def aggregate(emb: np.ndarray, idxs: List[np.ndarray], mode: str = "mean",
              trim_frac: float = 0.2, fallback: Optional[np.ndarray] = None
              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate each candidate's reference vectors.

    Returns (refs, counts, dispersion), dispersion = 1 - mean pairwise cosine
    among the selected references (0 when fewer than two references).
    """
    E = np.asarray(emb, dtype=np.float64)
    n, d = E.shape
    refs = np.zeros((n, d), dtype=np.float64)
    counts = np.zeros(n, dtype=int)
    dispersion = np.zeros(n, dtype=np.float64)
    for i, idx in enumerate(idxs):
        counts[i] = len(idx)
        if len(idx) == 0:
            refs[i] = fallback if fallback is not None else np.zeros(d)
            continue
        V = E[idx]
        refs[i] = _trimmed_or_median(V, mode, trim_frac)
        if len(V) >= 2:
            U = l2(V)
            G = U @ U.T
            k = len(V)
            off = (G.sum() - np.trace(G)) / max(1, k * (k - 1))
            dispersion[i] = float(np.clip(1.0 - off, 0.0, 2.0))
    refs = l2(refs)
    return refs, counts, dispersion


def local_reference(emb: np.ndarray, boxes: np.ndarray, cfg: Dict
                    ) -> Dict[str, np.ndarray]:
    loc = cfg["reference"]["local"]
    idxs = ring_indices(boxes, int(loc["k"]), float(loc["radius_min"]),
                        float(loc["radius_max"]), float(loc["max_iou"]),
                        float(loc["min_centre_dist_frac"]))
    fallback = l2(np.asarray(emb, dtype=np.float64).mean(axis=0, keepdims=True))[0]
    refs, counts, disp = aggregate(emb, idxs, mode="mean", fallback=fallback)
    return {"refs": refs, "counts": counts, "dispersion": disp,
            "idxs": idxs, "fallback": counts == 0}


def robust_reference(emb: np.ndarray, boxes: np.ndarray, cfg: Dict
                     ) -> Dict[str, np.ndarray]:
    rob = cfg["reference"]["robust"]
    idxs = ring_indices(boxes, int(rob["k"]), float(rob["radius_min"]),
                        float(rob["radius_max"]), float(rob["max_iou"]),
                        float(rob["min_centre_dist_frac"]))
    fallback = l2(np.asarray(emb, dtype=np.float64).mean(axis=0, keepdims=True))[0]
    refs, counts, disp = aggregate(emb, idxs, mode="trimmed",
                                   trim_frac=float(rob["trim_frac"]), fallback=fallback)
    return {"refs": refs, "counts": counts, "dispersion": disp,
            "idxs": idxs, "fallback": counts == 0}


def random_reference(emb: np.ndarray, boxes: np.ndarray, cfg: Dict,
                     seed: int = 0) -> Dict[str, np.ndarray]:
    loc = cfg["reference"]["local"]
    rng = np.random.default_rng(seed)
    idxs = ring_indices(boxes, max(1, int(loc["k"]) // 2),
                        float(loc["radius_min"]), float(loc["radius_max"]),
                        float(loc["max_iou"]), float(loc["min_centre_dist_frac"]),
                        rng=rng, random_pick=True)
    fallback = l2(np.asarray(emb, dtype=np.float64).mean(axis=0, keepdims=True))[0]
    refs, counts, disp = aggregate(emb, idxs, mode="mean", fallback=fallback)
    return {"refs": refs, "counts": counts, "dispersion": disp,
            "idxs": idxs, "fallback": counts == 0}
