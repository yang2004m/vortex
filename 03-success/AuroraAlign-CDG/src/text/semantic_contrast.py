"""Text-contrast construction and scoring helpers."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from cdg_utils.common import l2


def difference_vectors(pairs, text_t: Dict[str, np.ndarray],
                       variant: str = "raw") -> np.ndarray:
    """Δt = t+ - t-; ``norm`` normalises each difference vector."""
    out = []
    for _, r in pairs.iterrows():
        d = np.asarray(text_t[r["target_id"]], float) - np.asarray(text_t[r["distractor_id"]], float)
        if variant == "norm":
            d = l2(d[None, :])[0]
        out.append(d)
    return np.stack(out)


def mean_difference(pairs, text_t: Dict[str, np.ndarray], variant: str = "raw") -> np.ndarray:
    D = difference_vectors(pairs, text_t, variant="raw")
    m = D.mean(axis=0)
    if variant == "norm":
        m = l2(m[None, :])[0]
    return m


def score_text_diff(dv: np.ndarray, diffs: np.ndarray, variant: str = "raw") -> np.ndarray:
    """Mean over contrast pairs of the differential score.

    raw  : dot(Δv, Δt) for every pair, averaged (linear in Δv)
    norm : cos(Δv, Δt) for every pair, averaged (non-linear in Δv)
    """
    if variant == "raw":
        return (dv @ diffs.T).mean(axis=1)
    U = l2(np.asarray(dv, dtype=np.float64))
    D = l2(np.asarray(diffs, dtype=np.float64))
    return (U @ D.T).mean(axis=1)


def prototype_direction(region_z: np.ndarray, y: np.ndarray,
                        mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Non-language linear query direction (mean positive − mean negative)."""
    z = np.asarray(region_z, dtype=np.float64)
    yy = np.asarray(y)
    if mask is not None:
        z, yy = z[mask], yy[mask]
    pos = z[yy == 1].mean(axis=0)
    neg = z[yy == 0].mean(axis=0)
    return l2((pos - neg)[None, :])[0]


def class_centroid_difference(region_z: np.ndarray, y: np.ndarray,
                              mask: Optional[np.ndarray] = None) -> np.ndarray:
    return prototype_direction(region_z, y, mask)
