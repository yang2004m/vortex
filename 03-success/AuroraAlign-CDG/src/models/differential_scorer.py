"""Differential scorers: frozen base score, text difference, double difference.

Score contracts
    base (T0)      logsumexp(v_pos/τ) - logsumexp(v_neg/τ)   [non-linear]
    diff (T1-T3)   mean_k (Δv · Δt_k)                        [linear in Δv, raw]
                   mean_k cos(Δv, Δt_k)                      [norm variant]
    double         both, with Δv = v - r
    fusion         s = s_base + λ · zscore(s_diff within image)
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.special import logsumexp

from cdg_utils.common import l2
from reference.fixed_reference import apply_reference


def logodds(dv: np.ndarray, pos_t: np.ndarray, neg_t: np.ndarray, tau: float = 0.07) -> np.ndarray:
    dv = np.asarray(dv, dtype=np.float64)
    pos = np.asarray(pos_t, dtype=np.float64)
    neg = np.asarray(neg_t, dtype=np.float64)
    return (logsumexp(dv @ pos.T / tau, axis=1)
            - logsumexp(dv @ neg.T / tau, axis=1)).astype(np.float64)


class DifferentialScorer:
    def __init__(self, pos_t: np.ndarray, neg_t: np.ndarray,
                 diffs: Optional[np.ndarray] = None, variant: str = "raw",
                 refs: Optional[np.ndarray] = None, tau: float = 0.07,
                 base_scores: Optional[np.ndarray] = None, lam: float = 0.0,
                 rows_by_image: Optional[Dict[str, np.ndarray]] = None,
                 zscore_per_image: bool = True):
        self.pos_t = np.asarray(pos_t, dtype=np.float64)
        self.neg_t = np.asarray(neg_t, dtype=np.float64)
        self.diffs = None if diffs is None else np.asarray(diffs, dtype=np.float64)
        self.variant = variant
        self.refs = None if refs is None else np.asarray(refs, dtype=np.float64)
        self.tau = float(tau)
        self.base_scores = None if base_scores is None else np.asarray(base_scores, float)
        self.lam = float(lam)
        self.rows_by_image = rows_by_image
        self.zscore_per_image = bool(zscore_per_image)

    # ---- components ---------------------------------------------------
    def visual(self, emb: np.ndarray, refs: Optional[np.ndarray] = None) -> np.ndarray:
        E = np.asarray(emb, dtype=np.float64)
        R = self.refs if refs is None else np.asarray(refs, dtype=np.float64)
        if R is None:
            d = E
        else:
            d = E - R
        if self.variant == "norm":
            d = l2(d)
        return d

    def base_score(self, emb: np.ndarray, refs: Optional[np.ndarray] = None) -> np.ndarray:
        return logodds(self.visual(emb, refs), self.pos_t, self.neg_t, self.tau)

    def diff_score(self, emb: np.ndarray, refs: Optional[np.ndarray] = None) -> np.ndarray:
        if self.diffs is None:
            raise ValueError("no text contrast vectors")
        dv = self.visual(emb, refs)
        D = self.diffs
        if self.variant == "raw":
            return (dv @ D.T).mean(axis=1)
        U = l2(dv)
        Dn = l2(D)
        return (U @ Dn.T).mean(axis=1)

    def _zscore(self, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=float)
        if not self.zscore_per_image or not self.rows_by_image:
            mu = np.nanmean(s)
            sd = np.nanstd(s)
            return (s - mu) / max(sd, 1e-9)
        out = np.zeros_like(s)
        for _, rows in self.rows_by_image.items():
            if len(rows) == 0:
                continue
            mu = np.nanmean(s[rows])
            sd = np.nanstd(s[rows])
            out[rows] = (s[rows] - mu) / max(sd, 1e-9)
        return out

    # ---- final score --------------------------------------------------
    def score(self, emb: np.ndarray, refs: Optional[np.ndarray] = None) -> np.ndarray:
        if self.diffs is None:
            s = self.base_score(emb, refs)
        else:
            s = self.diff_score(emb, refs)
        if self.base_scores is not None and self.lam != 0.0:
            s = np.asarray(self.base_scores, float) + self.lam * self._zscore(s)
        return np.asarray(s, dtype=np.float64)

    def components(self, emb: np.ndarray, refs: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        base = self.base_score(emb, refs)
        out = {"base": base}
        if self.diffs is not None:
            out["diff"] = self.diff_score(emb, refs)
            out["diff_z"] = self._zscore(out["diff"])
        return out

    # ---- compatibility with the fold evaluator -------------------------
    def score_embeddings(self, emb: np.ndarray) -> np.ndarray:
        return self.score(emb)
