"""Scorer for training-free linear projections  z' = Norm((I - alpha P_c) z).

Both modalities are transformed by the *same* matrix, then matched by cosine.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.special import logsumexp


def apply_suppression(X: np.ndarray, Uc: np.ndarray, alpha: float,
                      normalize: bool = True) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if Uc is None or Uc.size == 0 or alpha == 0:
        out = X
    else:
        U = np.asarray(Uc, dtype=np.float32)
        out = X - float(alpha) * ((X @ U) @ U.T)
    if normalize:
        out = out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    return out


class LinearProjectionScorer:
    def __init__(self, Uc: Optional[np.ndarray], alpha: float, text_t: np.ndarray,
                 pos_cols: np.ndarray, neg_cols: np.ndarray, tau: float = 0.07):
        self.Uc, self.alpha, self.tau = Uc, float(alpha), float(tau)
        self.pos, self.neg = pos_cols, neg_cols
        self._texts = self._map(text_t)

    def _map(self, X):
        return apply_suppression(X, self.Uc, self.alpha)

    def project_embeddings(self, emb):
        return self._map(emb)

    def adapted_texts(self):
        return self._texts

    def score_embeddings(self, emb):
        if len(emb) == 0:
            return np.zeros(0, np.float32)
        h = self._map(emb)
        tp = self._texts[self.pos] / self.tau
        tn = self._texts[self.neg] / self.tau
        return (logsumexp(h @ tp.T, axis=1) - logsumexp(h @ tn.T, axis=1)).astype(np.float32)

    def score_texts(self, emb):
        h = self._map(emb)
        return (h @ self._texts.T).astype(np.float32)
