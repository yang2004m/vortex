"""Uniform scoring interface for every method (frozen, adapter, prototype)."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch


class Scorer:
    """Turn any trained/frozen bundle into candidate/region/text scores."""

    def __init__(self, data, bundle: Dict, tau: float = 0.07, batch: int = 8192):
        self.data = data
        self.bundle = bundle
        self.tau = float(tau)
        self.batch = int(batch)
        self.kind = bundle.get("kind", "frozen")
        self.device = bundle.get("device") or torch.device("cpu")
        self.model = bundle.get("model")
        if self.model is not None:
            self.model.eval()
        self._texts = self._adapted_texts()
        self.pos = data.pos_cols
        self.neg = data.neg_cols

    # ------------------------------------------------------------------
    def _adapted_texts(self) -> np.ndarray:
        t = torch.tensor(self.data.text_t, dtype=torch.float32, device=self.device)
        if self.model is not None and self.kind in ("slva", "csdm"):
            with torch.no_grad():
                if hasattr(self.model, "project_text"):
                    t = self.model.project_text(t)
        return t.detach().cpu().numpy()

    def adapted_texts(self) -> np.ndarray:
        return self._texts

    def _project_image(self, emb: np.ndarray) -> np.ndarray:
        if self.model is None or self.kind == "frozen":
            return np.asarray(emb, np.float32)
        out = []
        with torch.no_grad():
            for i in range(0, len(emb), self.batch):
                z = torch.tensor(np.asarray(emb[i:i + self.batch], np.float32), device=self.device)
                if self.kind == "prototype":
                    h = self.model.image(z)
                else:
                    h = self.model.project_image(z)
                out.append(h.detach().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 2048), np.float32)

    def project_embeddings(self, emb: np.ndarray) -> np.ndarray:
        """Public: adapted image embeddings (frozen input for A0)."""
        return self._project_image(emb)

    # ------------------------------------------------------------------
    def score_embeddings(self, emb: np.ndarray) -> np.ndarray:
        """logsumexp(pos/tau) - logsumexp(neg/tau), the class score."""
        if len(emb) == 0:
            return np.zeros(0, np.float32)
        h = self._project_image(emb)
        if self.kind == "prototype":
            with torch.no_grad():
                hh = torch.tensor(h, device=self.device)
                p = torch.nn.functional.normalize(self.model.pos, dim=0)
                n = torch.nn.functional.normalize(self.model.neg, dim=0)
                s = (hh @ p - hh @ n).detach().cpu().numpy()
            return s
        t = self._texts
        tp = t[self.pos] / self.tau
        tn = t[self.neg] / self.tau
        s = h @ tp.T
        n = h @ tn.T
        from scipy.special import logsumexp

        return (logsumexp(s, axis=1) - logsumexp(n, axis=1)).astype(np.float32)

    def score_texts(self, emb: np.ndarray) -> np.ndarray:
        """(N, 112) per-text cosine similarity (used by the text-conditioned tests)."""
        if len(emb) == 0:
            return np.zeros((0, self._texts.shape[0]), np.float32)
        h = self._project_image(emb)
        return (h @ self._texts.T).astype(np.float32)


def build_bundle(kind: str, model=None, device=None) -> Dict:
    return {"kind": kind, "model": model, "device": device or torch.device("cpu")}


