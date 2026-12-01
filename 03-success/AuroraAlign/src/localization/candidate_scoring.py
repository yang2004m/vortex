"""Scoring of candidate windows with any (adapted) encoder configuration."""
from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
import torch

from .patch_generator import CandidateTable


def make_scorer(model=None, pos_codes: Optional[np.ndarray] = None,
                neg_codes: Optional[np.ndarray] = None, batch: int = 8192) -> Callable[[np.ndarray], np.ndarray]:
    """Return score(embeddings) = s+ - s- for a trained model or frozen codes."""
    if model is None:
        tp = torch.tensor(pos_codes, dtype=torch.float32)
        tn = torch.tensor(neg_codes, dtype=torch.float32)
        tp = tp / tp.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        tn = tn / tn.norm(dim=-1, keepdim=True).clamp_min(1e-9)

        def score(emb: np.ndarray) -> np.ndarray:
            e = torch.tensor(emb, dtype=torch.float32)
            e = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            return (torch.logsumexp(e @ tp.t(), dim=1) - torch.logsumexp(e @ tn.t(), dim=1)).numpy()

        return score

    model.eval()

    @torch.no_grad()
    def score_model(emb: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(emb), batch):
            z = torch.tensor(emb[i:i + batch], dtype=torch.float32)
            r = model(z)
            out.append(r["score"].numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    return score_model


def score_candidates(table: CandidateTable, score: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    return score(table.emb)


def image_scores(table: CandidateTable, cand_scores: np.ndarray, agg: str = "topk",
                 k: int = 3) -> Dict[str, float]:
    """Aggregate candidate scores into one image-level score (for rejection)."""
    out = {}
    for image_id, rows in table._by_image.items():
        s = np.sort(cand_scores[rows])[::-1]
        if s.size == 0:
            out[image_id] = np.nan
        elif agg == "max":
            out[image_id] = float(s[0])
        elif agg == "mean":
            out[image_id] = float(s.mean())
        else:  # topk mean
            out[image_id] = float(s[: min(k, s.size)].mean())
    return out
