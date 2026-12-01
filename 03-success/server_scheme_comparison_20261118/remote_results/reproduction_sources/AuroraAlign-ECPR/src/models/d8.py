"""D8 non-language prototype baseline loaded from the audited CDG checkpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from ecpr_utils.common import P, load_config, l2
from models.adapters import ClassPrototypeModel, l2n


class D8Scorer:
    def __init__(self, fold: int, seed: int = 0, device: str = "cuda"):
        p = P()
        path = p["d8_checkpoints"] / f"fold{fold}_seed{seed}.pt"
        self.model = ClassPrototypeModel(dim=2048, hidden=256, dropout=0.1, gamma_init=0.1)
        state = torch.load(path, map_location="cpu")
        self.model.load_state_dict(state)
        self.model.eval()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    @torch.no_grad()
    def score(self, emb: np.ndarray) -> np.ndarray:
        z = torch.tensor(np.asarray(emb, dtype=np.float32), device=self.device)
        h, pos, neg = self.model(z)
        return (h @ pos - h @ neg).cpu().numpy().astype(np.float64)
