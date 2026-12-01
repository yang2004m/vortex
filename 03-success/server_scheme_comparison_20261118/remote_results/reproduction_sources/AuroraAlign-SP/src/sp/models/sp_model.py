"""SP model: dual adapter (or subset) + optional learnable class prototypes.

Reuses AuroraAlign's adapters unchanged; adds
    * a prototype bank (K codes per class, trained jointly) for the B6 / E9 control;
    * aggregation modes for the text side: `logsumexp` over K descriptions or
      `mean` prototype (single averaged vector), so B1 (mean) and B5 (logsumexp)
      are genuinely different scoring strategies rather than duplicates.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

import sys
from pathlib import Path

sys.path.insert(0, str(Path("/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraAlign/src")))
from models.dual_adapter import DualAdapter  # noqa: E402
from models.image_adapter import l2n  # noqa: E402


class ProtoBank(nn.Module):
    """K learnable unit codes per class (no natural language)."""

    def __init__(self, dim: int = 2048, k: int = 12, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.codes = nn.Parameter(torch.randn(2, k, dim, generator=g) * 0.02)

    def forward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return l2n(self.codes[0]), l2n(self.codes[1])

    def n_params(self) -> int:
        return int(self.codes.numel())


class SPModel(nn.Module):
    def __init__(self, adapter: str = "dual", hidden: int = 256, dropout: float = 0.1,
                 seed: int = 0):
        super().__init__()
        self.adapter = adapter
        self.net = DualAdapter(dim=2048, hidden=hidden, dropout=dropout,
                               image_side=adapter in ("dual", "image"),
                               text_side=adapter in ("dual", "text"))
        self.has_image = adapter in ("dual", "image")
        self.has_text = adapter in ("dual", "text")

    def forward(self, z, tp, tn):
        return self.net(z, tp, tn)

    def project_image(self, z):
        return self.net.project_image(z)

    def project_text(self, t):
        return self.net.project_text(t)

    def n_params(self) -> Dict[str, int]:
        out = {"image_adapter": self.net.image.n_params() if self.net.image is not None else 0,
               "text_adapter": self.net.text.n_params() if self.net.text is not None else 0,
               "temperature": 1 if self.net.logit_scale is not None else 0}
        out["total"] = sum(out.values())
        return out


def codes_for(name: str, texts: Dict[str, Tuple]) -> Tuple[torch.Tensor, torch.Tensor, Optional[nn.Module]]:
    """Return (pos, neg, proto_bank) for a code specification.

    name: "T0" | "mean:T0" | "learnable"
    """
    if name == "learnable":
        bank = ProtoBank(2048, k=12, seed=0)
        p, n = bank()
        return p, n, bank
    if name.startswith("mean:"):
        bank_name = name.split(":", 1)[1]
        p, n = texts[bank_name]
        mp = l2n(torch.tensor(p).mean(dim=0, keepdim=True))
        mn = l2n(torch.tensor(n).mean(dim=0, keepdim=True))
        return mp, mn, None
    p, n = texts[name]
    return torch.tensor(p), torch.tensor(n), None
