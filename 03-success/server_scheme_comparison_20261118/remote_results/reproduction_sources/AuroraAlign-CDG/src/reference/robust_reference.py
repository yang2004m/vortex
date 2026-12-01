"""R3 robust reference: trimmed mean over a wider candidate ring.

Thin wrapper around :mod:`reference.local_reference` so that the four reference
families have their own modules as required by the task.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from reference.local_reference import robust_reference as _robust


def robust_reference(emb: np.ndarray, boxes: np.ndarray, cfg: Dict) -> Dict[str, np.ndarray]:
    return _robust(emb, boxes, cfg)
