"""Knowledge base grouping / criteria extraction from the 112 original texts."""
from __future__ import annotations

from typing import Dict, List

import pandas as pd
import yaml

DIMENSIONS = {
    "local_return": ["hook_fold", "hook", "fold"],
    "hook_curl": ["curl", "spiral"],
    "compact_curl": ["curl"],
    "visible_winding": ["spiral"],
    "arc_continuity": ["smooth_arc", "spiral", "curl"],
    "crossing_vs_winding": ["crossing"],
    "curvature_concentration": ["curl", "hook_fold"],
    "diffuse_vs_structured": ["diffuse", "smooth_arc"],
}


def build_criteria(tman: pd.DataFrame) -> Dict:
    out = {"dimensions": {}, "notes": "IDs refer to the original 112 texts; no text rewritten."}
    for name, morphs in DIMENSIONS.items():
        sub = tman[tman.morphology_type.astype(str).isin(morphs)]
        ids = sub.text_id.astype(str).tolist()
        out["dimensions"][name] = {
            "morphology_types": morphs,
            "text_ids": ids,
            "n_texts": len(ids),
            "polarities": sorted(set(sub.polarity.astype(str))),
        }
    return out


def select_criteria(criteria: Dict, image_id: str, n: int = 3,
                    mode: str = "positive") -> List[str]:
    """Deterministic per-image selection (no test labels used)."""
    import hashlib
    dims = ["local_return", "hook_curl", "visible_winding", "arc_continuity"]
    h = int(hashlib.sha256(image_id.encode()).hexdigest(), 16)
    ids = []
    for k in range(n):
        d = dims[(h + k) % len(dims)]
        pool = criteria["dimensions"][d]["text_ids"]
        if pool:
            ids.append(pool[(h + k) % len(pool)])
    return list(dict.fromkeys(ids))[:n]


def select_wrong(criteria: Dict, image_id: str, n: int = 3) -> List[str]:
    import hashlib
    pool = criteria["dimensions"]["diffuse_vs_structured"]["text_ids"] + \
        criteria["dimensions"]["crossing_vs_winding"]["text_ids"]
    h = int(hashlib.sha256((image_id + "wrong").encode()).hexdigest(), 16)
    return [pool[(h + k) % len(pool)] for k in range(n)]
