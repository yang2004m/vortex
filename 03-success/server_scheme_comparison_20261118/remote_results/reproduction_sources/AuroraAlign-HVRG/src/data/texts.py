"""Text side of the database: the 112 knowledge-base texts and their polarity."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from hvrg_utils.common import P


def load_text_manifest() -> pd.DataFrame:
    p = P()
    f = p["out_manifests"] / "text_manifest.csv"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing - run experiments/phase0_audit.py")
    return pd.read_csv(f)


def polarity_sets(tman: pd.DataFrame) -> Dict[str, List[str]]:
    """Fixed, image-independent text partitions used by the pairing mechanisms."""
    out = {}
    for pol in ("positive", "negative", "guidance", "context", "ambiguous"):
        out[pol] = sorted(tman.loc[tman["polarity"] == pol, "text_id"].astype(str).tolist())
    return out


def family_groups(tman: pd.DataFrame, polarity: str = "positive") -> Dict[str, List[str]]:
    sub = tman[tman["polarity"] == polarity]
    out: Dict[str, List[str]] = {}
    for fam, g in sub.groupby("morphology_type"):
        out[str(fam)] = sorted(g["text_id"].astype(str).tolist())
    return out


def text_observability_table(tman: pd.DataFrame) -> pd.DataFrame:
    cols = ["text_id", "text_bank", "polarity", "text_role", "morphology_type",
            "morphology_subtype", "n_words", "requires_full_spiral",
            "requires_winding_center", "requires_context", "requires_arc_continuity",
            "requires_crossing", "temporal_claim", "physical_interpretation",
            "static_observable", "visual_requirements"]
    return tman[[c for c in cols if c in tman.columns]].copy()


