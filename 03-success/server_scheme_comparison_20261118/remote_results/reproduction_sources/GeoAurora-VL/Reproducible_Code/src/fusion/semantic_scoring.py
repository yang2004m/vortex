"""Semantic scoring on a fixed candidate set (frozen Qwen3-VL-Embedding)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

# score columns already stored by the previous study's patch x text matrices
SEMANTIC_COLUMNS = {
    # (text bank, method) -> column in patch_scores_*.csv
    ("T0", "positive"): "pos_max_T0",
    ("T0", "contrastive"): "D_max_T0",
    ("T1_balanced", "positive"): "pos_max_T1_balanced",
    ("T1_balanced", "contrastive"): "D_max_T1_balanced",
    ("T1_balanced", "prototype"): "D_proto_T1_balanced",
    ("T2", "positive"): "pos_max_T2",
    ("T3_balanced", "contrastive"): "D_max_T3_balanced",
    ("T3_balanced", "prototype"): "D_proto_T3_balanced",
}

DEFAULT_SEMANTIC = ("T1_balanced", "prototype")   # best pointing / Recall@1 in Phase 0
SECOND_SEMANTIC = ("T0", "positive")              # best Recall@5 in Phase 0


def load_semantic(base_results: Path, scale: str, bank: str, method: str) -> pd.DataFrame:
    col = SEMANTIC_COLUMNS[(bank, method)]
    df = pd.read_csv(base_results / "E3_patch_localization" / f"patch_scores_{scale}.csv",
                     usecols=["image_id", "patch_id", "xmin", "ymin", "xmax", "ymax",
                              "patch_size", "fov_frac", col])
    df = df.rename(columns={col: "sem_score"})
    df["semantic_bank"] = f"{bank}|{method}"
    return df


def within_image_normalise(df: pd.DataFrame, cols, group="image_id") -> pd.DataFrame:
    """Robust within-image standardisation: (x - median) / IQR, per image.

    Monotone within an image, so it does not change the ranking of a branch on its
    own; it only makes the two branches addable (the task book forbids adding an
    uncalibrated cosine similarity to a classifier probability).
    """
    out = df.copy()
    for c in cols:
        g = df.groupby(group)[c]
        med = g.transform("median")
        q75 = g.transform(lambda s: s.quantile(0.75))
        q25 = g.transform(lambda s: s.quantile(0.25))
        iqr = (q75 - q25).clip(lower=1e-6)
        out[f"{c}_z"] = (df[c] - med) / iqr
    return out
