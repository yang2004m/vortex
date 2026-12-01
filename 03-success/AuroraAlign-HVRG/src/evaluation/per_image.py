"""Per-image metrics derived from the saved candidate predictions.

The saved prediction files contain *every* candidate of every test image with
its score and a `top_k_after_nms` flag.  Per-image metrics are recomputed from
those files so that every paired statistic in Phase 6 uses exactly the same
boxes and scores as the headline numbers.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from evaluation.metrics import iou
from hvrg_utils.common import P


def gt_boxes() -> Dict[str, List[List[float]]]:
    import json

    p = P()
    man = pd.read_csv(p["out_manifests"] / "region_manifest.csv")
    out = {}
    for _, r in man[man["label"] == 1].iterrows():
        out[r["image_id"]] = [json.loads(r["box_xyxy"])]
    return out


def per_image_from_predictions(df: pd.DataFrame, gt: Dict[str, List[List[float]]]) -> pd.DataFrame:
    rows = []
    for iid, g in df.groupby("image_id"):
        top = g[g["top_k_after_nms"] == 1]
        if len(top) == 0:
            top = g.nlargest(5, "score")
        boxes = top[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        gts = gt.get(iid, [])
        best = max((iou(b, gg) for b in boxes for gg in gts), default=0.0)
        rows.append({"image_id": iid, "is_positive": int(iid in gt),
                     "image_score": float(g["image_score"].iloc[0]),
                     "best_iou": float(best),
                     "hit@0.3": int(best >= 0.3), "hit@0.5": int(best >= 0.5),
                     "hit@0.75": int(best >= 0.75),
                     "n_candidates": int(len(g)),
                     "n_topk": int(len(top))})
    return pd.DataFrame(rows)


def load_per_image(method: str, tag_dir: Path, gt: Optional[Dict] = None) -> pd.DataFrame:
    """One row per (fold, seed, image) for a method's saved predictions."""
    gt = gt or gt_boxes()
    frames = []
    d = Path(tag_dir) / method
    for f in sorted(d.glob("fold*_seed*.csv")):
        parts = f.stem.replace("fold", "").split("_seed")
        fold, seed = int(parts[0]), int(parts[1])
        df = pd.read_csv(f)
        pi = per_image_from_predictions(df, gt)
        pi["method"] = method
        pi["fold"] = fold
        pi["seed"] = seed
        frames.append(pi)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


