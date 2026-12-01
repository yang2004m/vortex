"""Localisation metrics.

The audited implementation from GeoAurora-VL v1 is loaded **by file path under a
unique module name**, because AuroraAlign also has a package called
`evaluation` and a plain `import evaluation.localization_metrics` would resolve
to the wrong package (a real name collision that this shim avoids).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

_V1_FILE = Path("/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/GeoAurora-VL/src/evaluation/localization_metrics.py")


def _load_v1():
    name = "auroralign_v1_localization_metrics"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _V1_FILE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


_lm = _load_v1()
ImagePrediction = _lm.ImagePrediction
iou = _lm.iou
recall_at_k = _lm.recall_at_k
best_iou_at_k = _lm.best_iou_at_k
pointing_at_k = _lm.pointing_at_k
instance_ap = _lm.instance_ap


def localisation_metrics(preds: Dict[str, ImagePrediction], gt: Dict[str, List],
                         iou_thresholds: Sequence[float] = (0.3, 0.5, 0.75),
                         ks: Sequence[int] = (1, 5)) -> Dict[str, float]:
    """Recall@K / Pointing / best IoU, with the annotation-completeness rule enforced."""
    gt = {i: v for i, v in gt.items() if i in preds}
    out: Dict[str, float] = {"n_pos_images": len(gt)}
    if not gt:
        return out
    for k in ks:
        for t in iou_thresholds:
            hits = recall_at_k(preds, gt, k, t)
            out[f"recall@{k}_iou{t}"] = round(float(np.mean(list(hits.values()))), 4)
        out[f"pointing@{k}"] = round(float(np.mean(list(pointing_at_k(preds, gt, k).values()))), 4)
    bi = best_iou_at_k(preds, gt, max(ks))
    out[f"mean_best_iou@{max(ks)}"] = round(float(np.mean(list(bi.values()))), 4)
    out[f"median_best_iou@{max(ks)}"] = round(float(np.median(list(bi.values()))), 4)
    return out


def ap50(preds, gt, **kwargs) -> Dict:
    """Instance AP is refused while `annotation_complete` is unknown."""
    return instance_ap(preds, gt, 0.5, annotation_complete=False)
