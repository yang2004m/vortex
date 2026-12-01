"""Reference diagnostics: pollution, stability, gate features and ranking change.

Pollution is measured **only on training folds**, where the manual box is
available for analysis.  At test time the gate uses image-visible features
(distance, dispersion, contrast, area, candidate-reference similarity) and the
rule learnt on training folds; ground-truth boxes are never read.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sstats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evaluation.metrics import iou


def reference_pollution(idxs: Sequence[np.ndarray], boxes: np.ndarray,
                        gt_box: Sequence[float]) -> Dict[str, np.ndarray]:
    """For every candidate, IoU between each selected reference box and the GT."""
    b = np.asarray(boxes, dtype=float)
    out_max = np.zeros(len(b))
    out_mean = np.zeros(len(b))
    out_frac = np.zeros(len(b))
    for i, idx in enumerate(idxs):
        if len(idx) == 0:
            continue
        vals = np.array([iou(b[j], gt_box) for j in idx])
        out_max[i] = float(vals.max())
        out_mean[i] = float(vals.mean())
        out_frac[i] = float((vals > 0.01).mean())
    return {"ref_gt_iou_max": out_max, "ref_gt_iou_mean": out_mean,
            "ref_gt_overlap_frac": out_frac}


def reference_features(emb: np.ndarray, refs: np.ndarray, counts: np.ndarray,
                       dispersion: np.ndarray, boxes: np.ndarray,
                       contrast: Optional[np.ndarray] = None) -> pd.DataFrame:
    b = np.asarray(boxes, dtype=float)
    w = b[:, 2] - b[:, 0]
    h = b[:, 3] - b[:, 1]
    size = np.maximum(np.maximum(w, h), 1.0)
    ref_sim = np.sum(np.asarray(emb) * np.asarray(refs), axis=1)
    area_frac = (w * h) / (440.0 * 440.0)
    c = np.asarray(contrast, dtype=float) if contrast is not None else np.full(len(b), np.nan)
    return pd.DataFrame({
        "n_refs": counts, "dispersion": dispersion, "ref_similarity": ref_sim,
        "box_area_frac": area_frac, "box_size": size,
        "contrast": c, "fallback": (counts == 0).astype(int),
    })


def fit_reliability_gate(df: pd.DataFrame, labels: np.ndarray,
                        features: Sequence[str]) -> Tuple[StandardScaler, LogisticRegression]:
    X = df[list(features)].astype(float)
    X = X.fillna(X.median()).fillna(0.0)
    X = X.replace([np.inf, -np.inf], 0.0).to_numpy(float)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=500, class_weight="balanced").fit(sc.transform(X), labels)
    return sc, clf


def apply_gate(df: pd.DataFrame, sc: StandardScaler, clf: LogisticRegression,
               features: Sequence[str]) -> np.ndarray:
    X = df[list(features)].astype(float)
    X = X.fillna(X.median()).fillna(0.0)
    X = X.replace([np.inf, -np.inf], 0.0).to_numpy(float)
    return clf.predict_proba(sc.transform(X))[:, 1]


def rule_gate(df: pd.DataFrame, min_dist_frac: float, max_dispersion: float) -> np.ndarray:
    ok = (df["dispersion"] <= max_dispersion) & (df["fallback"] == 0)
    return ok.astype(float).to_numpy()


def ranking_change(base: np.ndarray, diff: np.ndarray, rows_by_image: Dict[str, np.ndarray],
                   k: int = 5) -> Dict[str, float]:
    """Spearman correlation and top-k overlap between base and diff scores."""
    rhos, jac = [], []
    for iid, rows in rows_by_image.items():
        if len(rows) < 3:
            continue
        rho = sstats.spearmanr(base[rows], diff[rows]).statistic
        if np.isfinite(rho):
            rhos.append(float(rho))
        tb = set(np.argsort(-base[rows])[:k].tolist())
        td = set(np.argsort(-diff[rows])[:k].tolist())
        jac.append(len(tb & td) / max(1, len(tb | td)))
    return {"spearman_mean": float(np.mean(rhos)) if rhos else float("nan"),
            "spearman_median": float(np.median(rhos)) if rhos else float("nan"),
            "topk_jaccard_mean": float(np.mean(jac)) if jac else float("nan"),
            "n_images": len(jac)}


def score_sensitivity(base: np.ndarray, diff: np.ndarray, rows_by_image: Dict[str, np.ndarray]
                      ) -> Dict[str, float]:
    """Within-image variance of the diff score (non-constant means real change)."""
    vars_ = []
    for _, rows in rows_by_image.items():
        if len(rows) >= 2:
            vars_.append(float(np.var(diff[rows])))
    return {"within_image_var_mean": float(np.mean(vars_)) if vars_ else 0.0,
            "within_image_var_median": float(np.median(vars_)) if vars_ else 0.0,
            "is_constant_within_image": bool(np.mean(vars_) < 1e-12) if vars_ else True}


def gt_rank(scores: np.ndarray, rows: np.ndarray, boxes: np.ndarray,
            gt_box: Sequence[float]) -> int:
    ious = np.array([iou(b, gt_box) for b in boxes[rows]])
    order = np.argsort(-scores[rows])
    best = int(np.argmax(ious))
    return int(np.where(order == best)[0][0]) + 1
