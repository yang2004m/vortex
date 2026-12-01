"""Fold-aware localisation evaluation with a per-fold candidate cache."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from data.candidates import topk_boxes
from evaluation.metrics import (ImagePrediction, detection_metrics, localisation_metrics,
                                region_auc, select_threshold_f1)


class EvalCache:
    def __init__(self, data, cfg_eval: Dict, max_entries: int = 4):
        self.data = data
        self.cfg = cfg_eval
        self._cache: Dict = {}
        self.max_entries = int(max_entries)

    def get(self, fold: int, split: str) -> Dict:
        key = (int(fold), split)
        if key in self._cache:
            return self._cache[key]
        if len(self._cache) >= self.max_entries:
            self._cache.pop(next(iter(self._cache)))
        d = self.data
        if split == "test":
            images = set(d.folds_df[d.folds_df["outer_fold"] == fold]["image_id"])
        elif split == "inner_val":
            tr_ev, val_ev = d.inner[int(fold)]
            images = set(d.folds_df[(d.folds_df["outer_fold"] != fold)
                                    & (d.folds_df["date_group"].astype(str).isin(val_ev))]["image_id"])
        else:
            raise ValueError(split)
        sub = d.candidates.subset(images)
        rows_by_image = {i: sub.rows(i) for i in images}
        gt = {i: d.gt[i] for i in images if i in d.gt}
        neg = [i for i in images if i not in d.gt]
        boxes = sub.idx[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        out = {"images": sorted(images), "emb": sub.emb, "boxes": boxes,
               "rows": rows_by_image, "gt": gt, "neg_images": neg}
        self._cache[key] = out
        return out


def evaluate_fold(data, scorer, fold: int, split: str, cache: EvalCache,
                  threshold: Optional[float] = None,
                  with_detection: bool = True) -> Dict:
    cfg = cache.cfg["evaluation"]
    c = cache.get(fold, split)
    scores = scorer.score_embeddings(c["emb"])
    k = int(cfg["recall_k"][-1])
    nms_iou = float(cfg["nms_iou"])
    preds: Dict[str, ImagePrediction] = {}
    pos_scores, neg_scores = {}, {}
    for iid in c["images"]:
        rows = c["rows"][iid]
        if len(rows) == 0:
            continue
        boxes = c["boxes"][rows]
        s = scores[rows]
        b, sc = topk_boxes(boxes, s, k=k, iou=nms_iou)
        preds[iid] = ImagePrediction(iid, b, sc)
        if sc:
            (pos_scores if iid in c["gt"] else neg_scores)[iid] = float(sc[0])
    out = localisation_metrics(preds, c["gt"], cfg["iou_thresholds"], cfg["recall_k"])
    if with_detection:
        thr = threshold if threshold is not None else select_threshold_f1(
            list(pos_scores.values()), list(neg_scores.values()))
        out.update(detection_metrics(list(pos_scores.values()), list(neg_scores.values()), thr))
        out["threshold"] = float(thr)
        # ROC/PR AUC of the image-level decision
        from sklearn.metrics import average_precision_score, roc_auc_score
        y = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
        s = np.r_[list(pos_scores.values()), list(neg_scores.values())]
        if len(np.unique(y)) == 2:
            out["roc_auc"] = round(float(roc_auc_score(y, s)), 4)
            out["pr_auc"] = round(float(average_precision_score(y, s)), 4)
    # region-level AUC on the same split
    idx, labels = data.region_arrays(fold, split)
    if len(idx) and labels.min() == 0 and labels.max() == 1:
        rs = scorer.score_embeddings(data.region_z[idx])
        out["region_auc"] = round(region_auc(rs[labels == 1], rs[labels == 0]), 4)
    out.update({"fold": int(fold), "split": split,
                "n_images_scored": len(preds), "n_pos_images": len(c["gt"]),
                "n_neg_images": len(c["neg_images"])})
    out["_preds"] = preds
    out["_pos_scores"] = pos_scores
    out["_neg_scores"] = neg_scores
    return out


def public_metrics(res: Dict) -> Dict:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def prediction_frame(data, scorer, fold: int, cache: EvalCache,
                     threshold: Optional[float] = None) -> pd.DataFrame:
    """Every candidate of every test image with its score / rank / post-NMS flag."""
    cfg = cache.cfg["evaluation"]
    c = cache.get(fold, "test")
    scores = scorer.score_embeddings(c["emb"])
    k = int(cfg["recall_k"][-1])
    rows_out = []
    for iid in c["images"]:
        rows = c["rows"][iid]
        if len(rows) == 0:
            continue
        boxes = c["boxes"][rows]
        s = scores[rows]
        bx, sc = topk_boxes(boxes, s, k=k, iou=float(cfg["nms_iou"]))
        top1 = float(sc[0]) if sc else float("nan")
        keep = {tuple(np.round(b, 3)) for b in bx}
        order = np.argsort(-s)
        for rank, j in enumerate(order, start=1):
            b = boxes[j]
            rows_out.append({
                "fold": int(fold), "image_id": iid, "candidate_rank": rank,
                "xmin": b[0], "ymin": b[1], "xmax": b[2], "ymax": b[3],
                "score": float(s[j]),
                "is_positive_image": int(iid in c["gt"]),
                "top_k_after_nms": int(tuple(np.round(b, 3)) in keep),
                "image_score": top1,
                "above_threshold": int(threshold is not None and top1 >= threshold),
            })
    return pd.DataFrame(rows_out)


