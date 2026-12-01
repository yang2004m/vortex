"""Candidate generation, scoring and localisation metrics for v2.

Candidates are the frozen sliding windows of the previous study (64/110/176 px,
50% overlap, FOV filtered) plus, for negative images that were not encoded
before, the windows encoded by `src/data/encode_negatives.py`.

Every scoring function maps a window embedding matrix (N,2048) to N scores; the
candidate set is identical for all compared methods.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from v2common import l2, v1_metrics_module

SCALES = ["small", "medium", "large"]
IOU_THRS = [0.3, 0.5, 0.75]


# ---------------------------------------------------------------------------
# candidate table
# ---------------------------------------------------------------------------
def load_candidates(cfg, split_map: Dict[str, str]) -> pd.DataFrame:
    """All cached windows (positives + encoded negatives) as one table."""
    base = Path(cfg["paths"]["base_emb"]) / "patches"
    v2neg = Path(cfg["project"]["root"]) / "data" / "embeddings"
    parts = []
    for s in SCALES:
        idx = pd.read_csv(base / f"patches_{s}_index.csv")
        emb = np.load(base / f"patches_{s}.npy")
        parts.append((idx, emb))
        p = v2neg / f"neg_windows_{s}_index.csv"
        if p.exists():
            idx2 = pd.read_csv(p)
            emb2 = np.load(v2neg / f"neg_windows_{s}.npy")
            # de-duplicate: v2 encoder skipped images already in the v1 cache
            idx2 = idx2[~idx2["patch_id"].isin(idx["patch_id"])]
            emb2 = emb2[idx2.index.to_numpy()] if len(idx2) else emb2[:0]
            parts.append((idx2, emb2))
    idx = pd.concat([p[0] for p in parts], ignore_index=True)
    emb = np.vstack([p[1] for p in parts])
    idx["split"] = idx["image_id"].map(split_map)
    idx["row"] = np.arange(len(idx))
    return _CandidateTable(idx, emb)


class _CandidateTable:
    def __init__(self, idx: pd.DataFrame, emb: np.ndarray):
        self.idx = idx
        self.emb = l2(emb.astype(np.float32))
        self._by_image = {k: g["row"].to_numpy() for k, g in idx.groupby("image_id")}

    def image_ids(self) -> List[str]:
        return list(self._by_image)

    def rows_for(self, image_id: str) -> np.ndarray:
        return self._by_image.get(image_id, np.array([], dtype=int))


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def adapter_scorer(model, t_pos: np.ndarray, t_neg: np.ndarray, device="cpu") -> Callable[[np.ndarray], np.ndarray]:
    tp = torch.tensor(t_pos, device=device)
    tn = torch.tensor(t_neg, device=device)

    @torch.no_grad()
    def score(emb: np.ndarray, batch: int = 4096) -> np.ndarray:
        out = []
        for i in range(0, len(emb), batch):
            z = torch.tensor(emb[i:i + batch], device=device)
            r = model(z, tp, tn)
            out.append((r["s_pos"] - r["s_neg"]).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    return score


def base_proto_scorer(t_pos: np.ndarray, t_neg: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    cp = l2(t_pos.mean(axis=0))
    cn = l2(t_neg.mean(axis=0))

    def score(emb: np.ndarray) -> np.ndarray:
        return emb @ cp - emb @ cn

    return score


def brightness_scorer(cfg, table: _CandidateTable) -> Callable[[np.ndarray], np.ndarray]:
    """Mean intensity of each window (needs the image, cached in idx['brightness'])."""
    if "brightness" in table.idx:
        lut = table.idx.set_index("row")["brightness"]
        return lambda emb: lut.reindex(np.arange(len(emb))).to_numpy(float)
    raise RuntimeError("brightness table missing")


def position_scorer(table: _CandidateTable) -> Callable[[np.ndarray], np.ndarray]:
    idx = table.idx
    cx = (idx["xmin"] + idx["xmax"]).to_numpy() / 2 - 220
    cy = (idx["ymin"] + idx["ymax"]).to_numpy() / 2 - 220
    s = -np.hypot(cx, cy)
    return lambda emb: s[np.arange(len(emb))]


# ---------------------------------------------------------------------------
# localisation
# ---------------------------------------------------------------------------
def nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> List[int]:
    order = np.argsort(-scores)
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        b = boxes[i]
        xx0 = np.maximum(b[0], boxes[rest, 0]); yy0 = np.maximum(b[1], boxes[rest, 1])
        xx1 = np.minimum(b[2], boxes[rest, 2]); yy1 = np.minimum(b[3], boxes[rest, 3])
        inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
        ua = (b[2] - b[0]) * (b[3] - b[1]) + (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1]) - inter
        iou = inter / np.maximum(ua, 1e-9)
        order = rest[iou <= thr]
    return keep


def rank_image(table: _CandidateTable, image_id: str, scores_all: np.ndarray,
               topk: int = 5, nms_iou: float = 0.3) -> Tuple[List[Tuple[float, float, float, float]], List[float]]:
    rows = table.rows_for(image_id)
    if len(rows) == 0:
        return [], []
    sub = table.idx.iloc[rows]
    boxes = sub[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
    sc = scores_all[rows]
    keep = nms(boxes, sc, nms_iou)[:topk]
    return [tuple(boxes[i]) for i in keep], [float(sc[i]) for i in keep]


def evaluate_localisation(cfg, table: _CandidateTable, score_fn: Callable[[np.ndarray], np.ndarray],
                          split: str, gt: Dict[str, List[List[float]]], neg_ids: Sequence[str],
                          thr_pos: Optional[float] = None) -> Dict:
    """Rank candidates inside every image of `split`; compute localisation + rejection metrics."""
    lm = v1_metrics_module(cfg)
    idx = table.idx
    imgs = idx[idx["split"] == split]["image_id"].unique()
    scores_all = score_fn(table.emb)
    preds, neg_top1, pos_top1 = {}, {}, {}
    for image_id in imgs:
        boxes, sc = rank_image(table, image_id, scores_all, topk=cfg["localization"]["topk"],
                               nms_iou=cfg["localization"]["nms_iou"])
        preds[image_id] = lm.ImagePrediction(image_id, boxes, sc)
        if sc:
            if image_id in gt:
                pos_top1[image_id] = sc[0]
            else:
                neg_top1[image_id] = sc[0]
    gt_sp = {i: v for i, v in gt.items() if i in preds}
    out: Dict[str, float] = {"n_pos_images": len(gt_sp), "n_neg_images": len(neg_top1)}
    _ = neg_ids  # kept for API symmetry
    for k in (1, 5):
        for t in IOU_THRS:
            hits = lm.recall_at_k(preds, gt_sp, k, t)
            out[f"recall@{k}_iou{t}"] = round(float(np.mean(list(hits.values()))), 4) if hits else float("nan")
        pt = lm.pointing_at_k(preds, gt_sp, k)
        out[f"pointing@{k}"] = round(float(np.mean(list(pt.values()))), 4) if pt else float("nan")
    bi = lm.best_iou_at_k(preds, gt_sp, 5)
    out["mean_best_iou@5"] = round(float(np.mean(list(bi.values()))), 4) if bi else float("nan")
    if thr_pos is not None and neg_top1:
        out["image_fpr"] = round(float(np.mean([s >= thr_pos for s in neg_top1.values()])), 4)
        out["threshold"] = round(float(thr_pos), 5)
    return out


def choose_threshold(cfg, table: _CandidateTable, score_fn, gt, val_split: str = "val") -> float:
    """Image-level F1-optimal threshold on the validation split (positives vs negatives)."""
    idx = table.idx
    imgs = idx[idx["split"] == val_split]["image_id"].unique()
    scores_all = score_fn(table.emb)
    pos, neg = [], []
    for image_id in imgs:
        boxes, sc = rank_image(table, image_id, scores_all, topk=1)
        if not sc:
            continue
        (pos if image_id in gt else neg).append(sc[0])
    if not pos or not neg:
        return float(np.median(pos)) if pos else 0.0
    best_thr, best_f1 = np.median(pos), -1.0
    for thr in np.unique(np.concatenate([pos, neg])):
        tp = sum(s >= thr for s in pos); fp = sum(s >= thr for s in neg)
        fn = len(pos) - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    return float(best_thr)

