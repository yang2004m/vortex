"""Shared plumbing for the 9-scheme qualitative box inference.

Two image sets
--------------
Set A  (split="A")  the 354 audited ASI images (150 with human boxes + 204 non-vortex)
                    whose frozen Qwen3-VL-Embedding-2B patch embeddings are already
                    cached on disk.  Every scheme is asked for **out-of-fold**
                    predictions: an image is scored only by the fold checkpoint for
                    which it is in the test split.
Set B  (split="B")  images taken from the rest of /root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/data that were never
                    encoded before.  Windows are encoded once by `encode_setB.py`
                    and shared by all schemes; schemes score them with the
                    five-fold checkpoint average (the protocol used by
                    AuroraAlign-ECPR's own whole-archive script).

Contract
--------
Every scheme writes ``preds\\<scheme>.csv`` with the columns

    scheme,split,image_id,rank,x0,y0,x1,y1,score,image_score,fold,seed

rank = 1..5 after per-image NMS (IoU 0.3) - exactly the protocol of every project
in this folder (``topk_boxes(..., k=5, iou=0.3)``).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace")
WORK = ROOT / "predict_boxes_all_schemes"
DATA = ROOT / "data"

CACHE_POS = ROOT / "aurora_qwen_embedding_study" / "embeddings" / "patches"
CACHE_NEG = ROOT / "AuroraAlign" / "data" / "cached_embeddings"
ANN_CSV = ROOT / "aurora_qwen_embedding_study" / "data" / "annotations" / "annotated_images.csv"
FOLDS_CSV = ROOT / "AuroraAlign" / "data" / "manifests" / "outer_folds.csv"

SCALES = ("small", "medium", "large")
SCALE_PX = {"small": 64, "medium": 110, "large": 176}
NMS_IOU = 0.3
TOPK = 5
PRED_COLUMNS = ["scheme", "split", "image_id", "rank", "x0", "y0", "x1", "y1",
                "score", "image_score", "fold", "seed"]


# --------------------------------------------------------------------------- #
# candidate cache (set A)
# --------------------------------------------------------------------------- #
def l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def load_candidates(scales: Sequence[str] = SCALES) -> Tuple[pd.DataFrame, np.ndarray]:
    """The frozen candidate table shared by every project in /root/autodl-tmp/qwen/scheme_comparison_20261118/workspace.

    Order: scale-major, positive cache first then the negative cache; one row per
    patch_id.  Embeddings are L2-normalised (all projects do this on load).
    """
    parts = []
    for s in scales:
        for base, prefix in ((CACHE_POS, f"patches_{s}"), (CACHE_NEG, f"neg_windows_{s}")):
            icsv, npy = base / f"{prefix}_index.csv", base / f"{prefix}.npy"
            if not icsv.exists() or not npy.exists():
                continue
            idx = pd.read_csv(icsv)
            emb = np.load(npy).astype(np.float32)
            if "set" not in idx:
                idx["set"] = "unknown"
            if "scale" not in idx:
                idx["scale"] = s
            assert len(idx) == len(emb), (icsv, len(idx), len(emb))
            parts.append((idx, emb))
    if not parts:
        raise FileNotFoundError("no candidate cache found")
    idx = pd.concat([p[0] for p in parts], ignore_index=True)
    emb = np.vstack([p[1] for p in parts])
    keep = ~idx.duplicated("patch_id")
    idx = idx[keep.to_numpy()].reset_index(drop=True)
    emb = emb[keep.to_numpy()]
    idx["row"] = np.arange(len(idx))
    return idx, l2(emb)


class ImageWindows:
    """Per-image view of the candidate table (boxes + row ids)."""

    def __init__(self, idx: pd.DataFrame):
        self.idx = idx.reset_index(drop=True)
        self._rows: Dict[str, np.ndarray] = {
            str(k): g["row"].to_numpy() for k, g in self.idx.groupby("image_id")}
        self._boxes: Dict[str, np.ndarray] = {
            str(k): g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
            for k, g in self.idx.groupby("image_id")}

    def image_ids(self) -> List[str]:
        return list(self._rows)

    def rows(self, image_id: str) -> np.ndarray:
        return self._rows.get(image_id, np.zeros(0, int))

    def boxes(self, image_id: str) -> np.ndarray:
        return self._boxes.get(image_id, np.zeros((0, 4)))


# --------------------------------------------------------------------------- #
# image lists / ground truth / folds
# --------------------------------------------------------------------------- #
def load_images(split: str) -> pd.DataFrame:
    """Read data\\images_A.csv (in-domain) or data\\images_B.csv (new data images)."""
    p = WORK / "data" / f"images_{split}.csv"
    df = pd.read_csv(p)
    df["image_id"] = df["image_id"].astype(str)
    return df


def gt_boxes() -> Dict[str, np.ndarray]:
    ann = pd.read_csv(ANN_CSV)
    out: Dict[str, np.ndarray] = {}
    for _, r in ann.iterrows():
        v = r.get("box_xyxy")
        if isinstance(v, str) and v.strip().startswith("["):
            b = np.asarray(json.loads(v), float)
            if b.size == 4 and np.all(np.isfinite(b)):
                out[str(r["image_id"])] = b
    return out


def folds() -> Dict[str, int]:
    f = pd.read_csv(FOLDS_CSV)
    return {str(i): int(v) for i, v in zip(f["image_id"], f["outer_fold"])}


# --------------------------------------------------------------------------- #
# box post-processing  (identical to every project: src/data/candidates.py)
# --------------------------------------------------------------------------- #
def nms(boxes: np.ndarray, scores: np.ndarray, thr: float = NMS_IOU) -> List[int]:
    boxes = np.asarray(boxes, float)
    scores = np.asarray(scores, float)
    order = np.argsort(-scores)
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        b = boxes[i]
        x0 = np.maximum(b[0], boxes[rest, 0])
        y0 = np.maximum(b[1], boxes[rest, 1])
        x1 = np.minimum(b[2], boxes[rest, 2])
        y1 = np.minimum(b[3], boxes[rest, 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        ua = ((b[2] - b[0]) * (b[3] - b[1]) +
              (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1]) - inter)
        order = rest[inter / np.maximum(ua, 1e-9) <= thr]
    return keep


def topk_boxes(boxes: np.ndarray, scores: np.ndarray, k: int = TOPK,
               iou: float = NMS_IOU) -> Tuple[List[Tuple[float, float, float, float]], List[float]]:
    boxes = np.asarray(boxes, float)
    scores = np.asarray(scores, float)
    if len(boxes) == 0:
        return [], []
    keep = nms(boxes, scores, iou)[:k]
    return [tuple(float(x) for x in boxes[i]) for i in keep], [float(scores[i]) for i in keep]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x0 = max(a[0], b[0]); y0 = max(a[1], b[1])
    x1 = min(a[2], b[2]); y1 = min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / max(ua, 1e-9))


def localisation_metrics(preds: Dict[str, Tuple[List, List]], gt: Dict[str, np.ndarray],
                         ks: Sequence[int] = (1, 5), thrs: Sequence[float] = (0.3, 0.5)) -> Dict[str, float]:
    """Recall@k / pointing@k / mean best IoU, over the images that have a GT box."""
    out: Dict[str, float] = {}
    common = [i for i in preds if i in gt and len(preds[i][0])]
    out["n_pos_images"] = len(common)
    for k in ks:
        for t in thrs:
            hits = [max([iou(b, gt[i]) for b in preds[i][0][:k]] or [0.0]) >= t for i in common]
            out[f"recall@{k}_iou{t}"] = round(float(np.mean(hits)), 4) if hits else float("nan")
        pt = []
        for i in common:
            boxes = preds[i][0][:k]
            hits = [1.0 if iou(b, gt[i]) >= 0.1 else 0.0 for b in boxes]
            pt.append(max(hits) if hits else 0.0)
        out[f"pointing@{k}"] = round(float(np.mean(pt)), 4) if pt else float("nan")
    bi = [max([iou(b, gt[i]) for b in preds[i][0][:5]] or [0.0]) for i in common]
    out["mean_best_iou@5"] = round(float(np.mean(bi)), 4) if bi else float("nan")
    return out


# --------------------------------------------------------------------------- #
# prediction writer
# --------------------------------------------------------------------------- #
def write_predictions(scheme: str, split: str, results: Dict[str, Tuple[List, List]],
                      fold_of: Optional[Dict[str, int]] = None, seed: int = 0,
                      path: Optional[Path] = None) -> Path:
    """results: image_id -> (boxes, scores) already NMS'd top-5."""
    p = Path(path) if path is not None else WORK / "preds" / f"{scheme}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_id, (boxes, scores) in results.items():
        image_score = float(scores[0]) if scores else float("nan")
        for r, (b, s) in enumerate(zip(boxes, scores), 1):
            rows.append({"scheme": scheme, "split": split, "image_id": image_id, "rank": r,
                         "x0": b[0], "y0": b[1], "x1": b[2], "y1": b[3],
                         "score": float(s), "image_score": image_score,
                         "fold": (fold_of or {}).get(image_id, -1), "seed": seed})
    df = pd.DataFrame(rows, columns=PRED_COLUMNS)
    df.to_csv(p, index=False, encoding="utf-8-sig")
    return p


def merge_and_write(scheme: str, split: str, shards: Iterable[Path]) -> Path:
    """Union of fold shards -> one preds/<scheme>.csv (last write wins per image)."""
    dfs = [pd.read_csv(s) for s in shards if Path(s).exists()]
    if not dfs:
        raise FileNotFoundError(list(shards))
    df = pd.concat(dfs, ignore_index=True)
    df = df.drop_duplicates(subset=["image_id"], keep="first")
    out = WORK / "preds" / f"{scheme}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df[PRED_COLUMNS].to_csv(out, index=False, encoding="utf-8-sig")
    return out


def contact_sheet_paths() -> Dict[str, Path]:
    return {"preds": WORK / "preds", "viz": WORK / "viz", "data": WORK / "data"}
