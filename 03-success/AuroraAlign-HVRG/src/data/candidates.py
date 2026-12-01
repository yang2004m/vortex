"""Fixed multi-scale candidate windows (cached frozen embeddings).

The candidate set is built once and shared by *every* method, fold, seed and
text condition, so any difference in localisation can only come from the
scoring model.  Nothing here uses the ground-truth box to propose candidates.

Sources (read-only):
    embeddings/patches/patches_{scale}_{index.csv,.npy}      (210 images)
    AuroraAlign/data/cached_embeddings/neg_windows_{scale}*  (144 images)
    union = 354 images = the complete audited set
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from hvrg_utils.common import P, l2, load_config


class CandidateTable:
    def __init__(self, idx: pd.DataFrame, emb: np.ndarray):
        e = np.asarray(emb, dtype=np.float32)
        e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
        self.emb = e
        self.idx = idx.reset_index(drop=True)
        self.idx["row"] = np.arange(len(self.idx))
        self._by_image = {k: g["row"].to_numpy() for k, g in self.idx.groupby("image_id")}

    # ---- access -------------------------------------------------------
    def rows(self, image_id: str) -> np.ndarray:
        return self._by_image.get(image_id, np.array([], dtype=int))

    def images(self) -> List[str]:
        return list(self._by_image)

    def boxes(self, image_id: str) -> np.ndarray:
        r = self.rows(image_id)
        return self.idx.iloc[r][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)

    def subset(self, image_ids: Iterable[str]) -> "CandidateTable":
        keep = set(image_ids)
        mask = self.idx["image_id"].isin(keep).to_numpy()
        return CandidateTable(self.idx[mask].copy(), self.emb[mask])

    def n_candidates(self) -> int:
        return int(len(self.idx))


def _pixel_features(patch_ids: pd.Series) -> Optional[pd.DataFrame]:
    p = P()
    f = p["old_cache"] / "window_pixels.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True)
    lut = pd.DataFrame({"patch_id": z["patch_id"].astype(str)}).reset_index()
    lut = lut.set_index("patch_id")
    m = patch_ids.astype(str).to_numpy()
    ok = np.isin(m, lut.index.to_numpy())
    bright = np.full(len(m), np.nan)
    contrast = np.full(len(m), np.nan)
    if ok.any():
        rows = lut.loc[m[ok], "index"].to_numpy()
        bright[ok] = z["brightness"][rows]
        contrast[ok] = z["contrast"][rows]
    return pd.DataFrame({"brightness": bright, "contrast": contrast},
                        index=patch_ids.index)


def load_candidate_index() -> pd.DataFrame:
    """Candidate index only (no embeddings) — fast inventory/audit."""
    p = P()
    cfg = load_config("data")
    parts = []
    for s in cfg["candidates"]["scales"]:
        for base, prefix in ((p["embeddings"] / "patches", f"patches_{s}"),
                             (p["old_cache"], f"neg_windows_{s}")):
            icsv = base / f"{prefix}_index.csv"
            if not icsv.exists():
                continue
            idx = pd.read_csv(icsv)
            if "set" not in idx:
                idx["set"] = "unknown"
            if "scale" not in idx:
                idx["scale"] = s
            parts.append(idx)
    if not parts:
        raise FileNotFoundError("no candidate window cache found")
    idx = pd.concat(parts, ignore_index=True)
    idx = idx[~idx.duplicated("patch_id")].reset_index(drop=True)
    idx["row"] = np.arange(len(idx))
    return idx


def load_candidates(with_pixels: bool = False) -> CandidateTable:
    p = P()
    cfg = load_config("data")
    parts = []
    for s in cfg["candidates"]["scales"]:
        srcs = [(p["embeddings"] / "patches", f"patches_{s}"),
                (p["old_cache"], f"neg_windows_{s}")]
        for base, prefix in srcs:
            icsv, npy = base / f"{prefix}_index.csv", base / f"{prefix}.npy"
            if not icsv.exists() or not npy.exists():
                continue
            idx = pd.read_csv(icsv)
            emb = np.load(npy).astype(np.float32)
            if "set" not in idx:
                idx["set"] = "unknown"
            if "scale" not in idx:
                idx["scale"] = s
            parts.append((idx, emb))
    if not parts:
        raise FileNotFoundError("no candidate window cache found")
    idx = pd.concat([x[0] for x in parts], ignore_index=True)
    emb = np.vstack([x[1] for x in parts])
    # one row per window
    keep = ~idx.duplicated("patch_id")
    idx, emb = idx[keep].reset_index(drop=True), emb[keep.to_numpy()]
    idx["row"] = np.arange(len(idx))
    if with_pixels:
        pix = _pixel_features(idx["patch_id"])
        if pix is not None:
            idx["brightness"] = pix["brightness"].to_numpy()
            idx["contrast"] = pix["contrast"].to_numpy()
    return CandidateTable(idx, emb)


def candidate_coverage(table: CandidateTable, fold_df: pd.DataFrame) -> Dict:
    imgs = set(fold_df["image_id"])
    have = set(table.images())
    per_img = table.idx.groupby("image_id").size()
    return {"n_images": len(imgs), "n_images_with_candidates": len(imgs & have),
            "n_missing": len(imgs - have),
            "n_candidates": int(len(table.idx)),
            "candidates_per_image_min": int(per_img.min()),
            "candidates_per_image_median": float(per_img.median()),
            "candidates_per_image_max": int(per_img.max()),
            "scales": table.idx["scale"].value_counts().to_dict()}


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
        x0 = np.maximum(b[0], boxes[rest, 0])
        y0 = np.maximum(b[1], boxes[rest, 1])
        x1 = np.minimum(b[2], boxes[rest, 2])
        y1 = np.minimum(b[3], boxes[rest, 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        ua = ((b[2] - b[0]) * (b[3] - b[1]) +
              (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1]) - inter)
        order = rest[inter / np.maximum(ua, 1e-9) <= thr]
    return keep


def topk_boxes(boxes: np.ndarray, scores: np.ndarray, k: int = 5,
               iou: float = 0.3) -> tuple:
    keep = nms(boxes, scores, iou)[:k]
    return [tuple(boxes[i]) for i in keep], [float(scores[i]) for i in keep]


