"""Candidate patch table for AuroraAlign (fixed multi-scale sliding windows).

All cached embeddings are reused (frozen Qwen3-VL-Embedding-2B); nothing is
recomputed here.  The candidate set is identical for every compared method and
every text condition, so differences can only come from scoring/ranking.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


class CandidateTable:
    def __init__(self, idx: pd.DataFrame, emb: np.ndarray):
        e = emb.astype(np.float32)
        self.emb = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
        self.idx = idx.reset_index(drop=True)
        self._by_image = {k: g["row"].to_numpy() for k, g in self.idx.groupby("image_id")}

    def rows(self, image_id: str) -> np.ndarray:
        return self._by_image.get(image_id, np.array([], dtype=int))

    def images(self) -> List[str]:
        return list(self._by_image)

    def subset_images(self, image_ids: Iterable[str]) -> "CandidateTable":
        keep = set(image_ids)
        mask = self.idx["image_id"].isin(keep).to_numpy()
        idx = self.idx[mask].copy()
        idx["row"] = np.arange(len(idx))
        return CandidateTable(idx, self.emb[mask])

    def boxes(self, image_id: str) -> np.ndarray:
        rows = self.rows(image_id)
        return self.idx.iloc[rows][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)


def load_candidates(cfg_data: Dict, folds: Optional[pd.DataFrame] = None) -> CandidateTable:
    data_p = {k: Path(v) for k, v in cfg_data["paths"].items()}
    parts = []
    for s in cfg_data["candidates"]["scales"]:
        idx = pd.read_csv(data_p["base_emb"] / "patches" / f"patches_{s}_index.csv")
        emb = np.load(data_p["base_emb"] / "patches" / f"patches_{s}.npy")
        parts.append((idx, emb))
        nidx_p = data_p["out_cache"] / f"neg_windows_{s}_index.csv"
        if nidx_p.exists():
            nidx = pd.read_csv(nidx_p)
            nemb = np.load(data_p["out_cache"] / f"neg_windows_{s}.npy")
            nidx = nidx[~nidx["patch_id"].isin(idx["patch_id"])]
            parts.append((nidx, nemb[nidx.index.to_numpy()] if len(nidx) else nemb[:0]))
    idx = pd.concat([p[0] for p in parts], ignore_index=True)
    emb = np.vstack([p[1] for p in parts])
    idx["row"] = np.arange(len(idx))
    if folds is not None:
        m = dict(zip(folds["image_id"], folds["outer_fold"]))
        idx["outer_fold"] = idx["image_id"].map(m)
    return CandidateTable(idx, emb)


def add_pixel_features(table: CandidateTable, npz: Path) -> CandidateTable:
    z = np.load(npz, allow_pickle=True)
    pix = {"brightness": z["brightness"], "contrast": z["contrast"],
           "thumb": z["thumb"].astype(np.float32)}
    # rows were built in the same order as v2 -> align on patch_id
    order = pd.DataFrame({"patch_id": z["patch_id"].astype(str)}).reset_index()
    lut = dict(zip(order["patch_id"], order["index"]))
    pos = table.idx["patch_id"].astype(str).map(lut).to_numpy()
    for k, v in pix.items():
        getattr(table, k, None)
        setattr(table, k, v[pos])
    table.idx["brightness"] = table.brightness
    return table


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
        x0 = np.maximum(b[0], boxes[rest, 0]); y0 = np.maximum(b[1], boxes[rest, 1])
        x1 = np.minimum(b[2], boxes[rest, 2]); y1 = np.minimum(b[3], boxes[rest, 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        ua = (b[2] - b[0]) * (b[3] - b[1]) + \
             (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1]) - inter
        order = rest[inter / np.maximum(ua, 1e-9) <= thr]
    return keep

