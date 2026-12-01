"""In-memory bundle of every frozen input the trainer/evaluator needs."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from data.candidates import CandidateTable, load_candidates
from data.embeddings import load_region_embeddings, load_text_embeddings
from data.regions import load_regions
from data.texts import load_text_manifest
from cdg_utils.common import P, l2, load_config


@dataclass
class CDGData:
    man: pd.DataFrame
    tman: pd.DataFrame
    region_z: np.ndarray
    text_t: np.ndarray
    ridx: Dict[str, int]
    tidx: Dict[str, int]
    y: np.ndarray
    fold: np.ndarray
    event: np.ndarray
    tier: np.ndarray
    pos_cols: np.ndarray
    neg_cols: np.ndarray
    pairs: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]]
    inner: Dict[int, Tuple[set, set]]
    folds_df: pd.DataFrame
    gt: Dict[str, List[List[float]]]
    candidates: Optional[CandidateTable] = None

    # ---- convenience -------------------------------------------------
    def fold_mask(self, fold: int) -> np.ndarray:
        return self.fold == int(fold)

    def inner_events(self, fold: int) -> Tuple[set, set]:
        return self.inner[int(fold)]

    def region_arrays(self, fold: int, split: str) -> Tuple[np.ndarray, np.ndarray]:
        """Indices and labels of regions used for region-level AUC."""
        tr_ev, val_ev = self.inner[int(fold)]
        if split == "test":
            m = self.fold == int(fold)
        elif split == "inner_val":
            m = (self.fold != int(fold)) & np.isin(self.event, list(val_ev))
        else:
            m = (self.fold != int(fold)) & np.isin(self.event, list(tr_ev))
        idx = np.where(m)[0]
        return idx, self.y[idx]

    def pair_arrays(self, mode: str, fold: int, tier_filter: Optional[Sequence[str]] = None,
                    events: Optional[Iterable[str]] = None
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ri, ti, w = self.pairs[mode][int(fold)]
        if tier_filter is not None:
            keep = np.isin(self.tier[ri], list(tier_filter))
            ri, ti, w = ri[keep], ti[keep], w[keep]
        if events is not None:
            ev = set(events)
            keep = np.array([self.event[r] in ev for r in ri], dtype=bool)
            ri, ti, w = ri[keep], ti[keep], w[keep]
        return ri, ti, w


def _load_pairs(modes: Sequence[str], ridx: Dict[str, int], tidx: Dict[str, int],
                n_folds: int = 5) -> Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    p = P()
    out: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    for mode in modes:
        out[mode] = {}
        for f in range(n_folds):
            fpath = p["out_pairs"] / f"fold_{f}" / f"train_pairs_{mode}.csv"
            if not fpath.exists():
                out[mode][f] = (np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32))
                continue
            df = pd.read_csv(fpath)
            if len(df) == 0:
                out[mode][f] = (np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32))
                continue
            ri = np.array([ridx[r] for r in df["region_id"]], dtype=np.int64)
            ti = np.array([tidx[t] for t in df["text_id"]], dtype=np.int64)
            w = df["weight"].to_numpy(np.float32) if "weight" in df else np.ones(len(df), np.float32)
            out[mode][f] = (ri, ti, w)
    return out


def load_bundle(with_candidates: bool = False) -> CDGData:
    p = P()
    man = load_regions()
    tman = load_text_manifest()
    R = load_region_embeddings()
    T = load_text_embeddings()
    ridx = {r: i for i, r in enumerate(man["region_id"])}
    tidx = {t: i for i, t in enumerate(tman["text_id"])}
    region_z = l2(np.stack([R[r] for r in man["region_id"]]).astype(np.float32))
    text_t = l2(np.stack([T[t] for t in tman["text_id"]]).astype(np.float32))

    inner_df = pd.read_csv(p["out_splits"] / "inner_folds.csv")
    inner = {}
    for f in sorted(inner_df["outer_fold"].unique()):
        sub = inner_df[inner_df["outer_fold"] == f]
        inner[int(f)] = (set(sub[sub["inner_role"] == "train"]["date_group"].astype(str)),
                         set(sub[sub["inner_role"] == "val"]["date_group"].astype(str)))
    folds_df = pd.read_csv(p["out_splits"] / "fixed_outer_cv.csv")

    gt = {}
    for _, r in man[man["label"] == 1].iterrows():
        import json
        gt[r["image_id"]] = [json.loads(r["box_xyxy"])]

    modes = (["p0", "p1", "p3"]
             + [f"p2_seed{s}" for s in (0, 1, 2)]
             + [f"p2u_seed{s}" for s in (0, 1, 2)])
    pairs = _load_pairs(modes, ridx, tidx)
    cand = load_candidates() if with_candidates else None

    return CDGData(
        man=man, tman=tman, region_z=region_z, text_t=text_t, ridx=ridx, tidx=tidx,
        y=man["label"].to_numpy(np.int64), fold=man["outer_fold"].to_numpy(np.int64),
        event=man["date_group"].astype(str).to_numpy(),
        tier=man["silver_tier"].astype(str).to_numpy(),
        pos_cols=np.where(tman["polarity"].to_numpy() == "positive")[0],
        neg_cols=np.where(tman["polarity"].to_numpy() == "negative")[0],
        pairs=pairs, inner=inner, folds_df=folds_df, gt=gt, candidates=cand)


