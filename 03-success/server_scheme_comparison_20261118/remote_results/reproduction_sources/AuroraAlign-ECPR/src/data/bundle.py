"""In-memory bundle for HVRG: region/text vectors + fixed candidate table."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from data.candidates import CandidateTable, load_candidates
from data.embeddings import load_region_embeddings, load_text_embeddings
from ecpr_utils.common import P, l2


@dataclass
class ECPRData:
    man: pd.DataFrame
    tman: pd.DataFrame
    region_z: np.ndarray
    text_t: np.ndarray
    ridx: Dict[str, int]
    tidx: Dict[str, int]
    y: np.ndarray
    fold: np.ndarray
    event: np.ndarray
    pos_cols: np.ndarray
    neg_cols: np.ndarray
    inner: Dict[int, tuple]
    folds_df: pd.DataFrame
    gt: Dict[str, List[List[float]]]
    candidates: Optional[CandidateTable] = None

    def region_arrays(self, fold: int, split: str):
        tr_ev, val_ev = self.inner[int(fold)]
        if split == "test":
            m = self.fold == int(fold)
        elif split == "inner_val":
            m = (self.fold != int(fold)) & np.isin(self.event, list(val_ev))
        else:
            m = (self.fold != int(fold)) & np.isin(self.event, list(tr_ev))
        idx = np.where(m)[0]
        return idx, self.y[idx]


def load_bundle(with_candidates: bool = False) -> ECPRData:
    p = P()
    man = pd.read_csv(p["out_manifests"] / "region_manifest.csv")
    tman = pd.read_csv(p["out_manifests"] / "text_manifest.csv")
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
    folds_df = pd.read_csv(p["out_splits"] / "fixed_splits.csv")
    gt = {}
    for _, r in man[man["label"] == 1].iterrows():
        gt[r["image_id"]] = [json.loads(r["box_xyxy"])]
    cand = load_candidates() if with_candidates else None
    return ECPRData(man=man, tman=tman, region_z=region_z, text_t=text_t, ridx=ridx,
                    tidx=tidx, y=man["label"].to_numpy(np.int64),
                    fold=man["outer_fold"].to_numpy(np.int64),
                    event=man["date_group"].astype(str).to_numpy(),
                    pos_cols=np.where(tman["polarity"].to_numpy() == "positive")[0],
                    neg_cols=np.where(tman["polarity"].to_numpy() == "negative")[0],
                    inner=inner, folds_df=folds_df, gt=gt, candidates=cand)
