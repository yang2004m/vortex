"""Load the frozen Qwen embedding caches used by AuroraAlign-HVRG.

The vectors were produced by the audited Qwen3-VL-Embedding-2B encoder with a
single instruction and pixel budget (see configs/paths.yaml).  This project
copies the small region/text caches and reuses the large candidate-window cache
read-only; it never re-encodes with a different model.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from hvrg_utils.common import P, l2


def load_region_embeddings() -> Dict[str, np.ndarray]:
    p = P()
    f = p["out_emb"] / "region_emb.npz"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing")
    z = np.load(f, allow_pickle=True)
    ids = [str(x) for x in z["ids"]]
    emb = np.asarray(z["emb"], dtype=np.float32)
    return {i: emb[k] for k, i in enumerate(ids)}


def load_text_embeddings() -> Dict[str, np.ndarray]:
    p = P()
    f = p["out_emb"] / "text_emb.npy"
    idx = p["out_emb"] / "text_emb_index.csv"
    if not f.exists() or not idx.exists():
        raise FileNotFoundError(f"{f} or {idx} missing")
    emb = np.load(f).astype(np.float32)
    ids = pd.read_csv(idx)["text_id"].astype(str).tolist()
    return {t: emb[k] for k, t in enumerate(ids)}


def load_probe_embeddings() -> pd.DataFrame:
    p = P()
    f = p["out_emb"] / "probe_emb.npy"
    idx = p["out_emb"] / "probe_emb_index.csv"
    if f.exists() and idx.exists():
        df = pd.read_csv(idx)
        df["emb"] = [np.asarray(x, dtype=np.float32) for x in np.load(f)]
        return df
    return pd.DataFrame()


def cache_summary() -> Dict:
    p = P()
    V = load_region_embeddings()
    T = load_text_embeddings()
    v = np.stack(list(V.values()))
    t = np.stack(list(T.values()))
    return {"n_regions": len(V), "n_texts": len(T),
            "dim_regions": int(v.shape[1]), "dim_texts": int(t.shape[1]),
            "region_norm_mean": float(np.linalg.norm(v, axis=1).mean()),
            "text_norm_mean": float(np.linalg.norm(t, axis=1).mean()),
            "region_l2_after": float(np.linalg.norm(l2(v), axis=1).mean())}
