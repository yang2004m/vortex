"""AuroraAlign shared core: folds, regions, candidates, text encodings, training loop.

This module deliberately reuses (does not copy) the audited metric code of
GeoAurora-VL v1 and the candidate/embedding infrastructure of v2, while all
alignment / mining / refinement logic lives in the AuroraAlign `src/models`,
`src/losses`, `src/mining`, `src/localization` modules.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in [ROOT / "src", Path("/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/GeoAurora-VL-v2/src")]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def load_cfg(name: str) -> Dict:
    with open(ROOT / "configs" / name, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def all_cfg() -> Dict:
    cfg = {}
    for n in ("data", "model", "training", "evaluation"):
        cfg[n] = load_cfg(f"{n}.yaml")
    return cfg


def paths(cfg: Dict) -> Dict[str, Path]:
    p = cfg["data"]["paths"]
    return {k: Path(v) for k, v in p.items()}


def logger(name: str, reports: Optional[Path] = None):
    import logging

    log = logging.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(sh)
    if reports:
        reports.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(Path(reports) / f"{name}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def save_csv(path, rows, fieldnames=None):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if fieldnames:
        df = df.reindex(columns=list(fieldnames))
    df.to_csv(p, index=False, encoding="utf-8-sig")


def save_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                            default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")


# ---------------------------------------------------------------------------
# manifests and folds
# ---------------------------------------------------------------------------
def build_manifests(cfg: Dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """outer_folds (5, event-level) + sample manifest, identical grouping to v2."""
    v2_split = pd.read_csv(paths(cfg)["v2_split"])
    df = v2_split.copy()
    df["date_group"] = df["date_group"].astype(str).replace({"nan": "undated_sequence"})
    # identical fold construction as v2: shuffle unique date groups with the same seed
    seeds = []
    rng = np.random.default_rng(cfg["data"]["project"]["seed"])
    uniq = sorted(df["date_group"].unique())
    rng.shuffle(uniq)
    assign = {g: i % cfg["data"]["split"]["outer_folds"] for i, g in enumerate(uniq)}
    df["outer_fold"] = df["date_group"].map(assign)
    # inner validation: within each outer-train set, one event group is held out
    inner = []
    for f in range(cfg["data"]["split"]["outer_folds"]):
        tr = df[df["outer_fold"] != f]
        groups = sorted(tr["date_group"].unique())
        rng2 = np.random.default_rng(1000 + f)
        val_groups = set(rng2.choice(groups, size=max(1, int(round(
            len(groups) * cfg["data"]["split"]["inner_val_fraction"]))), replace=False).tolist())
        for g in groups:
            inner.append({"outer_fold": f, "date_group": g,
                          "inner_role": "val" if g in val_groups else "train"})
    inner_df = pd.DataFrame(inner)
    return df, inner_df


def load_regions(cfg: Dict) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Region table (positives x4 contexts, reliable negatives, ignore) + frozen embeddings."""
    data_p = paths(cfg)
    regions = pd.read_csv(Path(cfg["data"]["project"]["root"]) / "data/regions/regions.csv") \
        if (Path(cfg["data"]["project"]["root"]) / "data/regions/regions.csv").exists() else None
    if regions is None:
        raise FileNotFoundError("v2 region table missing; copy it into data/manifests first")
    base = data_p["base_emb"] / "target_crops"
    emb = {}
    for f in cfg["data"]["regions"]["pos_factors"]:
        idx = pd.read_csv(base / f"pos_crop_f{f}_index.csv")
        arr = np.load(base / f"pos_crop_f{f}.npy")
        for k, (_, r) in enumerate(idx.iterrows()):
            emb[f"pos_{r['image_id']}_f{f}"] = arr[k]
    idx = pd.read_csv(base / "neg_crop_random_index.csv")
    arr = np.load(base / "neg_crop_random.npy")
    for k, (_, r) in enumerate(idx.iterrows()):
        emb[f"neg_{r['image_id']}"] = arr[k]
    regions["has_emb"] = regions["region_id"].isin(emb)
    return regions, emb


def candidate_table(cfg: Dict, outer_fold: int, folds: pd.DataFrame):
    """Candidate windows for one outer fold, restricted to that fold's test images."""
    from eval.localize import load_candidates  # v2

    smap = dict(zip(folds["image_id"], folds["outer_fold"]))
    table = load_candidates(cfg["data"], smap) if False else load_candidates(cfg["data"], {"x": 0})
    # reuse v2 loader but re-map folds
    table.idx["outer_fold"] = table.idx["image_id"].map(smap)
    return table


def text_embeddings(cfg: Dict) -> Dict[str, np.ndarray]:
    p = paths(cfg)["out_cache"] / "texts"
    out = {}
    for f in sorted(p.glob("*.npy")):
        out[f.stem] = np.load(f).astype(np.float32)
    return out


def region_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    m = np.isfinite(s)
    if m.sum() < 4 or len(np.unique(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], s[m]))

