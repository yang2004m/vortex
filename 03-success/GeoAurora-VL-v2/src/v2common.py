"""Shared helpers for GeoAurora-VL v2 (paths, config, frozen caches, metrics)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "v2.yaml"


def load_config(path: str | Path | None = None) -> Dict:
    with open(path or CONFIG, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def v1_metrics_module(cfg: Dict):
    """Reuse the audited metric implementation from v1 (single source of truth)."""
    p = str(cfg["paths"]["v1_metrics_src"])
    if p not in sys.path:
        sys.path.insert(0, p)
    import evaluation.localization_metrics as lm  # type: ignore

    return lm


def load_json(path) -> Dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_text_bank(cfg: Dict, bank: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (E_V, E_N) L2-normalised text embeddings for a v1 text bank."""
    base = Path(cfg["paths"]["base_emb"]) / "text"
    emb = np.load(base / "text_embeddings.npy")
    idx = pd.read_csv(base / "text_index.csv")
    groups = load_json(Path(cfg["paths"]["base_texts"]) / "text_groups_indexed.json")
    tid = {t: i for i, t in enumerate(idx["text_id"])}
    pos = [tid[t] for t in groups[bank]["positives"] if t in tid]
    neg = [tid[t] for t in groups[bank]["negatives"] if t in tid]
    e = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    return e[pos].astype(np.float32), e[neg].astype(np.float32)


def load_annotations(cfg: Dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    neg = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")
    return ann, neg


def split_table(cfg: Dict) -> pd.DataFrame:
    return pd.read_csv(cfg["paths"]["v1_splits"])


def event_folds(cfg: Dict, n_folds: int = 5) -> pd.DataFrame:
    """Event-level (date-group) K-fold assignment shared by positives and negatives."""
    split = split_table(cfg)
    groups = split["date_group"].astype(str).replace({"nan": "undated"}).to_numpy()
    uniq = sorted(set(groups))
    rng = np.random.default_rng(cfg["project"]["seed"])
    rng.shuffle(uniq)
    assign = {g: i % n_folds for i, g in enumerate(uniq)}
    out = split.copy()
    out["fold"] = [assign[g] for g in groups]
    return out


def l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def save_json(path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def save_csv(path, rows: List[Dict], fieldnames=None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if fieldnames:
        df = df.reindex(columns=list(fieldnames))
    df.to_csv(p, index=False, encoding="utf-8-sig")


def setup_logger(name: str, reports: Path) -> "logging.Logger":
    import logging

    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    reports.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(reports / f"{name}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def load_window_embeddings(cfg: Dict, scale: str) -> Tuple[np.ndarray, pd.DataFrame]:
    base = Path(cfg["paths"]["base_emb"]) / "patches"
    e = np.load(base / f"patches_{scale}.npy")
    idx = pd.read_csv(base / f"patches_{scale}_index.csv")
    return e.astype(np.float32), idx


