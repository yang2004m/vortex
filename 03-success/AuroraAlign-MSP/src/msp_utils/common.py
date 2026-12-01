"""AuroraAlign-MSP shared utilities: config, logging, IO, seeding, device.

Every path used anywhere in the project is resolved from ``configs/paths.yaml``;
no script hard-codes an absolute data path.  The only module-level constant is
``ROOT`` (this checkout), which is derived from ``__file__``.
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

CONFIG_FILES = ("paths", "data", "pairing", "model", "training", "evaluation")


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
def load_config(name: str) -> Dict:
    p = ROOT / "configs" / f"{name}.yaml"
    with open(p, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_all() -> Dict[str, Dict]:
    return {n: load_config(n) for n in CONFIG_FILES}


def P() -> Dict[str, Path]:
    return {k: Path(v) for k, v in load_config("paths")["paths"].items()}


def ensure_dirs() -> Dict[str, Path]:
    p = P()
    for k in ("out_manifests", "out_splits", "out_pairs", "out_weak", "out_textbank",
              "out_cache", "out_review", "out_results", "out_reports", "out_figures",
              "out_ckpt", "out_pred", "out_logs"):
        p[k].mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# seeding / device
# ---------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32 - 1))
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:  # pragma: no cover - torch always present in this env
        pass


def pick_device(want: str = "auto"):
    import torch

    if want == "cpu":
        return torch.device("cpu")
    if want in ("cuda", "gpu") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------
def logger(name: str, reports: Optional[Path] = None):
    import logging

    log = logging.getLogger(f"msp.{name}")
    log.setLevel(logging.INFO)
    log.propagate = False
    if log.handlers:
        return log
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(sh)
    rp = Path(reports) if reports is not None else (ROOT / "reports")
    rp.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(rp / f"{name}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    log.addHandler(fh)
    return log


def save_csv(path, rows: Iterable, fieldnames: Optional[List[str]] = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(rows) if not isinstance(rows, pd.DataFrame) else rows)
    if fieldnames is not None:
        df = df.reindex(columns=list(fieldnames))
    df.to_csv(p, index=False, encoding="utf-8-sig")


def save_json(path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2,
                   default=lambda o: o.item() if hasattr(o, "item") else str(o)),
        encoding="utf-8",
    )


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def md_table(rows, header) -> str:
    s = ["| " + " | ".join(str(h) for h in header) + " |",
         "|" + "---|" * len(header)]
    s += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(s)


def fmt(x, nd: int = 4) -> str:
    try:
        v = float(x)
    except Exception:
        return str(x)
    if not np.isfinite(v):
        return "n/a"
    return f"{v:.{nd}f}"


# ---------------------------------------------------------------------------
# small numeric helpers
# ---------------------------------------------------------------------------
def l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def effective_rank(z: np.ndarray, center: bool = True) -> float:
    """Effective rank of the covariance spectrum (Roy & Vetterli, 2007).

    ``exp(entropy of normalised singular values)``.  1.0 means rank-one
    collapse, ``d`` means isotropic.
    """
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] < 2:
        return float("nan")
    if center:
        z = z - z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(z, compute_uv=False)
    s = s[s > 1e-12]
    if s.size == 0:
        return 0.0
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
