"""AuroraAlign-HVRG shared utilities (config, logging, IO, seeding)."""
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

CONFIG_FILES = ("paths", "data", "qwen_instruct", "qwen_embedding",
                "proposal_selection", "caption_protocol", "fusion", "evaluation")


def load_config(name: str) -> Dict:
    with open(ROOT / "configs" / f"{name}.yaml", "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_all() -> Dict[str, Dict]:
    return {n: load_config(n) for n in CONFIG_FILES}


def P() -> Dict[str, Path]:
    paths = {k: Path(v) for k, v in load_config("paths")["paths"].items()}
    # Immutable source inventories and audited embeddings remain read-only inputs.
    # Every derived v2 artifact lives apart from the legacy, invalid experiment.
    run = Path(os.environ.get("HVRG_RUN_DIR", str(ROOT / "runs" / "corrected_v2")))
    run = run.resolve()
    if ROOT.resolve() not in run.parents or run == ROOT.resolve():
        raise ValueError("HVRG_RUN_DIR must be a child directory of this project")
    shared = {"out_manifests", "out_splits", "out_image_emb", "out_emb", "out_kb"}
    for key, path in list(paths.items()):
        if key.startswith("out_") and key not in shared:
            paths[key] = run / path.relative_to(ROOT)
    return paths


def ensure_dirs() -> Dict[str, Path]:
    p = P()
    for k in ("out_manifests", "out_splits", "out_proposals", "out_global", "out_patch",
              "out_caption_emb", "out_image_emb", "out_kb", "out_results", "out_reports",
              "out_figures", "out_ckpt", "out_pred", "out_logs"):
        p[k].mkdir(parents=True, exist_ok=True)
    return p


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32 - 1))
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def pick_device(want: str = "auto"):
    import torch
    if want == "cpu":
        return torch.device("cpu")
    if want in ("cuda", "gpu") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def logger(name: str, reports: Optional[Path] = None):
    import logging
    log = logging.getLogger(f"hvrg.{name}")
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
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                            default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                 encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def md_table(rows, header) -> str:
    s = ["| " + " | ".join(str(h) for h in header) + " |", "|" + "---|" * len(header)]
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


def l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def cosine(a, b) -> float:
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
