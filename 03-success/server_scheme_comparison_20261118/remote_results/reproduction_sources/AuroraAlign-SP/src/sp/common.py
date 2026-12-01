"""AuroraAlign-SP shared utilities.

The project deliberately *imports* the audited AuroraAlign modules (data hub,
candidate table, metrics) instead of copying them, so that the upstream results
remain the single source of truth for data and evaluation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]          # /root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraAlign-SP
AURORA = Path("/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraAlign")


def _bootstrap() -> None:
    for p in [ROOT / "src", AURORA / "src", AURORA / "experiments",
              Path("/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/GeoAurora-VL-v2/src")]:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


_bootstrap()


def cfg() -> Dict:
    with open(ROOT / "configs" / "sp.yaml", "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def P(c: Optional[Dict] = None) -> Dict[str, Path]:
    c = c or cfg()
    return {k: Path(v) for k, v in c["paths"].items()}


def logger(name: str, reports: Optional[Path] = None):
    import logging

    log = logging.getLogger(f"sp.{name}")
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(sh)
    reports = reports or (ROOT / "reports")
    reports.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(reports / f"{name}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    log.addHandler(fh)
    return log


def l2(x: np.ndarray) -> np.ndarray:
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
                            default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                 encoding="utf-8")


def load_bank(name: str) -> tuple[np.ndarray, np.ndarray]:
    d = P()["upstream_texts"]
    return l2(np.load(d / f"{name}_pos.npy")), l2(np.load(d / f"{name}_neg.npy"))


def bank_texts(name: str) -> tuple[list, list]:
    df = pd.read_csv(AURORA / "data/texts/text_banks.csv")
    sub = df[df.bank == name]
    return (sub[sub.polarity == "positive"].sort_values("idx")["text"].tolist(),
            sub[sub.polarity == "negative"].sort_values("idx")["text"].tolist())
