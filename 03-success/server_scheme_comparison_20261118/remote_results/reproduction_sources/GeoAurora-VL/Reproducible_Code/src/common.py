"""Shared helpers for GeoAurora-VL (config, paths, IO, geometry primitives)."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"


def load_config(name: str = "baseline.yaml", overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    path = Path(name)
    if not path.exists():
        path = CONFIG_DIR / name
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if overrides:
        cfg = _deep_update(cfg, overrides)
    return cfg


def _deep_update(base: Dict[str, Any], upd: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def setup_logging(name: str, reports_dir: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if reports_dir:
        p = Path(reports_dir)
        p.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(p / f"{name}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def save_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_csv(path: str | Path, rows: Sequence[Dict[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> None:
    import csv

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        keys: List[str] = []
        for r in rows:
            for k in r.keys():
                if k not in keys:
                    keys.append(k)
        fieldnames = keys
    with open(p, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(v) for k, v in r.items()})


def _fmt(v):
    if isinstance(v, (np.floating, float)):
        return float(f"{v:.6g}") if np.isfinite(v) else ""
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (list, tuple)):
        return json.dumps([round(float(x), 4) if isinstance(x, (float, np.floating)) else x for x in v])
    return v


def read_csv(path: str | Path) -> List[Dict[str, str]]:
    import csv

    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
Box = Tuple[float, float, float, float]


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    ua = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    ub = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = ua + ub - inter
    return float(inter / union) if union > 0 else 0.0


def expand_box(box: Sequence[float], factor: float, w: int, h: int) -> List[float]:
    x0, y0, x1, y1 = [float(v) for v in box]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw, hh = (x1 - x0) * factor / 2, (y1 - y0) * factor / 2
    return [max(0.0, cx - hw), max(0.0, cy - hh), min(float(w), cx + hw), min(float(h), cy + hh)]


def clip_box(box: Sequence[float], w: int, h: int) -> List[float]:
    x0, y0, x1, y1 = [float(v) for v in box]
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    return [max(0.0, x0), max(0.0, y0), min(float(w), max(x1, x0 + 1)), min(float(h), max(y1, y0 + 1))]


def circular_fov_mask(gray: np.ndarray, threshold_frac: float = 0.02) -> np.ndarray:
    from scipy import ndimage

    g = gray.astype(np.float64)
    thr = max(threshold_frac * np.percentile(g, 99), 1e-6)
    raw = g > thr
    closed = ndimage.binary_closing(raw, structure=np.ones((9, 9), bool))
    lbl, n = ndimage.label(closed)
    if n == 0:
        return raw
    h, w = g.shape
    lab = lbl[h // 2, w // 2]
    if lab == 0:
        sizes = ndimage.sum(closed, lbl, range(1, n + 1))
        lab = int(np.argmax(sizes)) + 1
    return ndimage.binary_fill_holes(lbl == lab)


def load_gray(path: str | Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        arr = np.asarray(im)
    if arr.ndim == 3:
        arr = arr[:, :, :3].mean(axis=2)
    a = arr.astype(np.float64)
    if a.max() > 255.5:
        a = a / max(a.max(), 1e-9) * 255.0
    return np.clip(a, 0, 255).astype(np.float32)
