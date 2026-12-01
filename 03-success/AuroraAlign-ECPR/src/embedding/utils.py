"""Shared utilities for the aurora Qwen3-VL-Embedding study.

Everything here is deterministic and side-effect free with respect to the
original (read-only) data directories.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml
from PIL import Image

# ---------------------------------------------------------------------------
# configuration / logging
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.yaml"


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    with open(path or DEFAULT_CONFIG, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def setup_logging(name: str, log_dir: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(Path(log_dir) / f"{name}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:  # pragma: no cover - torch always present in this study
        pass


# ---------------------------------------------------------------------------
# hashing / caching
# ---------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def stable_key(obj: Any) -> str:
    """Stable sha256 of a JSON-serialisable object."""
    return sha256_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8"))


def save_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_csv(path: str | Path, rows: Sequence[Dict[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(p, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def read_csv(path: str | Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------------------
# image handling (grayscale ASI -> 3 channels, no semantic change)
# ---------------------------------------------------------------------------


def load_asi_image(path: str | Path, to_rgb: bool = True) -> Image.Image:
    """Load an ASI image. Grayscale images are replicated to 3 identical
    channels (semantics unchanged, required by the RGB vision encoder)."""
    img = Image.open(path)
    if img.mode in ("L", "I;16", "I", "F"):
        arr = np.asarray(img).astype(np.float64)
        # 16-bit ASI images: keep relative intensities, scale to 8 bit
        if arr.max() > 255.5:
            arr = arr / max(arr.max(), 1e-9) * 255.0
        arr = arr.clip(0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="L")
    if to_rgb and img.mode != "RGB":
        img = img.convert("RGB")
    return img


def image_stats(path: str | Path) -> Dict[str, Any]:
    from PIL import Image as _I

    with _I.open(path) as im:
        w, h = im.size
        mode = im.mode
    arr = np.asarray(load_asi_image(path, to_rgb=False))
    return {
        "width": int(w),
        "height": int(h),
        "mode": mode,
        "gray_mean": float(arr.mean()),
        "gray_std": float(arr.std()),
        "gray_p99": float(np.percentile(arr, 99)),
        "gray_max": float(arr.max()),
    }


def circular_fov_mask(img: np.ndarray, threshold_frac: float = 0.02) -> np.ndarray:
    """Detect the circular all-sky field of view.

    The YRS ASI images have a bright circular aurora/airglow disk on a black
    background.  A pixel is 'valid' when its intensity exceeds
    ``threshold_frac`` of the 99th percentile.  The returned mask is the
    largest filled disk consistent with the valid-pixel centroid: we keep the
    detected connected component containing the image centre and fill holes.
    """
    from scipy import ndimage

    gray = img.astype(np.float64)
    if gray.ndim == 3:
        gray = gray.mean(axis=2)
    thr = max(threshold_frac * np.percentile(gray, 99), 1e-6)
    raw = gray > thr
    # morphological closing to bridge the dark gaps inside the aurora disk
    st = np.ones((9, 9), bool)
    closed = ndimage.binary_closing(raw, structure=st)
    lbl, n = ndimage.label(closed)
    if n == 0:
        return raw
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    # choose the component covering the centre, else the largest one
    centre_label = lbl[cy, cx]
    if centre_label == 0:
        sizes = ndimage.sum(closed, lbl, range(1, n + 1))
        centre_label = int(np.argmax(sizes)) + 1
    disk = ndimage.binary_fill_holes(lbl == centre_label)
    return disk


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------


def clip_box(box: Sequence[float], width: int, height: int) -> List[float]:
    x0, y0, x1, y1 = [float(v) for v in box]
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    x0 = max(0.0, min(x0, width - 1.0))
    y0 = max(0.0, min(y0, height - 1.0))
    x1 = max(x0 + 1.0, min(x1, width))
    y1 = max(y0 + 1.0, min(y1, height))
    return [x0, y0, x1, y1]


def expand_box(box: Sequence[float], factor: float, width: int, height: int) -> List[float]:
    """Expand a box by ``factor`` about its centre, clipped to the image."""
    x0, y0, x1, y1 = [float(v) for v in box]
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hw, hh = (x1 - x0) * factor / 2.0, (y1 - y0) * factor / 2.0
    return clip_box([cx - hw, cy - hh, cx + hw, cy + hh], width, height)


def crop_xyxy(img: Image.Image, box: Sequence[float]) -> Image.Image:
    w, h = img.size
    x0, y0, x1, y1 = clip_box(box, w, h)
    l, t = int(np.floor(x0)), int(np.floor(y0))
    r, b = int(np.ceil(x1)), int(np.ceil(y1))
    r = min(max(r, l + 2), w)
    b = min(max(b, t + 2), h)
    return img.crop((l, t, r, b))


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> List[int]:
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores)
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        if rest.size == 0:
            break
        ious = np.array([box_iou(boxes[i], boxes[j]) for j in rest])
        order = rest[ious <= iou_thr]
    return keep


# ---------------------------------------------------------------------------
# small numeric helpers
# ---------------------------------------------------------------------------


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, eps)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (n,d) already L2 normalised, b: (m,d) already L2 normalised."""
    return a @ b.T


def bootstrap_ci(values: np.ndarray, iters: int = 2000, ci: float = 0.95, seed: int = 0) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    means = np.array([rng.choice(values, size=values.size, replace=True).mean() for _ in range(iters)])
    lo = float(np.percentile(means, (1 - ci) / 2 * 100))
    hi = float(np.percentile(means, (1 + ci) / 2 * 100))
    return float(values.mean()), lo, hi


@dataclass
class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0

    @property
    def seconds(self) -> float:
        return getattr(self, "elapsed", float("nan"))
