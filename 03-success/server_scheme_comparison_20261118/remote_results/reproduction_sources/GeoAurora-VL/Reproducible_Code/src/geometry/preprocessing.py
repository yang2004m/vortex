"""P0–P4 ASI preprocessing variants for geometric structure extraction.

All variants are deterministic, parameterised through `config/geometry.yaml`,
and return a float32 image in [0,1] plus the valid-pixel mask.  Nothing here
claims a physical radiometric calibration: the ASI images are 8-bit JPEG
snapshots without calibration files, so "background suppression" is a
low-frequency estimate, not a calibrated sky subtraction.
"""
from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np


def _robust_norm(img: np.ndarray, mask: np.ndarray, pct=(1.0, 99.0)) -> np.ndarray:
    vals = img[mask > 0.5] if (mask > 0.5).any() else img.ravel()
    lo, hi = np.percentile(vals, pct)
    if hi - lo < 1e-6:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32)


def preprocess(gray: np.ndarray, variant: str, mask: np.ndarray | None = None,
               params: Dict | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """Return (image in [0,1], valid mask in {0,1}) for one preprocessing variant."""
    p = params or {}
    pct = tuple(p.get("robust_percentiles", (1, 99)))
    g = gray.astype(np.float32)
    if mask is None:
        mask = np.ones_like(g, dtype=np.uint8)
    m = (mask > 0.5).astype(np.float32)

    if variant == "P0_raw":
        out = _robust_norm(g, m, pct)
    elif variant == "P1_clahe":
        u8 = np.clip(_robust_norm(g, m, pct) * 255, 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=float(p.get("clahe_clip", 2.0)),
                               tileGridSize=(int(p.get("clahe_tile", 8)),) * 2)
        u8 = clahe.apply(u8)
        out = u8.astype(np.float32) / 255.0
    elif variant == "P2_bgsuppress":
        sigma = float(p.get("bg_sigma", 12.0))
        bg = cv2.GaussianBlur(g, (0, 0), sigma)
        hp = g - bg
        hp = hp - hp.min()
        out = _robust_norm(hp, m, pct)
    elif variant == "P3_denoise":
        k = int(p.get("denoise_ksize", 3))
        d = cv2.medianBlur(g, k)
        out = _robust_norm(d, m, pct)
    elif variant == "P4_fov":
        out = _robust_norm(g, m, pct) * m
    else:
        raise ValueError(f"unknown preprocessing variant {variant}")
    return (out * m).astype(np.float32), m.astype(np.uint8)


def preprocess_variants(gray: np.ndarray, variants, mask=None, params=None) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    return {v: preprocess(gray, v, mask, params) for v in variants}
