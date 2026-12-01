"""Unified Qwen3-VL-Embedding access for GeoAurora-VL.

The frozen encoder from the previous study is reused verbatim (same official
model script, same instruction, same pixel budget); only the cache directory is
new, so that embeddings for the new geometry proposals do not collide with the
old patch cache.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def get_encoder(cfg):
    base_src = Path(cfg.get("project", {}).get("baseline_project",
                                                cfg["paths"].get("baseline_project"))) / "src"
    if str(base_src) not in sys.path:
        sys.path.insert(0, str(base_src))
    from load_qwen_embedding import Qwen3VLEmbeddingEncoder  # type: ignore

    cache = Path(cfg["paths"]["cache"]) / "qwen"
    cache.mkdir(parents=True, exist_ok=True)
    return Qwen3VLEmbeddingEncoder(
        model_name_or_path=cfg["model"]["name_or_path"],
        dtype=cfg["model"]["dtype"],
        default_instruction="Represent the user's input.",
        max_length=8192,
        min_pixels=4096,
        max_pixels=1843200,
        attn_implementation="sdpa",
        cache_dir=str(cache),
        short_name=cfg["model"]["short_name"] or "Qwen3-VL-Embedding-2B",
    )


def crop_images(image_paths: Sequence[str], boxes: Sequence[Sequence[float]]) -> List[Image.Image]:
    from common import load_gray
    import cv2

    out: List[Image.Image] = []
    cache: dict[str, np.ndarray] = {}
    for path, box in zip(image_paths, boxes):
        if path not in cache:
            cache[path] = load_gray(path)
        g = cache[path]
        h, w = g.shape
        x0 = int(max(0, np.floor(box[0]))); y0 = int(max(0, np.floor(box[1])))
        x1 = int(min(w, np.ceil(box[2]))); y1 = int(min(h, np.ceil(box[3])))
        if x1 - x0 < 8 or y1 - y0 < 8:
            x0 = max(0, x0 - 4); y0 = max(0, y0 - 4)
            x1 = min(w, max(x1, x0 + 8)); y1 = min(h, max(y1, y0 + 8))
        crop = g[y0:y1, x0:x1]
        rgb = cv2.cvtColor(np.clip(crop, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
        out.append(Image.fromarray(rgb))
    return out
