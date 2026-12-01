"""Throughput benchmark: patch vs full-image encoding on this GPU."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_qwen_embedding import Qwen3VLEmbeddingEncoder
from utils import crop_xyxy, load_asi_image, load_config, setup_logging

cfg = load_config()
log = setup_logging("bench", cfg["paths"]["reports"])
enc = Qwen3VLEmbeddingEncoder(
    model_name_or_path=cfg["model"]["name_or_path"],
    dtype=cfg["model"]["dtype"],
    default_instruction=cfg["model"]["default_instruction"],
    max_length=cfg["model"]["max_length"],
    min_pixels=cfg["model"]["min_pixels"],
    max_pixels=cfg["model"]["max_pixels"],
    attn_implementation=cfg["model"]["attn_implementation"],
    short_name=cfg["model"]["short_name"],
)
import torch

ann = json.load(open(cfg["paths"]["annotations_json"], encoding="utf-8"))["images"][:2]
imgs = [load_asi_image(Path(cfg["paths"]["annotated_dir"]) / a["image"]) for a in ann]

for size, bs, n in [(64, 16, 64), (110, 8, 32), (176, 4, 16), (440, 1, 4), (440, 2, 4)]:
    patches = []
    for i in range(n):
        x = (i * 32) % max(1, 440 - size)
        y = (i * 32) % max(1, 440 - size)
        patches.append(imgs[0].crop((x, y, x + size, y + size)))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    e = enc.encode_images(patches, batch_size=bs, kind=f"bench{size}", use_cache=False)
    dt = time.perf_counter() - t0
    log.info(
        "size=%d bs=%d n=%d -> %.2fs (%.2f img/s) peak=%.2fGB dim=%s",
        size, bs, n, dt, n / dt, torch.cuda.max_memory_allocated() / 1e9, e.shape,
    )
