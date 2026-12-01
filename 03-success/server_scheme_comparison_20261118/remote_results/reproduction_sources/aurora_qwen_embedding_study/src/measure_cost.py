"""Measure the real inference cost on this device (no cache, single runs).

Writes results/ablation/cost_measured.json, consumed by Table 6.

Usage: python src/measure_cost.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_qwen_embedding import Qwen3VLEmbeddingEncoder
from utils import crop_xyxy, load_asi_image, load_config, save_json, setup_logging


def main() -> None:
    cfg = load_config()
    root = Path(cfg["project"]["root"])
    log = setup_logging("measure_cost", str(root / "reports"))
    import torch

    ann = json.load(open(cfg["paths"]["annotations_json"], encoding="utf-8"))["images"]
    paths = [Path(cfg["paths"]["annotated_dir"]) / a["image"] for a in ann[:24]]
    imgs = [load_asi_image(p) for p in paths]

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
    out = {"model": enc.short_name, "dtype": cfg["model"]["dtype"],
           "n_parameters": int(sum(p.numel() for p in enc.model.parameters())),
           "gpu": torch.cuda.get_device_name(0),
           "gpu_total_mem_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 3)}
    enc.encode_images(imgs[:2], batch_size=1, kind="warmup", use_cache=False)  # warm-up

    def timed(fn, n):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return dt / n, torch.cuda.max_memory_allocated() / 1e9

    for bs in [1, 2]:
        s, mem = timed(lambda: enc.encode_images(imgs[:8], batch_size=bs, kind="cost_full", use_cache=False), 8)
        out[f"full_image_s_per_image_bs{bs}"] = round(s, 4)
        out[f"full_image_peak_gb_bs{bs}"] = round(mem, 3)
        log.info("full 440px bs=%d: %.3f s/image, peak %.2f GB", bs, s, mem)

    for size, bs in [(64, 16), (110, 8), (176, 4)]:
        crops = [im.crop((0, 0, size, size)) for im in imgs[:16]]
        s, mem = timed(lambda: enc.encode_images(crops, batch_size=bs, kind=f"cost_{size}", use_cache=False), 16)
        out[f"patch{size}_s_per_patch"] = round(s, 5)
        out[f"patch{size}_peak_gb"] = round(mem, 3)
        log.info("patch %d bs=%d: %.4f s/patch, peak %.2f GB", size, bs, s, mem)

    # crop pipeline: crop + encode
    boxes = [a["box_xyxy"] for a in ann[:24]]
    def crop_pipeline():
        cr = [crop_xyxy(im, b) for im, b in zip(imgs[:16], boxes[:16])]
        enc.encode_images(cr, batch_size=8, kind="cost_crop", use_cache=False)
    s, mem = timed(crop_pipeline, 16)
    out["gt_crop_s_per_crop"] = round(s, 4)
    out["gt_crop_peak_gb"] = round(mem, 3)

    texts = [f"probe text number {i}" for i in range(16)]
    s, mem = timed(lambda: enc.encode_texts(texts, batch_size=8, kind="cost_text", use_cache=False), 16)
    out["text_s_per_text"] = round(s, 4)

    # per-image localisation inference = encode all windows of one image (all scales)
    per_img_windows = {"small": 165, "medium": 49, "large": 16}
    est = sum(per_img_windows.values()) * 1.0
    out["windows_per_image"] = per_img_windows
    out["patch_encode_s_per_image_local"] = round(
        per_img_windows["small"] * out["patch64_s_per_patch"] +
        per_img_windows["medium"] * out["patch110_s_per_patch"] +
        per_img_windows["large"] * out["patch176_s_per_patch"], 3)
    out["patch_encode_s_per_image_local_plus_context"] = round(2 * out["patch_encode_s_per_image_local"], 3)
    out["text_bank_encode_s"] = round(156 * out["text_s_per_text"], 3)
    save_json(root / "results/ablation/cost_measured.json", out)
    log.info("cost measured: %s", json.dumps(out, indent=2))
    print("MEASURE_COST_OK")


if __name__ == "__main__":
    main()
