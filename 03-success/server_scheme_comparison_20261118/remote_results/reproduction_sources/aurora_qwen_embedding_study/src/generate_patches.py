"""Phase 5a — generate multi-scale sliding windows (patches) and encode them.

E3 geometry (reference 440x440):
    small   64 x 64,  stride 32  (50% overlap)
    medium 110 x 110, stride 55
    large  176 x 176, stride 88

Guarantees required by the task book:
  * the ground-truth box is NEVER read here — windows tile the whole image;
  * border coverage: a shifted window is appended so the last row/column of
    pixels is always covered;
  * the circular all-sky field of view is detected and pure-black corners are
    dropped, but a window is kept as soon as >= `fov_min_valid_frac` of its
    pixels fall inside the FOV (a vortex cut by the FOV edge is not discarded);
  * every patch record stores image_id, patch_id, patch_size, stride and
    xmin/ymin/xmax/ymax in ORIGINAL image coordinates.

E4: for the same candidate grid a context window (patch scaled about its
centre by `crops.context_factor`) is generated and encoded, so that local and
context scores are directly comparable patch-by-patch.

Outputs (per scale)
    embeddings/patches/patches_{scale}.npy          (N,2048) L2-normalised
    embeddings/patches/patches_{scale}_index.csv
    embeddings/patches/context_{scale}.npy
    embeddings/patches/context_{scale}_index.csv

Usage:
    python src/generate_patches.py --split positive [--limit N] [--scales small,medium,large]
    python src/generate_patches.py --split negative --neg-limit 60
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    circular_fov_mask,
    load_asi_image,
    load_config,
    save_csv,
    setup_logging,
)


def axis_positions(length: int, size: int, stride: int) -> list[int]:
    if size >= length:
        return [0]
    pos = list(range(0, length - size + 1, stride))
    if pos[-1] != length - size:
        pos.append(length - size)
    return sorted(set(pos))


def generate_windows(w: int, h: int, size: int, stride: int) -> list[tuple[int, int, int, int]]:
    xs = axis_positions(w, size, stride)
    ys = axis_positions(h, size, stride)
    return [(x, y, x + size, y + size) for y in ys for x in xs]


def fov_filter(boxes, mask, min_frac: float):
    keep, dropped = [], 0
    H, W = mask.shape
    for b in boxes:
        x0, y0, x1, y1 = b
        sub = mask[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
        frac = float(sub.mean()) if sub.size else 0.0
        if frac >= min_frac:
            keep.append((b, frac))
        else:
            dropped += 1
    return keep, dropped


def scale_patch_geometry(cfg, w: int, h: int) -> dict[str, tuple[int, int]]:
    ref = float(cfg["patches"]["reference_size"])
    geo = {}
    for name, spec in cfg["patches"]["scales"].items():
        if cfg["patches"]["resize_mode"] == "proportional_scale":
            k = min(w, h) / ref
        else:
            k = 1.0
        p = int(round(spec["patch"] * k))
        s = int(round(spec["stride"] * k))
        geo[name] = (max(16, p), max(8, s))
    return geo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="positive", choices=["positive", "negative", "both"])
    ap.add_argument("--scales", default="small,medium,large")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--neg-limit", type=int, default=60)
    ap.add_argument("--no-context", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = Path(cfg["project"]["root"])
    log = setup_logging("generate_patches", str(root / "reports"))
    to_rgb = cfg["images"]["to_rgb"]
    scales = [s.strip() for s in args.scales.split(",") if s.strip()]
    out_dir = Path(cfg["paths"]["emb_patch"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx_factor = float(cfg["crops"]["context_factor"])
    fov_min = float(cfg["patches"]["fov_min_valid_frac"])
    fov_thr = float(cfg["patches"]["fov_threshold_frac"])

    pos = pd.read_csv(root / "data/annotations/annotated_images.csv")
    neg = pd.read_csv(root / "data/annotations/negative_images.csv")
    if args.limit:
        pos = pos.head(args.limit)
        neg = neg.head(args.limit)
    else:
        neg = neg.head(args.neg_limit)

    records = {s: [] for s in scales}
    ctx_records = {s: [] for s in scales}
    arrays = {s: [] for s in scales}
    ctx_arrays = {s: [] for s in scales}

    from load_qwen_embedding import Qwen3VLEmbeddingEncoder

    enc = Qwen3VLEmbeddingEncoder(
        model_name_or_path=cfg["model"]["name_or_path"],
        dtype=cfg["model"]["dtype"],
        default_instruction=cfg["model"]["default_instruction"],
        max_length=cfg["model"]["max_length"],
        min_pixels=cfg["model"]["min_pixels"],
        max_pixels=cfg["model"]["max_pixels"],
        attn_implementation=cfg["model"]["attn_implementation"],
        cache_dir=str(Path(cfg["paths"]["emb_patch"]) / "_cache"),
        short_name=cfg["model"]["short_name"],
    )
    bs = int(cfg["runtime"]["batch_size_patch"])

    jobs = []
    if args.split in ("positive", "both"):
        jobs += [(r, 1, "positive") for _, r in pos.iterrows()]
    if args.split in ("negative", "both"):
        jobs += [(r, 0, "negative") for _, r in neg.iterrows()]

    t_start = time.perf_counter()
    per_image_time = []
    for idx, (r, label, kind) in enumerate(jobs):
        t0 = time.perf_counter()
        img = load_asi_image(r["path"], to_rgb=to_rgb)
        W, H = img.size
        gray = np.asarray(img.convert("L"))
        mask = circular_fov_mask(gray, fov_thr) if cfg["patches"]["fov_mask"] else np.ones_like(gray, bool)
        geo = scale_patch_geometry(cfg, W, H)
        n_img = 0
        for s in scales:
            size, stride = geo[s]
            boxes = generate_windows(W, H, size, stride)
            kept, dropped = fov_filter(boxes, mask, fov_min)
            crops, metas = [], []
            for j, (b, frac) in enumerate(kept):
                x0, y0, x1, y1 = b
                crops.append(img.crop((x0, y0, x1, y1)))
                metas.append({
                    "image_id": r["image_id"], "label": label, "set": kind,
                    "patch_id": f"{r['image_id']}_{s}_{j:03d}", "scale": s,
                    "patch_size": size, "stride": stride,
                    "xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1,
                    "fov_frac": round(frac, 4),
                })
            emb = enc.encode_images(crops, batch_size=bs, kind=f"patch_{s}")
            arrays[s].append(emb)
            records[s] += metas
            n_img += len(crops)

            if not args.no_context:
                ccrops, cmetas = [], []
                for b, meta in zip([k[0] for k in kept], metas):
                    x0, y0, x1, y1 = b
                    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                    hw, hh = (x1 - x0) * ctx_factor / 2, (y1 - y0) * ctx_factor / 2
                    bx0 = int(max(0, np.floor(cx - hw)))
                    by0 = int(max(0, np.floor(cy - hh)))
                    bx1 = int(min(W, np.ceil(cx + hw)))
                    by1 = int(min(H, np.ceil(cy + hh)))
                    ccrops.append(img.crop((bx0, by0, bx1, by1)))
                    cmetas.append(dict(meta, ctx_xmin=bx0, ctx_ymin=by0, ctx_xmax=bx1, ctx_ymax=by1,
                                       ctx_factor=ctx_factor))
                cemb = enc.encode_images(ccrops, batch_size=bs, kind=f"ctx_{s}")
                ctx_arrays[s].append(cemb)
                ctx_records[s] += cmetas
        per_image_time.append(time.perf_counter() - t0)
        if (idx + 1) % 10 == 0 or idx == 0:
            el = time.perf_counter() - t_start
            log.info("[%d/%d] %s: %d patches, %.2fs/img, elapsed %.1f min",
                     idx + 1, len(jobs), r["image_id"], n_img, np.mean(per_image_time), el / 60)

    for s in scales:
        emb = np.concatenate(arrays[s], axis=0) if arrays[s] else np.zeros((0, 2048), np.float32)
        np.save(out_dir / f"patches_{s}.npy", emb.astype(np.float32))
        save_csv(out_dir / f"patches_{s}_index.csv", records[s])
        log.info("scale %s: %d patches, emb %s", s, len(records[s]), emb.shape)
        if not args.no_context:
            cemb = np.concatenate(ctx_arrays[s], axis=0) if ctx_arrays[s] else np.zeros((0, 2048), np.float32)
            np.save(out_dir / f"context_{s}.npy", cemb.astype(np.float32))
            save_csv(out_dir / f"context_{s}_index.csv", ctx_records[s])
            log.info("scale %s: %d context patches, emb %s", s, len(ctx_records[s]), cemb.shape)

    meta = {
        "scales": {s: {"patch": cfg["patches"]["scales"][s]["patch"],
                       "stride": cfg["patches"]["scales"][s]["stride"]} for s in scales},
        "context_factor": ctx_factor,
        "fov_threshold_frac": fov_thr,
        "fov_min_valid_frac": fov_min,
        "n_images": len(jobs),
        "mean_seconds_per_image": float(np.mean(per_image_time)) if per_image_time else None,
        "total_minutes": (time.perf_counter() - t_start) / 60,
        "encoder_stats": enc.stats,
        "patch_counts": {s: len(records[s]) for s in scales},
    }
    (out_dir / "patch_generation_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("patch generation done: %s", meta["patch_counts"])
    print("GENERATE_PATCHES_OK")


if __name__ == "__main__":
    main()
