"""Phase 3a — encode whole images, ground-truth target crops and context crops.

Encodes:
  * all 150 annotated vortex whole images           -> embeddings/full_images
  * all 204 non-vortex whole images (folder '0')    -> embeddings/full_images
  * GT-box crops at expansion 1.0 / 1.25 / 1.5 / 2.0 -> embeddings/target_crops
  * size-matched random crops of non-vortex whole images (E2 negative regions)

The annotation is used here *only* to cut the diagnostic crop (E2 is explicitly
the diagnostic experiment).  The localisation search (E3) is implemented
separately and never sees a box.

Usage: python src/encode_images.py [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    box_iou,
    crop_xyxy,
    expand_box,
    load_asi_image,
    load_config,
    save_csv,
    save_json,
    setup_logging,
)


def encode_block(enc, items, out_dir: Path, name: str, batch_size: int, kind: str) -> np.ndarray:
    """items: list of (PIL image, metadata dict). Saves npy + index csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = [im for im, _ in items]
    emb = enc.encode_images(imgs, batch_size=batch_size, kind=kind)
    np.save(out_dir / f"{name}.npy", emb.astype(np.float32))
    save_csv(out_dir / f"{name}_index.csv", [{"row": i, **meta} for i, (_, meta) in enumerate(items)])
    return emb


def build_encoder(cfg):
    from load_qwen_embedding import Qwen3VLEmbeddingEncoder

    return Qwen3VLEmbeddingEncoder(
        model_name_or_path=cfg["model"]["name_or_path"],
        dtype=cfg["model"]["dtype"],
        default_instruction=cfg["model"]["default_instruction"],
        max_length=cfg["model"]["max_length"],
        min_pixels=cfg["model"]["min_pixels"],
        max_pixels=cfg["model"]["max_pixels"],
        attn_implementation=cfg["model"]["attn_implementation"],
        cache_dir=cfg["paths"]["emb_full"],
        short_name=cfg["model"]["short_name"],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=0, help="debug: limit number of images")
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg["project"]["root"])
    log = setup_logging("encode_images", str(root / "reports"))
    to_rgb = cfg["images"]["to_rgb"]
    rng = np.random.default_rng(cfg["project"]["seed"])
    bs_full = cfg["runtime"]["batch_size_image_full"]
    bs_crop = cfg["runtime"]["batch_size_image_crop"]

    pos = pd.read_csv(root / "data/annotations/annotated_images.csv")
    neg = pd.read_csv(root / "data/annotations/negative_images.csv")
    if args.limit:
        pos, neg = pos.head(args.limit), neg.head(args.limit)

    enc = build_encoder(cfg)
    emb_full = Path(cfg["paths"]["emb_full"])
    emb_crop = Path(cfg["paths"]["emb_crop"])

    # ---------------- full images ----------------
    items_pos = []
    for _, r in pos.iterrows():
        im = load_asi_image(r["path"], to_rgb=to_rgb)
        meta = {"image_id": r["image_id"], "path": r["path"], "label": 1,
                "width": int(r["width"]), "height": int(r["height"])}
        items_pos.append((im, meta))

    items_neg = []
    for _, r in neg.iterrows():
        im = load_asi_image(r["path"], to_rgb=to_rgb)
        meta = {"image_id": r["image_id"], "path": r["path"], "label": 0,
                "width": int(r["width"]), "height": int(r["height"])}
        items_neg.append((im, meta))

    log.info("encoding %d positive and %d negative whole images", len(items_pos), len(items_neg))
    e_pos = encode_block(enc, items_pos, emb_full, "pos_full", bs_full, "full_image_pos")
    e_neg = encode_block(enc, items_neg, emb_full, "neg_full", bs_full, "full_image_neg")
    log.info("full embeddings: %s / %s", e_pos.shape, e_neg.shape)

    # ---------------- GT target crops (E2) ----------------
    factors = cfg["crops"]["expansion_factors"]
    for f in factors:
        items = []
        for _, r in pos.iterrows():
            im = load_asi_image(r["path"], to_rgb=to_rgb)
            box = json.loads(r["box_xyxy"])
            ebox = expand_box(box, float(f), int(r["width"]), int(r["height"]))
            crop = crop_xyxy(im, ebox)
            meta = {
                "image_id": r["image_id"], "factor": float(f),
                "crop_xyxy": json.dumps([round(v, 3) for v in ebox]),
                "gt_box_xyxy": r["box_xyxy"],
                "crop_w": crop.size[0], "crop_h": crop.size[1],
                "label": 1, "kind": "gt_target",
            }
            items.append((crop, meta))
        e = encode_block(enc, items, emb_crop, f"pos_crop_f{f}", bs_crop, f"target_crop_f{f}")
        log.info("factor %.2f: %d crops -> %s", f, len(items), e.shape)

    # ---------------- size-matched negative region crops (E2 negatives) ----------------
    pos_boxes = [json.loads(b) for b in pos["box_xyxy"]]
    bw = np.array([b[2] - b[0] for b in pos_boxes])
    bh = np.array([b[3] - b[1] for b in pos_boxes])
    items = []
    for _, r in neg.iterrows():
        im = load_asi_image(r["path"], to_rgb=to_rgb)
        W, H = im.size
        w = int(np.clip(rng.choice(bw), 32, W))
        h = int(np.clip(rng.choice(bh), 32, H))
        x0 = int(rng.integers(0, max(1, W - w)))
        y0 = int(rng.integers(0, max(1, H - h)))
        crop = im.crop((x0, y0, x0 + w, y0 + h))
        meta = {
            "image_id": r["image_id"], "factor": 1.0,
            "crop_xyxy": json.dumps([x0, y0, x0 + w, y0 + h]),
            "gt_box_xyxy": "", "crop_w": crop.size[0], "crop_h": crop.size[1],
            "label": 0, "kind": "negative_region_random",
        }
        items.append((crop, meta))
    e = encode_block(enc, items, emb_crop, "neg_crop_random", bs_crop, "negative_region")
    log.info("negative region crops: %d -> %s", len(items), e.shape)

    # ---------------- within-image control: random crop away from the GT box ----------------
    # Tests whether the *location* of the human box matters, or whether any crop
    # of a vortex image already scores high (global image-statistics confound).
    items = []
    for _, r in pos.iterrows():
        im = load_asi_image(r["path"], to_rgb=to_rgb)
        W, H = im.size
        gtb = json.loads(r["box_xyxy"])
        w = int(round(gtb[2] - gtb[0]))
        h = int(round(gtb[3] - gtb[1]))
        box2 = None
        for _ in range(200):
            x0 = int(rng.integers(0, max(1, W - w)))
            y0 = int(rng.integers(0, max(1, H - h)))
            cand = [x0, y0, x0 + w, y0 + h]
            if box_iou(cand, gtb) < 0.1:
                box2 = cand
                break
        if box2 is None:
            continue
        crop = im.crop((box2[0], box2[1], box2[2], box2[3]))
        meta = {
            "image_id": r["image_id"], "factor": 1.0,
            "crop_xyxy": json.dumps(box2), "gt_box_xyxy": r["box_xyxy"],
            "crop_w": crop.size[0], "crop_h": crop.size[1],
            "label": 1, "kind": "pos_random_crop",
        }
        items.append((crop, meta))
    e = encode_block(enc, items, emb_crop, "pos_random_crop", bs_crop, "pos_random_crop")
    log.info("within-image random crops: %d -> %s", len(items), e.shape)

    # ---------------- KB context crops (reference only) ----------------
    kb_ctx = Path(cfg["paths"]["kb_v02_root"]) / "context_crops"
    if kb_ctx.exists():
        items = []
        for _, r in pos.iterrows():
            p = kb_ctx / f"{r['image_id']}.png"
            if not p.exists():
                continue
            im = load_asi_image(p, to_rgb=to_rgb)
            meta = {"image_id": r["image_id"], "label": 1, "kind": "kb_context",
                    "crop_w": im.size[0], "crop_h": im.size[1]}
            items.append((im, meta))
        if items:
            e = encode_block(enc, items, emb_crop, "kb_context", bs_crop, "kb_context")
            log.info("kb context crops: %d -> %s", len(items), e.shape)

    save_json(emb_crop / "encoder_info.json", enc.describe() | {"stats": enc.stats})
    log.info("done; stats=%s", enc.stats)
    print("ENCODE_IMAGES_OK")


if __name__ == "__main__":
    main()
