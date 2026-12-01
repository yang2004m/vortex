"""Infer every image under /root/autodl-tmp/all_data with D8 + 2B crops.

65 windows/image (medium 110/55 + large 176/88); five-fold D8 checkpoints are
ensembled.  Outputs one JPEG (boxes + score heatmap) and one JSON per image.
Resumable.  This is a qualitative whole-archive inference, not a new benchmark.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "embedding"))

from ecpr_utils.common import P, ensure_dirs, logger  # noqa: E402
from embedding.load_qwen_embedding import Qwen3VLEmbeddingEncoder  # noqa: E402
from models.d8 import D8Scorer  # noqa: E402
from data.candidates import topk_boxes  # noqa: E402

DATA = Path("/root/autodl-tmp/all_data")
OUT = ROOT / "predictions" / "all_images"
SIZES = [(110, 55, "medium"), (176, 88, "large")]
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def positions(length, size, stride):
    if size >= length:
        return [0]
    p = list(range(0, length - size + 1, stride))
    if p[-1] != length - size:
        p.append(length - size)
    return sorted(set(p))


def windows(w, h):
    out = []
    for size, stride, name in SIZES:
        if size > min(w, h):
            continue
        for y in positions(h, size, stride):
            for x in positions(w, size, stride):
                out.append((x, y, x + size, y + size, name))
    return out


def heatmap(boxes, scores, shape, factor=4):
    H, W = shape
    h, w = max(1, H // factor), max(1, W // factor)
    m = np.zeros((h, w), np.float32)
    s = np.asarray(scores, float)
    wt = np.exp((s - s.max()) / max(np.std(s), 1e-6))
    yy, xx = np.mgrid[0:h, 0:w]
    for b, ww in zip(boxes, wt):
        cx, cy = (b[0] + b[2]) / 2 / factor, (b[1] + b[3]) / 2 / factor
        sx = max((b[2] - b[0]) / factor * 0.30, 2.0)
        sy = max((b[3] - b[1]) / factor * 0.30, 2.0)
        m += ww * np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    m = m / max(m.max(), 1e-9)
    im = Image.fromarray((m * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    return np.asarray(im, np.float32) / 255.0


def render(img, boxes, scores, top_boxes, top_scores, out_path):
    arr = np.asarray(img.convert("RGB"), np.float32) / 255.0
    h = heatmap(boxes, scores, arr.shape[:2])
    cmap = np.array([[0, 0, 128], [0, 0, 255], [0, 255, 255], [0, 255, 0],
                     [255, 255, 0], [255, 128, 0], [255, 0, 0]], np.float32) / 255.0
    idx = np.clip((h * (len(cmap) - 1)).astype(int), 0, len(cmap) - 1)
    tint = cmap[idx]
    blend = np.clip(0.55 * arr + 0.45 * tint, 0, 1)
    out = Image.fromarray((blend * 255).astype(np.uint8))
    dr = ImageDraw.Draw(out)
    for rank, (b, s) in enumerate(zip(top_boxes, top_scores), 1):
        dr.rectangle([b[0], b[1], b[2], b[3]], outline=(255, 0, 0), width=3)
        dr.text((b[0] + 2, max(0, b[1] - 11)), f"#{rank} {s:.2f}", fill=(255, 255, 0))
    out.save(out_path, quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-images", type=int, default=8)
    ap.add_argument("--reverse", action="store_true")
    args = ap.parse_args()
    ensure_dirs()
    log = logger("infer_all", ROOT / "reports")
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in DATA.rglob("*") if p.suffix.lower() in EXTS)
    if args.reverse:
        files = list(reversed(files))
    if args.limit:
        files = files[: args.limit]
    log.info("images=%d", len(files))

    enc = Qwen3VLEmbeddingEncoder(
        model_name_or_path=str(P()["qwen_embedding"]), dtype="float16",
        default_instruction="Represent the user's input.", attn_implementation="sdpa")
    scorers = [D8Scorer(f, 0) for f in range(5)]
    log.info("encoder/load done")
    t0 = time.time()
    done = 0
    for k in range(0, len(files), args.batch_images):
        chunk = files[k:k + args.batch_images]
        records, crops, meta = [], [], []
        for f in chunk:
            rel = f.relative_to(DATA)
            outp = OUT / rel.with_suffix(".jpg")
            outp.parent.mkdir(parents=True, exist_ok=True)
            if outp.exists() and (outp.with_suffix(".json")).exists():
                done += 1
                continue
            try:
                img = Image.open(f).convert("RGB")
            except Exception as e:
                log.warning("skip %s: %s", f, e)
                continue
            ws = windows(img.width, img.height)
            boxes = np.array([[x0, y0, x1, y1] for x0, y0, x1, y1, _ in ws], float)
            for b in boxes:
                crops.append(img.crop((int(b[0]), int(b[1]), int(b[2]), int(b[3]))))
            records.append((f, rel, outp, img, boxes, len(crops) - len(boxes)))
            meta.append(len(boxes))
        if not crops:
            continue
        emb = enc.encode_images(crops, batch_size=16, kind="all_images", use_cache=False)
        off = 0
        for rec, n in zip(records, meta):
            f, rel, outp, img, boxes, _ = rec
            z = emb[off:off + n]; off += n
            s = np.mean([sc.score(z) for sc in scorers], axis=0)
            bx, sc = topk_boxes(boxes, s, k=5, iou=0.3)
            render(img, boxes, s, bx, sc, outp)
            json.dump({"image": str(rel), "width": img.width, "height": img.height,
                       "top5": [{"box": [float(x) for x in b], "score": float(v)} for b, v in zip(bx, sc)],
                       "n_windows": int(n)},
                      open(outp.with_suffix(".json"), "w", encoding="utf-8"), ensure_ascii=False)
            done += 1
        if (k // args.batch_images) % 10 == 0:
            el = time.time() - t0
            rate = done / max(el, 1e-9)
            log.info("done=%d/%d %.1f img/s eta=%.1f h", done, len(files), rate,
                     (len(files) - done) / max(rate, 1e-9) / 3600)
    log.info("INFER_ALL_DONE %d in %.1f min", done, (time.time() - t0) / 60)
    print("INFER_ALL_DONE", done)


if __name__ == "__main__":
    main()
