"""Encode the Set-B candidate windows with the official Qwen3-VL-Embedding-2B.

Set B = images from /root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/data that were never part of the 354-image audited
set, so their windows must be encoded once before any scheme can score them.
Window protocol is the one every project uses: scales 64 / 110 / 176 px, stride
= 50 % of the scale, grid positions clamped to the right/bottom border.

Writes
    data\\setB_windows_index.csv
    data\\setB_emb.npy            (float32, L2 normalised by the model itself)
    data\\setB_encode_report.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_io as C  # noqa: E402

ECPR_SRC = C.ROOT / "AuroraAlign-ECPR" / "src"
sys.path.insert(0, str(ECPR_SRC))
sys.path.insert(0, str(ECPR_SRC / "embedding"))

MODEL = str(C.ROOT / "Qwen3-VL-Embedding-2B")
OUT = C.WORK / "data"


def positions(length: int, size: int, stride: int):
    if size >= length:
        return [0]
    p = list(range(0, length - size + 1, stride))
    if p[-1] != length - size:
        p.append(length - size)
    return sorted(set(p))


def windows(w: int, h: int):
    out = []
    for s in C.SCALES:
        size = C.SCALE_PX[s]
        stride = size // 2
        if size > min(w, h):
            continue
        for y in positions(h, size, stride):
            for x in positions(w, size, stride):
                out.append((s, size, stride, x, y, x + size, y + size))
    return out


def main() -> None:
    import torch
    from load_qwen_embedding import Qwen3VLEmbeddingEncoder

    OUT.mkdir(parents=True, exist_ok=True)
    imgs = C.load_images("B")
    rows, crops, per_img = [], [], {}
    t0 = time.time()
    for _, r in imgs.iterrows():
        iid = str(r["image_id"])
        img = Image.open(r["path"]).convert("RGB")
        ws = windows(img.width, img.height)
        per_img[iid] = len(ws)
        for k, (s, size, stride, x0, y0, x1, y1) in enumerate(ws):
            rows.append({"image_id": iid, "patch_id": f"{iid}_{s}_{k:04d}", "scale": s,
                         "patch_size": size, "stride": stride,
                         "xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1,
                         "image_width": img.width, "image_height": img.height,
                         "path": r["path"]})
            crops.append(img.crop((x0, y0, x1, y1)))
    idx = pd.DataFrame(rows)
    print("images", len(imgs), "windows", len(idx), "per_image", per_img, flush=True)

    enc = Qwen3VLEmbeddingEncoder(model_name_or_path=MODEL, dtype="float16",
                                  default_instruction="Represent the user's input.",
                                  attn_implementation="sdpa")
    emb = enc.encode_images(crops, batch_size=4, kind="setB_windows", use_cache=False)
    print("encoded", emb.shape, "in", round(time.time() - t0, 1), "s", flush=True)
    assert len(emb) == len(idx)

    idx.to_csv(OUT / "setB_windows_index.csv", index=False, encoding="utf-8-sig")
    np.save(OUT / "setB_emb.npy", emb.astype(np.float32))
    report = {"model": MODEL, "n_images": len(imgs), "n_windows": int(len(idx)),
              "per_image": per_img, "shape": list(emb.shape),
              "seconds": round(time.time() - t0, 1), "env": enc.describe()}
    (OUT / "setB_encode_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SETB_ENCODE_DONE", flush=True)


if __name__ == "__main__":
    main()
