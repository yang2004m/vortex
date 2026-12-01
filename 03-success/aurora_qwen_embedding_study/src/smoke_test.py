"""Smoke test: verify the official Qwen3-VL-Embedding API on this machine.

Loads the model, encodes 1 full ASI image, 1 small patch, 2 texts and prints
dimensions + cosine similarities.  Fails loudly if anything is wrong.
"""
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
log = setup_logging("smoke_test", cfg["paths"]["reports"])

enc = Qwen3VLEmbeddingEncoder(
    model_name_or_path=cfg["model"]["name_or_path"],
    dtype=cfg["model"]["dtype"],
    default_instruction=cfg["model"]["default_instruction"],
    max_length=cfg["model"]["max_length"],
    min_pixels=cfg["model"]["min_pixels"],
    max_pixels=cfg["model"]["max_pixels"],
    attn_implementation=cfg["model"]["attn_implementation"],
    cache_dir=cfg["paths"]["emb_text"],
    short_name=cfg["model"]["short_name"],
)

ann = json.load(open(cfg["paths"]["annotations_json"], encoding="utf-8"))["images"][:4]
img_path = Path(cfg["paths"]["annotated_dir"]) / ann[0]["image"]
log.info("image: %s", img_path)
t0 = time.perf_counter()
img = load_asi_image(img_path, to_rgb=True)
crop = crop_xyxy(img, ann[0]["box_xyxy"])
log.info("loaded %s, crop %s", img.size, crop.size)

texts = [
    "A localized auroral vortex with a clearly visible spiral or curled structure.",
    "A non-vortical auroral arc with no localized spiral or winding structure.",
]
e_txt = enc.encode_texts(texts, batch_size=2, use_cache=False)
log.info("text emb %s dtype=%s", e_txt.shape, e_txt.dtype)
e_img_full = enc.encode_images([img], batch_size=1, kind="smoke", use_cache=False)
e_patch = enc.encode_images([img.crop((0, 0, 64, 64))], batch_size=1, kind="smoke", use_cache=False)
log.info("full emb %s ; patch emb %s", e_img_full.shape, e_patch.shape)

S = np.array([[float(a @ b) for b in e_txt] for a in np.vstack([e_img_full, e_patch])])
log.info("cosine matrix (rows=[full,patch64], cols=[pos,neg]):\n%s", np.round(S, 4))
log.info("norms full=%s txt=%s", np.linalg.norm(e_img_full, axis=1), np.linalg.norm(e_txt, axis=1))

import torch

log.info("peak GPU allocated: %.3f GB", torch.cuda.max_memory_allocated() / 1e9)
info = enc.describe()
print(json.dumps(info, indent=2))
Path(cfg["paths"]["reports"]).mkdir(parents=True, exist_ok=True)
json.dump(info | {"smoke_time_s": time.perf_counter() - t0}, open(Path(cfg["paths"]["reports"]) / "model_smoke_test.json", "w"), indent=2)
print("SMOKE_TEST_OK")
