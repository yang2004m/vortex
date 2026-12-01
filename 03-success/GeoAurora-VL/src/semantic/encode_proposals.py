"""Encode the geometry-guided proposals with the frozen Qwen3-VL-Embedding.

Only the *new* candidate boxes are encoded; the fixed sliding-window embeddings
come from the previous study's cache and are not recomputed.

Usage: python src/semantic/encode_proposals.py [--limit N]
Output: results/phase4_proposals/proposal_embeddings.npy + _index.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from common import load_config, save_csv, setup_logging  # noqa: E402
from semantic.qwen_encoder import crop_images, get_encoder  # noqa: E402

OUT = ROOT / "results" / "phase4_proposals"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    cfg = load_config("baseline.yaml")
    log = setup_logging("encode_proposals", cfg["paths"]["out_reports"])

    props = pd.read_csv(OUT / "proposals_geometry.csv")
    if args.limit:
        props = props.head(args.limit)
    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    neg = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")
    paths = dict(zip(ann["image_id"], ann["path"]))
    paths.update(dict(zip(neg["image_id"], neg["path"])))
    props["image_path"] = props["image_id"].map(paths)
    missing = props["image_path"].isna().sum()
    if missing:
        log.warning("%d proposals without image path -> dropped", missing)
        props = props.dropna(subset=["image_path"])

    enc = get_encoder(cfg)
    log.info("encoding %d proposal crops", len(props))
    t0 = time.perf_counter()
    embs = []
    for i in range(0, len(props), args.batch * 10):
        chunk = props.iloc[i:i + args.batch * 10]
        imgs = crop_images(chunk["image_path"].tolist(),
                           chunk[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float))
        e = enc.encode_images(imgs, batch_size=args.batch, kind="geo_proposal")
        embs.append(e)
        if (i // (args.batch * 10)) % 5 == 0:
            el = time.perf_counter() - t0
            log.info("%d/%d  %.1f crops/s", min(i + len(chunk), len(props)), len(props),
                     min(i + len(chunk), len(props)) / max(el, 1e-6))
    emb = np.vstack(embs).astype(np.float32)
    np.save(OUT / "proposal_embeddings.npy", emb)
    save_csv(OUT / "proposal_embeddings_index.csv",
             props[["image_id", "proposal_id", "xmin", "ymin", "xmax", "ymax", "score",
                    "winding", "coverage", "snr", "source", "split"]].to_dict("records"))
    log.info("saved %s in %.1f s", emb.shape, time.perf_counter() - t0)
    print("ENCODE_PROPOSALS_OK")


if __name__ == "__main__":
    main()
