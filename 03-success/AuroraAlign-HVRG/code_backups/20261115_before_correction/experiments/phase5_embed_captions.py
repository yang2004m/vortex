"""Encode all cached captions with the frozen Embedding-2B model."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hvrg_utils.common import P, ensure_dirs, logger, save_json  # noqa: E402
from models.embedding_wrapper import EmbeddingWrapper  # noqa: E402

OUT = ROOT / "results" / "phase5"


def main() -> None:
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger("phase5_embed_captions", p["out_reports"])
    t0 = time.time()
    w = EmbeddingWrapper.get()
    meta = {"encoder": w.describe()}
    # global
    G = pd.read_csv(p["out_global"] / "global_captions.csv")
    texts = G["global_description"].fillna("").tolist()
    eg = w.encode_texts([t if t else "empty" for t in texts])
    np.savez_compressed(p["out_caption_emb"] / "global_emb.npz",
                        ids=G["image_id"].astype(str).to_numpy(), emb=eg)
    meta["global"] = {"n": len(G), "dim": int(eg.shape[1]),
                      "norm_mean": float(np.linalg.norm(eg, axis=1).mean())}
    # patch by condition
    W = pd.read_csv(p["out_patch"] / "patch_captions.csv")
    for cond in ["L", "C", "H"]:
        sub = W[W.condition == cond]
        if len(sub) == 0:
            continue
        texts = sub["local_description"].fillna("").tolist()
        e = w.encode_texts([t if t else "empty" for t in texts])
        np.savez_compressed(p["out_caption_emb"] / f"patch_{cond}_emb.npz",
                            keys=sub["key"].astype(str).to_numpy(),
                            image_id=sub["image_id"].astype(str).to_numpy(),
                            proposal_id=sub["proposal_id"].astype(str).to_numpy(),
                            emb=e)
        meta[cond] = {"n": len(sub), "dim": int(e.shape[1]),
                      "norm_mean": float(np.linalg.norm(e, axis=1).mean())}
        log.info("%s: %d", cond, len(sub))
    meta["total_seconds"] = round(time.time() - t0, 1)
    save_json(p["out_caption_emb"] / "meta.json", meta)
    print("EMBED_CAPTIONS_OK")


if __name__ == "__main__":
    main()
