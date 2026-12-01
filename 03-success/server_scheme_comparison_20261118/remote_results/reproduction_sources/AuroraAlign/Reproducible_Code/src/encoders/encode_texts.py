"""Encode the AuroraAlign text banks and counterfactual pairs with the frozen Qwen.

Only ~120 short texts are encoded (a few seconds); all image-side embeddings are
reused from cache and never recomputed.

Outputs (data/cached_embeddings/texts/)
    T0_pos.npy, T0_neg.npy, T1_*, T2_*, T3_*, T3b_*
    counterfactual.npy (+ index csv), rephrasings.npy
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path("/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/GeoAurora-VL-v2/src")))

from core import all_cfg, logger, paths  # noqa: E402

OUT = ROOT / "data" / "cached_embeddings" / "texts"


def get_encoder(cfg):
    from semantic.qwen_encoder import get_encoder as _get  # v2 wrapper around the official script

    enc_cfg = {
        "project": {"baseline_project": cfg["data"]["project"]["upstream_v1"]},
        "paths": {"cache": str(ROOT / "data" / "cached_embeddings" / "qwen_cache")},
        "model": {"name_or_path": cfg["model"]["model"]["name_or_path"],
                  "dtype": "float16",
                  "short_name": cfg["model"]["model"]["encoder"]},
    }
    return _get(enc_cfg)


def main() -> None:
    cfg = all_cfg()
    log = logger("encode_texts", paths(cfg)["reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    banks = json.loads((ROOT / "data/texts/text_banks.json").read_text(encoding="utf-8"))
    enc = get_encoder(cfg)

    texts, keys = [], []
    for name, b in banks.items():
        for pol in ("positives", "negatives"):
            e = enc.encode_texts(b[pol], batch_size=16, kind=f"aurora_{name}_{pol}")
            np.save(OUT / f"{name}_{'pos' if pol == 'positives' else 'neg'}.npy", e.astype(np.float32))
            log.info("%s %s: %s", name, pol, e.shape)
    # counterfactual pairs + rephrasings
    cf = pd.read_csv(ROOT / "data/texts/counterfactual_pairs.csv")
    cf_texts = []
    for _, r in cf.iterrows():
        cf_texts += [r["winding_text"], r["control_text"]]
    e = enc.encode_texts(cf_texts, batch_size=16, kind="aurora_cf")
    np.save(OUT / "counterfactual.npy", e.astype(np.float32))
    pd.DataFrame({"row": np.arange(len(cf_texts)),
                  "pair_id": np.repeat(cf["pair_id"].to_numpy(), 2),
                  "side": np.tile(["winding", "control"], len(cf)),
                  "text": cf_texts}).to_csv(OUT / "counterfactual_index.csv", index=False, encoding="utf-8-sig")
    rp = pd.read_csv(ROOT / "data/texts/rephrasings.csv")
    e = enc.encode_texts(rp["text"].tolist(), batch_size=16, kind="aurora_rephrase")
    np.save(OUT / "rephrasings.npy", e.astype(np.float32))
    log.info("text encodings written to %s", OUT)
    print("ENCODE_TEXTS_OK")


if __name__ == "__main__":
    main()
