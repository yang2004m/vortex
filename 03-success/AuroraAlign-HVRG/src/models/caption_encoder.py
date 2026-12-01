"""Caption encoding helpers with explicit cache metadata."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from hvrg_utils.common import P, l2, save_json
from models.embedding_wrapper import EmbeddingWrapper


def encode_and_cache(texts: List[str], ids: List[str], name: str) -> Dict:
    p = P()
    w = EmbeddingWrapper.get()
    e = w.encode_texts(texts)
    out = p["out_caption_emb"] / f"{name}.npz"
    np.savez_compressed(out, ids=np.array(ids, dtype=object), emb=e)
    meta = {"name": name, "n": len(ids), "dim": int(e.shape[1]),
            "norm_mean": float(np.linalg.norm(e, axis=1).mean()),
            "encoder": w.describe()}
    save_json(p["out_caption_emb"] / f"{name}_meta.json", meta)
    return meta
