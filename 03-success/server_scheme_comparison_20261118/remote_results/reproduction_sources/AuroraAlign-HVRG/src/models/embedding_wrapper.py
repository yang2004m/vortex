"""Frozen Qwen3-VL-Embedding-2B text encoder wrapper."""
from __future__ import annotations

import sys
from typing import Dict, List, Optional

import numpy as np

from hvrg_utils.common import P, load_config, l2


class EmbeddingWrapper:
    _instance: Optional["EmbeddingWrapper"] = None

    def __init__(self):
        cfg = load_config("qwen_embedding")["model"]
        p = P()
        src = str(p["qwen_src"])
        if src not in sys.path:
            sys.path.insert(0, src)
        from load_qwen_embedding import Qwen3VLEmbeddingEncoder  # type: ignore
        self.cfg = cfg
        self.encoder = Qwen3VLEmbeddingEncoder(
            model_name_or_path=str(p["qwen_embedding"]),
            dtype=cfg["dtype"], default_instruction=cfg["instruction"],
            max_length=int(cfg["max_length"]), min_pixels=int(cfg["min_pixels"]),
            max_pixels=int(cfg["max_pixels"]), attn_implementation="sdpa",
            cache_dir=str(p["out_caption_emb"] / "qwen_cache"),
            short_name=cfg["name"])
        self.batch = int(cfg["batch_size"])

    @classmethod
    def get(cls) -> "EmbeddingWrapper":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def encode_texts(self, texts: List[str], batch_size: Optional[int] = None) -> np.ndarray:
        e = self.encoder.encode_texts(list(texts), batch_size=batch_size or self.batch,
                                      kind="hvrg_caption", use_cache=False)
        return l2(np.asarray(e, dtype=np.float32))

    def describe(self) -> Dict:
        import transformers
        return {"model": str(self.encoder.model_name_or_path),
                "dim": int(self.encoder.embed_dim or 2048),
                "dtype": self.encoder.dtype_name,
                "instruction": self.encoder.default_instruction,
                "min_pixels": self.encoder.min_pixels,
                "max_pixels": self.encoder.max_pixels,
                "max_length": self.cfg["max_length"],
                "batch_size": self.batch,
                "transformers_version": transformers.__version__,
                "normalization": "L2 after official local encoder text extraction",
                "revision": self.cfg.get("revision", "local checkpoint; upstream revision not verified"),
                "weight_sha256": self.cfg.get("weight_sha256", {})}
