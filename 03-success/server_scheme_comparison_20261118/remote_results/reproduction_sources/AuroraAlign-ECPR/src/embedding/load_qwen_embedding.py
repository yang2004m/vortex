"""Qwen3-VL-Embedding loader / encoder.

The encoder *reuses the official* `scripts/qwen3_vl_embedding.py` shipped with
the Qwen3-VL-Embedding model repository (vendored verbatim as
``qwen3_vl_embedding_official.py``):  a custom ``Qwen3VLForEmbedding``
checkpoint class, the official chat-template formatting, the official
``min_pixels`` / ``max_pixels`` budget and last-token pooling + L2 norm.

Nothing about the model API is guessed: the wrapper only adds batch handling,
OOM back-off and on-disk caching of the produced float32 vectors.
"""
from __future__ import annotations

import hashlib
import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from utils import load_json, save_json, stable_key

LOG = logging.getLogger("qwen_embedding")

_OFFICIAL = Path(__file__).resolve().parent / "qwen3_vl_embedding_official.py"


def _import_official():
    spec = importlib.util.spec_from_file_location("qwen3_vl_embedding_official", _OFFICIAL)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["qwen3_vl_embedding_official"] = mod
    spec.loader.exec_module(mod)
    return mod


class EmbeddingCache:
    """Content-addressed cache for embedding matrices.

    The key is a sha256 over (model name, dtype, instruction, item payloads),
    so a cache hit is only possible when the exact same inputs and model were
    used.  Cached vectors are stored as float32 npy.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.npy"

    def has(self, key: str) -> bool:
        return self.path(key).exists()

    def get(self, key: str) -> Optional[np.ndarray]:
        p = self.path(key)
        return np.load(p) if p.exists() else None

    def put(self, key: str, arr: np.ndarray) -> None:
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, arr.astype(np.float32))


class Qwen3VLEmbeddingEncoder:
    """Thin, batching wrapper around the official Qwen3-VL-Embedding script."""

    def __init__(
        self,
        model_name_or_path: str,
        device: str = "cuda",
        dtype: str = "float16",
        default_instruction: str = "Represent the user's input.",
        max_length: int = 8192,
        min_pixels: int = 4096,
        max_pixels: int = 1843200,
        attn_implementation: str = "sdpa",
        cache_dir: Optional[str] = None,
        short_name: Optional[str] = None,
    ):
        import torch

        self.model_name_or_path = model_name_or_path
        self.short_name = short_name or Path(model_name_or_path).name
        self.dtype_name = dtype
        self.default_instruction = default_instruction
        self.max_length = max_length
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.device = device

        official = _import_official()
        self._official = official

        td = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
        LOG.info("loading %s (dtype=%s, attn=%s)", model_name_or_path, dtype, attn_implementation)
        self.embedder = official.Qwen3VLEmbedder(
            model_name_or_path=model_name_or_path,
            max_length=max_length,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            default_instruction=default_instruction,
            attn_implementation=attn_implementation,
            torch_dtype=td,
        )
        self.model = self.embedder.model
        self.processor = self.embedder.processor
        self.embed_dim: Optional[int] = None

        self.cache = EmbeddingCache(cache_dir) if cache_dir else None
        self.stats: Dict[str, Any] = {"calls": 0, "items_encoded": 0, "cache_hits": 0, "seconds": 0.0}

    # -- helpers ---------------------------------------------------------
    def _payload_key(self, payloads: Sequence[Dict[str, Any]], kind: str) -> str:
        compact = []
        for p in payloads:
            item = {k: p.get(k) for k in ("text", "image", "instruction")}
            if isinstance(item["image"], Image.Image):
                # hash raw pixels deterministically (no PYTHONHASHSEED dependence)
                arr = np.asarray(item["image"].convert("RGB"))
                item["image"] = "PIL:" + hashlib.sha256(arr.tobytes()).hexdigest()
            compact.append(item)
        return stable_key(
            {
                "model": self.model_name_or_path,
                "dtype": self.dtype_name,
                "kind": kind,
                "max_length": self.max_length,
                "min_pixels": self.min_pixels,
                "max_pixels": self.max_pixels,
                "items": compact,
            }
        )

    def _encode_batch(self, payloads: Sequence[Dict[str, Any]], batch_size: int) -> np.ndarray:
        import torch

        out: List[np.ndarray] = []
        i = 0
        bs = batch_size
        while i < len(payloads):
            chunk = list(payloads[i : i + bs])
            try:
                emb = self.embedder.process(chunk, normalize=True)
                arr = emb.detach().to(torch.float32).cpu().numpy()
                out.append(arr)
                if self.embed_dim is None:
                    self.embed_dim = int(arr.shape[1])
                i += len(chunk)
                torch.cuda.empty_cache()
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:  # pragma: no cover
                if "out of memory" in str(exc).lower() and bs > 1:
                    torch.cuda.empty_cache()
                    bs = max(1, bs // 2)
                    LOG.warning("CUDA OOM -> reducing batch size to %d", bs)
                    continue
                raise
        return np.concatenate(out, axis=0) if out else np.zeros((0, self.embed_dim or 0), np.float32)

    # -- public API ------------------------------------------------------
    def encode(
        self,
        payloads: Sequence[Dict[str, Any]],
        batch_size: int = 8,
        kind: str = "mixed",
        use_cache: bool = True,
        cache_key_extra: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Encode a list of payload dicts with keys ``text`` / ``image`` / ``instruction``."""
        import torch

        if not payloads:
            return np.zeros((0, self.embed_dim or 2048), np.float32)

        key = self._payload_key(payloads, kind)
        if cache_key_extra:
            key = stable_key({"base": key, "extra": cache_key_extra})
        if use_cache and self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None:
                self.stats["cache_hits"] += 1
                self.embed_dim = int(cached.shape[1])
                return cached

        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        t0 = __import__("time").perf_counter()
        arr = self._encode_batch(payloads, batch_size)
        dt = __import__("time").perf_counter() - t0
        self.stats["calls"] += 1
        self.stats["items_encoded"] += len(payloads)
        self.stats["seconds"] += dt
        if use_cache and self.cache is not None:
            self.cache.put(key, arr)
        return arr

    def encode_texts(
        self,
        texts: Sequence[str],
        instruction: Optional[str] = None,
        batch_size: int = 8,
        kind: str = "text",
        use_cache: bool = True,
    ) -> np.ndarray:
        instr = instruction or self.default_instruction
        payloads = [{"text": t, "instruction": instr} for t in texts]
        return self.encode(payloads, batch_size=batch_size, kind=kind, use_cache=use_cache)

    def encode_images(
        self,
        images: Sequence[Image.Image],
        instruction: Optional[str] = None,
        batch_size: int = 4,
        kind: str = "image",
        use_cache: bool = True,
    ) -> np.ndarray:
        """Image-only embedding (official 'Represent the user's input.' prompt,
        i.e. the same symmetric retrieval mode used for the text library)."""
        instr = instruction or self.default_instruction
        payloads = [{"image": im, "instruction": instr} for im in images]
        return self.encode(payloads, batch_size=batch_size, kind=kind, use_cache=use_cache)

    def describe(self) -> Dict[str, Any]:
        import torch

        info = {
            "model": self.model_name_or_path,
            "short_name": self.short_name,
            "dtype": self.dtype_name,
            "embed_dim": self.embed_dim,
            "instruction": self.default_instruction,
            "min_pixels": self.min_pixels,
            "max_pixels": self.max_pixels,
            "max_length": self.max_length,
            "device": self.device,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        }
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_total_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 3)
            info["peak_gpu_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
        info["n_parameters"] = int(sum(p.numel() for p in self.model.parameters()))
        return info

