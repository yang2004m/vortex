"""编码器接口与确定性桩实现（方案 §7）。

真实适配器（官方 ``Qwen3VLEmbedder``）只需实现同一个 ``Encoder`` 协议，
因此 L0/L1 的坐标、缓存与评价测试完全不需要 torch。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np
from PIL import Image

from .scoring import check_embedding_matrix, l2_normalize_fp32


class Encoder(Protocol):
    """完整图像/文本编码路径的最小接口。"""

    dim: int

    def embed_images(self, crops: Sequence[Image.Image]) -> np.ndarray: ...

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray: ...


class StubEncoder:
    """确定性假编码器：同一输入永远得到同一单位向量。

    只用于验证流水线不变量（缓存复用、顺序无关、重跑一致），
    不产生任何语义相似度，禁止用于任何科学结论。
    """

    def __init__(self, dim: int = 2048) -> None:
        self.dim = dim
        self.image_calls: List[int] = []
        self.text_calls: List[int] = []

    def _vec(self, payload: bytes) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(self.dim).astype(np.float32)
        return l2_normalize_fp32(v)[0]

    @staticmethod
    def image_payload(img: Image.Image) -> bytes:
        return hashlib.sha256(
            img.tobytes() + b"|" + f"{img.mode}:{img.size[0]}x{img.size[1]}".encode()
        ).digest()

    def embed_images(self, crops: Sequence[Image.Image]) -> np.ndarray:
        self.image_calls.append(len(crops))
        if not crops:
            return np.zeros((0, self.dim), dtype=np.float32)
        rows = [self._vec(self.image_payload(c)) for c in crops]
        return check_embedding_matrix(np.stack(rows, axis=0), self.dim, "stub-image")

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        self.text_calls.append(len(texts))
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        rows = [self._vec(t.encode("utf-8")) for t in texts]
        return check_embedding_matrix(np.stack(rows, axis=0), self.dim, "stub-text")


@dataclass
class EmbeddingStore:
    """按缓存键保存行向量，统计真实前向次数与命中次数（方案 §7 可追溯性）。"""

    dim: int
    rows: Dict[str, np.ndarray] = field(default_factory=dict)
    forward_calls: int = 0
    cache_hits: int = 0

    def get(self, key: str) -> Optional[np.ndarray]:
        vec = self.rows.get(key)
        if vec is not None:
            self.cache_hits += 1
        return vec

    def put(self, key: str, vec: np.ndarray) -> None:
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.shape[0] != self.dim:
            raise ValueError(f"向量维度 {arr.shape[0]} != {self.dim}")
        if key in self.rows:
            raise ValueError(f"缓存键重复写入: {key}")
        self.rows[key] = arr

    def get_or_compute(
        self,
        keys: Sequence[str],
        payloads: Sequence[object],
        compute: Callable[[Sequence[object]], np.ndarray],
    ) -> np.ndarray:
        """缺失项一次性批量前向；已存在项直接复用，不重复计算。

        同一批里重复出现的缓存键只会前向一次（不同候选可能裁出同一整数区域）。
        """
        if len(keys) != len(payloads):
            raise ValueError("keys 与 payloads 长度不一致")
        out = np.zeros((len(keys), self.dim), dtype=np.float32)
        missing_keys: List[str] = []
        missing_payloads: List[object] = []
        slot: Dict[str, int] = {}

        for i, key in enumerate(keys):
            vec = self.get(key)
            if vec is not None:
                out[i] = vec
                continue
            pos = slot.get(key)
            if pos is None:
                slot[key] = len(missing_keys)
                missing_keys.append(key)
                missing_payloads.append(payloads[i])

        if missing_payloads:
            self.forward_calls += 1
            new = check_embedding_matrix(compute(missing_payloads), self.dim, "compute")
            if new.shape[0] != len(missing_payloads):
                raise ValueError("编码器返回行数与输入不一致")
            for pos, key in enumerate(missing_keys):
                self.put(key, new[pos])
            for i, key in enumerate(keys):
                if key in slot:
                    out[i] = new[slot[key]]
        return out

    def as_dict(self) -> Dict[str, object]:
        return {
            "dim": self.dim,
            "n_rows": len(self.rows),
            "forward_calls": self.forward_calls,
            "cache_hits": self.cache_hits,
        }
