"""官方 Qwen3-VL-Embedding 封装的适配器（方案 V1 §3）。

为什么不能直接 ``process()`` 了事：
- 官方 ``_preprocess_inputs`` 在视觉处理异常时会**静默把输入换成 'NULL'**，
  返回的向量形状完全正常，无法从输出反推；
- 因此本适配器自己调用一次 ``_preprocess_inputs``，显式检查
  ``pixel_values`` / ``image_grid_thw`` 是否存在且行数匹配，再走 ``forward``。

输出统一为 FP32、L2 归一化、形状 (N, 2048)，并做有限性与零范数校验。
"""

from __future__ import annotations

import importlib.util
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

DEFAULT_INSTRUCTION = "Represent the visible morphology of an auroral structure for image-text retrieval."
EXPECTED_DIM = 2048


class EncoderFailure(RuntimeError):
    """真实编码失败（含 NULL 回退、维度不符、数值异常）。"""


def load_official_wrapper(wrapper_path: str | Path):
    """从模型仓库内按固定文件加载官方封装，返回模块对象。"""
    path = Path(wrapper_path)
    if not path.exists():
        raise EncoderFailure(f"官方封装不存在: {path}")
    spec = importlib.util.spec_from_file_location("qwen3_vl_embedding_official", path)
    if spec is None or spec.loader is None:
        raise EncoderFailure(f"无法加载官方封装: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@dataclass
class QwenEmbeddingAdapter:
    """把官方 Qwen3VLEmbedder 包装成项目内的 Encoder 协议。"""

    model_dir: str
    wrapper_path: str
    instruction: str = DEFAULT_INSTRUCTION
    max_pixels: int = 512 * 32 * 32
    min_pixels: int = 4 * 32 * 32
    # RTX 2060 是 Turing(SM7.5)，没有原生 bf16 张量核心：实测 bf16 14.6 s/次、
    # fp16 0.16 s/次（差 90 倍）。同图跨精度余弦差 0.0032，可接受但必须记账。
    # dtype 已进缓存键，bf16 与 fp16 的向量不会混用。
    dtype: str = "float16"
    device: str = "cuda"
    dim: int = EXPECTED_DIM

    _embedder: object = None
    _torch: object = None
    load_seconds: float = 0.0
    n_forward_calls: int = 0
    n_images: int = 0
    n_texts: int = 0

    # ---------- 生命周期 ----------
    def load(self) -> "QwenEmbeddingAdapter":
        import torch

        if not torch.cuda.is_available():
            raise EncoderFailure("CUDA 不可用，本适配器只支持 GPU 运行")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise EncoderFailure("要求 cuda 但不可用")

        wrapper = load_official_wrapper(self.wrapper_path)
        cls = getattr(wrapper, "Qwen3VLEmbedder", None)
        if cls is None:
            raise EncoderFailure("官方封装里找不到 Qwen3VLEmbedder")

        dtype = getattr(torch, self.dtype)
        t0 = time.time()
        try:
            embedder = cls(
                model_name_or_path=str(self.model_dir),
                max_pixels=int(self.max_pixels),
                min_pixels=int(self.min_pixels),
                default_instruction=self.instruction,
                torch_dtype=dtype,
            )
        except TypeError:
            # 新版 transformers 用 dtype= 取代 torch_dtype=
            embedder = cls(
                model_name_or_path=str(self.model_dir),
                max_pixels=int(self.max_pixels),
                min_pixels=int(self.min_pixels),
                default_instruction=self.instruction,
                dtype=dtype,
            )
        self.load_seconds = time.time() - t0
        self._embedder = embedder
        self._torch = torch

        model = embedder.model
        if not torch.cuda.is_available() or str(model.device.type) != "cuda":
            raise EncoderFailure(f"模型不在 GPU 上: {model.device}")
        self.dim = int(model.config.text_config.hidden_size)
        if self.dim != EXPECTED_DIM:
            raise EncoderFailure(f"输出维度 {self.dim} != 期望 {EXPECTED_DIM}")
        return self

    # ---------- 内部 ----------
    def _ensure_loaded(self) -> None:
        if self._embedder is None:
            self.load()

    def _conversations(self, items: Sequence[Dict[str, object]]) -> List[List[Dict]]:
        return [
            self._embedder.format_model_input(
                text=it.get("text"),
                image=it.get("image"),
                instruction=it.get("instruction"),
            )
            for it in items
        ]

    def _encode(self, items: Sequence[Dict[str, object]], kind: str) -> np.ndarray:
        """显式检查视觉输入后前向；任何异常一律抛 EncoderFailure。"""
        self._ensure_loaded()
        torch = self._torch
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)

        conversations = self._conversations(items)
        try:
            processed = self._embedder._preprocess_inputs(conversations)
        except Exception as exc:  # 官方封装内部的回退路径
            raise EncoderFailure(f"{kind}: 预处理失败 {type(exc).__name__}: {exc}") from exc

        if kind == "image":
            pixel_values = processed.get("pixel_values")
            grid = processed.get("image_grid_thw")
            n_items = len(items)
            if pixel_values is None:
                raise EncoderFailure("视觉输入被判为 NULL：pixel_values 缺失，拒绝当图片结果")
            if grid is None:
                raise EncoderFailure("image_grid_thw 缺失，无法确认实际视觉网格")
            if int(grid.shape[0]) != n_items:
                raise EncoderFailure(f"视觉网格行数 {int(grid.shape[0])} != 输入数 {n_items}")

        try:
            with torch.inference_mode():
                processed = {k: v.to(self._embedder.model.device) for k, v in processed.items()}
                out = self._embedder.forward(processed)
                hidden = out["last_hidden_state"]
                mask = out["attention_mask"]
                pooled = self._embedder._pooling_last(hidden, mask)
        except Exception as exc:
            raise EncoderFailure(f"{kind}: 前向失败 {type(exc).__name__}: {exc}") from exc

        self.n_forward_calls += 1
        arr = pooled.detach().to(torch.float32).cpu().numpy()
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise EncoderFailure(f"{kind}: 输出形状异常 {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise EncoderFailure(f"{kind}: 输出含 NaN/Inf")
        norms = np.linalg.norm(arr, axis=1)
        if float(norms.min()) <= 1e-6:
            raise EncoderFailure(f"{kind}: 存在零范数输出")
        arr = (arr / norms[:, None]).astype(np.float32)
        return arr

    # ---------- Encoder 协议 ----------
    def embed_images(self, crops: Sequence) -> np.ndarray:
        items = [{"image": c, "instruction": self.instruction} for c in crops]
        out = self._encode(items, "image")
        self.n_images += len(crops)
        return out

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        items = [{"text": t, "instruction": self.instruction} for t in texts]
        out = self._encode(items, "text")
        self.n_texts += len(texts)
        return out

    def stats(self) -> Dict[str, object]:
        return {
            "dim": self.dim,
            "dtype": self.dtype,
            "max_pixels": self.max_pixels,
            "min_pixels": self.min_pixels,
            "instruction": self.instruction,
            "load_seconds": round(self.load_seconds, 2),
            "forward_calls": self.n_forward_calls,
            "n_images": self.n_images,
            "n_texts": self.n_texts,
        }
