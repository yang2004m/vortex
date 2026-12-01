"""缓存键与预处理指纹（方案 §7）。

缓存键必须随原图字节、EXIF 处理版本、裁剪坐标、预处理配置、模型 revision/权重、
官方封装、instruction、维度与精度变化而变化；不得只按文件名缓存。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence

CACHE_SCHEMA = "qwen3vl-emb-cache-v1"


def _canonical(obj: Any) -> str:
    """稳定序列化：键排序、紧凑分隔符、UTF-8 交由调用方编码。"""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class PreprocessConfig:
    """预处理指纹：任何影响像素输入的参数都必须在此登记。"""

    exif_version: str = "exif-transpose-v1"
    color_mode: str = "RGB"
    max_pixels: int = 1800 * 32 * 32
    min_pixels: int = 4 * 32 * 32
    do_resize: bool = False
    resize_mode: str = "processor"
    clahe: bool = False
    per_crop_histeq: bool = False
    sharpen: bool = False
    pad_to_square: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "exif_version": self.exif_version,
            "color_mode": self.color_mode,
            "max_pixels": self.max_pixels,
            "min_pixels": self.min_pixels,
            "do_resize": self.do_resize,
            "resize_mode": self.resize_mode,
            "clahe": self.clahe,
            "per_crop_histeq": self.per_crop_histeq,
            "sharpen": self.sharpen,
            "pad_to_square": self.pad_to_square,
        }

    def sha256(self) -> str:
        return sha256_text(_canonical(self.as_dict()))


@dataclass(frozen=True)
class ModelStamp:
    model_id: str
    revision: str
    weights_sha256: str
    wrapper_sha256: str
    instruction: str
    embedding_dim: int = 2048
    dtype: str = "bfloat16"
    pooling: str = "last_valid_token"
    normalize: bool = True

    def as_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "weights_sha256": self.weights_sha256,
            "wrapper_sha256": self.wrapper_sha256,
            "instruction": self.instruction,
            "embedding_dim": self.embedding_dim,
            "dtype": self.dtype,
            "pooling": self.pooling,
            "normalize": self.normalize,
        }


@dataclass(frozen=True)
class RegionCacheKey:
    image_sha256: str
    crop_xyxy_int: Sequence[int]
    preprocess: PreprocessConfig
    model: ModelStamp
    schema: str = CACHE_SCHEMA

    def payload(self) -> Dict[str, Any]:
        if len(self.crop_xyxy_int) != 4:
            raise ValueError(f"裁剪坐标需要 4 个整数: {self.crop_xyxy_int!r}")
        crop = [int(v) for v in self.crop_xyxy_int]
        return {
            "schema": self.schema,
            "kind": "region",
            "image_sha256": self.image_sha256,
            "crop_xyxy_int": crop,
            "preprocess_sha256": self.preprocess.sha256(),
            "model": self.model.as_dict(),
        }

    def sha256(self) -> str:
        return sha256_text(_canonical(self.payload()))


@dataclass(frozen=True)
class TextCacheKey:
    text: str
    model: ModelStamp
    tokenizer_revision: str
    chat_template_sha256: str
    schema: str = CACHE_SCHEMA

    def payload(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "kind": "text",
            "text": self.text,
            "model": self.model.as_dict(),
            "tokenizer_revision": self.tokenizer_revision,
            "chat_template_sha256": self.chat_template_sha256,
        }

    def sha256(self) -> str:
        return sha256_text(_canonical(self.payload()))


def require_matching_stamp(expected: ModelStamp, actual: ModelStamp) -> None:
    """配置不符缓存必须拒用（方案 §15）。"""
    if expected.as_dict() != actual.as_dict():
        diff = {k: (expected.as_dict().get(k), actual.as_dict().get(k)) for k in expected.as_dict() if expected.as_dict().get(k) != actual.as_dict().get(k)}
        raise ValueError(f"模型/文本戳不一致，拒绝复用缓存: {diff}")
