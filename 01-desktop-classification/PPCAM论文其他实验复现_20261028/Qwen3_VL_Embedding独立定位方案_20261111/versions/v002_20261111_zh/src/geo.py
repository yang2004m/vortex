"""坐标、EXIF 与上下文裁剪（方案 §6.1、§15 坐标闭环）。

约定：所有输出框使用原图连续坐标 ``xyxy=[x1,y1,x2,y2]``，
左上包含、右下排除，满足 ``0<=x1<x2<=W``、``0<=y1<y2<=H``。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps

Box = Tuple[int, int, int, int]
FloatBox = Tuple[float, float, float, float]

EXIF_VERSION = "exif-transpose-v1"


class BoxError(ValueError):
    """坐标不满足本项目的 xyxy 约束。"""


def validate_box(box: Sequence[float], width: int, height: int) -> Box:
    """严格校验并返回整数框；不夹紧、不修正，非法即失败。"""
    if len(box) != 4:
        raise BoxError(f"box 需要 4 个数值，实际 {box!r}")
    vals = tuple(float(v) for v in box)
    if not all(math.isfinite(v) for v in vals):
        raise BoxError(f"box 含非有限值: {box!r}")
    x1, y1, x2, y2 = vals
    if not (0.0 <= x1 < x2 <= float(width)):
        raise BoxError(f"x 区间非法: {box!r} (W={width})")
    if not (0.0 <= y1 < y2 <= float(height)):
        raise BoxError(f"y 区间非法: {box!r} (H={height})")
    ints = tuple(int(v) for v in vals)
    if any(float(i) != v for i, v in zip(ints, vals)):
        raise BoxError(f"输出框必须为整数坐标: {box!r}")
    return ints  # type: ignore[return-value]


def is_valid_box(box: Sequence[float], width: int, height: int) -> bool:
    try:
        validate_box(box, width, height)
        return True
    except BoxError:
        return False


def clamp_box_float(
    box: Sequence[float], width: int, height: int
) -> FloatBox:
    """夹到图像内部；框完全出界时返回零面积框（由调用方判定无效）。"""
    x1, y1, x2, y2 = (float(v) for v in box)
    x1 = min(max(x1, 0.0), float(width))
    x2 = min(max(x2, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    y2 = min(max(y2, 0.0), float(height))
    return (x1, y1, x2, y2)


def expand_context(
    box: Sequence[float], width: int, height: int, factor: float = 1.10
) -> FloatBox:
    """保持中心，宽高各乘 factor，再裁到原图边界（方案 §6.1）。"""
    if factor <= 0:
        raise ValueError(f"factor 必须为正，得到 {factor}")
    x1, y1, x2, y2 = (float(v) for v in box)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    w, h = (x2 - x1) * factor, (y2 - y1) * factor
    return clamp_box_float((cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0), width, height)


def to_crop_int(box: Sequence[float], width: int, height: int) -> Box:
    """浮点框转整数裁剪框：左上 floor、右下 ceil，再夹紧（方案 §6.1）。"""
    x1, y1, x2, y2 = (float(v) for v in box)
    ix1 = max(0, min(int(math.floor(x1)), width))
    iy1 = max(0, min(int(math.floor(y1)), height))
    ix2 = max(0, min(int(math.ceil(x2)), width))
    iy2 = max(0, min(int(math.ceil(y2)), height))
    if not (ix1 < ix2 and iy1 < iy2):
        raise BoxError(f"裁剪框退化为零面积: {box!r} -> {(ix1, iy1, ix2, iy2)}")
    return (ix1, iy1, ix2, iy2)


def crop(image: Image.Image, box: Sequence[int]) -> Image.Image:
    """按整数 xyxy 裁剪；右下排除由 PIL 语义天然满足。"""
    width, height = image.size
    x1, y1, x2, y2 = validate_box(box, width, height)
    return image.crop((x1, y1, x2, y2))


def area(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = (float(v) for v in box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """标准 IoU；任框零面积返回 0.0。"""
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = area(a) + area(b) - inter
    return float(inter / union) if union > 0 else 0.0


def iou_matrix(preds: Sequence[Sequence[float]], gts: Sequence[Sequence[float]]) -> np.ndarray:
    """(P,G) 的 IoU 矩阵，纯向量化，便于配对测试。"""
    if not preds or not gts:
        return np.zeros((len(preds), len(gts)), dtype=np.float64)
    p = np.asarray(preds, dtype=np.float64)
    g = np.asarray(gts, dtype=np.float64)
    ix1 = np.maximum(p[:, None, 0], g[None, :, 0])
    iy1 = np.maximum(p[:, None, 1], g[None, :, 1])
    ix2 = np.minimum(p[:, None, 2], g[None, :, 2])
    iy2 = np.minimum(p[:, None, 3], g[None, :, 3])
    iw = np.clip(ix2 - ix1, 0, None)
    ih = np.clip(iy2 - iy1, 0, None)
    inter = iw * ih
    ap = np.clip(p[:, 2] - p[:, 0], 0, None) * np.clip(p[:, 3] - p[:, 1], 0, None)
    ag = np.clip(g[:, 2] - g[:, 0], 0, None) * np.clip(g[:, 3] - g[:, 1], 0, None)
    union = ap[:, None] + ag[None, :] - inter
    out = np.zeros_like(inter)
    np.divide(inter, union, out=out, where=union > 0)
    return out


@dataclass(frozen=True)
class ExifInfo:
    orientation_raw: int
    size_before: Tuple[int, int]
    size_after: Tuple[int, int]
    transposed: bool
    version: str = EXIF_VERSION

    def as_dict(self) -> Dict[str, Any]:
        return {
            "orientation_raw": self.orientation_raw,
            "size_before": list(self.size_before),
            "size_after": list(self.size_after),
            "transposed": self.transposed,
            "exif_version": self.version,
        }


def load_image_upright(path: str) -> Tuple[Image.Image, ExifInfo]:
    """打开图像并应用 EXIF 方向校正（方案 §6.1 第一条）。"""
    with Image.open(path) as raw:
        raw.load()
        orientation = 1
        try:
            exif = raw.getexif()
            orientation = int(exif.get(0x0112, 1) or 1)
        except Exception:
            orientation = 1
        before = (int(raw.size[0]), int(raw.size[1]))
        upright = ImageOps.exif_transpose(raw)
        upright.load()
        after = (int(upright.size[0]), int(upright.size[1]))
        return upright, ExifInfo(
            orientation_raw=orientation,
            size_before=before,
            size_after=after,
            transposed=before != after,
        )


def to_rgb(image: Image.Image) -> Image.Image:
    """灰度复制成 RGB 三通道；RGB 不做任何转换（方案 §6.1）。"""
    if image.mode == "RGB":
        return image
    return image.convert("RGB")
