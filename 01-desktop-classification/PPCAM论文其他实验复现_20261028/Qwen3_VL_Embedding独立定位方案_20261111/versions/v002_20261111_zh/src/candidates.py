"""确定性固定窗口与可选局部几何细化（方案 §6.2、§6.3）。

窗口只依赖原图宽高与固定配置，与旧模型、真值、当前图文得分完全无关。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple

from .geo import Box, BoxError

DEFAULT_SCALES: Tuple[float, ...] = (0.25, 0.40, 0.60, 0.85)
DEFAULT_STRIDE_FRAC = 0.5
DEFAULT_ASPECTS: Tuple[float, ...] = (1.0,)
MIN_SHORT_SIDE = 32
REFINE_OFFSETS: Tuple[float, ...] = (-0.1, 0.0, 0.1)
REFINE_SCALES: Tuple[float, ...] = (0.85, 1.0, 1.15)
REFINE_MAX_NEW = 243


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    source: str
    box: Box
    scale_index: int
    aspect: float = 1.0

    def as_dict(self) -> Dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "source": self.source,
            "box_xyxy": list(self.box),
            "scale_index": self.scale_index,
            "aspect": self.aspect,
        }


class UnusableImage(ValueError):
    """短边不足，按方案 §6.2 报为不可用而非静默放大。"""


def _axis_positions(total: int, side: int, stride: int) -> List[int]:
    """0..max_start 按 stride 递增，并显式加入最大合法起点。"""
    max_start = total - side
    if max_start < 0:
        return []
    if stride <= 0:
        raise ValueError("stride 必须为正")
    positions = list(range(0, max_start + 1, stride))
    if positions[-1] != max_start:
        positions.append(max_start)
    return positions


def _side_for_scale(short_side: int, scale: float, aspect: float) -> Tuple[int, int]:
    """以短边*scale 为基准面积，按 aspect=w/h 分配宽高。"""
    if scale <= 0:
        raise ValueError(f"scale 必须为正: {scale}")
    if aspect <= 0:
        raise ValueError(f"aspect 必须为正: {aspect}")
    base = float(short_side) * scale
    w = base * math.sqrt(aspect)
    h = base / math.sqrt(aspect)
    return max(1, int(round(w))), max(1, int(round(h)))


def generate_windows(
    width: int,
    height: int,
    scales: Sequence[float] = DEFAULT_SCALES,
    stride_frac: float = DEFAULT_STRIDE_FRAC,
    aspects: Sequence[float] = DEFAULT_ASPECTS,
    add_full_image: bool = True,
    min_short_side: int = MIN_SHORT_SIDE,
) -> List[Candidate]:
    """生成固定窗口候选，按 (scale, y, x) 排序后稳定分配 ID。"""
    if width <= 0 or height <= 0:
        raise BoxError(f"图像尺寸非法: {width}x{height}")
    short = min(width, height)
    if short < min_short_side:
        raise UnusableImage(f"短边 {short} < {min_short_side}，报为不可用")

    seen: set[Tuple[int, int, int, int]] = set()
    ordered: List[Tuple[int, float, int, int, int, int, int]] = []

    for scale_index, scale in enumerate(scales):
        for aspect in aspects:
            w, h = _side_for_scale(short, scale, aspect)
            w, h = min(w, width), min(h, height)
            if w < 1 or h < 1:
                continue
            step_x = max(1, int(round(w * stride_frac)))
            step_y = max(1, int(round(h * stride_frac)))
            for y in _axis_positions(height, h, step_y):
                for x in _axis_positions(width, w, step_x):
                    box = (x, y, x + w, y + h)
                    if box in seen:
                        continue
                    seen.add(box)
                    ordered.append((scale_index, aspect, y, x, box[2], box[3], 0))

    ordered.sort(key=lambda t: (t[0], t[1], t[2], t[3]))

    candidates: List[Candidate] = []
    for scale_index, aspect, y, x, x2, y2, _ in ordered:
        box = (x, y, x2, y2)
        candidates.append(
            Candidate(
                candidate_id=f"c{len(candidates):04d}",
                source="fixed_window",
                box=box,
                scale_index=scale_index,
                aspect=aspect,
            )
        )

    if add_full_image:
        full = (0, 0, width, height)
        if full not in {c.box for c in candidates}:
            candidates.append(
                Candidate(
                    candidate_id=f"c{len(candidates):04d}",
                    source="full_image",
                    box=full,
                    scale_index=len(scales),
                    aspect=1.0,
                )
            )
    return candidates


def _shift_and_scale(
    box: Sequence[int], dx: float, dy: float, scale: float, width: int, height: int
) -> Box | None:
    x1, y1, x2, y2 = (int(v) for v in box)
    w, h = x2 - x1, y2 - y1
    cx, cy = x1 + w / 2.0, y1 + h / 2.0
    nw, nh = w * scale, h * scale
    ncx = cx + dx * w
    ncy = cy + dy * h
    nx1 = int(round(ncx - nw / 2.0))
    ny1 = int(round(ncy - nh / 2.0))
    nx2 = int(round(ncx + nw / 2.0))
    ny2 = int(round(ncy + nh / 2.0))
    nx1 = max(0, min(nx1, width - 1))
    ny1 = max(0, min(ny1, height - 1))
    nx2 = max(nx1 + 1, min(nx2, width))
    ny2 = max(ny1 + 1, min(ny2, height))
    if nx2 <= nx1 or ny2 <= ny1:
        return None
    return (nx1, ny1, nx2, ny2)


def generate_refinement(
    base_boxes: Sequence[Sequence[int]],
    width: int,
    height: int,
    existing: Iterable[Sequence[int]] = (),
    offsets: Sequence[float] = REFINE_OFFSETS,
    scales: Sequence[float] = REFINE_SCALES,
    max_new: int = REFINE_MAX_NEW,
) -> List[tuple[int, int, int, int]]:
    """对粗搜索前 K 个候选做一轮偏移+尺度细化，去重并限制上限（方案 §6.3）。"""
    seen = {tuple(int(v) for v in b) for b in existing}
    out: List[tuple[int, int, int, int]] = []
    for box in base_boxes:
        for dx in offsets:
            for dy in offsets:
                for scale in scales:
                    nb = _shift_and_scale(box, dx, dy, scale, width, height)
                    if nb is None or nb in seen:
                        continue
                    seen.add(nb)
                    out.append(nb)
                    if len(out) >= max_new:
                        return out
    return out
