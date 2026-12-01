"""切块与坐标变换。流程：原图 → 重叠窗口 → 局部框 → 原图框。"""

from dataclasses import dataclass
import math

Box = tuple[int, int, int, int]


def area(box: Box) -> int:
    return (box[2] - box[0]) * (box[3] - box[1])


def intersection(left: Box, right: Box) -> int:
    return max(0, min(left[2], right[2]) - max(left[0], right[0])) * max(
        0, min(left[3], right[3]) - max(left[1], right[1])
    )


def iou(left: Box, right: Box) -> float:
    overlap = intersection(left, right)
    union = area(left) + area(right) - overlap
    return overlap / union if union else 0.0


def pixel_box(values, size: tuple[int, int]) -> Box | None:
    """裁到半开像素边界，连续框用外包整数坐标，不修复倒置框。"""
    if (not isinstance(values, (list, tuple)) or len(values) != 4
            or any(type(number) not in (float, int) or not math.isfinite(number) for number in values)):
        return None
    x0, y0, x1, y1 = values
    if x1 <= x0 or y1 <= y0:
        return None
    w, h = size
    result = (max(0, math.floor(x0)), max(0, math.floor(y0)),
              min(w, math.ceil(x1)), min(h, math.ceil(y1)))
    return result if result[0] < result[2] and result[1] < result[3] else None


@dataclass(frozen=True)
class Tile:
    id: str
    scale: float
    box: Box

    @property
    def size(self) -> tuple[int, int]:
        x0, y0, x1, y1 = self.box
        return x1 - x0, y1 - y0

    def original(self, local: Box) -> Box:
        x0, y0, _, _ = self.box
        return local[0] + x0, local[1] + y0, local[2] + x0, local[3] + y0

    def from_qwen(self, values) -> Box | None:
        if (not isinstance(values, (list, tuple)) or len(values) != 4
                or any(type(n) not in (int, float) or not 0 <= n <= 1000 for n in values)):
            return None
        w, h = self.size
        local = pixel_box([value * bound / 1000 for value, bound in zip(values, (w, h, w, h))],
                          self.size)
        return self.original(local) if local else None

    def to_qwen(self, original: Box) -> list[int]:
        """训练目标必须完整位于图块内。外扩取整维持非零像素小框。"""
        x0, y0, _, _ = self.box
        w, h = self.size
        if area(original) <= 0 or intersection(original, self.box) != area(original):
            raise ValueError(f"标注框 {original} 未完整落入 {self.id}。")
        return [math.floor((original[0] - x0) * 1000 / w),
                math.floor((original[1] - y0) * 1000 / h),
                math.ceil((original[2] - x0) * 1000 / w),
                math.ceil((original[3] - y0) * 1000 / h)]


def starts(length: int, window: int, overlap: float) -> list[int]:
    stop = length - window
    positions = list(range(0, stop + 1, max(1, round(window * (1 - overlap)))))
    if positions[-1] != stop:
        positions.append(stop)
    return positions


def tiles_for(size: tuple[int, int], scales, overlap: float) -> list[Tile]:
    """最后一列和一行贴边，保证像素覆盖；预算筛选由调度器完成。"""
    w, h = size
    tiles = []
    for scale_index, scale in enumerate(scales):
        tw, th = max(1, round(w * scale)), max(1, round(h * scale))
        for row, y in enumerate(starts(h, th, overlap)):
            for col, x in enumerate(starts(w, tw, overlap)):
                tiles.append(Tile(f"s{scale_index:02d}_r{row:02d}_c{col:02d}",
                                  scale, (x, y, x + tw, y + th)))
    return tiles


def five_views(size: tuple[int, int]) -> list[Tile]:
    """Return the full frame and four overlapping, edge-aligned quadrants."""
    width, height = size
    if min(size) <= 0:
        raise ValueError("Image dimensions must be positive.")
    tile_w, tile_h = (55 * width + 99) // 100, (55 * height + 99) // 100
    right, bottom = width - tile_w, height - tile_h
    return [
        Tile("full", 1.0, (0, 0, width, height)),
        Tile("upper_left", 0.55, (0, 0, tile_w, tile_h)),
        Tile("upper_right", 0.55, (right, 0, width, tile_h)),
        Tile("lower_left", 0.55, (0, bottom, tile_w, height)),
        Tile("lower_right", 0.55, (right, bottom, width, height)),
    ]


def wider(box: Box, size: tuple[int, int], padding: float) -> Box:
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * padding, (y1 - y0) * padding
    result = pixel_box((x0 - dx, y0 - dy, x1 + dx, y1 + dy), size)
    if result is None:
        raise ValueError(f"无有效上下文框: {box}")
    return result
