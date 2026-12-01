"""候选调度。流程：尺度覆盖 → 分支排名 → IoU 合并 → 复核队列。"""

from dataclasses import asdict, dataclass
import math

from .geometry import Box, Tile, area, iou, pixel_box


@dataclass(frozen=True)
class Proposal:
    source: str
    tile: str
    box: Box
    rank: int
    score: float | None = None
    raw_id: int | None = None


def choose_tiles(tiles: list[Tile], size: tuple[int, int], config: dict, support: dict):
    """一个居中覆盖槽位，其余预算在每个尺度考虑检索支持与空间分散。"""
    w, h = size
    penalty = config.get("tile_overlap_penalty", 0.35)

    def distance(tile):
        x0, y0, x1, y1 = tile.box
        return math.hypot((x0 + x1) / (2 * w) - 0.5, (y0 + y1) / (2 * h) - 0.5)

    selected = []
    for scale, quota in zip(config["scales"], config["tiles_per_scale"]):
        pool = [tile for tile in tiles if tile.scale == scale]
        center = min(pool, key=lambda tile: (distance(tile), tile.id))
        picked = [center]
        pool.remove(center)
        while pool and len(picked) < quota:
            best = min(pool, key=lambda tile: (
                -(support.get(tile.id, 0.0) - penalty * max(iou(tile.box, a.box) for a in picked)),
                tile.id,
            ))
            picked.append(best)
            pool.remove(best)
        selected.extend(picked)
    return selected


def dino_proposals(raw: dict, tile: Tile, top: int, overlap: float) -> list[Proposal]:
    """从 DINO 原始查询取 Top-K，局部去重后还原原图坐标。"""
    scores = raw["scores"]
    boxes = raw["boxes"]
    valid = [idx for idx, score in enumerate(scores) if math.isfinite(float(score))]
    valid.sort(key=lambda idx: (-scores[idx], idx))
    chosen = []
    for idx in valid:
        local = pixel_box(boxes[idx].tolist(), tile.size)
        if local is None:
            continue
        box = tile.original(local)
        if any(iou(box, other.box) >= overlap for other in chosen):
            continue
        chosen.append(Proposal("dino", tile.id, box, len(chosen) + 1, float(scores[idx]), idx))
        if len(chosen) == top:
            break
    return chosen


def merge_proposals(proposals: list[Proposal], image_size: tuple[int, int],
                    overlap: float, area_weight: float, *,
                    scheme: str = "legacy", tile_scales: dict[str, float] | None = None) -> list[dict]:
    """保留 IoU 合并和代表框，再按分支名次或跨视图支持安排复核。"""
    image_area = image_size[0] * image_size[1]
    tile_scales = tile_scales or {}

    def priority(proposal):
        return (1 / proposal.rank) * (1 - area_weight * area(proposal.box) / image_area)

    groups = []
    ordered = sorted(proposals, key=lambda p: (-priority(p), p.source, p.tile, p.box))
    for proposal in ordered:
        group = next((item for item in groups if iou(proposal.box, item["box"]) >= overlap), None)
        if group is None:
            groups.append({"box": proposal.box, "members": [asdict(proposal)],
                           "priority": priority(proposal)})
        else:
            group["members"].append(asdict(proposal))
    for group in groups:
        group["sources"] = sorted({member["source"] for member in group["members"]})
        cross_source = len(group["sources"]) > 1
        if scheme == "consensus":
            scales = sorted({tile_scales[member["tile"]] for member in group["members"]
                             if member["tile"] in tile_scales})
            cross_scale = len(scales) > 1
            # 支持层优先，层内用原分支排名决胜。相同尺度的重复窗口不增加票数。
            group["ranking_evidence"] = {"cross_source": cross_source, "scales": scales,
                                         "cross_scale": cross_scale, "rank_term": group["priority"]}
            group["priority"] += int(cross_source) + int(cross_scale)
        elif cross_source:
            group["priority"] += 0.10
    groups.sort(key=lambda group: (-group["priority"], group["box"]))
    for index, group in enumerate(groups, 1):
        group["id"] = f"C{index:03d}"
    return groups
