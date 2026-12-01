"""Fixed sliding-window proposals and NMS (Phase 0 / Phase 4 shared code)."""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from common import box_iou


def axis_positions(length: int, size: int, stride: int) -> List[int]:
    if size >= length:
        return [0]
    pos = list(range(0, length - size + 1, stride))
    if pos[-1] != length - size:
        pos.append(length - size)
    return sorted(set(pos))


def sliding_windows(w: int, h: int, size: int, stride: int) -> List[Tuple[int, int, int, int]]:
    xs = axis_positions(w, size, stride)
    ys = axis_positions(h, size, stride)
    return [(x, y, x + size, y + size) for y in ys for x in xs]


def nms(boxes: Sequence[Sequence[float]], scores: Sequence[float], iou_thr: float) -> List[int]:
    order = np.argsort(-np.asarray(scores, dtype=float))
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = np.array([box_iou(boxes[i], boxes[j]) for j in rest])
        order = rest[ious <= iou_thr]
    return keep


def rank_topk(boxes: Sequence[Sequence[float]], scores: Sequence[float], iou_thr: float, topk: int) -> Tuple[List[Sequence[float]], List[float], List[int]]:
    idx = nms(boxes, scores, iou_thr)[:topk]
    return [boxes[i] for i in idx], [float(scores[i]) for i in idx], idx


def candidates_from_scores(df, score_col: str, image_size: Tuple[int, int]) -> Dict[str, Dict[str, List]]:
    """group a patch-score table into {image_id: {'boxes':[], 'scores':[], 'scale':[]}}."""
    out: Dict[str, Dict[str, List]] = {}
    for image_id, g in df.groupby("image_id"):
        out[str(image_id)] = {
            "boxes": [tuple(float(v) for v in r) for r in g[["xmin", "ymin", "xmax", "ymax"]].to_numpy()],
            "scores": [float(v) for v in g[score_col].to_numpy()],
            "scale": [str(v) for v in g["scale"].to_numpy()] if "scale" in g else ["medium"] * len(g),
        }
    return out
