"""阈值校准：只用验证集，保存完整对比表（方案 §8.2、§15）。

关键约束：
- 阈值按"每张图最大候选"的分布取百分位，不是单个裁剪的分布；
- 选择顺序：定位 F1 降序 → 负类误检次数升序 → tau_m 降序；
- 本模块不接触测试集；测试入口必须禁止重校准。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .geo import Box
from .metrics import evaluate_localization, negative_image_false_detections
from .scoring import decode_single_box

DEFAULT_PERCENTILES: Tuple[int, ...] = tuple(range(0, 101, 10))
IOU_SENSITIVITY: Tuple[float, ...] = (0.3, 0.5, 0.7)


class CalibrationError(ValueError):
    pass


@dataclass
class CalibItem:
    """一张验证图的全部候选分数与其 GT。"""

    image_id: str
    boxes: Sequence[Box]
    a: np.ndarray
    m: np.ndarray
    gt_boxes: Sequence[Box]

    def __post_init__(self) -> None:
        self.a = np.asarray(self.a, dtype=np.float64)
        self.m = np.asarray(self.m, dtype=np.float64)
        if len(self.boxes) != self.a.shape[0] or self.a.shape != self.m.shape:
            raise CalibrationError(f"{self.image_id}: boxes/a/m 个数不一致")
        if len(self.boxes) == 0:
            raise CalibrationError(f"{self.image_id}: 没有候选")


@dataclass
class CalibRow:
    tau_a: float
    tau_m: Optional[float]
    f1: float
    precision: float
    recall: float
    neg_false_detections: int
    empty_output_rate: float

    def as_dict(self) -> Dict[str, Optional[float]]:
        return {
            "tau_a": self.tau_a,
            "tau_m": self.tau_m,
            "f1": self.f1,
            "precision": self.precision,
            "recall": self.recall,
            "neg_false_detections": self.neg_false_detections,
            "empty_output_rate": self.empty_output_rate,
        }


@dataclass
class CalibrationResult:
    tau_a: float
    tau_m: Optional[float]
    iou_thr: float
    rank_by: str = "m"
    rows: List[CalibRow] = field(default_factory=list)
    n_items: int = 0

    def as_dict(self) -> Dict[str, object]:
        return {
            "tau_a": self.tau_a,
            "tau_m": self.tau_m,
            "iou_thr": self.iou_thr,
            "rank_by": self.rank_by,
            "n_items": self.n_items,
            "n_combinations": len(self.rows),
            "table": [r.as_dict() for r in self.rows],
        }


def percentile_thresholds(values: Sequence[float], percentiles: Sequence[int] = DEFAULT_PERCENTILES) -> List[float]:
    """按百分位取阈值并去重排序；空输入报错。"""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise CalibrationError("用于校准的取值集合为空")
    if not np.all(np.isfinite(arr)):
        raise CalibrationError("校准取值含 NaN/Inf")
    out = np.percentile(arr, list(percentiles))
    return sorted({float(v) for v in out})


def _max_per_item(items: Sequence[CalibItem], attr: str) -> List[float]:
    """每张图的"最大候选"值，用于构造阈值分布（方案 §8.2）。"""
    return [float(np.max(getattr(it, attr))) for it in items]


def calibrate(
    items: Sequence[CalibItem],
    iou_thr: float = 0.5,
    percentiles: Sequence[int] = DEFAULT_PERCENTILES,
    tau_a_grid: Optional[Sequence[float]] = None,
    tau_m_grid: Optional[Sequence[float]] = None,
    rank_by: str = "m",
) -> CalibrationResult:
    """在验证集上选阈值。

    ``rank_by="m"``（Z2 及后续组）：二维网格，按每图最大 a 与最大 m 的百分位构造。
    ``rank_by="a"``（Z1）：只按每图最大 a 构造一维网格，不涉及 m。
    """
    if not items:
        raise CalibrationError("校准集为空")
    if rank_by not in {"a", "m"}:
        raise CalibrationError(f"rank_by 只能是 'a' 或 'm'，得到 {rank_by!r}")

    taus_a = list(tau_a_grid) if tau_a_grid is not None else percentile_thresholds(
        _max_per_item(items, "a"), percentiles
    )
    if rank_by == "m":
        taus_m: List[Optional[float]] = (
            list(tau_m_grid) if tau_m_grid is not None
            else percentile_thresholds(_max_per_item(items, "m"), percentiles)
        )
    else:
        taus_m = [None]

    rows: List[CalibRow] = []
    for ta in taus_a:
        for tm in taus_m:
            preds: Dict[str, List[Box]] = {}
            gts: Dict[str, List[Box]] = {}
            for it in items:
                ids = [f"c{i:04d}" for i in range(len(it.boxes))]
                dec = decode_single_box(it.a, it.m, ids, it.boxes, ta, tm, rank_by=rank_by)
                preds[it.image_id] = [dec.box] if dec.accepted and dec.box is not None else []
                gts[it.image_id] = list(it.gt_boxes)
            rep = evaluate_localization(preds, gts, iou_thr)
            rows.append(
                CalibRow(
                    tau_a=float(ta),
                    tau_m=None if tm is None else float(tm),
                    f1=rep.f1,
                    precision=rep.precision,
                    recall=rep.recall,
                    neg_false_detections=negative_image_false_detections(preds, gts),
                    empty_output_rate=rep.empty_output_rate,
                )
            )

    def sort_key(r: CalibRow):
        tm = r.tau_m if r.tau_m is not None else float("-inf")
        return (-r.f1, r.neg_false_detections, -tm, -r.tau_a)

    best = sorted(rows, key=sort_key)[0]
    return CalibrationResult(
        tau_a=best.tau_a, tau_m=best.tau_m, iou_thr=iou_thr,
        rank_by=rank_by, rows=rows, n_items=len(items),
    )
