"""定位评价：一对一匹配、P/R/F1、候选覆盖率（方案 §10.1）。

规则要点：
- 多真值按确定性最大 IoU 一对一匹配，一个预测最多匹配一个 GT；
- 未匹配 GT 计 FN，未匹配预测计 FP；
- 无预测且无 GT 的图计 TN，不计定位 TP；
- 部分标注场景由调用方负责，不得直接调用本模块当完整 F1。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .geo import Box, iou, iou_matrix


@dataclass
class MatchResult:
    tp: int
    fp: int
    fn: int
    pairs: List[Tuple[int, int, float]] = field(default_factory=list)

    @property
    def num_pred(self) -> int:
        return self.tp + self.fp

    @property
    def num_gt(self) -> int:
        return self.tp + self.fn


def match_one_to_one(
    preds: Sequence[Sequence[float]],
    gts: Sequence[Sequence[float]],
    iou_thr: float = 0.5,
) -> MatchResult:
    """确定性贪婪匹配：IoU 降序，同 IoU 时按 (gt_idx, pred_idx) 升序。"""
    if not preds or not gts:
        return MatchResult(tp=0, fp=len(preds), fn=len(gts), pairs=[])
    mat = iou_matrix(preds, gts)
    flat = [
        (float(mat[i, j]), j, i)
        for i in range(len(preds))
        for j in range(len(gts))
        if mat[i, j] >= iou_thr
    ]
    flat.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_p: set[int] = set()
    used_g: set[int] = set()
    pairs: List[Tuple[int, int, float]] = []
    for v, j, i in flat:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        pairs.append((i, j, v))
    return MatchResult(
        tp=len(pairs),
        fp=len(preds) - len(pairs),
        fn=len(gts) - len(pairs),
        pairs=pairs,
    )


def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


@dataclass
class LocalizationReport:
    iou_thr: float
    tp: int
    fp: int
    fn: int
    tn_images: int
    precision: float
    recall: float
    f1: float
    empty_output_rate: float
    negative_false_detection_rate: float
    mean_top1_iou: float
    images: Dict[str, MatchResult] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, float]:
        return {
            "iou_thr": self.iou_thr,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn_images": self.tn_images,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "empty_output_rate": self.empty_output_rate,
            "negative_false_detection_rate": self.negative_false_detection_rate,
            "mean_top1_iou": self.mean_top1_iou,
        }


def evaluate_localization(
    preds_by_image: Mapping[str, Sequence[Sequence[float]]],
    gts_by_image: Mapping[str, Sequence[Sequence[float]]],
    iou_thr: float = 0.5,
    image_ids: Optional[Sequence[str]] = None,
) -> LocalizationReport:
    """按图聚合 P/R/F1；空输出与负图误检率单列。

    ``image_ids`` 必须传入**完整图清单**：既不预测也没有 GT 的图只有在清单里
    出现时才能计为 TN；缺省时退化为两表键的并集。
    """
    if image_ids is None:
        ids = sorted(set(preds_by_image) | set(gts_by_image))
    else:
        ids = sorted({str(i) for i in image_ids})
    tp = fp = fn = 0
    tn_images = 0
    empty = 0
    neg_total = 0
    neg_fp = 0
    top1: List[float] = []
    per_image: Dict[str, MatchResult] = {}

    for iid in ids:
        preds = list(preds_by_image.get(iid, []))
        gts = list(gts_by_image.get(iid, []))
        m = match_one_to_one(preds, gts, iou_thr)
        per_image[iid] = m
        tp += m.tp
        fp += m.fp
        fn += m.fn
        if not preds:
            empty += 1
        if not gts:
            tn_images += 1
            neg_total += 1
            if preds:
                neg_fp += 1
        if preds and gts:
            best = max(iou(p, g) for p in preds for g in gts)
            top1.append(float(best))

    precision, recall, f1 = prf(tp, fp, fn)
    return LocalizationReport(
        iou_thr=iou_thr,
        tp=tp,
        fp=fp,
        fn=fn,
        tn_images=tn_images,
        precision=precision,
        recall=recall,
        f1=f1,
        empty_output_rate=(empty / len(ids)) if ids else 0.0,
        negative_false_detection_rate=(neg_fp / neg_total) if neg_total else 0.0,
        mean_top1_iou=float(np.mean(top1)) if top1 else 0.0,
        images=per_image,
    )


def candidate_coverage(
    candidates: Sequence[Sequence[float]],
    gt_boxes: Sequence[Sequence[float]],
    iou_thr: float = 0.5,
) -> float:
    """候选中是否存在与某个 GT 达阈值的框：1.0/0.0。

    这是搜索上限诊断，不能当作最终定位正确率（方案 §10.1）。
    """
    if not gt_boxes:
        return 0.0
    mat = iou_matrix(candidates, gt_boxes)
    if mat.size == 0:
        return 0.0
    return 1.0 if float(mat.max()) >= iou_thr else 0.0


def negative_image_false_detections(
    preds_by_image: Mapping[str, Sequence[Sequence[float]]],
    gts_by_image: Mapping[str, Sequence[Sequence[float]]],
) -> int:
    """没有 GT 的图上产生预测的次数（校准平分的第二关键字）。"""
    count = 0
    for iid, preds in preds_by_image.items():
        if preds and not gts_by_image.get(iid):
            count += 1
    return count
