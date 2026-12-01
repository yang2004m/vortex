"""流水线 ①→⑧：候选生成 → 裁剪 → 编码（带缓存）→ 组分 → 解码（方案 §4）。

设计约束：
- 候选只由几何决定，与真值、旧模型、当前得分无关；
- 编码失败必须记为 ``status="error"``，不得退化成"空预测"；
- 同一裁剪只做一次前向，重复运行必须逐位一致。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .cachekey import ModelStamp, PreprocessConfig, RegionCacheKey
from .candidates import DEFAULT_SCALES, DEFAULT_STRIDE_FRAC, Candidate, UnusableImage, generate_windows
from .encoder import EmbeddingStore, Encoder
from .geo import Box, expand_context, to_crop_int
from .scoring import decode_single_box, group_scores, morphology_scores

STATUS_OK = "ok"
STATUS_ERROR = "error"


class SplitGuardError(ValueError):
    """在禁止的分区上执行了只允许验证集的操作。"""


@dataclass(frozen=True)
class PipelineConfig:
    scales: Sequence[float] = DEFAULT_SCALES
    stride_frac: float = DEFAULT_STRIDE_FRAC
    context_factor: float = 1.10
    add_full_image: bool = True

    def as_dict(self) -> Dict[str, object]:
        return {
            "scales": list(self.scales),
            "stride_frac": self.stride_frac,
            "context_factor": self.context_factor,
            "add_full_image": self.add_full_image,
        }


@dataclass(frozen=True)
class ImageItem:
    image_id: str
    image: Image.Image
    image_sha256: str
    split: str
    gt_boxes: Tuple[Box, ...] = ()

    @property
    def size(self) -> Tuple[int, int]:
        return int(self.image.size[0]), int(self.image.size[1])


@dataclass(frozen=True)
class RegionJob:
    image_id: str
    candidate_id: str
    box: Box
    context_box: Tuple[float, float, float, float]
    crop_xyxy_int: Box
    cache_key: str
    source: str
    scale_index: int


@dataclass
class Prediction:
    image_id: str
    status: str
    n_candidates: int = 0
    pred_box: Optional[Box] = None
    forced_top1_box: Optional[Box] = None
    a: Optional[float] = None
    m: Optional[float] = None
    accepted: bool = False
    reason: str = ""
    candidate_id: Optional[str] = None
    rank_by: str = "m"
    error: Optional[str] = None
    group_scores: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        """JSON 安全：NaN/Inf 一律写 null，不允许出现在产物里。"""

        def clean(x: Optional[float]) -> Optional[float]:
            if x is None:
                return None
            v = float(x)
            return v if math.isfinite(v) else None

        return {
            "image_id": self.image_id,
            "status": self.status,
            "n_candidates": self.n_candidates,
            "pred_box": list(self.pred_box) if self.pred_box else None,
            "forced_top1_box": list(self.forced_top1_box) if self.forced_top1_box else None,
            "a": clean(self.a),
            "m": clean(self.m),
            "accepted": self.accepted,
            "reason": self.reason,
            "candidate_id": self.candidate_id,
            "rank_by": self.rank_by,
            "error": self.error,
            "group_scores": {k: float(v) for k, v in self.group_scores.items()},
        }


def build_region_jobs(
    item: ImageItem,
    cfg: PipelineConfig,
    preprocess: PreprocessConfig,
    model: ModelStamp,
) -> List[RegionJob]:
    """为一张图生成候选、上下文框、整数裁剪与缓存键。"""
    width, height = item.size
    candidates: List[Candidate] = generate_windows(
        width, height,
        scales=cfg.scales,
        stride_frac=cfg.stride_frac,
        add_full_image=cfg.add_full_image,
    )
    jobs: List[RegionJob] = []
    for cand in candidates:
        ctx = expand_context(cand.box, width, height, cfg.context_factor)
        crop = to_crop_int(ctx, width, height)
        key = RegionCacheKey(
            image_sha256=item.image_sha256,
            crop_xyxy_int=crop,
            preprocess=preprocess,
            model=model,
        ).sha256()
        jobs.append(
            RegionJob(
                image_id=item.image_id,
                candidate_id=cand.candidate_id,
                box=cand.box,
                context_box=ctx,
                crop_xyxy_int=crop,
                cache_key=key,
                source=cand.source,
                scale_index=cand.scale_index,
            )
        )
    return jobs


def _unique_crops(jobs: Sequence[RegionJob], image: Image.Image) -> Tuple[List[str], List[Image.Image]]:
    """同一整数裁剪只保留一次，避免重复前向。"""
    keys: List[str] = []
    crops: List[Image.Image] = []
    seen: set[str] = set()
    for job in jobs:
        if job.cache_key in seen:
            continue
        seen.add(job.cache_key)
        keys.append(job.cache_key)
        x1, y1, x2, y2 = job.crop_xyxy_int
        crops.append(image.crop((x1, y1, x2, y2)))
    return keys, crops


def encode_image_jobs(
    jobs: Sequence[RegionJob],
    image: Image.Image,
    encoder: Encoder,
    store: EmbeddingStore,
) -> np.ndarray:
    """编码一张图的所有候选；返回 (N, D)，行序与 jobs 一致。"""
    keys, crops = _unique_crops(jobs, image)
    if not crops:
        raise ValueError("没有可编码的裁剪")
    unique_emb = store.get_or_compute(keys, crops, encoder.embed_images)
    row_of = {k: i for i, k in enumerate(keys)}
    return np.stack([unique_emb[row_of[j.cache_key]] for j in jobs], axis=0)


def predict_image(
    item: ImageItem,
    jobs: Sequence[RegionJob],
    region_emb: np.ndarray,
    group_text_emb: Mapping[str, np.ndarray],
    target_groups: Sequence[str],
    distractor_groups: Sequence[str],
    tau_a: float,
    tau_m: Optional[float],
    rank_by: str = "m",
) -> Prediction:
    """组分 → 差分 → 解码，返回单图预测（不含错误处理）。"""
    s_g = group_scores(region_emb, group_text_emb)
    a, d, m = morphology_scores(s_g, target_groups, distractor_groups)
    dec = decode_single_box(
        a, m,
        [j.candidate_id for j in jobs],
        [j.box for j in jobs],
        tau_a, tau_m, rank_by=rank_by,
    )
    return Prediction(
        image_id=item.image_id,
        status=STATUS_OK,
        n_candidates=len(jobs),
        pred_box=dec.box,
        forced_top1_box=dec.forced_top1_box,
        a=dec.a,
        m=dec.m,
        accepted=dec.accepted,
        reason=dec.reason,
        candidate_id=dec.candidate_id,
        rank_by=rank_by,
        group_scores={k: float(v[dec.forced_top1_index]) for k, v in s_g.items()},
    )


def run_pipeline(
    items: Sequence[ImageItem],
    encoder: Encoder,
    store: EmbeddingStore,
    group_text_emb: Mapping[str, np.ndarray],
    target_groups: Sequence[str],
    distractor_groups: Sequence[str],
    cfg: PipelineConfig,
    preprocess: PreprocessConfig,
    model: ModelStamp,
    tau_a: float,
    tau_m: Optional[float] = None,
    rank_by: str = "m",
) -> List[Prediction]:
    """逐图跑完整流水线。单图失败只影响该图，并记为 error。"""
    out: List[Prediction] = []
    for item in items:
        try:
            jobs = build_region_jobs(item, cfg, preprocess, model)
            emb = encode_image_jobs(jobs, item.image, encoder, store)
            out.append(
                predict_image(
                    item, jobs, emb, group_text_emb, target_groups, distractor_groups,
                    tau_a, tau_m, rank_by=rank_by,
                )
            )
        except UnusableImage as exc:
            out.append(Prediction(image_id=item.image_id, status=STATUS_ERROR,
                                  reason="unusable_image", error=str(exc)))
        except Exception as exc:  # 编码/数值/坐标异常一律显式失败
            out.append(Prediction(image_id=item.image_id, status=STATUS_ERROR,
                                  reason="error", error=f"{type(exc).__name__}: {exc}"))
    return out


def predictions_by_image(preds: Sequence[Prediction]) -> Dict[str, List[Box]]:
    """只把 ok 且已接受的预测交给评价；error 与空输出都返回空列表。

    调用方必须另行统计 error 数量，不能把 error 当"空预测"混进指标。
    """
    out: Dict[str, List[Box]] = {}
    for p in preds:
        if p.status == STATUS_OK and p.accepted and p.pred_box is not None:
            out[p.image_id] = [p.pred_box]
        else:
            out[p.image_id] = []
    return out


def assert_split_allowed(items: Sequence[ImageItem], allowed: Sequence[str], purpose: str) -> None:
    """校准等操作只允许在指定分区上进行（方案 §8.2、§15）。"""
    bad = sorted({it.split for it in items if it.split not in allowed})
    if bad:
        raise SplitGuardError(f"{purpose} 只允许 {list(allowed)}，发现 {bad}")
