"""向量校验、形态组分与单框解码（方案 §7、§8）。

相似度 ``sim(b,t)=e_b·e_t`` 只在 L2 归一化后的向量上有界 [-1,1]，不是概率。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .geo import Box
from .metrics import negative_image_false_detections


class EmbeddingError(ValueError):
    """向量出现零范数、NaN/Inf 或维度不符。"""


def l2_normalize_fp32(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """FP32 归一化；零范数或非有限值立即失败（方案 §7）。"""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if not np.all(np.isfinite(arr)):
        raise EmbeddingError("向量含 NaN/Inf")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms <= eps):
        raise EmbeddingError(f"存在零范数向量，最小范数={float(norms.min())}")
    return arr / norms


def check_embedding_matrix(
    x: np.ndarray, dim: int, context: str = ""
) -> np.ndarray:
    """校验形状、维度与数值，返回 FP32 连续数组。"""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise EmbeddingError(f"{context} 期望二维矩阵，得到 shape={arr.shape}")
    if arr.shape[1] != dim:
        raise EmbeddingError(f"{context} 维度应为 {dim}，得到 {arr.shape[1]}")
    if not np.all(np.isfinite(arr)):
        raise EmbeddingError(f"{context} 含 NaN/Inf")
    norms = np.linalg.norm(arr, axis=1)
    if np.any(norms <= 1e-12):
        raise EmbeddingError(f"{context} 存在零范数行")
    return arr


def group_scores(region_emb: np.ndarray, group_text_emb: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """组内主描述等权平均相似度 ``s_g(b)=mean_t sim(b,t)``（方案 §8.1）。

    实现顺序固定为"逐条算相似度再取均值"。也可以先把组内单位文本向量求和再
    点积来加速（由线性性二者数值相等），但**平均后的向量绝不能再做 L2 归一化**，
    否则 ``s_g`` 的定义被改变，与 §8.1 不再一致。
    """
    out: Dict[str, np.ndarray] = {}
    for gid, tmat in group_text_emb.items():
        t = np.asarray(tmat, dtype=np.float32)
        if t.ndim != 2 or t.shape[0] == 0:
            raise EmbeddingError(f"组 {gid} 的文本向量形状非法: {t.shape}")
        sims = region_emb @ t.T  # (N, T)
        out[gid] = sims.mean(axis=1)
    return out


def morphology_scores(
    s_g: Mapping[str, np.ndarray],
    target_groups: Sequence[str],
    distractor_groups: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (a, d, m)：目标组最大值、干扰组最大值、差分。

    没有干扰组时差分未定义，``d`` 与 ``m`` 返回 NaN 而不是 ``+inf``：
    后者会让 ``argmax`` 恒选同一候选、让阈值判断恒真，并写出非法 JSON。
    Z1（只用目标分）必须以 ``rank_by="a"`` 解码，不能读 ``m``。
    """
    if not target_groups:
        raise ValueError("target_groups 不能为空")
    a = np.max(np.stack([s_g[g] for g in target_groups], axis=1), axis=1)
    if distractor_groups:
        d = np.max(np.stack([s_g[g] for g in distractor_groups], axis=1), axis=1)
        m = a - d
    else:
        d = np.full_like(a, np.nan)
        m = np.full_like(a, np.nan)
    return a, d, m


@dataclass
class DecodedPrediction:
    candidate_index: Optional[int]
    candidate_id: Optional[str]
    box: Optional[Box]
    forced_top1_index: int
    forced_top1_box: Box
    accepted: bool
    reason: str
    a: float
    m: Optional[float]
    rank_by: str = "m"
    matched_text_id: Optional[str] = None

    def as_dict(self) -> Dict[str, object]:
        return {
            "accepted": self.accepted,
            "reason": self.reason,
            "pred_box": list(self.box) if self.box else None,
            "forced_top1_box": list(self.forced_top1_box),
            "candidate_id": self.candidate_id,
            "rank_by": self.rank_by,
            "a": self.a,
            "m": self.m,
            "matched_text_id": self.matched_text_id,
        }


def decode_single_box(
    a: np.ndarray,
    m: Optional[np.ndarray],
    candidate_ids: Sequence[str],
    boxes: Sequence[Sequence[int]],
    tau_a: float,
    tau_m: Optional[float] = None,
    rank_by: str = "m",
) -> DecodedPrediction:
    """单框解码：先按 ``rank_by`` 取最大候选，再判阈值；不过则空输出。

    - ``rank_by="m"``（Z2 及后续组）：按差分排序，需同时满足 ``a>=tau_a`` 与 ``m>=tau_m``。
    - ``rank_by="a"``（Z1）：只按目标分排序，只判 ``a>=tau_a``，``m`` 可为 NaN。

    顺序固定为"先取最大候选、再判阈值"，与"先过滤所有候选、再挑一个"结果不同（方案 §8.2）。
    """
    a_arr = np.asarray(a, dtype=np.float64)
    if a_arr.ndim != 1:
        raise ValueError(f"a 需要一维，得到 shape={a_arr.shape}")
    if len(candidate_ids) != len(boxes) or len(boxes) != a_arr.shape[0]:
        raise ValueError("candidate_ids/boxes/分数个数不一致")
    if a_arr.size == 0:
        raise ValueError("没有候选可解码")
    if rank_by not in {"a", "m"}:
        raise ValueError(f"rank_by 只能是 'a' 或 'm'，得到 {rank_by!r}")

    if rank_by == "a":
        score = a_arr
    else:
        if m is None:
            raise ValueError("rank_by='m' 时必须提供差分 m")
        m_arr = np.asarray(m, dtype=np.float64)
        if m_arr.shape != a_arr.shape:
            raise ValueError(f"a/m 形状不匹配: {a_arr.shape} vs {m_arr.shape}")
        if not np.all(np.isfinite(m_arr)):
            raise ValueError("差分含 NaN/Inf，不能按 m 排序（Z1 请用 rank_by='a'）")
        if tau_m is None:
            raise ValueError("rank_by='m' 时必须给出 tau_m")
        score = m_arr

    # np.argmax 取首个最大值；候选已按稳定顺序编号，等价于"平分取较小 ID"。
    top = int(np.argmax(score))
    box = tuple(int(v) for v in boxes[top])  # type: ignore[assignment]

    m_top: Optional[float] = None
    if m is not None:
        m_arr2 = np.asarray(m, dtype=np.float64)
        if m_arr2.shape == a_arr.shape and np.isfinite(m_arr2[top]):
            m_top = float(m_arr2[top])

    pass_a = bool(a_arr[top] >= tau_a)
    pass_m = True if tau_m is None else bool(m_top is not None and m_top >= tau_m)
    accepted = pass_a and pass_m

    if accepted:
        reason = "ok"
    elif not pass_a and not pass_m:
        reason = "below_both"
    elif not pass_a:
        reason = "below_tau_a"
    else:
        reason = "below_tau_m"

    return DecodedPrediction(
        candidate_index=top if accepted else None,
        candidate_id=candidate_ids[top] if accepted else None,
        box=box if accepted else None,
        forced_top1_index=top,
        forced_top1_box=box,
        accepted=accepted,
        reason=reason,
        a=float(a_arr[top]),
        m=m_top,
        rank_by=rank_by,
    )
