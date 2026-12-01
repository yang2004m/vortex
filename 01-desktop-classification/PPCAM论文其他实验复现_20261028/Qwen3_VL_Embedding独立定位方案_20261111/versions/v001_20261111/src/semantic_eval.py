"""阶段A 语义诊断的指标：top-1、macro-F1、允许集合准确率、类内/类间分离度。

约定：
- 相似度是 L2 归一化向量的内积（余弦），不是概率；
- ``allowed_set`` 允许"多标签结构"：预测落在允许集合内即算对，同时**必须另报严格 top-1**，
  不允许只报宽松指标；
- macro-F1 只在有真实样本的类别上平均，并在结果里写出参与类别，避免用空类拉低或拉高。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def group_sim_matrix(region_emb: np.ndarray, group_text_emb: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, List[str]]:
    """返回 (N, G) 的组分数矩阵与组顺序。组内按主描述取等权平均。"""
    ids = list(group_text_emb.keys())
    cols = []
    for gid in ids:
        t = np.asarray(group_text_emb[gid], dtype=np.float32)
        if t.ndim == 1:
            t = t[None, :]
        cols.append((np.asarray(region_emb, dtype=np.float32) @ t.T).mean(axis=1))
    return np.stack(cols, axis=1), ids


def predict_top1(sim: np.ndarray) -> np.ndarray:
    """最大组分的下标；平分取较小下标（组顺序固定）。"""
    return np.argmax(sim, axis=1)


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], n_labels: int) -> np.ndarray:
    mat = np.zeros((n_labels, n_labels), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        mat[int(t), int(p)] += 1
    return mat


@dataclass
class MacroReport:
    accuracy: float
    macro_f1: float
    per_class: Dict[int, Dict[str, float]]
    support: Dict[int, int]
    n: int

    def as_dict(self) -> Dict[str, object]:
        return {
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "n": self.n,
            "support": self.support,
            "per_class": self.per_class,
        }


def macro_f1_report(y_true: Sequence[int], y_pred: Sequence[int], n_labels: int) -> MacroReport:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true 与 y_pred 长度不一致")
    mat = confusion_matrix(y_true, y_pred, n_labels)
    support = mat.sum(axis=1)
    per_class: Dict[int, Dict[str, float]] = {}
    f1s: List[float] = []
    correct = 0
    for c in range(n_labels):
        tp = int(mat[c, c])
        fp = int(mat[:, c].sum() - tp)
        fn = int(mat[c, :].sum() - tp)
        correct += tp
        if support[c] == 0:
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        per_class[c] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(support[c]),
        }
    return MacroReport(
        accuracy=correct / len(y_true) if len(y_true) else 0.0,
        macro_f1=float(np.mean(f1s)) if f1s else 0.0,
        per_class=per_class,
        support={int(c): int(support[c]) for c in range(n_labels) if support[c] > 0},
        n=len(y_true),
    )


def allowed_set_accuracy(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    allowed: Mapping[int, Iterable[int]],
) -> float:
    """预测落在该类允许集合内即算对；用于多标签结构（方案 V1 §2 兼容组）。"""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true 与 y_pred 长度不一致")
    if not len(y_true):
        return 0.0
    hits = 0
    for t, p in zip(y_true, y_pred):
        pool = set(allowed.get(int(t), [int(t)]))
        pool.add(int(t))
        hits += int(int(p) in pool)
    return hits / len(y_true)


def class_separation(emb: np.ndarray, labels: Sequence[int]) -> Dict[str, float]:
    """类内平均余弦 vs 类间平均余弦。用于判断"背景主导"。"""
    x = np.asarray(emb, dtype=np.float32)
    y = np.asarray(labels, dtype=int)
    if x.shape[0] != y.shape[0]:
        raise ValueError("emb 与 labels 长度不一致")
    sim = x @ x.T
    n = len(y)
    upper = np.triu_indices(n, k=1)
    same = (y[:, None] == y[None, :])[upper]
    vals = sim[upper]
    intra = float(vals[same].mean()) if same.any() else float("nan")
    inter = float(vals[~same].mean()) if (~same).any() else float("nan")
    return {
        "intra_mean": intra,
        "inter_mean": inter,
        "gap": intra - inter if (intra == intra and inter == inter) else float("nan"),
        "n_pairs_intra": int(same.sum()),
        "n_pairs_inter": int((~same).sum()),
    }
