# -*- coding: utf-8 -*-
"""P1 归因诊断（不调用模型，只读已保存的嵌入）。

回答两个问题：
1. 抛开文本，图像嵌入本身能否按形态聚类？→ 按几何组留出的最近质心分类。
2. 文本侧是否存在"全局吸引子"？→ 去掉每组在全体样本上的均值偏移后重新 top-1。

几何组留出很关键：同组亮暗两版几乎相同，若只留出单样本，质心会记住它。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "p1_stageA"


def load() -> tuple[dict, dict]:
    res = json.loads((OUT / "result.json").read_text(encoding="utf-8"))
    npz = np.load(OUT / "embeddings.npz", allow_pickle=False)
    return res, {k: npz[k] for k in npz.files}


def centroids_loo_group(emb: np.ndarray, labels: np.ndarray, groups: np.ndarray, n_labels: int):
    """按几何组留出的最近质心预测。"""
    preds = np.zeros(len(labels), dtype=int)
    for i in range(len(labels)):
        mask = groups != groups[i]
        cents = np.zeros((n_labels, emb.shape[1]), dtype=np.float64)
        for c in range(n_labels):
            sel = mask & (labels == c)
            if not sel.any():
                cents[c] = np.nan
                continue
            mean = emb[sel].mean(axis=0)
            cents[c] = mean / (np.linalg.norm(mean) + 1e-12)
        sims = np.where(np.isnan(cents[:, 0]), -2.0, emb[i] @ np.nan_to_num(cents).T)
        preds[i] = int(np.argmax(sims))
    return preds


def main() -> int:
    sys.path.insert(0, str(ROOT))
    from src.semantic_eval import macro_f1_report

    res, npz = load()
    gids = res["group_ids"]
    gid_to_idx = {g: i for i, g in enumerate(gids)}
    report = {}

    for variant in ("normal", "tight", "context"):
        emb = npz[f"emb_{variant}"].astype(np.float64)
        meta = [json.loads(s) for s in npz[f"meta_{variant}"].tolist()]
        labels = np.array([gid_to_idx[m["category"]] for m in meta])
        groups = np.array([m["group"] for m in meta])

        # 1) 纯图像：按几何组留出的最近质心
        pred_img = centroids_loo_group(emb, labels, groups, len(gids))
        rep_img = macro_f1_report(labels, pred_img, len(gids))

        # 2) 文本：去掉每组均值偏移后的 top-1（仅诊断，不用于正式结果）
        sim = np.asarray(res["variants"][variant]["sim_matrix"], dtype=float)
        sim_adj = sim - sim.mean(axis=0, keepdims=True)
        pred_adj = np.argmax(sim_adj, axis=1)
        rep_adj = macro_f1_report(labels, pred_adj, len(gids))

        report[variant] = {
            "image_only_centroid": {
                "accuracy": rep_img.accuracy,
                "macro_f1": rep_img.macro_f1,
                "per_class_f1": {gids[c]: v["f1"] for c, v in rep_img.per_class.items()},
            },
            "text_bias_corrected": {
                "accuracy": rep_adj.accuracy,
                "macro_f1": rep_adj.macro_f1,
                "per_class_f1": {gids[c]: v["f1"] for c, v in rep_adj.per_class.items()},
            },
            "text_raw": {
                "accuracy": res["variants"][variant]["accuracy"],
                "macro_f1": res["variants"][variant]["macro_f1"],
            },
        }
        print(f"[{variant}]")
        print(f"  image-only  (group-LOO centroid): acc={rep_img.accuracy:.3f} F1={rep_img.macro_f1:.3f}")
        print(f"  text bias-corrected            : acc={rep_adj.accuracy:.3f} F1={rep_adj.macro_f1:.3f}")
        print(f"  text raw                       : acc={report[variant]['text_raw']['accuracy']:.3f} "
              f"F1={report[variant]['text_raw']['macro_f1']:.3f}")
        top = sorted(((v["f1"], gids[c]) for c, v in rep_img.per_class.items()), reverse=True)
        print("  image-only per-class F1 top5:", [(g, round(f, 2)) for f, g in top[:5]])

    (OUT / "attribution.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT / "attribution.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
