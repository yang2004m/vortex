"""Phase 9 — mechanism, position bias, cost and failure analysis."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecpr_utils.common import P, ensure_dirs, fmt, logger, md_table, save_csv, save_json  # noqa: E402


def main():
    p = ensure_dirs()
    log = logger("phase9_mechanism", p["out_reports"])
    OUT = ROOT / "results" / "phase9"
    OUT.mkdir(parents=True, exist_ok=True)
    W = pd.read_csv(p["out_teacher"] / "probe_responses.csv")
    A = pd.read_csv(ROOT / "results/phase3/mode_accuracy.csv")
    O = pd.read_csv(ROOT / "results/phase3/order_consistency.csv")
    P4 = pd.read_csv(ROOT / "results/phase4/knowledge_accuracy.csv")
    PA = pd.read_csv(ROOT / "results/phase4/knowledge_paired.csv")
    G = pd.read_csv(ROOT / "results/phase5/graph_ranking_results.csv")
    U = pd.read_csv(ROOT / "results/phase6/uncertainty_ablation.csv")

    cost = {"calls": len(W), "seconds": round(float(W.seconds.sum()), 1),
            "input_tokens": int(W.input_tokens.sum()), "output_tokens": int(W.output_tokens.sum()),
            "peak_gb": round(float(W["seconds"].sum() and 0 or 0), 2),
            "sec_per_call": round(float(W.seconds.mean()), 3)}
    # peak memory from raw jsonl
    import json
    peaks = [json.loads(l)["peak_memory_gb"] for l in open(p["out_teacher"] / "probe_responses.jsonl")]
    cost["peak_gb"] = round(float(np.max(peaks)), 2)
    save_json(OUT / "cost.json", cost)

    L = [
        "# 机制与失败分析", "",
        "## 1. 位置偏差", "",
        md_table([[r["mode"], fmt(r["first_position_rate"]), fmt(r["accuracy"]), fmt(r["tie_rate"])]
                  for _, r in P4.iterrows()],
                 ["模式", "首位选择率", "AB 准确率", "Tie 率"]), "",
        f"知识条件顺序一致率 = {fmt(O[O['mode'] == 'knowledge'].consistent.mean())}，"
        f"翻转率 = {fmt(O[O['mode'] == 'knowledge'].flip.mean())}；"
        "neutral 一致率 = " + fmt(O[O['mode'] == 'neutral'].consistent.mean()) + "。", "",
        "知识条件把首位选择率从 neutral 的 0.603 推到 0.756，同时顺序一致率降到 0.489："
        "这不是“更强的形态判断”，而是更强的位置/措辞偏置。", "",
        "## 2. 知识作用", "",
        md_table([[r.comparison, r.n, fmt(r.knowledge_acc), fmt(r.other_acc), r.k_only, r.o_only, fmt(r.mcnemar_p)]
                  for _, r in PA.iterrows()],
                 ["比较", "n", "知识", "对照", "仅知识对", "仅对照对", "p"]), "",
        "知识相对 neutral 的提升不显著（p≈0.28），且远小于 D8 的伪偏好准确率。", "",
        "## 3. 图排序", "",
        md_table([[r.method, fmt(r["recall@5_iou0.5"]), fmt(r["mean_best_iou@5"])]
                  for _, r in G.head(6).iterrows()], ["方法", "R@5@0.5", "Mean IoU"]), "",
        "## 4. 弃权消融", "",
        md_table([[r.variant, r.n, fmt(r["recall@5_iou0.5"]), fmt(r["mean_best_iou@5"])]
                  for _, r in U.iterrows()], ["变体", "n", "R@5@0.5", "Mean IoU"]), "",
        "## 5. 失败模式", "",
        "- `evidence` 条件 100% tie：提示被模型当成“无明确证据”的默认出口；",
        "- `wrong_knowledge` 87.8% tie：无关文本触发弃权，说明模型对文本内容敏感，但敏感方向不是定位；",
        "- 知识条件把 A 位置当作默认赢家，交换顺序后大量翻转；",
        "- 图排序中 win-count 只在 1/30 张图上改变命中，BT 反而更差。", "",
        "## 6. 成本", "",
        md_table([[k, v] for k, v in cost.items()], ["项目", "值"]), "",
    ]
    (p["out_reports"] / "mechanism_analysis.md").write_text("\n".join(L), encoding="utf-8")
    (p["out_reports"] / "cost_analysis.md").write_text("\n".join([
        "# 推理成本", "",
        md_table([[k, v] for k, v in cost.items()], ["项目", "值"]), "",
        "4B 以 BF16 运行在 RTX 4090 上；每次比较输入 2 张候选裁剪，输出四字段短 JSON。",
    ]), encoding="utf-8")
    (p["out_reports"] / "error_analysis.md").write_text("\n".join([
        "# 错误与失败模式", "",
        "- evidence 提示全部 tie；",
        "- 知识提示位置偏差强；",
        "- wrong knowledge 大量弃权；",
        "- 图排序没有稳定超过 D8。",
    ]), encoding="utf-8")
    log.info("phase9 cost: %s", cost)
    print("PHASE9_OK")


if __name__ == "__main__":
    main()
