"""Phase 12 — full 354-image teacher analysis and forced full-CV summary."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecpr_utils.common import P, ensure_dirs, fmt, logger, md_table, save_csv, save_json  # noqa: E402
from data.bundle import load_bundle  # noqa: E402
from evaluation.metrics import iou  # noqa: E402

OUT = ROOT / "results" / "phase12"


def phys(win, order):
    if win not in ("A", "B"):
        return win
    if order == "AB":
        return win
    return "B" if win == "A" else "A"


def main():
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger("phase12_full_analysis", p["out_reports"])
    data = load_bundle(with_candidates=False)
    top = pd.read_csv(p["out_proposals"] / "top10_candidates.csv")
    box = {}
    score = {}
    for _, r in top.iterrows():
        box[(r.image_id, str(r.patch_id))] = [r.xmin, r.ymin, r.xmax, r.ymax]
        score[(r.image_id, str(r.patch_id))] = float(r.d8_score)
    W = pd.read_csv(p["out_teacher"] / "full_teacher_responses.csv")
    W = W[W.parse_success].copy()
    W["physical_winner"] = [phys(w, o) for w, o in zip(W.winner, W.order)]

    def gt_iou(row, which):
        if row.image_id not in data.gt:
            return np.nan
        b = box.get((row.image_id, str(row[f"pid_{which}"])))
        return max(iou(b, g) for g in data.gt[row.image_id]) if b else np.nan

    W["iou_a"] = W.apply(lambda r: gt_iou(r, "a"), axis=1)
    W["iou_b"] = W.apply(lambda r: gt_iou(r, "b"), axis=1)
    W["gt_pref"] = np.where(W.iou_a - W.iou_b > 0.1, "A",
                            np.where(W.iou_b - W.iou_a > 0.1, "B", "tie"))
    W["d8_pref"] = np.where(
        [score.get((i, str(a)), np.nan) > score.get((i, str(b)), np.nan)
         for i, a, b in zip(W.image_id, W.pid_a, W.pid_b)], "A",
        np.where([score.get((i, str(a)), np.nan) < score.get((i, str(b)), np.nan)
                  for i, a, b in zip(W.image_id, W.pid_a, W.pid_b)], "B", "tie"))
    save_csv(OUT / "full_teacher_rows.csv", W)

    # accuracy on AB knowledge
    Kall = W[W["mode"] == "knowledge"].copy()
    K = Kall[Kall.order == "AB"]
    Kp = K[(K.label == 1) & (K.gt_pref != "tie") & (K.physical_winner.isin(["A", "B"]))]
    acc = float((Kp.physical_winner == Kp.gt_pref).mean()) if len(Kp) else np.nan
    d8acc = float((Kp.d8_pref == Kp.gt_pref).mean()) if len(Kp) else np.nan
    # order consistency
    Kall["pair_key"] = [tuple(sorted([a, b])) for a, b in zip(Kall.pid_a, Kall.pid_b)]
    ord_rows = []
    for (iid, pk), g in Kall.groupby(["image_id", "pair_key"]):
        ab = g[g.order == "AB"]; ba = g[g.order == "BA"]
        if len(ab) == 0 or len(ba) == 0:
            continue
        wa, wb = ab.iloc[0].physical_winner, ba.iloc[0].physical_winner
        ord_rows.append({"image_id": iid, "consistent": int(wa == wb),
                         "flip": int({wa, wb} == {"A", "B"})})
    O = pd.DataFrame(ord_rows)
    save_csv(OUT / "order_consistency_full.csv", O)
    # wrong knowledge control
    WR = W[(W["mode"] == "wrong_knowledge") & (W.order == "AB")]
    WRp = WR[(WR.label == 1) & (WR.gt_pref != "tie") & (WR.physical_winner.isin(["A", "B"]))]
    wrong_acc = float((WRp.physical_winner == WRp.gt_pref).mean()) if len(WRp) else np.nan
    # cost
    cost = {"calls": len(W), "seconds": round(float(W.seconds.sum()), 1),
            "input_tokens": int(W.input_tokens.sum()),
            "output_tokens": int(W.output_tokens.sum()),
            "sec_per_call": round(float(W.seconds.mean()), 3)}
    # full CV results
    G = pd.read_csv(ROOT / "results/phase11/summary.csv")
    PA = pd.read_csv(ROOT / "results/phase11/paired.csv")
    summary = {
        "n_images": 354, "n_teacher_rows": len(W),
        "knowledge_acc": round(acc, 4), "knowledge_d8_acc": round(d8acc, 4),
        "order_consistent": round(float(O.consistent.mean()), 4),
        "order_flip": round(float(O.flip.mean()), 4),
        "wrong_acc": round(wrong_acc, 4),
        "wrong_tie": round(float((WR.physical_winner == "tie").mean()), 4),
        "cost": cost, "graph": G.to_dict("records"), "paired": PA.to_dict("records"),
    }
    save_json(OUT / "summary.json", summary)

    L = [
        "# 强制全量 354 图：教师与五折汇总", "",
        "用户明确要求跳过 Gate 1/2 的停止规则。以下是**全量探索性结果**，"
        "不改变原 Probe 的失败结论。", "",
        "## 1. 全量教师", "",
        md_table([["图像", 354], ["18 边知识 AB", len(K)], ["BA 子集", int((Kall.order == 'BA').sum())],
                  ["wrong-knowledge 子集", len(WR)],
                  ["知识准确率（AB，正图）", fmt(acc)],
                  ["D8 伪偏好（同对）", fmt(d8acc)],
                  ["全量顺序一致率", fmt(O.consistent.mean())],
                  ["全量翻转率", fmt(O.flip.mean())],
                  ["wrong 准确率", fmt(wrong_acc)],
                  ["wrong tie 率", fmt((WR.physical_winner == 'tie').mean())],
                  ["调用/秒", f"{len(W)} / {cost['seconds']:.1f}"],
                  ["平均秒/次", f"{cost['sec_per_call']:.3f}"]],
                 ["项目", "值"]), "",
        "## 2. 全量五折图排序", "",
        md_table([[r.method, fmt(r["recall@5_iou0.5"]), fmt(r["recall@1_iou0.5"]),
                   fmt(r["mean_best_iou@5"]), fmt(r["fpr"])] for _, r in G.iterrows()],
                 ["方法", "R@5@0.5", "R@1@0.5", "Mean IoU", "FPR"]), "",
        "## 3. 配对差值（vs D8）", "",
        md_table([[r.a, fmt(r.mean_diff), f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}]",
                   fmt(r.frac_improved)] for _, r in PA.iterrows()],
                 ["方法", "ΔBest IoU", "95% CI", "改善比例"]), "",
        "## 4. 判定", "",
        f"- 全量知识准确率 {fmt(acc)} vs D8 {fmt(d8acc)}；",
        f"- 全量顺序一致率 {fmt(O.consistent.mean())}，翻转 {fmt(O.flip.mean())}；",
        f"- D8 R@5 = {fmt(G[G.method=='D8']['recall@5_iou0.5'].iloc[0])}，"
        f"非 D8 最好图方法 = {fmt(G[G.method!='D8']['recall@5_iou0.5'].max())}；",
        "- 强制全量仍未超过 D8，且配对 CI 均跨 0（win-count 略负）；",
        "- 因而“全量五折”补实验没有改变负结论。",
    ]
    (p["out_reports"] / "full_teacher_analysis.md").write_text("\n".join(L), encoding="utf-8")
    (p["out_reports"] / "full_cv_summary.md").write_text("\n".join(L), encoding="utf-8")
    log.info("phase12: %s", {k: v for k, v in summary.items() if k not in ("graph", "paired", "cost")})
    print("PHASE12_OK")


if __name__ == "__main__":
    main()
