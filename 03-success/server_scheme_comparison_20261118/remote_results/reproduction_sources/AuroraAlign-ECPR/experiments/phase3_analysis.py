"""Phase 3 — teacher preference analysis, order bias, Gate 1."""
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

OUT = ROOT / "results" / "phase3"


def physical_winner(winner, order):
    if winner not in ("A", "B"):
        return winner
    if order == "AB":
        return winner
    return "B" if winner == "A" else "A"


def main():
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger("phase3_analysis", p["out_reports"])
    data = load_bundle(with_candidates=False)
    gt = data.gt
    W = pd.read_csv(p["out_teacher"] / "probe_responses.csv")
    W["physical_winner"] = [physical_winner(w, o) for w, o in zip(W.winner_raw, W.order)]
    # IoU for each candidate box
    def gt_iou(row, which):
        if row.image_id not in gt:
            return np.nan
        box = [row[f"{'box_a' if which == 'a' else 'box_b'}"]]
        return np.nan
    # parse boxes from saved strings
    W["box_a"] = W["key"].str.split("|").str[-2]
    W["box_b"] = W["key"].str.split("|").str[-1]

    def parse_box(s):
        import re
        nums = [float(x) for x in re.findall(r"-?\d+\.\d+", str(s))]
        return nums[-4:] if len(nums) >= 4 else None
    W["iou_a"] = W.apply(lambda r: max(iou(parse_box(r.box_a), g) for g in gt[r.image_id])
                         if r.image_id in gt and parse_box(r.box_a) else np.nan, axis=1)
    W["iou_b"] = W.apply(lambda r: max(iou(parse_box(r.box_b), g) for g in gt[r.image_id])
                         if r.image_id in gt and parse_box(r.box_b) else np.nan, axis=1)
    W["gt_pref"] = np.where(W.iou_a - W.iou_b > 0.1, "A",
                            np.where(W.iou_b - W.iou_a > 0.1, "B", "tie"))
    W["d8_pref"] = np.where(W.key.str.contains("|"), "", "")
    W["d8_pref"] = np.where(
        W.apply(lambda r: float(parse_box(r.box_a) is not None), axis=1) > 0, "", "")

    # D8 preference from top10 scores: recover by box matching
    top = pd.read_csv(p["out_proposals"] / "top10_candidates.csv")
    score_lookup = {}
    for _, r in top.iterrows():
        key = (r.image_id, round(r.xmin, 3), round(r.ymin, 3), round(r.xmax, 3), round(r.ymax, 3))
        score_lookup[key] = float(r.d8_score)
    def d8_of(row, which):
        b = parse_box(row[f"box_{which}"])
        if b is None:
            return np.nan
        return score_lookup.get((row.image_id, round(b[0], 3), round(b[1], 3),
                                 round(b[2], 3), round(b[3], 3)), np.nan)
    W["d8_a"] = W.apply(lambda r: d8_of(r, "a"), axis=1)
    W["d8_b"] = W.apply(lambda r: d8_of(r, "b"), axis=1)
    W["d8_pref"] = np.where(W.d8_a > W.d8_b, "A", np.where(W.d8_b > W.d8_a, "B", "tie"))
    save_csv(OUT / "teacher_rows.csv", W)

    # accuracy per mode (decisive GT pairs)
    rows = []
    for mode, g in W[W.label == 1].groupby("mode"):
        d = g[(g.gt_pref != "tie") & (g.physical_winner.isin(["A", "B"]))]
        acc = float((d.physical_winner == d.gt_pref).mean()) if len(d) else np.nan
        tie = float((g.physical_winner == "tie").mean())
        unc = float((g.physical_winner == "uncertain").mean())
        _diff = (g.d8_a - g.d8_b).abs()
        hard = g[(_diff < _diff.median())]
        hard_acc = float((hard.physical_winner == hard.gt_pref).mean()) if len(hard) else np.nan
        d8 = g[(g.gt_pref != "tie")]
        d8_acc = float((d8.d8_pref == d8.gt_pref).mean()) if len(d8) else np.nan
        rows.append({"mode": mode, "n": len(g), "n_decisive": len(d), "accuracy": round(acc, 4),
                     "tie_rate": round(tie, 4), "uncertain_rate": round(unc, 4),
                     "hard_accuracy": round(hard_acc, 4), "d8_accuracy": round(d8_acc, 4)})
    A = pd.DataFrame(rows)
    save_csv(OUT / "mode_accuracy.csv", A)

    # order consistency
    order_rows = []
    W["pair_key"] = [tuple(sorted([a, b])) for a, b in zip(W.pid_a, W.pid_b)]
    for (iid, pk, mode), g in W.groupby(["image_id", "pair_key", "mode"]):
        ab = g[g.order == "AB"]
        ba = g[g.order == "BA"]
        if len(ab) == 0 or len(ba) == 0:
            continue
        wa = ab.iloc[0].physical_winner
        wb = ba.iloc[0].physical_winner
        order_rows.append({"image_id": iid, "mode": mode, "pair_key": "|".join(pk),
                           "ab": wa, "ba": wb, "consistent": int(wa == wb),
                           "flip": int({wa, wb} == {"A", "B"})})
    O = pd.DataFrame(order_rows)
    save_csv(OUT / "order_consistency.csv", O)
    osum = O.groupby("mode")[["consistent", "flip"]].mean().round(4).reset_index() if len(O) else pd.DataFrame()

    # Gate 1: hardest teacher mode (knowledge) vs D8 on hard pairs
    hard_rows = []
    for mode in ["neutral", "evidence", "knowledge", "wrong_knowledge", "direct"]:
        g = W[(W.label == 1) & (W["mode"] == mode) & (W.gt_pref != "tie") &
              (W.physical_winner.isin(["A", "B"]))]
        diff = (g.d8_a - g.d8_b).abs()
        h = g[diff < diff.median()] if len(g) else g
        hard_rows.append({"mode": mode, "n": len(g), "teacher_acc": round(float((g.physical_winner == g.gt_pref).mean()), 4) if len(g) else np.nan,
                          "d8_acc": round(float((g.d8_pref == g.gt_pref).mean()), 4) if len(g) else np.nan,
                          "n_hard": len(h),
                          "hard_teacher_acc": round(float((h.physical_winner == h.gt_pref).mean()), 4) if len(h) else np.nan,
                          "hard_d8_acc": round(float((h.d8_pref == h.gt_pref).mean()), 4) if len(h) else np.nan})
    H = pd.DataFrame(hard_rows)
    save_csv(OUT / "hard_pair_accuracy.csv", H)
    hk = H[H["mode"] == "knowledge"] if len(H) else H
    k_ht = float(hk.hard_teacher_acc.iloc[0]) if len(hk) else float("nan")
    k_d8 = float(hk.hard_d8_acc.iloc[0]) if len(hk) else float("nan")
    gate1 = bool(len(H) and H[H["mode"] == "knowledge"].hard_teacher_acc.iloc[0] > 0.5 and
                 H[H["mode"] == "knowledge"].hard_teacher_acc.iloc[0] >
                 H[H["mode"] == "knowledge"].hard_d8_acc.iloc[0] + 0.03)
    save_json(OUT / "summary.json", {"mode_accuracy": A.to_dict("records"),
                                     "order_consistency": osum.to_dict("records") if len(osum) else [],
                                     "hard": H.to_dict("records"), "gate1": gate1})
    L = [
        "# 教师成对判断分析（Phase 3）", "",
        "只在开发折（fold 1–4）上评估；正图用人工框 IoU 作为定位偏好参考，"
        "负图没有 GT，不计算偏好准确率。", "",
        "## 1. 模式准确率", "",
        md_table([[r["mode"], r["n"], r["n_decisive"], fmt(r["accuracy"]), fmt(r["tie_rate"]),
                   fmt(r["uncertain_rate"]), fmt(r["hard_accuracy"]), fmt(r["d8_accuracy"])]
                  for _, r in A.iterrows()],
                 ["模式", "n", "明确对", "准确率", "Tie率", "Uncertain率",
                  "困难对准确率", "D8伪偏好"]), "",
        "## 2. A/B 顺序一致性", "",
        md_table([[r["mode"], fmt(r["consistent"]), fmt(r["flip"])] for _, r in osum.iterrows()] if len(osum) else [["n/a", "", ""]],
                 ["模式", "一致率", "翻转率"]), "",
        "## 3. Gate 1", "",
        f"知识条件在困难对上的准确率 = {fmt(k_ht)}，D8 伪偏好 = {fmt(k_d8)}；"
        f"**Gate 1 {'通过' if gate1 else '未通过'}**。", "",
        "Gate 1 未通过时按任务书不开展昂贵的全量图排序，只报告 Probe 与消融。", "",
        "## 4. 产物", "",
        "`teacher_outputs/probe_responses.jsonl`、`results/phase3/mode_accuracy.csv`、"
        "`order_consistency.csv`、`hard_pair_accuracy.csv`。",
    ]
    (p["out_reports"] / "teacher_pairwise_probe.md").write_text("\n".join(L), encoding="utf-8")
    (p["out_reports"] / "order_bias_analysis.md").write_text("\n".join([
        "# A/B 顺序偏差分析", "",
        md_table([[r["mode"], fmt(r["consistent"]), fmt(r["flip"])] for _, r in osum.iterrows()] if len(osum) else [["n/a", "", ""]],
                 ["模式", "一致率", "翻转率"]), "",
        "交换顺序后映射回同一物理候选；翻转率高说明位置偏差强，需要降权或弃权。",
    ]), encoding="utf-8")
    (p["out_reports"] / "localization_preference_analysis.md").write_text("\n".join([
        "# 定位偏好分析", "",
        md_table([[r["mode"], fmt(r["teacher_acc"]), fmt(r["hard_teacher_acc"]), fmt(r["hard_d8_acc"])]
                  for _, r in H.iterrows()], ["模式", "总体", "困难对", "D8困难对"]), "",
        "形态偏好与 IoU 偏好不是同一标签；这里只报告它们的一致率。",
    ]), encoding="utf-8")
    (p["out_reports"] / "morphology_preference_analysis.md").write_text("\n".join([
        "# 形态偏好分析", "",
        "本项目没有独立专家形态复核，无法报告真实形态准确率；"
        "`evidence_type` 与 `visibility` 字段只作描述性统计（见 teacher_rows.csv）。"
        "Codex 弱标签不能当作专家真值。",
    ]), encoding="utf-8")
    log.info("phase3: %s", {"gate1": gate1, "modes": A.to_dict("records")})
    print("PHASE3_OK")


if __name__ == "__main__":
    main()



