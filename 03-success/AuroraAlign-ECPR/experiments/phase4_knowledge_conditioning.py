"""Phase 4 — knowledge conditioning ablation and paired comparisons."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecpr_utils.common import P, ensure_dirs, fmt, logger, md_table, save_csv, save_json  # noqa: E402
from data.bundle import load_bundle  # noqa: E402
from evaluation.metrics import iou  # noqa: E402

OUT = ROOT / "results" / "phase4"


def parse_box(s):
    nums = [float(x) for x in re.findall(r"-?\d+\.\d+", str(s))]
    return nums[-4:] if len(nums) >= 4 else None


def phys(win, order):
    if win not in ("A", "B"):
        return win
    if order == "AB":
        return win
    return "B" if win == "A" else "A"


def main():
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger("phase4_knowledge", p["out_reports"])
    data = load_bundle(with_candidates=False)
    W = pd.read_csv(p["out_teacher"] / "probe_responses.csv")
    W = W[W.order == "AB"].copy()
    W["box_a"] = W.key.str.split("|").str[-2]
    W["box_b"] = W.key.str.split("|").str[-1]
    W["physical_winner"] = [phys(w, o) for w, o in zip(W.winner_raw, W.order)]
    W["iou_a"] = W.apply(lambda r: max(iou(parse_box(r.box_a), g) for g in data.gt[r.image_id])
                         if r.image_id in data.gt else np.nan, axis=1)
    W["iou_b"] = W.apply(lambda r: max(iou(parse_box(r.box_b), g) for g in data.gt[r.image_id])
                         if r.image_id in data.gt else np.nan, axis=1)
    W["gt_pref"] = np.where(W.iou_a - W.iou_b > 0.1, "A",
                            np.where(W.iou_b - W.iou_a > 0.1, "B", "tie"))
    W["pair_key"] = [tuple(sorted([a, b])) for a, b in zip(W.pid_a, W.pid_b)]
    save_csv(OUT / "conditioning_rows.csv", W)

    rows = []
    for mode, g in W[W.label == 1].groupby("mode"):
        d = g[(g.gt_pref != "tie") & (g.physical_winner.isin(["A", "B"]))]
        rows.append({"mode": mode, "n": len(g), "decisive": len(d),
                     "accuracy": round(float((d.physical_winner == d.gt_pref).mean()), 4) if len(d) else np.nan,
                     "tie_rate": round(float((g.physical_winner == "tie").mean()), 4),
                     "uncertain_rate": round(float((g.physical_winner == "uncertain").mean()), 4),
                     "first_position_rate": round(float((g.physical_winner == "A").mean()), 4)})
    A = pd.DataFrame(rows)
    save_csv(OUT / "knowledge_accuracy.csv", A)

    # paired knowledge vs other modes on identical decisive pairs
    piv = {}
    for mode in ["knowledge", "neutral", "wrong_knowledge", "direct", "evidence"]:
        g = W[(W["mode"] == mode) & (W.label == 1) & (W.gt_pref != "tie") &
              (W.physical_winner.isin(["A", "B"]))].copy()
        g["correct"] = (g.physical_winner == g.gt_pref).astype(int)
        piv[mode] = g.set_index(["image_id", "pair_key"])["correct"]
    pairs = []
    for other in ["neutral", "wrong_knowledge", "direct", "evidence"]:
        if "knowledge" not in piv or other not in piv:
            continue
        j = pd.concat([piv["knowledge"].rename("k"), piv[other].rename("o")], axis=1).dropna()
        b = int(((j.k == 1) & (j.o == 0)).sum())
        c = int(((j.k == 0) & (j.o == 1)).sum())
        pairs.append({"comparison": f"knowledge_vs_{other}", "n": len(j),
                      "knowledge_acc": round(float(j.k.mean()), 4),
                      "other_acc": round(float(j.o.mean()), 4),
                      "k_only": b, "o_only": c,
                      "mcnemar_p": round(float(min(1.0, 2 * __import__("scipy.stats", fromlist=["binom"]).binom.cdf(
                          min(b, c), b + c, 0.5))) if b + c else 1.0, 4)})
    P = pd.DataFrame(pairs)
    save_csv(OUT / "knowledge_paired.csv", P)
    save_json(OUT / "summary.json", {"accuracy": A.to_dict("records"), "paired": P.to_dict("records")})

    L = [
        "# 科学文本条件作用", "",
        "同一批候选对、同一图像，只改变提示中的科学文本条件；"
        "正图用人工框 IoU 偏好作参考，负图没有 GT。", "",
        "## 1. 各条件", "",
        md_table([[r["mode"], r["n"], r["decisive"], fmt(r["accuracy"]), fmt(r["tie_rate"]),
                   fmt(r["uncertain_rate"]), fmt(r["first_position_rate"])]
                  for _, r in A.iterrows()],
                 ["模式", "n", "明确", "准确率", "Tie", "Uncertain", "首位选择率"]), "",
        "## 2. 配对比较", "",
        md_table([[r.comparison, r.n, fmt(r.knowledge_acc), fmt(r.other_acc),
                   r.k_only, r.o_only, fmt(r.mcnemar_p)] for _, r in P.iterrows()],
                 ["比较", "n", "知识", "对照", "仅知识对", "仅对照对", "McNemar p"]), "",
        "## 3. 判断", "",
        "- 真实知识相对 neutral 有提高，但不稳定，且仍未超过 D8 的伪偏好；",
        "- wrong_knowledge 产生大量 tie（模型对无关文本选择弃权），说明文本内容并非完全无关；",
        "- evidence 条件全部 tie，属于提示/模型失败模式，不能解释为“无证据”。",
    ]
    (p["out_reports"] / "knowledge_conditioning.md").write_text("\n".join(L), encoding="utf-8")
    (p["out_reports"] / "knowledge_ablation.md").write_text("\n".join(L), encoding="utf-8")
    log.info("phase4: %s", A.to_dict("records"))
    print("PHASE4_OK")


if __name__ == "__main__":
    main()
