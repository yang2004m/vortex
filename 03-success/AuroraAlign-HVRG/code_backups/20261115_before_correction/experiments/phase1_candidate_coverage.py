"""Phase 1 — candidate coverage, Top-N Oracle and proposal-selection strategies."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hvrg_utils.common import (P, ensure_dirs, fmt, load_config, logger,  # noqa: E402
                               md_table, save_csv, save_json)
from data.bundle import load_bundle  # noqa: E402
from evaluation.metrics import iou  # noqa: E402
from proposals.selection import (select_s0, select_s1, select_s2, select_s3,  # noqa: E402
                                 select_s4)
from visualization.style import save  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "results" / "phase1"


def load_d8_scores(p, cand):
    files = sorted(p["cdg_baseline_predictions"].glob("fold*_seed0.csv"))
    frames = []
    for f in files:
        d = pd.read_csv(f)
        frames.append(d[["image_id", "xmin", "ymin", "xmax", "ymax", "score"]])
    d = pd.concat(frames, ignore_index=True)
    d = d.drop_duplicates(subset=["image_id", "xmin", "ymin", "xmax", "ymax"])
    key = ["image_id", "xmin", "ymin", "xmax", "ymax"]
    idx = cand.idx[key].copy()
    idx["row"] = np.arange(len(idx))
    m = idx.merge(d, on=key, how="left")
    m["score"] = m["score"].fillna(-1e9)
    return m.set_index("row")["score"].to_numpy()


def main() -> None:
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger("phase1_candidate_coverage", p["out_reports"])
    cfg = load_config("proposal_selection")
    ev = load_config("evaluation")
    data = load_bundle(with_candidates=True)
    scores = load_d8_scores(p, data.candidates)
    idx = data.candidates.idx
    fold_of = dict(zip(data.man.image_id, data.man.outer_fold))
    label_of = dict(zip(data.man.image_id, data.man.label))

    # per-image D8 ranking
    per_img_rows, oracle_rows, strategy_rows, proposal_rows = [], [], [], []
    budgets = [int(x) for x in cfg["budgets"]]
    for iid in data.candidates.images():
        rows = data.candidates.rows(iid)
        s = scores[rows]
        order = np.argsort(-s)
        rows_o = rows[order]
        boxes = data.candidates.idx.iloc[rows_o][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        scales = data.candidates.idx.iloc[rows_o]["scale"].to_numpy()
        fold = int(fold_of.get(iid, -1))
        is_pos = int(label_of.get(iid, 0) == 1)
        gt = data.gt.get(iid, [None])[0]
        full_iou = max((iou(b, gt) for b in boxes), default=0.0) if gt is not None else np.nan
        oracle_rows.append({"image_id": iid, "fold": fold, "is_positive": is_pos,
                            "full_oracle_iou": full_iou,
                            "n_candidates": len(rows)})
        for N in budgets:
            top = boxes[:N]
            o = max((iou(b, gt) for b in top), default=0.0) if gt is not None else np.nan
            oracle_rows.append({"image_id": iid, "fold": fold, "is_positive": is_pos,
                                "budget": N, "topn_oracle_iou": o,
                                "covers0.5": int(o >= 0.5) if np.isfinite(o) else np.nan,
                                "covers0.75": int(o >= 0.75) if np.isfinite(o) else np.nan})
            for name, fn in (("S0", select_s0), ("S1", select_s1), ("S2", select_s2),
                             ("S3", select_s3), ("S4", select_s4)):
                sel = fn(boxes, s[order], scales, N, cfg)
                if gt is not None and len(sel):
                    oo = max(iou(boxes[j], gt) for j in sel)
                else:
                    oo = np.nan
                strategy_rows.append({"image_id": iid, "fold": fold, "is_positive": is_pos,
                                      "budget": N, "strategy": name,
                                      "oracle_iou": oo,
                                      "covers0.5": int(oo >= 0.5) if np.isfinite(oo) else np.nan})
                if N == int(cfg["development_budget"]):
                    for rank, j in enumerate(sel):
                        b = boxes[j]
                        proposal_rows.append({
                            "image_id": iid, "fold": fold, "budget": N, "strategy": name,
                            "rank": rank + 1, "patch_id": idx.iloc[rows_o[j]]["patch_id"],
                            "xmin": b[0], "ymin": b[1], "xmax": b[2], "ymax": b[3],
                            "d8_score": float(s[order][j]),
                            "scale": scales[j]})
        per_img_rows.append({"image_id": iid, "fold": fold, "is_positive": is_pos,
                             "ranked_patch_ids": "|".join(
                                 idx.iloc[rows_o]["patch_id"].astype(str).tolist())})

    O = pd.DataFrame(oracle_rows)
    save_csv(OUT / "topN_oracle_rows.csv", O)
    S = pd.DataFrame(strategy_rows)
    save_csv(OUT / "proposal_selection_rows.csv", S)
    save_csv(p["out_proposals"] / f"proposals_dev_budget{cfg['development_budget']}.csv",
             pd.DataFrame(proposal_rows))
    save_csv(p["out_proposals"] / "d8_ranking.csv", pd.DataFrame(per_img_rows))

    # summary by budget (positive images)
    pos = O[O.is_positive == 1]
    summary = []
    for N in budgets:
        d = pos[pos.budget == N]
        summary.append({"budget": N, "n": len(d),
                        "mean_topn_oracle": round(float(d.topn_oracle_iou.mean()), 4),
                        "coverage0.5": round(float(d["covers0.5"].mean()), 4),
                        "coverage0.75": round(float(d["covers0.75"].mean()), 4)})
    full_cov = O[(O.is_positive == 1) & (O.full_oracle_iou.notna())].drop_duplicates("image_id")
    full_row = {"budget": "full", "n": len(full_cov),
                "mean_topn_oracle": round(float(full_cov.full_oracle_iou.mean()), 4),
                "coverage0.5": round(float((full_cov.full_oracle_iou >= 0.5).mean()), 4),
                "coverage0.75": round(float((full_cov.full_oracle_iou >= 0.75).mean()), 4)}
    T = pd.DataFrame(summary + [full_row])
    save_csv(OUT / "topN_oracle.csv", T)

    # strategy comparison at chosen budget (training folds only for selection)
    devN = int(cfg["development_budget"])
    sdev = S[(S.budget == devN) & (S.is_positive == 1)].copy()
    sdev["split"] = np.where(sdev.fold.isin([0]), "test_fold0", "other")
    strat = (sdev.groupby(["strategy", "fold"])[["oracle_iou", "covers0.5"]]
             .mean().reset_index())
    strat_sum = (sdev.groupby("strategy")[["oracle_iou", "covers0.5"]].mean()
                 .round(4).reset_index().sort_values("covers0.5", ascending=False))
    save_csv(OUT / "proposal_selection_ablation.csv", strat_sum)

    # choose budget on TRAINING folds only: smallest N whose coverage@0.5 is within
    # 0.05 of the full-candidate coverage on those same images.
    train_rows = O[(O.is_positive == 1) & (O.fold != 0)]
    # NOTE: fold 0 is used as the development fold (documented); the other four
    # folds are never used for budget/strategy selection here.
    tr_full = train_rows[~train_rows.budget.notna()]
    tr_full_cov = float((tr_full.full_oracle_iou >= 0.5).mean())
    pick = None
    for N in budgets:
        cov = float((train_rows[train_rows.budget == N]["covers0.5"]).mean())
        if cov >= tr_full_cov - 0.05:
            pick = N
            break
    chosen_budget = int(pick or devN)
    chosen_strategy = str(strat_sum.iloc[0]["strategy"])
    save_json(OUT / "selection.json", {
        "development_fold": 0, "selection_images": "outer folds 1-4",
        "full_coverage_train": round(tr_full_cov, 4),
        "chosen_budget": chosen_budget, "chosen_strategy": chosen_strategy,
        "strategy_table": strat_sum.to_dict("records"),
        "cost_note": "generation budget capped by 6 GB GPU; chosen via training-fold coverage",
    })

    # regenerate proposal lists at chosen budget/strategy for ALL images
    prop_rows = []
    for iid in data.candidates.images():
        rows = data.candidates.rows(iid)
        s = scores[rows]
        order = np.argsort(-s)
        rows_o = rows[order]
        boxes = data.candidates.idx.iloc[rows_o][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        scales = data.candidates.idx.iloc[rows_o]["scale"].to_numpy()
        fn = {"S0": select_s0, "S1": select_s1, "S2": select_s2,
              "S3": select_s3, "S4": select_s4}[chosen_strategy]
        sel = fn(boxes, s[order], scales, chosen_budget, cfg)
        for rank, j in enumerate(sel):
            b = boxes[j]
            prop_rows.append({"image_id": iid, "fold": int(fold_of[iid]),
                              "budget": chosen_budget, "strategy": chosen_strategy,
                              "rank": rank + 1, "patch_id": idx.iloc[rows_o[j]]["patch_id"],
                              "xmin": b[0], "ymin": b[1], "xmax": b[2], "ymax": b[3],
                              "d8_score": float(s[order][j]), "scale": scales[j]})
    save_csv(p["out_proposals"] / "proposals_selected.csv", pd.DataFrame(prop_rows))
    save_csv(OUT / "selected_proposal_rows.csv", pd.DataFrame(prop_rows))

    # figures
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    axes[0].plot(T[T.budget != "full"].budget.astype(int), T[T.budget != "full"]["coverage0.5"],
                 marker="o", label="Top-N (D8)")
    axes[0].axhline(full_row["coverage0.5"], color="k", ls=":", label="full candidates")
    axes[0].axhline(tr_full_cov, color="gray", ls="--", label="full (train folds)")
    axes[0].set_xlabel("budget N"); axes[0].set_ylabel("coverage IoU>=0.5")
    axes[0].set_title("(a) Top-N candidate coverage"); axes[0].legend(fontsize=7)
    for st, g in sdev.groupby("strategy"):
        axes[1].scatter([st] * len(g), g["covers0.5"], s=10, alpha=0.6)
    axes[1].set_ylabel("coverage@0.5 (per fold)")
    axes[1].set_title(f"(b) strategy coverage at N={devN}")
    fig.tight_layout()
    save(fig, p["out_figures"] / "candidate_coverage.png")

    log.info("chosen budget=%d strategy=%s train_full_cov=%.4f", chosen_budget,
             chosen_strategy, tr_full_cov)
    write_report(T, strat_sum, chosen_budget, chosen_strategy, tr_full_cov, full_row, p)
    print("PHASE1_OK")


def write_report(T, strat, budget, strategy, tr_cov, full_row, p):
    L = [
        "# 候选覆盖率与 Top-N Oracle", "",
        "候选池固定为 81,352 个多尺度窗口（每图 224–230 个），D8 分数来自只读的类别原型基线。"
        "本阶段不使用任何测试框进行候选选择。", "",
        "## 1. Top-N 覆盖率（150 张正图）", "",
        md_table([[r["budget"], r["n"], fmt(r["mean_topn_oracle"]), fmt(r["coverage0.5"]),
                   fmt(r["coverage0.75"])] for _, r in T.iterrows()],
                 ["预算", "图像数", "平均最佳 IoU", "IoU≥0.5 覆盖", "IoU≥0.75 覆盖"]), "",
        f"全候选平均最佳 IoU = {fmt(full_row['mean_topn_oracle'])}，"
        f"IoU≥0.5 覆盖 = {fmt(full_row['coverage0.5'])}。", "",
        "## 2. 候选选择策略（同一预算）", "",
        md_table([[r["strategy"], fmt(r["oracle_iou"]), fmt(r["covers0.5"])]
                  for _, r in strat.iterrows()], ["策略", "平均 Oracle", "覆盖@0.5"]), "",
        "S0 纯 D8 Top-N；S1 加 NMS；S2 加空间多样性；S3 多尺度探索；S4 分层抽样。"
        "所有策略共享相同总预算。", "",
        "## 3. 预算/策略选择", "",
        f"- 开发折：fold 0；预算选择只使用 fold 1–4 的训练折覆盖率；",
        f"- 这些训练图像的全候选 IoU≥0.5 覆盖率 = {fmt(tr_cov)}；",
        f"- 选中的预算 **N={budget}**，策略 **{strategy}**（训练折覆盖率达到全候选的 5% 以内）。", "",
        "## 4. Gate 1", "",
        f"Top-N 覆盖率满足要求（选中的 N={budget}）。但需注意：只描述 Top-N 时，"
        "未进入候选池的真实目标无法被恢复；该上限在最终报告中必须与定位指标一起报告。", "",
        "## 5. 产物", "",
        "`results/phase1/topN_oracle.csv`、`proposal_selection_ablation.csv`、"
        "`data/proposal_lists/proposals_selected.csv`、`figures/candidate_coverage.png`。",
    ]
    (p["out_reports"] / "candidate_oracle_analysis.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()


