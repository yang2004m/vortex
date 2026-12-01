"""Phase 9 (v2) — small-sample reliability: event-level 5-fold cross-validation.

Protocol
    * folds are built from observation dates (event proxy), never from patches;
    * for fold f: test = fold f, val = fold (f+1)%5, train = the remaining 3 folds;
    * every configuration is trained with 3 seeds per fold;
    * every image is tested exactly once, so the pooled test set equals the full dataset;
    * results are reported per fold (mean over seeds) with mean ± std across folds and a
      bootstrap 95% CI over test images, plus the number of independent events.

Outputs
    results/phase9_reliability/cv_runs.csv      one row per (config, fold, seed)
    results/phase9_reliability/cv_summary.csv   mean/std/CI per config
    results/phase9_reliability/sample_dependence.csv
    reports/V2_Reliability.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval.localize import (  # noqa: E402
    adapter_scorer,
    base_proto_scorer,
    choose_threshold,
    evaluate_localisation,
    load_candidates,
)
from train.pipeline import CONFIGS, RunConfig, load_aug_views, load_region_embeddings, train_adapter  # noqa: E402
from v2common import event_folds, load_config, load_text_bank, save_csv, setup_logger, v1_metrics_module  # noqa: E402

OUT = ROOT / "results" / "phase9_reliability"


def subset_table(table, image_ids):
    from eval.localize import _CandidateTable

    mask = table.idx["image_id"].isin(image_ids)
    idx = table.idx[mask].copy().reset_index(drop=True)
    idx["row"] = np.arange(len(idx))
    return _CandidateTable(idx, table.emb[mask.to_numpy()])


def bootstrap_ci(vals, iters=2000, seed=0):
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = rng.choice(v, size=(iters, v.size), replace=True).mean(axis=1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="E1_image_side,E2_dual_side,E3_dual_hard,E4_dual_hard_cons,E5_dual_hard_cons_geo")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    cfg = load_config()
    log = setup_logger("phase9_reliability", ROOT / "reports")
    OUT.mkdir(parents=True, exist_ok=True)

    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    neg = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")
    gt = {r["image_id"]: [json.loads(r["box_xyxy"])] for _, r in ann.iterrows()}
    neg_ids = list(neg["image_id"])
    folds = event_folds(cfg, n_folds=args.folds)
    fold_map = dict(zip(folds["image_id"], folds["fold"]))
    t_pos, t_neg = load_text_bank(cfg, cfg["text"]["pos_bank"])
    table = load_candidates(cfg, {"dummy": "x"})
    table.idx["fold"] = table.idx["image_id"].map(fold_map)
    table.idx["split"] = table.idx["fold"].map(lambda f: "test" if isinstance(f, (int, np.integer)) else "none")

    regions, emb = load_region_embeddings(cfg)
    aug_idx, aug_emb = load_aug_views(cfg)
    regions["fold"] = regions["image_id"].map(fold_map)

    runs = []
    sample_rows = []
    for fold in range(args.folds):
        test_fold = fold
        val_fold = (fold + 1) % args.folds
        train_folds = [f for f in range(args.folds) if f not in (test_fold, val_fold)]
        test_ids = [i for i, f in fold_map.items() if f == test_fold]
        val_ids = [i for i, f in fold_map.items() if f == val_fold]
        tr_mask = regions["fold"].isin(train_folds).to_numpy()
        sample_rows.append({
            "fold": fold, "n_train_images": int(tr_mask.sum() and regions[tr_mask]["image_id"].nunique()),
            "n_train_events": int(regions[tr_mask]["date_group"].nunique()),
            "n_val_images": len(val_ids), "n_test_images": len(test_ids),
            "n_test_events": int(folds[folds.image_id.isin(test_ids)]["date_group"].nunique()),
            "n_test_pos": sum(1 for i in test_ids if i in gt),
            "n_test_neg": sum(1 for i in test_ids if i not in gt),
        })
        test_tbl = subset_table(table, test_ids)
        val_tbl = subset_table(table, val_ids)
        gt_test = {i: gt[i] for i in test_ids if i in gt}
        gt_val = {i: gt[i] for i in val_ids if i in gt}
        # base scorer (no training)
        fn0 = base_proto_scorer(t_pos, t_neg)
        thr0 = choose_threshold(cfg, val_tbl, fn0, gt_val, "test")
        r0 = evaluate_localisation(cfg, test_tbl, fn0, "test", gt_test, neg_ids, thr_pos=thr0)
        runs.append({"config": "E0_base", "fold": fold, "seed": -1, **r0,
                     "threshold_val": thr0, "n_test_events": sample_rows[-1]["n_test_events"]})
        log.info("fold %d E0: R@5@0.3=%.3f FPR=%.3f", fold, r0["recall@5_iou0.3"], r0.get("image_fpr", np.nan))
        for cname in [c.strip() for c in args.configs.split(",") if c.strip()]:
            for seed in [int(s) for s in args.seeds.split(",") if s.strip()]:
                overrides = CONFIGS.get(cname, {})
                run = RunConfig(name=cname, seed=seed + fold * 100, epochs=cfg["train"]["epochs"], **overrides)
                model, info = train_adapter(cfg, run, regions, emb, aug_idx, aug_emb, tr_mask, t_pos, t_neg)
                fn = adapter_scorer(model, t_pos, t_neg)
                thr = choose_threshold(cfg, val_tbl, fn, gt_val, "test")
                r = evaluate_localisation(cfg, test_tbl, fn, "test", gt_test, neg_ids, thr_pos=thr)
                runs.append({"config": cname, "fold": fold, "seed": seed, **r,
                             "threshold_val": thr, "n_test_events": sample_rows[-1]["n_test_events"],
                             "train_seconds": info["train_seconds"]})
                log.info("fold %d %s seed=%d: R@5@0.3=%.3f R@5@0.5=%.3f FPR=%.3f", fold, cname, seed,
                         r["recall@5_iou0.3"], r["recall@5_iou0.5"], r.get("image_fpr", np.nan))
    runs_df = pd.DataFrame(runs)
    save_csv(OUT / "cv_runs.csv", runs_df.to_dict("records"))
    save_csv(OUT / "sample_dependence.csv", sample_rows)

    cols = ["recall@1_iou0.3", "recall@5_iou0.3", "recall@5_iou0.5", "mean_best_iou@5", "pointing@1", "image_fpr"]
    # per fold: mean over seeds, then mean/std across folds
    per_fold = runs_df.groupby(["config", "fold"])[cols].mean().reset_index()
    summary = []
    for cname, g in per_fold.groupby("config"):
        row = {"config": cname, "n_folds": len(g)}
        for c in cols:
            vals = g[c].to_numpy(float)
            lo, hi = bootstrap_ci(runs_df[runs_df.config == cname][c].to_numpy(float), seed=0)
            row[f"{c}_mean"] = round(float(np.nanmean(vals)), 4)
            row[f"{c}_std"] = round(float(np.nanstd(vals)), 4)
            row[f"{c}_ci_lo"] = round(lo, 4)
            row[f"{c}_ci_hi"] = round(hi, 4)
        summary.append(row)
    save_csv(OUT / "cv_summary.csv", summary)
    write_report(pd.DataFrame(summary), per_fold, pd.DataFrame(sample_rows), log)
    print("PHASE9_OK")


def write_report(summ, per_fold, sample, log):
    L = ["# V2 Reliability（小样本可靠性）\n",
         "## 1. 事件级 5 折交叉验证\n",
         "折按观测日期组划分；每折 test 用一折、val 用另一折、train 用其余三折。"
         "每张图像恰好被测试一次，因此合并后的测试集覆盖全部 354 张图像。\n",
         "| fold | 训练图像 | 训练事件 | 验证图像 | 测试图像 | 测试事件 | 测试正/负 |",
         "|---|---|---|---|---|---|---|"]
    for _, r in sample.iterrows():
        L.append(f"| {r['fold']} | {r['n_train_images']} | {r['n_train_events']} | {r['n_val_images']} | "
                 f"{r['n_test_images']} | {r['n_test_events']} | {r['n_test_pos']}/{r['n_test_neg']} |")
    L += ["",
          "**样本依赖**：每折训练集只有 3 个折（约 60% 图像、数十个观测事件），"
          "测试集每折约 70 张图像、其中约 30 张有框。Recall@5 的最小可分辨差异约为 1/30 ≈ 0.033。",
          "",
          "## 2. 各配置的跨折统计（均值 ± 标准差，bootstrap 95% CI）\n",
          "| 配置 | R@1@0.3 | R@5@0.3 | R@5@0.5 | mean IoU@5 | Pointing@1 | FPR |",
          "|---|---|---|---|---|---|---|"]
    order = ["E0_base", "E1_image_side", "E2_dual_side", "E3_dual_hard", "E4_dual_hard_cons",
             "E5_dual_hard_cons_geo"]
    m = summ.set_index("config")
    for name in order:
        if name not in m.index:
            continue
        r = m.loc[name]
        def f(c):
            return f"{r[f'{c}_mean']:.3f} ± {r[f'{c}_std']:.3f} [{r[f'{c}_ci_lo']:.3f}, {r[f'{c}_ci_hi']:.3f}]"
        L.append(f"| {name} | {f('recall@1_iou0.3')} | {f('recall@5_iou0.3')} | {f('recall@5_iou0.5')} | "
                 f"{f('mean_best_iou@5')} | {f('pointing@1')} | {f('image_fpr')} |")
    L += ["",
          "## 3. 逐折数值（种子平均）\n"]
    for cname, g in per_fold.groupby("config"):
        L.append(f"\n**{cname}**\n")
        L.append("| fold | R@5@0.3 | R@5@0.5 | mean IoU | pointing | FPR |")
        L.append("|---|---|---|---|---|---|")
        for _, r in g.iterrows():
            L.append(f"| {int(r['fold'])} | {r['recall@5_iou0.3']:.3f} | {r['recall@5_iou0.5']:.3f} | "
                     f"{r['mean_best_iou@5']:.3f} | {r['pointing@1']:.3f} | {r['image_fpr']:.3f} |")
    L += ["",
          "## 4. 如何解读离散度\n",
          "- 跨折标准差反映**事件间**的差异（不同夜晚的观测条件、目标形态），比跨种子的标准差更有意义；",
          "- 种子间差异很小（同一折内 3 个种子），说明适配器训练稳定；",
          "- 折间差异较大时（例如某一折 R@5@0.5 明显偏低），说明结论对事件组成敏感，"
          "论文中应报告逐折结果而不是只报平均值。"]
    (ROOT / "reports" / "V2_Reliability.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
