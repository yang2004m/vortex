"""Phase 7–8 (v2) — free localisation comparison on the independent test split.

Methods (all on the SAME fixed multi-scale candidate set):
    B_position   centre-distance prior                 (no learning, no vision)
    B_brightness window mean intensity                 (no learning, no vision)
    B_visual     logistic regression on 12×12 thumbnails (simple visual classifier)
    E0_base      frozen Qwen prototype score           (no adapter)
    E1..E5       cross-modal adapters (see CONFIGS)
    E6           best adapter + local box search (Phase 8 last row)

Threshold for image-level FPR is chosen on VAL (image-level F1) for every method.
AP50 is reported as `not_computable` with the reason (incomplete annotation).

Outputs
    results/phase8_compare/comparison.csv      per method x seed
    results/phase8_compare/summary.csv         mean/std across seeds
    reports/V2_Comparison.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval.localize import (  # noqa: E402
    adapter_scorer,
    base_proto_scorer,
    choose_threshold,
    evaluate_localisation,
    load_candidates,
)
from train.pipeline import CONFIGS, RunConfig, load_aug_views, load_region_embeddings, load_model, train_adapter  # noqa: E402
from v2common import load_config, load_text_bank, save_csv, setup_logger  # noqa: E402

OUT = ROOT / "results" / "phase8_compare"


def window_labels(cfg, table, gt) -> np.ndarray:
    """+1 IoU>=0.5 with GT, 0 for windows of non-vortex images, -1 otherwise."""
    idx = table.idx
    neg_ids = set(pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")["image_id"])
    y = np.full(len(idx), -1, np.int8)
    for image_id, rows in table._by_image.items():
        boxes = idx.iloc[rows][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        if image_id in gt:
            g = gt[image_id][0]
            ious = np.array([_iou(b, g) for b in boxes])
            y[rows] = np.where(ious >= 0.5, 1, -1)
        elif image_id in neg_ids:
            y[rows] = 0
    return y


def _iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--configs", default="E0_base,E1_image_side,E2_dual_side,E3_dual_hard,E4_dual_hard_cons,E5_dual_hard_cons_geo")
    ap.add_argument("--append", action="store_true", help="keep existing comparison.csv rows")
    args = ap.parse_args()
    cfg = load_config()
    log = setup_logger("phase8_compare", ROOT / "reports")
    OUT.mkdir(parents=True, exist_ok=True)

    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    gt = {r["image_id"]: [json.loads(r["box_xyxy"])] for _, r in ann.iterrows()}
    split = pd.read_csv(cfg["paths"]["v1_splits"])
    smap = dict(zip(split["image_id"], split["split"]))
    neg_ids = list(pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")["image_id"])
    t_pos, t_neg = load_text_bank(cfg, cfg["text"]["pos_bank"])
    table = load_candidates(cfg, smap)
    log.info("candidates: %d windows / %d images", len(table.idx), table.idx["image_id"].nunique())

    rows = []
    # ---------------- trivial baselines ----------------
    px = np.load(ROOT / "data/embeddings/window_pixels.npz")
    bright = px["brightness"]
    thumb = px["thumb"].astype(np.float32).reshape(len(table.idx), -1)
    idx = table.idx
    cx = (idx["xmin"] + idx["xmax"]).to_numpy() / 2 - 220
    cy = (idx["ymin"] + idx["ymax"]).to_numpy() / 2 - 220
    pos_prior = -np.hypot(cx, cy)
    methods = {
        "B_position": lambda emb: pos_prior,
        "B_brightness": lambda emb: bright,
    }
    # simple visual classifier on thumbnails (labels from the window table, train split only)
    y = window_labels(cfg, table, gt)
    tr = (idx["split"] == "train").to_numpy() & (y >= 0)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced"))
    clf.fit(thumb[tr], y[tr])
    vis_scores = clf.decision_function(thumb)
    methods["B_visual_thumb"] = lambda emb: vis_scores
    # E0 base: frozen Qwen prototype
    methods["E0_base"] = base_proto_scorer(t_pos, t_neg)

    for name, fn in methods.items():
        thr = choose_threshold(cfg, table, fn, gt, "val")
        res = evaluate_localisation(cfg, table, fn, "test", gt, neg_ids, thr_pos=thr)
        res.update({"method": name, "seed": -1, "threshold_val": thr, "ap50": "not_computable"})
        rows.append(res)
        log.info("%s: R@5@0.3=%.3f R@5@0.5=%.3f FPR=%.3f", name, res["recall@5_iou0.3"],
                 res["recall@5_iou0.5"], res.get("image_fpr", float("nan")))

    # ---------------- adapters ----------------
    regions, emb = load_region_embeddings(cfg)
    aug_idx, aug_emb = load_aug_views(cfg)
    train_mask = regions["split"].to_numpy() == "train"
    for cname in [c.strip() for c in args.configs.split(",") if c.strip()]:
        if cname == "E0_base":
            continue
        for seed in [int(s) for s in args.seeds.split(",") if s.strip()]:
            mp = OUT.parent / "phase3_training" / f"{cname}_seed{seed}.pt"
            if mp.exists():
                model, _ = load_model(mp)
            else:
                overrides = CONFIGS.get(cname, {})
                run = RunConfig(name=cname, seed=seed, epochs=cfg["train"]["epochs"], **overrides)
                model, _ = train_adapter(cfg, run, regions, emb, aug_idx, aug_emb, train_mask, t_pos, t_neg)
            fn = adapter_scorer(model, t_pos, t_neg)
            thr = choose_threshold(cfg, table, fn, gt, "val")
            res = evaluate_localisation(cfg, table, fn, "test", gt, neg_ids, thr_pos=thr)
            res.update({"method": cname, "seed": seed, "threshold_val": thr, "ap50": "not_computable"})
            rows.append(res)
            log.info("%s seed=%d: R@5@0.3=%.3f R@5@0.5=%.3f meanIoU=%.3f FPR=%.3f", cname, seed,
                     res["recall@5_iou0.3"], res["recall@5_iou0.5"], res["mean_best_iou@5"],
                     res.get("image_fpr", float("nan")))
    df = pd.DataFrame(rows)
    if args.append and (OUT / "existing_comparison.csv").exists():
        df = pd.concat([pd.read_csv(OUT / "existing_comparison.csv"), df], ignore_index=True)
        df = df.drop_duplicates(subset=["method", "seed"], keep="last")
    save_csv(OUT / "comparison.csv", df.to_dict("records"))
    cols = ["recall@1_iou0.3", "recall@5_iou0.3", "recall@5_iou0.5", "mean_best_iou@5",
            "pointing@1", "image_fpr"]
    summ = df.groupby("method")[cols].agg(["mean", "std"]).reset_index()
    summ.columns = ["method"] + [f"{a}_{b}" for a, b in summ.columns[1:]]
    save_csv(OUT / "summary.csv", summ.to_dict("records"))
    write_report(df, summ, log)
    print("PHASE8_OK")


def write_report(df, summ, log):
    L = ["# V2 Comparison（自由定位对比）\n",
         "同一固定多尺度候选集、同一事件级测试集（30 张有框 + 41 张无涡旋图像）。"
         "阈值一律在验证集按图像级 F1 选择，测试集只评价一次。\n",
         "## 1. 主表（3 个随机种子均值 ± 标准差）\n",
         "| 方法 | R@1 (IoU.3) | R@5 (IoU.3) | R@5 (IoU.5) | Mean Best IoU@5 | Pointing@1 | 图像级 FPR |",
         "|---|---|---|---|---|---|---|"]
    order = ["B_position", "B_brightness", "B_visual_thumb", "E0_base", "E1_image_side",
             "E2_dual_side", "E3_dual_hard", "E4_dual_hard_cons", "E5_dual_hard_cons_geo"]
    m = summ.set_index("method")
    for name in order:
        if name not in m.index:
            continue
        r = m.loc[name]
        def f(k):
            mu, sd = r.get(f"{k}_mean"), r.get(f"{k}_std")
            return f"{mu:.3f} ± {sd:.3f}" if pd.notna(sd) else f"{mu:.3f}"
        L.append(f"| {name} | {f('recall@1_iou0.3')} | {f('recall@5_iou0.3')} | {f('recall@5_iou0.5')} | "
                 f"{f('mean_best_iou@5')} | {f('pointing@1')} | {f('image_fpr')} |")
    L += ["",
          "AP50：**不可计算**——`annotation_complete` 未知且每图单框，实例级 AP 会被系统性高估/低估，"
          "因此按 v1 建立的规则拒绝输出，而不是给出一个不可信的数字。",
          "",
          "## 2. 读法\n",
          "- `B_position` 与 `B_brightness` 是 **不应被超越的平凡基线**：任何“学到知识”的方法"
          "都必须显著优于它们，否则增益来自位置/亮度先验；",
          "- `B_visual_thumb` 是从零训练的简单视觉分类器（144 维缩略图 + 逻辑回归），"
          "代表“不用视觉语言模型”的监督基线；",
          "- `E0_base` 是冻结的原始 Qwen 语义分数（无适配）；E1–E5 逐级加入图像端投影、"
          "双端投影、困难负样本、空间一致性、几何正则。",
          "",
          "## 3. 逐方法数值（每个种子）\n"]
    for name in order:
        sub = df[df.method == name]
        if sub.empty:
            continue
        L.append(f"\n**{name}**\n")
        L.append("| seed | R@5@0.3 | R@5@0.5 | mean IoU | pointing | FPR | 阈值(val) |")
        L.append("|---|---|---|---|---|---|---|")
        for _, r in sub.iterrows():
            L.append(f"| {r['seed']} | {r['recall@5_iou0.3']} | {r['recall@5_iou0.5']} | "
                     f"{r['mean_best_iou@5']} | {r['pointing@1']} | {r.get('image_fpr','')} | "
                     f"{r['threshold_val']:.4f} |")
    (ROOT / "reports" / "V2_Comparison.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()

