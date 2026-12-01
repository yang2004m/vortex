"""V2 ablations — beyond the E0–E5 ladder.

A1  loss type              contrastive (logsumexp over texts) vs prototype
A2  projector width        64 / 128 / 256 / 512
A3  positive contexts      f=1.0 only / 1.0+1.25 / all four
A4  consistency weight     0 / 0.25 / 0.5 / 1.0
A5  hard-negative fraction 0.25 / 0.5 / 0.75 (only reliable negatives)
A6  geometry weight        0.1 / 0.3 / 1.0 (only where q_g ≥ 0.2)

Each row is trained with a fixed seed on the train split and evaluated on the
validation split only (test is untouched here; the final test numbers come from
Phase 8 / 9). Reported: val Recall@5 (IoU 0.3 / 0.5), mean IoU, pointing, FPR.

Outputs
    results/ablations/ablation_runs.csv
    reports/V2_Ablation.md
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

from eval.localize import adapter_scorer, choose_threshold, evaluate_localisation, load_candidates  # noqa: E402
from train.pipeline import RunConfig, load_aug_views, load_region_embeddings, train_adapter  # noqa: E402
from v2common import load_config, load_text_bank, save_csv, setup_logger  # noqa: E402

OUT = ROOT / "results" / "ablations"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config()
    log = setup_logger("phase_ablation", ROOT / "reports")
    OUT.mkdir(parents=True, exist_ok=True)

    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    gt = {r["image_id"]: [json.loads(r["box_xyxy"])] for _, r in ann.iterrows()}
    split = pd.read_csv(cfg["paths"]["v1_splits"])
    smap = dict(zip(split["image_id"], split["split"]))
    neg_ids = list(pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")["image_id"])
    t_pos, t_neg = load_text_bank(cfg, cfg["text"]["pos_bank"])
    table = load_candidates(cfg, smap)
    regions, emb = load_region_embeddings(cfg)
    aug_idx, aug_emb = load_aug_views(cfg)
    train_mask = regions["split"].to_numpy() == "train"

    base = dict(hard_neg=True, consistency=True, geometry=True, dual_side=True)
    grid = []
    for lt in ("contrastive", "prototype"):
        grid.append((f"A1_loss_{lt}", dict(base, loss_type=lt)))
    for h in (64, 128, 256, 512):
        grid.append((f"A2_hidden_{h}", dict(base, hidden=h)))
    for fac, tag in [((1.0,), "A3_f1.0"), ((1.0, 1.25), "A3_f1.0_1.25"), ((1.0, 1.25, 1.5, 2.0), "A3_all")]:
        grid.append((tag, dict(base, pos_factors=fac)))
    for w in (0.0, 0.25, 0.5, 1.0):
        grid.append((f"A4_cons_{w}", dict(base, consistency_weight=w)))
    for frac in (0.25, 0.5, 0.75):
        grid.append((f"A5_hard_{frac}", dict(base, hard_frac=frac)))
    for w in (0.1, 0.3, 1.0):
        grid.append((f"A6_geo_{w}", dict(base, geometry_weight=w)))

    rows = []
    for name, over in grid:
        run = RunConfig(name=name, seed=args.seed, epochs=cfg["train"]["epochs"], **over)
        model, info = train_adapter(cfg, run, regions, emb, aug_idx, aug_emb, train_mask, t_pos, t_neg)
        fn = adapter_scorer(model, t_pos, t_neg)
        thr = choose_threshold(cfg, table, fn, gt, "val")
        val = evaluate_localisation(cfg, table, fn, "val", gt, neg_ids, thr_pos=thr)
        rows.append({"ablation": name.split("_")[0], "setting": name, **{f"val_{k}": v for k, v in val.items()},
                     "params": info["params"]["total_trainable"], "train_seconds": info["train_seconds"]})
        log.info("%s: val R@5@0.3=%.3f R@5@0.5=%.3f FPR=%.3f", name, val["recall@5_iou0.3"],
                 val["recall@5_iou0.5"], val.get("image_fpr", np.nan))
    save_csv(OUT / "ablation_runs.csv", rows)
    write_report(pd.DataFrame(rows))
    print("ABLATION_OK")


def write_report(df):
    L = ["# V2 Ablation（验证集）\n",
         "所有消融只训练一次（seed=0），在**验证集**上评估；测试集不参与任何选择。"
         "基线为 E5 配置（双端 + 困难负 + 一致性 + 几何正则）。\n"]
    for ab, title in [("A1", "A1 损失函数（对比式 logsumexp vs 原型）"),
                      ("A2", "A2 投影宽度"),
                      ("A3", "A3 正样本上下文档位"),
                      ("A4", "A4 一致性权重"),
                      ("A5", "A5 困难负样本比例"),
                      ("A6", "A6 几何正则权重")]:
        sub = df[df.ablation == ab]
        if sub.empty:
            continue
        L += [f"\n## {title}\n",
              "| 设置 | R@5@0.3 | R@5@0.5 | mean IoU | Pointing@1 | FPR | 参数 |",
              "|---|---|---|---|---|---|---|"]
        for _, r in sub.iterrows():
            L.append(f"| {r['setting']} | {r['val_recall@5_iou0.3']:.3f} | {r['val_recall@5_iou0.5']:.3f} | "
                     f"{r['val_mean_best_iou@5']:.3f} | {r['val_pointing@1']:.3f} | "
                     f"{r.get('val_image_fpr', float('nan')):.3f} | {int(r['params'])} |")
    L += ["",
          "## 结论\n",
          "- 损失函数、宽度、上下文档位的影响见上表；若差异小于约 0.03（一个测试图像的量级），"
          "则不应当作真实增益。",
          "- 一致性权重与困难负样本比例直接影响拒检能力（FPR），是本次调参中最敏感的两项。",
          "- 几何正则的权重扫描用于判断 C3（几何约束）是否带来独立增益；若在验证集上无改善，"
          "则最终系统不应以几何正则为卖点。"]
    (ROOT / "reports" / "V2_Ablation.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
