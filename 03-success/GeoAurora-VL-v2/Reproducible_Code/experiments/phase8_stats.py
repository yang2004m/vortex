"""Phase 8b — paired statistics between methods on the identical test images.

Computes per-image outcomes for the frozen base, the adapters and the box-search
variant, then reports:
    * paired bootstrap of Δmean-best-IoU@5 and ΔRecall@5(IoU0.5) over images
    * McNemar test on Recall@5(IoU 0.3) success/failure
    * event-clustered bootstrap (resampling observation dates, not images)

Outputs
    results/phase8_compare/paired_stats.csv
    results/phase8_compare/per_image_outcomes.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval.localize import adapter_scorer, base_proto_scorer, load_candidates, rank_image  # noqa: E402
from train.pipeline import load_model  # noqa: E402
from v2common import load_config, load_text_bank, save_csv, setup_logger, v1_metrics_module  # noqa: E402

OUT = ROOT / "results" / "phase8_compare"


def per_image(cfg, table, lm, fn, gt, image_ids, topk=5):
    sc = fn(table.emb)
    rows = []
    for image_id in image_ids:
        boxes, scores = rank_image(table, image_id, sc, topk=topk, nms_iou=cfg["localization"]["nms_iou"])
        if image_id not in gt:
            rows.append({"image_id": image_id, "is_pos": 0, "top1": scores[0] if scores else np.nan})
            continue
        g = gt[image_id]
        ious = [lm.iou(b, g[0]) for b in boxes] if boxes else [0.0]
        best = max(ious)
        rows.append({"image_id": image_id, "is_pos": 1, "best_iou": best,
                     "recall5_03": float(best >= 0.3), "recall5_05": float(best >= 0.5),
                     "pointing1": float(lm.pointing_at_k({image_id: lm.ImagePrediction(image_id, boxes, scores)},
                                                         {image_id: g}, 1)[image_id]),
                     "top1": scores[0] if scores else np.nan})
    return pd.DataFrame(rows)


def bootstrap_ci(values, iters=2000, seed=0):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = rng.choice(v, size=(iters, v.size), replace=True).mean(axis=1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def mcnemar(a, b):
    from scipy import stats as sps

    a = np.asarray(a, bool); b = np.asarray(b, bool)
    b01 = int((~a & b).sum()); b10 = int((a & ~b).sum())
    if b01 + b10 == 0:
        return b01, b10, 1.0
    return b01, b10, float(sps.binomtest(b01, b01 + b10, 0.5).pvalue)


def main() -> None:
    cfg = load_config()
    log = setup_logger("phase8_stats", ROOT / "reports")
    lm = v1_metrics_module(cfg)
    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    gt = {r["image_id"]: [json.loads(r["box_xyxy"])] for _, r in ann.iterrows()}
    split = pd.read_csv(cfg["paths"]["v1_splits"])
    smap = dict(zip(split["image_id"], split["split"]))
    event = dict(zip(split["image_id"], split["date_group"].astype(str)))
    t_pos, t_neg = load_text_bank(cfg, cfg["text"]["pos_bank"])
    table = load_candidates(cfg, smap)
    test_ids = list(table.idx[table.idx["split"] == "test"]["image_id"].unique())

    methods = {"E0_base": base_proto_scorer(t_pos, t_neg)}
    for cname in ["E1_image_side", "E2_dual_side", "E3_dual_hard", "E4_dual_hard_cons", "E5_dual_hard_cons_geo"]:
        mp = ROOT / "results/phase3_training" / f"{cname}_seed1.pt"
        if mp.exists():
            model, _ = load_model(mp)
            methods[cname] = adapter_scorer(model, t_pos, t_neg)

    frames = {}
    for name, fn in methods.items():
        frames[name] = per_image(cfg, table, lm, fn, gt, test_ids)
        frames[name]["event"] = frames[name]["image_id"].map(event)
    save_csv(OUT / "per_image_outcomes.csv",
             pd.concat([f.assign(method=k) for k, f in frames.items()]).to_dict("records"))

    rows = []
    base = frames["E0_base"].set_index("image_id")
    for name, f in frames.items():
        if name == "E0_base":
            continue
        cur = f.set_index("image_id")
        pos_ids = set(cur.index[cur["is_pos"] == 1])
        idx = base.index.intersection(cur.index).intersection(pd.Index(sorted(pos_ids)))
        b_iou = base.loc[idx, "best_iou"].to_numpy(float)
        c_iou = cur.loc[idx, "best_iou"].to_numpy(float)
        d = c_iou - b_iou
        lo, hi = bootstrap_ci(d, seed=1)
        # event-clustered bootstrap
        ev = pd.Series(idx.map(event), index=idx)
        rng = np.random.default_rng(2)
        groups = list(ev.unique())
        ev_means = []
        for _ in range(2000):
            pick = rng.choice(groups, size=len(groups), replace=True)
            vals = np.concatenate([d[(ev == g).to_numpy()] for g in pick])
            ev_means.append(vals.mean() if vals.size else np.nan)
        ev_lo, ev_hi = float(np.percentile(ev_means, 2.5)), float(np.percentile(ev_means, 97.5))
        b01, b10, p = mcnemar(base.loc[idx, "recall5_03"].to_numpy(float),
                              cur.loc[idx, "recall5_03"].to_numpy(float))
        rows.append({
            "method": name, "n_images": len(idx),
            "mean_iou_base": round(float(b_iou.mean()), 4), "mean_iou_method": round(float(c_iou.mean()), 4),
            "delta_iou": round(float(d.mean()), 4), "delta_iou_ci_lo": round(lo, 4), "delta_iou_ci_hi": round(hi, 4),
            "delta_iou_event_ci_lo": round(ev_lo, 4), "delta_iou_event_ci_hi": round(ev_hi, 4),
            "recall5_03_base": round(float(base.loc[idx, "recall5_03"].mean()), 4),
            "recall5_03_method": round(float(cur.loc[idx, "recall5_03"].mean()), 4),
            "recall5_05_base": round(float(base.loc[idx, "recall5_05"].mean()), 4),
            "recall5_05_method": round(float(cur.loc[idx, "recall5_05"].mean()), 4),
            "mcnemar_b01": b01, "mcnemar_b10": b10, "mcnemar_p": round(p, 6),
        })
    df = pd.DataFrame(rows)
    save_csv(OUT / "paired_stats.csv", df.to_dict("records"))
    log.info("\n%s", df.to_string(index=False))
    print("PHASE8_STATS_OK")


if __name__ == "__main__":
    main()

