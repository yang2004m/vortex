"""Phase 8 (last row) — local box search with the adapted cross-modal score (E6).

For the top-3 candidates of an image we evaluate a small admissible neighbourhood
    shifts  ∈ {-6, 0, +6} px  (x and y independently)
    scales  ∈ {0.9, 1.0, 1.1}
and keep, for each candidate, the variant with the highest adapted score.
No ground-truth box is used: the search is driven only by the cross-modal score.
Candidates 4–5 are kept unchanged, then the five boxes are re-ranked and NMS-ed.

Runs on the validation split (to pick the FPR threshold) and on the test split.

Usage: python experiments/phase8_boxsearch.py --configs E3_dual_hard,E5_dual_hard_cons_geo --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import box_iou  # noqa: E402  (v1)
from eval.localize import adapter_scorer, evaluate_localisation, load_candidates, nms  # noqa: E402
from train.pipeline import load_model  # noqa: E402
from v2common import load_config, load_text_bank, save_csv, setup_logger  # noqa: E402

OUT = ROOT / "results" / "phase8_compare"


def variants(box, shifts, scales):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = x1 - x0, y1 - y0
    out = []
    for s in scales:
        for dy in shifts:
            for dx in shifts:
                nw, nh = w * s, h * s
                ncx, ncy = cx + dx, cy + dy
                b = [max(0.0, ncx - nw / 2), max(0.0, ncy - nh / 2),
                     min(440.0, ncx + nw / 2), min(440.0, ncy + nh / 2)]
                if b[2] - b[0] >= 16 and b[3] - b[1] >= 16:
                    out.append(b)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="E3_dual_hard,E5_dual_hard_cons_geo")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()
    cfg = load_config()
    log = setup_logger("phase8_boxsearch", ROOT / "reports")

    v1_src = Path(cfg["project"]["v1_project"]) / "src"
    if str(v1_src) not in sys.path:
        sys.path.insert(0, str(v1_src))
    from semantic.qwen_encoder import crop_images, get_encoder  # type: ignore

    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    neg = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")
    paths = dict(zip(ann["image_id"], ann["path"]))
    paths.update(dict(zip(neg["image_id"], neg["path"])))
    gt = {r["image_id"]: [json.loads(r["box_xyxy"])] for _, r in ann.iterrows()}
    split = pd.read_csv(cfg["paths"]["v1_splits"])
    smap = dict(zip(split["image_id"], split["split"]))
    neg_ids = list(neg["image_id"])
    t_pos, t_neg = load_text_bank(cfg, cfg["text"]["pos_bank"])
    table = load_candidates(cfg, smap)
    enc = get_encoder(cfg)
    shifts = cfg["localization"]["box_search"]["shifts"]
    scales = cfg["localization"]["box_search"]["scales"]

    lm = None
    from v2common import v1_metrics_module

    lm = v1_metrics_module(cfg)
    rows = []
    for cname in [c.strip() for c in args.configs.split(",") if c.strip()]:
        for seed in [int(s) for s in args.seeds.split(",") if s.strip()]:
            mp = ROOT / "results/phase3_training" / f"{cname}_seed{seed}.pt"
            if not mp.exists():
                log.warning("missing model %s", mp)
                continue
            model, _ = load_model(mp)
            score_fn = adapter_scorer(model, t_pos, t_neg)
            base_scores = score_fn(table.emb)
            cache: dict = {}
            refined_preds = {}
            for split_name in ("val", "test"):
                imgs = table.idx[table.idx["split"] == split_name]["image_id"].unique()
                for image_id in imgs:
                    rows_img = table.rows_for(image_id)
                    sub = table.idx.iloc[rows_img]
                    boxes = sub[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
                    sc = base_scores[rows_img]
                    keep = nms(boxes, sc, cfg["localization"]["nms_iou"])[: cfg["localization"]["topk"]]
                    top = keep[: args.top]
                    rest = keep[args.top:]
                    cand_boxes, cand_scores = [], []
                    # ---- encode all variants of the top candidates in one go
                    vboxes, vowner = [], []
                    for j, i in enumerate(top):
                        for b in variants(boxes[i], shifts, scales):
                            vboxes.append(b)
                            vowner.append((j, tuple(b)))
                    if vboxes:
                        imgs_pil = crop_images([paths[image_id]] * len(vboxes), vboxes)
                        e = enc.encode_images(imgs_pil, batch_size=16, kind="boxsearch")
                        e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
                        vs = score_fn(e.astype(np.float32))
                        best = {}
                        for (j, b), s in zip(vowner, vs):
                            if j not in best or s > best[j][1]:
                                best[j] = (b, float(s))
                        for j in range(len(top)):
                            if j in best:
                                cand_boxes.append(best[j][0]); cand_scores.append(best[j][1])
                    for i in rest:
                        cand_boxes.append(tuple(boxes[i])); cand_scores.append(float(sc[i]))
                    order = np.argsort(-np.asarray(cand_scores))
                    refined_preds[image_id] = (split_name,
                                               [cand_boxes[k] for k in order],
                                               [float(cand_scores[k]) for k in order])
            # ---- threshold on val ----
            val_pos = [v[2][0] for i, v in refined_preds.items() if v[0] == "val" and i in gt and v[2]]
            val_neg = [v[2][0] for i, v in refined_preds.items() if v[0] == "val" and i not in gt and v[2]]
            thr = float(np.median(val_pos)) if val_pos else 0.0
            if val_pos and val_neg:
                best_f1, thr = -1, thr
                for t in np.unique(np.concatenate([val_pos, val_neg])):
                    tp = sum(s >= t for s in val_pos); fp = sum(s >= t for s in val_neg)
                    fn = len(val_pos) - tp
                    p = tp / (tp + fp) if tp + fp else 0
                    r = tp / (tp + fn) if tp + fn else 0
                    f1 = 2 * p * r / (p + r) if p + r else 0
                    if f1 > best_f1:
                        best_f1, thr = f1, float(t)
            # ---- metrics on test ----
            test = {i: v for i, v in refined_preds.items() if v[0] == "test"}
            preds = {i: lm.ImagePrediction(i, v[1], v[2]) for i, v in test.items()}
            gt_sp = {i: gt[i] for i in preds if i in gt}
            res = {"config": cname, "seed": seed, "threshold_val": thr, "split": "test"}
            for k in (1, 5):
                for t in (0.3, 0.5, 0.75):
                    hits = lm.recall_at_k(preds, gt_sp, k, t)
                    res[f"recall@{k}_iou{t}"] = round(float(np.mean(list(hits.values()))), 4) if hits else float("nan")
                res[f"pointing@{k}"] = round(float(np.mean(list(lm.pointing_at_k(preds, gt_sp, k).values()))), 4)
            bi = lm.best_iou_at_k(preds, gt_sp, 5)
            res["mean_best_iou@5"] = round(float(np.mean(list(bi.values()))), 4)
            neg_top = [v[2][0] for i, v in test.items() if i not in gt and v[2]]
            res["image_fpr"] = round(float(np.mean([s >= thr for s in neg_top])), 4) if neg_top else float("nan")
            rows.append(res)
            log.info("%s seed=%d boxsearch: R@5@0.3=%.3f R@5@0.5=%.3f meanIoU=%.3f FPR=%.3f", cname, seed,
                     res["recall@5_iou0.3"], res["recall@5_iou0.5"], res["mean_best_iou@5"], res["image_fpr"])
    save_csv(OUT / "comparison_boxsearch.csv", rows)
    print("BOXSEARCH_OK")


if __name__ == "__main__":
    main()
