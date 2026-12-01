"""Phase 6 — text-conditioned localisation and cross-modal alignment diagnostics.

Same image, same candidates, same weights; only the text changes (6 probes from
the task: spiral / curl / hook / fold / smooth arc / diffuse).  Records top-1 and
top-5 regions, top-5 Jaccard, rephrasing stability and weak-label consistency.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sstats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csdm_utils.common import (P, ensure_dirs, fmt, l2, load_config, logger,  # noqa: E402
                               md_table, save_csv, save_json)
from data.bundle import load_bundle  # noqa: E402
from data.candidates import topk_boxes  # noqa: E402
from data.embeddings import load_probe_embeddings  # noqa: E402
from evaluation.localize import EvalCache  # noqa: E402
from evaluation.metrics import iou  # noqa: E402
from training.cv import load_checkpoint, make_scorer  # noqa: E402
from training.trainer import load_chosen_projection  # noqa: E402
from visualization.style import save  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

OUT = ROOT / "results" / "phase6"
METHODS = ["D0", "D2", "D3", "D4", "D5", "D6", "D7", "D8"]
PROBE_TO_FAMILY = {"Q01": ["spiral"], "Q02": ["curl"], "Q03": ["hook"], "Q04": ["fold"],
                   "Q05": ["smooth_arc", "arc"], "Q06": ["diffuse"]}


def main() -> None:
    p = ensure_dirs()
    log = logger("phase6_text_conditioned", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_bundle(with_candidates=True)
    cache = EvalCache(data, load_config("evaluation"))
    chosen = load_chosen_projection()
    probes = load_probe_embeddings()
    probe_rows = probes[probes["role"] == "probe"].reset_index(drop=True)
    para = probes[probes["role"] == "paraphrase"].reset_index(drop=True)
    probe_T = l2(np.stack(probe_rows["emb"].tolist()))
    para_T = l2(np.stack(para["emb"].tolist()))
    probe_ids = list(probe_rows["probe_id"])
    nms_iou = float(load_config("evaluation")["evaluation"]["nms_iou"])

    man_idx = data.man.set_index("image_id")
    gt_of = {}
    for _, r in data.man[data.man["label"] == 1].iterrows():
        gt_of[r["image_id"]] = (r["region_id"], json.loads(r["box_xyxy"]),
                                json.loads(r["morphology_labels"]))

    tc, ov, rp, wk = [], [], [], []
    for method in METHODS:
        for fold in range(5):
            for seed in (0, 1, 2):
                try:
                    out = load_checkpoint(data, method, fold, seed,
                                          p["out_ckpt"] / "full", chosen)
                except FileNotFoundError:
                    continue
                sc = make_scorer(data, out)
                c = cache.get(fold, "test")
                h = sc.project_embeddings(c["emb"])
                S_probe = h @ probe_T.T
                S_para = h @ para_T.T
                for iid in c["images"]:
                    rows = c["rows"][iid]
                    if len(rows) == 0:
                        continue
                    boxes = c["boxes"][rows]
                    gts = data.gt.get(iid, [])
                    top1, top5, best = [], [], []
                    for k, pid in enumerate(probe_ids):
                        s = S_probe[rows, k]
                        bx, sc_ = topk_boxes(boxes, s, k=5, iou=nms_iou)
                        top1.append(bx[0] if bx else None)
                        top5.append({tuple(np.round(b, 1)) for b in bx})
                        bi = max((iou(b, g) for b in bx for g in gts), default=0.0)
                        best.append(bi)
                        b1 = bx[0] if bx else None
                        tc.append({"method": method, "fold": fold, "seed": seed,
                                   "image_id": iid, "probe_id": pid,
                                   "top1_xmin": b1[0] if b1 else np.nan,
                                   "top1_ymin": b1[1] if b1 else np.nan,
                                   "top1_xmax": b1[2] if b1 else np.nan,
                                   "top1_ymax": b1[3] if b1 else np.nan,
                                   "top1_similarity": float(sc_[0]) if sc_ else np.nan,
                                   "best_iou_top5": float(bi),
                                   "is_positive": int(iid in data.gt)})
                    for a in range(len(probe_ids)):
                        for b in range(a + 1, len(probe_ids)):
                            ba, bb = top1[a], top1[b]
                            if ba is None or bb is None:
                                continue
                            d = float(np.hypot((ba[0] + ba[2]) / 2 - (bb[0] + bb[2]) / 2,
                                               (ba[1] + ba[3]) / 2 - (bb[1] + bb[3]) / 2))
                            ov.append({"method": method, "fold": fold, "seed": seed,
                                       "image_id": iid, "a": probe_ids[a], "b": probe_ids[b],
                                       "top1_distance": d,
                                       "top5_jaccard": len(top5[a] & top5[b]) / max(1, len(top5[a] | top5[b]))})
                    if iid in gt_of:
                        _, _, labels = gt_of[iid]
                        labels = [str(x).lower() for x in labels]
                        matched = None
                        for pid in probe_ids:
                            if any(f in labels for f in PROBE_TO_FAMILY[pid]):
                                matched = pid
                                break
                        if matched:
                            kk = probe_ids.index(matched)
                            rank = int(np.where(np.argsort(-np.array(best)) == kk)[0][0]) + 1
                            wk.append({"method": method, "fold": fold, "seed": seed,
                                       "image_id": iid, "matched_probe": matched,
                                       "rank": rank, "best_iou_matched": float(best[kk]),
                                       "best_iou_max": float(max(best))})
                for gid in probe_ids:
                    cols = [j for j, r in para.iterrows() if r["group"] == gid]
                    if not cols:
                        continue
                    k0 = probe_ids.index(gid)
                    for iid in c["images"]:
                        rows = c["rows"][iid]
                        if len(rows) == 0:
                            continue
                        for j in cols:
                            rho = sstats.spearmanr(S_probe[rows, k0], S_para[rows, j]).statistic
                            rp.append({"method": method, "fold": fold, "seed": seed,
                                       "image_id": iid, "probe_id": gid,
                                       "paraphrase_id": para.iloc[j]["probe_id"],
                                       "spearman": float(rho) if np.isfinite(rho) else np.nan})
                log.info("text-conditioned %s f%d s%d done", method, fold, seed)

    TC = pd.DataFrame(tc)
    OV = pd.DataFrame(ov)
    RP = pd.DataFrame(rp)
    WK = pd.DataFrame(wk)
    save_csv(OUT / "text_conditioned_predictions.csv", TC)
    save_csv(OUT / "probe_overlap.csv", OV)
    save_csv(OUT / "rephrase_stability.csv", RP)
    save_csv(OUT / "weak_consistency.csv", WK)

    tc_sum = (TC.groupby(["method", "probe_id"])
              .agg(n=("top1_similarity", "count"), top1_sim=("top1_similarity", "mean"),
                   mean_best_iou=("best_iou_top5", "mean")).round(4).reset_index())
    save_csv(OUT / "text_conditioned_summary.csv", tc_sum)
    ov_sum = OV.groupby("method")[["top1_distance", "top5_jaccard"]].agg(["mean", "median"]).round(3)
    ov_sum.columns = [f"{a}_{b}" for a, b in ov_sum.columns]
    save_csv(OUT / "overlap_summary.csv", ov_sum.reset_index())
    rp_sum = RP.groupby("method")["spearman"].agg(["mean", "median", "count"]).round(4)
    save_csv(OUT / "rephrase_summary.csv", rp_sum.reset_index())
    wk_sum = WK.groupby("method")["rank"].agg(n="count", mean_rank="mean",
                                              frac_rank1=lambda s: float((s == 1).mean())).round(4)
    save_csv(OUT / "weak_consistency_summary.csv", wk_sum.reset_index())
    save_json(OUT / "summary.json", {
        "overlap": ov_sum.reset_index().to_dict("records"),
        "rephrase": rp_sum.reset_index().to_dict("records"),
        "weak_consistency": wk_sum.reset_index().to_dict("records"),
        "probes": probe_rows[["probe_id", "text"]].to_dict("records"),
    })

    # ---- figure: same image, six probes, three methods ----
    fig, axes = plt.subplots(3, 6, figsize=(15, 7.0))
    show_methods = ["D0", "D2", "D8"]
    pos_imgs = sorted(cache.get(0, "test")["gt"].keys())[:1]
    if pos_imgs:
        iid = pos_imgs[0]
        img = plt.imread(man_idx.loc[iid, "original_image"])
        for i, method in enumerate(show_methods):
            try:
                out = load_checkpoint(data, method, 0, 0, p["out_ckpt"] / "full", chosen)
            except FileNotFoundError:
                continue
            sc = make_scorer(data, out)
            c = cache.get(0, "test")
            rows = c["rows"][iid]
            h = sc.project_embeddings(c["emb"][rows])
            S = h @ probe_T.T
            for j in range(6):
                ax = axes[i, j]
                ax.imshow(img, cmap="gray")
                bx, _ = topk_boxes(c["boxes"][rows], S[:, j], k=5, iou=nms_iou)
                for rank, b in enumerate(bx):
                    ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                                           fill=False, ec="#00e5ff" if rank == 0 else "#ffb74d",
                                           lw=1.6 if rank == 0 else 0.7))
                g = cache.get(0, "test")["gt"][iid][0]
                ax.add_patch(Rectangle((g[0], g[1]), g[2] - g[0], g[3] - g[1],
                                       fill=False, ec="white", ls="--", lw=1.0))
                if i == 0:
                    ax.set_title(probe_rows["text"].iloc[j], fontsize=6.5)
                if j == 0:
                    ax.set_ylabel(method, fontsize=9)
                ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Text-conditioned top-5 regions on one test image "
                 "(cyan = top-1, orange = 2-5, dashed white = GT)", fontsize=9)
    fig.tight_layout()
    save(fig, p["out_figures"] / "text_conditioned_heatmaps.png")
    print("PHASE6_OK")


if __name__ == "__main__":
    main()
