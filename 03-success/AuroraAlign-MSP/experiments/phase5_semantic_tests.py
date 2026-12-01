"""Phase 5 — text-conditioned localisation, counterfactual ranking, stability.

Fixed model weights, fixed image, fixed candidate set; only the text changes.
For every probe text we record the top-1 / top-5 regions, the similarity, the
rank of the box, the movement of the top-1 box and the top-5 overlap.

The Codex morphology labels are weak: the counterfactual ranking is reported as
*consistency with weak labels*, never as grounding accuracy.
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

from data.bundle import load_bundle  # noqa: E402
from data.candidates import topk_boxes  # noqa: E402
from data.embeddings import load_probe_embeddings  # noqa: E402
from evaluation.localize import EvalCache  # noqa: E402
from evaluation.metrics import iou  # noqa: E402
from msp_utils.common import (P, ensure_dirs, effective_rank, fmt, l2, load_config,  # noqa: E402
                              logger, md_table, save_csv, save_json)
from training.cv import load_checkpoint, make_scorer  # noqa: E402
from training.specs import METHODS  # noqa: E402

OUT = ROOT / "results" / "phase5"
METHODS5 = ["A0", "A1", "A3", "A4u", "A5", "A6", "A7", "A8"]
FAMILY_TO_PROBE = {"spiral": "Q01", "curl": "Q02", "hook": "Q03", "fold": "Q03",
                   "bend": "Q03", "smooth_arc": "Q04", "crossing": "Q05", "diffuse": "Q06"}
PROBE_PRIORITY = ["Q01", "Q02", "Q03", "Q05", "Q06"]


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    args = ap.parse_args()
    methods5 = args.methods or METHODS5
    folds = list(args.folds)
    seeds_req = list(args.seeds)

    p = ensure_dirs()
    log = logger("phase5_semantic", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_bundle(with_candidates=True)
    cache = EvalCache(data, load_config("evaluation"))
    probes = load_probe_embeddings()
    probe_rows = probes[probes["role"] == "probe"].reset_index(drop=True)
    para = probes[probes["role"] == "paraphrase"].reset_index(drop=True)
    p["out_textbank"].mkdir(parents=True, exist_ok=True)
    probes[["probe_id", "group", "role", "text"]].to_csv(
        p["out_textbank"] / "probe_texts.csv", index=False, encoding="utf-8-sig")
    probe_T = l2(np.stack(probe_rows["emb"].tolist()))
    para_T = l2(np.stack(para["emb"].tolist())) if len(para) else np.zeros((0, 2048), np.float32)

    # nearest knowledge-base text for each probe (transparency only)
    tman = data.tman
    map_rows = []
    for k, r in probe_rows.iterrows():
        sims = data.text_t @ probe_T[k]
        order = np.argsort(-sims)[:3]
        map_rows.append({"probe_id": r["probe_id"], "probe_text": r["text"],
                         "nearest_text_id": tman["text_id"].iloc[order[0]],
                         "nearest_text": tman["description"].iloc[order[0]][:120],
                         "cosine": round(float(sims[order[0]]), 4),
                         "second_text_id": tman["text_id"].iloc[order[1]],
                         "second_cosine": round(float(sims[order[1]]), 4)})
    save_csv(OUT / "probe_morphology_map.csv", map_rows)

    # test-region morphology (weak) for the counterfactual reference
    man_idx = data.man.set_index("region_id")
    gt_of = {}
    for _, r in data.man[data.man["label"] == 1].iterrows():
        gt_of[r["image_id"]] = (r["region_id"], json.loads(r["box_xyxy"]),
                                json.loads(r["morphology_labels"]))

    tc_rows, reph_rows, cf_rows, margin_rows, rep_rows = [], [], [], [], []
    probe_ids = list(probe_rows["probe_id"])
    comp_all = pd.read_csv(p["out_weak"] / "compatibility_standardized.csv")
    pos_text_ids = set(data.tman.loc[data.tman["polarity"] == "positive", "text_id"])
    comp_pos = comp_all[comp_all["text_id"].isin(pos_text_ids)]
    M_by_region = comp_pos[comp_pos["status"] == "M"].groupby("region_id")["text_id"].apply(list).to_dict()
    X_by_region = comp_pos[comp_pos["status"] == "X"].groupby("region_id")["text_id"].apply(list).to_dict()

    for method in methods5:
        for fold in folds:
            seeds = seeds_req if METHODS[method]["kind"] != "frozen" else [0]
            for seed in seeds:
                if METHODS[method]["kind"] == "frozen":
                    out = {"kind": "frozen", "model": None, "device": None}
                else:
                    try:
                        out = load_checkpoint(data, method, fold, seed, p["out_ckpt"] / "full")
                    except FileNotFoundError:
                        continue
                sc = make_scorer(data, out)
                c = cache.get(fold, "test")
                h = sc.project_embeddings(c["emb"])
                S_probe = h @ probe_T.T                     # (N, 6)
                S_para = h @ para_T.T if len(para_T) else np.zeros((len(h), 0))
                # ---- text-conditioned top-k per probe ----
                for iid in c["images"]:
                    rows = c["rows"][iid]
                    if len(rows) == 0:
                        continue
                    boxes = c["boxes"][rows]
                    gts = data.gt.get(iid, [])
                    best_by_probe = []
                    top1_by_probe = []
                    top5_by_probe = []
                    for k, pid in enumerate(probe_ids):
                        s = S_probe[rows, k]
                        bx, sc_ = topk_boxes(boxes, s, k=5, iou=float(load_config("evaluation")["evaluation"]["nms_iou"]))
                        b1 = bx[0] if bx else None
                        bi = max((iou(b, g) for b in bx for g in gts), default=0.0)
                        best_by_probe.append(bi)
                        top1_by_probe.append(b1)
                        top5_by_probe.append({tuple(np.round(b, 1)) for b in bx})
                        tc_rows.append({"method": method, "fold": fold, "seed": seed,
                                        "image_id": iid, "probe_id": pid,
                                        "top1_xmin": b1[0] if b1 else np.nan,
                                        "top1_ymin": b1[1] if b1 else np.nan,
                                        "top1_xmax": b1[2] if b1 else np.nan,
                                        "top1_ymax": b1[3] if b1 else np.nan,
                                        "top1_similarity": float(sc_[0]) if sc_ else np.nan,
                                        "best_iou_top5": float(bi),
                                        "is_positive": int(iid in data.gt)})
                    # top-1 box movement + top-5 candidate overlap between probes
                    for a in range(len(probe_ids)):
                        for b in range(a + 1, len(probe_ids)):
                            ba, bb = top1_by_probe[a], top1_by_probe[b]
                            if ba is None or bb is None:
                                continue
                            d = float(np.hypot((ba[0] + ba[2]) / 2 - (bb[0] + bb[2]) / 2,
                                               (ba[1] + ba[3]) / 2 - (bb[1] + bb[3]) / 2))
                            cf_rows.append({"kind": "box_movement", "method": method,
                                            "fold": fold, "seed": seed, "image_id": iid,
                                            "a": probe_ids[a], "b": probe_ids[b], "value": d})
                            sa, sb = top5_by_probe[a], top5_by_probe[b]
                            jac = len(sa & sb) / max(1, len(sa | sb))
                            cf_rows.append({"kind": "top5_overlap", "method": method,
                                            "fold": fold, "seed": seed, "image_id": iid,
                                            "a": probe_ids[a], "b": probe_ids[b], "value": float(jac)})
                    # counterfactual: does the morphology-matched probe rank GT best?
                    if iid in gt_of:
                        rid, box, labels = gt_of[iid]
                        fams = [str(x) for x in labels]
                        matched = None
                        for pid in PROBE_PRIORITY:
                            keys = [k for k, v in FAMILY_TO_PROBE.items() if v == pid]
                            if any(k in fams for k in keys):
                                matched = pid
                                break
                        if matched is not None:
                            kk = probe_ids.index(matched)
                            order = np.argsort(-np.array(best_by_probe))
                            rank = int(np.where(order == kk)[0][0]) + 1
                            cf_rows.append({"kind": "weak_consistency", "method": method,
                                            "fold": fold, "seed": seed, "image_id": iid,
                                            "a": matched, "b": "best", "value": rank,
                                            "best_iou_matched": float(best_by_probe[kk]),
                                            "best_iou_max": float(max(best_by_probe))})
                # ---- rephrasing stability (candidate-level rank correlation) ----
                for gid in [f"Q{k:02d}" for k in range(1, 7)]:
                    cols = [j for j, r in para.iterrows() if r["group"] == gid]
                    if not cols:
                        continue
                    k0 = probe_ids.index(gid)
                    for iid in c["images"]:
                        rows = c["rows"][iid]
                        if len(rows) == 0:
                            continue
                        base = S_probe[rows, k0]
                        for j in cols:
                            rho = sstats.spearmanr(base, S_para[rows, j]).statistic
                            reph_rows.append({"method": method, "fold": fold, "seed": seed,
                                              "image_id": iid, "probe_id": gid,
                                              "paraphrase_id": para.iloc[j]["probe_id"],
                                              "spearman": float(rho) if np.isfinite(rho) else np.nan})
                # ---- semantic margin on the test regions ----
                idx, labels = data.region_arrays(fold, "test")
                if len(idx) and labels.min() == 0 and labels.max() == 1:
                    region_ids = data.man["region_id"].iloc[idx].tolist()
                    pos_in = {rid: k for k, rid in enumerate(region_ids)}
                    hh = sc.project_embeddings(data.region_z[idx])
                    tt = sc.adapted_texts()
                    sims = hh @ tt.T
                    marg = []
                    for rid in region_ids:
                        if rid in M_by_region and rid in X_by_region and M_by_region[rid] and X_by_region[rid]:
                            r_i = pos_in[rid]
                            v_m = sims[r_i, [data.tidx[t] for t in M_by_region[rid]]].mean()
                            v_x = sims[r_i, [data.tidx[t] for t in X_by_region[rid]]].mean()
                            marg.append(float(v_m - v_x))
                    if marg:
                        margin_rows.append({"method": method, "fold": fold, "seed": seed,
                                            "n_regions": len(marg),
                                            "margin_mean": round(float(np.mean(marg)), 4),
                                            "frac_positive": round(float(np.mean(np.array(marg) > 0)), 4)})
                # ---- representation summary ----
                if METHODS[method]["kind"] != "frozen":
                    h_all = sc.project_embeddings(data.region_z)
                    tt = sc.adapted_texts()
                    rep_rows.append({"method": method, "fold": fold, "seed": seed,
                                     "image_effective_rank": round(float(effective_rank(h_all)), 3),
                                     "text_effective_rank": round(float(effective_rank(tt)), 3),
                                     "pos_neg_centroid_cosine": round(float(
                                         l2(tt[data.pos_cols].mean(0)) @ l2(tt[data.neg_cols].mean(0))), 4),
                                     "mean_image_cosine": round(float(np.mean(h_all @ h_all.T)), 4)})
                log.info("phase5 %s f%d s%d done", method, fold, seed)

    # frozen reference row for the representation table
    sc0 = make_scorer(data, {"kind": "frozen", "model": None, "device": None})
    h0 = sc0.project_embeddings(data.region_z)
    rep_rows.append({"method": "A0", "fold": -1, "seed": 0,
                     "image_effective_rank": round(float(effective_rank(h0)), 3),
                     "text_effective_rank": round(float(effective_rank(data.text_t)), 3),
                     "pos_neg_centroid_cosine": round(float(
                         l2(data.text_t[data.pos_cols].mean(0)) @ l2(data.text_t[data.neg_cols].mean(0))), 4),
                     "mean_image_cosine": round(float(np.mean(h0 @ h0.T)), 4)})

    tc = pd.DataFrame(tc_rows)
    reph = pd.DataFrame(reph_rows)
    cf = pd.DataFrame(cf_rows)
    margin = pd.DataFrame(margin_rows)
    rep = pd.DataFrame(rep_rows)
    save_csv(OUT / "text_conditioned_predictions.csv", tc)
    save_csv(OUT / "rephrase_stability.csv", reph)
    save_csv(OUT / "counterfactual_ranking.csv", cf)
    save_csv(OUT / "semantic_margins.csv", margin)
    save_csv(OUT / "representation_summary.csv", rep)

    # -------- summaries --------
    tc_sum = (tc.groupby(["method", "probe_id"])
              .agg(n=("top1_similarity", "count"),
                   top1_sim=("top1_similarity", "mean"),
                   mean_best_iou=("best_iou_top5", "mean"))
              .round(4).reset_index())
    save_csv(OUT / "text_conditioned_summary.csv", tc_sum)
    box_move = cf[cf["kind"] == "box_movement"].groupby("method")["value"].agg(["mean", "median"]).round(2)
    overlap = cf[cf["kind"] == "top5_overlap"].groupby("method")["value"].agg(["mean", "median"]).round(3)
    weak = cf[cf["kind"] == "weak_consistency"].copy()
    weak_sum = (weak.groupby("method")["value"]
                .agg(n="count", mean_rank="mean",
                     frac_rank1=lambda s: float((s == 1).mean())).round(4)
                if len(weak) else pd.DataFrame())
    save_csv(OUT / "counterfactual_summary.csv",
             weak_sum.reset_index() if len(weak_sum) else [])
    reph_sum = (reph.groupby("method")["spearman"].agg(["mean", "median", "count"]).round(4)
                if len(reph) else pd.DataFrame())
    save_csv(OUT / "rephrase_summary.csv", reph_sum.reset_index() if len(reph_sum) else [])

    stats_out = {
        "n_probe_rows": int(len(tc)), "n_rephrase_rows": int(len(reph)),
        "box_movement": {k: {"mean": float(v["mean"]), "median": float(v["median"])}
                         for k, v in box_move.iterrows()} if len(box_move) else {},
        "top5_overlap": {k: {"mean": float(v["mean"]), "median": float(v["median"])}
                         for k, v in overlap.iterrows()} if len(overlap) else {},
        "rephrase": reph_sum.reset_index().to_dict("records") if len(reph_sum) else [],
        "weak_consistency": weak_sum.reset_index().to_dict("records") if len(weak_sum) else [],
        "text_similarity_margin": (margin.groupby("method")["margin_mean"]
                                   .agg(["mean", "count"]).round(4).reset_index().to_dict("records")
                                   if len(margin) else []),
        "representation": rep.to_dict("records"),
        "probe_map": map_rows,
    }
    save_json(OUT / "phase5_stats.json", stats_out)
    log.info("phase5 box movement: %s", stats_out["box_movement"])
    log.info("phase5 weak consistency: %s", stats_out["weak_consistency"])
    print("PHASE5_OK")


if __name__ == "__main__":
    main()


