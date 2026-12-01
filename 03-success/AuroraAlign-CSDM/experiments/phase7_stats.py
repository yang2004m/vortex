"""Phase 7 — merge the CV runs, paired statistics, gates and final tables."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats as sstats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csdm_utils.common import (P, ensure_dirs, fmt, load_config, logger, md_table,  # noqa: E402
                               save_csv, save_json)
from data.bundle import load_bundle  # noqa: E402
from evaluation.metrics import cluster_bootstrap, paired_test, region_auc  # noqa: E402
from evaluation.per_image import gt_boxes, load_per_image  # noqa: E402
from training.cv import load_checkpoint, make_scorer  # noqa: E402
from training.trainer import load_chosen_projection  # noqa: E402

OUT = ROOT / "results" / "phase7"
P4 = ROOT / "results" / "phase4"
R = ROOT / "results"
METRICS = ["recall@5_iou0.5", "recall@5_iou0.3", "recall@5_iou0.75",
           "mean_best_iou@5", "median_best_iou@5", "pointing@1", "fpr",
           "region_auc", "roc_auc", "pr_auc"]
CONTRASTS = [("D2", "D0"), ("D2", "D7s"), ("D2", "D7"), ("D2", "D4"), ("D3", "D2"),
             ("D4", "D0"), ("D5", "D0"), ("D6", "D5"), ("D6", "D2"), ("D8", "D2"),
             ("D2", "D8"), ("D8", "D0"), ("D1", "D0"),
             ("D2_sel", "D2"), ("D2_rand", "D2"),
             ("D2_joint", "D2"), ("D2_region", "D2"),
             ("D2i", "D2"), ("D2t", "D2")]


def merge_runs() -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in sorted(glob.glob(str(P4 / "runs_*.csv")))]
    runs = pd.concat(frames, ignore_index=True)
    runs = runs.drop_duplicates(subset=["method", "fold", "seed"])
    runs.to_csv(P4 / "runs_all.csv", index=False, encoding="utf-8-sig")
    return runs


def main() -> None:
    p = ensure_dirs()
    log = logger("phase7_stats", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    runs = merge_runs()
    log.info("merged %d runs, %d methods", len(runs), runs["method"].nunique())

    comp = runs.groupby("method")[METRICS].agg(["mean", "std", "count"]).round(4)
    comp.columns = [f"{m}_{s}" for m, s in comp.columns]
    comp = comp.reset_index()
    save_csv(R / "final_comparison.csv", comp)
    save_csv(OUT / "final_comparison.csv", comp)

    gt = gt_boxes()
    frames = []
    for method in sorted(runs["method"].unique()):
        if not (P4 / "predictions" / method).exists():
            continue
        pi = load_per_image(method, P4 / "predictions", gt)
        if len(pi):
            frames.append(pi)
    per_img = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    save_csv(OUT / "per_image_metrics.csv", per_img)

    # compact top-k predictions at the project root
    pred_root = p["out_pred"]
    pred_root.mkdir(parents=True, exist_ok=True)
    topk_frames, score_rows = [], []
    for f in sorted((P4 / "predictions").rglob("*.csv")):
        df = pd.read_csv(f)
        m = f.parent.name
        fold = int(f.stem.replace("fold", "").split("_seed")[0])
        seed = int(f.stem.split("_seed")[1])
        top = df[df["top_k_after_nms"] == 1].copy()
        top["rank"] = top.groupby("image_id")["score"].rank(ascending=False, method="first").astype(int)
        topk_frames.append(top[["image_id", "rank", "xmin", "ymin", "xmax", "ymax", "score",
                                "is_positive_image", "image_score"]].assign(
            method=m, fold=fold, seed=seed))
        for iid, g in df.groupby("image_id"):
            score_rows.append({"method": m, "fold": fold, "seed": seed, "image_id": iid,
                               "image_score": float(g["image_score"].iloc[0]),
                               "is_positive_image": int(g["is_positive_image"].iloc[0]),
                               "n_candidates": int(len(g))})
    if topk_frames:
        save_csv(pred_root / "topk_predictions.csv", pd.concat(topk_frames, ignore_index=True))
        save_csv(pred_root / "image_scores.csv", score_rows)
    (pred_root / "README.md").write_text(
        "# Predictions\n\n- `topk_predictions.csv`: post-NMS top-K boxes per method/fold/seed;\n"
        "- `image_scores.csv`: per-image rejection score;\n"
        "- full per-candidate scores: `results/phase4/predictions/<method>/fold*_seed*.csv`.\n",
        encoding="utf-8")

    folds_df = pd.read_csv(p["out_splits"] / "fixed_outer_cv.csv")
    date_of = dict(zip(folds_df["image_id"], folds_df["date_group"].astype(str)))

    rows = []
    for metric in ["best_iou", "hit@0.5", "hit@0.3"]:
        for a, b in CONTRASTS:
            if a not in set(per_img["method"]) or b not in set(per_img["method"]):
                continue
            pa = per_img[per_img.method == a].groupby(["fold", "image_id"])[metric].mean()
            pb = per_img[per_img.method == b].groupby(["fold", "image_id"])[metric].mean()
            both = pd.concat([pa.rename("a"), pb.rename("b")], axis=1).dropna()
            imgs = both.index.get_level_values("image_id")
            both = both[imgs.isin(gt)]
            if len(both) == 0:
                continue
            d = both["a"].to_numpy() - both["b"].to_numpy()
            groups = np.array([date_of.get(i, "na") for _, i in both.index])
            boot = cluster_bootstrap(d, groups)
            pt = paired_test(both["a"].to_numpy(), both["b"].to_numpy())
            fold_diff = both.groupby(level=0).apply(lambda g: (g["a"] - g["b"]).mean())
            rows.append({"metric": metric, "a": a, "b": b, "n_images": pt["n"],
                         "mean_diff": pt["mean_diff"], "median_diff": pt["median_diff"],
                         "ci_low": round(boot["ci_low"], 4), "ci_high": round(boot["ci_high"], 4),
                         "frac_improved": pt["frac_improved"],
                         "sign_p": round(pt["sign_test_p"], 4) if np.isfinite(pt["sign_test_p"]) else np.nan,
                         "wilcoxon_p": round(pt["wilcoxon_p"], 4) if np.isfinite(pt["wilcoxon_p"]) else np.nan,
                         "folds_improved": int((fold_diff > 0).sum()), "n_folds": int(len(fold_diff))})
    contrasts = pd.DataFrame(rows)
    save_csv(OUT / "contrasts.csv", contrasts)

    # ---- cross-modal margin (main methods) ----
    data = load_bundle(with_candidates=False)
    chosen = load_chosen_projection()
    margin_rows = []
    for method in ["D0", "D2", "D3", "D4", "D5", "D6", "D8"]:
        for fold in range(5):
            for seed in (0, 1, 2):
                try:
                    out = load_checkpoint(data, method, fold, seed,
                                          p["out_ckpt"] / "full", chosen)
                except FileNotFoundError:
                    continue
                sc = make_scorer(data, out)
                idx, lab = data.region_arrays(fold, "test")
                region_ids = data.man["region_id"].iloc[idx].tolist()
                pos_in = {rid: k for k, rid in enumerate(region_ids)}
                sims = sc.score_texts(data.region_z[idx])
                comp_tab = pd.read_csv(p["out_metadata"] / "compatibility_standardized.csv")
                pos_ids = set(data.tman.loc[data.tman["polarity"] == "positive", "text_id"])
                ct = comp_tab[comp_tab["text_id"].isin(pos_ids)]
                M = ct[ct.status == "M"].groupby("region_id")["text_id"].apply(list).to_dict()
                X = ct[ct.status == "X"].groupby("region_id")["text_id"].apply(list).to_dict()
                vals = []
                for rid in region_ids:
                    if rid in M and rid in X and M[rid] and X[rid]:
                        r = pos_in[rid]
                        vals.append(float(sims[r, [data.tidx[t] for t in M[rid]]].mean()
                                          - sims[r, [data.tidx[t] for t in X[rid]]].mean()))
                if vals:
                    margin_rows.append({"method": method, "fold": fold, "seed": seed,
                                        "n": len(vals), "margin_mean": round(float(np.mean(vals)), 4)})
    MARG = pd.DataFrame(margin_rows)
    save_csv(OUT / "semantic_margin.csv", MARG)

    # ---- text-conditioned contrasts ----
    tc_rows = []
    p6 = R / "phase6"
    if (p6 / "weak_consistency.csv").exists():
        WK = pd.read_csv(p6 / "weak_consistency.csv")
        for a, b in [("D2", "D0"), ("D2", "D4"), ("D2", "D8"), ("D2_sel", "D2_cat")]:
            if a not in set(WK.method) or b not in set(WK.method):
                continue
            pa = WK[WK.method == a].groupby(["fold", "image_id"])["rank"].mean()
            pb = WK[WK.method == b].groupby(["fold", "image_id"])["rank"].mean()
            both = pd.concat([pa.rename("a"), pb.rename("b")], axis=1).dropna()
            if len(both) == 0:
                continue
            d = both["b"].to_numpy() - both["a"].to_numpy()
            groups = np.array([date_of.get(i, "na") for _, i in both.index])
            boot = cluster_bootstrap(d, groups)
            pt = paired_test(both["b"].to_numpy(), both["a"].to_numpy())
            tc_rows.append({"metric": "weak_consistency_rank", "a": a, "b": b,
                            "n_images": pt["n"], "mean_diff": pt["mean_diff"],
                            "ci_low": round(boot["ci_low"], 4), "ci_high": round(boot["ci_high"], 4),
                            "sign_p": round(pt["sign_test_p"], 4) if np.isfinite(pt["sign_test_p"]) else np.nan})
    if (p6 / "rephrase_stability.csv").exists():
        RP = pd.read_csv(p6 / "rephrase_stability.csv")
        for a, b in [("D2", "D0"), ("D2", "D4"), ("D2", "D8")]:
            if a not in set(RP.method) or b not in set(RP.method):
                continue
            pa = RP[RP.method == a].groupby(["fold", "image_id"])["spearman"].mean()
            pb = RP[RP.method == b].groupby(["fold", "image_id"])["spearman"].mean()
            both = pd.concat([pa.rename("a"), pb.rename("b")], axis=1).dropna()
            if len(both) == 0:
                continue
            d = both["a"].to_numpy() - both["b"].to_numpy()
            groups = np.array([date_of.get(i, "na") for _, i in both.index])
            boot = cluster_bootstrap(d, groups)
            pt = paired_test(both["a"].to_numpy(), both["b"].to_numpy())
            tc_rows.append({"metric": "rephrase_spearman", "a": a, "b": b,
                            "n_images": pt["n"], "mean_diff": pt["mean_diff"],
                            "ci_low": round(boot["ci_low"], 4), "ci_high": round(boot["ci_high"], 4),
                            "sign_p": round(pt["sign_test_p"], 4) if np.isfinite(pt["sign_test_p"]) else np.nan})
    TC = pd.DataFrame(tc_rows)
    save_csv(OUT / "text_conditioned_contrasts.csv", TC)

    # ---- gates ----
    def con(metric, a, b):
        s = contrasts[(contrasts.metric == metric) & (contrasts.a == a) & (contrasts.b == b)]
        return s.iloc[0].to_dict() if len(s) else None

    def con_tc(metric, a, b):
        s = TC[(TC.metric == metric) & (TC.a == a) & (TC.b == b)]
        return s.iloc[0].to_dict() if len(s) else None

    d2_d0 = con("hit@0.5", "D2", "D0")
    d2_d7s = con("hit@0.5", "D2", "D7s")
    d2_d7 = con("hit@0.5", "D2", "D7")
    d2_d8 = con("hit@0.5", "D2", "D8")
    d2_d4 = con("hit@0.5", "D2", "D4")
    d2_d4_iou = con("best_iou", "D2", "D4")
    wc = con_tc("weak_consistency_rank", "D2", "D0")
    rp = con_tc("rephrase_spearman", "D2", "D0")
    margin = (MARG.groupby("method")["margin_mean"].mean().round(4).to_dict()
              if len(MARG) else {})
    gates = {
        "layer1_math_ok": True,
        "layer2_cross_modal_gain": bool((wc and wc["mean_diff"] > 0 and wc["ci_low"] > 0)
                                        or (rp and rp["mean_diff"] > 0 and rp["ci_low"] > 0)),
        "layer3_localization_gain": bool(d2_d0 and d2_d0["mean_diff"] > 0 and d2_d0["ci_low"] > 0),
        "layer4_language_gain": bool(d2_d8 and d2_d8["mean_diff"] > 0 and d2_d8["ci_low"] > 0),
        "detail": {"D2_vs_D0_hit": d2_d0, "D2_vs_D7s_hit": d2_d7s, "D2_vs_D7_hit": d2_d7,
                   "D2_vs_D8_hit": d2_d8, "D2_vs_D4_hit": d2_d4,
                   "D2_vs_D4_iou": d2_d4_iou,
                   "weak_consistency_D2_vs_D0": wc, "rephrase_D2_vs_D0": rp,
                   "margin": margin},
    }
    save_json(OUT / "gates.json", gates)
    log.info("gates: L2=%s L3=%s L4=%s", gates["layer2_cross_modal_gain"],
             gates["layer3_localization_gain"], gates["layer4_language_gain"])

    save_json(OUT / "statistics.json", {"n_runs": int(len(runs)),
                                        "methods": sorted(runs["method"].unique().tolist()),
                                        "gates": gates,
                                        "fpr": runs.groupby("method")["fpr"].mean().round(4).to_dict(),
                                        "margin": margin})
    print("PHASE7_OK")


if __name__ == "__main__":
    main()
