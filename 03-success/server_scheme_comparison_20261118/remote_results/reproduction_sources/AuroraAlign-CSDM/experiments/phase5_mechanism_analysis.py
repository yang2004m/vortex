"""Phase 5 — mechanism analysis of the CSDM mappings.

Implements tasks 12.1-12.5:
  12.1 how much common-component energy is actually removed / changed;
  12.2 whether the specific residual carries more class/morphology/localization
       information than the common part or the fused vector;
  12.3 (reported with the main results) comparison against the non-language
       prototype D8;
  12.4 image-only vs text-only vs shared vs shared+adapters;
  12.5 parameter-budget comparison.

Only checkpoints produced by the locked five-fold runs are read; no model is
trained here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csdm_utils.common import (P, ensure_dirs, fmt, l2, load_config, logger,  # noqa: E402
                               md_table, save_csv, save_json)
from data.bundle import load_bundle  # noqa: E402
from data.candidates import topk_boxes  # noqa: E402
from evaluation.localize import EvalCache  # noqa: E402
from evaluation.metrics import (ImagePrediction, detection_metrics,  # noqa: E402
                                localisation_metrics, region_auc, select_threshold_f1)
from subspace.disentanglement import energy_ratio, morphology_separability  # noqa: E402
from subspace.statistics import effective_rank, normalize  # noqa: E402
from subspace.svd_initializer import build_fold_subspace  # noqa: E402
from training.cv import load_checkpoint, make_scorer  # noqa: E402
from training.trainer import load_chosen_projection  # noqa: E402
from training.specs import METHODS  # noqa: E402
from visualization.style import COLORS, save  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "results" / "phase5"
MECH_METHODS = ["D0", "D2", "D3", "D4", "D5", "D6", "D7", "D7s", "D8"]
REPR_METHODS = ["D0", "D2", "D3", "D4", "D5", "D6", "D7"]
FAMILIES = ["spiral", "curl", "hook", "fold", "bend", "crossing", "diffuse"]


def family_of(labels_json: str) -> str:
    import json as _json
    try:
        labs = [str(x).lower() for x in _json.loads(labels_json)]
    except Exception:
        return "unknown"
    for f in FAMILIES:
        if f in labs:
            return f
    return "unknown"


def score_with(rep_c, rep_t, pos_cols, neg_cols, tau=0.07):
    from scipy.special import logsumexp
    return (logsumexp(rep_c @ (rep_t[pos_cols] / tau).T, axis=1)
            - logsumexp(rep_c @ (rep_t[neg_cols] / tau).T, axis=1)).astype(np.float32)


def eval_representation(rep_c, rep_boxes, rep_t, cache_fold, pos_cols, neg_cols,
                        data, fold, iou_thr, ks, nms_iou):
    scores = score_with(rep_c, rep_t, pos_cols, neg_cols)
    preds, pos_s, neg_s = {}, {}, {}
    for iid in cache_fold["images"]:
        rows = cache_fold["rows"][iid]
        if len(rows) == 0:
            continue
        b, s = topk_boxes(rep_boxes[rows], scores[rows], k=max(ks), iou=nms_iou)
        preds[iid] = ImagePrediction(iid, b, s)
        if s:
            (pos_s if iid in cache_fold["gt"] else neg_s)[iid] = float(s[0])
    out = localisation_metrics(preds, cache_fold["gt"], iou_thr, ks)
    out.update(detection_metrics(list(pos_s.values()), list(neg_s.values()),
                                 select_threshold_f1(list(pos_s.values()), list(neg_s.values()))))
    return out


def main() -> None:
    p = ensure_dirs()
    log = logger("phase5_mechanism", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_bundle(with_candidates=True)
    cache = EvalCache(data, load_config("evaluation"))
    ev = load_config("evaluation")["evaluation"]
    iou_thr, ks, nms_iou = ev["iou_thresholds"], ev["recall_k"], ev["nms_iou"]
    chosen = load_chosen_projection()
    V = data.region_z.astype(np.float64)
    T = data.text_t.astype(np.float64)

    energy_rows, comp_rows, rep_rows = [], [], []
    for fold in range(5):
        tr = np.where(data.fold != fold)[0]
        ch = dict(chosen.get(fold, {"method": "C1", "k": 16}))
        Uc, _ = build_fold_subspace(V, T, data.fold, fold, ch["method"], int(ch["k"]),
                                    {"mixed_pca": load_config("subspace")["statistics"]["mixed_pca"],
                                     "intersection": load_config("subspace")["statistics"]["intersection"]},
                                    save=False)
        Uc_t = Uc
        for method in MECH_METHODS:
            for seed in (0, 1, 2):
                try:
                    out = load_checkpoint(data, method, fold, seed,
                                          p["out_ckpt"] / "full", chosen)
                except FileNotFoundError:
                    continue
                sc = make_scorer(data, out)
                h_img = sc.project_embeddings(V)
                h_txt = sc.adapted_texts()
                e_img = energy_ratio(h_img, Uc_t) if Uc_t.size else {"mean": float("nan")}
                e_txt = energy_ratio(h_txt, Uc_t) if Uc_t.size else {"mean": float("nan")}
                e_img0 = energy_ratio(V, Uc_t)["mean"] if Uc_t.size else float("nan")
                e_txt0 = energy_ratio(T, Uc_t)["mean"] if Uc_t.size else float("nan")
                row = {"method": method, "fold": fold, "seed": seed,
                       "common_energy_image_before": round(float(e_img0), 4),
                       "common_energy_image_after": round(float(e_img["mean"]), 4),
                       "common_energy_text_before": round(float(e_txt0), 4),
                       "common_energy_text_after": round(float(e_txt["mean"]), 4),
                       "image_effective_rank": round(float(effective_rank(h_img)), 3),
                       "text_effective_rank": round(float(effective_rank(h_txt)), 3),
                       "pos_neg_centroid_cosine": round(float(
                           l2(h_txt[data.pos_cols].mean(0)) @ l2(h_txt[data.neg_cols].mean(0))), 4),
                       "n_params": out.get("model").n_params().get("total", 0) if out.get("model") else 0}
                md = out["model"].map_diagnostics() if out.get("model") is not None and hasattr(out["model"], "map_diagnostics") else {}
                row.update({k: round(float(v), 6) for k, v in md.items()})
                energy_rows.append(row)

                # ---- 12.2 component analysis (D2 only) ----
                if method == "D2" and Uc_t.size:
                    with torch.no_grad():
                        delta = out["model"].spectral.delta().cpu().numpy()
                    def decompose(X):
                        X = np.asarray(X, np.float64)
                        c = (X @ Uc_t) @ Uc_t.T
                        u = X - c
                        fused = l2(X + ((X @ Uc_t) * delta) @ Uc_t.T)
                        return {"raw": normalize(X), "common": normalize(c),
                                "residual": normalize(u), "fused": fused}
                    cr = decompose(V)
                    ct = decompose(T)
                    idx, lab = data.region_arrays(fold, "test")
                    man_fold = data.man.iloc[idx]
                    fam = np.array([family_of(x) for x in man_fold["morphology_labels"]])
                    c_fold = cache.get(fold, "test")
                    boxes = c_fold["boxes"]
                    emb = c_fold["emb"]
                    for rep in ("raw", "common", "residual", "fused"):
                        rc = decompose(emb)[rep]
                        met = eval_representation(rc, boxes, ct[rep], c_fold,
                                                  data.pos_cols, data.neg_cols, data,
                                                  fold, iou_thr, ks, nms_iou)
                        r_sc = score_with(cr[rep][idx], ct[rep], data.pos_cols, data.neg_cols)
                        auc = region_auc(r_sc[lab == 1], r_sc[lab == 0])
                        morph = morphology_separability(cr[rep][idx], fam)
                        comp_rows.append({"method": method, "fold": fold, "seed": seed,
                                          "representation": rep,
                                          "recall@5_iou0.5": met.get("recall@5_iou0.5"),
                                          "mean_best_iou@5": met.get("mean_best_iou@5"),
                                          "fpr": met.get("fpr"),
                                          "region_auc": round(float(auc), 4),
                                          "knn1_same_family": morph["knn1_same_family"],
                                          "common_energy": round(float(
                                              energy_ratio(cr[rep][idx], Uc_t)["mean"]), 4)})

    E = pd.DataFrame(energy_rows)
    save_csv(OUT / "energy_audit.csv", E)
    C = pd.DataFrame(comp_rows)
    save_csv(OUT / "component_task_value.csv", C)

    # ---- representation curves from training histories (fold 0, seed 0) ----
    hist_rows = []
    for method in REPR_METHODS:
        f = ROOT / f"results/phase4/history/{method}/fold0_seed0.csv"
        if f.exists():
            h = pd.read_csv(f)
            h["method"] = method
            hist_rows.append(h)
    H = pd.concat(hist_rows, ignore_index=True) if hist_rows else pd.DataFrame()
    save_csv(OUT / "representation_curves.csv", H)

    # ---- 12.4/12.5 comparison table from the main runs ----
    runs = pd.read_csv(ROOT / "results/phase4/runs_all.csv") if (ROOT / "results/phase4/runs_all.csv").exists() else pd.DataFrame()
    mod_rows, budget_rows = [], []
    if len(runs):
        agg = runs.groupby("method")[["recall@5_iou0.5", "mean_best_iou@5", "fpr",
                                      "region_auc", "n_params"]].agg(["mean", "std"]).round(4)
        agg.columns = [f"{a}_{b}" for a, b in agg.columns]
        agg = agg.reset_index()
        for _, r in agg.iterrows():
            mod_rows.append({"method": r["method"], "role": METHODS[r["method"]]["desc"],
                             "recall@5_iou0.5": r["recall@5_iou0.5_mean"],
                             "mean_best_iou@5": r["mean_best_iou@5_mean"],
                             "fpr": r["fpr_mean"], "region_auc": r["region_auc_mean"]})
            budget_rows.append({"method": r["method"],
                                "n_params": float(r["n_params_mean"]),
                                "recall@5_iou0.5": r["recall@5_iou0.5_mean"],
                                "mean_best_iou@5": r["mean_best_iou@5_mean"]})
        save_csv(OUT / "modality_ablation.csv", mod_rows)
        save_csv(OUT / "param_budget.csv", budget_rows)
    save_json(OUT / "summary.json", {
        "energy": E.groupby("method")[["common_energy_image_before", "common_energy_image_after",
                                       "common_energy_text_before", "common_energy_text_after",
                                       "image_effective_rank", "text_effective_rank"]]
        .mean().round(4).reset_index().to_dict("records") if len(E) else [],
        "component": C.groupby(["method", "representation"])[
            ["recall@5_iou0.5", "mean_best_iou@5", "region_auc",
             "knn1_same_family"]].mean().round(4).reset_index().to_dict("records") if len(C) else [],
    })

    # ---- figures ----
    if len(E):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
        g = E.groupby("method")[["common_energy_image_after", "common_energy_text_after"]].mean()
        idx = [m for m in MECH_METHODS if m in g.index]
        axes[0].plot(range(len(idx)), g.loc[idx, "common_energy_image_after"], "o-", label="image")
        axes[0].plot(range(len(idx)), g.loc[idx, "common_energy_text_after"], "s-", label="text")
        axes[0].axhline(E["common_energy_image_before"].mean(), color=COLORS["match"], ls=":", label="image raw")
        axes[0].axhline(E["common_energy_text_before"].mean(), color=COLORS["mismatch"], ls=":", label="text raw")
        axes[0].set_xticks(range(len(idx))); axes[0].set_xticklabels(idx, fontsize=7)
        axes[0].set_ylabel("common-subspace energy ratio")
        axes[0].set_title("(a) common energy before/after mapping")
        axes[0].legend(fontsize=6)
        axes[1].scatter(E["image_effective_rank"], E["text_effective_rank"],
                        c=[COLORS.get(m, "#888") for m in E["method"]], s=14, alpha=0.7)
        axes[1].set_xlabel("image ER"); axes[1].set_ylabel("text ER")
        axes[1].set_title("(b) representation geometry")
        fig.tight_layout()
        save(fig, p["out_figures"] / "common_energy_before_after.png")

    if len(C):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        g = C.groupby("representation")[["recall@5_iou0.5", "region_auc",
                                         "knn1_same_family"]].mean()
        order = ["raw", "common", "residual", "fused"]
        axes[0].bar(range(4), g.loc[order, "recall@5_iou0.5"], color="#1f77b4")
        axes[0].set_xticks(range(4)); axes[0].set_xticklabels(order)
        axes[0].set_ylabel("R@5 @ IoU>=0.5"); axes[0].set_title("(a) localization by component")
        axes[1].bar(range(4), g.loc[order, "knn1_same_family"], color="#ff7f0e")
        axes[1].set_xticks(range(4)); axes[1].set_xticklabels(order)
        axes[1].set_ylabel("1-NN same morphology family")
        axes[1].set_title("(b) weak morphology separability")
        fig.tight_layout()
        save(fig, p["out_figures"] / "component_task_value.png")

    if len(H):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
        for m, g in H.groupby("method"):
            gg = g.dropna(subset=["image_effective_rank"])
            axes[0].plot(gg["epoch"], gg["image_effective_rank"], label=m, color=COLORS.get(m))
            if "common_energy" in gg:
                g2 = gg.dropna(subset=["common_energy"])
                if len(g2):
                    axes[1].plot(g2["epoch"], g2["common_energy"], label=m, color=COLORS.get(m))
        axes[0].set_xlabel("epoch"); axes[0].set_ylabel("image effective rank")
        axes[0].set_title("(a) image ER during training"); axes[0].legend(fontsize=6)
        axes[1].set_xlabel("epoch"); axes[1].set_ylabel("common energy")
        axes[1].set_title("(b) common-subspace energy during training")
        fig.tight_layout()
        save(fig, p["out_figures"] / "effective_rank_curves.png")

    log.info("mechanism rows: energy=%d component=%d", len(E), len(C))
    print("PHASE5_OK")


if __name__ == "__main__":
    main()
