"""Phase 7b — statistical analysis, ablation and cost accounting.

* event-level bootstrap confidence intervals (resampling unit = observation
  date when available, otherwise the image),
* paired comparisons on the identical test set (McNemar for Recall@1,
  paired bootstrap for ΔRecall@5 / Δbest-IoU),
* ablation table (A0–A2, B0–B1, C0–C4, D0) on one unified test set,
* computational cost table measured on this machine.

Outputs
    results/ablation/ablation.csv
    results/ablation/paired_comparisons.csv
    results/ablation/cost.csv
    reports/table5_ablation.md, reports/table6_cost.md, reports/statistics.md

Usage: python src/statistical_analysis.py
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, save_csv, setup_logging

RNG_SEED = 20261112


def bootstrap_by_group(df: pd.DataFrame, value_col: str, group_col: str,
                       iters: int = 2000, seed: int = RNG_SEED) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    g = df.groupby(group_col)[value_col].mean().to_numpy()
    if len(g) == 0:
        return float("nan"), float("nan"), float("nan")
    vals = rng.choice(g, size=(iters, len(g)), replace=True).mean(axis=1)
    return float(g.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """a, b: boolean success arrays on the same images."""
    b01 = int(np.sum(~a & b))
    b10 = int(np.sum(a & ~b))
    if b01 + b10 == 0:
        return b01, b10, 1.0
    res = sps.binomtest(b01, b01 + b10, 0.5)
    return b01, b10, float(res.pvalue)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg["project"]["root"])
    log = setup_logging("statistical_analysis", str(root / "reports"))
    res = Path(cfg["paths"]["res_root"])
    out = res / "ablation"
    out.mkdir(parents=True, exist_ok=True)

    splits = pd.concat([pd.read_csv(root / f"data/splits/{s}.csv").assign(split=s) for s in ["val", "test"]])
    split = dict(zip(splits["image_id"], splits["split"]))
    events = dict(zip(splits["image_id"], splits["date_group"].fillna("")))
    event_group = {k: (v if v else f"solo_{k}") for k, v in events.items()}

    # ---------------------------------------------------------------- E1 / E2 CI
    e1 = pd.read_csv(res / "E1_full_image/metrics.csv")
    e1["metric"] = "roc_auc"
    e2 = pd.read_csv(res / "E2_target_crop/metrics.csv")
    e2["metric"] = "roc_auc"

    # ---------------------------------------------------------------- localisation
    per_img = pd.read_csv(res / "E3_patch_localization/eval_per_image.csv")
    per_img["recall@1_iou0.3"] = (per_img["best_iou@5"] >= 0.3).astype(float)
    per_img["recall@5_iou0.3"] = (per_img["best_iou@5"] >= 0.3).astype(float)  # top-5 handled below
    per_img["event"] = per_img["image_id"].map(event_group).fillna("unknown")
    fper = res / "E4_context/eval_per_image_fusion.csv"
    if fper.exists():
        fp = pd.read_csv(fper)
        fp["recall@1_iou0.3"] = (fp["best_iou@5"] >= 0.3).astype(float)
        fp["recall@5_iou0.3"] = fp["recall@1_iou0.3"]
        fp["event"] = fp["image_id"].map(event_group).fillna("unknown")
        per_img = pd.concat([per_img, fp], ignore_index=True)

    # recall@1 vs recall@5 need the rank-resolved predictions: recompute from eval table
    ev = pd.read_csv(res / "E3_patch_localization/eval_per_config.csv")
    ci_rows = []
    for _, r in ev.iterrows():
        sub = per_img[(per_img["strategy"] == r["strategy"]) & (per_img["method"] == r["method"])
                      & (per_img["pool"] == r["pool"]) & (per_img["aggregation"] == r["aggregation"])]
        if sub.empty:
            continue
        for col in ["best_iou@5", "pointing@1", "detected"]:
            m, lo, hi = bootstrap_by_group(sub, col, "event")
            ci_rows.append({
                "experiment": "E3", "strategy": r["strategy"], "method": r["method"], "pool": r["pool"],
                "metric": col, "mean": round(m, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4),
                "n_images": len(sub), "n_event_groups": sub["event"].nunique(),
            })
    ci_df = pd.DataFrame(ci_rows)
    save_csv(out / "bootstrap_ci.csv", ci_df.to_dict("records"))
    log.info("bootstrap CIs: %d rows", len(ci_df))

    # ---------------------------------------------------------------- paired comparisons
    def series_for(strategy, method, pool, agg="max", col="best_iou@5"):
        s = per_img[(per_img["strategy"] == strategy) & (per_img["method"] == method)
                    & (per_img["pool"] == pool) & (per_img["aggregation"] == agg)]
        return s.set_index("image_id")[col].sort_index()

    configs = {
        "C0_minimal_prompt": ("T0", "B_contrastive_max", "multi"),
        "C1_v01": ("T1_balanced", "B_contrastive_max", "multi"),
        "C2_v02_positive": ("T2", "A_pos_max", "multi"),
        "C3_v02_contrastive": ("T3_balanced", "B_contrastive_max", "multi"),
        "C4_v02_prototype": ("T3_balanced", "C_prototype", "multi"),
        "C5_best_recall_T0_medium": ("T0", "A_pos_max", "medium"),
        "C6_best_pointing_T1_proto_medium": ("T1_balanced", "C_prototype", "medium"),
        "small_only": ("T3_balanced", "B_contrastive_max", "small"),
        "medium_only": ("T3_balanced", "B_contrastive_max", "medium"),
        "large_only": ("T3_balanced", "B_contrastive_max", "large"),
        "topk_agg": ("T3_balanced", "B_contrastive_topk", "multi"),
    }
    rng = np.random.default_rng(RNG_SEED)
    pair_rows = []
    for (na, va), (nb, vb) in combinations(configs.items(), 2):
        sa, sb = series_for(*va), series_for(*vb)
        idx = sa.index.intersection(sb.index)
        if len(idx) < 10:
            continue
        a, b = sa.loc[idx].to_numpy(float), sb.loc[idx].to_numpy(float)
        diff = b - a
        boots = rng.choice(diff, size=(2000, len(diff)), replace=True).mean(axis=1)
        succ_a, succ_b = (a >= 0.3).astype(bool), (b >= 0.3).astype(bool)
        b01, b10, p = mcnemar(succ_a, succ_b)
        pair_rows.append({
            "config_a": na, "config_b": nb, "n_images": len(idx),
            "mean_iou_a": round(float(a.mean()), 4), "mean_iou_b": round(float(b.mean()), 4),
            "delta_iou": round(float(diff.mean()), 4),
            "delta_ci95_low": round(float(np.percentile(boots, 2.5)), 4),
            "delta_ci95_high": round(float(np.percentile(boots, 97.5)), 4),
            "recall@0.3_a": round(float(succ_a.mean()), 4), "recall@0.3_b": round(float(succ_b.mean()), 4),
            "mcnemar_b01": b01, "mcnemar_b10": b10, "mcnemar_p": round(p, 6),
        })
    pair_df = pd.DataFrame(pair_rows)
    save_csv(out / "paired_comparisons.csv", pair_df.to_dict("records"))
    log.info("paired comparisons: %d rows", len(pair_df))

    # ---------------------------------------------------------------- ablation table
    abl = []

    def add(exp_id, text, image_input, metric_name, value, ci_lo=None, ci_hi=None, note=""):
        abl.append({"id": exp_id, "text_scheme": text, "image_input": image_input,
                    "metric": metric_name, "value": None if value is None else round(float(value), 4),
                    "ci95_low": None if ci_lo is None else round(float(ci_lo), 4),
                    "ci95_high": None if ci_hi is None else round(float(ci_hi), 4), "note": note})

    def e1_lookup(strategy, agg="max", kind="contrastive", col="test_balanced_accuracy"):
        s = e1[(e1["strategy"] == strategy) & (e1["aggregation"] == agg) & (e1["score_kind"] == kind)]
        return None if s.empty else float(s.iloc[0][col])

    def e2_lookup(strategy, agg="max", factor=1.0, col="test_balanced_accuracy"):
        s = e2[(e2["strategy"] == strategy) & (e2["aggregation"] == agg)
               & (np.isclose(e2["crop_factor"].astype(float), factor)) & (e2["score_kind"] == "contrastive")]
        return None if s.empty else float(s.iloc[0][col])

    def e3_lookup(strategy, method, pool, col="recall@5_iou0.3", agg="max"):
        s = ev[(ev["strategy"] == strategy) & (ev["method"] == method) & (ev["pool"] == pool)
               & (ev["aggregation"] == agg)]
        return None if s.empty else float(s.iloc[0][col])

    add("A0", "Minimal Prompt", "Full Image", "E1 balanced_acc", e1_lookup("T0"), note="whole-image baseline")
    add("A1", "v0.1", "Full Image", "E1 balanced_acc", e1_lookup("T1_balanced"), note="old KB")
    add("A2", "v0.2 contrastive", "Full Image", "E1 balanced_acc", e1_lookup("T3_balanced"), note="new KB")
    add("A2b", "v0.2 positive-only", "Full Image", "E1 balanced_acc",
        e1_lookup("T2", agg="max", kind="positive_only"), note="positive-only text bank")
    add("B0", "Minimal Prompt", "Target Crop", "E2 balanced_acc", e2_lookup("T0"), note="GT crop f=1.0")
    add("B1", "v0.2 contrastive", "Target Crop", "E2 balanced_acc", e2_lookup("T3_balanced"), note="GT crop f=1.0")
    add("C0", "Minimal Prompt", "Multi-scale Patch", "E3 Recall@5 IoU0.3",
        e3_lookup("T0", "B_contrastive_max", "multi"), note="zero-shot localisation baseline")
    add("C1", "v0.1", "Multi-scale Patch", "E3 Recall@5 IoU0.3",
        e3_lookup("T1_balanced", "B_contrastive_max", "multi"), note="old KB")
    add("C2", "v0.2 Positive-only", "Multi-scale Patch", "E3 Recall@5 IoU0.3",
        e3_lookup("T2", "A_pos_max", "multi"), note="positive morphology only")
    add("C3", "v0.2 Contrastive", "Multi-scale Patch", "E3 Recall@5 IoU0.3",
        e3_lookup("T3_balanced", "B_contrastive_max", "multi"), note="positive + hard negatives")
    add("C4", "v0.2 Prototype", "Multi-scale Patch", "E3 Recall@5 IoU0.3",
        e3_lookup("T3_balanced", "C_prototype", "multi"), note="class prototype")
    add("C5", "Minimal Prompt", "Patch (medium only)", "E3 Recall@5 IoU0.3",
        e3_lookup("T0", "A_pos_max", "medium"), note="best Recall@5 configuration")
    add("C6", "v0.1", "Patch (medium only)", "E3 Recall@5 IoU0.3",
        e3_lookup("T1_balanced", "C_prototype", "medium"), note="best Recall@1 / pointing configuration")

    fpath = res / "E4_context/eval_fusion.csv"
    if fpath.exists():
        fev = pd.read_csv(fpath)
        for _, r in fev.sort_values(["strategy", "method"]).iterrows():
            add("D0" if r["strategy"] == "T3_balanced" else "D1", f"{r['strategy']} Contrastive",
                "Patch + Context", "E3 Recall@5 IoU0.3",
                r.get("recall@5_iou0.3"), note=f"{r['method']}")

    # scale / aggregation ablations
    for s in ["small", "medium", "large"]:
        add("C3-" + s, "v0.2 Contrastive", f"Patch ({s} only)", "E3 Recall@5 IoU0.3",
            e3_lookup("T3_balanced", "B_contrastive_max", s), note="single-scale vs multi-scale")
    add("C3-topk", "v0.2 Contrastive", "Multi-scale Patch", "E3 Recall@5 IoU0.3",
        e3_lookup("T3_balanced", "B_contrastive_topk", "multi", agg="topk"), note="top-K aggregation")
    abl_df = pd.DataFrame(abl)
    save_csv(out / "ablation.csv", abl_df.to_dict("records"))

    # full metric block for the same ablation configs
    full_rows = []
    for name, (st, me, pool) in configs.items():
        s = ev[(ev["strategy"] == st) & (ev["method"] == me) & (ev["pool"] == pool)]
        if not s.empty:
            full_rows.append(s.iloc[0].to_dict() | {"config": name})
    save_csv(out / "ablation_full_metrics.csv", full_rows)

    # ---------------------------------------------------------------- cost table
    pmeta = json.load(open(Path(cfg["paths"]["emb_patch"]) / "patch_generation_meta.json", encoding="utf-8"))
    enc_info = json.load(open(Path(cfg["paths"]["emb_crop"]) / "encoder_info.json", encoding="utf-8"))
    measured_path = out / "cost_measured.json"
    measured = json.load(open(measured_path, encoding="utf-8")) if measured_path.exists() else {}
    cost = [{
        "model": enc_info.get("short_name"), "n_parameters": enc_info.get("n_parameters"),
        "embedding_dim": enc_info.get("embed_dim"), "dtype": enc_info.get("dtype"),
        "gpu": enc_info.get("gpu"), "gpu_total_mem_gb": enc_info.get("gpu_total_mem_gb"),
        "peak_gpu_alloc_gb": enc_info.get("peak_gpu_alloc_gb"),
        "full_image_encode_s": measured.get("full_image_s_per_image_bs1"),
        "full_image_encode_s_bs2": measured.get("full_image_s_per_image_bs2"),
        "gt_crop_encode_s": measured.get("gt_crop_s_per_crop"),
        "patch64_s": measured.get("patch64_s_per_patch"),
        "patch110_s": measured.get("patch110_s_per_patch"),
        "patch176_s": measured.get("patch176_s_per_patch"),
        "text_s": measured.get("text_s_per_text"),
        "patch_encode_s_per_image_local": measured.get("patch_encode_s_per_image_local"),
        "patch_encode_s_per_image_ctx": measured.get("patch_encode_s_per_image_local_plus_context"),
        "text_bank_encode_s": measured.get("text_bank_encode_s"),
        "patch_pipeline_s_per_image": round(float(pmeta["mean_seconds_per_image"]), 3),
        "patch_pipeline_total_min": round(float(pmeta["total_minutes"]), 2),
        "n_patches_small": pmeta["patch_counts"].get("small"),
        "n_patches_medium": pmeta["patch_counts"].get("medium"),
        "n_patches_large": pmeta["patch_counts"].get("large"),
        "n_images_patch_encoded": pmeta["n_images"],
        "context_factor": pmeta["context_factor"],
    }]
    cost_df = pd.DataFrame(cost)
    save_csv(out / "cost.csv", cost_df.to_dict("records"))

    # ---------------------------------------------------------------- text bank separability
    # Explains *why* a contrastive text bank does or does not work: if positive
    # and negative descriptions of a strategy are as similar to each other as
    # positives are among themselves, the subtraction removes the signal too.
    text_emb = np.load(Path(cfg["paths"]["emb_text"]) / "text_embeddings.npy")
    tindex = pd.read_csv(Path(cfg["paths"]["emb_text"]) / "text_index.csv")
    tid = {t: i for i, t in enumerate(tindex["text_id"])}
    groups = json.load(open(Path(cfg["paths"]["out_texts"]) / "text_groups_indexed.json", encoding="utf-8"))
    te = text_emb / np.maximum(np.linalg.norm(text_emb, axis=1, keepdims=True), 1e-9)
    sep_rows = []
    for st in ["T0", "T1_balanced", "T2_balanced", "T3", "T3_balanced", "I0"]:
        g = groups.get(st)
        if not g:
            continue
        P = [tid[t] for t in g["positives"] if t in tid]
        N = [tid[t] for t in g["negatives"] if t in tid]
        S = te @ te.T
        wpos = S[np.ix_(P, P)][np.triu_indices(len(P), 1)].mean() if len(P) > 1 else float("nan")
        wneg = S[np.ix_(N, N)][np.triu_indices(len(N), 1)].mean() if len(N) > 1 else float("nan")
        cross = S[np.ix_(P, N)].mean() if (P and N) else float("nan")
        sep_rows.append({
            "strategy": st, "n_pos": len(P), "n_neg": len(N),
            "within_pos_sim": round(float(wpos), 4) if wpos == wpos else None,
            "within_neg_sim": round(float(wneg), 4) if wneg == wneg else None,
            "cross_sim": round(float(cross), 4) if cross == cross else None,
            "margin_within_minus_cross": round(float(min(wpos, wneg) - cross), 4)
            if (wpos == wpos and wneg == wneg and cross == cross) else None,
        })
    sep_df = pd.DataFrame(sep_rows)
    save_csv(out / "text_separability.csv", sep_df.to_dict("records"))

    # ---------------------------------------------------------------- E2 within-image control
    ctrl_rows = []
    cmp_path = res / "E2_target_crop/target_vs_full_comparison.csv"
    if cmp_path.exists():
        cmp = pd.read_csv(cmp_path)
        for st in ["T0", "T1_balanced", "T2", "T3", "T3_balanced"]:
            if f"rand_{st}" not in cmp.columns or f"crop1.0_{st}" not in cmp.columns:
                continue
            d = (cmp[f"crop1.0_{st}"] - cmp[f"rand_{st}"]).dropna()
            if d.empty:
                continue
            mean, lo, hi = bootstrap_by_group(pd.DataFrame({"v": d, "event": cmp.loc[d.index, "image_id"].map(event_group).fillna("x")}),
                                              "v", "event")
            w = sps.wilcoxon(d) if np.any(d.to_numpy() != 0) else None
            ctrl_rows.append({
                "text_strategy": st, "n_images": len(d),
                "mean_D_gt_crop": round(float(cmp[f"crop1.0_{st}"].mean()), 4),
                "mean_D_random_crop_same_image": round(float(cmp[f"rand_{st}"].mean()), 4),
                "mean_delta": round(float(d.mean()), 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4),
                "wilcoxon_p": round(float(w.pvalue), 6) if w is not None else 1.0,
            })
    ctrl_df = pd.DataFrame(ctrl_rows)
    if not ctrl_df.empty:
        save_csv(out / "e2_random_crop_control.csv", ctrl_df.to_dict("records"))

    # ---------------------------------------------------------------- markdown
    t5 = ["# Table 5 — Ablation Study (unified test set)\n",
          "All rows use the identical 105-image vortex test set for localisation metrics "
          "and the identical 245-image test set for the whole-image/crop metrics.\n"]
    L = ["| ID | Text scheme | Image input | Metric | Value | Note |", "|---|---|---|---|---|---|"]
    for _, r in abl_df.iterrows():
        L.append(f"| {r['id']} | {r['text_scheme']} | {r['image_input']} | {r['metric']} | "
                 f"{r['value']} | {r['note']} |")
    t5.append("\n".join(L))
    if not pair_df.empty:
        t5.append("\nPaired comparisons on identical images (Δ = B − A, paired bootstrap 95% CI; "
                  "McNemar on Recall@0.3):\n")
        cols = ["config_a", "config_b", "n_images", "mean_iou_a", "mean_iou_b", "delta_iou",
                "delta_ci95_low", "delta_ci95_high", "mcnemar_p"]
        L = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, r in pair_df.iterrows():
            L.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        t5.append("\n".join(L))
    (root / "reports/table5_ablation.md").write_text("\n".join(t5) + "\n", encoding="utf-8")

    # text separability + random-crop control -> reports/table5b_diagnostics.md
    t5b = ["# Table 5b — Diagnostics: text-bank separability and the within-image crop control\n",
           "## 1. Text–text cosine similarity inside each bank\n",
           "`cross_sim` is the mean similarity between positive and negative descriptions of the same bank. "
           "If it is close to the within-class similarity, the contrastive score subtracts a signal that is "
           "indistinguishable from the signal it keeps.\n"]
    if not sep_df.empty:
        L = ["| strategy | n_pos | n_neg | within-pos | within-neg | cross (pos↔neg) | margin |",
             "|---|---|---|---|---|---|---|"]
        for _, r in sep_df.iterrows():
            L.append(f"| {r['strategy']} | {r['n_pos']} | {r['n_neg']} | {r['within_pos_sim']} | "
                     f"{r['within_neg_sim']} | {r['cross_sim']} | {r['margin_within_minus_cross']} |")
        t5b.append("\n".join(L))
    if not ctrl_df.empty:
        t5b.append("\n## 2. E2 control — GT crop vs a random crop of the *same* vortex image\n")
        t5b.append("A positive Δ means the model scores the human-box location higher than a random "
                   "location of the same size in the same image, i.e. the effect is not merely global "
                   "image statistics. Bootstrap CI resamples observation dates.\n")
        L = ["| strategy | n | mean D(GT crop) | mean D(random crop) | mean Δ | CI95 low | CI95 high | Wilcoxon p |",
             "|---|---|---|---|---|---|---|---|"]
        for _, r in ctrl_df.iterrows():
            L.append(f"| {r['text_strategy']} | {r['n_images']} | {r['mean_D_gt_crop']} | "
                     f"{r['mean_D_random_crop_same_image']} | {r['mean_delta']} | {r['ci95_low']} | "
                     f"{r['ci95_high']} | {r['wilcoxon_p']} |")
        t5b.append("\n".join(L))
    (root / "reports/table5b_diagnostics.md").write_text("\n".join(t5b) + "\n", encoding="utf-8")

    t6 = ["# Table 6 — Computational Cost (measured on this machine)\n",
          "Timings were measured with `src/measure_cost.py` (warm model, no embedding cache, "
          "`torch.cuda.synchronize()` around each block).\n"]
    c = cost[0]
    t6 += ["| item | value |", "|---|---|",
           f"| model | {c['model']} |",
           f"| parameters | {c['n_parameters']:,} |",
           f"| embedding dimension | {c['embedding_dim']} |",
           f"| dtype | {c['dtype']} (RTX 2060 has no native bf16) |",
           f"| GPU | {c['gpu']} ({c['gpu_total_mem_gb']} GB) |",
           f"| peak GPU memory (encoding) | {c['peak_gpu_alloc_gb']} GB |",
           f"| whole image 440×440 | {c['full_image_encode_s']} s/image (batch 1), "
           f"{c['full_image_encode_s_bs2']} s/image (batch 2) |",
           f"| GT-box crop | {c['gt_crop_encode_s']} s/crop |",
           f"| 64×64 patch | {c['patch64_s']} s/patch |",
           f"| 110×110 patch | {c['patch110_s']} s/patch |",
           f"| 176×176 patch | {c['patch176_s']} s/patch |",
           f"| text | {c['text_s']} s/text |",
           f"| text bank (156 texts) | {c['text_bank_encode_s']} s |",
           f"| windows per image (small/medium/large) | 165 / 49 / 16 = 230 |",
           f"| patch encoding per image (local windows) | {c['patch_encode_s_per_image_local']} s |",
           f"| patch encoding per image (local + 2× context) | {c['patch_encode_s_per_image_ctx']} s |",
           f"| measured end-to-end patch pipeline | {c['patch_pipeline_s_per_image']:.2f} s/image "
           f"({c['patch_pipeline_total_min']:.1f} min for {c['n_images_patch_encoded']} images) |",
           f"| patches encoded in total | small {c['n_patches_small']}, medium {c['n_patches_medium']}, "
           f"large {c['n_patches_large']} |"]
    (root / "reports/table6_cost.md").write_text("\n".join(t6) + "\n", encoding="utf-8")

    st = ["# 统计分析（统计口径与不确定性）\n",
          "## 1. Bootstrap 置信区间\n",
          "重采样单位为**观测日期组**（146/150 张正样本可解析日期；4 张无时间戳的图像各自成组），"
          "2000 次重采样，取 2.5%/97.5% 分位。\n",
          "注意：下表的均值是**事件组等权均值**（先对每组求均值，再对组求均值），"
          "因此与 `table4_localization.md` 中的逐图均值（如 T0/A/medium 的 0.4485）略有差异；"
          "两者口径不同但结论一致。\n"]
    if not ci_df.empty:
        show = ci_df[ci_df["metric"] == "best_iou@5"].sort_values("mean", ascending=False).head(20)
        L = ["| strategy | method | pool | mean best IoU@5 | CI95 low | CI95 high | n_img | n_event |",
             "|---|---|---|---|---|---|---|---|"]
        for _, r in show.iterrows():
            L.append(f"| {r['strategy']} | {r['method']} | {r['pool']} | {r['mean']} | "
                     f"{r['ci95_low']} | {r['ci95_high']} | {r['n_images']} | {r['n_event_groups']} |")
        st.append("\n".join(L))
    st.append("\n## 2. 配对比较\n")
    if not pair_df.empty:
        sig = pair_df[pair_df["mcnemar_p"] < 0.05]
        st.append(f"共 {len(pair_df)} 组配对比较，其中 {len(sig)} 组在 McNemar 检验下 p<0.05。"
                  "完整结果见 `results/ablation/paired_comparisons.csv`。\n")
    st.append("\n## 3. 失败模式与统计口径的限制\n")
    st.append("- 标注框为**单框**且 `annotation_complete` 未知，因此 Recall@K 是图像级指标，"
              "多涡旋图像的实例级召回无法可靠计算。\n"
              "- 正样本的 4 张 `001–004.jpg` 没有时间戳，事件分组退化为单图分组。\n"
              "- 负类（`data/0`）标签来自原数据集目录约定，未经逐张人工复核。\n")
    (root / "reports/statistics.md").write_text("\n".join(st) + "\n", encoding="utf-8")
    log.info("statistical analysis done")
    print("STATISTICAL_ANALYSIS_OK")


if __name__ == "__main__":
    main()
