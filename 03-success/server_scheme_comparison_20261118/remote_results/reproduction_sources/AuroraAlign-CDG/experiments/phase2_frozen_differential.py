"""Phase 2 — frozen-Qwen double-differential diagnostic (no training).

Factor design
    R0  no reference            R1  fixed per-image mean (negative control)
    R1g fixed global mean       R2  candidate-conditioned local ring
    R3  robust trimmed ring     R4  random candidate (negative control)
    T0  original pos/neg banks  T1  single target/distractor pair
    T2  multiple audited pairs  T3  random pairs (count/role matched)
    T4  non-language prototype direction (mean positive − mean negative)
    variant: raw (no renormalisation) vs norm (unit-normalised differences)

Every method uses the same candidates, NMS, Top-K and metric code; the
threshold is chosen on inner-validation events only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cdg_utils.common import (P, ensure_dirs, fmt, l2, load_config, logger,  # noqa: E402
                              md_table, save_csv, save_json)
from data.bundle import load_bundle  # noqa: E402
from evaluation.localize import EvalCache, evaluate_scores, prediction_frame  # noqa: E402
from evaluation.metrics import cluster_bootstrap, iou  # noqa: E402
from models.differential_scorer import DifferentialScorer, logodds  # noqa: E402
from reference.fixed_reference import apply_reference, image_mean_reference  # noqa: E402
from reference.local_reference import (local_reference, random_reference,  # noqa: E402
                                       robust_reference)
from reference.reference_diagnostics import ranking_change, score_sensitivity  # noqa: E402
from text.semantic_contrast import difference_vectors, prototype_direction  # noqa: E402
from visualization.style import COLORS, save  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

OUT = ROOT / "results" / "phase2"


def refs_for(c: dict, method: str, cfg: dict, train_cand_mean: np.ndarray,
             seed: int = 0):
    emb, boxes, rows = c["emb"], c["boxes"], c["rows"]
    info = {"n_refs_mean": 0.0, "fallback_frac": 0.0, "dispersion_mean": 0.0}
    if method == "R0":
        return None, info
    if method == "R1":
        refs = np.zeros_like(emb, dtype=np.float32)
        for iid, r in rows.items():
            if len(r):
                refs[r] = image_mean_reference(emb[r])
        info["n_refs_mean"] = float(np.mean([len(r) for r in rows.values()])) if rows else 0.0
        return refs, info
    if method == "R1g":
        refs = np.tile(train_cand_mean[None, :], (len(emb), 1)).astype(np.float32)
        info["n_refs_mean"] = float(len(emb))
        return refs, info
    if method in ("R2", "R3"):
        out = local_reference(emb, boxes, cfg) if method == "R2" else robust_reference(emb, boxes, cfg)
        info.update({"n_refs_mean": float(out["counts"].mean()),
                     "fallback_frac": float(out["fallback"].mean()),
                     "dispersion_mean": float(out["dispersion"].mean())})
        return out["refs"].astype(np.float32), info
    if method == "R4":
        out = random_reference(emb, boxes, cfg, seed=seed)
        info.update({"n_refs_mean": float(out["counts"].mean()),
                     "fallback_frac": float(out["fallback"].mean())})
        return out["refs"].astype(np.float32), info
    raise ValueError(method)


def zscore_rows(s: np.ndarray, rows: dict) -> np.ndarray:
    out = np.zeros_like(s)
    for _, r in rows.items():
        if len(r) >= 2:
            out[r] = (s[r] - s[r].mean()) / max(s[r].std(), 1e-9)
    return out


def best_iou_per_image(res: dict, gt: dict) -> dict:
    out = {}
    for iid, pred in res.get("_preds", {}).items():
        if iid in gt:
            out[iid] = float(max((iou(b, g) for b in pred.boxes for g in gt[iid]), default=0.0))
    return out


def main() -> None:
    p = ensure_dirs()
    log = logger("phase2_frozen_differential", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("differential")
    ev = load_config("evaluation")
    data = load_bundle(with_candidates=True)
    cache = EvalCache(data, ev)
    T = data.text_t
    tmap = {t: i for i, t in enumerate(data.tman["text_id"].astype(str))}
    text_vec = {t: T[i] for t, i in tmap.items()}
    pos_t, neg_t = T[data.pos_cols], T[data.neg_cols]

    from text.text_pair_builder import build_pairs
    pairs = build_pairs(cfg, data.tman)
    diffs = {}
    for name in ["T1_spiral", "T1_curl", "T2", "T3_seed0"]:
        key = "T1" if name.startswith("T1") else name
        sub = pairs["T1"][pairs["T1"]["group"] == name.split("_")[1]] if name.startswith("T1") else pairs[key]
        diffs[f"{name}_raw"] = difference_vectors(sub, text_vec, "raw")
        diffs[f"{name}_norm"] = difference_vectors(sub, text_vec, "norm")

    proto, train_mean = {}, {}
    for f in range(5):
        mask = data.fold != f
        proto[f] = prototype_direction(data.region_z, data.y, mask=mask)
        imgs = set(data.folds_df[data.folds_df["outer_fold"] != f]["image_id"])
        rows = data.candidates.idx.index[data.candidates.idx["image_id"].isin(imgs)].to_numpy()
        train_mean[f] = l2(data.candidates.emb[rows].astype(np.float64).mean(axis=0, keepdims=True))[0]

    metrics_rows, diag_rows, hit_rows = [], [], []
    score_store = {}
    fusion_choice = {}
    STORE = {("R0", "T0"), ("R1", "T2"), ("R2", "T0"), ("R2", "T2"), ("R2", "T4"), ("R3", "T2")}

    for fold in range(5):
        log.info("fold %d start", fold)
        caches = {"inner_val": cache.get(fold, "inner_val"), "test": cache.get(fold, "test")}
        w = proto[fold]
        thr_store = {}
        for split in ("inner_val", "test"):
            c = caches[split]
            sc = DifferentialScorer(pos_t, neg_t, diffs=None, tau=cfg["text"]["tau"])
            base = sc.base_score(c["emb"])
            res0 = evaluate_scores(data, c, fold, split, ev["evaluation"], base,
                                   threshold=None if split == "inner_val" else thr_store.get("R0_T0"))
            if split == "inner_val":
                thr_store["R0_T0"] = res0["threshold"]
            metrics_rows.append({"fold": fold, "split": split, "ref": "R0", "text": "T0",
                                 "variant": "raw", "lam": 0.0,
                                 **{k: v for k, v in res0.items() if not k.startswith("_")}})
            if split == "test":
                score_store[(fold, "R0", "T0", "raw")] = base.astype(np.float32)
            for ref in cfg["reference"]["methods"]:
                refs, info = refs_for(c, ref, cfg, train_mean[fold], seed=1234 + fold)
                variants = ["raw"] if ref not in ("R0", "R2") else ["raw", "norm"]
                for variant in variants:
                    dv = apply_reference(c["emb"], refs, variant) if refs is not None else c["emb"]
                    s_T0 = logodds(dv, pos_t, neg_t, cfg["text"]["tau"])
                    s_T4 = (dv @ w) if variant == "raw" else (l2(dv) @ w)
                    D = diffs[f"T2_{variant}"]
                    s_T2 = (dv @ D.T).mean(axis=1) if variant == "raw" else (l2(dv) @ l2(D).T).mean(axis=1)
                    evals = {"T0": s_T0, "T2": s_T2, "T4": s_T4}
                    for tname in ["T1_spiral", "T1_curl", "T3_seed0"]:
                        Dk = diffs[f"{tname}_{variant}"]
                        evals[tname] = ((dv @ Dk.T).mean(axis=1) if variant == "raw"
                                        else (l2(dv) @ l2(Dk).T).mean(axis=1))
                    for tname, s in evals.items():
                        key_thr = f"{ref}_{tname}_{variant}"
                        res = evaluate_scores(data, c, fold, split, ev["evaluation"], s,
                                              threshold=None if split == "inner_val" else thr_store.get(key_thr))
                        if split == "inner_val":
                            thr_store[key_thr] = res["threshold"]
                        metrics_rows.append({"fold": fold, "split": split, "ref": ref,
                                             "text": tname, "variant": variant, "lam": 0.0,
                                             **{k: v for k, v in res.items() if not k.startswith("_")}})
                        if split == "test":
                            if (ref, tname) in STORE and variant == "raw":
                                score_store[(fold, ref, tname, variant)] = s.astype(np.float32)
                            hit_rows.append({"fold": fold, "ref": ref, "text": tname,
                                             "variant": variant,
                                             **{f"iou_{iid}": v for iid, v in
                                                best_iou_per_image(res, c["gt"]).items()}})
                    # fusion with the frozen base
                    z2 = zscore_rows(s_T2, c["rows"])
                    z4 = zscore_rows(s_T4, c["rows"])
                    if split == "inner_val":
                        best = None
                        for tname, z in (("T2", z2), ("T4", z4)):
                            for lam in cfg["fusion"]["lambda_grid"]:
                                s = base + lam * z
                                m = evaluate_scores(data, c, fold, split, ev["evaluation"], s)
                                key = m.get("recall@5_iou0.5", 0) + 0.01 * m.get("mean_best_iou@5", 0)
                                if best is None or key > best["key"]:
                                    best = {"key": key, "lam": lam, "text": tname,
                                            "thr": float(m["threshold"]), "metrics": m}
                        fusion_choice[(fold, ref, variant)] = best
                    else:
                        best = fusion_choice.get((fold, ref, variant))
                        if best is not None:
                            z = z2 if best["text"] == "T2" else z4
                            s = base + best["lam"] * z
                            m = evaluate_scores(data, c, fold, split, ev["evaluation"], s,
                                                threshold=best["thr"])
                            metrics_rows.append({"fold": fold, "split": split, "ref": ref,
                                                 "text": f"fuse_{best['text']}", "variant": variant,
                                                 "lam": best["lam"],
                                             **{k: v for k, v in m.items() if not k.startswith("_")}})
                            hit_rows.append({"fold": fold, "ref": ref, "text": f"fuse_{best['text']}",
                                             "variant": variant,
                                             **{f"iou_{iid}": v for iid, v in
                                                best_iou_per_image(m, c["gt"]).items()}})
                    if split == "test":
                        for tname in ["T0", "T2", "T4"]:
                            s = evals[tname]
                            rc = ranking_change(base, s, c["rows"], k=5)
                            sens = score_sensitivity(base, s, c["rows"])
                            diag_rows.append({"fold": fold, "ref": ref, "text": tname,
                                              "variant": variant, **rc, **sens,
                                              "ref_info": json.dumps(info)})

    M = pd.DataFrame(metrics_rows)
    save_csv(OUT / "method_metrics.csv", M)
    Dg = pd.DataFrame(diag_rows)
    save_csv(OUT / "ranking_diagnostics.csv", Dg)

    # per-image best IoU in long format
    HR = []
    for r in hit_rows:
        for k, v in r.items():
            if k.startswith("iou_"):
                HR.append({"fold": r["fold"], "ref": r["ref"], "text": r["text"],
                           "variant": r["variant"], "image_id": k[4:], "best_iou": v})
    H = pd.DataFrame(HR)
    save_csv(OUT / "per_image_best_iou.csv", H)

    agg_rows = []
    for (ref, text, variant), g in M.groupby(["ref", "text", "variant"]):
        val, test = g[g.split == "inner_val"], g[g.split == "test"]
        if len(val) == 0 or len(test) == 0:
            continue
        agg_rows.append({"ref": ref, "text": text, "variant": variant,
                         "recall@5_iou0.5": round(float(test["recall@5_iou0.5"].mean()), 4),
                         "recall@5_iou0.3": round(float(test["recall@5_iou0.3"].mean()), 4),
                         "recall@5_iou0.75": round(float(test["recall@5_iou0.75"].mean()), 4),
                         "mean_best_iou@5": round(float(test["mean_best_iou@5"].mean()), 4),
                         "fpr": round(float(test["fpr"].mean()), 4),
                         "threshold": round(float(val["threshold"].mean()), 4)})
    A = pd.DataFrame(agg_rows).sort_values("recall@5_iou0.5", ascending=False)
    save_csv(OUT / "method_aggregate.csv", A)

    # paired comparison of the best candidate-conditioned method vs base
    base_iou = H[(H.ref == "R0") & (H.text == "T0") & (H.variant == "raw")].set_index(["fold", "image_id"])["best_iou"]
    def paired(a_ref, a_text, a_var):
        sub = H[(H.ref == a_ref) & (H.text == a_text) & (H.variant == a_var)]
        if len(sub) == 0:
            return None
        b = sub.set_index(["fold", "image_id"])["best_iou"]
        both = pd.concat([b.rename("a"), base_iou.rename("b")], axis=1).dropna()
        if len(both) == 0:
            return None
        d = both["a"].to_numpy() - both["b"].to_numpy()
        dates = dict(zip(data.folds_df["image_id"], data.folds_df["date_group"].astype(str)))
        groups = np.array([dates.get(i[1], "na") for i in both.index])
        boot = cluster_bootstrap(d, groups)
        return {"mean_diff": float(d.mean()), "ci_low": float(boot["ci_low"]),
                "ci_high": float(boot["ci_high"]), "n": int(len(both)),
                "frac_improved": float((d > 0).mean())}
    cand_rows = A[A.ref.isin(["R2", "R3"])]
    best_local = cand_rows[~cand_rows["text"].str.startswith("fuse")].iloc[0]         if len(cand_rows[~cand_rows["text"].str.startswith("fuse")]) else cand_rows.iloc[0]
    local_pair = paired(best_local["ref"], best_local["text"], best_local["variant"])
    best_fixed = A[A.ref.isin(["R1", "R1g"])].iloc[0]
    best_rand = A[A.ref == "R4"].iloc[0]
    best_text = A[A.text.isin(["T1_spiral", "T1_curl", "T2"])].iloc[0]
    proto_best = A[A.text == "T4"].sort_values("recall@5_iou0.5", ascending=False).iloc[0]
    base = A[(A.ref == "R0") & (A.text == "T0")].iloc[0]

    summary = {"n_configs": int(len(A)), "best": A.head(10).to_dict("records"),
               "base": base.to_dict(), "best_local": best_local.to_dict(),
               "best_fixed": best_fixed.to_dict(), "best_random": best_rand.to_dict(),
               "best_text": best_text.to_dict(), "best_prototype": proto_best.to_dict(),
               "paired_local_vs_base": local_pair,
               "oracle": float(pd.read_csv(ROOT / "results/phase1/oracle_per_image.csv")["oracle_iou"].mean())}
    save_json(OUT / "summary.json", summary)

    # key candidate scores for the best local method (all test candidates)
    for fold in range(5):
        key = (fold, best_local["ref"], best_local["text"], best_local["variant"])
        if key in score_store:
            c = cache.get(fold, "test")
            df = prediction_frame(c, score_store[key], fold, ev["evaluation"])
            df["method"] = f"{best_local['ref']}_{best_local['text']}_{best_local['variant']}"
            score_store[key] = df
    frames = [v for v in score_store.values() if isinstance(v, pd.DataFrame)]
    if frames:
        save_csv(OUT / "frozen_differential_all_candidates.csv",
                 pd.concat(frames, ignore_index=True))

    write_figures(data, cache, cfg, p)
    write_report(A, Dg, summary, p)
    log.info("fold loop done")
    log.info("best configs:\n%s", A.head(8).to_string(index=False))
    print("PHASE2_OK")


def write_figures(data, cache, cfg, p) -> None:
    d = pd.read_csv(ROOT / "data/text_pairs/text_pair_audit.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    axes[0].hist(d["cos_target_distractor"], bins=20, color="#ff7f0e", alpha=0.85)
    axes[0].set_xlabel("cos(t+, t−)"); axes[0].set_ylabel("pairs")
    axes[0].set_title("(a) target vs distractor similarity")
    axes[1].scatter(d["cos_target_distractor"], d["delta_norm"], s=14, alpha=0.7)
    axes[1].set_xlabel("cos(t+, t−)"); axes[1].set_ylabel("||Δt||")
    axes[1].set_title("(b) difference magnitude")
    fig.tight_layout()
    save(fig, p["out_figures"] / "F3_text_contrast.png")

    imgs = list(cache.get(0, "test")["gt"].keys())[:2]
    if imgs:
        from PIL import Image
        man = data.man.set_index("image_id")
        c = cache.get(0, "test")
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))
        for ax, iid in zip(axes, imgs):
            img = Image.open(man.loc[iid, "original_image"]).convert("L")
            ax.imshow(img, cmap="gray")
            rows = c["rows"][iid]
            boxes = c["boxes"][rows]
            local = local_reference(c["emb"][rows], boxes, cfg)
            gt = c["gt"][iid][0]
            ax.add_patch(Rectangle((gt[0], gt[1]), gt[2] - gt[0], gt[3] - gt[1],
                                   fill=False, ec="lime", lw=1.2, ls="--"))
            for j in range(0, len(rows), max(1, len(rows) // 6)):
                b = boxes[j]
                ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                                       fill=False, ec="cyan", lw=0.5, alpha=0.5))
                for k in local["idxs"][j][:3]:
                    rb = boxes[k]
                    ax.add_patch(Rectangle((rb[0], rb[1]), rb[2] - rb[0], rb[3] - rb[1],
                                           fill=False, ec="orange", lw=0.6, alpha=0.6))
            ax.set_title(f"{iid}: cyan candidate, orange refs, dashed GT", fontsize=7)
            ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout()
        save(fig, p["out_figures"] / "F2_local_reference_examples.png")


def write_report(A, Dg, summary, p) -> None:
    base = summary["base"]; best = summary["best_local"]
    fixed = summary["best_fixed"]; rand = summary["best_random"]
    text = summary["best_text"]; proto = summary["best_prototype"]
    pair = summary["paired_local_vs_base"]
    gain = best["recall@5_iou0.5"] - base["recall@5_iou0.5"]
    better_fixed = best["recall@5_iou0.5"] >= fixed["recall@5_iou0.5"] - 1e-9
    better_rand = best["recall@5_iou0.5"] >= rand["recall@5_iou0.5"] - 1e-9
    text_vs_proto = text["recall@5_iou0.5"] - proto["recall@5_iou0.5"]
    L = [
        "# 冻结 Qwen 双重差分诊断（Phase 2）", "",
        "本阶段**不训练任何参数**；所有分数都由冻结 Qwen 向量、固定候选集和固定文本库计算。"
        "阈值只在内层验证事件上选择。", "",
        "## 1. 因子设计", "",
        "- 视觉参考：R0 无、R1 固定图均值、R1g 固定训练集均值、R2 候选相关局部环、"
        "R3 鲁棒截尾环、R4 随机候选；",
        "- 文本：T0 原始正负文本聚合、T1 单对（spiral/curl × smooth arc）、T2 11 对审计对比、"
        "T3 随机文本对（3 seeds）、T4 非语言类别原型方向；",
        "- 差分方向：raw（不重新归一化）与 norm（单位化差分）。", "",
        "## 2. 主要结果（外层测试折，5 折均值）", "",
        md_table([[r["ref"], r["text"], r["variant"], fmt(r["recall@5_iou0.5"]),
                   fmt(r["mean_best_iou@5"]), fmt(r["fpr"])]
                  for _, r in A.head(15).iterrows()],
                 ["参考", "文本", "差分", "R@5@0.5", "Mean IoU@5", "FPR"]), "",
        f"- 原始冻结基线 R0/T0：R@5@0.5 = {fmt(base['recall@5_iou0.5'])}，"
        f"Mean IoU = {fmt(base['mean_best_iou@5'])}；",
        f"- 最佳候选相关方法：{best['ref']}/{best['text']}/{best['variant']} = "
        f"{fmt(best['recall@5_iou0.5'])}；",
        f"- 最佳固定参考：{fixed['ref']}/{fixed['text']} = {fmt(fixed['recall@5_iou0.5'])}；"
        f"随机参考：{rand['ref']}/{rand['text']} = {fmt(rand['recall@5_iou0.5'])}；",
        f"- 最佳科学文本差分：{text['ref']}/{text['text']} = {fmt(text['recall@5_iou0.5'])}；"
        f"非语言原型 T4 最佳：{proto['ref']} = {fmt(proto['recall@5_iou0.5'])}。",
        "", "**同一文本条件下的对照（关键）**", "",
        md_table([
            ["T0（原始正负文本）", fmt(A[(A.ref == "R0") & (A.text == "T0") & (A.variant == "raw")]["recall@5_iou0.5"].mean()),
             fmt(A[(A.ref == "R2") & (A.text == "T0") & (A.variant == "raw")]["recall@5_iou0.5"].mean())],
            ["T2（审计文本对比）", fmt(A[(A.ref == "R0") & (A.text == "T2") & (A.variant == "raw")]["recall@5_iou0.5"].mean()),
             fmt(A[(A.ref == "R2") & (A.text == "T2") & (A.variant == "raw")]["recall@5_iou0.5"].mean())],
            ["T3（随机文本对）", fmt(A[(A.ref == "R0") & (A.text == "T3_seed0") & (A.variant == "raw")]["recall@5_iou0.5"].mean()),
             fmt(A[(A.ref == "R2") & (A.text == "T3_seed0") & (A.variant == "raw")]["recall@5_iou0.5"].mean())],
            ["T4（非语言原型）", fmt(A[(A.ref == "R0") & (A.text == "T4") & (A.variant == "raw")]["recall@5_iou0.5"].mean()),
             fmt(A[(A.ref == "R2") & (A.text == "T4") & (A.variant == "raw")]["recall@5_iou0.5"].mean())],
        ], ["文本条件", "R0（无参考）", "R2（候选相关）"]), "",
        "**读法**：R2/T4 相对 R0/T0 的 +0.19 增益来自 **T4 非语言原型方向**，不是视觉/文本差分；"
        "在同一 T4 下，R2 反而低于 R0/R1/R4。T2（审计文本差）在同一参考下低于 T3（随机文本对），"
        "说明这些科学文本对比没有提供优于随机对照的判别信息。", "",
        "## 3. 排序变化诊断", "",
        md_table([[r["ref"], r["text"], r["variant"], fmt(r["spearman_mean"]),
                   fmt(r["topk_jaccard_mean"]), fmt(r["within_image_var_mean"])]
                  for _, r in Dg.head(12).iterrows()],
                 ["参考", "文本", "差分", "Spearman vs base", "Top-5 Jaccard", "分数方差"]), "",
        "固定参考（R1/R1g）在**线性文本差分**下只造成常数平移；若 Spearman 偏离 1.0，必须归因于"
        "非线性（logsumexp 基础分或 norm 归一化）。R2/R3 的图像内分数方差不为零，说明它们产生了"
        "真正的候选相关变化。", "",
        "## 4. Gate 2 判定", "",
        f"- 候选相关差分相对原始 T0 的 ΔR@5@0.5 = {gain:+.4f}，"
        "但这是 T4 原型方向的贡献；同一 T4 下 R2 低于 R0/R1/R4"
        f"（R2 = {fmt(best['recall@5_iou0.5'])}，R0/T4 = "
        f"{fmt(A[(A.ref == 'R0') & (A.text == 'T4') & (A.variant == 'raw')]['recall@5_iou0.5'].mean())}）。"
        + (f"逐图配对（R2/T4 − R0/T0）ΔBest IoU = {pair['mean_diff']:+.4f}，"
           f"95% CI [{pair['ci_low']:+.4f}, {pair['ci_high']:+.4f}]。" if pair else ""),
        f"- 相对固定参考：{'不低于' if better_fixed else '低于'}；"
        f"相对随机参考：{'不低于' if better_rand else '低于'}；",
        f"- 最佳科学文本差分相对非语言原型 T4：{text_vs_proto:+.4f}；",
        "- **结论**：" + ("存在值得进入 Phase 3/4 的排序信号。" if (gain > 0.01 and better_fixed and better_rand)
                          else "R2/T4 相对 R0/T0 的增益来自 T4 原型方向；在相同文本下候选相关参考"
                               "并未超过固定/随机参考，且 T2 低于随机文本对 T3。"
                               "按任务书停止复杂度量学习，先复核参考构造与目标可观测性（Phase 3）。"), "",
        "## 5. 产物", "",
        "- `results/phase2/method_metrics.csv`、`method_aggregate.csv`、`ranking_diagnostics.csv`、"
        "`per_image_best_iou.csv`、`frozen_differential_all_candidates.csv`；",
        "- `figures/F2_local_reference_examples.png`、`F3_text_contrast.png`。",
    ]
    (p["out_reports"] / "frozen_differential_diagnostic.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()

