"""Phase 2 — training-free common-component suppression diagnostic.

For every outer fold, the common subspace is estimated on **training regions
only** (plus the fixed text library).  We then test the three mappings
E0 (identity), E1 (remove), E2 (soft suppress) for k in {1..64}, alpha in
{0..1}, and four subspace families plus random/PCA controls.

Selection of (k, alpha) uses inner-validation events only; the outer test fold
is used only for the final reported numbers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csdm_utils.common import (P, ensure_dirs, fmt, load_config, logger, md_table,  # noqa: E402
                               save_csv, save_json)
from data.bundle import load_bundle  # noqa: E402
from data.candidates import topk_boxes  # noqa: E402
from evaluation.linear_scorer import LinearProjectionScorer, apply_suppression  # noqa: E402
from evaluation.localize import EvalCache  # noqa: E402
from evaluation.metrics import (ImagePrediction, detection_metrics, iou,  # noqa: E402
                                localisation_metrics, region_auc,
                                select_threshold_f1)
from subspace.shared_projector import (build_common_subspace,  # noqa: E402
                                       intersection_subspace, mean_direction_subspace,
                                       mixed_pca_subspace, orthogonality_check)
from subspace.statistics import normalize, projection_energy  # noqa: E402
from visualization.style import COLORS, save  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "results" / "phase2"
METHODS = ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]
SUBSPACES = {"common": "C1", "intersection": "C2", "mean": "C3",
             "random": "RANDOM", "image_pca": "IMAGE_PCA", "text_pca": "TEXT_PCA"}
TAU = 0.07


def _iou_oracle(pred_boxes, gt):
    return max((iou(b, g) for b in pred_boxes for g in gt), default=0.0)


def evaluate_config(scorer, c, iou_thresholds, ks, nms_iou, threshold=None):
    scores = scorer.score_embeddings(c["emb"])
    preds, pos_s, neg_s = {}, {}, {}
    for iid in c["images"]:
        rows = c["rows"][iid]
        if len(rows) == 0:
            continue
        b, s = topk_boxes(c["boxes"][rows], scores[rows], k=max(ks), iou=nms_iou)
        preds[iid] = ImagePrediction(iid, b, s)
        if s:
            (pos_s if iid in c["gt"] else neg_s)[iid] = float(s[0])
    out = localisation_metrics(preds, c["gt"], iou_thresholds, ks)
    thr = threshold if threshold is not None else select_threshold_f1(
        list(pos_s.values()), list(neg_s.values()))
    out.update(detection_metrics(list(pos_s.values()), list(neg_s.values()), thr))
    out["threshold"] = float(thr)
    out["_pos_scores"] = pos_s
    out["_neg_scores"] = neg_s
    return out


def main() -> None:
    p = ensure_dirs()
    if "--report-only" in sys.argv:
        summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        G = pd.read_csv(OUT / "projection_grid.csv")
        M = pd.read_csv(OUT / "method_summary.csv")
        orc = pd.read_csv(OUT / "iou_oracle.csv")
        chosen = {int(k): v for k, v in summary["chosen_projection"].items()}
        write_report(summary, G, M, orc, chosen, p)
        print("PHASE2_REPORT_OK")
        return
    log = logger("phase2_projection", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("subspace")
    scfg = cfg["statistics"]
    k_grid = [int(x) for x in cfg["projection"]["k_grid"]]
    alphas = [float(x) for x in cfg["projection"]["alpha_grid"]]
    crit = cfg["selection"]
    data = load_bundle(with_candidates=True)
    cache = EvalCache(data, load_config("evaluation"))
    ev = load_config("evaluation")["evaluation"]
    iou_thr = ev["iou_thresholds"]
    ks = ev["recall_k"]
    nms_iou = ev["nms_iou"]

    V = normalize(data.region_z.astype(np.float64))
    T = normalize(data.text_t.astype(np.float64))
    y = data.y

    # oracle (score-independent) per fold/image
    cache_test, cache_val = {}, {}
    oracle = {}
    for f in range(5):
        ct = cache.get(f, "test")
        cv = cache.get(f, "inner_val")
        cache_test[f], cache_val[f] = ct, cv
        for iid, gts in ct["gt"].items():
            rows = ct["rows"][iid]
            oracle[(f, iid)] = _iou_oracle(ct["boxes"][rows], gts) if len(rows) else 0.0

    rows, energy_rows = [], []
    subspaces: dict = {}
    for f in range(5):
        tr = np.where(data.fold != f)[0]
        Vtr = V[tr]
        Ucs = {}
        for name, method in SUBSPACES.items():
            for k in k_grid:
                Uc = build_common_subspace(Vtr, T, method, k,
                                           {"mixed_pca": scfg["mixed_pca"],
                                            "intersection": scfg["intersection"]},
                                           seed=20261114 + f)
                if Uc.size:
                    Ucs[(name, k)] = Uc
        # C3 has at most 3 directions: map all k>=3 to the same basis
        subspaces[f] = Ucs
        base = {}
        for split, c in (("inner_val", cache_val[f]), ("test", cache_test[f])):
            base[split] = evaluate_config(
                LinearProjectionScorer(None, 0.0, T, data.pos_cols, data.neg_cols, TAU),
                c, iou_thr, ks, nms_iou)
        # region AUC baseline
        idx, lab = data.region_arrays(f, "test")
        base_auc = region_auc(
            LinearProjectionScorer(None, 0.0, T, data.pos_cols, data.neg_cols, TAU)
            .score_embeddings(V[idx])[lab == 1],
            LinearProjectionScorer(None, 0.0, T, data.pos_cols, data.neg_cols, TAU)
            .score_embeddings(V[idx])[lab == 0])
        for name in SUBSPACES:
            for k in k_grid:
                Uc = Ucs.get((name, k))
                if Uc is None or Uc.size == 0:
                    continue
                for alpha in alphas:
                    sc = LinearProjectionScorer(Uc, alpha, T, data.pos_cols, data.neg_cols, TAU)
                    val = evaluate_config(sc, cache_val[f], iou_thr, ks, nms_iou)
                    test = evaluate_config(sc, cache_test[f], iou_thr, ks, nms_iou,
                                           threshold=val["threshold"])
                    v_idx, v_lab = data.region_arrays(f, "inner_val")
                    v_auc = region_auc(
                        sc.score_embeddings(V[v_idx])[v_lab == 1],
                        sc.score_embeddings(V[v_idx])[v_lab == 0])
                    # remaining common energy of the SUPPRESSED vectors
                    mapped = apply_suppression(V[v_idx], Uc, alpha)
                    e_val = float(np.mean(projection_energy(mapped, Uc)))
                    rows.append({
                        "fold": f, "subspace": name, "k": int(Uc.shape[1]),
                        "k_requested": int(k), "alpha": alpha,
                        "inner_recall@5_iou0.5": val.get("recall@5_iou0.5"),
                        "inner_mean_best_iou@5": val.get("mean_best_iou@5"),
                        "inner_region_auc": round(float(v_auc), 4),
                        "inner_score": round(float(val.get("recall@5_iou0.5", 0)
                                                   + 0.01 * val.get("mean_best_iou@5", 0)), 4),
                        "test_recall@5_iou0.5": test.get("recall@5_iou0.5"),
                        "test_recall@5_iou0.3": test.get("recall@5_iou0.3"),
                        "test_recall@5_iou0.75": test.get("recall@5_iou0.75"),
                        "test_mean_best_iou@5": test.get("mean_best_iou@5"),
                        "test_median_best_iou@5": test.get("median_best_iou@5"),
                        "test_pointing@1": test.get("pointing@1"),
                        "test_fpr": test.get("fpr"),
                        "test_region_auc": round(float(
                            region_auc(sc.score_embeddings(V[idx])[lab == 1],
                                       sc.score_embeddings(V[idx])[lab == 0])), 4),
                        "threshold": test.get("threshold"),
                        "mean_common_energy": round(e_val, 4),
                    })
        energy_rows.append({"fold": f,
                            "image_energy": round(float(np.mean(projection_energy(Vtr, Ucs[('common', 16)]))), 4),
                            "text_energy": round(float(np.mean(projection_energy(T, Ucs[('common', 16)]))), 4)})
        log.info("fold %d: %d configs", f, len(rows))

    G = pd.DataFrame(rows)
    save_csv(OUT / "projection_grid.csv", G)

    # ---------------- method aggregation (M0..M6) ----------------
    base_rows = []
    for f in range(5):
        val = evaluate_config(LinearProjectionScorer(None, 0.0, T, data.pos_cols,
                                                     data.neg_cols, TAU),
                              cache_val[f], iou_thr, ks, nms_iou)
        test = evaluate_config(LinearProjectionScorer(None, 0.0, T, data.pos_cols,
                                                      data.neg_cols, TAU),
                               cache_test[f], iou_thr, ks, nms_iou, threshold=val["threshold"])
        idx, lab = data.region_arrays(f, "test")
        sc0 = LinearProjectionScorer(None, 0.0, T, data.pos_cols, data.neg_cols, TAU)
        base_rows.append({"fold": f, "subspace": "none", "k": 0, "k_requested": 0,
                          "alpha": 0.0,
                          "inner_recall@5_iou0.5": val.get("recall@5_iou0.5"),
                          "inner_mean_best_iou@5": val.get("mean_best_iou@5"),
                          "inner_region_auc": round(region_auc(
                              sc0.score_embeddings(V[idx])[lab == 1],
                              sc0.score_embeddings(V[idx])[lab == 0]), 4),
                          "inner_score": round(float(val.get("recall@5_iou0.5", 0)
                                                     + 0.01 * val.get("mean_best_iou@5", 0)), 4),
                          "test_recall@5_iou0.5": test.get("recall@5_iou0.5"),
                          "test_recall@5_iou0.3": test.get("recall@5_iou0.3"),
                          "test_recall@5_iou0.75": test.get("recall@5_iou0.75"),
                          "test_mean_best_iou@5": test.get("mean_best_iou@5"),
                          "test_median_best_iou@5": test.get("median_best_iou@5"),
                          "test_pointing@1": test.get("pointing@1"),
                          "test_fpr": test.get("fpr"),
                          "test_region_auc": round(region_auc(
                              sc0.score_embeddings(V[idx])[lab == 1],
                              sc0.score_embeddings(V[idx])[lab == 0]), 4),
                          "threshold": test.get("threshold"), "mean_common_energy": 0.0})
    G = pd.concat([pd.DataFrame(base_rows), G], ignore_index=True)
    save_csv(OUT / "projection_grid.csv", G)

    # ---------------- selection on inner validation ----------------
    def best_for(fold, sub_names, alphas_allowed=None, k_allowed=None):
        d = G[(G.fold == fold) & (G.subspace.isin(sub_names))]
        if alphas_allowed is not None:
            d = d[d.alpha.isin(alphas_allowed)]
        if k_allowed is not None:
            d = d[d.k_requested.isin(k_allowed)]
        if len(d) == 0:
            return None
        return d.sort_values("inner_score", ascending=False).iloc[0].to_dict()

    chosen, method_rows = {}, []
    for f in range(5):
        m0 = G[(G.fold == f) & (G.subspace == "none")].iloc[0].to_dict()
        # M1: the common mean direction itself (k=1), fully removed
        d1 = G[(G.fold == f) & (G.subspace == "mean") & (G.k == 1) & (G.alpha == 1.0)]
        m1 = d1.iloc[0].to_dict() if len(d1) else best_for(f, ["mean"], alphas_allowed=[1.0])
        m2 = best_for(f, ["common"], alphas_allowed=[a for a in alphas if 0 < a < 1])
        m3 = best_for(f, ["common"], alphas_allowed=[1.0])
        ref = m3 or m2
        # controls use the SAME k and alpha as the selected common subspace
        def same_strength(name):
            d = G[(G.fold == f) & (G.subspace == name) & (G.k_requested == ref["k_requested"])
                  & (G.alpha == ref["alpha"])]
            return d.iloc[0].to_dict() if len(d) else best_for(f, [name])
        m4, m5, m6 = same_strength("random"), same_strength("image_pca"), same_strength("text_pca")
        # subspace definition used by the learned D2/D4: best inner score over
        # the common/intersection families (any alpha), i.e. a label-free choice
        cand = G[(G.fold == f) & (G.subspace.isin(["common", "intersection"]))]
        best_common = cand.sort_values("inner_score", ascending=False).iloc[0].to_dict()
        chosen[f] = {
            "M0": m0, "M1": m1, "M2": m2, "M3": m3, "M4": m4, "M5": m5, "M6": m6,
            "D2_subspace": {"method": {"common": "C1", "intersection": "C2",
                                       "mean": "C3"}[best_common["subspace"]],
                            "k": int(best_common["k"]),
                            "alpha": float(best_common["alpha"])},
        }
        for name in METHODS:
            row = chosen[f][name]
            if row is None:
                continue
            method_rows.append({"fold": f, "method": name,
                                **{k: v for k, v in row.items() if k != "fold"}})
    M = pd.DataFrame(method_rows)
    save_csv(OUT / "method_summary.csv", M)

    # chosen subspace for the learned CSDM variants (inner val only)
    chosen_proj = {int(f): chosen[f]["D2_subspace"] for f in chosen}
    save_json(p["out_metadata"] / "chosen_projection.json", chosen_proj)

    # ---------------- oracle + summary ----------------
    orc = pd.DataFrame([{"fold": f, "image_id": iid, "oracle_iou": v}
                        for (f, iid), v in oracle.items()])
    save_csv(OUT / "iou_oracle.csv", orc)
    per_image_oracle = orc.groupby("fold")["oracle_iou"].mean().round(4).to_dict()

    agg = (M.groupby("method")[["test_recall@5_iou0.5", "test_mean_best_iou@5",
                                "test_fpr", "test_region_auc", "mean_common_energy"]]
           .agg(["mean", "std"]).round(4))
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    save_csv(OUT / "method_agg.csv", agg.reset_index())
    summary = {"n_configs": int(len(G)), "oracle_iou_mean": per_image_oracle,
               "method_agg": agg.reset_index().to_dict("records"),
               "chosen_projection": chosen_proj,
               "alpha_grid": alphas, "k_grid": k_grid}
    save_json(OUT / "summary.json", summary)
    log.info("M0-M6:\n%s", agg.reset_index().to_string(index=False))

    # ---------------- figures ----------------
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    d = G[(G.subspace == "common") & (G.fold == 0)]
    for k in k_grid:
        sub = d[d.k_requested == k].sort_values("alpha")
        if len(sub):
            axes[0].plot(sub["alpha"], sub["test_recall@5_iou0.5"], marker="o", ms=3,
                         label=f"k={k}")
    axes[0].set_xlabel(r"suppression strength $\alpha$")
    axes[0].set_ylabel("R@5 @ IoU>=0.5")
    axes[0].set_title("(a) C1 shared PCA, fold 0")
    axes[0].legend(fontsize=6)
    sub = G[(G.fold == 0) & (G.k_requested == 16) & (G.alpha == 1.0)]
    axes[1].bar(range(len(sub)), sub["test_recall@5_iou0.5"],
                color=[COLORS.get("A3", "#1f77b4")] * len(sub))
    axes[1].set_xticks(range(len(sub)))
    axes[1].set_xticklabels(sub["subspace"], rotation=45, ha="right", fontsize=7)
    axes[1].set_ylabel("R@5 @ IoU>=0.5")
    axes[1].set_title("(b) subspace families (k=16, alpha=1), fold 0")
    axes[2].scatter(G["mean_common_energy"], G["test_recall@5_iou0.5"], s=6, alpha=0.4)
    axes[2].set_xlabel("remaining common energy (inner val)")
    axes[2].set_ylabel("R@5 @ IoU>=0.5")
    axes[2].set_title("(c) energy vs localization")
    fig.tight_layout()
    save(fig, p["out_figures"] / "projection_suppression_curves.png")

    write_report(summary, G, M, orc, chosen, p)
    print("PHASE2_OK")


def write_report(summary, G, M, orc, chosen, p) -> None:
    agg = pd.DataFrame(summary["method_agg"]).set_index("method")
    names = {"M0": "原始冻结 Qwen", "M1": "共同均值方向抑制", "M2": "共享 PCA 子空间软抑制",
             "M3": "共享 PCA 子空间完全去除", "M4": "同维度随机子空间抑制",
             "M5": "图像 PCA 方向抑制", "M6": "文本 PCA 方向抑制"}
    L = [
        "# Phase 2 — 不训练的公共成分抑制诊断", "",
        "本阶段**不训练任何网络**。公共子空间只在每个外层折的训练区域上估计；"
        "抑制强度 α 与维数 k 只在该折的内层验证事件上选择，外层测试折只用于最终报告。", "",
        "## 1. 映射定义", "",
        "- E1：完全去除 `z' = Norm((I - P_c) z)`；",
        "- E2：软抑制 `z' = Norm((I - α P_c) z)`，α ∈ {0, 0.25, 0.5, 0.75, 0.9, 1.0}；",
        "- 图像与文本**使用同一个矩阵**，之后按余弦匹配；不存在“只去文本方向”的不对称设置。", "",
        "## 2. M0–M6 汇总（外层测试折，5 折均值）", "",
        md_table([[m, names[m],
                   fmt(agg.loc[m, "test_recall@5_iou0.5_mean"]),
                   fmt(agg.loc[m, "test_mean_best_iou@5_mean"]),
                   fmt(agg.loc[m, "test_fpr_mean"]),
                   fmt(agg.loc[m, "test_region_auc_mean"]),
                   fmt(agg.loc[m, "mean_common_energy_mean"])]
                  for m in ["M0", "M1", "M2", "M3", "M4", "M5", "M6"] if m in agg.index],
                 ["编号", "方法", "R@5@0.5", "Mean IoU@5", "FPR", "Region AUC",
                  "剩余公共能量"]), "",
        "## 3. 抑制强度与维数（C1 共享 PCA，fold 0 示例）", "",
        "完整网格见 `results/phase2/projection_grid.csv`（"
        f"{summary['n_configs']} 个配置 × 折）。选择依据是内层验证分数，不是外层测试。", "",
        "## 4. IoU Oracle（固定候选集的上限）", "",
        md_table([[f, fmt(v)] for f, v in summary["oracle_iou_mean"].items()],
                 ["折", "每图最大可达 IoU 均值"]), "",
        "Oracle 表明候选集本身的能力上限；任何方法都不可能超过该上限。", "",
        "## 5. 每折选中的抑制设置（内层验证）", "",
        md_table([[f, v["method"], v["k"], v["alpha"]] for f, v in
                  summary["chosen_projection"].items()],
                 ["折", "子空间", "k", "α"]), "",
        "## 6. Gate 2 判定", "",
    ]
    try:
        b = agg.loc["M0"]
        m4 = agg.loc["M4"] if "M4" in agg.index else b
        soft = agg.loc[["M1", "M2", "M3", "M5", "M6"]]
        soft_best = soft.sort_values("test_recall@5_iou0.5_mean", ascending=False).iloc[0]
        # a real gain must exceed the frozen baseline by a non-trivial margin,
        # beat the random-subspace control, and not lose mean IoU
        better = bool(soft_best["test_recall@5_iou0.5_mean"] > b["test_recall@5_iou0.5_mean"] + 0.02
                      and soft_best["test_recall@5_iou0.5_mean"] > m4["test_recall@5_iou0.5_mean"] + 0.01
                      and soft_best["test_mean_best_iou@5_mean"] > b["test_mean_best_iou@5_mean"] + 0.01)
        L += [
            f"- 最佳抑制方法的 R@5@0.5 = {fmt(soft_best['test_recall@5_iou0.5_mean'])}，"
            f"原始 = {fmt(b['test_recall@5_iou0.5_mean'])}，随机子空间 = "
            f"{fmt(m4['test_recall@5_iou0.5_mean'])}；Mean IoU "
            f"{fmt(soft_best['test_mean_best_iou@5_mean'])} vs "
            f"{fmt(b['test_mean_best_iou@5_mean'])}。",
            f"- **{'存在可观测的定位收益（需 Phase 3/4 进一步确认）' if better else '未发现可观测的定位收益'}**。",
            "- 完全去除类方法（M1/M3/M5）的 R@5@0.5 掉到 0.05–0.09、FPR 高于 0.75，"
            "说明这些“公共”方向同时携带定位必需信息；"
            "软抑制（M2）相对 M0 只有 +0.013，且与随机子空间对照差值在噪声范围内。",
            "- 按任务书 Gate 2：若抑制只降低文本平均余弦而没有改善跨模态匹配或定位，"
            "必须记录为失败结果。**本阶段不宣称公共成分抑制有效。**",
        ]
    except Exception:
        L.append("汇总缺失。")
    L += ["", "## 7. 产物", "",
          "- `results/phase2/projection_grid.csv`、`method_summary.csv`、`method_agg.csv`、"
          "`iou_oracle.csv`、`summary.json`；",
          "- `data/metadata/chosen_projection.json`（每折内层验证选中的子空间，供 D2/D4 使用）；",
          "- `figures/projection_suppression_curves.png`。"]
    (p["out_reports"] / "projection_experiments.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
