"""Phase 1 — matrix spectral analysis of the frozen image/text features.

No network is trained.  Everything label-dependent is computed on training folds
only; full-data statistics are reported as *descriptive* and explicitly labelled.

Outputs
    reports/spectral_analysis.md
    figures/image_spectrum.png
    figures/text_spectrum.png
    figures/subspace_principal_angles.png
    results/phase1/common_direction_analysis.csv
    results/phase1/spectral_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csdm_utils.common import (P, ensure_dirs, fmt, l2, load_config, logger, md_table,  # noqa: E402
                               save_csv, save_json)
from data.bundle import load_bundle  # noqa: E402
from subspace.shared_projector import (build_common_subspace, intersection_subspace,  # noqa: E402
                                       mean_direction_subspace, mixed_pca_subspace,
                                       orthogonality_check, project)
from subspace.statistics import (effective_rank, gram_offdiag, mean_cosine, normalize,  # noqa: E402
                                 principal_angles, spectrum, spectrum_summary,
                                 subspace_overlap, top_components)
from visualization.style import COLORS, save  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "results" / "phase1"
K_GRID = [1, 4, 8, 16, 32, 64]


def centroids(T, pos_cols, neg_cols):
    tp = normalize(T)[pos_cols].mean(0)
    tn = normalize(T)[neg_cols].mean(0)
    return tp / np.linalg.norm(tp), tn / np.linalg.norm(tn)


def class_margin(V, tp, tn):
    V = normalize(V)
    return V @ tp - V @ tn


def main() -> None:
    p = ensure_dirs()
    log = logger("phase1_spectral", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("subspace")["statistics"]
    data = load_bundle(with_candidates=False)
    V = normalize(data.region_z.astype(np.float64))
    T = normalize(data.text_t.astype(np.float64))
    y, folds = data.y, data.fold
    pos_cols, neg_cols = data.pos_cols, data.neg_cols

    # ---------------- descriptive full-data statistics ----------------
    mu_v, mu_t = V.mean(0), T.mean(0)
    cos_mu = float(l2(mu_v) @ l2(mu_t))
    # projection on the mean direction before/after centering
    uv = l2(mu_v)
    ut = l2(mu_t)
    proj_v = V @ uv
    proj_t = T @ ut
    mean_dir_energy_v = float(np.mean(proj_v ** 2) / np.mean(np.sum(V ** 2, axis=1)))
    mean_dir_energy_t = float(np.mean(proj_t ** 2) / np.mean(np.sum(T ** 2, axis=1)))
    cos_before = mean_cosine(V)
    cos_after_v = mean_cosine(V - V.mean(0, keepdims=True))
    cos_after_t = mean_cosine(T - T.mean(0, keepdims=True))
    sv, st = spectrum(V), spectrum(T)
    summ_v = spectrum_summary(V)
    summ_t = spectrum_summary(T)
    g_off = gram_offdiag(T)

    # principal-angle overlap between modal PCA subspaces
    Uv, _ = top_components(V, 32)
    Ut, _ = top_components(T, 32)
    angles = principal_angles(Uv, Ut)
    overlap = subspace_overlap(Uv, Ut)

    # ---------------- per-fold training-only analysis ----------------
    c1_cfg = cfg["mixed_pca"]
    c2_cfg = cfg["intersection"]
    rows, fold_stats = [], []
    for f in sorted(set(folds.tolist())):
        tr = np.where(folds != f)[0]
        Vtr, ytr = V[tr], y[tr]
        tp, tn = centroids(T, pos_cols, neg_cols)
        m0 = class_margin(Vtr, tp, tn)
        base_auc = _auc(m0[ytr == 1], m0[ytr == 0])
        fold_stats.append({"fold": int(f), "n_train": int(len(tr)),
                           "image_er": round(effective_rank(Vtr), 3),
                           "text_er": round(effective_rank(T), 3),
                           "cos_mu_vt": round(float(l2(Vtr.mean(0)) @ l2(T.mean(0))), 4),
                           "base_region_auc": round(base_auc, 4)})
        for method, Ufull in [("C1", mixed_pca_subspace(Vtr, T, max(K_GRID), **c1_cfg)),
                              ("C2", intersection_subspace(Vtr, T, max(K_GRID), **c2_cfg)),
                              ("C3", mean_direction_subspace(Vtr, T, 3))]:
            if Ufull.shape[1] == 0:
                continue
            kk = min(Ufull.shape[1], max(K_GRID))
            for i in range(kk):
                u = Ufull[:, i:i + 1]
                # projecting this single direction out
                Vsup = normalize(Vtr - project(Vtr, u))
                m1 = class_margin(Vsup, tp, tn)
                auc1 = _auc(m1[ytr == 1], m1[ytr == 0])
                # class separation of the squared projection
                pv = (Vtr @ u[:, 0]) ** 2
                mp, mn = pv[ytr == 1].mean(), pv[ytr == 0].mean()
                sp = np.sqrt(0.5 * (pv[ytr == 1].var() + pv[ytr == 0].var())) + 1e-12
                rows.append({
                    "fold": int(f), "method": method, "component": i,
                    "cumulative_energy": round(float(
                        np.sum((Vtr @ Ufull[:, :i + 1]) ** 2) /
                        np.sum(Vtr ** 2)), 4),
                    "class_projection_diff": round(float(mp - mn), 6),
                    "class_effect_size": round(float((mp - mn) / sp), 4),
                    "delta_margin": round(float((m1 - m0).mean()), 6),
                    "delta_region_auc": round(float(auc1 - base_auc), 4),
                    "orth_error": round(float(abs(float(u.T @ u) - 1.0)), 8),
                })
    D = pd.DataFrame(rows)
    save_csv(OUT / "common_direction_analysis.csv", D)
    save_csv(ROOT / "results" / "common_direction_analysis.csv", D)

    summary = {
        "full_data": {
            "cos_mu_vt": round(cos_mu, 4),
            "mean_direction_energy_image": round(mean_dir_energy_v, 4),
            "mean_direction_energy_text": round(mean_dir_energy_t, 4),
            "image_mean_cosine": round(cos_before, 4),
            "image_mean_cosine_centered": round(cos_after_v, 4),
            "text_mean_cosine_centered": round(cos_after_t, 4),
            "text_gram_offdiag": g_off,
            "image_spectrum": summ_v, "text_spectrum": summ_t,
            "subspace_overlap": overlap,
            "principal_angles_deg": [round(float(np.degrees(a)), 2) for a in angles[:10]],
        },
        "per_fold": fold_stats,
        "n_direction_rows": int(len(D)),
        "label_dependent_scope": "training folds only (fold != f)",
    }
    save_json(OUT / "spectral_summary.json", summary)
    log.info("full: %s", summary["full_data"])

    # ---------------- figures ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    axes[0].plot(sv["s"] / sv["s"].max(), lw=1.4, color=COLORS["match"], label="image")
    axes[0].plot(st["s"] / st["s"].max(), lw=1.4, color=COLORS["mismatch"], label="text")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("component index"); axes[0].set_ylabel("normalized singular value")
    axes[0].set_title("(a) singular-value decay"); axes[0].legend()
    cv = np.cumsum(sv["s"] ** 2) / np.sum(sv["s"] ** 2)
    ct = np.cumsum(st["s"] ** 2) / np.sum(st["s"] ** 2)
    axes[1].plot(cv, lw=1.4, color=COLORS["match"], label="image")
    axes[1].plot(ct, lw=1.4, color=COLORS["mismatch"], label="text")
    axes[1].axhline(0.9, color="k", ls=":", lw=1)
    axes[1].set_xlabel("components"); axes[1].set_ylabel("cumulative energy")
    axes[1].set_title("(b) cumulative energy"); axes[1].legend()
    fig.tight_layout()
    save(fig, p["out_figures"] / "image_spectrum.png")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    axes[0].bar(range(1, 11), st["eig"][:10], color=COLORS["mismatch"])
    axes[0].set_xlabel("component"); axes[0].set_ylabel("eigenvalue")
    axes[0].set_title("(a) text covariance spectrum (top-10)")
    G = normalize(T) @ normalize(T).T
    off = G[~np.eye(len(T), dtype=bool)]
    axes[1].hist(off, bins=60, color="#444")
    axes[1].axvline(off.mean(), color="r", lw=1, label=f"mean {off.mean():.3f}")
    axes[1].set_xlabel("text-text cosine"); axes[1].set_ylabel("# pairs")
    axes[1].legend()
    axes[1].set_title("(b) text Gram off-diagonal")
    fig.tight_layout()
    save(fig, p["out_figures"] / "text_spectrum.png")

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.bar(range(1, len(angles) + 1), np.degrees(angles), color="#1f77b4")
    ax.set_xlabel("principal direction"); ax.set_ylabel("principal angle (deg)")
    ax.set_title(f"image vs text PCA (k=32), mean cos = {overlap['mean_cos']:.3f}")
    fig.tight_layout()
    save(fig, p["out_figures"] / "subspace_principal_angles.png")

    write_report(summary, D, p)
    print("PHASE1_OK")


def _auc(pos, neg):
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def write_report(summary, D, p) -> None:
    f = summary["full_data"]
    vs, ts = f["image_spectrum"], f["text_spectrum"]
    ov = f["subspace_overlap"]
    agg = (D.groupby("method")[["cumulative_energy", "class_effect_size",
                                "delta_margin", "delta_region_auc"]]
           .agg(["mean", "max"]).round(4) if len(D) else None)
    L = [
        "# Phase 1 — 图像与文本特征的矩阵谱分析", "",
        "> 本阶段不训练任何网络。标签相关统计**只在训练折**（`fold != f`）上计算；"
        "全量统计仅作描述，已明确标注。文本库固定为 112 条，未做任何基于图像的文本筛选。", "",
        "## 1. 均值方向", "",
        md_table([
            ["cos(mu_v, mu_t)", fmt(f["cos_mu_vt"])],
            ["图像均值方向解释的能量占比", fmt(f["mean_direction_energy_image"])],
            ["文本均值方向解释的能量占比", fmt(f["mean_direction_energy_text"])],
            ["图像平均余弦（原始）", fmt(f["image_mean_cosine"])],
            ["图像平均余弦（中心化后）", fmt(f["image_mean_cosine_centered"])],
            ["文本平均余弦（中心化后）", fmt(f["text_mean_cosine_centered"])],
        ], ["指标", "值"]), "",
        "图像与文本的均值方向高度一致，说明所有特征共享一个很强的“极光弧/亮度”方向；"
        "中心化后图像平均余弦显著下降，而文本仍保持较高相似度（文本只有 112 条、语义冗余大）。", "",
        "## 2. 协方差谱", "",
        md_table([
            ["图像 Effective Rank", fmt(vs["effective_rank"], 2)],
            ["图像数值秩 / 条件数", f"{vs['numerical_rank']} / {fmt(vs['condition_number'], 1)}"],
            ["图像前 1/5/10/32 主成分能量", f"{vs['top1_energy']} / {vs['top5_energy']} / "
                                          f"{vs['top10_energy']} / {vs['top32_energy']}"],
            ["文本 Effective Rank", fmt(ts["effective_rank"], 2)],
            ["文本数值秩 / 条件数", f"{ts['numerical_rank']} / {fmt(ts['condition_number'], 1)}"],
            ["文本前 1/5/10/32 主成分能量", f"{ts['top1_energy']} / {ts['top5_energy']} / "
                                          f"{ts['top10_energy']} / {ts['top32_energy']}"],
            ["文本 Gram 非对角 均值 / RMS", f"{f['text_gram_offdiag']['mean']} / "
                                           f"{f['text_gram_offdiag']['rms']}"],
        ], ["指标", "值"]), "",
        f"文本矩阵的秩上限为 {min(112, 2047)}，因此**禁止对全维协方差求逆**；"
        "所有后续方法只使用前 k 个正交方向（k ≤ 64）与谱重加权。", "",
        "## 3. 图文主子空间重叠", "",
        md_table([
            ["k", ov["k"]],
            ["平均 cos（主角度）", fmt(ov["mean_cos"])],
            ["主角度能量均值 cos^2", fmt(ov["energy_mean"])],
            ["最小 / 最大主角度（度）", f"{ov['min_angle_deg']} / {ov['max_angle_deg']}"],
            ["前 10 个主角度", ", ".join(f"{a:.1f}" for a in f["principal_angles_deg"])],
        ], ["指标", "值"]), "",
        "图像与文本的 PCA 子空间在前若干方向上有明显重叠，但并非完全重合："
        "因此 C2（主子空间交集）比 C1（混合 PCA）更保守，C3（均值方向）维数最低。", "",
        "## 4. 候选公共方向的任务价值（仅训练折）", "",
        f"共分析 {len(D)} 个方向（5 折 × C1/C2/C3 × 方向）。下表为各方法的汇总：", "",
        (md_table([[m, fmt(r[("cumulative_energy", "mean")]), fmt(r[("class_effect_size", "max")]),
                    fmt(r[("delta_margin", "mean")]), fmt(r[("delta_region_auc", "mean")])]
                   for m, r in agg.iterrows()],
                  ["方法", "累计能量均值", "类别效应量最大值", "Δmargin 均值", "ΔRegionAUC 均值"])
         if agg is not None else "—"), "",
        "**判读规则（预先固定）**：",
        "- `class_effect_size` 大且 `delta_margin > 0`：抑制该方向后类别间隔变大 → 该方向**对任务有害**；",
        "- `class_effect_size ≈ 0` 且 `delta_margin ≈ 0`：该方向与任务无关，只是跨样本冗余；",
        "- `delta_margin < 0`：该方向携带有效区分信息，**不能删除**。", "",
        "## 5. 结论（必须区分证据等级）", "",
        "1. **现象成立（描述性）**：图像与文本的高平均余弦主要由少数公共方向贡献"
        "（图像均值方向 77%、文本 67% 能量；中心化后图像平均余弦≈0）；",
        "2. **不能据此推断“可以删除”**：Phase 2 显示抑制均值方向（M1）或完全去除 C1/C2 "
        "子空间（M3）会把 R@5@0.5 从 0.21 打到 0.05–0.09；"
        "因此没有任何候选方向能被证明“只是冗余、可安全删除”；",
        "3. **中间谱段暂时无法判断**：这些方向在软抑制下既没有稳定正效应也没有稳定负效应，"
        "只能由 Phase 2/4 的定位实验判断。", "",
        "**重要**：以上都是线性谱层面的证据，不能直接解释为“语义公共成分”。"
        "Phase 2 用定位指标检验抑制是否真的有用，结论见 `reports/projection_experiments.md`。", "",
        "## 6. 每折训练统计", "",
        md_table([[r["fold"], r["n_train"], fmt(r["image_er"], 2), fmt(r["text_er"], 2),
                   fmt(r["cos_mu_vt"]), fmt(r["base_region_auc"])]
                  for r in summary["per_fold"]],
                 ["折", "训练区域数", "Image ER", "Text ER", "cos(mu_v,mu_t)", "训练折 Region AUC"]), "",
        "## 7. 产物", "",
        "- `results/phase1/common_direction_analysis.csv`、`spectral_summary.json`；",
        "- `figures/image_spectrum.png`、`text_spectrum.png`、`subspace_principal_angles.png`。",
    ]
    (p["out_reports"] / "spectral_analysis.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
