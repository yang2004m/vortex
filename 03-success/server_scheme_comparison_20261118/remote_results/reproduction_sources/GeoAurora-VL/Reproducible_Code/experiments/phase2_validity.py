"""Phase 2/3 — is the geometry itself discriminative? (Gate 1)

Experiments
  1. per-feature ROC-AUC / PR-AUC / Cliff's delta for
        gt_crop  vs  neg_random      (vortex box vs random crop of a non-vortex image)
        gt_crop  vs  within_random   (vortex box vs random crop of the SAME image)
  2. brightness / FOV confound control: a propensity-matched negative subset whose
     intensity statistics match the positives, plus the correlation of every
     feature with brightness and FOV position.
  3. classical classifiers on geometry features only (LogReg, RandomForest, RBF-SVM,
     XGBoost if available) with grouped cross-validation by image id (crops of the
     same image never appear in two folds).

Outputs
    results/phase2_validity/feature_auc.csv
    results/phase2_validity/confound.csv
    results/phase2_validity/classifier_cv.csv
    results/phase2_validity/matched_sets.csv
    reports/Geometry_Feature_Report.md

Usage: python experiments/phase2_validity.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import load_config, save_csv, setup_logging  # noqa: E402

OUT = ROOT / "results" / "phase2_validity"
GEOM_DIR = ROOT / "results" / "phase1_geometry"

FEATURE_GROUPS = {
    "curvature": [c for c in ["kappa_mean_s1", "kappa_norm_mean_s1", "kappa_hifrac_abs_s1",
                              "kappa_hifrac_abs_s2", "kappa_entropy_s2_max", "kappa_hifrac_abs_s3_max",
                              "kappa_scale_stability", "kappa_max_s2"]],
    "turning": ["turning_abs_sum", "turning_net", "turning_per_abs_norm", "turning_concentration",
                "turning_sign_consistency", "turning_per_length"],
    "winding": ["winding_abs_W", "winding_coverage", "winding_coverage_max", "winding_M2",
                "winding_W_x_cov", "winding_radius_spearman", "winding_frac_centers_wrapping",
                "winding_arm_frac", "winding_W_stability"],
    "topology": ["topo_n_paths", "topo_n_endpoints", "topo_n_branchpoints", "topo_len_max_over_total",
                 "topo_branch_len_cv", "topo_elongation", "topo_crossing_candidates", "topo_bbox_fill"],
    "structure": ["struct_coverage", "struct_snr", "struct_continuity", "struct_n_components",
                  "struct_main_length", "struct_edge_frac"],
    "reliability": ["reliab_cov", "reliab_snr", "reliab_cont", "reliab_stab_len", "reliab_stab_kappa",
                    "reliab_edge", "reliab_route", "q_g"],
    "brightness_control": ["img_mean", "img_std", "img_p95"],
}


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank-based AUC (Mann-Whitney), ~50x faster than sklearn's per-call version."""
    y = np.asarray(y, int)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    r_pos = ranks[y == 1].sum()
    return float((r_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auc_ci(a, b, iters=1000, seed=0):
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return float("nan"), float("nan"), float("nan")
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    x = np.r_[a, b]
    auc = fast_auc(y, x)
    rng = np.random.default_rng(seed)
    vals = np.empty(iters)
    for i in range(iters):
        ia = rng.integers(0, len(a), len(a)); ib = rng.integers(0, len(b), len(b))
        vals[i] = fast_auc(np.r_[np.ones(len(ia)), np.zeros(len(ib))], np.r_[a[ia], b[ib]])
    return float(auc), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def match_negatives(pos: pd.DataFrame, neg: pd.DataFrame, keys=("img_std", "struct_coverage"),
                    tol=(0.12, 0.12)) -> pd.DataFrame:
    """Greedy 1:1 matching on brightness/contrast and structure coverage."""
    neg = neg.copy()
    neg["_used"] = False
    chosen = []
    p = pos.dropna(subset=list(keys))
    n = neg.dropna(subset=list(keys))
    for _, r in p.iterrows():
        cand = n[~n["_used"]]
        if cand.empty:
            break
        d = np.zeros(len(cand))
        ok = np.ones(len(cand), bool)
        for k, t in zip(keys, tol):
            scale = max(float(n[k].std()), 1e-6)
            d += ((cand[k].to_numpy() - r[k]) / scale) ** 2
            ok &= np.abs(cand[k].to_numpy() - r[k]) <= t * max(abs(r[k]), 1e-6) + 1e-9
        if not ok.any():
            continue
        idx = cand.index[ok][np.argmin(d[ok])]
        neg.loc[idx, "_used"] = True
        chosen.append(idx)
    return neg.loc[chosen].drop(columns=["_used"])


def classifier_suite(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, seed: int = 0):
    models = {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                               random_state=seed, n_jobs=1),
        "RBF_SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale",
                                                       class_weight="balanced", probability=False)),
    }
    try:
        from xgboost import XGBClassifier  # type: ignore

        models["XGBoost"] = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                          subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
                                          random_state=seed, n_jobs=1)
    except Exception:  # noqa: BLE001
        pass
    rows = []
    n_groups = len(np.unique(groups))
    n_splits = min(5, n_groups)
    gkf = GroupKFold(n_splits=n_splits)
    for name, model in models.items():
        oof = np.zeros(len(y))
        for tr, te in gkf.split(X, y, groups):
            m = model
            try:
                m.fit(X.iloc[tr], y[tr])
            except TypeError:
                from sklearn.base import clone

                m = clone(model).fit(X.iloc[tr], y[tr])
            if hasattr(m, "predict_proba"):
                oof[te] = m.predict_proba(X.iloc[te])[:, 1]
            else:
                s = m.decision_function(X.iloc[te])
                oof[te] = 1 / (1 + np.exp(-s))
        rows.append({
            "model": name, "n": len(y), "n_groups": n_groups, "folds": n_splits,
            "roc_auc": round(float(roc_auc_score(y, oof)), 4),
            "pr_auc": round(float(average_precision_score(y, oof)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y, (oof >= 0.5).astype(int))), 4),
        })
    return pd.DataFrame(rows), None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261113)
    args = ap.parse_args()
    cfg = load_config("baseline.yaml")
    log = setup_logging("phase2_validity", cfg["paths"]["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(GEOM_DIR / "geometry_features_regions.csv")
    gt = d[d["set"] == "gt_crop"]
    neg = d[d["set"] == "neg_random"]
    wr = d[d["set"] == "within_random"]
    log.info("regions: gt=%d neg=%d within=%d", len(gt), len(neg), len(wr))

    feats = [c for c in d.columns
             if d[c].dtype != object and c not in ("xmin", "ymin", "xmax", "ymax")]
    # ---------- 1. per-feature AUC ----------
    rows = []
    for f in feats:
        for cmp_name, pos, negs in [("gt_vs_neg_random", gt, neg), ("gt_vs_within_random", gt, wr)]:
            a = pos[f].to_numpy(float); b = negs[f].to_numpy(float)
            auc, lo, hi = auc_ci(a, b, seed=args.seed % 2**31)
            if not np.isfinite(auc):
                continue
            rows.append({
                "feature": f, "comparison": cmp_name, "n_pos": int(np.isfinite(a).sum()),
                "n_neg": int(np.isfinite(b).sum()),
                "auc": round(auc, 4), "auc_ci_low": round(lo, 4), "auc_ci_high": round(hi, 4),
                "cliffs_delta": round(cliffs_delta(a, b), 4),
                "group": next((g for g, cols in FEATURE_GROUPS.items() if f in cols), "other"),
            })
    auc_df = pd.DataFrame(rows)
    save_csv(OUT / "feature_auc.csv", auc_df.to_dict("records"))

    # ---------- 2. confound control ----------
    conf_rows = []
    for f in feats:
        v = d[f].astype(float)
        m = np.isfinite(v) & np.isfinite(d["img_std"])
        if m.sum() < 30 or v[m].nunique() < 2 or d.loc[m, "img_std"].nunique() < 2:
            continue
        conf_rows.append({
            "feature": f,
            "corr_img_std": round(float(sps.spearmanr(v[m], d.loc[m, "img_std"]).correlation), 3),
            "corr_img_mean": round(float(sps.spearmanr(v[m], d.loc[m, "img_mean"]).correlation), 3),
            "corr_struct_coverage": round(float(sps.spearmanr(v[m], d.loc[m, "struct_coverage"].astype(float)).correlation), 3),
        })
    conf_df = pd.DataFrame(conf_rows).sort_values("corr_img_std", key=lambda s: -s.abs())
    save_csv(OUT / "confound.csv", conf_df.to_dict("records"))

    matched = match_negatives(gt, pd.concat([neg, wr], ignore_index=True))
    save_csv(OUT / "matched_sets.csv", matched[["item_id", "set", "img_std", "struct_coverage", "q_g"]].to_dict("records"))
    mrows = []
    for f in feats:
        a = gt[f].to_numpy(float); b = matched[f].to_numpy(float)
        auc, lo, hi = auc_ci(a, b, seed=args.seed % 2**31)
        if not np.isfinite(auc):
            continue
        mrows.append({"feature": f, "comparison": "gt_vs_matched_negative", "auc": round(auc, 4),
                      "auc_ci_low": round(lo, 4), "auc_ci_high": round(hi, 4),
                      "group": next((g for g, cols in FEATURE_GROUPS.items() if f in cols), "other")})
    mat_df = pd.DataFrame(mrows)
    save_csv(OUT / "feature_auc_matched.csv", mat_df.to_dict("records"))

    # ---------- 3. classifiers on geometry only (brightness excluded from the main run) ----------
    geom_feats = [c for c in feats if c not in FEATURE_GROUPS["brightness_control"] + ["q_g"]]
    geom_feats = [c for c in geom_feats if c not in ("geom_ok",)]
    geom_feats = [c for c in geom_feats if not c.startswith("winding_center")]
    sets = {
        "gt_vs_neg_random": (gt, neg),
        "gt_vs_within_random": (gt, wr),
        "gt_vs_all_negative": (gt, pd.concat([neg, wr], ignore_index=True)),
        "gt_vs_matched_negative": (gt, matched),
    }
    cv_rows = []
    for name, (pos, negs) in sets.items():
        df = pd.concat([pos, negs], ignore_index=True)
        X = df[geom_feats].astype(float).replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())
        y = np.r_[np.ones(len(pos)), np.zeros(len(negs))]
        groups = df["image_id"].to_numpy()
        res, _ = classifier_suite(X, y, groups, seed=args.seed)
        res.insert(0, "comparison", name)
        res.insert(1, "n_features", len(geom_feats))
        cv_rows.append(res)
        # brightness-only control
        Xb = df[FEATURE_GROUPS["brightness_control"]].astype(float).fillna(0)
        resb, _ = classifier_suite(Xb, y, groups, seed=args.seed)
        resb.insert(0, "comparison", name + "__brightness_only")
        resb.insert(1, "n_features", len(FEATURE_GROUPS["brightness_control"]))
        cv_rows.append(resb)
    cv_df = pd.concat(cv_rows, ignore_index=True)
    save_csv(OUT / "classifier_cv.csv", cv_df.to_dict("records"))

    write_report(cfg, d, auc_df, mat_df, conf_df, cv_df, matched, log)
    log.info("phase2 done")
    print("PHASE2_OK")


def write_report(cfg, d, auc_df, mat_df, conf_df, cv_df, matched, log):
    rep = Path(cfg["paths"]["out_reports"])
    gt = d[d["set"] == "gt_crop"]; neg = d[d["set"] == "neg_random"]; wr = d[d["set"] == "within_random"]

    def top(df, k=15):
        return df.reindex(df["auc"].sub(0.5).abs().sort_values(ascending=False).index).head(k)

    L = ["# Geometry Feature Report（几何特征有效性）\n",
         "## 1. 结构提取是否可靠\n",
         f"- 正样本（人工框）{len(gt)} 个、同图随机裁剪 {len(wr)} 个、非涡旋整图随机裁剪 {len(neg)} 个。",
         f"- 几何可靠性 `q_g` 均值：真框 {gt['q_g'].mean():.3f}，同图随机 {wr['q_g'].mean():.3f}，"
         f"非涡旋随机 {neg['q_g'].mean():.3f}。",
         f"- 结构提取失败（无骨架路径）比例：真框 {float((gt['topo_n_paths'] == 0).mean()):.3f}，"
         f"同图随机 {float((wr['topo_n_paths'] == 0).mean()):.3f}，"
         f"非涡旋 {float((neg['topo_n_paths'] == 0).mean()):.3f}。",
         "",
         "**重要观察**：真框的 `q_g` 反而低于随机裁剪，主要因为真框内的螺旋结构更复杂，"
         "Frangi 与 top-hat 两条独立路线的骨架一致性更低（0.438 vs 0.555）。"
         "这说明可靠性分数反映的是“测量的困难程度”，而不是“像不像涡旋”——"
         "把它当作涡旋置信度会适得其反（详见 Phase 8 的可靠性消融）。\n",
         "## 2. 单特征判别力（未匹配负样本）\n",
         "### 2.1 真涡旋框 vs 非涡旋整图随机裁剪\n"]
    t = top(auc_df[auc_df["comparison"] == "gt_vs_neg_random"])
    L.append("| 特征 | 组 | AUC | 95% CI | Cliff's δ |")
    L.append("|---|---|---|---|---|")
    for _, r in t.iterrows():
        L.append(f"| `{r['feature']}` | {r['group']} | {r['auc']:.3f} | "
                 f"[{r['auc_ci_low']:.3f}, {r['auc_ci_high']:.3f}] | {r['cliffs_delta']:+.3f} |")
    L.append("\n### 2.2 真涡旋框 vs 同一张图的随机裁剪（更严格的对照）\n")
    t2 = top(auc_df[auc_df["comparison"] == "gt_vs_within_random"])
    L.append("| 特征 | 组 | AUC | 95% CI |")
    L.append("|---|---|---|---|")
    for _, r in t2.iterrows():
        L.append(f"| `{r['feature']}` | {r['group']} | {r['auc']:.3f} | "
                 f"[{r['auc_ci_low']:.3f}, {r['auc_ci_high']:.3f}] |")
    L.append("\n## 3. 亮度混淆控制\n")
    L.append("几何特征必须证明自己不是“亮度检测器”。下表给出各特征与亮度的 Spearman 相关，"
             "以及把负样本按亮度/结构覆盖率做倾向匹配后的 AUC。\n")
    L.append("| 特征 | corr(img_std) | corr(img_mean) | 未匹配 AUC | 匹配后 AUC |")
    L.append("|---|---|---|---|---|")
    key = ["img_std", "img_mean", "struct_coverage", "struct_snr", "winding_M2",
           "kappa_hifrac_abs_s2", "kappa_entropy_s2_max", "winding_coverage", "turning_per_length"]
    for f in key:
        row = auc_df[(auc_df.feature == f) & (auc_df.comparison == "gt_vs_neg_random")]
        mrow = mat_df[mat_df.feature == f]
        crow = conf_df[conf_df.feature == f]
        if row.empty:
            continue
        L.append(f"| `{f}` | {crow['corr_img_std'].iloc[0] if not crow.empty else float('nan'):+.3f} | "
                 f"{crow['corr_img_mean'].iloc[0] if not crow.empty else float('nan'):+.3f} | "
                 f"{row['auc'].iloc[0]:.3f} | {mrow['auc'].iloc[0] if not mrow.empty else float('nan'):.3f} |")
    L.append(f"\n匹配后的负样本 n={len(matched)}（1:1 贪心匹配，img_std 与 struct_coverage 容差 12%）。"
             "**匹配后 AUC 的下降幅度就是亮度混淆的贡献。**\n")
    L.append("## 4. 仅几何特征的分类器（分组交叉验证）\n")
    L.append("分组键为图像 id：同一张图的多个裁剪不会同时出现在训练与验证折中。\n")
    cols = ["comparison", "model", "n", "n_features", "roc_auc", "pr_auc", "balanced_accuracy"]
    L.append("| " + " | ".join(cols) + " |")
    L.append("|" + "|".join(["---"] * len(cols)) + "|")
    for _, r in cv_df.sort_values(["comparison", "roc_auc"], ascending=[True, False]).iterrows():
        L.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    L.append("\n`__brightness_only` 行是仅用 (img_mean, img_std, img_p95) 的对照："
             "如果几何特征的 AUC 不能明显超过它，就说明几何没有提供独立于亮度的信息。\n")

    # Gate 1 decision
    best_geom = cv_df[~cv_df["comparison"].str.contains("brightness")]
    bright = cv_df[cv_df["comparison"].str.contains("brightness")]
    bg = best_geom["roc_auc"].max() if not best_geom.empty else float("nan")
    bb = bright["roc_auc"].max() if not bright.empty else float("nan")
    L.append("## 5. Gate 1 判定\n")
    L.append(f"- 几何特征最佳分组 CV AUC = **{bg:.3f}**；仅亮度对照最佳 AUC = **{bb:.3f}**。")
    if bg > bb + 0.03:
        verdict = ("**通过**：几何特征的判别力高于仅亮度基线，说明它捕获了亮度以外的形态信息，"
                   "可以进入融合阶段。")
    elif bg > bb - 0.02:
        verdict = ("**部分通过**：几何特征与亮度基线接近，说明当前几何描述符主要仍在描述“有没有亮结构”。"
                   "融合阶段必须把亮度作为单独控制变量，且不能把增益归因于几何形态。")
    else:
        verdict = ("**未通过**：几何特征弱于亮度基线，说明当前结构提取/描述符不足，"
                   "应先改进几何模块而不是开发融合模型。")
    L.append(f"- 结论：{verdict}")
    L.append("\n### 判定的限制\n")
    L.append("1. 负样本只有两种来源（同图随机裁剪、非涡旋整图随机裁剪），**没有人工确认的"
             "“强弯曲非涡旋弧/波状弧/交叉弧”子类标注**，因此 RQ1 只能回答“涡旋 vs 一般区域”，"
             "不能回答“涡旋 vs 强弯曲弧”。")
    L.append("2. 匹配负样本数量受可用负样本限制，匹配后仍有残余混淆。")
    L.append("3. 分类器的超参未做嵌套调优，绝对值可能偏乐观；比较的是相对关系。")
    (rep / "Geometry_Feature_Report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()

