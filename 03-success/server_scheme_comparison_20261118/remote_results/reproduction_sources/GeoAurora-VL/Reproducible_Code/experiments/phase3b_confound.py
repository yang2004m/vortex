"""Phase 4b — is the geometry gain vortex-specific or just "amount of structured aurora"?

The Phase 4 geometry branch reaches Recall@5(IoU0.5)=0.83 versus 0.20 for the
semantic branch.  That number is only meaningful if the geometry branch is not
simply detecting "this window contains bright aurora structure" — the human
annotators also drew boxes on bright structures, so such a detector would look
excellent without knowing anything about vortices.

Controls implemented here
  1. structure-matched negatives: within an image, compare the GT window only
     against windows whose structure coverage is within +-30% of the GT window
     (i.e. also containing aurora), not against dark sky.
  2. structure-amount baseline: a logistic model on 6 "how much structure is
     here" features (coverage, skeleton length, snr, density, kappa, brightness).
     If geometry-only ~ structure-amount-only, the extra features add nothing.
  3. partial Spearman correlation between the geometry score and IoU(GT)
     controlling for structure coverage and brightness.

Usage: python experiments/phase3b_confound.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import save_csv, load_config, setup_logging  # noqa: E402
from evaluation.localization_metrics import ImagePrediction, best_iou_at_k, pointing_at_k, recall_at_k  # noqa: E402
from proposals.sliding_windows import rank_topk  # noqa: E402

OUT = ROOT / "results" / "phase3_fusion"
GEOM = ROOT / "results" / "phase1_geometry"
STRUCT_AMOUNT = ["struct_coverage", "struct_total_length", "struct_snr", "topo_mask_density",
                 "kappa_max_s2", "img_std"]


def within_image_auc_matched(df: pd.DataFrame, score_col: str, match_col: str = "struct_coverage",
                             tol: float = 0.3, label_col: str = "is_positive") -> tuple[float, int]:
    aucs, n_img = [], 0
    for _, g in df.groupby("image_id"):
        pos = g[g[label_col].astype(bool)]
        if pos.empty:
            continue
        pc = float(pos[match_col].mean())
        others = g[~g[label_col].astype(bool)]
        others = others[(others[match_col] - pc).abs() <= tol * max(pc, 1e-6)]
        if len(others) < 2:
            continue
        p = pos[score_col].to_numpy(float)
        n = others[score_col].to_numpy(float)
        wins = sum((pi > n).sum() + 0.5 * (pi == n).sum() for pi in p)
        aucs.append(wins / (len(p) * len(n)))
        n_img += 1
    return (float(np.mean(aucs)) if aucs else float("nan")), n_img


def partial_spearman(x, y, z):
    from scipy import stats as sps

    def resid(a, b):
        r = sps.spearmanr(a, b).correlation
        return r
    rxy = sps.spearmanr(x, y).correlation
    rxz = sps.spearmanr(x, z).correlation
    ryz = sps.spearmanr(y, z).correlation
    den = np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    return float((rxy - rxz * ryz) / den) if den > 1e-9 else float("nan")


def main() -> None:
    cfg = load_config("baseline.yaml")
    log = setup_logging("phase3b_confound", cfg["paths"]["out_reports"])
    df = pd.read_csv(OUT / "scored_candidates_medium.csv")
    geo = pd.read_csv(GEOM / "geometry_features_medium.csv")
    geo["patch_id"] = geo["item_id"]
    need = [c for c in STRUCT_AMOUNT if c not in df.columns]
    df = df.merge(geo[["patch_id"] + need], on="patch_id", how="left")
    log.info("loaded %d candidates", len(df))

    gt = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    gt = {r["image_id"]: eval(r["box_xyxy"]) for _, r in gt.iterrows()}
    split = pd.read_csv(Path(cfg["paths"]["out_data"]) / "splits" / "data_split.csv")
    smap = dict(zip(split["image_id"], split["split"]))

    # ---- 2. structure-amount baseline ----
    cols = STRUCT_AMOUNT
    tr = df[(df.split == "train") & (df.y_strict >= 0)]
    med = tr[cols].median()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced"))
    model.fit(tr[cols].fillna(med), tr["y_strict"].to_numpy(int))
    df["geo_score_struct_amount"] = model.decision_function(df[cols].fillna(med))
    # within-image z for all geometry variants
    for c in ["geo_score_struct_amount", "geo_score_strict", "geo_score_weak", "sem_score"]:
        g = df.groupby("image_id")[c]
        m = g.transform("median")
        iqr = (g.transform(lambda s: s.quantile(0.75)) - g.transform(lambda s: s.quantile(0.25))).clip(lower=1e-6)
        df[c + "_z"] = (df[c] - m) / iqr

    methods = {
        "SemanticOnly": "sem_score_z",
        "GeometryOnly": "geo_score_strict_z",
        "StructureAmountOnly": "geo_score_struct_amount_z",
        "CenterPriorOnly": "score_center_z",
        "LinearFusion_a0.75": "fusion_a075",
    }
    df["dist_center"] = np.hypot((df["xmin"] + df["xmax"]) / 2 - 220, (df["ymin"] + df["ymax"]) / 2 - 220)
    df["score_center"] = -df["dist_center"]
    g = df.groupby("image_id")["score_center"]
    med_c = g.transform("median")
    iqr_c = (g.transform(lambda s: s.quantile(0.75)) - g.transform(lambda s: s.quantile(0.25))).clip(lower=1e-6)
    df["score_center_z"] = (df["score_center"] - med_c) / iqr_c
    df["fusion_a075"] = 0.75 * df["sem_score_z"] + 0.25 * df["geo_score_strict_z"]
    # ---- centre + structure-amount baseline: the strongest *non-morphological* explanation ----
    base_cols = ["score_center_z", "struct_coverage", "struct_total_length", "struct_snr", "img_std"]
    tr2 = df[(df.split == "train") & (df.y_strict >= 0)]
    med2 = tr2[base_cols].median()
    m2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced"))
    m2.fit(tr2[base_cols].fillna(med2), tr2["y_strict"].to_numpy(int))
    df["geo_score_center_structure"] = m2.decision_function(df[base_cols].fillna(med2))
    gc = df.groupby("image_id")["geo_score_center_structure"]
    mc = gc.transform("median")
    ic = (gc.transform(lambda s: s.quantile(0.75)) - gc.transform(lambda s: s.quantile(0.25))).clip(lower=1e-6)
    df["geo_score_center_structure_z"] = (df["geo_score_center_structure"] - mc) / ic
    methods["CenterStructureOnly"] = "geo_score_center_structure_z"

    rows = []
    for name, col in methods.items():
        for split_name in ("val", "test"):
            sub = df[df.split == split_name]
            auc, n_img = within_image_auc_matched(sub, col)
            # hard negatives: only the 10 windows with the most structure in the image
            auc_hard, n_hard = [], 0
            for _, g2 in sub.groupby("image_id"):
                if not g2["is_positive"].any():
                    continue
                hard = g2.nlargest(10, "struct_coverage")
                if hard["is_positive"].sum() == 0:
                    continue
                p = hard[hard["is_positive"]][col].to_numpy(float)
                n = hard[~hard["is_positive"]][col].to_numpy(float)
                if len(n) < 1:
                    continue
                wins = sum((pi > n).sum() + 0.5 * (pi == n).sum() for pi in p)
                auc_hard.append(wins / (len(p) * len(n)))
                n_hard += 1
            preds = {}
            for image_id, g2 in sub.groupby("image_id"):
                boxes = g2[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
                b, s, _ = rank_topk(boxes, g2[col].to_numpy(float), 0.3, 5)
                preds[image_id] = ImagePrediction(image_id, b, s)
            gt_sp = {i: [b] for i, b in gt.items() if i in preds}
            r5_03 = float(np.mean(list(recall_at_k(preds, gt_sp, 5, 0.3).values())))
            r5_05 = float(np.mean(list(recall_at_k(preds, gt_sp, 5, 0.5).values())))
            bi = best_iou_at_k(preds, gt_sp, 5)
            rows.append({"method": name, "split": split_name,
                         "within_image_auc_structure_matched": round(auc, 4) if np.isfinite(auc) else None,
                         "n_matched_images": n_img,
                         "within_image_auc_top10_structure": round(float(np.mean(auc_hard)), 4) if auc_hard else None,
                         "n_hard_images": n_hard,
                         "recall@5_iou0.3": round(r5_03, 4), "recall@5_iou0.5": round(r5_05, 4),
                         "pointing@1": round(float(np.mean(list(pointing_at_k(preds, gt_sp, 1).values()))), 4),
                         "mean_best_iou@5": round(float(np.mean(list(bi.values()))), 4)})
    res = pd.DataFrame(rows)
    # unmasked within-image AUC for reference
    from fusion.linear_fusion import within_image_ranking_auc
    res["within_image_auc_all"] = [
        round(float(within_image_ranking_auc(df[df.split == r["split"]], methods[r["method"]])), 4)
        for _, r in res.iterrows()]
    save_csv(OUT / "confound_controls.csv", res.to_dict("records"))
    log.info("\n%s", res.to_string(index=False))

    # ---- 3. partial correlation ----
    t = df[df.split == "test"]
    pc = partial_spearman(t["geo_score_strict"], t["iou_gt"], t["struct_coverage"])
    pb = partial_spearman(t["geo_score_strict"], t["iou_gt"], t["img_std"])
    raw = float(pd.Series(t["geo_score_strict"]).corr(pd.Series(t["iou_gt"]), method="spearman"))
    save_csv(OUT / "partial_correlation.csv", [{
        "relation": "geo_score ~ IoU(GT)", "spearman": round(raw, 4),
        "partial_controlling_struct_coverage": round(pc, 4),
        "partial_controlling_img_std": round(pb, 4)}])

    verdict = []
    geom = res[(res.method == "GeometryOnly") & (res.split == "test")]
    sa = res[(res.method == "StructureAmountOnly") & (res.split == "test")]
    hyb = res[(res.method == "LinearFusion_a0.75") & (res.split == "test")]
    if not (geom.empty or sa.empty):
        g, s = geom.iloc[0], sa.iloc[0]
        verdict.append(f"- 结构量基线 R@5@0.5={s['recall@5_iou0.5']:.3f}；完整几何 R@5@0.5={g['recall@5_iou0.5']:.3f}。")
        verdict.append(f"- 结构匹配负样本下的图内排序 AUC：几何 {g['within_image_auc_structure_matched']}，"
                       f"结构量基线 {s['within_image_auc_structure_matched']}，"
                       f"语义 {res[(res.method=='SemanticOnly')&(res.split=='test')].iloc[0]['within_image_auc_structure_matched']}。")
        if (g["within_image_auc_structure_matched"] or 0) < 0.70:
            verdict.append("- **关键结论**：一旦只在“同样含亮结构”的窗口之间比较，几何排序能力显著下降，"
                           "说明 Phase 4 的高 Recall@5 主要来自“这个窗口有亮的弧结构”，"
                           "而不是“这个结构是涡旋”。这必须在论文中如实报告。")
        else:
            verdict.append("- 在结构匹配的硬负样本之间，几何仍保持较好的排序能力，说明其判别不完全由结构量决定。")
    (OUT / "confound_verdict.md").write_text("\n".join(["# Phase 4b 控制实验结论", ""] + verdict), encoding="utf-8")
    print("PHASE3B_OK")


if __name__ == "__main__":
    main()

