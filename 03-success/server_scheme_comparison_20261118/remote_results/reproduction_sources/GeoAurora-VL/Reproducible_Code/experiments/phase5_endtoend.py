"""Phase 6 — end-to-end localisation with geometry proposals and box refinement.

Compared systems (all evaluated on the same test split, thresholds chosen on val):
    E0  Semantic, fixed windows                (previous study baseline)
    E1  Geometry,  fixed windows
    E2  Linear fusion, fixed windows           (GSCR)
    E4  Geometry-only scoring, geometry proposals
    E5  Semantic + geometry proposals (hybrid)
    E6  E5 + geometry-aware box refinement
    E7  E5 + fusion + refinement (full system)

Outputs
    results/phase5_refinement/endtoend_metrics.csv
    results/phase5_refinement/endtoend_predictions.csv
    results/phase5_refinement/refinement_effect.csv
    reports/Proposal_Refinement_Report.md (appended section)
    reports/Research_Conclusions.md (written later from these numbers)

Usage: python experiments/phase5_endtoend.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import box_iou, load_config, load_gray, save_csv, setup_logging  # noqa: E402
from evaluation.localization_metrics import (  # noqa: E402
    ImagePrediction,
    best_iou_at_k,
    pointing_at_k,
    recall_at_k,
)
from proposals.sliding_windows import rank_topk  # noqa: E402
from refinement.geometry_refinement import refine_box  # noqa: E402

OUT = ROOT / "results" / "phase5_refinement"
GEOM = ROOT / "results" / "phase1_geometry"
PROP = ROOT / "results" / "phase4_proposals"
IOU_THRS = [0.3, 0.5, 0.75]
EXCLUDE_PREFIX = ("img_", "winding_center", "reliab_", "q_g", "geom_ok", "fov_frac", "area")


def geom_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns
            if df[c].dtype != object and not c.startswith(EXCLUDE_PREFIX)
            and c not in ("xmin", "ymin", "xmax", "ymax")]


def text_prototypes(cfg, bank="T1_balanced"):
    base = Path(cfg["project"]["baseline_project"])
    emb = np.load(base / "embeddings/text/text_embeddings.npy")
    idx = pd.read_csv(base / "embeddings/text/text_index.csv")
    groups = json.load(open(base / "data/texts/text_groups_indexed.json", encoding="utf-8"))
    tid = {t: i for i, t in enumerate(idx["text_id"])}
    pos = [tid[t] for t in groups[bank]["positives"]]
    neg = [tid[t] for t in groups[bank]["negatives"]]
    def proto(cols):
        v = emb[cols].mean(axis=0)
        return v / max(np.linalg.norm(v), 1e-12)
    return proto(pos), proto(neg)


def within_image_z(df: pd.DataFrame, col: str) -> np.ndarray:
    g = df.groupby("image_id")[col]
    med = g.transform("median")
    iqr = (g.transform(lambda s: s.quantile(0.75)) - g.transform(lambda s: s.quantile(0.25))).clip(lower=1e-6)
    return ((df[col] - med) / iqr).to_numpy(float)


def evaluate(df: pd.DataFrame, score_col: str, split: str, gt: dict, neg_ids: set,
             split_map: dict, topk: int = 5) -> dict:
    sub = df[df["image_id"].map(split_map) == split]
    preds = {}
    for image_id, g in sub.groupby("image_id"):
        boxes = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        scores = g[score_col].to_numpy(float)
        b, s, _ = rank_topk(boxes, scores, 0.3, topk)
        preds[image_id] = ImagePrediction(image_id, b, s)
    gt_sp = {i: [b] for i, b in gt.items() if i in preds}
    out = {"n_pos_images": len(gt_sp), "n_candidates_mean": round(len(sub) / max(len(preds), 1), 1)}
    if not gt_sp:
        return out
    for k in (1, 3, 5):
        for t in IOU_THRS:
            out[f"recall@{k}_iou{t}"] = round(float(np.mean(list(recall_at_k(preds, gt_sp, k, t).values()))), 4)
        out[f"pointing@{k}"] = round(float(np.mean(list(pointing_at_k(preds, gt_sp, k).values()))), 4)
    bi = best_iou_at_k(preds, gt_sp, 5)
    out["mean_best_iou@5"] = round(float(np.mean(list(bi.values()))), 4)
    out["median_best_iou@5"] = round(float(np.median(list(bi.values()))), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="medium")
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()
    cfg = load_config("baseline.yaml")
    _geo = load_config("geometry.yaml")
    cfg["geometry"] = _geo
    for _k in ("refinement", "proposals", "fusion", "training"):
        cfg[_k] = _geo[_k]
    log = setup_logging("phase5_endtoend", cfg["paths"]["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)

    split = pd.read_csv(Path(cfg["paths"]["out_data"]) / "splits" / "data_split.csv")
    split_map = dict(zip(split["image_id"], split["split"]))
    ann = pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "annotated_images.csv")
    gt = {r["image_id"]: json.loads(r["box_xyxy"]) for _, r in ann.iterrows()}
    neg_all = set(pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")["image_id"])

    # ---------------- fixed windows ----------------
    base_res = Path(cfg["paths"]["base_results"]) / "E3_patch_localization"
    win = pd.read_csv(base_res / f"patch_scores_{args.scale}.csv",
                      usecols=["image_id", "patch_id", "xmin", "ymin", "xmax", "ymax",
                               "pos_max_T0", "D_proto_T1_balanced"])
    wgeo = pd.read_csv(GEOM / f"geometry_features_{args.scale}.csv")
    win = win.merge(wgeo.drop(columns=["image_id", "set", "xmin", "ymin", "xmax", "ymax"], errors="ignore"),
                    left_on="patch_id", right_on="item_id", how="left")
    win["source"] = "fixed_window"
    win["sem_score"] = win["D_proto_T1_balanced"]

    # ---------------- geometry proposals ----------------
    pidx = pd.read_csv(PROP / "proposal_embeddings_index.csv")
    pemb = np.load(PROP / "proposal_embeddings.npy")
    cV, cN = text_prototypes(cfg)
    pidx["sem_score"] = pemb @ cV - pemb @ cN
    pg = pd.concat([pd.read_csv(PROP / f"proposal_geometry_s{i}.csv") for i in range(3)],
                   ignore_index=True)
    prop = pidx.merge(pg, on=["proposal_id", "image_id"], how="left", suffixes=("", "_g"))
    prop["source"] = "geometry_proposal"

    common_cols = [c for c in geom_cols(win) if c in prop.columns
                   and c not in ("sem_score", "geo_score", "score", "winding", "coverage", "snr")]
    log.info("geometry features shared by windows and proposals: %d", len(common_cols))
    win["cand_id"] = win["patch_id"]
    prop["cand_id"] = prop["proposal_id"]

    def stack(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
        cols = ["image_id", "cand_id", "xmin", "ymin", "xmax", "ymax", "sem_score", "geo_score",
                "source"] + common_cols
        out = pd.concat([a[cols], b[cols]], ignore_index=True)
        out["split"] = out["image_id"].map(split_map)
        return out

    # ---------------- geometry scorer trained on train windows ----------------
    wtr = win[win["image_id"].map(split_map) == "train"].copy()
    ious = []
    for image_id, b in zip(wtr["image_id"], wtr[["xmin", "ymin", "xmax", "ymax"]].to_numpy()):
        ious.append(box_iou(b, gt[image_id]) if image_id in gt else 0.0)
    wtr["iou_gt"] = ious
    wtr["y"] = np.where(wtr["iou_gt"] >= 0.5, 1, np.where(wtr["image_id"].isin(neg_all), 0, -1))
    tr = wtr[wtr["y"] >= 0]
    med = tr[common_cols].median()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced"))
    model.fit(tr[common_cols].fillna(med).replace([np.inf, -np.inf], 0.0), tr["y"].to_numpy(int))
    log.info("geometry scorer trained on %d windows (%d pos)", len(tr), int((tr.y == 1).sum()))

    def score_geo(df):
        X = df[common_cols].fillna(med).replace([np.inf, -np.inf], 0.0)
        return model.decision_function(X)

    win["geo_score"] = score_geo(win)
    prop["geo_score"] = score_geo(prop)

    # ---------------- calibration and method scores ----------------
    df = stack(win, prop)
    df["sem_z"] = within_image_z(df, "sem_score")
    df["geo_z"] = within_image_z(df, "geo_score")
    # selected alpha from Phase 4 (fall back to 0.5 if unavailable)
    alpha = 0.5
    sel_path = ROOT / "results/phase3_fusion/fusion_selection_val.csv"
    if sel_path.exists():
        sel = pd.read_csv(sel_path)
        best = sel.sort_values("val_recall@5_iou0.3", ascending=False).iloc[0]
        alpha = float(best["alpha"]) if pd.notna(best.get("alpha")) else 0.5
    log.info("alpha from Phase 4 validation: %.2f", alpha)
    df["S_sem"] = df["sem_z"]
    df["S_geo"] = df["geo_z"]
    df["S_fuse"] = alpha * df["sem_z"] + (1 - alpha) * df["geo_z"]

    systems = {}
    fw = df[df.source == "fixed_window"]
    gp = df[df.source == "geometry_proposal"]
    hy = df.copy()
    systems["E0_Semantic_fixed"] = (fw, "S_sem")
    systems["E1_Geometry_fixed"] = (fw, "S_geo")
    systems["E2_Fusion_fixed"] = (fw, "S_fuse")
    systems["E4_GeometryProposals"] = (gp, "S_geo")
    systems["E4b_GeometryProposals_sem"] = (gp, "S_sem")
    systems["E5_Hybrid_fusion"] = (hy, "S_fuse")
    systems["E5b_Hybrid_semantic"] = (hy, "S_sem")

    rows = []
    for name, (d, col) in systems.items():
        for sp in ("val", "test"):
            m = evaluate(d, col, sp, gt, neg_all, split_map, topk=args.topk)
            rows.append({"system": name, "split": sp, **m})
    met = pd.DataFrame(rows)
    save_csv(OUT / "endtoend_metrics.csv", met.to_dict("records"))
    log.info("end-to-end metrics:\n%s", met[met.split == "test"].to_string(index=False))

    # ---------------- refinement on the best hybrid system ----------------
    best_sys = "E5_Hybrid_fusion"
    d, col = systems[best_sys]
    ref_rows, ref_metrics = [], []
    images = sorted(set(d["image_id"]))
    cache: dict[str, np.ndarray] = {}
    for image_id in images:
        g = d[d["image_id"] == image_id]
        boxes = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        scores = g[col].to_numpy(float)
        top_b, top_s, _ = rank_topk(boxes, scores, 0.3, args.topk)
        if image_id not in cache:
            cache[image_id] = load_gray(dict(zip(ann["image_id"], ann["path"])).get(
                image_id, dict(zip(pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")["image_id"],
                                   pd.read_csv(Path(cfg["paths"]["base_annotations"]) / "negative_images.csv")["path"])).get(image_id)))
        gray = cache[image_id]
        refined = []
        for b in top_b:
            nb, info = refine_box(gray, b, cfg)
            refined.append(nb)
            ref_rows.append({"image_id": image_id, "split": split_map.get(image_id, ""),
                             "xmin_before": round(b[0], 2), "ymin_before": round(b[1], 2),
                             "xmax_before": round(b[2], 2), "ymax_before": round(b[3], 2),
                             "xmin_after": round(nb[0], 2), "ymin_after": round(nb[1], 2),
                             "xmax_after": round(nb[2], 2), "ymax_after": round(nb[3], 2),
                             "refined": info.get("refined", False), "choice": info.get("choice", ""),
                             "iou_self": info.get("iou_self", 1.0)})
            if image_id in gt:
                ref_rows[-1]["iou_gt_before"] = round(box_iou(b, gt[image_id]), 4)
                ref_rows[-1]["iou_gt_after"] = round(box_iou(nb, gt[image_id]), 4)
        # re-rank refined boxes with the same scores (order preserved after NMS-free refinement)
        refined_top = refined
        preds_before = ImagePrediction(image_id, top_b, top_s)
        preds_after = ImagePrediction(image_id, refined_top, top_s)
        for tag, preds in (("before", preds_before), ("after", preds_after)):
            if image_id in gt:
                ref_metrics.append({"image_id": image_id, "stage": tag, "split": split_map.get(image_id, ""),
                                    "best_iou@5": best_iou_at_k({image_id: preds}, {image_id: [gt[image_id]]}, 5)[image_id],
                                    "pointing@1": float(pointing_at_k({image_id: preds}, {image_id: [gt[image_id]]}, 1)[image_id])})
    save_csv(OUT / "refinement_details.csv", ref_rows)
    rm = pd.DataFrame(ref_metrics)
    if not rm.empty:
        test_rm = rm[rm.split == "test"]
        summ = []
        piv = test_rm.pivot_table(index="image_id", columns="stage", values="best_iou@5")
        if "before" in piv and "after" in piv:
            d_ = piv["after"] - piv["before"]
            summ.append({
                "n_images": len(piv),
                "mean_iou_before": round(float(piv["before"].mean()), 4),
                "mean_iou_after": round(float(piv["after"].mean()), 4),
                "median_iou_before": round(float(piv["before"].median()), 4),
                "median_iou_after": round(float(piv["after"].median()), 4),
                "frac_improved": round(float((d_ > 1e-6).mean()), 4),
                "frac_degraded": round(float((d_ < -1e-6).mean()), 4),
                "mean_delta_iou": round(float(d_.mean()), 4),
                "recall@5_iou0.3_before": round(float((piv["before"] >= 0.3).mean()), 4),
                "recall@5_iou0.3_after": round(float((piv["after"] >= 0.3).mean()), 4),
                "recall@5_iou0.5_before": round(float((piv["before"] >= 0.5).mean()), 4),
                "recall@5_iou0.5_after": round(float((piv["after"] >= 0.5).mean()), 4),
                "pointing_before": round(float(test_rm[test_rm.stage == "before"]["pointing@1"].mean()), 4),
                "pointing_after": round(float(test_rm[test_rm.stage == "after"]["pointing@1"].mean()), 4),
            })
        save_csv(OUT / "refinement_effect.csv", summ)
        log.info("refinement effect: %s", summ)
    write_report(cfg, met, rm, log)
    print("PHASE5_OK")


def write_report(cfg, met, rm, log):
    rep = Path(cfg["paths"]["out_reports"])
    path = rep / "Proposal_Refinement_Report.md"
    head = path.read_text(encoding="utf-8") if path.exists() else "# Proposal & Refinement Report\n"
    test = met[met.split == "test"]
    L = ["\n## 4. 端到端定位（各自使用自己的候选框）\n",
         "| 系统 | 每图候选数 | R@1@.3 | R@5@.3 | R@5@.5 | R@5@.75 | Pointing@1 | mean best IoU@5 |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in test.sort_values("system").iterrows():
        L.append(f"| {r['system']} | {r['n_candidates_mean']} | {r.get('recall@1_iou0.3')} | "
                 f"{r.get('recall@5_iou0.3')} | {r.get('recall@5_iou0.5')} | {r.get('recall@5_iou0.75')} | "
                 f"{r.get('pointing@1')} | {r.get('mean_best_iou@5')} |")
    eff = Path(cfg["paths"]["out_results"]) / "phase5_refinement" / "refinement_effect.csv"
    L.append("\n## 5. 边界修正效果（测试集，逐图配对）\n")
    if eff.exists():
        e = pd.read_csv(eff).iloc[0]
        L.append(f"- 修正前后 mean best IoU@5：{e['mean_iou_before']:.3f} → {e['mean_iou_after']:.3f}"
                 f"（Δ={e['mean_delta_iou']:+.3f}，n={int(e['n_images'])} 张）。")
        L.append(f"- 提升样本比例 {e['frac_improved']:.3f}，下降比例 {e['frac_degraded']:.3f}。")
        L.append(f"- Recall@5 (IoU0.5)：{e['recall@5_iou0.5_before']:.3f} → {e['recall@5_iou0.5_after']:.3f}；"
                 f"Recall@5 (IoU0.3)：{e['recall@5_iou0.3_before']:.3f} → {e['recall@5_iou0.3_after']:.3f}。")
        L.append(f"- Pointing@1：{e['pointing_before']:.3f} → {e['pointing_after']:.3f}。")
        if e["mean_delta_iou"] > 0.01:
            verdict = "边界修正带来正向 IoU 增益。"
        elif e["mean_delta_iou"] < -0.01:
            verdict = "边界修正总体带来**负向**影响：几何外接框比人工框更紧或偏移，修正反而降低 IoU。"
        else:
            verdict = "边界修正的总体效果在噪声范围内。"
        L.append(f"- 判定：{verdict}")
    L.append("\n## 6. 与固定 Patch 基线的对比\n")
    base = test[test.system == "E0_Semantic_fixed"]
    hy = test[test.system == "E5_Hybrid_fusion"]
    if not base.empty and not hy.empty:
        b, h = base.iloc[0], hy.iloc[0]
        L.append(f"- 固定候选 + 语义：R@5@0.3={b['recall@5_iou0.3']}, R@5@0.5={b['recall@5_iou0.5']}, "
                 f"mean IoU={b['mean_best_iou@5']}。")
        L.append(f"- 混合候选 + 融合：R@5@0.3={h['recall@5_iou0.3']}, R@5@0.5={h['recall@5_iou0.5']}, "
                 f"mean IoU={h['mean_best_iou@5']}。")
        L.append(f"- ΔR@5@0.5 = {float(h['recall@5_iou0.5'])-float(b['recall@5_iou0.5']):+.3f}，"
                 f"Δmean IoU = {float(h['mean_best_iou@5'])-float(b['mean_best_iou@5']):+.3f}。")
    L.append("\n## 7. 限制\n")
    L.append("- 端到端比较中不同系统的候选集合不同，**不能**与固定候选集的融合结果（Phase 4）直接混谈；"
             "Phase 4 回答“同一候选集上融合是否更好”，本节回答“完整系统是否更好”。")
    L.append("- 几何候选的语义分数使用与窗口相同的原型文本，但候选尺度分布不同（40–250 px），"
             "图内 z 标准化只能部分消除尺度差异。")
    L.append("- 边界修正不使用真实框，其判据是“骨架在框边界被切断的程度”，"
             "因此它优化的是结构完整性，而不是与人工框的 IoU。")
    path.write_text(head + "\n" + "\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()

