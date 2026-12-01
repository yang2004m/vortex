"""Unified top-5 box inference for **GeoAurora-VL** (scheme id `GeoAurora-VL`).

The scheme has no checkpoints directory: it is a *geometry + frozen-semantics*
re-ranker whose only learned part is a logistic regression on 98 interpretable
AGSE features (`experiments/phase3_fusion.py::fit_geometry_scorer`, C=0.5,
StandardScaler, class_weight=balanced, strict candidate labels).  Everything
else is either computed from the pixels on the CPU (curvature / skeleton /
winding / topology / reliability, `src/geometry/*`) or read from the frozen
Qwen3-VL-Embedding-2B patch cache.

Per-window score (the configuration selected on the validation split, see
`results/phase3_fusion/fusion_selection_val.csv` → variant `strict`, linear
fusion with alpha=0.25):

    S_sem  = D_proto_T1_balanced = cos(E(window), c_pos) - cos(E(window), c_neg)
    S_geo  = LogisticRegression(98 AGSE features).decision_function
    z      = within-image robust standardisation: (x - median) / IQR
    S      = 0.25 * z(S_sem) + 0.75 * z(S_geo)     # GeoAurora-VL "E2 LinearFusion"
    top-5  = NMS(IoU 0.3) then rank, as in every project here.

What this script does
---------------------
`--do checks`  numeric reproduction of the folder's own artefacts
               (scored_candidates_medium.csv, fusion_predictions.csv,
               fusion_ablation.csv, phase4 coverage.csv, phase5 refinement_details.csv).
`--do oof`     Set A, out-of-fold over the shared 354 images / 234-window style
               candidate table (230 windows actually cached per image): the same
               logistic regression is refitted once per `outer_fold` on the other
               four folds' windows, and scores the held-out fold.
`--do setb`    Set B: geometry features extracted from the 8 new images on the CPU,
               geometry score = mean decision_function of the five fold models,
               then the same within-image z + alpha fusion.
`--do write`   writes preds/GeoAurora-VL_A.csv and preds/GeoAurora-VL_B.csv.

CPU only (no torch forward pass at scoring time; cv2/skimage on pixels).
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

WORK = Path(r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/predict_boxes_all_schemes")
V1 = Path(r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/GeoAurora-VL")
BASE = Path(r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/aurora_qwen_embedding_study")
CACHE = WORK / "cache"
SCHEME = "GeoAurora-VL"

sys.path.insert(0, str(WORK / "code"))
sys.path.insert(0, str(V1 / "src"))

import common_io as cio  # noqa: E402

from common import box_iou, load_config  # noqa: E402
from evaluation.localization_metrics import (  # noqa: E402
    ImagePrediction,
    best_iou_at_k,
    pointing_at_k,
    recall_at_k,
)
from proposals.sliding_windows import rank_topk, sliding_windows  # noqa: E402

ALPHA = 0.25               # semantic weight selected on val (fusion_selection_val.csv)
VARIANT = "strict"         # candidate-label variant selected on val
GEOM = V1 / "results" / "phase1_geometry"
PHASE3 = V1 / "results" / "phase3_fusion"
IOU_THRS = [0.3, 0.5, 0.75]

EXCLUDE_PREFIX = ("img_", "winding_center", "reliab_", "q_g", "geom_ok", "fov_frac", "area")


# --------------------------------------------------------------------------- #
# shared pieces
# --------------------------------------------------------------------------- #
def cfg_v1() -> dict:
    c = load_config("baseline.yaml")
    c["geometry"] = load_config("geometry.yaml")
    return c


def sem_text_prototypes() -> tuple[np.ndarray, np.ndarray]:
    """(c_pos, c_neg) unit centroids of the T1_balanced morphology text bank."""
    emb = np.load(BASE / "embeddings" / "text" / "text_embeddings.npy").astype(np.float64)
    idx = pd.read_csv(BASE / "embeddings" / "text" / "text_index.csv")
    groups = json.loads((BASE / "data" / "texts" / "text_groups_indexed.json").read_text(encoding="utf-8"))
    tid = {t: i for i, t in enumerate(idx["text_id"])}
    e = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    pos = [tid[t] for t in groups["T1_balanced"]["positives"] if t in tid]
    neg = [tid[t] for t in groups["T1_balanced"]["negatives"] if t in tid]
    cp = e[pos].mean(axis=0, keepdims=True)
    cn = e[neg].mean(axis=0, keepdims=True)
    cp /= np.linalg.norm(cp)
    cn /= np.linalg.norm(cn)
    return cp[0].astype(np.float32), cn[0].astype(np.float32)


def sem_scores(emb: np.ndarray) -> np.ndarray:
    """D_proto for the T1_balanced bank (identical to patch_scores_*.csv columns)."""
    cp, cn = sem_text_prototypes()
    e = np.asarray(emb, np.float32)
    e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    return (e @ cp - e @ cn).astype(np.float32)


def geometry_columns(df: pd.DataFrame) -> list[str]:
    """Whitelist copied from experiments/phase3_fusion.geometry_columns (98 AGSE features)."""
    excluded = {"xmin", "ymin", "xmax", "ymax", "item_id", "patch_id", "image_id",
                "patch_size", "fov_frac", "sem_score", "sem_score_z", "semantic_bank",
                "iou_gt", "is_positive", "is_negative_image", "y_strict", "y_weak",
                "geo_score", "geo_score_strict", "geo_score_weak", "split", "cand_id",
                "label", "set", "source"}
    cols = []
    for c in df.columns:
        if c in excluded or df[c].dtype == object:
            continue
        if c.startswith(EXCLUDE_PREFIX):
            continue
        cols.append(c)
    return cols


def cached_geometry() -> pd.DataFrame:
    parts = []
    for s in ("small", "medium", "large"):
        d = pd.read_csv(GEOM / f"geometry_features_{s}.csv")
        d["scale"] = s
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def canonical_feature_columns() -> list[str]:
    """The folder's 98-column feature whitelist, derived once from its own medium frame.

    NOTE (honest finding): `geometry_columns()` only excludes the *unsuffixed* box
    names, so after `merge(..., suffixes=("", "_g"))` the four window coordinates
    `xmin_g/ymin_g/xmax_g/ymax_g` survive into the feature matrix.  The folder's
    "98 AGSE features" therefore contain 94 geometric descriptors + 4 absolute box
    coordinates (i.e. a centre prior is available to the classifier).  We keep the
    recipe exactly as shipped, and report the consequence in the notes.
    """
    geo = pd.read_csv(GEOM / "geometry_features_medium.csv")
    sem = pd.DataFrame({"patch_id": geo["item_id"], "xmin": 0.0, "ymin": 0.0,
                        "xmax": 0.0, "ymax": 0.0, "sem_score": 0.0})
    df = sem.merge(geo.drop(columns=["image_id", "set"], errors="ignore"),
                   left_on="patch_id", right_on="item_id", how="left", suffixes=("", "_g"))
    return geometry_columns(df)


def extra_geometry() -> pd.DataFrame:
    files = sorted(CACHE.glob("geo_A_shard*of*.csv"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def setb_geometry() -> pd.DataFrame:
    files = sorted(CACHE.glob("geo_B_shard*of*.csv"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def robust_z(values: np.ndarray, image_ids: np.ndarray) -> np.ndarray:
    """(x - median) / IQR inside each image (monotone within an image)."""
    s = pd.Series(np.asarray(values, float))
    g = s.groupby(pd.Series(image_ids))
    med = g.transform("median")
    q75 = g.transform(lambda x: x.quantile(0.75))
    q25 = g.transform(lambda x: x.quantile(0.25))
    iqr = (q75 - q25).clip(lower=1e-6)
    return ((s - med) / iqr).to_numpy(float)


def fit_geo(df: pd.DataFrame, cols: list[str], label_col: str, image_mask: np.ndarray):
    tr = df[image_mask & (df[label_col] >= 0)]
    med = tr[cols].median()
    X = tr[cols].fillna(med).replace([np.inf, -np.inf], 0.0)
    y = tr[label_col].to_numpy(int)
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced"))
    model.fit(X, y)
    return model, med


def apply_geo(model, med, df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    X = df[cols].fillna(med).replace([np.inf, -np.inf], 0.0)
    return model.decision_function(X)


def labels_for(idx: pd.DataFrame, gt: dict, has_gt: dict) -> np.ndarray:
    """strict labels: +1 IoU>=0.5, 0 for windows of non-vortex images, -1 otherwise."""
    y = np.full(len(idx), -1, np.int8)
    for image_id, g in idx.groupby("image_id"):
        rows = g["row"].to_numpy()
        if image_id in gt:
            ious = np.array([box_iou(b, gt[image_id]) for b in
                             g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)])
            y[rows] = np.where(ious >= 0.5, 1, -1)
        elif not has_gt.get(image_id, 0):
            y[rows] = 0
    return y


def eval_v1(preds_boxes: dict, gt: dict) -> dict:
    """The folder's own metric functions (evaluation.localization_metrics)."""
    preds = {i: ImagePrediction(i, b, s) for i, (b, s) in preds_boxes.items()}
    gt_sp = {i: [gt[i]] for i in preds if i in gt}
    out = {"n_pos_images": len(gt_sp)}
    for k in (1, 3, 5):
        for t in IOU_THRS:
            out[f"recall@{k}_iou{t}"] = round(float(np.mean(list(recall_at_k(preds, gt_sp, k, t).values()))), 4)
        out[f"pointing@{k}"] = round(float(np.mean(list(pointing_at_k(preds, gt_sp, k).values()))), 4)
    bi = best_iou_at_k(preds, gt_sp, 5)
    out["mean_best_iou@5"] = round(float(np.mean(list(bi.values()))), 4)
    return out


# --------------------------------------------------------------------------- #
# 1. numeric reproduction of the folder's own artefacts
# --------------------------------------------------------------------------- #
def check_fusion() -> dict:
    cfg = cfg_v1()
    sem = pd.read_csv(BASE / "results" / "E3_patch_localization" / "patch_scores_medium.csv",
                      usecols=["image_id", "patch_id", "xmin", "ymin", "xmax", "ymax",
                               "patch_size", "fov_frac", "D_proto_T1_balanced"])
    sem = sem.rename(columns={"D_proto_T1_balanced": "sem_score"})
    geo = pd.read_csv(GEOM / "geometry_features_medium.csv")
    df = sem.merge(geo.drop(columns=["image_id", "set"], errors="ignore"),
                   left_on="patch_id", right_on="item_id", how="left", suffixes=("", "_g"))
    split = pd.read_csv(V1 / "data" / "splits" / "data_split.csv")
    df["split"] = df["image_id"].map(dict(zip(split["image_id"], split["split"])))
    ann = pd.read_csv(BASE / "data" / "annotations" / "annotated_images.csv")
    gt = {r["image_id"]: json.loads(r["box_xyxy"]) for _, r in ann.iterrows()}
    neg_ids = set(pd.read_csv(BASE / "data" / "annotations" / "negative_images.csv")["image_id"])
    ious = np.zeros(len(df))
    is_pos = np.zeros(len(df), bool)
    for i, (img, b) in enumerate(zip(df["image_id"], df[["xmin", "ymin", "xmax", "ymax"]].to_numpy())):
        g = gt.get(img)
        if g is None:
            continue
        v = box_iou(b, g)
        ious[i] = v
        is_pos[i] = v >= 0.5
    df["iou_gt"] = ious
    df["is_positive"] = is_pos
    df["is_negative_image"] = df["image_id"].isin(neg_ids)
    df["y_strict"] = np.where(is_pos, 1, np.where(df["is_negative_image"], 0, -1))
    df["y_weak"] = np.where(is_pos, 1, np.where(df["iou_gt"] < 0.1, 0, -1))

    cols = geometry_columns(df)
    tr = (df["split"] == "train").to_numpy()
    models = {}
    for variant in ("strict", "weak"):
        model, med = fit_geo(df, cols, f"y_{variant}", tr)
        df[f"geo_score_{variant}"] = apply_geo(model, med, df, cols)
        models[variant] = (model, med)
    for c in ("sem_score", "geo_score_strict", "geo_score_weak"):
        df[f"{c}_z"] = robust_z(df[c].to_numpy(float), df["image_id"].to_numpy())
    sem_z = df["sem_score_z"].to_numpy(float)
    for variant in ("strict", "weak"):
        gz = df[f"geo_score_{variant}_z"].to_numpy(float)
        df[f"S_lin_{variant}_a025"] = ALPHA * sem_z + (1 - ALPHA) * gz
    df["S_semantic"] = sem_z
    df["S_geometry"] = df["geo_score_strict_z"]

    ref = pd.read_csv(PHASE3 / "scored_candidates_medium.csv")
    m = df.merge(ref, on="patch_id", suffixes=("", "_ref"))
    out = {"n_windows": int(len(df)), "n_geometry_features": len(cols),
           "n_merged": int(len(m)),
           "feature_names_first5": cols[:5],
           "score_diffs": {}}
    for a, b in (("geo_score_strict", "geo_score_strict"), ("geo_score_weak", "geo_score_weak"),
                 ("S_semantic", "S_semantic"), ("S_geometry", "S_geometry"),
                 ("S_lin_strict_a025", "S_linear_best"), ("sem_score", "sem_score")):
        d = np.abs(m[a].to_numpy(float) - m[b].to_numpy(float))
        out["score_diffs"][f"{a} vs {b}"] = {"max_abs": float(np.nanmax(d)),
                                             "mean_abs": float(np.nanmean(d)),
                                             "n_within_1e-6": int((d < 1e-6).sum()),
                                             "n": int(len(d))}
    # ---- top-5 boxes vs fusion_predictions.csv (E1 / E2 on val+test)
    fp = pd.read_csv(PHASE3 / "fusion_predictions.csv")
    out["predictions"] = {}
    for name, col in (("E0_SemanticOnly", "S_semantic"), ("E1_GeometryOnly", "S_geometry"),
                      ("E2_LinearFusion", "S_lin_strict_a025")):
        rows = []
        for image_id, g in df[df.split.isin(["val", "test"])].groupby("image_id"):
            boxes = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
            scores = g[col].to_numpy(float)
            tb, ts, _ = rank_topk(boxes, scores, 0.3, 5)
            rows += [{"image_id": image_id, "rank": r, "xmin": b[0], "ymin": b[1],
                      "xmax": b[2], "ymax": b[3], "score": s}
                     for r, (b, s) in enumerate(zip(tb, ts), 1)]
        mine = pd.DataFrame(rows)
        r = fp[fp.method == name].reset_index(drop=True)
        mm = mine.merge(r, on=["image_id", "rank"], suffixes=("", "_ref"))
        box_diff = np.abs(mm[["xmin", "ymin", "xmax", "ymax"]].to_numpy()
                          - mm[["xmin_ref", "ymin_ref", "xmax_ref", "ymax_ref"]].to_numpy())
        sc_diff = np.abs(mm["score"].to_numpy() - mm["score_ref"].to_numpy())
        out["predictions"][name] = {
            "rows": int(len(mm)), "ref_rows": int(len(r)),
            "images": int(mine["image_id"].nunique()),
            "max_abs_box_diff_after_rounding": float(box_diff.max()),
            "max_abs_score_diff": float(sc_diff.max()),
            "n_score_diff_lt_1e-3": int((sc_diff < 1e-3).sum())}
    # ---- metrics on the folder's test split vs fusion_ablation.csv
    abl = pd.read_csv(PHASE3 / "fusion_ablation.csv")
    out["metrics_test"] = {}
    for name, col in (("E0_SemanticOnly", "S_semantic"), ("E1_GeometryOnly", "S_geometry"),
                      ("E2_LinearFusion", "S_lin_strict_a025")):
        preds = {}
        for image_id, g in df[df.split == "test"].groupby("image_id"):
            boxes = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
            scores = g[col].to_numpy(float)
            tb, ts, _ = rank_topk(boxes, scores, 0.3, 5)
            preds[image_id] = (tb, ts)
        mine = eval_v1(preds, gt)
        row = abl[(abl.method == name) & (abl.split == "test")].iloc[0]
        out["metrics_test"][name] = {
            "mine": {k: mine[k] for k in ("recall@1_iou0.3", "recall@5_iou0.3",
                                          "recall@5_iou0.5", "pointing@1", "mean_best_iou@5")},
            "folder": {k: float(row[k]) for k in ("recall@1_iou0.3", "recall@5_iou0.3",
                                                  "recall@5_iou0.5", "pointing@1", "mean_best_iou@5")}}
    return out


def check_phase4() -> dict:
    """Reproduce coverage.csv for the three proposal sets (validates the shared table)."""
    cfg = cfg_v1()
    ann = pd.read_csv(BASE / "data" / "annotations" / "annotated_images.csv")
    neg = pd.read_csv(BASE / "data" / "annotations" / "negative_images.csv")
    split = pd.read_csv(V1 / "data" / "splits" / "data_split.csv")
    smap = dict(zip(split["image_id"], split["split"]))
    props = pd.read_csv(V1 / "results" / "phase4_proposals" / "proposals_geometry.csv")
    ref = pd.read_csv(V1 / "results" / "phase4_proposals" / "coverage.csv")
    gt = {r["image_id"]: json.loads(r["box_xyxy"]) for _, r in ann.iterrows()}
    all_imgs = list(ann["image_id"]) + list(neg["image_id"])[:60]
    scales = cfg["proposals"]["scales"]
    rng = np.random.default_rng(cfg["project"]["seed"])
    budgets, thr = (20, 50, 100), IOU_THRS
    draws = 20
    rows = []
    for image_id in all_imgs:
        if image_id not in gt:
            continue
        fixed = []
        for _, sp in scales.items():   # 440x440 reference images
            fixed += sliding_windows(440, 440, int(sp["patch"]), int(sp["stride"]))
        geo = props[props.image_id == image_id][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        for name, boxes in (("A_fixed", fixed), ("B_geometry", [tuple(b) for b in geo]),
                            ("C_hybrid", fixed + [tuple(b) for b in geo])):
            ious = np.array([box_iou(b, gt[image_id]) for b in boxes])
            row = {"image_id": image_id, "proposal_set": name, "n_proposals": len(boxes),
                   "oracle_iou": float(ious.max()) if len(ious) else 0.0}
            for k in budgets:
                # the folder's coverage_metrics() also draws for the plain recall@k
                # (IoU 0.3), so the RNG stream only matches if we consume it too
                if len(boxes) <= k:
                    row[f"recall@{k}"] = float((ious >= 0.3).any())
                else:
                    row[f"recall@{k}"] = float(np.mean(
                        [float((ious[rng.choice(len(boxes), size=k, replace=False)] >= 0.3).any())
                         for _ in range(draws)]))
                for t in thr:
                    if len(boxes) <= k:
                        row[f"recall@{k}_iou{t}"] = float((ious >= t).any())
                    else:
                        row[f"recall@{k}_iou{t}"] = float(np.mean(
                            [float((ious[rng.choice(len(boxes), size=k, replace=False)] >= t).any())
                             for _ in range(draws)]))
            rows.append(row)
    mine = pd.DataFrame(rows)
    m = mine.merge(ref, on=["image_id", "proposal_set"], suffixes=("", "_ref"))
    out = {"n_rows": int(len(mine)), "n_merged": int(len(m)),
           "per_set": {}}
    for name in ("A_fixed", "B_geometry", "C_hybrid"):
        mm = m[m.proposal_set == name]
        d = {}
        for c in ["oracle_iou"] + [f"recall@{k}_iou{t}" for k in budgets for t in thr]:
            d[c] = float(np.abs(mm[c] - mm[f"{c}_ref"]).max())
        out["per_set"][name] = {"n": int(len(mm)), "n_proposals_mean": float(mm["n_proposals"].mean()),
                                "max_abs_diff": d,
                                "worst": max(d.items(), key=lambda kv: kv[1])}
    # how much of the folder's 234-window fixed set does the shared table cover?
    idx, _ = cio.load_candidates()
    shared = {k: set(map(tuple, g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(int)))
              for k, g in idx.groupby("image_id")}
    n_fixed, n_shared, n_missing = set(), [], 0
    for image_id in list(ann["image_id"]):
        fixed = []
        for _, sp in scales.items():
            fixed += sliding_windows(440, 440, int(sp["patch"]), int(sp["stride"]))
        n_fixed.add(len(fixed))
        s = shared.get(image_id, set())
        n_shared.append(len(s))
        n_missing += len(set(fixed) - s)
    out["shared_table"] = {"fixed_windows_per_image": sorted(n_fixed),
                           "shared_windows_per_image_mean": float(np.mean(n_shared)),
                           "windows_in_fixed_but_not_shared": int(n_missing),
                           "images": len(n_shared)}
    return out


def check_refinement() -> dict:
    """Arithmetic reproduction of refinement_details.csv / refinement_effect.csv."""
    d = pd.read_csv(V1 / "results" / "phase5_refinement" / "refinement_details.csv")
    ann = pd.read_csv(BASE / "data" / "annotations" / "annotated_images.csv")
    gt = {r["image_id"]: json.loads(r["box_xyxy"]) for _, r in ann.iterrows()}
    before, after = [], []
    for r in d.itertuples():
        g = gt.get(r.image_id)
        if g is None:
            before.append(np.nan); after.append(np.nan); continue
        before.append(box_iou([r.xmin_before, r.ymin_before, r.xmax_before, r.ymax_before], g))
        after.append(box_iou([r.xmin_after, r.ymin_after, r.xmax_after, r.ymax_after], g))
    d["iou_before_mine"] = before
    d["iou_after_mine"] = after
    test = d[(d.split == "test") & d.iou_gt_before.notna()]
    # the folder aggregates per image over the best of its 5 ranked boxes
    per_img = test.groupby("image_id").agg(before=("iou_before_mine", "max"),
                                           after=("iou_after_mine", "max"))
    eff = pd.read_csv(V1 / "results" / "phase5_refinement" / "refinement_effect.csv").iloc[0]
    mine = {"n_images": int(len(per_img)),
            "mean_iou_before": round(float(per_img["before"].mean()), 4),
            "mean_iou_after": round(float(per_img["after"].mean()), 4),
            "mean_delta_iou": round(float((per_img["after"] - per_img["before"]).mean()), 4),
            "frac_improved": round(float((per_img["after"] > per_img["before"]).mean()), 4),
            "frac_degraded": round(float((per_img["after"] < per_img["before"]).mean()), 4)}
    dmax = float(np.abs(d["iou_gt_before"].fillna(-1) - d["iou_before_mine"].fillna(-1)).max())
    return {"n_rows": int(len(d)),
            "max_abs_iou_before_diff_vs_stored": dmax,
            "mine": mine,
            "folder": {k: (float(eff[k]) if k != "n_images" else int(eff[k])) for k in mine},
            "note": "box-level IoU recomputed from the stored before/after boxes; the "
                    "refinement search itself was NOT re-executed (it needs AGSE features of "
                    "45 shift/scale variants per box, and the deliverable does not use the "
                    "refinement step: C3 is judged neutral-to-negative by the folder)."}


# --------------------------------------------------------------------------- #
# 2. Set A out-of-fold predictions on the shared candidate table
# --------------------------------------------------------------------------- #
def build_shared_frame() -> tuple[pd.DataFrame, np.ndarray]:
    idx, emb = cio.load_candidates()
    geo = pd.concat([cached_geometry(), extra_geometry()], ignore_index=True)
    geo = geo.drop_duplicates("item_id")
    sem = sem_scores(emb)
    idx["sem_score"] = sem
    m = idx.merge(geo, left_on="patch_id", right_on="item_id", how="left", suffixes=("", "_g"))
    assert len(m) == len(idx), (len(m), len(idx))
    return m, emb


def do_oof() -> dict:
    gt = cio.gt_boxes()
    imgs = cio.load_images("A")
    has_gt = dict(zip(imgs["image_id"], imgs["has_gt"]))
    fold_map = cio.folds()
    df, _ = build_shared_frame()
    df["fold"] = df["image_id"].map(fold_map)
    missing = df[df["q_g"].isna()]["image_id"].nunique() if "q_g" in df else None
    cols = canonical_feature_columns()
    missing_cols = [c for c in cols if c not in df.columns]
    assert not missing_cols, missing_cols
    df["y"] = labels_for(df, gt, has_gt)
    df["sem_score_z"] = robust_z(df["sem_score"].to_numpy(float), df["image_id"].to_numpy())
    print(f"  windows={len(df)} images={df['image_id'].nunique()} features={len(cols)} "
          f"pos={int((df.y == 1).sum())} neg={int((df.y == 0).sum())} ignore={int((df.y == -1).sum())}",
          flush=True)

    geo_score = np.zeros(len(df))
    models = []
    for f in range(5):
        train_mask = (df["fold"] != f).to_numpy()
        model, med = fit_geo(df, cols, "y", train_mask)
        geo_score += apply_geo(model, med, df, cols) * (df["fold"] == f).to_numpy()
        models.append((model, med))
        print(f"  fold {f}: trained on {int((train_mask & (df.y >= 0)).sum())} labelled windows "
              f"from {df[train_mask]['image_id'].nunique()} images", flush=True)
    df["geo_score"] = geo_score
    df["geo_score_z"] = robust_z(geo_score, df["image_id"].to_numpy())
    df["S"] = ALPHA * df["sem_score_z"].to_numpy() + (1 - ALPHA) * df["geo_score_z"].to_numpy()

    preds, preds_geo, preds_sem = {}, {}, {}
    for image_id, g in df.groupby("image_id"):
        boxes = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        preds[image_id] = cio.topk_boxes(boxes, g["S"].to_numpy(float))
        preds_geo[image_id] = cio.topk_boxes(boxes, g["geo_score_z"].to_numpy(float))
        preds_sem[image_id] = cio.topk_boxes(boxes, g["sem_score_z"].to_numpy(float))
    gt1 = {k: v for k, v in gt.items()}
    out = {"protocol": f"outer_fold OOF, linear fusion alpha={ALPHA}, variant={VARIANT}",
           "n_images": len(preds), "n_windows": int(len(df)),
           "n_geometry_features": len(cols), "images_without_geometry": int(missing or 0),
           "metrics_setA_oof_E2": cio.localisation_metrics(preds, gt1),
           "metrics_setA_oof_E1_geometry_only": cio.localisation_metrics(preds_geo, gt1),
           "metrics_setA_oof_E0_semantic_only": cio.localisation_metrics(preds_sem, gt1),
           "per_fold": {}}
    for f in range(5):
        sub = {i: p for i, p in preds.items() if fold_map.get(i) == f}
        out["per_fold"][f] = cio.localisation_metrics(sub, gt1)
    return {"out": out, "preds": preds, "folds": fold_map, "models": models,
            "frame": df, "cols": cols}


def do_setb(models, cols) -> dict:
    emb = np.load(WORK / "data" / "setB_emb.npy").astype(np.float32)
    idx = pd.read_csv(WORK / "data" / "setB_windows_index.csv")
    idx["image_id"] = idx["image_id"].astype(str)
    geo = setb_geometry()
    m = idx.merge(geo, left_on="patch_id", right_on="item_id", how="left", suffixes=("", "_g"))
    assert len(m) == len(idx), (len(m), len(idx))
    m["row"] = np.arange(len(m))
    m["sem_score"] = sem_scores(emb)
    missing = int(m["q_g"].isna().sum())
    score = np.zeros(len(m))
    for model, med in models:
        score += apply_geo(model, med, m, cols) / len(models)
    m["geo_score"] = score
    m["geo_score_z"] = robust_z(score, m["image_id"].to_numpy())
    m["sem_score_z"] = robust_z(m["sem_score"].to_numpy(float), m["image_id"].to_numpy())
    m["S"] = ALPHA * m["sem_score_z"].to_numpy() + (1 - ALPHA) * m["geo_score_z"].to_numpy()
    preds = {}
    for image_id, g in m.groupby("image_id"):
        boxes = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        preds[image_id] = cio.topk_boxes(boxes, g["S"].to_numpy(float))
    return {"n_images": len(preds), "n_windows": int(len(m)),
            "n_windows_without_geometry": missing,
            "protocol": f"mean of 5 outer-fold geometry models + semantic, alpha={ALPHA}",
            "preds": preds}


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--do", default="all", choices=["checks", "oof", "setb", "all", "write"])
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    report = {}

    if args.do in ("checks", "all"):
        print("[checks] fusion re-ranking (medium, 49 windows/image)", flush=True)
        report["check_fusion"] = check_fusion()
        print(json.dumps(report["check_fusion"], indent=2, default=float), flush=True)
        print("[checks] proposal coverage (phase 4)", flush=True)
        report["check_phase4"] = check_phase4()
        print(json.dumps(report["check_phase4"], indent=2, default=float), flush=True)
        print("[checks] refinement (phase 5)", flush=True)
        report["check_refinement"] = check_refinement()
        print(json.dumps(report["check_refinement"], indent=2, default=float), flush=True)

    oof = None
    if args.do in ("oof", "all", "write"):
        print("[oof] Set A out-of-fold on the shared candidate table", flush=True)
        oof = do_oof()
        report["oof"] = oof["out"]
        print(json.dumps(report["oof"], indent=2, default=float), flush=True)
        cio.write_predictions(SCHEME, "A", oof["preds"], fold_of=oof["folds"], seed=0,
                              path=WORK / "preds" / f"{SCHEME}_A.csv")
        print("wrote", WORK / "preds" / f"{SCHEME}_A.csv", flush=True)

    if args.do in ("setb", "all", "write"):
        if oof is None:
            df, _ = build_shared_frame()
            df["fold"] = df["image_id"].map(cio.folds())
            cols = canonical_feature_columns()
            has_gt = dict(zip(cio.load_images("A")["image_id"], cio.load_images("A")["has_gt"]))
            df["y"] = labels_for(df, cio.gt_boxes(), has_gt)
            models = [fit_geo(df, cols, "y", (df["fold"] != f).to_numpy()) for f in range(5)]
        else:
            models, cols = oof["models"], oof["cols"]
        print("[setb] Set B", flush=True)
        sb = do_setb(models, cols)
        report["setb"] = {k: v for k, v in sb.items() if k != "preds"}
        print(json.dumps(report["setb"], indent=2, default=float), flush=True)
        cio.write_predictions(SCHEME, "B", sb["preds"], fold_of=None, seed=0,
                              path=WORK / "preds" / f"{SCHEME}_B.csv")
        print("wrote", WORK / "preds" / f"{SCHEME}_B.csv", flush=True)

    if report:
        (CACHE / "v1_run_report.json").write_text(json.dumps(report, indent=2, default=float),
                                                  encoding="utf-8")


if __name__ == "__main__":
    main()

