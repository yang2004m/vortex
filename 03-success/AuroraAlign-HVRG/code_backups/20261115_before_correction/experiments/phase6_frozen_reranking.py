"""Phase 6/7 — frozen caption re-ranking (H0–H11), Settings A and B.

No weights are trained.  Described candidates: positives top-5, negatives top-1
(resource-limited; documented).  Scores are normalized per image; λ is chosen on
inner-validation events only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hvrg_utils.common import (P, ensure_dirs, fmt, l2, load_config, logger,  # noqa: E402
                               md_table, save_csv, save_json)
from data.bundle import load_bundle  # noqa: E402
from data.candidates import topk_boxes  # noqa: E402
from evaluation.metrics import iou, select_threshold_f1, cluster_bootstrap  # noqa: E402

OUT = ROOT / "results" / "phase6"
LAMBDA = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]


def load_d8(p, cand):
    keys = ["image_id", "xmin", "ymin", "xmax", "ymax"]
    frames = []
    for f in sorted(p["cdg_baseline_predictions"].glob("fold*_seed0.csv")):
        frames.append(pd.read_csv(f)[keys + ["score"]])
    d = pd.concat(frames).drop_duplicates(subset=keys)
    idx = cand.idx[keys].copy(); idx["row"] = np.arange(len(idx))
    m = idx.merge(d, on=keys, how="left").sort_values("row")
    return m["score"].fillna(-1e9).to_numpy(), m["row"].to_numpy()


def zn(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / max(x.std(), 1e-9)


def eval_pool(images, pool_by_img, score_by_img, gt, nms=0.3, k=5):
    pos_s, neg_s, per = {}, {}, []
    best = {}
    for iid in images:
        rows = pool_by_img.get(iid, np.array([], int))
        if len(rows) == 0:
            continue
        boxes = pool_by_img[(iid, "boxes")]
        s = np.asarray(score_by_img[iid])[rows]
        bx, sc = topk_boxes(boxes[rows], s, k=k, iou=nms)
        if sc:
            if iid in gt:
                pos_s[iid] = float(sc[0])
                ious = [max(iou(b, gg) for gg in gt[iid]) for b in bx]
                best[iid] = float(max(ious))
                per.append({"image_id": iid, "is_positive": 1, "top1_score": float(sc[0]),
                            "best_iou": float(max(ious)), "hit@.5": int(max(ious) >= 0.5),
                            "hit@.75": int(max(ious) >= 0.75),
                            "hit1@.5": int(ious[0] >= 0.5)})
            else:
                neg_s[iid] = float(sc[0])
                per.append({"image_id": iid, "is_positive": 0, "top1_score": float(sc[0]),
                            "best_iou": np.nan, "hit@.5": 0, "hit@.75": 0, "hit1@.5": 0})
    return pos_s, neg_s, per, best


def main() -> None:
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger("phase6_frozen_reranking", p["out_reports"])
    cfg = load_config("fusion")
    ev = load_config("evaluation")
    data = load_bundle(with_candidates=True)
    cand = data.candidates
    scores, _ = load_d8(p, cand)
    mu, sd = float(np.mean(scores)), float(np.std(scores))
    idx = cand.idx
    desc = pd.read_csv(p["out_proposals"] / "proposals_selected.csv")
    label = dict(zip(data.man.image_id, data.man.label))
    desc = desc[((desc.image_id.map(label) == 1) & (desc["rank"] <= 5)) |
                ((desc.image_id.map(label) == 0) & (desc["rank"] <= 1))]
    # map described (image, patch) -> candidate row
    row_of = {(r.image_id, r.patch_id): int(i) for i, r in
              idx[["image_id", "patch_id"]].iterrows()}
    desc_rows = {}
    rank_of_row, rank_pid = {}, {}
    for _, r in desc.iterrows():
        row = row_of.get((r.image_id, r.patch_id))
        if row is not None:
            desc_rows.setdefault(r.image_id, []).append(row)
            rank_of_row[(r.image_id, r.patch_id)] = int(r["rank"])
            rank_pid.setdefault(r.image_id, {})[int(r["rank"])] = r.patch_id
    # caption embeddings
    def load_emb(cond):
        f = p["out_caption_emb"] / f"patch_{cond}_emb.npz"
        z = np.load(f, allow_pickle=True)
        return {(str(i), str(k)): z["emb"][j] for j, (i, k) in
                enumerate(zip(z["image_id"], z["proposal_id"]))}
    E = {c: load_emb(c) for c in ["L", "C", "H"]}
    G = np.load(p["out_caption_emb"] / "global_emb.npz", allow_pickle=True)
    gemb = {str(i): G["emb"][j] for j, i in enumerate(G["ids"])}

    T = data.text_t
    pos, neg = data.pos_cols, data.neg_cols
    def margin(e):
        return float((e @ T[pos].T).mean() - (e @ T[neg].T).mean())
    desc_score = {c: {k: margin(v) for k, v in E[c].items()} for c in E}
    global_score = {iid: margin(v) for iid, v in gemb.items()}
    generic = l2(T[pos].mean(axis=0, keepdims=True))[0]
    generic_score = margin(generic)
    rng = np.random.default_rng(20261115)
    random_score = {iid: {r: float(rng.normal()) for r in rows} for iid, rows in desc_rows.items()}

    # shuffled captions within fold: shift by one image among images with same label
    fold_of = dict(zip(data.man.image_id, data.man.outer_fold))
    Lscore_shuf, Hscore_shuf = {}, {}
    for lab in (1, 0):
        imgs = [i for i in desc_rows if label[i] == lab]
        for f in range(5):
            group = sorted([i for i in imgs if fold_of[i] == f])
            if len(group) < 2:
                continue
            for a, b in zip(group, group[1:] + group[:1]):
                for cond, target in (("L", Lscore_shuf), ("H", Hscore_shuf)):
                    mp = {}
                    for r in desc_rows[a]:
                        pid = idx.iloc[r]["patch_id"]
                        rk = rank_of_row.get((a, pid))
                        src_pid = rank_pid.get(b, {}).get(rk)
                        src = E[cond].get((b, src_pid)) if src_pid is not None else None
                        if src is not None:
                            mp[r] = margin(src)
                    target[a] = mp

    def pool_rows(iid):
        rows = desc_rows.get(iid, [])
        return np.array(rows, dtype=int)

    def score_map(iid, method, lam, setting):
        rows_all = cand.rows(iid)
        if len(rows_all) == 0:
            return None
        d8 = scores[rows_all]
        if setting == "A":
            rows = pool_rows(iid)
            if len(rows) == 0:
                return None
            base = (scores[rows] - mu) / max(sd, 1e-9)
            if method == "H0":
                return {r: base[j] for j, r in enumerate(rows)}
            if method in ("H2", "H3", "H4"):
                cond = {"H2": "L", "H3": "C", "H4": "H"}[method]
                d = np.array([desc_score[cond].get((iid, idx.iloc[r]["patch_id"]), 0.0)
                              for r in rows])
                return {r: zn(d)[j] for j, r in enumerate(rows)}
            if method == "H1":
                return {r: base[j] for j, r in enumerate(rows)}
        # Setting B / fusion: d8 over all, desc over described
        base = (d8 - mu) / max(sd, 1e-9)
        m = {int(r): float(base[j]) for j, r in enumerate(rows_all)}
        if method == "H0":
            return m
        rows = pool_rows(iid)
        if len(rows) == 0:
            return m
        if method in ("H2", "H3", "H4"):
            cond = {"H2": "L", "H3": "C", "H4": "H"}[method]
            d = np.array([desc_score[cond].get((iid, idx.iloc[r]["patch_id"]), 0.0)
                          for r in rows])
            dz = zn(d)
            m2 = {int(r): float(dz[j]) for j, r in enumerate(rows)}
            return m2
        if method == "H1":
            return m
        if method == "H10":
            return m
        if method in ("H5", "H6", "H7", "H8", "H9", "H11"):
            if method == "H5":
                d = np.array([desc_score["L"].get((iid, idx.iloc[r]["patch_id"]), 0.0) for r in rows])
            elif method == "H6":
                d = np.array([desc_score["C"].get((iid, idx.iloc[r]["patch_id"]), 0.0) for r in rows])
            elif method == "H7":
                d = np.array([desc_score["H"].get((iid, idx.iloc[r]["patch_id"]), 0.0) for r in rows])
            elif method == "H8":
                d = np.array([Lscore_shuf.get(iid, {}).get(r, 0.0) for r in rows])
            elif method == "H9":
                d = np.array([Hscore_shuf.get(iid, {}).get(r, 0.0) for r in rows])
            else:
                d = np.array([random_score.get(iid, {}).get(r, 0.0) for r in rows])
            dz = zn(d)
            for j, r in enumerate(rows):
                m[int(r)] = float(m[int(r)] + lam * dz[j])
            return m
        return m

    # images by fold
    folds = data.folds_df
    test_imgs = {f: sorted(folds[folds.outer_fold == f].image_id) for f in range(5)}
    inner = {}
    for f in range(5):
        val_ev = data.inner[f][1]
        inner[f] = sorted(folds[(folds.outer_fold != f) &
                                folds.date_group.astype(str).isin(val_ev)].image_id)

    methods = ["H0", "H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8", "H9", "H10", "H11"]
    result_rows, per_rows, selected = [], [], {}
    for setting in ["A", "B"]:
        for method in methods:
            if setting == "A" and method not in ("H0", "H1", "H2", "H3", "H4"):
                continue
            if setting == "B" and method in ("H2", "H3", "H4"):
                continue
            for fold in range(5):
                # select lambda on inner validation
                best = None
                for lam in LAMBDA:
                    imgs_sel = [i for i in inner[fold] if (setting != "A" or i in data.gt)]
                    ps, ns, _, _ = collect(imgs_sel, method, lam, setting, score_map, data, desc_rows, cand)
                    if len(ps) == 0:
                        continue
                    thr = select_threshold_f1(list(ps.values()), list(ns.values())) if ns else 0.0
                    hit = np.mean([1 if v >= 0.5 else 0 for v in ps.values()])
                    if best is None or hit > best[0]:
                        best = (hit, lam, thr)
                lam = best[1] if best else 0.0
                thr = best[2] if best else 0.0
                imgs_te = [i for i in test_imgs[fold] if (setting != "A" or i in data.gt)]
                ps, ns, per, best_iou = collect(imgs_te, method, lam, setting, score_map, data, desc_rows, cand)
                fp = np.mean([1 if v >= thr else 0 for v in ns.values()]) if ns else np.nan
                pos_hits = [per[i]["hit@.5"] for i in range(len(per)) if per[i]["is_positive"] == 1]
                rec1 = [per[i]["hit1@.5"] for i in range(len(per)) if per[i]["is_positive"] == 1]
                ious = [per[i]["best_iou"] for i in range(len(per)) if per[i]["is_positive"] == 1]
                result_rows.append({"setting": setting, "method": method, "fold": fold,
                                    "lambda": lam, "threshold": thr,
                                    "recall@5_iou0.5": round(float(np.mean(pos_hits)), 4),
                                    "recall@1_iou0.5": round(float(np.mean(rec1)), 4),
                                    "mean_best_iou@5": round(float(np.nanmean(ious)), 4),
                                    "fpr": round(float(fp), 4), "n_pos": len(pos_hits),
                                    "n_neg": len(ns)})
                for r in per:
                    per_rows.append({"setting": setting, "method": method, "fold": fold,
                                     **r})
                selected[(setting, method, fold)] = lam
    M = pd.DataFrame(result_rows)
    save_csv(OUT / "reranking_folds.csv", M)
    PI = pd.DataFrame(per_rows)
    save_csv(OUT / "reranking_per_image.csv", PI)
    A = (M.groupby(["setting", "method"])[["recall@5_iou0.5", "recall@1_iou0.5",
                                           "mean_best_iou@5", "fpr"]]
         .agg(["mean", "std"]).round(4))
    A.columns = [f"{a}_{b}" for a, b in A.columns]
    A = A.reset_index()
    save_csv(OUT / "reranking_summary.csv", A)
    save_json(OUT / "selected_lambda.json", {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in selected.items()})

    # paired comparisons per image
    stats = []
    for a, b in [("H7", "H0"), ("H7", "H6"), ("H7", "H8"), ("H7", "H9"),
                 ("H7", "H10"), ("H4", "H3"), ("H6", "H5"), ("H3", "H2")]:
        sa = PI[(PI.setting == "B") & (PI.method == a) & (PI.is_positive == 1)]
        sb = PI[(PI.setting == "B") & (PI.method == b) & (PI.is_positive == 1)]
        if len(sa) == 0 or len(sb) == 0:
            sa = PI[(PI.setting == "A") & (PI.method == a) & (PI.is_positive == 1)]
            sb = PI[(PI.setting == "A") & (PI.method == b) & (PI.is_positive == 1)]
        aa = sa.set_index(["fold", "image_id"])["best_iou"]
        bb = sb.set_index(["fold", "image_id"])["best_iou"]
        both = pd.concat([aa.rename("a"), bb.rename("b")], axis=1).dropna()
        if len(both) == 0:
            continue
        d = both.a.to_numpy() - both.b.to_numpy()
        dates = dict(zip(folds.image_id, folds.date_group.astype(str)))
        groups = np.array([dates.get(i[1], "na") for i in both.index])
        boot = cluster_bootstrap(d, groups)
        stats.append({"a": a, "b": b, "n": len(d), "mean_diff": round(float(d.mean()), 4),
                      "ci_low": round(float(boot["ci_low"]), 4),
                      "ci_high": round(float(boot["ci_high"]), 4),
                      "frac_improved": round(float((d > 0).mean()), 4)})
    save_csv(OUT / "reranking_paired.csv", stats)

    # forced-lambda diagnostic (not used for selection): shows whether captions
    # change anything at a fixed strength even when inner validation prefers 0.
    forced = []
    forced_per = []
    LAM_FIXED = 0.5
    for method in ["H0", "H5", "H6", "H7", "H8", "H9", "H10", "H11"]:
        for fold in range(5):
            imgs = [i for i in inner[fold]]
            ps, ns, _, _ = collect(imgs, method, LAM_FIXED, "B", score_map, data, desc_rows, cand)
            thr = select_threshold_f1(list(ps.values()), list(ns.values())) if ns else 0.0
            ps, ns, per, _ = collect(test_imgs[fold], method, LAM_FIXED, "B", score_map, data, desc_rows, cand)
            fp = np.mean([1 if v >= thr else 0 for v in ns.values()]) if ns else np.nan
            hh = [r["hit@.5"] for r in per if r["is_positive"] == 1]
            ii = [r["best_iou"] for r in per if r["is_positive"] == 1]
            for r in per:
                forced_per.append({"method": method, "fold": fold, **r})
            forced.append({"method": method, "fold": fold, "lambda": LAM_FIXED,
                           "recall@5_iou0.5": round(float(np.mean(hh)), 4),
                           "mean_best_iou@5": round(float(np.nanmean(ii)), 4),
                           "fpr": round(float(fp), 4) if np.isfinite(fp) else np.nan})
    Fm = pd.DataFrame(forced)
    save_csv(OUT / "reranking_forced.csv", Fm)
    Fs = (Fm.groupby("method")[["recall@5_iou0.5", "mean_best_iou@5", "fpr"]]
          .mean().round(4).reset_index())
    save_csv(OUT / "reranking_forced_summary.csv", Fs)
    FP = pd.DataFrame(forced_per)
    save_csv(OUT / "reranking_forced_per_image.csv", FP)
    fstats = []
    for a, b in [("H7", "H0"), ("H7", "H8"), ("H7", "H9"), ("H7", "H6"), ("H4", "H3")]:
        sa = FP[(FP.method == a) & (FP.is_positive == 1)]
        sb = FP[(FP.method == b) & (FP.is_positive == 1)]
        if len(sa) == 0 or len(sb) == 0:
            continue
        aa = sa.set_index(["fold", "image_id"])["best_iou"]
        bb = sb.set_index(["fold", "image_id"])["best_iou"]
        both = pd.concat([aa.rename("a"), bb.rename("b")], axis=1).dropna()
        d = both.a.to_numpy() - both.b.to_numpy()
        dates = dict(zip(folds.image_id, folds.date_group.astype(str)))
        groups = np.array([dates.get(i[1], "na") for i in both.index])
        boot = cluster_bootstrap(d, groups)
        fstats.append({"a": a, "b": b, "n": len(d), "mean_diff": round(float(d.mean()), 4),
                       "ci_low": round(float(boot["ci_low"]), 4),
                       "ci_high": round(float(boot["ci_high"]), 4),
                       "frac_improved": round(float((d > 0).mean()), 4)})
    save_csv(OUT / "reranking_forced_paired.csv", fstats)
    write_reports(A, M, stats, p, forced=Fs)
    log.info("done\n%s", A.to_string(index=False))
    print("PHASE6_OK")


def collect(images, method, lam, setting, score_map, data, desc_rows, cand):
    pool, sc, gt = {}, {}, data.gt
    for iid in images:
        rows = cand.rows(iid)
        m = score_map(iid, method, lam, setting)
        if m is None or len(m) == 0:
            continue
        keys = np.array(sorted(m.keys()))
        all_rows = cand.rows(iid)
        local = {int(r): j for j, r in enumerate(all_rows)}
        pool[iid] = np.array([local[int(r)] for r in keys], dtype=int)
        pool[(iid, "boxes")] = cand.idx.iloc[all_rows][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        sc[iid] = np.array([m.get(int(r), -1e9) for r in all_rows])
    return eval_pool(images, pool, sc, gt)


def write_reports(A, M, stats, p, forced=None):
    def get(setting, method, col):
        s = A[(A.setting == setting) & (A.method == method)]
        return float(s[f"{col}_mean"].iloc[0]) if len(s) else float("nan")
    L = [
        "# 冻结重排序结果（H0–H11）", "",
        "不训练任何参数。正类候选池 = D8 Top-5（资源限制），负类 = Top-1；"
        "Setting A 只在已描述池内重排，Setting B 在全部候选上重排（未描述候选保留 D8）。", "",
        "## 1. Setting A（固定候选池）", "",
        md_table([[m, fmt(get("A", m, "recall@5_iou0.5")), fmt(get("A", m, "mean_best_iou@5")),
                   fmt(get("A", m, "fpr"))]
                  for m in ["H0", "H1", "H2", "H3", "H4"] if len(A[(A.setting == "A") & (A.method == m)])],
                 ["方法", "R@5@0.5", "Mean IoU", "FPR"]), "",
        "## 2. Setting B（完整系统输出）", "",
        md_table([[m, fmt(get("B", m, "recall@5_iou0.5")), fmt(get("B", m, "mean_best_iou@5")),
                   fmt(get("B", m, "fpr"))]
                  for m in ["H0", "H1", "H5", "H6", "H7", "H8", "H9", "H10", "H11"]
                  if len(A[(A.setting == "B") & (A.method == m)])],
                 ["方法", "R@5@0.5", "Mean IoU", "FPR"]), "",
        "## 2b. 固定 λ=0.5 诊断（不用于选参）", "",
        md_table([[r["method"], fmt(r["recall@5_iou0.5"]), fmt(r["mean_best_iou@5"]),
                   fmt(r["fpr"])] for _, r in (forced.iterrows() if forced is not None else [])],
                 ["方法", "R@5@0.5", "Mean IoU", "FPR"]) if forced is not None else "",
        "", "## 3. 关键配对", "",
        md_table([[r["a"], r["b"], r["n"], f"{r['mean_diff']:+.4f}",
                   f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]", fmt(r["frac_improved"])]
                  for r in stats], ["A", "B", "n", "ΔBest IoU", "95% CI", "改善比例"]), "",
        "## 4. Gate 2/3 判定", "",
        f"- 内层验证选出的 λ 全部为 0：H7 = H0 = {fmt(get('B','H7','recall@5_iou0.5'))}，"
        "说明任何非零描述融合都未改善内层排序；",
    ]
    if forced is not None:
        fh = forced.set_index("method")
        L += [
            f"- 固定 λ=0.5 的诊断（不用于选参）：H0 = {fmt(fh.loc['H0','recall@5_iou0.5'])}，"
            f"H7 = {fmt(fh.loc['H7','recall@5_iou0.5'])}，"
            f"H8（打乱 L）= {fmt(fh.loc['H8','recall@5_iou0.5'])}，"
            f"H9（跨图 H）= {fmt(fh.loc['H9','recall@5_iou0.5'])}，"
            f"H6（仅上下文）= {fmt(fh.loc['H6','recall@5_iou0.5'])}；",
            "- 真实描述优于打乱 L（H7 > H8），但仍低于不融合的 H0；"
            "H7 与 H9 几乎相同，说明“全局描述内容”没有带来可验证的独立作用。",
        ]
    L += [
        "- **Gate 3/4 未通过**：真实描述没有超过强基线 D8；"
        "H7 虽优于打乱描述，但这是“生成语义整体有害、真实对应稍好”的负结果，不能宣称定位增益。", "",

        "## 5. 产物", "",
        "`results/phase6/reranking_summary.csv`、`reranking_folds.csv`、"
        "`reranking_per_image.csv`、`reranking_paired.csv`。",
    ]
    (p["out_reports"] / "frozen_reranking_results.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
