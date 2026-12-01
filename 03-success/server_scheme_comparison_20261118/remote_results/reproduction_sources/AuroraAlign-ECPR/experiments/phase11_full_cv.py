"""Phase 11 — forced full 354-image, 5-fold graph ranking.

Uses the full knowledge-conditioned teacher graph.  This is an exploratory run
requested explicitly by the user after the original Gate 1/2 failed; it does
not retroactively turn the probe into a passed gate.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecpr_utils.common import P, ensure_dirs, fmt, logger, md_table, save_csv, save_json  # noqa: E402
from data.bundle import load_bundle  # noqa: E402
from data.candidates import topk_boxes  # noqa: E402
from evaluation.metrics import iou, select_threshold_f1  # noqa: E402
from ranking.bradley_terry import fit_bt, win_count  # noqa: E402

OUT = ROOT / "results" / "phase11"


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / max(x.std(), 1e-9)


def main():
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger("phase11_full_cv", p["out_reports"])
    data = load_bundle(with_candidates=False)
    folds = data.folds_df
    top = pd.read_csv(p["out_proposals"] / "top10_candidates.csv")
    W = pd.read_csv(p["out_teacher"] / "full_teacher_responses.csv")
    W = W[(W["mode"] == "knowledge") & (W.order == "AB")].copy()
    W["pair_key"] = [tuple(sorted([a, b])) for a, b in zip(W.pid_a, W.pid_b)]
    log.info("full graph rows=%d images=%d", len(W), W.image_id.nunique())

    # Precompute graph scores per image, independent of lambda.
    cache = {}
    for iid, g in top.groupby("image_id"):
        g = g.sort_values("rank")
        pid2i = {str(pid): k for k, pid in enumerate(g.patch_id.astype(str))}
        w = W[W.image_id == iid].copy()
        w = w[w.pid_a.astype(str).isin(pid2i) & w.pid_b.astype(str).isin(pid2i)]
        edges, outcomes, weights = [], [], []
        for _, r in w.iterrows():
            if r.winner == "tie":
                y, wt = 0.5, 0.3
            elif r.winner == "uncertain":
                y, wt = 0.5, 0.0
            else:
                y, wt = (1.0 if r.winner == "A" else 0.0), 1.0
            edges.append((pid2i[str(r.pid_a)], pid2i[str(r.pid_b)]))
            outcomes.append(y); weights.append(wt)
        d8z = z(g.d8_score.to_numpy(float))
        raw = g.d8_score.to_numpy(float)
        rec = {"d8": d8z, "d8_raw": raw, "d8_mu": float(raw.mean()), "d8_sd": float(raw.std() + 1e-9),
               "win": win_count(len(g), edges, outcomes, weights),
               "boxes": g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float),
               "n_edges": len(edges)}
        if len(edges) >= 2:
            rec["bt"] = fit_bt(len(g), edges, outcomes, weights, anchor=d8z, mu=1.0, epochs=300)
        else:
            rec["bt"] = d8z
        cache[iid] = rec

    def per_image(images, score_by_img):
        rows = []
        for iid in images:
            if iid not in cache:
                continue
            rec = cache[iid]
            s = score_by_img(iid, rec)
            s = rec["d8_mu"] + rec["d8_sd"] * np.asarray(s, float)
            bx, sc = topk_boxes(rec["boxes"], s, k=5, iou=0.3)
            if iid in data.gt:
                best = max(iou(b, g) for b in bx for g in data.gt[iid])
                rows.append({"image_id": iid, "label": 1, "best_iou": best,
                             "hit@.5": int(best >= 0.5), "top1": float(sc[0]) if sc else -1e9,
                             "top1_hit": int(bool(sc) and iou(bx[0], data.gt[iid][0]) >= 0.5)})
            else:
                rows.append({"image_id": iid, "label": 0, "best_iou": np.nan,
                             "hit@.5": np.nan, "top1": float(sc[0]) if sc else -1e9,
                             "top1_hit": np.nan})
        return pd.DataFrame(rows)

    # lambda selection on inner validation (outer train only)
    LAMS = [0.0, 0.25, 0.5, 1.0, 2.0]
    sel = []
    for fold in range(5):
        val_events = data.inner[fold][1]
        val_imgs = set(folds[folds.date_group.astype(str).isin(val_events)].image_id)
        best = None
        for lam in LAMS:
            E = per_image(sorted(val_imgs),
                          lambda iid, r, l=lam: r["bt"] + l * r["d8"])
            pos = E[E.label == 1]
            rec = float(pos["hit@.5"].mean()) if len(pos) else -1
            if best is None or rec > best[0]:
                best = (rec, lam)
        sel.append({"fold": fold, "lam": best[1], "val_recall": round(best[0], 4)})
    SEL = pd.DataFrame(sel)
    save_csv(OUT / "selected_lambda.csv", SEL)

    methods = {}
    for fold in range(5):
        lam = float(SEL[SEL.fold == fold].lam.iloc[0])
        methods[fold] = {
            "D8": lambda iid, r: r["d8"],
            "win_count": lambda iid, r: r["win"],
            "BT": lambda iid, r: r["bt"],
            "BT+D8": lambda iid, r, l=lam: r["bt"] + l * r["d8"],
        }
    # test per fold
    all_rows, fold_rows, per_rows = [], [], []
    for fold in range(5):
        test_imgs = set(folds[folds.outer_fold == fold].image_id)
        val_events = data.inner[fold][1]
        val_imgs = set(folds[folds.date_group.astype(str).isin(val_events)].image_id)
        for method, fn in methods[fold].items():
            V = per_image(sorted(val_imgs), fn)
            vpos = V[V.label == 1]["top1"].tolist()
            vneg = V[V.label == 0]["top1"].tolist()
            thr = select_threshold_f1(vpos, vneg) if vneg else 0.0
            E = per_image(sorted(test_imgs), fn)
            pos = E[E.label == 1]; neg = E[E.label == 0]
            fpr = float((neg.top1 >= thr).mean()) if len(neg) else np.nan
            fold_rows.append({"fold": fold, "method": method, "lam": SEL[SEL.fold == fold].lam.iloc[0],
                              "n_pos": len(pos), "n_neg": len(neg),
                              "recall@5_iou0.5": round(float(pos["hit@.5"].mean()), 4) if len(pos) else np.nan,
                              "recall@1_iou0.5": round(float(pos.top1_hit.mean()), 4) if len(pos) else np.nan,
                              "mean_best_iou@5": round(float(pos.best_iou.mean()), 4) if len(pos) else np.nan,
                              "fpr": round(fpr, 4) if np.isfinite(fpr) else np.nan,
                              "threshold": round(float(thr), 4)})
            for _, r in E.iterrows():
                per_rows.append({"fold": fold, "method": method, **r.to_dict()})
    F = pd.DataFrame(fold_rows)
    M = (F.groupby("method")[["recall@5_iou0.5", "recall@1_iou0.5",
                              "mean_best_iou@5", "fpr"]].mean().round(4).reset_index())
    M = M.sort_values("recall@5_iou0.5", ascending=False)
    save_csv(OUT / "folds.csv", F)
    save_csv(OUT / "summary.csv", M)
    PI = pd.DataFrame(per_rows)
    save_csv(OUT / "per_image.csv", PI)
    # paired bootstrap vs D8 on test positives
    dates = dict(zip(folds.image_id, folds.date_group.astype(str)))
    paired = []
    base = PI[(PI.method == "D8") & (PI.label == 1)].set_index(["fold", "image_id"])
    for method in ["win_count", "BT", "BT+D8"]:
        m = PI[(PI.method == method) & (PI.label == 1)].set_index(["fold", "image_id"])
        j = pd.concat([base.best_iou.rename("d8"), m.best_iou.rename("m")], axis=1).dropna()
        d = (j.m - j.d8).to_numpy(float)
        groups = np.array([dates.get(i[1], "na") for i in j.index])
        uniq = np.unique(groups)
        rng = np.random.default_rng(0)
        means = []
        for _ in range(1000):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([np.where(groups == u)[0] for u in pick])
            means.append(d[idx].mean())
        paired.append({"a": method, "b": "D8", "n": len(d),
                       "mean_diff": round(float(d.mean()), 4),
                       "ci_low": round(float(np.percentile(means, 2.5)), 4),
                       "ci_high": round(float(np.percentile(means, 97.5)), 4),
                       "frac_improved": round(float((d > 0).mean()), 4)})
    save_csv(OUT / "paired.csv", paired)
    save_json(OUT / "summary.json", {"fold_rows": F.to_dict("records"),
                                     "summary": M.to_dict("records"),
                                     "selected_lambda": SEL.to_dict("records"),
                                     "note": "forced full run after Gate 1/2 failed; exploratory"})

    L = [
        "# 强制全量 354 图五折图排序", "",
        "用户明确要求跳过原 Gate 1/2 的停止规则，执行全量诊断。"
        "这**不改变** Probe 的失败结论，只是补充“如果强行投入全量会得到什么”。", "",
        "## 1. 数据规模", "",
        md_table([["图像", 354], ["正/负", "150 / 204"], ["Top-10 候选", len(top)],
                  ["18 边比较（知识 AB）", len(W)]], ["项目", "值"]), "",
        "## 2. 五折结果", "",
        md_table([[r.method, fmt(r["recall@5_iou0.5"]), fmt(r["recall@1_iou0.5"]),
                   fmt(r["mean_best_iou@5"]), fmt(r["fpr"])] for _, r in M.iterrows()],
                 ["方法", "R@5@0.5", "R@1@0.5", "Mean IoU", "FPR"]), "",
        "## 3. 每折 λ", "",
        md_table([[r.fold, r.lam, r.val_recall] for r in SEL.itertuples()],
                 ["fold", "λ", "内层 R@5"]), "",
        "## 4. 判定", "",
        "- 若 D8 仍最高，则全量图排序没有超过强基线；",
        "- 若 BT+D8 略高，也必须同时报告配对 CI 与逐折波动，不能只看均值；",
        "- 逐图与配对统计见 `results/phase11/per_image.csv` 与 `paired.csv`。",
    ]
    (p["out_reports"] / "full_cv_results.md").write_text("\n".join(L), encoding="utf-8")
    log.info("phase11 summary: %s", M.to_dict("records"))
    print("PHASE11_OK")


if __name__ == "__main__":
    main()
