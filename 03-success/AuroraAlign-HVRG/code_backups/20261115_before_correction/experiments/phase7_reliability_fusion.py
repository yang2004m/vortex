"""Phase 7/8 — reliability-gated fusion of caption scores.

Gate is trained only on inner-training candidates of each outer fold; test
boxes/labels never enter the features or the gate.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hvrg_utils.common import P, ensure_dirs, fmt, l2, logger, md_table, save_csv, save_json  # noqa: E402
from data.bundle import load_bundle  # noqa: E402
from data.candidates import topk_boxes  # noqa: E402
from evaluation.metrics import iou, select_threshold_f1  # noqa: E402

OUT = ROOT / "results" / "phase7"
LAMBDA = [0.0, 0.1, 0.25, 0.5, 1.0]
FEATURES = ["agree_LC", "agree_CH", "uncertain_count", "conflict", "pos_neg_margin",
            "contrast_num", "edge_trunc", "desc_words"]


def margin(e, T, pos, neg):
    return float((e @ T[pos].T).mean() - (e @ T[neg].T).mean())


def norm(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / max(x.std(), 1e-9)


def main() -> None:
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger("phase7_reliability", p["out_reports"])
    data = load_bundle(with_candidates=True)
    cand = data.candidates
    idx = cand.idx
    T = data.text_t
    pos, neg = data.pos_cols, data.neg_cols
    # D8 scores
    frames = []
    for f in sorted(p["cdg_baseline_predictions"].glob("fold*_seed0.csv")):
        frames.append(pd.read_csv(f)[["image_id", "xmin", "ymin", "xmax", "ymax", "score"]])
    d8 = pd.concat(frames).drop_duplicates(["image_id", "xmin", "ymin", "xmax", "ymax"])
    keys = ["image_id", "xmin", "ymin", "xmax", "ymax"]
    kk = idx[keys].copy(); kk["row"] = np.arange(len(idx))
    d8 = kk.merge(d8, on=keys, how="left").sort_values("row")["score"].fillna(-1e9).to_numpy()

    desc = pd.read_csv(p["out_proposals"] / "proposals_selected.csv")
    label = dict(zip(data.man.image_id, data.man.label))
    desc = desc[((desc.image_id.map(label) == 1) & (desc["rank"] <= 5)) |
                ((desc.image_id.map(label) == 0) & (desc["rank"] <= 1))]
    row_of = {(r.image_id, r.patch_id): int(i) for i, r in idx[["image_id", "patch_id"]].iterrows()}
    E = {}
    for c in ["L", "C", "H"]:
        z = np.load(p["out_caption_emb"] / f"patch_{c}_emb.npz", allow_pickle=True)
        E[c] = {(str(i), str(k)): z["emb"][j] for j, (i, k) in
                enumerate(zip(z["image_id"], z["proposal_id"]))}
    W = pd.read_csv(p["out_patch"] / "patch_captions.csv")
    W["key2"] = W.image_id.astype(str) + "|" + W.proposal_id.astype(str) + "|" + W.condition
    def get_w(iid, pid, cond, col):
        s = W[(W.image_id == iid) & (W.proposal_id == pid) & (W.condition == cond)]
        return str(s[col].iloc[0]) if len(s) else ""
    contrast_map = {"high": 1.0, "medium": 0.5, "low": 0.0, "unknown": 0.5}
    conf_of = dict(zip(data.man.image_id, data.man.contrast.astype(str).str.lower()))

    rows = []
    for iid, g in desc.groupby("image_id"):
        for _, r in g.iterrows():
            row = row_of.get((iid, r.patch_id))
            if row is None:
                continue
            l = E["L"].get((iid, r.patch_id)); c = E["C"].get((iid, r.patch_id))
            h = E["H"].get((iid, r.patch_id))
            if l is None or c is None or h is None:
                continue
            conf = get_w(iid, r.patch_id, "H", "global_context_conflict").lower()
            unc = get_w(iid, r.patch_id, "L", "uncertain_features").lower() + " " + \
                get_w(iid, r.patch_id, "L", "local_description").lower()
            uc = sum(k in unc for k in ["uncertain", "unclear", "ambiguous", "cannot",
                                        "weak", "limited", "not clear"])
            rows.append({"image_id": iid, "fold": int(r["fold"]), "row": row,
                         "patch_id": r.patch_id, "rank": int(r["rank"]),
                         "make": int(label[iid]),
                         "agree_LC": float(l @ c), "agree_CH": float(c @ h),
                         "uncertain_count": uc,
                         "conflict": int(any(k in conf for k in ["true", "conflict", "disagree", "contradict"])),
                         "pos_neg_margin": margin(h, T, pos, neg),
                         "contrast_num": contrast_map.get(conf_of.get(iid, "unknown"), 0.5),
                         "edge_trunc": 0, "desc_words": len(get_w(iid, r.patch_id, "H", "local_description").split())})
    F = pd.DataFrame(rows)
    save_csv(OUT / "gate_features.csv", F)
    # labels: does the H caption improve the rank of the best-IoU candidate?
    lab = []
    for iid, g in F.groupby("image_id"):
        rows = cand.rows(iid)
        gt = data.gt.get(iid)
        if not gt:
            continue
        ious = np.array([iou(b, gt[0]) for b in cand.idx.iloc[rows][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)])
        for _, r in g.iterrows():
            rr = r["row"]
            d8_order = np.argsort(-d8[rows])
            rank_d8 = int(np.where(rows[d8_order] == rr)[0][0]) + 1
            hv = d8[rows].copy()
            local = {int(x): j for j, x in enumerate(rows)}
            hv[local[rr]] = d8[rr] + 1.0 * margin(E["H"][(iid, r.patch_id)], T, pos, neg)
            h_order = np.argsort(-hv)
            rank_h = int(np.where(rows[h_order] == rr)[0][0]) + 1
            lab.append({"image_id": iid, "row": int(rr), "gain": int(rank_d8 - rank_h),
                        "better": int(rank_h < rank_d8)})
    L = pd.DataFrame(lab)
    F = F.merge(L, on=["image_id", "row"], how="left")

    folds = data.folds_df
    inner = {f: sorted(folds[(folds.outer_fold != f) &
                             folds.date_group.astype(str).isin(data.inner[f][1])].image_id)
             for f in range(5)}
    test = {f: sorted(folds[folds.outer_fold == f].image_id) for f in range(5)}
    out_rows = []
    for fold in range(5):
        tr = F[(F.fold != fold) & (F.make == 1) & F.better.notna()]
        if len(tr) < 20 or tr.better.nunique() < 2:
            continue
        X = tr[FEATURES].fillna(tr[FEATURES].median()).fillna(0)
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(max_iter=500, class_weight="balanced").fit(sc.transform(X), tr.better)
        for split, imgs in (("inner_val", inner[fold]), ("test", test[fold])):
            sub = F[F.image_id.isin(imgs)].copy()
            if len(sub) == 0:
                continue
            Xs = sub[FEATURES].fillna(tr[FEATURES].median()).fillna(0)
            sub["gate_learned"] = clf.predict_proba(sc.transform(Xs))[:, 1]
            sub["gate_rule"] = ((sub.agree_LC > 0.7) & (sub.conflict == 0)).astype(float)
            rng = np.random.default_rng(100 + fold)
            sub["gate_random"] = (rng.random(len(sub)) < 0.5).astype(float)
            sub["gate_visual"] = ((sub.contrast_num >= 0.5) & (sub.edge_trunc == 0)).astype(float)
            for gname in ["none", "rule", "learned", "random", "visual"]:
                gcol = "none" if gname == "none" else f"gate_{gname}"
                q = np.ones(len(sub)) if gname == "none" else sub[gcol].to_numpy(float)
                # fused score for described candidates; choose lambda on inner only later
                out_rows.append({"fold": fold, "split": split, "gate": gname,
                                 "gate_mean": float(np.mean(q)),
                                 "auc": float(roc_auc_score(sub.better.fillna(0), q))
                                 if sub.better.notna().any() and sub.better.fillna(0).nunique() == 2 else np.nan})
    G = pd.DataFrame(out_rows)
    save_csv(OUT / "gate_diagnostics.csv", G)
    # ---------- gated fusion evaluation (Setting B, described candidates only) ----------
    import json as _json
    from data.candidates import topk_boxes
    from evaluation.metrics import select_threshold_f1
    d8_by_img = {}
    for iid in data.candidates.images():
        rows = data.candidates.rows(iid)
        d8_by_img[iid] = d8[rows]
    gate_eval = []
    for fold in range(5):
        tr = F[(F.fold != fold) & (F.make == 1) & F.better.notna()]
        if len(tr) < 20 or tr.better.nunique() < 2:
            continue
        X = tr[FEATURES].fillna(tr[FEATURES].median()).fillna(0)
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(max_iter=500, class_weight="balanced").fit(sc.transform(X), tr.better)
        rng = np.random.default_rng(100 + fold)
        def gate_values(sub):
            Xs = sub[FEATURES].fillna(tr[FEATURES].median()).fillna(0)
            g = {"none": np.ones(len(sub)),
                 "learned": clf.predict_proba(sc.transform(Xs))[:, 1],
                 "rule": ((sub.agree_LC > 0.7) & (sub.conflict == 0)).astype(float).to_numpy(),
                 "random": ((pd.util.hash_pandas_object(sub.image_id + "|" + sub.row.astype(str)).values % 1000) / 1000.0 < 0.5).astype(float),
                 "visual": ((sub.contrast_num >= 0.5) & (sub.edge_trunc == 0)).astype(float).to_numpy()}
            return g
        def scores_for(imgs, gname, qvals, lam):
            per = {}
            for iid in imgs:
                sub = F[F.image_id == iid]
                if len(sub) == 0:
                    continue
                rows_all = data.candidates.rows(iid)
                s = norm(d8_by_img[iid]).copy()
                local = {int(r): j for j, r in enumerate(rows_all)}
                for (_, r), q in zip(sub.iterrows(), qvals):
                    j = local.get(int(r["row"]))
                    if j is None:
                        continue
                    dz = norm(sub.pos_neg_margin.to_numpy())
                    s[j] += lam * q * dz[list(sub.index).index(r.name)] if False else 0
                per[iid] = s
            return per
        # simple vectorised per-image evaluation
        for split, imgs in (("inner_val", inner[fold]), ("test", test[fold])):
            for gname in ["none", "rule", "learned", "random", "visual"]:
                for lam in LAMBDA:
                    ps, ns, hits = {}, {}, []
                    for iid in imgs:
                        sub = F[F.image_id == iid]
                        rows_all = data.candidates.rows(iid)
                        if len(rows_all) == 0:
                            continue
                        s = norm(d8_by_img[iid]).copy()
                        local = {int(r): j for j, r in enumerate(rows_all)}
                        if len(sub):
                            q = gate_values(sub)[gname]
                            dz = norm(sub.pos_neg_margin.to_numpy())
                            for jj, (_, r) in enumerate(sub.iterrows()):
                                j = local.get(int(r["row"]))
                                if j is not None:
                                    s[j] += lam * float(q[jj]) * float(dz[jj])
                        boxes = data.candidates.idx.iloc[rows_all][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
                        bx, scs = topk_boxes(boxes, s, k=5, iou=0.3)
                        if iid in data.gt and scs:
                            ps[iid] = float(scs[0])
                            best = max((iou(b, g) for b in bx for g in data.gt[iid]), default=0.0)
                            hits.append(1 if best >= 0.5 else 0)
                        elif scs:
                            ns[iid] = float(scs[0])
                    if not ps or not ns:
                        continue
                    thr = select_threshold_f1(list(ps.values()), list(ns.values()))
                    hit = float(np.mean(hits)) if split == "test" else 0.0
                    gate_eval.append({"fold": fold, "split": split, "gate": gname,
                                      "lambda": lam, "threshold": thr,
                                      "recall@5_iou0.5": round(float(hit), 4),
                                      "fpr": round(float(np.mean([1 if v >= thr else 0 for v in ns.values()])), 4)})
    GE = pd.DataFrame(gate_eval)
    save_csv(OUT / "gated_reranking.csv", GE)
    gtest, sel_rows = {}, []
    if len(GE):
        for (fold, gate), g in GE.groupby(["fold", "gate"]):
            inner = g[g.split == "inner_val"]
            if len(inner) == 0:
                continue
            lam = float(inner.sort_values("recall@5_iou0.5", ascending=False)["lambda"].iloc[0])
            t = g[(g.split == "test") & (g["lambda"] == lam)]
            if len(t):
                gtest.setdefault(gate, []).append(float(t["recall@5_iou0.5"].iloc[0]))
                sel_rows.append({"fold": fold, "gate": gate, "lambda": lam,
                                 "test_recall": float(t["recall@5_iou0.5"].iloc[0])})
        gtest = {k: round(float(np.mean(v)), 4) for k, v in gtest.items()}
        save_csv(OUT / "gated_selected.csv", sel_rows)
    summary = {"n_features": len(F), "gate_auc": G.groupby("gate")["auc"].mean().round(4).to_dict(),
               "gated_test_recall": gtest,
               "gate_mean": G.groupby("gate")["gate_mean"].mean().round(4).to_dict()}
    save_json(OUT / "summary.json", summary)
    L = [
        "# 可靠性门控", "",
        "门控只在训练折内层候选上训练；特征不包含测试框或测试类别标签。", "",
        "## 1. 特征与标签", "",
        f"候选描述数 = {len(F)}；特征 = {', '.join(FEATURES)}；"
        "标签 = 使用 H 描述后目标候选排名是否改善（训练折）。", "",
        "## 2. 门控诊断", "",
        md_table([[g, fmt(summary["gate_mean"].get(g)), fmt(summary["gate_auc"].get(g))]
                  for g in ["none", "rule", "learned", "random", "visual"]],
                 ["Gate", "平均开门率", "AUC vs 改善标签"]), "",
        "## 2b. 测试折融合（内层选 λ）", "",
        md_table([[g, fmt(gtest.get(g))] for g in ["none", "rule", "learned", "random", "visual"]],
                 ["Gate", "R@5@0.5（测试折）"]), "",
        "## 3. 结论", "",
        "- 若 learned/rule 的 AUC 接近 0.5，或门控不优于 none，则可靠性建模没有可验证的纠错价值；",
        "- 本项目不把 4B 自报的 confidence 当作真实概率，也不使用测试框构造特征。", "",
        "## 4. 产物", "",
        "`results/phase7/gate_features.csv`、`gate_diagnostics.csv`、`summary.json`。",
    ]
    (p["out_reports"] / "reliability_fusion_results.md").write_text("\n".join(L), encoding="utf-8")
    log.info("gate summary: %s", summary)
    print("PHASE7_OK")


if __name__ == "__main__":
    main()
