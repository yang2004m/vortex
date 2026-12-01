"""Phase 3 — reference reliability: pollution diagnostics and gating.

Pollution is measured on training folds only (manual boxes available).  The
gate is trained on inner-training events of each outer fold and applied to
inner-validation and test; test boxes are never read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cdg_utils.common import (P, ensure_dirs, fmt, l2, load_config, logger,  # noqa: E402
                              md_table, save_csv, save_json)
from data.bundle import load_bundle  # noqa: E402
from evaluation.localize import EvalCache, evaluate_scores  # noqa: E402
from evaluation.metrics import cluster_bootstrap, iou  # noqa: E402
from models.differential_scorer import DifferentialScorer, logodds  # noqa: E402
from reference.local_reference import local_reference  # noqa: E402
from reference.reference_diagnostics import (apply_gate, fit_reliability_gate,  # noqa: E402
                                             reference_features, reference_pollution,
                                             rule_gate)
from text.semantic_contrast import difference_vectors  # noqa: E402
from visualization.style import save  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "results" / "phase3"
FEATURES = ["dispersion", "ref_similarity", "box_area_frac", "n_refs", "contrast"]


def build(c, cfg):
    emb = c["emb"]
    out = local_reference(emb, c["boxes"], cfg)
    idx = c["idx"]
    contrast = idx["contrast"].to_numpy(float) if "contrast" in idx else None
    feats = reference_features(emb, out["refs"], out["counts"], out["dispersion"],
                               c["boxes"], contrast=contrast)
    return out, feats


def subset_cache(c, images):
    keep = np.concatenate([c["rows"][i] for i in images]) if images else np.array([], int)
    emb = c["emb"][keep]
    boxes = c["boxes"][keep]
    rows, k = {}, 0
    for i in images:
        n = len(c["rows"][i]); rows[i] = np.arange(k, k + n); k += n
    idx = c["idx"].iloc[keep].reset_index(drop=True)
    return {"emb": emb, "boxes": boxes, "rows": rows, "gt": {i: c["gt"][i] for i in images},
            "idx": idx, "images": images}


def zrows(s, rows):
    out = np.zeros_like(s)
    for _, r in rows.items():
        if len(r) >= 2:
            out[r] = (s[r] - s[r].mean()) / max(s[r].std(), 1e-9)
    return out


def main() -> None:
    p = ensure_dirs()
    log = logger("phase3_reference", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("differential")
    ev = load_config("evaluation")
    data = load_bundle(with_candidates=True)
    cache = EvalCache(data, ev)
    T = data.text_t
    pos_t, neg_t = T[data.pos_cols], T[data.neg_cols]
    from text.text_pair_builder import build_pairs
    pairs = build_pairs(cfg, data.tman)
    tvec = {t: T[i] for i, t in enumerate(data.tman["text_id"].astype(str))}
    D = difference_vectors(pairs["T2"], tvec, "raw")

    poll_rows, gate_rows, metric_rows = [], [], []
    fold_gate = {}
    for fold in range(5):
        c_tr = subset_cache(cache.get(fold, "inner_train"),
                            list(cache.get(fold, "inner_train")["gt"].keys()))
        c_val = cache.get(fold, "inner_val")
        c_te = cache.get(fold, "test")
        out_tr, f_tr = build(c_tr, cfg)
        out_val, f_val = build(c_val, cfg)
        out_te, f_te = build(c_te, cfg)

        # ---------- pollution on training folds (GT available) ----------
        for split, c, out, f in (("inner_train", c_tr, out_tr, f_tr),
                                 ("inner_val", c_val, out_val, f_val)):
            for iid, gts in c["gt"].items():
                rows = c["rows"][iid]
                if len(rows) == 0:
                    continue
                gt = gts[0]
                pol = reference_pollution([out["idxs"][j] for j in rows], c["boxes"], gt)
                for j, r in enumerate(rows):
                    poll_rows.append({"fold": fold, "split": split, "image_id": iid,
                                      "candidate_row": int(r),
                                      **{k: float(v[j]) for k, v in pol.items()},
                                      **{k: float(v) for k, v in f.iloc[r].items()}})

        # ---------- gate training (inner-train positives only) ----------
        lab_rows = []
        for iid, gts in c_tr["gt"].items():
            rows = c_tr["rows"][iid]
            if len(rows) == 0:
                continue
            pol = reference_pollution([out_tr["idxs"][j] for j in rows], c_tr["boxes"], gts[0])
            for j, r in enumerate(rows):
                lab_rows.append({"row": int(r),
                                 "clean": int(pol["ref_gt_iou_max"][j] < 0.01),
                                 **{k: float(v) for k, v in f_tr.iloc[r].items()}})
        L = pd.DataFrame(lab_rows)
        sc, clf = fit_reliability_gate(L, L["clean"].to_numpy(int), FEATURES)
        fold_gate[fold] = (sc, clf)
        for split, f in (("inner_train", f_tr), ("inner_val", f_val), ("test", f_te)):
            q = apply_gate(f, sc, clf, FEATURES)
            f["gate_learned"] = q
            f["gate_rule"] = rule_gate(f, float(cfg["reference"]["gate"]["rule"]["min_centre_dist_frac"]),
                                       float(cfg["reference"]["gate"]["rule"]["max_dispersion"]))
            rng = np.random.default_rng(100 + fold)
            f["gate_random"] = (rng.random(len(f)) < L["clean"].mean()).astype(float)
        gate_rows.append({"kind": "train", "fold": fold, "n_train_candidates": len(L),
                          "clean_rate": float(L["clean"].mean()),
                          "gate_auc": float(roc_auc_score(L["clean"], apply_gate(L, sc, clf, FEATURES)))
                          if L["clean"].nunique() == 2 else float("nan"),
                          "rule_auc": float(roc_auc_score(L["clean"], rule_gate(L, 0.5, 0.35)))
                          if L["clean"].nunique() == 2 else float("nan")})

        # ---------- gated differential scoring ----------
        base = {}
        for split, c in (("inner_val", c_val), ("test", c_te)):
            sc0 = DifferentialScorer(pos_t, neg_t, diffs=None)
            base[split] = sc0.base_score(c["emb"])
        for split, c, out, f in (("inner_val", c_val, out_val, f_val),
                                 ("test", c_te, out_te, f_te)):
            dv = c["emb"] - out["refs"]
            diff = (dv @ D.T).mean(axis=1)
            z = zrows(diff, c["rows"])
            base_s = base[split]
            for gate_name in ("none", "rule", "learned", "random"):
                if gate_name == "none":
                    q = np.ones(len(c["emb"]))
                elif gate_name == "rule":
                    q = f["gate_rule"].to_numpy(float)
                elif gate_name == "learned":
                    q = f["gate_learned"].to_numpy(float)
                else:
                    q = f["gate_random"].to_numpy(float)
                if split == "inner_val":
                    best = None
                    for lam in cfg["fusion"]["lambda_grid"]:
                        s = base_s + lam * q * z
                        m = evaluate_scores(data, c, fold, split, ev["evaluation"], s)
                        key = m.get("recall@5_iou0.5", 0) + 0.01 * m.get("mean_best_iou@5", 0)
                        if best is None or key > best["key"]:
                            best = {"key": key, "lam": lam, "thr": m["threshold"]}
                    gate_rows.append({"kind": "select", "fold": fold, "split": split, "gate": gate_name,
                                      "lam": best["lam"], "threshold": best["thr"]})
                else:
                    pass
        # test with the selected lambda per gate
        sel = {(r["fold"], r["gate"]): r for r in gate_rows
               if r.get("kind") == "select"}
        for gate_name in ("none", "rule", "learned", "random"):
            q = {"none": np.ones(len(c_te["emb"])),
                 "rule": f_te["gate_rule"].to_numpy(float),
                 "learned": f_te["gate_learned"].to_numpy(float),
                 "random": f_te["gate_random"].to_numpy(float)}[gate_name]
            dv = c_te["emb"] - out_te["refs"]
            diff = (dv @ D.T).mean(axis=1)
            z = zrows(diff, c_te["rows"])
            b = sel.get((fold, gate_name))
            lam = b["lam"] if b else 0.0
            s = base["test"] + lam * q * z
            m = evaluate_scores(data, c_te, fold, "test", ev["evaluation"], s,
                                threshold=b["threshold"] if b else None)
            metric_rows.append({"fold": fold, "gate": gate_name, "lam": lam,
                                **{k: v for k, v in m.items() if not k.startswith("_")}})

    POLL = pd.DataFrame(poll_rows)
    save_csv(OUT / "reference_pollution.csv", POLL)
    G = pd.DataFrame(gate_rows)
    save_csv(OUT / "gate_training.csv", G)
    M = pd.DataFrame(metric_rows)
    save_csv(OUT / "gated_scoring.csv", M)

    agg = (M.groupby("gate")[["recall@5_iou0.5", "mean_best_iou@5", "fpr"]]
           .agg(["mean", "std"]).round(4))
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    save_csv(OUT / "gated_summary.csv", agg.reset_index())

    # pollution summary by contrast/scale
    pol_summary = (POLL.groupby("split")[["ref_gt_iou_max", "ref_gt_overlap_frac",
                                       "dispersion", "ref_similarity"]]
                   .agg(["mean", "median"]).round(4))
    pol_summary.columns = [f"{a}_{b}" for a, b in pol_summary.columns]
    save_csv(OUT / "pollution_summary.csv", pol_summary.reset_index())

    summary = {"pollution": pol_summary.reset_index().to_dict("records"),
               "gate_training": G.to_dict("records"),
               "gated": agg.reset_index().to_dict("records")}
    save_json(OUT / "summary.json", summary)

    # figures
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    axes[0].hist(POLL["ref_gt_iou_max"], bins=30, color="#d62728", alpha=0.8)
    axes[0].set_xlabel("max IoU(reference box, GT)")
    axes[0].set_title("(a) reference pollution (training folds)")
    axes[1].scatter(POLL["dispersion"], POLL["ref_gt_iou_max"], s=3, alpha=0.2)
    axes[1].set_xlabel("reference dispersion"); axes[1].set_ylabel("max ref-GT IoU")
    axes[1].set_title("(b) dispersion vs pollution")
    axes[2].bar(agg.index, agg["recall@5_iou0.5_mean"], color="#1f77b4")
    axes[2].set_ylabel("R@5 @ IoU>=0.5"); axes[2].set_title("(c) gate variants")
    fig.tight_layout()
    save(fig, p["out_figures"] / "F4_reference_reliability.png")

    write_report(summary, POLL, G, M, p)
    log.info("gated means:\n%s", agg)
    print("PHASE3_OK")


def write_report(summary, POLL, G, M, p):
    agg = pd.DataFrame(summary["gated"]).set_index("gate")
    poll = POLL[POLL.split == "inner_train"]
    L = [
        "# 参考可靠性分析（Phase 3）", "",
        "候选相关参考只有在能代表周围背景时才有意义。本阶段先在训练折（有人工框）上测量"
        "**参考污染**，再用不读取测试框的 gate 做消融。", "",
        "## 1. 训练折参考污染", "",
        md_table([
            ["候选数", len(poll)],
            ["参考框与 GT 的最大 IoU（均值）", fmt(poll["ref_gt_iou_max"].mean())],
            ["参考框与 GT 重叠比例 >0.01 的候选比例", fmt((poll["ref_gt_iou_max"] > 0.01).mean())],
            ["参考 dispersion 均值", fmt(poll["dispersion"].mean())],
            ["候选—参考余弦均值", fmt(poll["ref_similarity"].mean())],
        ], ["指标", "值"]), "",
        "注：上表为 5 折训练折合计，同一区域可能在不同折的训练集中重复出现；"
        "污染率是描述性统计，不构成独立样本量。", "",
        "## 2. Gate 训练", "",
        md_table([[r["fold"], r["n_train_candidates"], fmt(r["clean_rate"]),
                   fmt(r["gate_auc"]), fmt(r["rule_auc"])]
                  for r in summary["gate_training"] if r.get("kind") == "train"],
                 ["折", "训练候选", "clean 比例", "learned AUC", "rule AUC"]), "",
        "AUC 衡量 gate 在训练折上区分“参考框是否碰到 GT”的能力；若 AUC≈0.5，"
        "说明图像可见特征无法预测污染，gate 只能作为保守正则。", "",
        "## 3. Gated 双重差分（测试折）", "",
        md_table([[g, fmt(agg.loc[g, "recall@5_iou0.5_mean"]),
                   fmt(agg.loc[g, "mean_best_iou@5_mean"]), fmt(agg.loc[g, "fpr_mean"])]
                  for g in ["none", "rule", "learned", "random"] if g in agg.index],
                 ["Gate", "R@5@0.5", "Mean IoU@5", "FPR"]), "",
        "## 4. 结论", "",
        "- 若 learned/rule gate 不优于 none，说明参考污染不是当前瓶颈，或 gate 特征不足；",
        "- 若 random gate 与 learned 相差无几，任何“收益”都不能归因于可靠性建模；",
        "- 本阶段只使用训练折人工框分析污染，测试时不读取任何框。", "",
        "## 5. 产物", "",
        "- `results/phase3/reference_pollution.csv`、`gate_training.csv`、`gated_scoring.csv`、`gated_summary.csv`；",
        "- `figures/F4_reference_reliability.png`。",
    ]
    (p["out_reports"] / "reference_reliability_analysis.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()

