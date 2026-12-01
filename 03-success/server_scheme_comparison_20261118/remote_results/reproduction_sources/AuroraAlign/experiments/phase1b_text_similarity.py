"""Phase 1b — text–text similarity structure of every text condition.

This is the counterpart of the image–text analysis in Phase 1: it measures whether
the 12+12 texts of a bank are actually *distinct directions* in the frozen
embedding space, or whether the bank collapses to a single class direction.

Measured for every bank (T0, T1, T2, T3, T3b, random:0-2):
    pos–pos / neg–neg / pos–neg mean cosine      (within-class vs between-class)
    centroid cosine, separation margin
    effective rank and participation ratio of the 24 x 2048 matrix
    first-PC explained variance
    text-only leave-one-out classification accuracy
    most redundant pair, least redundant pair
Cross-bank:
    centroid cosine between T0 and every other bank
    nearest-neighbour cosine (T0 text -> best match in the other bank)
Per-text:
    discriminability = mean cos(text, GT crops) - mean cos(text, negative crops)
    rank of every text, and how the bank score (logsumexp) is dominated

Outputs
    results/phase1b/text_similarity_banks.csv
    results/phase1b/text_similarity_crossbank.csv
    results/phase1b/text_per_text.csv
    results/phase1b/text_similarity_summary.json
    figures/Paper_Figures/Fig11_Text_Similarity.{png,pdf}
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from core import all_cfg, l2, logger, paths, save_csv, save_json  # noqa: E402

OUT = ROOT / "results" / "phase1b"
FIG = ROOT / "figures" / "Paper_Figures"
BANKS = ["T0", "T1", "T2", "T3", "T3b"]


def load_texts(cfg) -> dict:
    d = paths(cfg)["out_cache"] / "texts"
    out = {}
    for b in BANKS:
        out[b] = {"pos": l2(np.load(d / f"{b}_pos.npy")), "neg": l2(np.load(d / f"{b}_neg.npy"))}
    for s in (0, 1, 2):
        rng = np.random.default_rng(s)
        pos = rng.normal(size=(12, 2048)).astype(np.float32)
        neg = rng.normal(size=(12, 2048)).astype(np.float32)
        out[f"random:{s}"] = {"pos": l2(pos), "neg": l2(neg)}
    # T5 initialises from T0
    out["learnable(init=T0)"] = out["T0"]
    return out


def eff_rank(mat: np.ndarray) -> float:
    m = mat - mat.mean(axis=0, keepdims=True)
    s = np.linalg.svd(m, compute_uv=False)
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def participation_ratio(mat: np.ndarray) -> float:
    m = mat - mat.mean(axis=0, keepdims=True)
    ev = np.linalg.eigvalsh(m @ m.T)
    ev = np.clip(ev, 1e-12, None)
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def first_pc_var(mat: np.ndarray) -> float:
    m = mat - mat.mean(axis=0, keepdims=True)
    s = np.linalg.svd(m, compute_uv=False) ** 2
    return float(s[0] / s.sum())


def text_only_accuracy(pos: np.ndarray, neg: np.ndarray) -> float:
    """Leave-one-out accuracy of a linear classifier on the text embeddings alone."""
    from sklearn.linear_model import LogisticRegression

    X = np.vstack([pos, neg])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    correct = 0
    for i in range(len(X)):
        tr = np.arange(len(X)) != i
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(X[tr], y[tr])
        correct += int(clf.predict(X[i:i + 1])[0] == y[i])
    return correct / len(X)


def pairwise(mat_a: np.ndarray, mat_b: np.ndarray, exclude_self: bool = False) -> np.ndarray:
    s = mat_a @ mat_b.T
    if exclude_self:
        n = min(len(mat_a), len(mat_b))
        s[np.arange(n), np.arange(n)] = np.nan
    return s


def main() -> None:
    cfg = all_cfg()
    log = logger("phase1b_text_similarity", paths(cfg)["reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    banks = load_texts(cfg)

    rows = []
    for name, b in banks.items():
        pos, neg = b["pos"], b["neg"]
        pp = pairwise(pos, pos, True); nn = pairwise(neg, neg, True); pn = pairwise(pos, neg)
        cp = pos.mean(axis=0); cn = neg.mean(axis=0)
        cp /= np.linalg.norm(cp); cn /= np.linalg.norm(cn)
        centroid_cos = float(cp @ cn)
        allv = np.vstack([pos, neg])
        pair_vals = pp[np.isfinite(pp)]
        rows.append({
            "bank": name,
            "n_pos": len(pos), "n_neg": len(neg),
            "pos_pos_cos": round(float(np.nanmean(pp)), 4),
            "neg_neg_cos": round(float(np.nanmean(nn)), 4),
            "pos_neg_cos": round(float(pn.mean()), 4),
            "within_minus_between": round(float((np.nanmean(pp) + np.nanmean(nn)) / 2 - pn.mean()), 4),
            "centroid_cos_pos_neg": round(centroid_cos, 4),
            "most_redundant_pair_cos": round(float(np.nanmax(pair_vals)), 4),
            "least_redundant_pair_cos": round(float(np.nanmin(pair_vals)), 4),
            "effective_rank": round(eff_rank(allv), 2),
            "participation_ratio": round(participation_ratio(allv), 2),
            "first_pc_var": round(first_pc_var(allv), 4),
            "text_only_loo_acc": round(text_only_accuracy(pos, neg), 4),
        })
    df = pd.DataFrame(rows)
    save_csv(OUT / "text_similarity_banks.csv", df.to_dict("records"))

    # ---- cross-bank structure ----
    cross = []
    for a in BANKS:
        for b in [x for x in BANKS if x != a]:
            ca = banks[a]["pos"].mean(axis=0); ca /= np.linalg.norm(ca)
            cb = banks[b]["pos"].mean(axis=0); cb /= np.linalg.norm(cb)
            nn_cos = pairwise(banks[a]["pos"], banks[b]["pos"]).max(axis=1)
            cross.append({"bank_a": a, "bank_b": b,
                          "centroid_cos_pos": round(float(ca @ cb), 4),
                          "mean_nearest_neighbour_cos": round(float(nn_cos.mean()), 4)})
    for s in (0, 1, 2):
        cb = banks[f"random:{s}"]["pos"].mean(axis=0); cb /= np.linalg.norm(cb)
        ca = banks["T0"]["pos"].mean(axis=0); ca /= np.linalg.norm(ca)
        cross.append({"bank_a": "T0", "bank_b": f"random:{s}",
                      "centroid_cos_pos": round(float(ca @ cb), 4),
                      "mean_nearest_neighbour_cos": round(
                          float(pairwise(banks["T0"]["pos"], banks[f"random:{s}"]["pos"]).max(axis=1).mean()), 4)})
    cross_df = pd.DataFrame(cross)
    save_csv(OUT / "text_similarity_crossbank.csv", cross_df.to_dict("records"))

    # ---- per-text discriminability against the actual region crops ----
    from align_pipeline import DataHub

    hub = DataHub(cfg)
    reg = hub.regions
    pos_reg = reg[(reg.role == "positive") & (reg.factor == 1.0)]
    neg_reg = reg[reg.role == "negative"]
    gt_z = l2(np.stack([hub.region_emb[r] for r in pos_reg.region_id]))
    ng_z = l2(np.stack([hub.region_emb[r] for r in neg_reg.region_id]))
    per_text = []
    for b in BANKS:
        for pol in ("pos", "neg"):
            T = banks[b][pol]
            s_gt = T @ gt_z.T   # (12, n_gt)
            s_ng = T @ ng_z.T
            disc = s_gt.mean(axis=1) - s_ng.mean(axis=1)
            # within-bank similarity of each text to its own class centroid
            cen = T.mean(axis=0); cen /= np.linalg.norm(cen)
            for i in range(len(T)):
                per_text.append({"bank": b, "polarity": pol, "idx": i,
                                 "discriminability": round(float(disc[i]), 4),
                                 "cos_to_class_centroid": round(float(T[i] @ cen), 4),
                                 "mean_cos_gt": round(float(s_gt[i].mean()), 4),
                                 "mean_cos_negregions": round(float(s_ng[i].mean()), 4)})
    pt = pd.DataFrame(per_text)
    save_csv(OUT / "text_per_text.csv", pt.to_dict("records"))

    summary = {
        "banks": df.to_dict("records"),
        "t0_vs_others_pos_centroid": {r["bank_b"]: r["centroid_cos_pos"]
                                      for _, r in cross_df[cross_df.bank_a == "T0"].iterrows()},
        "notes": [
            "centroid_cos_pos_neg close to 1 means the two classes of the bank are almost the same direction",
            "effective_rank / participation_ratio measure how many independent directions the 24 texts span",
            "text_only_loo_acc measures whether the text embeddings alone separate the two classes",
        ],
    }
    save_json(OUT / "text_similarity_summary.json", summary)
    log.info("\n%s", df.to_string(index=False))
    log.info("\n%s", cross_df.to_string(index=False))
    make_figure(df, cross_df, pt, banks)
    print("PHASE1B_OK")


def make_figure(df, cross_df, pt, banks):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # (a) pos-neg centroid cosine vs text-only accuracy
    ax = axes[0]
    ax.scatter(df["centroid_cos_pos_neg"], df["text_only_loo_acc"], s=40,
               c=["#4c72b0" if not b.startswith("random") else "#c44e52" for b in df["bank"]])
    for _, r in df.iterrows():
        ax.annotate(r.bank, (r["centroid_cos_pos_neg"], r["text_only_loo_acc"]),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("cosine between pos / neg class centroids")
    ax.set_ylabel("text-only leave-one-out accuracy")
    ax.set_title("(a) bank collapse vs class separability")
    ax.grid(alpha=0.3)

    # (b) similarity matrix of T0 texts
    ax = axes[1]
    T = np.vstack([banks["T0"]["pos"], banks["T0"]["neg"]])
    M = T @ T.T
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.axhline(11.5, color="k", lw=1); ax.axvline(11.5, color="k", lw=1)
    ax.set_title("(b) T0 text–text cosine (top 12 pos / bottom 12 neg)")
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046)

    # (c) per-text discriminability distribution per bank
    ax = axes[2]
    data = [pt[pt.bank == b]["discriminability"].to_numpy() for b in BANKS]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6)
    for box in bp["boxes"]:
        box.set_facecolor("#8ecae6")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticklabels(BANKS, fontsize=8)
    ax.set_ylabel("mean cos(GT crops) − mean cos(negative crops)")
    ax.set_title("(c) per-text discriminability")
    ax.grid(alpha=0.3, axis="y")

    fig.suptitle("Figure 11 (supplementary) — Text–text similarity structure of the controlled text banks",
                 fontsize=10)
    plt.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "Fig11_Text_Similarity.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "Fig11_Text_Similarity.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
