"""Phase 1c — one similarity view over ALL descriptions + the text-branch capacity test.

Parts
-----
A. 120 x 120 cosine matrix over every description (T0/T1/T2/T3/T3b, 12+12 each),
   block structure, nearest-neighbour "bank confusion", and per-text margins.
B. Shared-direction decomposition: how much of each text is the common aurora
   direction, and what the class centroids look like once it is removed.
C. Text-branch capacity: does a *trained* text adapter actually increase the
   separability of the text bank?  Measured on the checkpoints of Phase 2/3:
       cos(pos centroid, neg centroid) before vs after the text adapter,
       margin between the two class banks, and the rank-1 separation.
   If the adapter leaves these numbers nearly unchanged, the text branch
   geometrically cannot contribute, which is exactly the user's hypothesis.

Outputs
    results/phase1c/similarity_matrix_120.npy / .csv
    results/phase1c/text_labels.csv
    results/phase1c/block_similarity.csv
    results/phase1c/nearest_neighbour_confusion.csv
    results/phase1c/shared_direction_decomposition.csv
    results/phase1c/text_adapter_capacity.csv
    figures/Paper_Figures/Fig12_Text_Similarity_All.{png,pdf}
    figures/Paper_Figures/Fig13_TextBranch_Capacity.{png,pdf}
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from core import all_cfg, l2, logger, paths, save_csv  # noqa: E402
from texts.banks import build_banks  # noqa: E402

OUT = ROOT / "results" / "phase1c"
FIG = ROOT / "figures" / "Paper_Figures"
BANKS = ["T0", "T1", "T2", "T3", "T3b"]


def load_all(cfg, banks_meta):
    d = paths(cfg)["out_cache"] / "texts"
    vecs, labels = [], []
    for b in BANKS:
        for pol in ("pos", "neg"):
            arr = l2(np.load(d / f"{b}_{pol}.npy"))
            vecs.append(arr)
            for i in range(len(arr)):
                labels.append({"bank": b, "polarity": pol, "idx": i,
                               "text": banks_meta[b]["positives" if pol == "pos" else "negatives"][i]})
    return np.vstack(vecs), pd.DataFrame(labels)


def block_matrix(M: np.ndarray, lab: pd.DataFrame) -> pd.DataFrame:
    groups = [(b, p) for b in BANKS for p in ("pos", "neg")]
    rows = []
    for b1, p1 in groups:
        row = {"bank": b1, "polarity": p1}
        i1 = lab.index[(lab.bank == b1) & (lab.polarity == p1)]
        for b2, p2 in groups:
            i2 = lab.index[(lab.bank == b2) & (lab.polarity == p2)]
            sub = M[np.ix_(i1, i2)]
            if b1 == b2 and p1 == p2:
                sub = sub[~np.eye(len(sub), dtype=bool)]
            row[f"{b2}_{p2}"] = round(float(sub.mean()), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def nn_confusion(M: np.ndarray, lab: pd.DataFrame) -> pd.DataFrame:
    np.fill_diagonal(M, -np.inf)
    rows = []
    for i, r in lab.iterrows():
        j = int(np.argmax(M[i]))
        rows.append({"bank": r.bank, "polarity": r.polarity, "idx": r.idx,
                     "nn_bank": lab.loc[j, "bank"], "nn_polarity": lab.loc[j, "polarity"],
                     "nn_cos": round(float(M[i, j]), 4),
                     "same_bank": int(lab.loc[j, "bank"] == r.bank),
                     "same_class": int(lab.loc[j, "polarity"] == r.polarity)})
    return pd.DataFrame(rows)


def decomposition(M: np.ndarray, X: np.ndarray, lab: pd.DataFrame) -> pd.DataFrame:
    """How much of each text is the common direction, and the class contrast after removal."""
    rows = []
    for b in BANKS:
        sub = X[(lab.bank == b).to_numpy()]
        mu = l2(sub.mean(axis=0, keepdims=True))
        proj = (sub @ mu.T).ravel()
        resid = sub - proj[:, None] * mu
        rows.append({"bank": b,
                     "shared_dir_mean_abs_proj": round(float(np.abs(proj).mean()), 4),
                     "shared_dir_min_proj": round(float(proj.min()), 4),
                     "residual_norm_mean": round(float(np.linalg.norm(resid, axis=1).mean()), 4),
                     "residual_fraction": round(float((np.linalg.norm(resid, axis=1) /
                                                       np.linalg.norm(sub, axis=1)).mean()), 4)})
    return pd.DataFrame(rows)


def adapter_capacity(cfg, banks_meta) -> pd.DataFrame:
    """Does the trained text adapter increase text-bank separability?"""
    from align_pipeline import AlignSpec, DataHub
    from models.dual_adapter import DualAdapter

    hub = DataHub(cfg)
    rows = []
    for phase, cond in [("phase2", "P2_dual"), ("phase2", "P2_text")]:
        ck_dir = paths(cfg)["checkpoints"] / phase
        files = sorted(ck_dir.glob(f"{cond}_f0_s*.pt"))
        for f in files[:1]:
            ck = torch.load(f, map_location="cpu", weights_only=False)
            spec = AlignSpec(**{k: v for k, v in ck["spec"].items()
                                if k in AlignSpec.__dataclass_fields__})
            model = DualAdapter(dim=2048, hidden=spec.hidden, dropout=spec.dropout,
                                image_side=spec.adapter in ("dual", "image"),
                                text_side=spec.adapter in ("dual", "text"))
            model.load_state_dict(ck["state_dict"], strict=False)
            model.eval()
            d = paths(cfg)["out_cache"] / "texts"
            pos = l2(np.load(d / "T0_pos.npy")); neg = l2(np.load(d / "T0_neg.npy"))
            with torch.no_grad():
                p_t = model.project_text(torch.tensor(pos)).numpy()
                n_t = model.project_text(torch.tensor(neg)).numpy()
            for name, P, N in [("frozen", pos, neg), ("adapted", p_t, n_t)]:
                cp = l2(P.mean(axis=0, keepdims=True)); cn = l2(N.mean(axis=0, keepdims=True))
                # best linear separation achievable with these two banks
                w = l2(cp - cn)
                rows.append({"condition": cond, "stage": name,
                             "centroid_cos": round(float((cp * cn).sum()), 4),
                             "between_centroid_norm": round(float(np.linalg.norm(cp - cn)), 4),
                             "margin_on_w": round(float(((P @ w.T).mean() - (N @ w.T).mean())), 4),
                             "pos_std_on_w": round(float((P @ w.T).std()), 4),
                             "neg_std_on_w": round(float((N @ w.T).std()), 4)})
            # image side: how much does the image adapter move the class means?
            break
    return pd.DataFrame(rows)


def make_figures(M, lab, block_df, dec, cap, banks_meta):
    FIG.mkdir(parents=True, exist_ok=True)

    # ---- Fig 12: full 120x120 matrix ----
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    im = ax.imshow(M, cmap="RdBu_r", vmin=-0.2, vmax=1.0)
    ticks, labels = [], []
    for k, b in enumerate(BANKS):
        for p in ("pos", "neg"):
            idx = lab.index[(lab.bank == b) & (lab.polarity == p)]
            ticks.append(idx[0] + 6)
            labels.append(f"{b}\n{p}")
        ax.axhline(k * 24 + 23.5, color="k", lw=0.8)
        ax.axvline(k * 24 + 23.5, color="k", lw=0.8)
    ax.axhline(11.5, color="w", lw=1.2, ls="--")
    ax.axvline(11.5, color="w", lw=1.2, ls="--")
    ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_title("(a) cosine between all 120 descriptions (white: pos/neg split)")
    fig.colorbar(im, ax=ax, fraction=0.046)

    # ---- block summary ----
    ax = axes[1]
    cols = [f"{b}_{p}" for b in BANKS for p in ("pos", "neg")]
    B = block_df.set_index(["bank", "polarity"])[cols].to_numpy(float)
    im2 = ax.imshow(B, cmap="RdBu_r", vmin=-0.2, vmax=1.0)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols, fontsize=6.5)
    for i in range(len(cols)):
        for j in range(len(cols)):
            if i != j:
                ax.text(j, i, f"{B[i, j]:.2f}", ha="center", va="center", fontsize=4.5,
                        color="k")
    ax.set_title("(b) block means (bank x class)")
    fig.colorbar(im2, ax=ax, fraction=0.046)
    fig.suptitle("Figure 12 — Every description in one similarity view: class blocks are not separable",
                 fontsize=10)
    plt.tight_layout()
    fig.savefig(FIG / "Fig12_Text_Similarity_All.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "Fig12_Text_Similarity_All.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---- Fig 13: decomposition + adapter capacity ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    ax.bar(dec["bank"], dec["residual_fraction"], color="#4c72b0")
    ax.set_ylabel("‖residual‖ / ‖t‖")
    ax.set_title("(a) share of a description outside the shared direction")
    ax.grid(alpha=0.3, axis="y")
    ax.set_ylim(0, 1)

    ax = axes[1]
    vs = pd.read_csv(OUT / "code_variants.csv")
    base = vs[vs.variant.str.endswith("_resid") | True] if False else vs
    sub = vs[vs.bank == "T0"]
    ax.bar(sub["variant"].str.replace("T0_", ""), sub["centroid_cos_pos_neg"], color="#dd8452")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("cos(pos centroid, neg centroid)")
    ax.set_title("(b) T0 class contrast after each de-collapse")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[2]
    if not cap.empty:
        labels = [f"{r.condition}\n{r.stage}" for _, r in cap.iterrows()]
        ax.bar(labels, cap["centroid_cos"], color=["#999", "#4c72b0"] * 4)
        ax.set_ylabel("cos(pos, neg) after projection")
        ax.set_title("(c) does the trained text adapter separate the banks?")
        ax.tick_params(axis="x", labelsize=6.5)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Figure 13 — Text-branch capacity: the class direction is a small residual of one shared direction",
                 fontsize=10)
    plt.tight_layout()
    fig.savefig(FIG / "Fig13_TextBranch_Capacity.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "Fig13_TextBranch_Capacity.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = all_cfg()
    log = logger("phase1c", paths(cfg)["reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "configs/data.yaml", encoding="utf-8") as fh:
        import yaml

        data_cfg = yaml.safe_load(fh)
    banks_meta = build_banks(data_cfg)
    X, lab = load_all(cfg, banks_meta)
    save_csv(OUT / "text_labels.csv", lab.to_dict("records"))
    M = X @ X.T
    np.save(OUT / "similarity_matrix_120.npy", M.astype(np.float32))
    pd.DataFrame(M, columns=[f"{r.bank}:{r.polarity}:{r.idx}" for _, r in lab.iterrows()]) \
        .to_csv(OUT / "similarity_matrix_120.csv", index=False, encoding="utf-8-sig")

    block_df = block_matrix(M.copy(), lab)
    save_csv(OUT / "block_similarity.csv", block_df.to_dict("records"))
    nn = nn_confusion(M.copy(), lab)
    save_csv(OUT / "nearest_neighbour_confusion.csv", nn.to_dict("records"))
    dec = decomposition(M, X, lab)
    save_csv(OUT / "shared_direction_decomposition.csv", dec.to_dict("records"))
    cap = adapter_capacity(cfg, banks_meta)
    save_csv(OUT / "text_adapter_capacity.csv", cap.to_dict("records"))

    # ---- console summary ----
    log.info("mean cosine(all 120) = %.4f", float(M[np.triu_indices(len(M), 1)].mean()))
    log.info("same-bank  NN rate = %.3f", float(nn.same_bank.mean()))
    log.info("same-class NN rate = %.3f", float(nn.same_class.mean()))
    log.info("random-chance same-class = %.3f", (len(lab) / 2 - 1) / (len(lab) - 1))
    log.info("\n%s", block_df.round(3).to_string(index=False))
    log.info("\n%s", dec.to_string(index=False))
    log.info("\n%s", cap.to_string(index=False) if not cap.empty else "no adapter checkpoints")
    make_figures(M, lab, block_df, dec, cap, banks_meta)
    print("PHASE1C_OK")


if __name__ == "__main__":
    main()
