"""Phase 0b — full-dimensional text collapse diagnostics, before vs after adaptation.

For every text bank and every adapted model (checkpoints from AuroraAlign
phase2/phase3, 5 folds x 3 seeds) this writes:

    text_similarity_before_after.csv   one row per (bank, model, fold, seed, stage)
    representation_spectrum.csv        eigenvalues / singular values per representation
    cross_modal_similarity_matrix.npy  24 texts x 150 GT-region crops (+ 204 negatives)

The key measurement is deliberately *full-dimensional*: intra-class cosine and
intra-class scatter are computed on all 2048 dimensions, not only on the class
discrimination axis.  Only then is it legitimate to say whether the bank truly
collapsed or whether merely the class-mean direction became anti-parallel.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sp.common import AURORA, P, cfg, l2, logger, load_bank, save_csv  # noqa: E402
from sp.diagnostics import cosine_stats, full_report, spectrum  # noqa: E402

OUT = ROOT / "results" / "phase0"


def adapted_texts(bank: str, ckpt_path: Path):
    """Project a text bank through a saved text adapter (identity if no text side)."""
    sys.path.insert(0, str(AURORA / "src"))
    from align_pipeline import AlignSpec
    from models.dual_adapter import DualAdapter

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    spec = AlignSpec(**{k: v for k, v in ck["spec"].items() if k in AlignSpec.__dataclass_fields__})
    model = DualAdapter(dim=2048, hidden=spec.hidden, dropout=spec.dropout,
                        image_side=spec.adapter in ("dual", "image"),
                        text_side=spec.adapter in ("dual", "text"),
                        learnable_temperature=("logit_scale" in ck["state_dict"]))
    model.load_state_dict(ck["state_dict"], strict=False)
    model.eval()
    pos, neg = load_bank(bank)
    with torch.no_grad():
        p = model.project_text(torch.tensor(pos)).numpy()
        n = model.project_text(torch.tensor(neg)).numpy()
    return l2(p), l2(n), spec


def main() -> None:
    c = cfg()
    p = P(c)
    log = logger("phase0b_text_collapse", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    banks = c["audit"]["banks"]

    rows, spectra = [], []
    for bank in banks:
        pos, neg = load_bank(bank)
        row, sp = full_report(pos, neg, f"{bank}|frozen")
        rows.append({"bank": bank, "model": "frozen", "fold": -1, "seed": -1, **row})
        spectra.append({"bank": bank, "model": "frozen", "fold": -1, "seed": -1, **sp})

    for rel in c["audit"]["checkpoints"]:
        phase, cond = rel.split("/")
        files = sorted((p["upstream_checkpoints"] / phase).glob(f"{cond}_f*_s*.pt"))
        log.info("%s: %d checkpoints", rel, len(files))
        for f in files:
            fold = int(f.stem.rsplit("_f", 1)[1].split("_")[0])
            seed = int(f.stem.rsplit("_s", 1)[1])
            for bank in banks:
                pos_a, neg_a, spec = adapted_texts(bank, f)
                row, sp = full_report(pos_a, neg_a, f"{bank}|{cond}")
                rows.append({"bank": bank, "model": cond, "fold": fold, "seed": seed,
                             "sp_adapter": spec.adapter, **row})
                spectra.append({"bank": bank, "model": cond, "fold": fold, "seed": seed, **sp})

    df = pd.DataFrame(rows)
    save_csv(OUT / "text_similarity_before_after.csv", df.to_dict("records"))
    sp_df = pd.DataFrame(spectra)
    save_csv(OUT / "representation_spectrum.csv", sp_df.to_dict("records"))

    # ---- cross-modal matrix: 24 texts x (150 GT crops + 204 negative crops) ----
    from align_pipeline import DataHub

    hub = DataHub(p["upstream_src"].parents[1] / "configs/data.yaml") if False else None
    # use the AuroraAlign DataHub through its own config
    sys.path.insert(0, str(AURORA / "src"))
    from core import all_cfg as aurora_cfg
    from align_pipeline import DataHub as AH

    ah = AH(aurora_cfg())
    reg = ah.regions
    gt = reg[(reg.role == "positive") & (reg.factor == 1.0)]
    ng = reg[reg.role == "negative"]
    gt_z = l2(np.stack([ah.region_emb[r] for r in gt.region_id]))
    ng_z = l2(np.stack([ah.region_emb[r] for r in ng.region_id]))
    pos, neg = load_bank("T0")
    T = l2(np.vstack([pos, neg]))
    M = T @ np.vstack([gt_z, ng_z]).T          # 24 x (150+204)
    np.save(OUT / "cross_modal_similarity_matrix.npy", M.astype(np.float32))
    save_csv(OUT / "cross_modal_matrix_meta.csv",
             [{"row": i, "polarity": "pos" if i < 12 else "neg", "idx": i % 12} for i in range(24)] +
             [{"row": 24 + i, "polarity": "gt_region", "idx": i} for i in range(len(gt_z))] +
             [{"row": 24 + len(gt_z) + i, "polarity": "neg_region", "idx": i} for i in range(len(ng_z))])

    # ---- console summary of the key question ----
    key = df[df.model.isin(["frozen", "P2_dual", "P2_text", "P3_hard"])]
    summary = (key.groupby(["bank", "model"])
               [["pos_pos_cos_mean", "neg_neg_cos_mean", "pos_neg_cos_mean",
                 "class_centroid_cos", "class_within_scatter_pos", "class_fisher_ratio",
                 "angular_pos_mean_deg", "spec_norm_eff_rank"]]
               .agg(["mean", "std"]).reset_index())
    summary.columns = ["bank", "model"] + [f"{a}_{b}" for a, b in summary.columns[2:]]
    save_csv(OUT / "text_collapse_summary.csv", summary.to_dict("records"))
    log.info("\n%s", summary.round(3).to_string(index=False))
    print("PHASE0B_OK")


if __name__ == "__main__":
    main()
