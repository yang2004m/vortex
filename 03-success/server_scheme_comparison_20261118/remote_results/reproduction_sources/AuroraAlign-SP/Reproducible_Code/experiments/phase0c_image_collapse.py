"""Phase 0c — image-side representation audit (is the collapse text-specific?).

Same full-dimensional metrics as Phase 0b, applied to
    * GT-region crops (150) and reliable negative crops (204), frozen encoder;
    * the same crops after the trained image adapter (15 checkpoints);
    * the 82k candidate windows (frozen), for the effective-rank comparison.

Also distinguishes the four phenomena the task book asks for:
    Text-side collapse | Image-side collapse | Class-prototype separation | Cross-modal alignment
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scipy.special import logsumexp  # noqa: E402

from sp.common import AURORA, P, cfg, l2, logger, save_csv  # noqa: E402
from sp.diagnostics import class_structure, cosine_stats, full_report, spectrum  # noqa: E402

OUT = ROOT / "results" / "phase0"


def main() -> None:
    c = cfg()
    p = P(c)
    log = logger("phase0c_image_collapse", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(AURORA / "src"))
    from align_pipeline import AlignSpec, DataHub
    from core import all_cfg as aurora_cfg
    from models.dual_adapter import DualAdapter

    ah = DataHub(aurora_cfg())
    reg = ah.regions
    gt = reg[(reg.role == "positive") & (reg.factor == 1.0)]
    ng = reg[reg.role == "negative"]
    gt_z = l2(np.stack([ah.region_emb[r] for r in gt.region_id]))
    ng_z = l2(np.stack([ah.region_emb[r] for r in ng.region_id]))

    rows, spectra = [], []
    row, sp = full_report(gt_z, ng_z, "regions|frozen")
    rows.append({"representation": "regions|frozen", "model": "frozen", "fold": -1, "seed": -1, **row})
    spectra.append({"representation": "regions|frozen", **sp})

    # candidate windows: effective rank of the whole candidate pool (frozen)
    cand = l2(ah.table.emb)
    cand_sp = spectrum(cand, centre=True, max_samples=20000)
    rows.append({"representation": "candidates|frozen", "model": "frozen", "fold": -1, "seed": -1,
                 "n_pos": int(len(cand)), "n_neg": 0,
                 "spec_cent_eff_rank": cand_sp["eff_rank"],
                 "spec_cent_participation_ratio": cand_sp["participation_ratio"],
                 "spec_cent_top1_var": cand_sp["top1_var"]})
    spectra.append({"representation": "candidates|frozen", **{f"cent_{k}": v for k, v in cand_sp.items()}})

    # adapted regions (image adapter of each checkpoint)
    for rel in c["audit"]["checkpoints"]:
        phase, cond = rel.split("/")
        for f in sorted((p["upstream_checkpoints"] / phase).glob(f"{cond}_f*_s*.pt")):
            fold = int(f.stem.rsplit("_f", 1)[1].split("_")[0])
            seed = int(f.stem.rsplit("_s", 1)[1])
            ck = torch.load(f, map_location="cpu", weights_only=False)
            spec = AlignSpec(**{k: v for k, v in ck["spec"].items()
                                if k in AlignSpec.__dataclass_fields__})
            model = DualAdapter(dim=2048, hidden=spec.hidden, dropout=spec.dropout,
                                image_side=spec.adapter in ("dual", "image"),
                                text_side=spec.adapter in ("dual", "text"),
                                learnable_temperature=("logit_scale" in ck["state_dict"]))
            model.load_state_dict(ck["state_dict"], strict=False)
            model.eval()
            with torch.no_grad():
                gp = model.project_image(torch.tensor(gt_z)).numpy()
                gn = model.project_image(torch.tensor(ng_z)).numpy()
            row, sp = full_report(gp, gn, f"regions|{cond}")
            rows.append({"representation": f"regions|{cond}", "model": cond, "fold": fold,
                         "seed": seed, **row})
            spectra.append({"representation": f"regions|{cond}", "fold": fold, "seed": seed, **sp})

    df = pd.DataFrame(rows)
    save_csv(OUT / "image_similarity_before_after.csv", df.to_dict("records"))
    save_csv(OUT / "image_representation_spectrum.csv", pd.DataFrame(spectra).to_dict("records"))

    key = df[df.model.isin(["frozen", "P2_dual"])]
    cols = ["pos_pos_cos_mean", "neg_neg_cos_mean", "pos_neg_cos_mean", "class_centroid_cos",
            "class_within_scatter_pos", "class_fisher_ratio", "spec_cent_eff_rank",
            "angular_pos_mean_deg"]
    summ = key.groupby("representation")[cols].agg(["mean", "std"]).reset_index()
    summ.columns = ["representation"] + [f"{a}_{b}" for a, b in summ.columns[1:]]
    save_csv(OUT / "image_collapse_summary.csv", summ.to_dict("records"))
    log.info("\n%s", summ.round(3).to_string(index=False))

    # cross-modal alignment: score difference between the T0 banks on GT vs negative crops
    from sp.common import load_bank

    pos_t, neg_t = load_bank("T0")
    s_gt = logsumexp(gt_z @ pos_t.T, axis=1) - logsumexp(gt_z @ neg_t.T, axis=1)
    s_ng = logsumexp(ng_z @ pos_t.T, axis=1) - logsumexp(ng_z @ neg_t.T, axis=1)
    from sklearn.metrics import roc_auc_score

    auc = roc_auc_score(np.r_[np.ones(len(s_gt)), np.zeros(len(s_ng))], np.r_[s_gt, s_ng])
    align_rows = [{"metric": "cross_modal_region_auc_frozen", "value": round(float(auc), 4),
                   "gt_mean": round(float(s_gt.mean()), 4), "neg_mean": round(float(s_ng.mean()), 4),
                   "gt_std": round(float(s_gt.std()), 4), "neg_std": round(float(s_ng.std()), 4)}]
    save_csv(OUT / "cross_modal_alignment.csv", align_rows)
    log.info("cross-modal region AUC (frozen T0) = %.4f", auc)
    print("PHASE0C_OK")


if __name__ == "__main__":
    main()
