"""Phase 2 — Data-Efficient Local Cross-Modal Adapter (DELCA) comparison.

Compares, on the same outer folds / candidates / seeds:
    frozen            frozen Qwen, scientific text codes
    visual            logistic classifier on the frozen embedding (visual only)
    image             image-side adapter only
    text              text-side adapter only (image side frozen)
    dual              both adapters
    dual_preserve     dual + representation-preservation loss

Also reports the representation diagnostics required by the protocol
(collapse checks): similarity separation, effective rank, norm and score
saturation of the adapted embeddings.

Outputs
    results/phase2/runs.csv, representation_diagnostics.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from _sweep import run_sweep  # noqa: E402
from align_pipeline import DataHub  # noqa: E402
from core import all_cfg, l2, logger, paths, save_csv  # noqa: E402
from specs import phase2_specs  # noqa: E402


def diagnostics(hub: DataHub) -> pd.DataFrame:
    """Representation health of the frozen embedding and of the GT/negative regions."""
    reg = hub.regions
    pos = reg[(reg.role == "positive") & (reg.factor == 1.0)]
    neg = reg[reg.role == "negative"]
    z = l2(np.stack([hub.region_emb[r] for r in pos.region_id] + [hub.region_emb[r] for r in neg.region_id]))
    n_pos = len(pos)
    sim = z @ z.T
    within_pos = sim[:n_pos, :n_pos][np.triu_indices(n_pos, 1)].mean()
    within_neg = sim[n_pos:, n_pos:][np.triu_indices(len(neg), 1)].mean()
    cross = sim[:n_pos, n_pos:].mean()
    # effective rank via the entropy of the singular-value spectrum
    s = np.linalg.svd(z - z.mean(axis=0, keepdims=True), compute_uv=False)
    p = s / s.sum()
    eff_rank = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
    return pd.DataFrame([{
        "n_pos_regions": n_pos, "n_neg_regions": len(neg),
        "within_pos_cosine": round(float(within_pos), 4),
        "within_neg_cosine": round(float(within_neg), 4),
        "cross_cosine": round(float(cross), 4),
        "margin_within_minus_cross": round(float(min(within_pos, within_neg) - cross), 4),
        "mean_norm": round(float(np.linalg.norm(z, axis=1).mean()), 4),
        "effective_rank": round(eff_rank, 2),
        "embedding_dim": int(z.shape[1]),
    }])


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma separated config names")
    args = ap.parse_args()
    cfg = all_cfg()
    log = logger("phase2", paths(cfg)["reports"])
    hub = DataHub(cfg)
    specs = phase2_specs()
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        specs = [s for s in specs if s.name in keep]
    df = run_sweep("phase2", specs, seeds=(0, 1, 2), hub=hub)
    d = diagnostics(hub)
    save_csv(ROOT / "results/phase2/representation_diagnostics.csv", d.to_dict("records"))
    # score-saturation check (the v2 report noted predictions stuck at 0.463-0.464)
    pred_dir = ROOT / "results/phase2/predictions"
    sat = []
    for f in sorted(pred_dir.glob("*.csv")):
        p = pd.read_csv(f)
        v = p["score"].to_numpy(float)
        sat.append({"file": f.name, "n": len(v),
                    "n_unique_scores": int(len(np.unique(np.round(v, 6)))),
                    "q05": round(float(np.quantile(v, 0.05)), 4),
                    "q95": round(float(np.quantile(v, 0.95)), 4),
                    "std": round(float(v.std()), 4)})
    save_csv(ROOT / "results/phase2/score_saturation.csv", sat)
    log.info("phase2 done")
    print("PHASE2_OK")


if __name__ == "__main__":
    main()


