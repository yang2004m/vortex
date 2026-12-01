"""Finalize Phase 2 after the metric tables were written (resume path).

The main script saves method_aggregate.csv / per_image_best_iou.csv before the
paired bootstrap; this script rebuilds summary.json, the key candidate-score
file, the figures and the report from those tables.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cdg_utils.common import ensure_dirs, load_config, logger, save_csv, save_json  # noqa: E402
from data.bundle import load_bundle  # noqa: E402
from evaluation.localize import EvalCache, prediction_frame  # noqa: E402
from evaluation.metrics import cluster_bootstrap  # noqa: E402
from models.differential_scorer import logodds  # noqa: E402
from reference.fixed_reference import apply_reference  # noqa: E402
from reference.local_reference import local_reference  # noqa: E402
from text.semantic_contrast import prototype_direction  # noqa: E402
sys.path.insert(0, str(ROOT / "experiments"))
import phase2_frozen_differential as P2  # noqa: E402

OUT = ROOT / "results" / "phase2"


def main() -> None:
    p = ensure_dirs()
    log = logger("phase2_finalize", p["out_reports"])
    cfg = load_config("differential")
    ev = load_config("evaluation")
    A = pd.read_csv(OUT / "method_aggregate.csv")
    H = pd.read_csv(OUT / "per_image_best_iou.csv")
    Dg = pd.read_csv(OUT / "ranking_diagnostics.csv")

    base = A[(A.ref == "R0") & (A.text == "T0") & (A.variant == "raw")].iloc[0]
    cand = A[A.ref.isin(["R2", "R3"]) & ~A.text.str.startswith("fuse")]
    best_local = cand.iloc[0]
    fixed = A[A.ref.isin(["R1", "R1g"])].iloc[0]
    rand = A[A.ref == "R4"].iloc[0]
    text = A[A.text.isin(["T1_spiral", "T1_curl", "T2"])].iloc[0]
    proto = A[A.text == "T4"].sort_values("recall@5_iou0.5", ascending=False).iloc[0]

    def pair(a_ref, a_text, a_var):
        a = H[(H.ref == a_ref) & (H.text == a_text) & (H.variant == a_var)]
        b = H[(H.ref == "R0") & (H.text == "T0") & (H.variant == "raw")]
        aa = a.set_index(["fold", "image_id"])["best_iou"]
        bb = b.set_index(["fold", "image_id"])["best_iou"]
        both = pd.concat([aa.rename("a"), bb.rename("b")], axis=1).dropna()
        d = both["a"].to_numpy() - both["b"].to_numpy()
        folds = pd.read_csv(ROOT / "data/splits/fixed_cv.csv")
        dates = dict(zip(folds["image_id"], folds["date_group"].astype(str)))
        groups = np.array([dates.get(i[1], "na") for i in both.index])
        boot = cluster_bootstrap(d, groups)
        return {"mean_diff": float(d.mean()), "ci_low": float(boot["ci_low"]),
                "ci_high": float(boot["ci_high"]), "n": int(len(d)),
                "frac_improved": float((d > 0).mean())}

    local_pair = pair(best_local["ref"], best_local["text"], best_local["variant"])
    summary = {"n_configs": int(len(A)), "base": base.to_dict(),
               "best_local": best_local.to_dict(), "best_fixed": fixed.to_dict(),
               "best_random": rand.to_dict(), "best_text": text.to_dict(),
               "best_prototype": proto.to_dict(),
               "paired_local_vs_base": local_pair,
               "oracle": float(pd.read_csv(ROOT / "results/phase1/oracle_per_image.csv")["oracle_iou"].mean())}
    save_json(OUT / "summary.json", summary)

    # candidate scores for the best candidate-conditioned method
    data = load_bundle(with_candidates=True)
    cache = EvalCache(data, ev)
    T = data.text_t
    tvec = {t: T[i] for i, t in enumerate(data.tman["text_id"].astype(str))}
    from text.text_pair_builder import build_pairs
    pairs = build_pairs(cfg, data.tman)
    if best_local["text"] == "T4":
        frames = []
        for fold in range(5):
            c = cache.get(fold, "test")
            out = local_reference(c["emb"], c["boxes"], cfg)
            w = prototype_direction(data.region_z, data.y, mask=data.fold != fold)
            dv = c["emb"] - out["refs"]
            s = dv @ w
            df = prediction_frame(c, s, fold, ev["evaluation"])
            df["method"] = f"{best_local['ref']}_T4_raw"
            frames.append(df)
        save_csv(OUT / "frozen_differential_all_candidates.csv",
                 pd.concat(frames, ignore_index=True))
    P2.write_figures(data, cache, cfg, p)
    P2.write_report(A, Dg, summary, p)
    log.info("phase2 finalized: %s", best_local.to_dict())
    print("PHASE2_FINAL_OK")


if __name__ == "__main__":
    main()

