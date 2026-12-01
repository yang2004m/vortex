"""Phase 1 — Scientific Semantic Contribution Benchmark (SSCB).

Two experiments, same outer folds, same candidates, same metrics.

Experiment A (frozen encoder, no training)
    compare T0 scientific / T1 minimal / T2 generic visual / T3 shuffled /
    T3b grammatically-inverted / T4 random fixed codes (3 seeds) / T5 learnable
    (T5 needs training, so it only appears in Experiment B).

Experiment B (matched training)
    identical adapter, loss, optimiser, epochs, regions and seeds for every text
    condition; only the code bank changes.

Counterfactual analysis (Phase 1.3)
    for four phenomenon pairs (winding vs smooth, curl vs crossing, spiral vs
    U-bend, winding vs irregular brightness) we measure, on GT-region crops and
    on reliable negative regions, the similarity margin between the winding and
    the control description.

Outputs
    results/phase1/runs.csv, semantic_contribution.csv, semantic_counterfactual_results.csv
    reports/Scientific_Text_Contribution.md   (written by write_reports.py)
"""
from __future__ import annotations

import argparse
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
from specs import phase1_specs  # noqa: E402


def counterfactual(hub: DataHub) -> pd.DataFrame:
    p = paths(all_cfg())
    d = p["out_cache"] / "texts"
    cf = pd.read_csv(d / "counterfactual_index.csv")
    emb = np.load(d / "counterfactual.npy")
    emb = l2(emb)
    reg = hub.regions
    pos = reg[(reg.role == "positive") & (reg.factor == 1.0)]
    neg = reg[reg.role == "negative"]
    pos_z = l2(np.stack([hub.region_emb[r] for r in pos.region_id]))
    neg_z = l2(np.stack([hub.region_emb[r] for r in neg.region_id]))
    rows = []
    for pair_id, g in cf.groupby("pair_id"):
        w = emb[g[g.side == "winding"]["row"].to_numpy()[0]]
        c = emb[g[g.side == "control"]["row"].to_numpy()[0]]
        sp = pos_z @ w - pos_z @ c          # >0 means winding text is closer
        sn = neg_z @ w - neg_z @ c
        # pairwise accuracy: positives should have a larger margin than negatives
        pw = float((sp[:, None] > sn[None, :]).mean() + 0.5 * (sp[:, None] == sn[None, :]).mean())
        rows.append({
            "pair_id": pair_id,
            "pos_margin_mean": round(float(sp.mean()), 4),
            "neg_margin_mean": round(float(sn.mean()), 4),
            "margin_gap": round(float(sp.mean() - sn.mean()), 4),
            "pairwise_accuracy": round(pw, 4),
            "pos_margin_positive_frac": round(float((sp > 0).mean()), 4),
            "neg_margin_negative_frac": round(float((sn < 0).mean()), 4),
            "n_pos": int(len(sp)), "n_neg": int(len(sn)),
        })
    return pd.DataFrame(rows)


def rephrasing_sensitivity(hub: DataHub) -> pd.DataFrame:
    """Does re-wording the same winding description change the region ranking?"""
    p = paths(all_cfg())
    d = p["out_cache"] / "texts"
    rep = l2(np.load(d / "rephrasings.npy"))
    t0 = l2(np.load(d / "T0_pos.npy"))
    negb = l2(np.load(d / "T0_neg.npy"))
    reg = hub.regions
    pos = reg[(reg.role == "positive") & (reg.factor == 1.0)]
    neg = reg[reg.role == "negative"]
    pos_z = l2(np.stack([hub.region_emb[r] for r in pos.region_id]))
    neg_z = l2(np.stack([hub.region_emb[r] for r in neg.region_id]))
    rows = []
    for label, bank in [("original_T0", t0), ("rephrase_1", rep[0:1]), ("rephrase_2", rep[1:2]),
                        ("rephrase_3", rep[2:3]), ("rephrase_4", rep[3:4])]:
        s_pos = (pos_z @ bank.T).max(axis=1) - (pos_z @ negb.T).max(axis=1)
        s_neg = (neg_z @ bank.T).max(axis=1) - (neg_z @ negb.T).max(axis=1)
        rows.append({"text_set": label,
                     "region_auc": round(float((s_pos[:, None] > s_neg[None, :]).mean()), 4),
                     "pos_score_mean": round(float(s_pos.mean()), 4),
                     "neg_score_mean": round(float(s_neg.mean()), 4)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="all", choices=["all", "a", "b", "c", "merge"])
    args = ap.parse_args()
    cfg = all_cfg()
    log = logger("phase1", paths(cfg)["reports"])
    hub = DataHub(cfg)
    specs = phase1_specs()
    if args.group == "a":
        specs = [s for s in specs if s.adapter == "frozen"]
    elif args.group == "b":
        specs = [s for s in specs if s.adapter == "dual" and "random" not in s.codes
                 and s.codes != "learnable"]
    elif args.group == "c":
        specs = [s for s in specs if s.adapter == "dual" and ("random" in s.codes or s.codes == "learnable")]
    if args.group == "merge":
        parts = []
        for g in ("a", "b", "c"):
            pth = ROOT / f"results/phase1_{g}/runs.csv"
            if pth.exists():
                parts.append(pd.read_csv(pth))
        df = pd.concat(parts, ignore_index=True).drop_duplicates(
            subset=["config", "fold", "seed"], keep="last")
        save_csv(ROOT / "results/phase1/runs.csv", df.to_dict("records"))
        log.info("merged %d runs from %d groups", len(df), len(parts))
    else:
        phase_dir = "phase1" if args.group == "all" else f"phase1_{args.group}"
        df = run_sweep(phase_dir, specs, seeds=(0, 1, 2), hub=hub)
        if args.group != "all":
            print("PHASE1_GROUP_OK")
            return
    # ---- aggregate by config ----
    cols = ["test_recall@1_iou0.3", "test_recall@5_iou0.3", "test_recall@5_iou0.5",
            "test_mean_best_iou@5", "test_pointing@1", "test_fpr", "test_roc_auc",
            "test_region_auc"]
    agg = df.groupby("config")[cols].agg(["mean", "std"]).reset_index()
    agg.columns = ["config"] + [f"{a}_{b}" for a, b in agg.columns[1:]]
    save_csv(ROOT / "results/phase1/semantic_contribution.csv", agg.to_dict("records"))
    cf = counterfactual(hub)
    save_csv(ROOT / "results/phase1/semantic_counterfactual_results.csv", cf.to_dict("records"))
    rp = rephrasing_sensitivity(hub)
    save_csv(ROOT / "results/phase1/rephrasing_sensitivity.csv", rp.to_dict("records"))
    log.info("phase1 done: %d runs, %d cf pairs", len(df), len(cf))
    print("PHASE1_OK")


if __name__ == "__main__":
    main()


