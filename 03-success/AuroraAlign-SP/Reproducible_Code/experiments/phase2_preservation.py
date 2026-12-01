"""Phase 2 — Text Semantic Relationship Preservation (TSRP).

Four relation losses (global / intra / neighbourhood / semantic ranking) plus a
combined variant, each with the lambda grid from the task book.  The selection
protocol is the one required by the constraints:

    1. every (variant, lambda) is trained on every outer fold, early-stopping on
       that fold's inner validation (never on test);
    2. lambda is then chosen **per outer fold** by inner-validation Recall@5
       (IoU 0.3) — the localisation metric, NOT the structure metric;
    3. the selected configuration is re-run with additional seeds for the final
       comparison.  Text-structure metrics are reported but never used to select.

Outputs
    results/phase2/sweep.csv           variant x lambda x fold x seed
    results/phase2/selected.csv        per-fold selected lambda + test metrics
    results/phase2/structure_tradeoff.csv
    results/phase2/relation_graph.csv  auditable text-relation labels
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from sp.common import P, cfg, logger, save_csv  # noqa: E402
from sp.pipeline import SPData, Spec, eval_inner, eval_test, relation_context, train_fold  # noqa: E402
from sp.relation_graph import build_graph  # noqa: E402

OUT = ROOT / "results" / "phase2"
VARIANTS = ["global", "intra", "topk", "ranking", "combined"]
LAMBDAS = [0.0, 0.01, 0.05, 0.1, 0.5, 1.0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default=None)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--lambdas", default=None)
    ap.add_argument("--variants", default=None)
    ap.add_argument("--confirm", action="store_true", help="re-run the selected lambda with more seeds")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    c = cfg()
    p = P(c)
    log = logger("phase2_preservation", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu"
    data = SPData()
    folds = [int(f) for f in args.folds.split(",")] if args.folds else data.folds
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    variants = [v.strip() for v in args.variants.split(",")] if args.variants else VARIANTS
    lambdas = [float(x) for x in args.lambdas.split(",")] if args.lambdas else LAMBDAS

    # ---- audit the relation graph once ----
    rp, rn = data.raw["T0"]
    graph = build_graph(list(rp) + list(rn))
    save_csv(OUT / "relation_graph.csv", graph)
    log.info("relation graph: %s", pd.Series([g["group"] for g in graph]).value_counts().to_dict())

    if args.confirm:
        confirm(data, log, dev, folds, seeds)
        return

    runs_csv = OUT / "sweep.csv"
    rows, done = [], set()
    if runs_csv.exists():
        prev = pd.read_csv(runs_csv)
        rows = prev.to_dict("records")
        done = {(r["config"], int(r["fold"]), int(r["seed"])) for _, r in prev.iterrows()}
    for v in variants:
        for lam in lambdas:
            name = f"{v}_lam{lam:g}"
            for fold in folds:
                for seed in seeds:
                    if (name, fold, seed) in done:
                        continue
                    spec = Spec(name=name, adapter="dual", codes="T0", rel=v, lam_rel=lam, seed=seed)
                    t0 = time.perf_counter()
                    model, bank, tp, tn, hist = train_fold(data, spec, fold, dev)
                    test = eval_test(data, model, bank, tp, tn, fold, dev)
                    inner = eval_inner(data, model, bank, tp, tn, fold, dev)
                    row = {"config": name, "variant": v, "lam": lam, "fold": fold, "seed": seed,
                           "seconds": round(time.perf_counter() - t0, 1),
                           **{f"test_{k}": val for k, val in test.items()},
                           **{f"inner_{k}": val for k, val in inner.items()},
                           "final_text_eff_rank": hist[-1]["text_eff_rank"] if hist else np.nan,
                           "final_text_pos_pos": hist[-1]["text_pos_pos_mean"] if hist else np.nan,
                           "final_text_fisher": hist[-1]["text_fisher"] if hist else np.nan,
                           "final_text_centroid_cos": hist[-1]["text_centroid_cos"] if hist else np.nan}
                    rows.append(row)
                    save_csv(runs_csv, rows)
                    log.info("%s f%d: inner R@5@0.3=%.3f test R@5@0.3=%.3f rank=%.2f fisher=%.0f (%.0fs)",
                             name, fold, inner.get("recall@5_iou0.3", np.nan),
                             test.get("recall@5_iou0.3", np.nan),
                             row["final_text_eff_rank"], row["final_text_fisher"], row["seconds"])
    df = pd.DataFrame(rows)
    summarise(df, log)
    print("PHASE2_OK")


def summarise(df: pd.DataFrame, log) -> None:
    # per-fold selection by inner validation R@5@0.3
    sel_rows = []
    for fold, g in df.groupby("fold"):
        best = None
        for (v, lam), gg in g.groupby(["variant", "lam"]):
            # a lambda is only eligible if it is not 0 for a relation variant
            score = float(gg["inner_recall@5_iou0.3"].mean())
            if best is None or score > best[2]:
                best = (v, lam, score)
        if best is None:
            continue
        v, lam, score = best
        sub = g[(g.variant == v) & (g.lam == lam)]
        sel_rows.append({"fold": fold, "variant": v, "lam": lam, "inner_r5_03": round(score, 4),
                         "test_r5_03": round(float(sub["test_recall@5_iou0.3"].mean()), 4),
                         "test_r5_05": round(float(sub["test_recall@5_iou0.5"].mean()), 4),
                         "test_mean_iou": round(float(sub["test_mean_best_iou@5"].mean()), 4),
                         "test_fpr": round(float(sub["test_fpr"].mean()), 4),
                         "text_eff_rank": round(float(sub["final_text_eff_rank"].mean()), 3)})
    sel = pd.DataFrame(sel_rows)
    save_csv(OUT / "selected.csv", sel.to_dict("records"))
    log.info("\nselected per fold:\n%s", sel.to_string(index=False) if len(sel) else "none")

    cols = ["test_recall@5_iou0.3", "test_recall@5_iou0.5", "test_mean_best_iou@5",
            "test_fpr", "final_text_eff_rank", "final_text_pos_pos", "final_text_fisher"]
    tr = df.groupby(["variant", "lam"])[cols].mean().reset_index()
    save_csv(OUT / "structure_tradeoff.csv", tr.to_dict("records"))
    log.info("\nstructure/localisation trade-off:\n%s", tr.round(3).to_string(index=False))


def confirm(data, log, dev, folds, seeds) -> None:
    """Re-run the per-fold selected lambda with additional seeds."""
    sel = pd.read_csv(OUT / "selected.csv")
    rows = []
    for _, r in sel.iterrows():
        for seed in seeds:
            spec = Spec(name=f"TSRP_{r.variant}_lam{r.lam:g}", adapter="dual", codes="T0",
                        rel=r.variant, lam_rel=float(r.lam), seed=int(seed))
            model, bank, tp, tn, hist = train_fold(data, spec, int(r.fold), dev)
            test = eval_test(data, model, bank, tp, tn, int(r.fold), dev)
            rows.append({"variant": r.variant, "lam": r.lam, "fold": int(r.fold), "seed": int(seed),
                         **{f"test_{k}": v for k, v in test.items()},
                         "text_eff_rank": hist[-1]["text_eff_rank"] if hist else np.nan,
                         "text_pos_pos": hist[-1]["text_pos_pos_mean"] if hist else np.nan})
            log.info("confirm %s lam=%g f%d s%d: R@5@0.3=%.3f", r.variant, r.lam, r.fold, seed,
                     test.get("recall@5_iou0.3", np.nan))
    save_csv(OUT / "confirmed.csv", rows)
    print("CONFIRM_OK")


if __name__ == "__main__":
    main()
