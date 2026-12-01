"""AuroraAlign end-to-end runner (resumable).

    python experiments/run_all.py                # run every stage whose outputs are missing
    python experiments/run_all.py --list
    python experiments/run_all.py --only phase1
    python experiments/run_all.py --force --only figures

Stages run in dependency order; each writes a probe file so an interrupted run
can resume without recomputing finished phases.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
PY = sys.executable

STAGES = [
    ("phase0", "phase0_audit.py", ["data/manifests/outer_folds.csv", "results/phase0/audit.json"], []),
    ("phase1", "phase1_text_ablation.py", ["results/phase1/semantic_contribution.csv"], []),
    ("phase1b", "phase1b_text_similarity.py", ["results/phase1b/text_similarity_banks.csv"], []),
    ("phase1c", "phase1c_text_similarity_matrix.py", ["results/phase1c/block_similarity.csv"], []),
    ("phase1d", "phase1d_code_variants.py", ["results/phase1d/code_geometry_effect.csv"], []),
    ("phase2", "phase2_alignment.py", ["results/phase2/runs.csv"], []),
    ("phase3", "phase3_hard_negative.py", ["results/phase3/runs.csv"], []),
    ("phase4", "phase4_consistency.py", ["results/phase4/runs.csv"], []),
    ("phase5", "phase5_refinement.py", ["results/phase5/refinement_runs.csv"], []),
    ("phase6", "phase6_data_efficiency.py", ["results/phase6/data_efficiency_curve.csv"], []),
    ("predictions", "regenerate_predictions.py", ["results/phase8/predictions"], []),
    ("phase9", "phase9_statistics.py", ["results/phase9/contrasts.csv"], []),
    ("phase8", "phase8_ablation.py", ["results/phase8/ablation_table.csv"], []),
    ("phase7", "phase7_robustness.py", ["results/phase7/strata_metrics.csv"], []),
    ("figures", "../src/visualization/paper_figures.py", ["figures/Paper_Figures/Fig8_Ablation.png"], []),
    ("reports", "write_reports.py", ["reports/Research_Conclusions.md"], []),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--skip", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for k, s, probes, _ in STAGES:
            print(f"{k:12s} {s:34s} probes={probes}")
        return
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    log = []
    for key, script, probes, extra in STAGES:
        if args.only and key != args.only:
            continue
        if key in skip:
            print(f"[skip]   {key}")
            continue
        if not args.force and all((ROOT / p).exists() for p in probes):
            print(f"[cached] {key}")
            log.append(f"{key}: cached")
            continue
        cmd = [PY, str(EXP / script), *extra]
        print(f"[run ]   {key}: {script}", flush=True)
        t0 = time.perf_counter()
        rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
        log.append(f"{key}: exit={rc} {time.perf_counter()-t0:.1f}s")
        if rc != 0:
            print(f"[FAIL]   {key} (exit {rc})")
            (ROOT / "reports/run_all.log").write_text("\n".join(log), encoding="utf-8")
            raise SystemExit(rc)
    (ROOT / "reports/run_all.log").write_text("\n".join(log), encoding="utf-8")
    print("RUN_ALL_OK")


if __name__ == "__main__":
    main()
