"""AuroraAlign-SP end-to-end runner (resumable).

    python experiments/run_all.py            # run every stage whose outputs are missing
    python experiments/run_all.py --list
    python experiments/run_all.py --only phase0d --force

Phase 0 (this round): inventory -> text collapse -> image collapse -> collapse
dynamics -> audit report.  Phases 1-3 (baselines, TSRP, text-conditioned
localisation) are appended here as they are implemented.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
PY = sys.executable

STAGES = [
    ("phase0a", "phase0a_inventory.py", ["results/phase0/inventory.json"], []),
    ("phase0b", "phase0b_text_collapse.py", ["results/phase0/text_similarity_before_after.csv"], []),
    ("phase0c", "phase0c_image_collapse.py", ["results/phase0/image_similarity_before_after.csv"], []),
    ("phase0d", "phase0d_epoch_dynamics.py", ["results/phase0/epoch_collapse_dynamics.csv"], []),
    ("phase1", "phase1_baselines.py", ["results/phase1/summary.csv"],
     ["--seeds", "0,1", "--device", "cuda"]),
    ("phase2", "phase2_preservation.py", ["results/phase2/structure_tradeoff.csv"],
     ["--seeds", "0", "--device", "cuda"]),
    ("phase3", "phase3_text_grounding.py", ["results/phase3/text_conditioned_localization.csv"],
     ["--folds", "0,1,2,3,4", "--device", "cuda"]),
    ("phase6", "phase6_retrieval.py", ["results/phase6/retrieval_summary.csv"],
     ["--folds", "0,1,2,3,4", "--device", "cuda"]),
    ("phase4", "phase4_joint_analysis.py", ["results/phase4/joint_correlations.csv"], []),
    ("report0", "write_report_phase0.py", ["reports/phase0_representation_audit.md"], []),
    ("figures", "make_figures.py", ["figures/Paper_Figures/Fig11_JointAnalysis.png"], []),
    ("reports", "write_reports.py", ["reports/Research_Conclusions.md"], []),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--skip", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--device", default=None, help="cpu | cuda (sets AURORA_DEVICE)")
    args = ap.parse_args()
    if args.device:
        os.environ["AURORA_DEVICE"] = args.device
    if args.list:
        for k, s, probes, _ in STAGES:
            print(f"{k:10s} {s:34s} probes={probes}")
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
        print(f"[run ]   {key}: {script}", flush=True)
        t0 = time.perf_counter()
        rc = subprocess.run([PY, str(EXP / script), *extra], cwd=str(ROOT)).returncode
        log.append(f"{key}: exit={rc} {time.perf_counter()-t0:.1f}s")
        if rc != 0:
            print(f"[FAIL]   {key} (exit {rc})")
            (ROOT / "reports/run_all.log").write_text("\n".join(log), encoding="utf-8")
            raise SystemExit(rc)
    (ROOT / "reports/run_all.log").write_text("\n".join(log), encoding="utf-8")
    print("RUN_ALL_OK")


if __name__ == "__main__":
    main()
