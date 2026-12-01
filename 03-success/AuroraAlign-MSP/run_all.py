"""Run the whole AuroraAlign-MSP pipeline (resumable, phase by phase).

    python run_all.py --list
    python run_all.py                 # everything that is not done yet
    python run_all.py --from phase4   # start at a phase
    python run_all.py --only phase0 phase1 phase2
    python run_all.py --skip-figures
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXP = ROOT / "experiments"
PY = sys.executable

STEPS = [
    ("phase0", ["phase0_audit.py"],
     ["data/manifests/region_manifest.csv"]),
    ("encode", ["encode_embeddings.py"],
     ["data/cached_embeddings/region_emb.npz", "data/cached_embeddings/text_emb.npy",
      "data/cached_embeddings/probe_emb.npy"]),
    ("phase1", ["phase1_pairing.py"],
     ["data/pair_matrices/pairing_p1.csv"]),
    ("phase2", ["phase2_frozen_diagnostics.py"],
     ["results/phase2/frozen_stats.json"]),
    ("reproduce", ["reproduce_baseline.py"],
     ["results/phase3/reproduction_old_bank_summary.json"]),
    ("phase3", ["phase3_pilot.py"],
     ["results/phase3/pilot_checks.json"]),
    ("phase4_g1", ["phase4_full_cv.py", "--group", "g1"],
     ["results/phase4/runs_g1.csv"]),
    ("phase4_g2", ["phase4_full_cv.py", "--group", "g2"],
     ["results/phase4/runs_g2.csv"]),
    ("phase4_g3", ["phase4_full_cv.py", "--group", "g3"],
     ["results/phase4/runs_g3.csv"]),
    ("phase5", ["phase5_semantic_tests.py"],
     ["results/phase5/phase5_stats.json"]),
    ("phase6", ["phase6_statistical_analysis.py"],
     ["results/phase6/statistics.json"]),
    ("figures", ["make_figures.py"],
     ["figures/Fig1_Framework.png"]),
    ("reports", ["write_reports.py"],
     ["reports/EXECUTIVE_SUMMARY_中文.md"]),
]


def done(step) -> bool:
    name, cmd, outputs = step
    return all((ROOT / o).exists() for o in outputs)


def run(step) -> int:
    name, cmd, _ = step
    t0 = time.time()
    print(f"\n=== {name}: {' '.join(cmd)} ===", flush=True)
    env = dict(os.environ)
    env.setdefault("MSP_TORCH_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    rc = subprocess.call([PY, str(EXP / cmd[0])] + cmd[1:], cwd=str(ROOT), env=env)
    print(f"=== {name}: exit={rc} ({time.time() - t0:.0f}s) ===", flush=True)
    return rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--skip-figures", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    steps = STEPS
    if args.only:
        steps = [s for s in STEPS if s[0] in set(args.only)]
    if args.start:
        names = [s[0] for s in STEPS]
        steps = steps[names.index(args.start):]
    if args.skip_figures:
        steps = [s for s in steps if s[0] != "figures"]
    if args.list:
        for s in STEPS:
            print(f"{s[0]:12s} {' '.join(s[1]):45s} done={done(s)}")
        return
    failed = []
    for s in steps:
        if done(s) and not args.force:
            print(f"skip {s[0]} (already done)")
            continue
        rc = run(s)
        if rc != 0:
            failed.append(s[0])
            print(f"STOP: {s[0]} failed with {rc}")
            break
    if failed:
        raise SystemExit(1)
    print("\nALL_OK")


if __name__ == "__main__":
    main()
