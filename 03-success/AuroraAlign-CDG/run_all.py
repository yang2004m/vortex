"""Run the AuroraAlign-CDG pipeline (resumable).

    python run_all.py --list
    python run_all.py
    python run_all.py --from phase2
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
    ("phase0", ["phase0_audit.py"], ["reports/phase0_data_audit.md"]),
    ("phase0b", ["phase0b_baselines.py"], ["results/phase0b/runs.csv"]),
    ("phase1", ["phase1_oracle.py"], ["results/phase1/summary.json"]),
    ("phase2", ["phase2_frozen_differential.py"], ["results/phase2/method_aggregate.csv"]),
    ("phase3", ["phase3_reference_study.py"], ["results/phase3/summary.json"]),
    ("phase7", ["phase7_mechanism_analysis.py"], ["results/phase7/mechanism_summary.json"]),
    ("reports", ["write_reports.py"], ["reports/FINAL_RESEARCH_CONCLUSIONS_中文.md"]),
]


def done(step):
    return all((ROOT / o).exists() for o in step[2])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    steps = STEPS
    if args.only:
        steps = [s for s in STEPS if s[0] in set(args.only)]
    if args.start:
        names = [s[0] for s in STEPS]
        steps = steps[names.index(args.start):]
    if args.list:
        for s in STEPS:
            print(f"{s[0]:10s} {' '.join(s[1]):45s} done={done(s)}")
        return
    for name, cmd, _ in steps:
        if done((name, cmd, _)) and not args.force:
            print(f"skip {name} (done)")
            continue
        t0 = time.time()
        env = dict(os.environ)
        env.setdefault("CDG_TORCH_THREADS", "1")
        env.setdefault("OMP_NUM_THREADS", "1")
        print(f"\n=== {name} ===", flush=True)
        rc = subprocess.call([PY, str(EXP / cmd[0])] + cmd[1:], cwd=str(ROOT), env=env)
        print(f"=== {name}: exit={rc} ({time.time() - t0:.0f}s) ===", flush=True)
        if rc != 0:
            raise SystemExit(1)
    print("\nALL_OK")


if __name__ == "__main__":
    main()
