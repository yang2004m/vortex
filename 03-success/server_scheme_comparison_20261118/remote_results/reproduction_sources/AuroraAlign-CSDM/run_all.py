"""Run the full AuroraAlign-CSDM pipeline (resumable).

    python run_all.py --list
    python run_all.py
    python run_all.py --from phase3
    python run_all.py --only phase0 encode phase1 phase2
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
    ("phase0", ["phase0_audit.py"], ["reports/phase0_audit.md"]),
    ("encode", ["encode_embeddings.py"], ["data/embeddings/region_emb.npz"]),
    ("phase1", ["phase1_spectral_analysis.py"], ["results/phase1/spectral_summary.json"]),
    ("phase2", ["phase2_projection_diagnostic.py"], ["results/phase2/summary.json"]),
    ("phase0b", ["phase0b_baselines.py"], ["reports/baseline_reproduction.md"]),
    ("phase3", ["phase3_mapping_pilot.py"], ["results/phase3/pilot_checks.json"]),
    ("phase4_g1", ["phase4_full_cv.py", "--group", "g1"], ["results/phase4/runs_g1.csv"]),
    ("phase4_g2", ["phase4_full_cv.py", "--group", "g2"], ["results/phase4/runs_g2.csv"]),
    ("phase4_g3", ["phase4_full_cv.py", "--group", "g3"], ["results/phase4/runs_g3.csv"]),
    ("phase4_g4", ["phase4_full_cv.py", "--group", "g4"], ["results/phase4/runs_g4.csv"]),
    ("phase5", ["phase5_mechanism_analysis.py"], ["results/phase5/summary.json"]),
    ("phase6", ["phase6_text_conditioned.py"], ["results/phase6/summary.json"]),
    ("phase7", ["phase7_stats.py"], ["results/phase7/gates.json"]),
    ("figures", ["make_figures.py"], ["figures/F10_cases.png"]),
    ("reports", ["write_reports.py"], ["reports/FINAL_RESEARCH_CONCLUSIONS_中文.md"]),
]


def done(step):
    return all((ROOT / o).exists() for o in step[2])


def run(step):
    name, cmd, _ = step
    t0 = time.time()
    print(f"\n=== {name}: {' '.join(cmd)} ===", flush=True)
    env = dict(os.environ)
    env.setdefault("CSDM_TORCH_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    rc = subprocess.call([PY, str(EXP / cmd[0])] + cmd[1:], cwd=str(ROOT), env=env)
    print(f"=== {name}: exit={rc} ({time.time() - t0:.0f}s) ===", flush=True)
    return rc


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
            print(f"{s[0]:12s} {' '.join(s[1]):50s} done={done(s)}")
        return
    for s in steps:
        if done(s) and not args.force:
            print(f"skip {s[0]} (done)")
            continue
        rc = run(s)
        if rc != 0:
            print(f"STOP: {s[0]} failed ({rc})")
            raise SystemExit(1)
    print("\nALL_OK")


if __name__ == "__main__":
    main()
