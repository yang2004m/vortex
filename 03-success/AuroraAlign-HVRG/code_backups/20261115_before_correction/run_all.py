"""Run the HVRG pipeline (resumable)."""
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
    ("phase0", ["phase0_audit.py"], ["results/phase0/audit.json"]),
    ("phase1", ["phase1_candidate_coverage.py"], ["results/phase1/selection.json"]),
    ("global", ["phase2_generate_global.py"], ["data/global_captions/global_captions.csv"]),
    ("patch", ["phase3_generate_patch.py"], ["data/patch_captions/patch_captions.csv"]),
    ("embed", ["phase5_embed_captions.py"], ["data/caption_embeddings/meta.json"]),
    ("quality", ["phase4_caption_quality.py"], ["results/phase4/summary.json"]),
    ("alignment", ["phase5_embedding_alignment.py"], ["results/phase5/summary.json"]),
    ("rerank", ["phase6_frozen_reranking.py"], ["results/phase6/reranking_summary.csv"]),
    ("gate", ["phase7_reliability_fusion.py"], ["results/phase7/summary.json"]),
    ("figures", ["make_figures.py"], ["figures/F1_architecture.png"]),
    ("reports", ["write_reports.py"], ["reports/FINAL_RESEARCH_CONCLUSIONS_中文.md"]),
]


def done(step):
    return all((ROOT / o).exists() for o in step[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--from", dest="start", default=None)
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
            print(f"{s[0]:10s} {' '.join(s[1]):40s} done={done(s)}")
        return
    for name, cmd, outs in steps:
        if done((name, cmd, outs)) and not args.force:
            print(f"skip {name} (done)")
            continue
        t0 = time.time()
        env = dict(os.environ)
        env.setdefault("PYTHONHASHSEED", "0")
        print(f"\n=== {name} ===", flush=True)
        rc = subprocess.call([PY, str(EXP / cmd[0])] + cmd[1:], cwd=str(ROOT), env=env)
        print(f"=== {name}: exit={rc} ({time.time() - t0:.0f}s) ===", flush=True)
        if rc != 0:
            raise SystemExit(1)
    print("\nALL_OK")


if __name__ == "__main__":
    main()
