"""Wait for patch captions, then run embeddings, audits, re-ranking and reports."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
STEPS = [
    "phase5_embed_captions.py",
    "phase4_caption_quality.py",
    "phase5_embedding_alignment.py",
    "phase6_frozen_reranking.py",
    "phase7_reliability_fusion.py",
    "make_figures.py",
    "write_reports.py",
]


def main():
    target = ROOT / "data/patch_captions/patch_captions.csv"
    while not target.exists():
        time.sleep(10)
    while True:
        try:
            import pandas as pd
            d = pd.read_csv(target)
            if len(d) >= 2000:
                break
        except Exception:
            pass
        time.sleep(10)
    for s in STEPS:
        print(f"=== {s} ===", flush=True)
        rc = subprocess.call([PY, str(ROOT / "experiments" / s)], cwd=str(ROOT))
        print(f"=== {s}: exit={rc} ===", flush=True)
        if rc != 0:
            break
    print("DOWNSTREAM_DONE")


if __name__ == "__main__":
    main()
