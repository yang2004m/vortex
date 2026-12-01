"""GeoAurora-VL v2 end-to-end runner (resumable).

    python run_all.py            # run every stage whose outputs are missing
    python run_all.py --list
    python run_all.py --only training
    python run_all.py --force

Order: data audit → regions → encoders → training → comparison → box search →
statistics → reliability → ablations → figures → reports.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXP = ROOT / "experiments"
SRC = ROOT / "src"
PY = sys.executable

STAGES = [
    ("data_audit", EXP / "phase1_data_check.py",
     ["reports/V2_Data_Audit.md"], []),
    ("regions", EXP / "phase2_samples.py", ["data/regions/regions.csv"], []),
    ("encode_negatives", SRC / "data/encode_negatives.py",
     ["data/embeddings/neg_windows_medium_index.csv"], []),
    ("encode_augment", SRC / "data/encode_augment.py",
     ["data/embeddings/aug_views.npy"], []),
    ("window_pixels", SRC / "data/window_pixels.py",
     ["data/embeddings/window_pixels.npz"], []),
    ("training", EXP / "phase3_train.py", ["results/phase3_training/training_report.csv"], []),
    ("comparison", EXP / "phase8_compare.py", ["results/phase8_compare/comparison.csv"], []),
    ("boxsearch", EXP / "phase8_boxsearch.py", ["results/phase8_compare/comparison_boxsearch.csv"], []),
    ("stats", EXP / "phase8_stats.py", ["results/phase8_compare/paired_stats.csv"], []),
    ("reliability", EXP / "phase9_reliability.py", ["results/phase9_reliability/cv_summary.csv"], []),
    ("ablations", EXP / "phase_ablation.py", ["results/ablations/ablation_runs.csv"], []),
    ("figures", EXP / "make_figures_v2.py", ["figures/Paper_Figures/V2_Fig7_Reliability.png"], []),
    ("reports", EXP / "write_v2_reports.py", ["reports/V2_Research_Conclusions.md"], []),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--skip", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for key, script, probes, extra in STAGES:
            print(f"{key:20s} {script.name:28s} probes={probes}")
        return
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    log_lines = []
    for key, script, probes, extra in STAGES:
        if args.only and key != args.only:
            continue
        if key in skip:
            print(f"[skip]   {key}")
            continue
        if not args.force and all((ROOT / p).exists() for p in probes):
            print(f"[cached] {key}")
            log_lines.append(f"{key}: cached")
            continue
        cmd = [PY, str((ROOT / script) if not Path(script).is_absolute() else script), *extra]
        print(f"[run ]   {key}: {Path(cmd[1]).name} {' '.join(extra)}", flush=True)
        t0 = time.perf_counter()
        rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
        log_lines.append(f"{key}: exit={rc} {time.perf_counter()-t0:.1f}s")
        if rc != 0:
            print(f"[FAIL]   {key} (exit {rc})")
            (ROOT / "reports/run_all.log").write_text("\n".join(log_lines), encoding="utf-8")
            raise SystemExit(rc)
    (ROOT / "reports/run_all.log").write_text("\n".join(log_lines), encoding="utf-8")
    print("RUN_ALL_OK")


if __name__ == "__main__":
    main()

