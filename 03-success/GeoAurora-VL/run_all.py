"""End-to-end runner for GeoAurora-VL (resumable).

    python run_all.py              # run every stage whose outputs are missing
    python run_all.py --list       # show stages
    python run_all.py --only fusion
    python run_all.py --force      # recompute everything (needs GPU for encoding)

Stage order follows the task book: audit → geometry → validity → fusion →
proposals → end-to-end → ablations → figures.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXP = ROOT / "experiments"
PY = sys.executable

STAGES = [
    ("audit", "phase0_baselines.py", ["reports/Baseline_Audit_Report.md",
                                      "data/splits/data_split.csv",
                                      "results/phase0/baseline_metrics.csv"], []),
    ("geometry_regions", "phase1_geometry.py",
     ["results/phase1_geometry/geometry_features_regions.csv"], ["--sets", "regions"]),
    ("geometry_windows", "phase1_geometry.py",
     ["results/phase1_geometry/geometry_features_medium.csv",
      "results/phase1_geometry/geometry_features_large.csv"], ["--sets", "medium,large"]),
    ("geometry_small", "phase1_geometry.py",
     ["results/phase1_geometry/geometry_features_small.csv"], ["--sets", "small"]),
    ("validity", "phase2_validity.py",
     ["reports/Geometry_Feature_Report.md"], []),
    ("fusion", "phase3_fusion.py",
     ["results/phase3_fusion/fusion_ablation.csv"], ["--scale", "medium"]),
    ("confound", "phase3b_confound.py",
     ["results/phase3_fusion/confound_controls.csv"], []),
    ("proposals", "phase4_proposals.py",
     ["results/phase4_proposals/summary.csv"], []),
    ("proposal_embed", "semantic/encode_proposals.py",
     ["results/phase4_proposals/proposal_embeddings.npy"], []),
    ("proposal_geometry", "geometry/extract_proposals.py",
     ["results/phase4_proposals/proposal_geometry_s0.csv",
      "results/phase4_proposals/proposal_geometry_s1.csv",
      "results/phase4_proposals/proposal_geometry_s2.csv"], ["--shard", "0", "--nshards", "1"]),
    ("endtoend", "phase5_endtoend.py",
     ["results/phase5_refinement/endtoend_metrics.csv"], []),
    ("ablations", "phase6_ablations.py",
     ["results/ablations/A1_feature_groups.csv"], []),
    ("figures", "make_figures.py",
     ["figures/Paper_Figures/Figure7_Main_Comparison.png"], []),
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
            print(f"{key:20s} {script:32s} probes={len(probes)} {' '.join(extra)}")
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
        cmd = [PY, str(ROOT / "src" / script), *extra] if "/" in script else [PY, str(EXP / script), *extra]
        print(f"[run ]   {key}: {' '.join(cmd[1:])}", flush=True)
        t0 = time.perf_counter()
        rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
        log_lines.append(f"{key}: exit={rc} {time.perf_counter() - t0:.1f}s")
        if rc != 0:
            print(f"[FAIL]   {key} (exit {rc})")
            (ROOT / "reports/run_all.log").write_text("\n".join(log_lines), encoding="utf-8")
            raise SystemExit(rc)
    (ROOT / "reports/run_all.log").write_text("\n".join(log_lines), encoding="utf-8")
    print("RUN_ALL_OK")


if __name__ == "__main__":
    main()
