"""End-to-end runner for the aurora Qwen3-VL-Embedding study.

Every stage is an independent CLI script; this runner only orders them,
logs timings and skips stages whose outputs already exist (resumable).

    python run_all.py                 # run everything that is missing
    python run_all.py --force         # recompute everything
    python run_all.py --only E3       # run a single stage (by key)
    python run_all.py --list          # list stages and their output probes
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

STAGES = [
    ("audit", "audit_data.py", ["reports/data_audit_report.md", "data/audit_stats.json"], []),
    ("texts", "encode_texts.py", ["embeddings/text/text_embeddings.npy", "data/texts/text_groups.json"], []),
    ("images", "encode_images.py", ["embeddings/full_images/pos_full.npy",
                                     "embeddings/target_crops/pos_crop_f1.0.npy",
                                     "embeddings/target_crops/pos_random_crop.npy"], []),
    ("patches", "generate_patches.py", ["embeddings/patches/patch_generation_meta.json"], ["--split", "both"]),
    ("similarity", "compute_similarity.py", ["results/E3_patch_localization/patch_scores_large.csv"], []),
    ("predictions", "generate_predictions.py", ["results/E3_patch_localization/predictions.csv"], []),
    ("eval_e1e2", "evaluate_classification.py", ["reports/table2_whole_image.md", "reports/table3_target_crop.md"], []),
    ("eval_e3e4", "evaluate_localization.py", ["reports/table4_localization.md"], []),
    ("stats", "statistical_analysis.py", ["reports/table5_ablation.md", "reports/table6_cost.md"], []),
    ("heatmaps", "generate_heatmaps.py", ["figures/patch_heatmaps"], ["--n", "12"]),
    ("figures", "make_figures.py", ["figures/paper_figures/figure1_framework.png"], []),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="run one stage key")
    ap.add_argument("--skip", default="", help="comma separated stage keys to skip")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        for key, script, probes, extra in STAGES:
            print(f"{key:12s} {script:28s} probes={probes}")
        return

    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    log_lines = []
    for key, script, probes, extra in STAGES:
        if args.only and key != args.only:
            continue
        if key in skip:
            print(f"[skip] {key}")
            continue
        done = all((ROOT / p).exists() for p in probes)
        if done and not args.force:
            print(f"[cached] {key}")
            log_lines.append(f"{key}: cached")
            continue
        cmd = [sys.executable, str(SRC / script), *extra]
        print(f"[run ] {key}: {script} {' '.join(extra)}", flush=True)
        t0 = time.perf_counter()
        res = subprocess.run(cmd, cwd=str(ROOT))
        dt = time.perf_counter() - t0
        log_lines.append(f"{key}: exit={res.returncode} {dt:.1f}s")
        if res.returncode != 0:
            print(f"[FAIL] {key} exit={res.returncode}")
            (ROOT / "reports").mkdir(exist_ok=True)
            (ROOT / "reports/run_all.log").write_text("\n".join(log_lines), encoding="utf-8")
            raise SystemExit(res.returncode)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/run_all.log").write_text("\n".join(log_lines), encoding="utf-8")
    print("RUN_ALL_OK")


if __name__ == "__main__":
    main()
