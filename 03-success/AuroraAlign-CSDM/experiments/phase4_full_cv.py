"""Phase 4 — full 5-fold CV of the CSDM ablation (parallelisable by group).

Groups
    g1: D0, D1, D2, D3
    g2: D4, D5, D6, D7
    g3: D7s, D8, D2_region, D2_sel
    g4: D2_rand, D2_joint, D2i, D2t

Each group writes its own runs_<tag>.csv / hparam_<tag>.csv and its own
predictions, so groups can run concurrently in separate processes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csdm_utils.common import P, ensure_dirs, load_config, logger  # noqa: E402
from data.bundle import load_bundle  # noqa: E402
from evaluation.localize import EvalCache  # noqa: E402
from training.cv import run_cv  # noqa: E402

OUT = ROOT / "results" / "phase4"
GROUPS = {
    "g1": ["D0", "D1", "D2", "D3"],
    "g2": ["D4", "D5", "D6", "D7"],
    "g3": ["D7s", "D8", "D2_region", "D2_sel"],
    "g4": ["D2_rand", "D2_joint", "D2i", "D2t"],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=False, choices=list(GROUPS), default=None)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--sel-epochs", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--no-predictions", action="store_true")
    args = ap.parse_args()
    methods = args.methods or GROUPS.get(args.group or "", [])
    if not methods:
        raise SystemExit("no methods")
    tag = args.tag or args.group or "custom"
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger(f"phase4_{tag}", p["out_reports"])
    cfg = load_config("training")
    log.info("group %s: %s | folds %s | seeds %s", tag, methods, args.folds, args.seeds)
    data = load_bundle(with_candidates=True)
    cache = EvalCache(data, load_config("evaluation"))
    runs = run_cv(data, methods, folds=args.folds, seeds=args.seeds, cache=cache,
                  out_dir=OUT, ckpt_dir=p["out_ckpt"] / "full", tag=tag,
                  epochs=args.epochs or int(cfg["train"]["epochs"]),
                  sel_epochs=args.sel_epochs,
                  eval_every=int(cfg["train"]["eval_every"]),
                  save_predictions=not args.no_predictions, save_history=True, log=log)
    log.info("done: %d runs", len(runs))
    print(f"PHASE4_OK {tag} {len(runs)}")


if __name__ == "__main__":
    main()
