"""Regenerate per-image predictions for every saved checkpoint (no retraining).

Needed because Phase 9 pairs methods image-by-image, and early sweeps only wrote
predictions for their first (fold, seed).

Usage: python experiments/regenerate_predictions.py --phases phase1 phase2 phase3 phase8
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from align_pipeline import AlignSpec, DataHub, save_predictions  # noqa: E402
from core import all_cfg, logger, paths  # noqa: E402
from models.dual_adapter import DualAdapter  # noqa: E402
from models.prototype_head import LearnablePrototypes  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", nargs="*", default=["phase1", "phase1_a", "phase1_b", "phase1_c",
                                                    "phase2", "phase3", "phase4", "phase6", "phase8"])
    args = ap.parse_args()
    cfg = all_cfg()
    log = logger("regenerate_predictions", paths(cfg)["reports"])
    hub = DataHub(cfg)
    for phase in args.phases:
        ck = paths(cfg)["checkpoints"] / phase
        if not ck.exists():
            continue
        out = paths(cfg)["results"] / phase / "predictions"
        out.mkdir(parents=True, exist_ok=True)
        for f in sorted(ck.glob("*.pt")):
            stem = f.stem            # <config>_f<fold>_s<seed>
            try:
                base, fold_s, seed_s = stem.rsplit("_", 2)
                fold = int(fold_s.lstrip("f"))
                seed = int(seed_s.lstrip("s"))
            except Exception:
                continue
            ckpt = torch.load(f, map_location="cpu", weights_only=False)
            spec_d = ckpt["spec"]
            spec = AlignSpec(**{k: v for k, v in spec_d.items() if k in AlignSpec.__dataclass_fields__})
            model = DualAdapter(dim=2048, hidden=spec.hidden, dropout=spec.dropout,
                                image_side=spec.adapter in ("dual", "image"),
                                text_side=spec.adapter in ("dual", "text"),
                                learnable_temperature=("logit_scale" in ckpt["state_dict"]))
            missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
            if missing or unexpected:
                log.warning("%s: missing=%s unexpected=%s", stem, missing[:3], unexpected[:3])
            model.eval()
            proto = None
            if spec.codes == "learnable" and ckpt.get("proto") is not None:
                proto = LearnablePrototypes(2048, k=12, seed=spec.seed)
                proto.load_state_dict(ckpt["proto"])
                proto.eval()
            tp, tn = hub.codes(spec)
            bundle = {"kind": "model", "model": model, "proto": proto,
                      "codes": (torch.tensor(tp), torch.tensor(tn))}
            safe = spec.name.replace(":", "-").replace("/", "-")
            target = out / f"{safe}_f{fold}_s{seed}.csv"
            save_predictions(hub, bundle, fold, target)
        log.info("%s: %d prediction files", phase, len(list(out.glob('*.csv'))))
    print("REGENERATE_OK")


if __name__ == "__main__":
    main()


