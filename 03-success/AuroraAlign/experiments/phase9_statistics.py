"""Phase 9 — statistical reliability with event-level resampling.

Statistical unit: observation date group (event proxy).  Images of the same
date are never split across the two sides of a paired test, and patches are
never treated as independent samples.

Key contrasts
    C1  frozen (A1)            vs AuroraAlign (A6)
    C2  visual classifier      vs dual adapter (A3)
    C3  minimal text (B2)      vs scientific text (A3)
    C4  visual refinement (B4) vs text-conditioned refinement (B5)
    C5  random codes (B0)      vs scientific text (A2)

Outputs
    results/phase9/contrasts.csv, per_image_outcomes.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from align_pipeline import DataHub  # noqa: E402
from core import all_cfg, logger, paths, save_csv  # noqa: E402
from evaluation.bootstrap import paired_event_bootstrap, sign_test  # noqa: E402
from evaluation.localization_metrics import iou  # noqa: E402

CONTRASTS = {
    "C1_frozen_vs_aurora": (("phase1", "P1_frozen_T0"), ("phase8", "A6")),
    "C2_visual_vs_dual": (("phase2", "P2_visual"), ("phase2", "P2_dual")),
    "C3_minimal_vs_scientific": (("phase1", "P1_train_T1"), ("phase2", "P2_dual")),
    "C5_random_vs_scientific": (("phase1", "P1_train_random-0"), ("phase2", "P2_image")),
    "C6_sci_vs_shuffled": (("phase1", "P1_train_T3"), ("phase2", "P2_dual")),
    "C7_preserve": (("phase2", "P2_dual"), ("phase2", "P2_dual_preserve")),
    "C4_hard_vs_none": (("phase3", "P3_none"), ("phase3", "P3_hard")),
}


def image_outcomes(phase: str, config: str, gt: dict, date_of: dict) -> pd.DataFrame:
    p = ROOT / "results" / phase / "predictions"
    files = sorted(p.glob(f"{config}_f*_s*.csv"))
    if not files:
        return pd.DataFrame()
    frames = []
    for f in files:
        d = pd.read_csv(f)
        if "seed" not in d.columns:
            # recover the seed from the file name: <config>_f<fold>_s<seed>.csv
            try:
                d["seed"] = int(f.stem.rsplit("_s", 1)[1])
            except Exception:
                d["seed"] = 0
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    rows = []
    for (fold, seed, image_id), g in df.groupby(["fold", "seed", "image_id"]):
        if image_id not in gt:
            rows.append({"fold": fold, "seed": seed, "image_id": image_id, "is_pos": 0,
                         "best_iou": np.nan, "event": date_of.get(image_id, image_id)})
            continue
        top = g.nsmallest(5, "rank")
        boxes = top[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        best = max(iou(b, gt[image_id][0]) for b in boxes)
        rows.append({"fold": fold, "seed": seed, "image_id": image_id, "is_pos": 1,
                     "best_iou": float(best), "event": date_of.get(image_id, image_id)})
    return pd.DataFrame(rows)


def main() -> None:
    cfg = all_cfg()
    log = logger("phase9", paths(cfg)["reports"])
    hub = DataHub(cfg)
    rows = []
    all_out = []
    for name, ((pa, ca), (pb, cb)) in CONTRASTS.items():
        a = image_outcomes(pa, ca, hub.gt, hub.date_of)
        b = image_outcomes(pb, cb, hub.gt, hub.date_of)
        if a.empty or b.empty:
            log.warning("%s: missing predictions (%s/%s)", name, ca, cb)
            continue
        m = a.merge(b, on=["fold", "seed", "image_id"], suffixes=("_a", "_b"))
        if "event" not in m.columns:
            m["event"] = m["image_id"].map(date_of) if (date_of := hub.date_of) else m["image_id"]
        m = m[(m.is_pos_a == 1)]
        m["diff"] = m["best_iou_b"] - m["best_iou_a"]
        # average over seeds within a fold, then over images inside an event
        per_event = m.groupby(["event"])["diff"].mean().to_dict()
        mean, lo, hi = paired_event_bootstrap(per_event)
        p_sign = sign_test(list(per_event.values()))
        rows.append({"contrast": name, "method_a": ca, "method_b": cb,
                     "n_events": len(per_event), "n_image_pairs": len(m),
                     "mean_iou_a": round(float(m.best_iou_a.mean()), 4),
                     "mean_iou_b": round(float(m.best_iou_b.mean()), 4),
                     "delta_iou": round(float(m["diff"].mean()), 4),
                     "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                     "sign_test_p": round(float(p_sign), 5),
                     "events_improved": int(sum(v > 0 for v in per_event.values())),
                     "events_degraded": int(sum(v < 0 for v in per_event.values()))})
        all_out.append(m.assign(contrast=name))
    df = pd.DataFrame(rows)
    save_csv(ROOT / "results/phase9/contrasts.csv", df.to_dict("records"))
    if all_out:
        save_csv(ROOT / "results/phase9/per_image_pairs.csv", pd.concat(all_out).to_dict("records"))
    log.info("\n%s", df.to_string(index=False) if len(df) else "no contrasts")
    print("PHASE9_OK")


if __name__ == "__main__":
    main()




