"""Phase 5c — candidate generation, NMS and final zero-shot localisation.

The search NEVER uses a ground-truth box: every candidate comes from the
sliding-window grid built in `generate_patches.py`.

For each image / pool (single scale or multi-scale) / strategy / scoring method
we rank the sliding-window candidates, apply NMS (IoU 0.3) and keep the top-K
(5) boxes.  The decision threshold is *selected on the validation split* in
`evaluate_localization.py`; it is not used to filter candidates here.

E4 context fusion:
    D_fusion(P) = alpha * D_local(P) + (1 - alpha) * D_context(P)
with alpha in {0, 0.25, 0.5, 0.75, 1}; alpha is selected on the validation
split by the evaluation script.

Outputs
    results/E3_patch_localization/predictions.csv
    results/E4_context/predictions_fusion.csv

Usage: python src/generate_predictions.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, nms, save_csv, setup_logging

SCALES = ["small", "medium", "large"]
STRATEGIES = ["T0", "T1", "T1_balanced", "T2", "T2_balanced", "T3", "T3_balanced"]
METHODS = {
    "A_pos_max": "pos_max_{st}",
    "B_contrastive_max": "D_max_{st}",
    "C_prototype": "D_proto_{st}",
    "B_contrastive_topk": "D_topk_{st}",
    "A_pos_topk": "pos_topk_{st}",
}
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def rank_and_nms(cands: pd.DataFrame, iou_thr: float, topk: int) -> list[dict]:
    if cands.empty:
        return []
    boxes = cands[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
    scores = cands["score"].to_numpy(float)
    keep = nms(boxes, scores, iou_thr)[:topk]
    out = []
    for r, i in enumerate(keep):
        row = cands.iloc[i]
        out.append({
            "rank": r + 1,
            "xmin": float(row["xmin"]), "ymin": float(row["ymin"]),
            "xmax": float(row["xmax"]), "ymax": float(row["ymax"]),
            "score": float(row["score"]), "scale": row["scale"],
            "best_matching_text_id": row.get("best_text_id", ""),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg["project"]["root"])
    log = setup_logging("generate_predictions", str(root / "reports"))
    res = Path(cfg["paths"]["res_root"])
    e3 = res / "E3_patch_localization"
    e4 = res / "E4_context"
    iou_thr = float(cfg["localization"]["nms_iou"])
    topk = int(cfg["localization"]["topk"])

    tables = {}
    for s in SCALES:
        p = e3 / f"patch_scores_{s}.csv"
        if not p.exists():
            log.warning("missing %s — scale %s skipped", p, s)
            continue
        df = pd.read_csv(p)
        tables[s] = df
    if not tables:
        raise SystemExit("no patch score tables found; run compute_similarity.py first")
    log.info("patch tables: %s", {k: len(v) for k, v in tables.items()})

    preds = []
    for st in STRATEGIES:
        for mname, template in METHODS.items():
            col = template.format(st=st)
            avail = [s for s in SCALES if s in tables and col in tables[s].columns
                     and f"best_text_id_{st}" in tables[s].columns]
            if not avail:
                continue
            allsc = pd.concat([tables[s].assign(scale=s) for s in avail], ignore_index=True)
            for pool in avail + ["multi"]:
                src = allsc[allsc["scale"] == pool] if pool != "multi" else allsc
                for image_id, grp in src.groupby("image_id"):
                    cand = pd.DataFrame({
                        "xmin": grp["xmin"].to_numpy(float), "ymin": grp["ymin"].to_numpy(float),
                        "xmax": grp["xmax"].to_numpy(float), "ymax": grp["ymax"].to_numpy(float),
                        "scale": grp["scale"].to_numpy(),
                        "score": grp[col].to_numpy(float),
                        "best_text_id": grp[f"best_text_id_{st}"].astype(str).to_numpy(),
                    })
                    for r in rank_and_nms(cand, iou_thr, topk):
                        preds.append({"image_id": image_id, "strategy": st, "method": mname,
                                      "pool": pool,
                                      "aggregation": "topk" if "topk" in mname else "max",
                                      **r})
    pred_df = pd.DataFrame(preds)
    save_csv(e3 / "predictions.csv", pred_df.to_dict("records"))
    log.info("predictions: %s rows, %d configs", pred_df.shape,
             pred_df.groupby(["strategy", "method", "pool"]).ngroups)

    # ------------------------------------------------------------------ E4 fusion
    fusion_rows = []
    for st in ["T3_balanced", "T1_balanced"]:
        for s in SCALES:
            cpath = e4 / f"context_scores_{s}.csv"
            if not cpath.exists():
                log.warning("missing %s; E4 skipped for scale %s", cpath, s)
                continue
            loc = tables[s]
            ctx = pd.read_csv(cpath)
            assert len(loc) == len(ctx)
            base = loc[["image_id", "patch_id", "scale", "xmin", "ymin", "xmax", "ymax",
                        f"D_max_{st}", f"best_text_id_{st}"]].copy()
            base.columns = ["image_id", "patch_id", "scale", "xmin", "ymin", "xmax", "ymax",
                            "d_local", "best_text_id"]
            base["d_context"] = ctx[f"ctx_D_max_{st}"].to_numpy(float)
            for a in ALPHAS:
                base["alpha"] = a
                base["score"] = a * base["d_local"] + (1 - a) * base["d_context"]
                base["strategy"] = st
                fusion_rows.append(base.copy())
    if fusion_rows:
        fus = pd.concat(fusion_rows, ignore_index=True)
        fpred = []
        for (st_, a, image_id), grp in fus.groupby(["strategy", "alpha", "image_id"]):
            cand = grp[["xmin", "ymin", "xmax", "ymax", "scale", "score", "best_text_id"]].copy()
            tag = "D0_fusion" if st_ == "T3_balanced" else "D1_fusion_v01"
            for r in rank_and_nms(cand, iou_thr, topk):
                fpred.append({"image_id": image_id, "alpha": a, "strategy": st_,
                              "method": f"{tag}_a{a}", "pool": "multi",
                              "aggregation": "max", **r})
        fdf = pd.DataFrame(fpred)
        save_csv(e4 / "predictions_fusion.csv", fdf.to_dict("records"))
        save_csv(e4 / "fusion_scores_long.csv", fus[["image_id", "patch_id", "scale", "strategy",
                                                     "alpha", "d_local", "d_context", "score"]]
                 .to_dict("records"))
        log.info("E4 fusion predictions: %s", fdf.shape)
    print("GENERATE_PREDICTIONS_OK")


if __name__ == "__main__":
    main()
