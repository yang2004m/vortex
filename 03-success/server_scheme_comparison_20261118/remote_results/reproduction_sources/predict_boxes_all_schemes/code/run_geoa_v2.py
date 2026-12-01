"""Unified top-5 box inference for **GeoAurora-VL-v2** (scheme id `GeoAurora-VL-v2`).

The scheme = frozen Qwen3-VL-Embedding-2B + a light residual cross-modal adapter
(`src/models/adapter.py`).  Score per window = s_pos - s_neg, where s_pos/s_neg are
the (temperature-scaled) smooth-max similarities to the positive / negative
morphology-text banks (`T1_balanced`, 24 + 24 texts); the adapter only re-projects
the frozen 2048-d window embedding and the frozen text embeddings.

What this script does
---------------------
1. `--do check`  numeric reproduction of `results/phase8_compare/test_predictions.csv`
   (method `adapted` = E3_dual_hard seed 1, `base` = frozen prototype score) on the
   folder's own test split, plus the folder's reported test metrics.
2. `--do oof`    Set A, out-of-fold: the same configuration (E3_dual_hard, seed 1) is
   retrained once per `outer_fold` (folds from AuroraAlign/data/manifests/outer_folds.csv,
   the split every scheme in `predict_boxes_all_schemes` uses) on all regions whose
   image is NOT in that fold, then used to score every window of the fold's images.
   This is necessary because the folder ships one canonical-split model per
   (config, seed) and no 5-fold checkpoints; retraining is cheap (CPU, ~12 s/model)
   and is exactly the protocol of `experiments/phase9_reliability.py`.
3. `--do setb`   Set B: mean of the five fold adapters' scores (contract §3), on the
   shared `data/setB_emb.npy` windows.
4. `--do write`  writes `preds/GeoAurora-VL-v2_A.csv` / `_B.csv` (contract §4).

CPU only: torch.set_num_threads(4), no CUDA.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

WORK = Path(r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/predict_boxes_all_schemes")
V2 = Path(r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/GeoAurora-VL-v2")
V1 = Path(r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/GeoAurora-VL")
CACHE = WORK / "cache"
SCHEME = "GeoAurora-VL-v2"

sys.path.insert(0, str(WORK / "code"))
sys.path.insert(0, str(V2 / "src"))
sys.path.insert(0, str(V1 / "src"))

import common_io as cio  # noqa: E402

from v2common import load_config, load_text_bank  # noqa: E402
from eval.localize import adapter_scorer, base_proto_scorer, load_candidates, rank_image  # noqa: E402
from train.pipeline import CONFIGS, RunConfig, load_aug_views, load_model, load_region_embeddings, train_adapter  # noqa: E402

torch.set_num_threads(4)

CONFIG = "E3_dual_hard"      # selected on the validation split (see notes)
SEED = 1                     # the checkpoint behind results/phase8_compare/test_predictions.csv


# --------------------------------------------------------------------------- #
def _gt() -> dict:
    return {k: [v] for k, v in cio.gt_boxes().items()}


def _rank(table, image_id, scores_all, topk=5, iou=0.3):
    """v2's own ranking (identical to common_io.topk_boxes; asserted in `check`)."""
    return rank_image(table, image_id, scores_all, topk=topk, nms_iou=iou)


# --------------------------------------------------------------------------- #
def do_check() -> dict:
    """Reproduce results/phase8_compare/test_predictions.csv and comparison.csv."""
    cfg = load_config()
    gt = _gt()
    split = pd.read_csv(cfg["paths"]["v1_splits"])
    smap = dict(zip(split["image_id"], split["split"]))
    t_pos, t_neg = load_text_bank(cfg, cfg["text"]["pos_bank"])
    table = load_candidates(cfg, smap)
    model, _ = load_model(V2 / "results/phase3_training" / f"{CONFIG}_seed{SEED}.pt")
    fn_ad = adapter_scorer(model, t_pos, t_neg)
    fn_base = base_proto_scorer(t_pos, t_neg)
    ref = pd.read_csv(V2 / "results/phase8_compare/test_predictions.csv")

    out = {"config": CONFIG, "seed": SEED,
           "n_candidate_windows": int(len(table.idx)),
           "n_candidate_images": int(table.idx["image_id"].nunique())}
    for name, fn in (("base", fn_base), ("adapted", fn_ad)):
        sc = fn(table.emb)
        rows = []
        for image_id in table.idx[table.idx["split"] == "test"]["image_id"].unique():
            boxes, scores = _rank(table, image_id, sc)
            rows += [{"image_id": image_id, "rank": r, "xmin": b[0], "ymin": b[1],
                      "xmax": b[2], "ymax": b[3], "score": s}
                     for r, (b, s) in enumerate(zip(boxes, scores), 1)]
        mine = pd.DataFrame(rows)
        r = ref[ref.method == name].reset_index(drop=True)
        m = mine.merge(r, on=["image_id", "rank"], suffixes=("", "_ref"))
        dbox = np.abs(m[["xmin", "ymin", "xmax", "ymax"]].to_numpy()
                      - m[["xmin_ref", "ymin_ref", "xmax_ref", "ymax_ref"]].to_numpy()).max()
        dsc = np.abs(m["score"].to_numpy() - m["score_ref"].to_numpy())
        same_img = (len(m) == len(r)) and (m["image_id"].values == r["image_id"].values).all()
        # cross-check: v2's rank_image vs the shared post-processing
        nb = 0
        for image_id in table.idx[table.idx["split"] == "test"]["image_id"].unique():
            b1, s1 = _rank(table, image_id, sc)
            rows_i = table.rows_for(image_id)
            boxes = table.idx.iloc[rows_i][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
            b2, s2 = cio.topk_boxes(boxes, sc[rows_i])
            nb += int(b1 == b2 and np.allclose(s1, s2))
        out[name] = {"rows_mine": int(len(mine)), "rows_ref": int(len(r)),
                     "images": int(mine.image_id.nunique()) if len(mine) else 0,
                     "rank_alignment_ok": bool(same_img),
                     "max_abs_box_diff": float(dbox) if len(m) else None,
                     "max_abs_score_diff": float(dsc.max()) if len(m) else None,
                     "n_score_diff_lt_1e-3": int((dsc < 1e-3).sum()),
                     "n_images_identical_to_shared_topk": nb,
                     "method": name}
        # metrics on the folder's test split
        preds = {}
        for image_id in table.idx[table.idx["split"] == "test"]["image_id"].unique():
            preds[image_id] = _rank(table, image_id, sc)
        met = cio.localisation_metrics(preds, {k: v[0] for k, v in gt.items()})
        out[name]["metrics_test"] = met
    # the folder's own table for the same rows
    comp = pd.read_csv(V2 / "results/phase8_compare/comparison.csv")
    row = comp[(comp.method == CONFIG) & (comp.seed == SEED)].iloc[0].to_dict()
    out["folder_reported_test"] = {k: row[k] for k in
                                   ("recall@1_iou0.3", "recall@5_iou0.3", "recall@5_iou0.5",
                                    "mean_best_iou@5", "pointing@1", "image_fpr")}
    return out


# --------------------------------------------------------------------------- #
def train_fold_models() -> list:
    """Train CONFIG/SEED once per outer_fold (train = all other folds)."""
    cfg = load_config()
    regions, emb = load_region_embeddings(cfg)
    aug_idx, aug_emb = load_aug_views(cfg)
    t_pos, t_neg = load_text_bank(cfg, cfg["text"]["pos_bank"])
    fmap = cio.folds()
    regions["outer_fold"] = regions["image_id"].map(fmap).astype(int)
    models, info = [], []
    for f in range(5):
        mask = (regions["outer_fold"] != f).to_numpy()
        run = RunConfig(name=CONFIG, seed=SEED, epochs=cfg["train"]["epochs"], lr=cfg["train"]["lr"],
                        hidden=cfg["adapter"]["hidden"], dropout=cfg["adapter"]["dropout"],
                        consistency_weight=cfg["train"]["consistency_weight"],
                        geometry_weight=cfg["train"]["geometry_weight"],
                        hard_weight=cfg["train"]["hard_negative_weight"],
                        batch_images=cfg["train"]["batch_images"], **CONFIGS[CONFIG])
        model, run_info = train_adapter(cfg, run, regions, emb, aug_idx, aug_emb, mask, t_pos, t_neg)
        model.eval()   # inference mode: dropout off (identical to load_model(), which the
                       # folder's own predictions use; without this the scores are stochastic)
        torch.save({"state_dict": model.state_dict(), "run": run_info["config"]},
                   CACHE / f"v2_{CONFIG}_seed{SEED}_outerfold{f}.pt")
        models.append(model)
        info.append({"fold": f, "n_train_regions": run_info["n_train_regions"],
                     "n_train_images": run_info["n_train_images"],
                     "train_seconds": run_info["train_seconds"]})
        print(f"  fold {f}: {run_info['n_train_regions']} regions / "
              f"{run_info['n_train_images']} images, {run_info['train_seconds']:.1f}s", flush=True)
    return models


def do_oof(train_models=True) -> dict:
    """Set A out-of-fold predictions over the 354 shared images."""
    cfg = load_config()
    gt = _gt()
    fmap = cio.folds()
    t_pos, t_neg = load_text_bank(cfg, cfg["text"]["pos_bank"])
    table = load_candidates(cfg, {k: f"fold{v}" for k, v in fmap.items()})
    table.idx["fold"] = table.idx["image_id"].map(fmap).astype(int)

    if train_models:
        models = train_fold_models()
    else:
        models = []
        for f in range(5):
            m, _ = load_model(CACHE / f"v2_{CONFIG}_seed{SEED}_outerfold{f}.pt")
            models.append(m)

    fns = [adapter_scorer(m, t_pos, t_neg) for m in models]
    preds, scores_by_fold = {}, {}
    for f, fn in enumerate(fns):
        sc = fn(table.emb)
        for image_id in table.idx[table.idx["fold"] == f]["image_id"].unique():
            preds[image_id] = _rank(table, image_id, sc)
            scores_by_fold[image_id] = sc[table.rows_for(image_id)]
    met = cio.localisation_metrics(preds, {k: v[0] for k, v in gt.items()})
    # fold-wise recall@5 for transparency
    per_fold = {}
    for f in range(5):
        sub = {i: p for i, p in preds.items() if fmap.get(i) == f}
        per_fold[f] = cio.localisation_metrics(sub, {k: v[0] for k, v in gt.items()})
    return {"config": CONFIG, "seed": SEED, "protocol": "outer_fold OOF (5 retrained adapters)",
            "n_images": len(preds), "metrics_setA_oof": met, "metrics_per_fold": per_fold,
            "preds": preds, "folds": fmap}


def do_setb() -> dict:
    """Set B: mean score of the five fold adapters on the shared encoded windows."""
    emb = np.load(WORK / "data" / "setB_emb.npy").astype(np.float32)
    idx = pd.read_csv(WORK / "data" / "setB_windows_index.csv")
    idx["image_id"] = idx["image_id"].astype(str)
    emb = cio.l2(emb)
    rows = {k: g.index.to_numpy() for k, g in idx.groupby("image_id")}
    boxes = {k: g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float) for k, g in idx.groupby("image_id")}
    cfg = load_config()
    t_pos, t_neg = load_text_bank(cfg, cfg["text"]["pos_bank"])
    scs = []
    for f in range(5):
        model, _ = load_model(CACHE / f"v2_{CONFIG}_seed{SEED}_outerfold{f}.pt")
        scs.append(adapter_scorer(model, t_pos, t_neg)(emb))
    score = np.mean(scs, axis=0)
    preds = {}
    for image_id, r in rows.items():
        preds[image_id] = cio.topk_boxes(boxes[image_id], score[r])
    return {"n_images": len(preds), "n_windows": int(len(idx)),
            "protocol": "mean of 5 outer-fold adapters", "preds": preds}


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--do", default="all",
                    choices=["check", "oof", "setb", "all", "write"])
    ap.add_argument("--reuse-fold-models", action="store_true")
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    report = {}

    if args.do in ("check", "all"):
        print("[1] numeric reproduction of test_predictions.csv", flush=True)
        report["check"] = do_check()
        print(json.dumps(report["check"], indent=2, default=float), flush=True)

    if args.do in ("oof", "all", "write"):
        print("[2] Set A out-of-fold", flush=True)
        oof = do_oof(train_models=not args.reuse_fold_models)
        report["oof"] = {k: v for k, v in oof.items() if k != "preds"}
        print(json.dumps(report["oof"], indent=2, default=float), flush=True)
        cio.write_predictions(SCHEME, "A", oof["preds"], fold_of=oof["folds"], seed=SEED,
                              path=WORK / "preds" / f"{SCHEME}_A.csv")
        print("wrote", WORK / "preds" / f"{SCHEME}_A.csv", flush=True)

    if args.do in ("setb", "all", "write"):
        print("[3] Set B", flush=True)
        sb = do_setb()
        report["setb"] = {k: v for k, v in sb.items() if k != "preds"}
        print(json.dumps(report["setb"], indent=2, default=float), flush=True)
        cio.write_predictions(SCHEME, "B", sb["preds"], fold_of=None, seed=SEED,
                              path=WORK / "preds" / f"{SCHEME}_B.csv")
        print("wrote", WORK / "preds" / f"{SCHEME}_B.csv", flush=True)

    if report:
        CACHE.mkdir(parents=True, exist_ok=True)
        (CACHE / "v2_run_report.json").write_text(
            json.dumps(report, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
