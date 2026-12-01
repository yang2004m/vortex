"""AuroraAlign-MSP -> unified top-5 box predictions (contract of ../CONTRACT.md).

Primary configuration
----------------------
``A7`` = *Selective Dual + Preservation* (SLVA image adapter + text adapter +
per-vector preservation loss, Match-only morphology pairing ``p1``).

Why A7 and not the nominally strongest A8 (see reports/AuroraAlign-MSP_notes.md):
  * ``configs/model.yaml`` defines SLVA as having a text side
    (``text_lr_mult``) and ``preservation.lambda_r`` -- that is exactly A7, and
    A7 is the only configuration that carries **both** components of the
    project's name (morphology-aware selective *vision-language* alignment);
  * ``reports/ablation_study.md`` says A8 (0.4710) is strongest but "它完全不使用文本",
    and A8-A7 = -0.0067 with CI [-0.0464, +0.0346] -> statistically the same;
  * A7 has the best R@5@0.3 (0.9664) of all 12 methods and the second lowest FPR.

Scoring (one line): frozen Qwen3-VL-Embedding-2B window vector z -> SLVA
``l2n(z + gamma * fc2(gelu(ln(fc1(z)))))`` (image side) and the same residual
adapter on the text side -> ``logsumexp(pos/tau) - logsumexp(neg/tau)`` per
window, tau = 0.07 (``src/training/scorer.py:57``), then IoU-0.3 NMS + top-5
(``src/data/candidates.py:topk_boxes`` == ``common_io.topk_boxes``).

Protocol
--------
Set A : out-of-fold, image with ``outer_fold == f`` is scored by
        ``checkpoints/full/A7/fold<f>_seed<seed>.pt`` only.
Set B : the five fold checkpoints (seed 0) are averaged per window
        (``np.mean([scorer_f(z) for f in 0..4], axis=0)``).

Usage
-----
    python run_msp.py --split A          # write preds/AuroraAlign-MSP_A.csv
    python run_msp.py --split B          # write preds/AuroraAlign-MSP_B.csv
    python run_msp.py --split A --check  # + numeric reproduction of the scheme's
                                         #   own predictions/topk_predictions.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

MSP_ROOT = Path(r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraAlign-MSP")
WORK = Path(r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/predict_boxes_all_schemes")

sys.path.insert(0, str(WORK / "code"))
sys.path.insert(0, str(MSP_ROOT / "src"))

import common_io as C  # noqa: E402
from msp_utils.common import l2, load_config  # noqa: E402
from data.bundle import load_bundle  # noqa: E402
from models.adapters import build_model  # noqa: E402
from training.scorer import Scorer  # noqa: E402
from training.specs import METHODS  # noqa: E402

SCHEME = "AuroraAlign-MSP"
METHOD = "A7"
SEED = 0                      # delivered seed
CKPT_DIR = MSP_ROOT / "checkpoints" / "full"
DEVICE = torch.device("cpu")  # contract: never touch the GPU here


# --------------------------------------------------------------------------- #
# checkpoint -> scorer
# --------------------------------------------------------------------------- #
def bundle_kind(method: str) -> str:
    kind = METHODS[method]["kind"]
    return "prototype" if kind == "prototype" else ("slva" if kind in ("image", "dual") else "frozen")


def load_scorer(data, method: str, fold: int, seed: int, tau: float) -> Scorer:
    ck = torch.load(CKPT_DIR / method / f"fold{fold}_seed{seed}.pt",
                    map_location="cpu", weights_only=True)
    cfgm = load_config("model")["adapter"]
    spec = METHODS[method]
    init_pos = torch.tensor(data.text_t[data.pos_cols].mean(0))
    init_neg = torch.tensor(data.text_t[data.neg_cols].mean(0))
    model = build_model(spec["kind"], dim=data.region_z.shape[1],
                        hidden=int(cfgm["hidden"]), dropout=float(cfgm["dropout"]),
                        gamma_init=float(cfgm["gamma_init"]),
                        init_pos=init_pos, init_neg=init_neg)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    model.to(DEVICE)
    return Scorer(data, {"kind": bundle_kind(method), "model": model, "device": DEVICE}, tau=tau)


# --------------------------------------------------------------------------- #
# scoring helpers
# --------------------------------------------------------------------------- #
def predict(win: C.ImageWindows, emb: np.ndarray, rows_by_image: Dict[str, np.ndarray],
            scores: np.ndarray) -> Dict[str, Tuple[List, List]]:
    out: Dict[str, Tuple[List, List]] = {}
    for iid, rows in rows_by_image.items():
        if len(rows) == 0:
            continue
        b, s = C.topk_boxes(win.boxes(iid), scores[rows], k=C.TOPK, iou=C.NMS_IOU)
        out[iid] = (b, s)
    return out


def run_split_a(data, win, emb, imgs, tau: float, seed: int, methods=(METHOD,)):
    """OOF predictions for Set A + per-method metrics."""
    fold_of = {i: int(f) for i, f in zip(imgs["image_id"], imgs["outer_fold"])}
    out = {}
    for method in methods:
        preds: Dict[str, Tuple[List, List]] = {}
        for f in range(5):
            ids = [i for i, ff in fold_of.items() if ff == f and len(win.rows(i))]
            rows = np.concatenate([win.rows(i) for i in ids]) if ids else np.zeros(0, int)
            sc = load_scorer(data, method, f, seed, tau)
            s_all = sc.score_embeddings(emb[rows])
            local = np.cumsum([0] + [len(win.rows(i)) for i in ids])
            for k, iid in enumerate(ids):
                sl = s_all[local[k]:local[k + 1]]
                b, s = C.topk_boxes(win.boxes(iid), sl, k=C.TOPK, iou=C.NMS_IOU)
                preds[iid] = (b, s)
            print(f"  [{method} f{f} s{seed}] scored {len(ids)} images / {len(rows)} windows")
        out[method] = preds
    return out, fold_of


def run_split_b(data, win, emb_b, ids_b, tau: float, seed: int, method=METHOD):
    """5-fold checkpoint average on the new Set-B windows."""
    rows_by_image = {i: win.rows(i) for i in ids_b}
    rows_all = np.concatenate([r for r in rows_by_image.values() if len(r)]) if ids_b else np.zeros(0, int)
    acc = np.zeros(len(rows_all), np.float64)
    for f in range(5):
        sc = load_scorer(data, method, f, seed, tau)
        acc += sc.score_embeddings(emb_b[rows_all]).astype(np.float64)
        print(f"  [B {method} f{f} s{seed}] scored {len(rows_all)} windows")
    acc /= 5.0
    local = np.cumsum([0] + [len(rows_by_image[i]) for i in ids_b])
    preds = {}
    for k, iid in enumerate(ids_b):
        sl = acc[local[k]:local[k + 1]].astype(np.float32)
        b, s = C.topk_boxes(win.boxes(iid), sl, k=C.TOPK, iou=C.NMS_IOU)
        preds[iid] = (b, s)
    return preds


# --------------------------------------------------------------------------- #
# reproduction checks
# --------------------------------------------------------------------------- #
def per_fold_metrics(preds, gt, fold_of) -> Tuple[Dict[int, Dict], Dict[str, float]]:
    """Macro-over-folds metrics (the convention of the scheme's own run table)."""
    rows = {}
    for f in range(5):
        sub = {i: v for i, v in preds.items() if fold_of[i] == f}
        rows[f] = C.localisation_metrics(sub, gt)
    keys = [k for k in rows[0] if k != "n_pos_images"]
    macro = {k: round(float(np.mean([rows[f][k] for f in range(5)])), 4) for k in keys}
    return rows, macro


def check_fold_metrics(macro: Dict[str, float], per_fold: Dict[int, Dict],
                       method: str, seed: int) -> Dict:
    """Compare our per-fold numbers with the scheme's results/phase4/runs_all.csv."""
    p = MSP_ROOT / "results" / "phase4" / "runs_all.csv"
    if not p.exists():
        return {"available": False}
    df = pd.read_csv(p)
    sub = df[(df.method == method) & (df.seed == seed)].sort_values("fold")
    keys = ["recall@1_iou0.3", "recall@5_iou0.3", "recall@5_iou0.5", "mean_best_iou@5"]
    dmax, rows = 0.0, []
    for _, r in sub.iterrows():
        f = int(r["fold"])
        d = {k: round(float(per_fold[f][k]) - float(r[k]), 4) for k in keys}
        dmax = max(dmax, max(abs(v) for v in d.values()))
        rows.append({"fold": f, **d})
    macro_theirs = {k: round(float(sub[k].mean()), 4) for k in keys}
    return {"available": True, "max_abs_fold_diff": dmax, "per_fold_diffs": rows,
            "macro_ours": {k: macro[k] for k in keys}, "macro_theirs": macro_theirs}


def check_scheme_records(preds: Dict[str, Tuple[List, List]], method: str, seed: int) -> Dict:
    """Compare with the scheme's own predictions/topk_predictions.csv."""
    rec = pd.read_csv(MSP_ROOT / "predictions" / "topk_predictions.csv")
    rec = rec[(rec.method == method) & (rec.seed == seed)]
    n_img = n_hit_box = 0
    dmax = 0.0
    bad: List[str] = []
    for iid, (boxes, scores) in preds.items():
        sub = rec[rec.image_id == iid].sort_values("rank")
        if not len(sub):
            continue
        n_img += 1
        rb = sub[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        rs = sub["score"].to_numpy(float)
        same = len(rb) == len(boxes) and np.allclose(rb, np.asarray(boxes, float), atol=1e-6)
        ds = float(np.max(np.abs(rs - np.asarray(scores, float)))) if len(boxes) == len(rs) else float("inf")
        dmax = max(dmax, ds)
        if same and ds < 1e-3:
            n_hit_box += 1
        else:
            bad.append(iid)
    return {"n_images_compared": n_img, "n_exact_top5": n_hit_box,
            "frac_exact": round(n_hit_box / max(n_img, 1), 4), "max_abs_score_diff": dmax,
            "mismatched": bad[:10]}


def check_candidate_scores(data, win, emb, imgs, tau: float, seed: int, method: str) -> Dict:
    """Full-candidate regression vs results/phase4/predictions/<method>/fold*_seed*.csv."""
    fold_of = {i: int(f) for i, f in zip(imgs["image_id"], imgs["outer_fold"])}
    dmax, n = 0.0, 0
    for f in range(5):
        p = MSP_ROOT / "results" / "phase4" / "predictions" / method / f"fold{f}_seed{seed}.csv"
        if not p.exists():
            continue
        rec = pd.read_csv(p)
        ids = [i for i, ff in fold_of.items() if ff == f and len(win.rows(i))]
        rows = np.concatenate([win.rows(i) for i in ids])
        sc = load_scorer(data, method, f, seed, tau)
        s_all = sc.score_embeddings(emb[rows])
        mine = {}
        off = 0
        for iid in ids:
            r = win.rows(iid)
            mine[iid] = (win.boxes(iid), s_all[off:off + len(r)])
            off += len(r)
        for iid, g in rec.groupby("image_id"):
            if iid not in mine:
                continue
            bx, ss = mine[iid]
            key = {}
            for b, s in zip(bx, ss):
                key[(round(b[0], 3), round(b[1], 3), round(b[2], 3), round(b[3], 3))] = s
            for _, rr in g.iterrows():
                k = (round(rr.xmin, 3), round(rr.ymin, 3), round(rr.xmax, 3), round(rr.ymax, 3))
                if k in key:
                    dmax = max(dmax, abs(float(key[k]) - float(rr.score)))
                    n += 1
    return {"n_candidate_scores": n, "max_abs_score_diff": dmax}


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="A", choices=["A", "B", "AB"])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--method", default=METHOD)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--metrics-all-seeds", action="store_true")
    ap.add_argument("--extra-method", default=None, help="e.g. A8 for a sanity comparison")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(4)
    tau = float(load_config("model")["scoring"]["temperature"])
    print(f"method={args.method} seed={args.seed} tau={tau} threads=4 device=cpu")

    data = load_bundle(with_candidates=False)
    print("text_t", data.text_t.shape, "pos", len(data.pos_cols), "neg", len(data.neg_cols))

    idx, emb = C.load_candidates()
    win = C.ImageWindows(idx)
    print(f"candidate table: {len(idx)} windows / {len(win.image_ids())} images")

    imgs = C.load_images("A")
    # fold map must agree between images_A.csv and AuroraAlign/data/manifests/outer_folds.csv
    fm = C.folds()
    mism = [i for i, f in zip(imgs["image_id"], imgs["outer_fold"]) if fm.get(i) != int(f)]
    print(f"images_A={len(imgs)} fold-map mismatches={len(mism)}")

    summary = {"method": args.method, "seed": args.seed, "tau": tau}

    if args.split in ("A", "AB"):
        methods = [args.method] + ([args.extra_method] if args.extra_method else [])
        preds_all, fold_of = run_split_a(data, win, emb, imgs, tau, args.seed, methods=methods)
        preds = preds_all[args.method]
        p = C.write_predictions(scheme=SCHEME, split="A", results=preds, fold_of=fold_of,
                                seed=args.seed,
                                path=WORK / "preds" / f"{SCHEME}_A.csv")
        print(f"wrote {p}  ({len(preds)} images)")
        gt = C.gt_boxes()
        met = C.localisation_metrics(preds, gt)
        print("SetA OOF metrics (ours, pooled over 354 images):", json.dumps(met))
        summary["setA_metrics"] = met
        summary["setA_n_images"] = len(preds)
        pf, macro = per_fold_metrics(preds, gt, fold_of)
        summary["setA_per_fold"] = pf
        summary["setA_macro_over_folds"] = macro
        print("SetA per-fold metrics:", json.dumps({str(k): v for k, v in pf.items()}))
        print("SetA macro over folds:", json.dumps(macro))
        summary["repro_fold_metrics"] = check_fold_metrics(macro, pf, args.method, args.seed)
        print("repro vs results/phase4/runs_all.csv:", json.dumps(summary["repro_fold_metrics"]))

        if args.metrics_all_seeds:
            per_seed, per_seed_macro = {}, {}
            for s in (0, 1, 2):
                if s == args.seed:
                    pr = preds
                else:
                    pr_all, _ = run_split_a(data, win, emb, imgs, tau, s, methods=[args.method])
                    pr = pr_all[args.method]
                per_seed[s] = C.localisation_metrics(pr, gt)
                _, per_seed_macro[s] = per_fold_metrics(pr, gt, fold_of)
            keys = ("recall@1_iou0.3", "recall@5_iou0.3", "recall@5_iou0.5",
                    "mean_best_iou@5", "pointing@1", "pointing@5")
            summary["setA_per_seed"] = per_seed
            summary["setA_seed_mean"] = {k: round(float(np.mean([per_seed[s][k] for s in (0, 1, 2)])), 4)
                                         for k in keys if k in met}
            summary["setA_macro_seed_mean"] = {
                k: round(float(np.mean([per_seed_macro[s][k] for s in (0, 1, 2)])), 4)
                for k in ("recall@1_iou0.3", "recall@5_iou0.3", "recall@5_iou0.5", "mean_best_iou@5")}
            print("SetA pooled per-seed mean:", json.dumps(summary["setA_seed_mean"]))
            print("SetA macro-over-folds 3-seed mean:", json.dumps(summary["setA_macro_seed_mean"]))

        if args.check:
            summary["repro_topk"] = check_scheme_records(preds, args.method, args.seed)
            print("repro vs predictions/topk_predictions.csv:", json.dumps(summary["repro_topk"]))
            summary["repro_candidates"] = check_candidate_scores(data, win, emb, imgs, tau,
                                                                args.seed, args.method)
            print("repro vs results/phase4/predictions:", json.dumps(summary["repro_candidates"]))
        if extra := args.extra_method:
            print(f"{extra} OOF metrics:", json.dumps(
                C.localisation_metrics(preds_all[extra], gt)))

    if args.split in ("B", "AB"):
        idx_b_p = WORK / "data" / "setB_windows_index.csv"
        emb_b_p = WORK / "data" / "setB_emb.npy"
        if not idx_b_p.exists() or not emb_b_p.exists():
            print("SETB_NOT_READY: missing", idx_b_p, emb_b_p)
            summary["setB"] = "not_ready"
        else:
            idx_b = pd.read_csv(idx_b_p)
            idx_b["image_id"] = idx_b["image_id"].astype(str)
            idx_b["row"] = np.arange(len(idx_b))
            emb_b = l2(np.load(emb_b_p).astype(np.float32))
            win_b = C.ImageWindows(idx_b)
            imgs_b = C.load_images("B")
            ids_b = [str(i) for i in imgs_b["image_id"] if len(win_b.rows(str(i)))]
            print(f"SetB: {len(idx_b)} windows / {len(win_b.image_ids())} images "
                  f"(list has {len(imgs_b)}, scored {len(ids_b)})")
            preds_b = run_split_b(data, win_b, emb_b, ids_b, tau, args.seed, args.method)
            p = C.write_predictions(scheme=SCHEME, split="B", results=preds_b, seed=args.seed,
                                    path=WORK / "preds" / f"{SCHEME}_B.csv")
            print(f"wrote {p}  ({len(preds_b)} images)")
            summary["setB"] = {"n_images": len(preds_b),
                               "n_windows": int(len(idx_b)),
                               "protocol": "mean of 5 fold checkpoints (seed %d)" % args.seed}

    print("SUMMARY_JSON " + json.dumps(summary, default=float))
    print(f"elapsed {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
