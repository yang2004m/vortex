"""AuroraAlign-CSDM -> unified top-5 prediction boxes (predict_boxes_all_schemes).

Scheme : AuroraAlign-CSDM   (task-aware common/specific subspace disentanglement)
Method : D2  "Fixed Common Subspace + Spectral"  -- the scheme's own CSDM head
         Uc (2048 x k, k = 4/4/4/16/64 per outer fold, chosen on inner-val) is
         rebuilt from data/subspaces exactly as `training.cv.load_checkpoint`
         does, then overwritten by the Uc buffer stored in the checkpoint, so
         the mapping is bit-identical to the one that produced the scheme's own
         recorded predictions.
Scoring: s(z) = logsumexp_t+ (cos(W z, W t)/tau) - logsumexp_t- (cos(W z, W t)/tau),
         W = I + Uc diag(a tanh q) Uc^T, a = 0.8, tau = 0.07 (src/training/scorer.py
         ::Scorer.score_embeddings, src/subspace/spectral_mapping.py::SpectralMapping).
         5-fold-mean boxes: per image top-5 after NMS IoU 0.3 (src/data/candidates.py).

Set A: out-of-fold, image i (outer_fold f) scored ONLY by checkpoints/full/D2/fold f.
Set B: average of the five fold scorers (CONTRACT §3), seed 0.

Usage (never pipe python output on this sandbox, see CONTRACT §1):
    Start-Process -FilePath $py -ArgumentList '...\code\run_csdm.py' `
        -RedirectStandardOutput /root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/tmp/_csdm.out -RedirectStandardError D:/success/tmp/_csdm.err `
        -NoNewWindow -Wait
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# CPU only: another process owns the GPU (CONTRACT §1). Must be set before torch.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("PYTHONUTF8", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(4)
torch.set_grad_enabled(False)

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
CSDM_ROOT = Path(r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraAlign-CSDM")
CKPT_DIR = CSDM_ROOT / "checkpoints" / "full"
SCHEME = "AuroraAlign-CSDM"
MAIN_METHOD = "D2"
SEED = 0
FOLDS = [0, 1, 2, 3, 4]

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CSDM_ROOT / "src"))
import common_io as C  # noqa: E402

from csdm_utils.common import load_config  # noqa: E402
from data.candidates import load_candidates as csdm_candidates  # noqa: E402
from data.bundle import load_bundle  # noqa: E402
from training.cv import load_checkpoint  # noqa: E402
from training.scorer import Scorer  # noqa: E402

TAU = float(load_config("model")["scoring"]["temperature"])


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def table_from_arrays(idx: pd.DataFrame, emb: np.ndarray):
    """Minimal stand-in for src/data/candidates.py::CandidateTable (Set B)."""
    class _T:
        def __init__(self, idx, emb):
            self.idx = idx.reset_index(drop=True).copy()
            self.emb = _l2(emb)
            self.idx["row"] = np.arange(len(self.idx))
            self._by_image = {k: g["row"].to_numpy()
                              for k, g in self.idx.groupby("image_id")}

        def rows(self, image_id):
            return self._by_image.get(str(image_id), np.array([], dtype=int))

        def images(self):
            return list(self._by_image)

        def boxes(self, image_id):
            r = self.rows(image_id)
            return self.idx.iloc[r][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)

    return _T(idx, emb)


def predict(tab, scores: np.ndarray, image_ids) -> dict:
    out = {}
    for iid in image_ids:
        rows = tab.rows(iid)
        if len(rows) == 0:
            continue
        boxes, sc = C.topk_boxes(tab.boxes(iid), scores[rows], k=5, iou=0.3)
        out[str(iid)] = (boxes, sc)
    return out


def fold_of_map() -> dict:
    """outer_fold per image, from the shared image list (contract authority)."""
    imgs = C.load_images("A")
    return {str(i): int(f) for i, f in zip(imgs.image_id, imgs.outer_fold)}


def load_scorer(data, method: str, fold: int, seed: int = SEED) -> Scorer:
    bundle = load_checkpoint(data, method, fold, seed, CKPT_DIR)
    return Scorer(data, bundle, tau=TAU)


# --------------------------------------------------------------------------- #
# set A
# --------------------------------------------------------------------------- #
def run_set_a(data, tab, methods) -> dict:
    imgs = C.load_images("A")
    ids = [str(i) for i in imgs.image_id]
    fmap = {str(i): int(f) for i, f in zip(imgs.image_id, imgs.outer_fold)}
    gt = C.gt_boxes()
    missing = [i for i in ids if len(tab.rows(i)) == 0]
    print(f"[A] images={len(ids)} with_candidates={len(ids) - len(missing)} "
          f"missing={len(missing)} gt={len(gt)}")

    payload = {}
    for method in methods:
        t0 = time.time()
        all_preds, per_fold = {}, {}
        for f in FOLDS:
            sc = load_scorer(data, method, f)
            scores = sc.score_embeddings(tab.emb)
            fold_ids = [i for i in ids if fmap[i] == f]
            preds_f = predict(tab, scores, fold_ids)
            all_preds.update(preds_f)
            per_fold[f] = {
                "n_images": len(preds_f),
                "metrics": C.localisation_metrics(preds_f, gt),
                "scores": scores,
                "preds": preds_f,
            }
        met = C.localisation_metrics(all_preds, gt)
        print(f"[{method}] OOF over {len(all_preds)} images, {time.time() - t0:.1f}s")
        print(f"[{method}] OOF metrics: {json.dumps(met)}")
        for f in FOLDS:
            print(f"    fold{f}: n={per_fold[f]['n_images']} "
                  f"R@5@0.5={per_fold[f]['metrics']['recall@5_iou0.5']:.4f} "
                  f"R@5@0.3={per_fold[f]['metrics']['recall@5_iou0.3']:.4f} "
                  f"IoU@5={per_fold[f]['metrics']['mean_best_iou@5']:.4f}")
        payload[method] = {"oof": met, "preds": all_preds, "per_fold": per_fold}
    return payload


def verify_set_a(data, tab, payload) -> dict:
    """Regression vs the scheme's own recorded predictions + runs."""
    rep = {}
    method = MAIN_METHOD
    per_fold = payload[method]["per_fold"]
    phase4 = CSDM_ROOT / "results" / "phase4" / "predictions" / method
    topk_path = CSDM_ROOT / "predictions" / "topk_predictions.csv"
    tk = pd.read_csv(topk_path)
    tk0 = tk[(tk.method == method) & (tk.seed == SEED)]
    holds, diffs, per_fold_hits, boxdiffs = [], [], {}, []
    for f in FOLDS:
        ref = pd.read_csv(phase4 / f"fold{f}_seed{SEED}.csv")
        ref = ref[ref.top_k_after_nms == 1]
        hits = 0
        n_img = 0
        for iid, (boxes, sc) in per_fold[f]["preds"].items():
            r = ref[ref.image_id == iid].sort_values("candidate_rank")
            n_img += 1
            rb = list(zip(r.xmin, r.ymin, r.xmax, r.ymax))
            rs = [float(x) for x in r["score"]]
            ok = len(rb) == len(boxes) and len(rs) == len(sc) and all(
                np.allclose(a, b, atol=1e-6) for a, b in zip(boxes, rb))
            hits += int(ok)
            if len(rs) == len(sc):
                diffs.append(max((abs(a - b) for a, b in zip(sc, rs)), default=0.0))
        per_fold_hits[f] = (hits, n_img)
        # per-run metric reproduction vs results/phase4/runs_all.csv
        runs = pd.read_csv(CSDM_ROOT / "results" / "phase4" / "runs_all.csv")
        row = runs[(runs.method == method) & (runs.fold == f) & (runs.seed == SEED)].iloc[0]
        m = per_fold[f]["metrics"]
        rep.setdefault("runs", []).append({
            "fold": f,
            "ours": {k: m[k] for k in ("recall@5_iou0.5", "recall@5_iou0.3",
                                       "mean_best_iou@5", "n_pos_images")},
            "recorded": {k: float(row[k]) for k in ("recall@5_iou0.5", "recall@5_iou0.3",
                                                    "mean_best_iou@5", "n_pos_images")}})
        print(f"[verify] fold{f}: top5 exact {hits}/{n_img} vs phase4 preds; "
              f"metrics ours={m['recall@5_iou0.5']:.4f}/{m['recall@5_iou0.3']:.4f}/"
              f"{m['mean_best_iou@5']:.4f} recorded={row['recall@5_iou0.5']:.4f}/"
              f"{row['recall@5_iou0.3']:.4f}/{row['mean_best_iou@5']:.4f}")
    rep["phase4_top5_hits"] = {str(k): v for k, v in per_fold_hits.items()}
    rep["max_abs_score_diff"] = float(max(diffs)) if diffs else float("nan")
    print(f"[verify] top-5 exact total {sum(h for h, _ in per_fold_hits.values())}/"
          f"{sum(n for _, n in per_fold_hits.values())}; max |dscore| = "
          f"{rep['max_abs_score_diff']:.3e}")

    # vs predictions/topk_predictions.csv
    hits2, n2, ds2 = 0, 0, []
    for f in FOLDS:
        for iid, (boxes, sc) in per_fold[f]["preds"].items():
            r = tk0[(tk0.fold == f) & (tk0.image_id == iid)].sort_values("rank")
            if len(r) == 0:
                continue
            n2 += 1
            rb = list(zip(r.xmin, r.ymin, r.xmax, r.ymax))
            rs = [float(x) for x in r["score"]]
            ok = len(rb) == len(boxes) and len(rs) == len(sc) and all(
                np.allclose(a, b, atol=1e-6) for a, b in zip(boxes, rb))
            hits2 += int(ok)
            if len(rs) == len(sc):
                ds2.append(max((abs(a - b) for a, b in zip(sc, rs)), default=0.0))
    rep["topk_predictions_hits"] = [hits2, n2]
    rep["topk_predictions_max_abs_score_diff"] = float(max(ds2)) if ds2 else float("nan")
    print(f"[verify] vs predictions/topk_predictions.csv: {hits2}/{n2} exact; "
          f"max |dscore| = {rep['topk_predictions_max_abs_score_diff']:.3e}")

    # every recorded run (5 folds x 3 seeds) must reproduce its own metrics
    runs = pd.read_csv(CSDM_ROOT / "results" / "phase4" / "runs_all.csv")
    gt = C.gt_boxes()
    fmap = fold_of_map()
    ids = [str(i) for i in C.load_images("A").image_id]
    mism = 0
    n_runs = 0
    worst = 0.0
    for s in (0, 1, 2):
        for f in FOLDS:
            sc = load_scorer(data, MAIN_METHOD, f, seed=s)
            scores = sc.score_embeddings(tab.emb)
            preds_f = predict(tab, scores, [i for i in ids if fmap[i] == f])
            m = C.localisation_metrics(preds_f, gt)
            row = runs[(runs.method == MAIN_METHOD) & (runs.fold == f) & (runs.seed == s)].iloc[0]
            d = max(abs(m[k] - float(row[k])) for k in
                    ("recall@5_iou0.5", "recall@5_iou0.3", "mean_best_iou@5"))
            worst = max(worst, d)
            n_runs += 1
            mism += int(d > 5e-4)
            print(f"[verify] {MAIN_METHOD} f{f} s{s}: R@5@0.5 {m['recall@5_iou0.5']:.4f} vs "
                  f"{float(row['recall@5_iou0.5']):.4f} | R@5@0.3 {m['recall@5_iou0.3']:.4f} vs "
                  f"{float(row['recall@5_iou0.3']):.4f} | IoU@5 {m['mean_best_iou@5']:.4f} vs "
                  f"{float(row['mean_best_iou@5']):.4f} -> |d|max={d:.2e}")
    rep["runs_all_checked"] = n_runs
    rep["runs_all_mismatch"] = mism
    rep["runs_all_worst_abs_diff"] = float(worst)
    rep["runs_all_mean"] = {k: float(runs[runs.method == MAIN_METHOD][k].mean())
                            for k in ("recall@5_iou0.5", "recall@5_iou0.3", "mean_best_iou@5")}
    print(f"[verify] runs_all.csv: {n_runs - mism}/{n_runs} runs reproduce "
          f"(worst |d|={worst:.2e}); recorded 15-run mean = "
          + json.dumps(rep["runs_all_mean"]))


    # candidate-table agreement with the shared frozen cache
    sidx, semb = C.load_candidates()
    shared = C.ImageWindows(sidx)
    bad, boxmax = 0, 0.0
    for iid in [str(i) for i in C.load_images("A").image_id]:
        a, b = tab.boxes(iid), shared.boxes(iid)
        if a.shape != b.shape:
            bad += 1
            continue
        boxmax = max(boxmax, float(np.abs(np.sort(a, 0) - np.sort(b, 0)).max()))
    rep["candidate_boxset_mismatch"] = bad
    rep["candidate_box_maxdiff"] = boxmax
    rep["n_candidates"] = int(len(tab.idx))
    rep["n_candidates_per_image"] = (int(tab.idx.groupby("image_id").size().min()),
                                     float(tab.idx.groupby("image_id").size().median()),
                                     int(tab.idx.groupby("image_id").size().max()))
    print(f"[verify] candidate table {len(tab.idx)} rows vs shared cache "
          f"{len(sidx)} rows; per-image box-set mismatches={bad}, maxdiff={boxmax:g}; "
          f"per-image n={rep['n_candidates_per_image']}")
    return rep


# --------------------------------------------------------------------------- #
# set B
# --------------------------------------------------------------------------- #
def run_set_b(data, methods) -> dict:
    idx_p = WORK / "data" / "setB_windows_index.csv"
    emb_p = WORK / "data" / "setB_emb.npy"
    if not idx_p.exists() or not emb_p.exists():
        print(f"[B] NOT READY ({idx_p.name} / {emb_p.name} missing)")
        return {}
    idx = pd.read_csv(idx_p)
    emb = np.load(emb_p).astype(np.float32)
    assert len(idx) == len(emb), (len(idx), len(emb))
    idx["image_id"] = idx["image_id"].astype(str)
    tab = table_from_arrays(idx, emb)
    ids = [str(i) for i in C.load_images("B").image_id]
    print(f"[B] images={len(ids)} with_candidates="
          f"{sum(1 for i in ids if len(tab.rows(i)))} candidates={len(idx)}")

    out = {}
    for method in methods:
        acc = None
        for f in FOLDS:
            sc = load_scorer(data, method, f)
            s = sc.score_embeddings(tab.emb)
            acc = s if acc is None else acc + s
        acc = acc / float(len(FOLDS))
        preds = predict(tab, acc, ids)
        print(f"[{method}] set B: {len(preds)} images x 5 boxes (5-fold score mean)")
        out[method] = preds
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["A", "B", "all", "verify"])
    ap.add_argument("--method", default=MAIN_METHOD)
    ap.add_argument("--ref-methods", nargs="*", default=[],
                    help="extra methods whose Set A OOF metrics are printed for context")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    data = load_bundle(with_candidates=False)
    tab = csdm_candidates()
    print(f"[setup] CSDM candidates: {len(tab.idx)} rows, {len(tab.images())} images; "
          f"tau={TAU}; threads={torch.get_num_threads()}")

    summary = {"scheme": SCHEME, "main_method": args.method, "tau": TAU,
               "ckpt_dir": str(CKPT_DIR)}

    if args.stage in ("A", "all", "verify"):
        methods = [args.method] + [m for m in args.ref_methods if m != args.method]
        payload = run_set_a(data, tab, methods)
        if not args.no_verify and args.method in payload:
            summary["verify"] = verify_set_a(data, tab, payload)
        summary["metrics_A"] = {m: payload[m]["oof"] for m in payload}
        summary["per_fold_A"] = {
            m: {str(f): payload[m]["per_fold"][f]["metrics"] for f in FOLDS}
            for m in payload}
        for m in payload:
            keys = ("recall@1_iou0.3", "recall@5_iou0.3", "recall@5_iou0.5",
                    "mean_best_iou@5")
            fold_mean = {k: float(np.mean([payload[m]["per_fold"][f]["metrics"][k]
                                           for f in FOLDS])) for k in keys}
            summary.setdefault("fold_mean_A", {})[m] = fold_mean
            print(f"[{m}] fold-mean (comparable to the 5x3-run report) = "
                  + json.dumps({k: round(v, 4) for k, v in fold_mean.items()}))
        main_preds = payload[args.method]["preds"]
        fmap = fold_of_map()
        p = C.write_predictions(SCHEME, "A", main_preds, fold_of=fmap, seed=SEED,
                                path=WORK / "preds" / f"{SCHEME}_A.csv")
        print(f"[A] wrote {p} ({len(main_preds)} images)")
        summary["preds_A"] = str(p)
        summary["n_images_A"] = len(main_preds)
        # extra methods are contextual only: metrics are printed, no files written
        for m in methods:
            if m == args.method:
                continue
            print(f"[A-ref] {m} metrics only (not written): "
                  + json.dumps(payload[m]["oof"]))

    if args.stage in ("B", "all"):
        b = run_set_b(data, [args.method] + args.ref_methods)
        if args.method in b:
            p = C.write_predictions(SCHEME, "B", b[args.method], fold_of={}, seed=SEED,
                                    path=WORK / "preds" / f"{SCHEME}_B.csv")
            print(f"[B] wrote {p} ({len(b[args.method])} images)")
            summary["preds_B"] = str(p)
            summary["n_images_B"] = len(b[args.method])

    print("SUMMARY_JSON " + json.dumps(summary, default=str))
    print("CSDM_OK")


if __name__ == "__main__":
    main()
