"""AuroraAlign-CDG — main-method top-5 box inference (Set A out-of-fold, Set B).

Chosen configuration (the scheme's own best candidate-conditioned frozen
differential, `results/phase2/summary.json: best_local`)::

    R2 / T4 / raw

    visual difference  Δv_i = v_i − r_i          (R2: candidate-conditioned
                                                 local-ring reference, k=6)
    query direction    w_f  = l2(mean(z | y=1) − mean(z | y=0))   over the
                              *training* folds of outer fold f   (T4:
                              non-language prototype direction)
    score              s_i  = Δv_i · w_f

All quantities are frozen (no trained parameters): ``v_i`` is the shared
candidate-window embedding cache, ``z`` the frozen region embeddings,
``r_i`` is built only from candidate geometry of the evaluated split.
The variant is ``raw`` (no re-normalisation of Δv), the text condition is
``T4`` (region-prototype difference), not the audited language contrast.

Protocol
--------
Set A : out-of-fold.  Images with ``outer_fold == f`` are scored with ``w_f``
        (never with a direction that saw their fold).  354 images, 5 rows each.
Set B : the 8 never-encoded new images; score = mean over the five
        ``Δv · w_f`` (five-fold average, as the frozen method has no single
        "checkpoint"); ``fold = -1``.

Run (sandbox forbids piped child output)::

    $py='/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/.venv/Scripts/python.exe'; $env:PYTHONUTF8='1'
    Start-Process -FilePath $py -ArgumentList '/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/predict_boxes_all_schemes/code/run_cdg.py' `
      -RedirectStandardOutput /root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/tmp/_cdg.out -RedirectStandardError D:/success/tmp/_cdg.err `
      -NoNewWindow -Wait
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/predict_boxes_all_schemes")
CDG = Path(r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraAlign-CDG")
sys.path.insert(0, str(WORK / "code"))
sys.path.insert(0, str(CDG / "src"))

import common_io as C  # noqa: E402
from cdg_utils.common import load_config  # noqa: E402
from reference.local_reference import local_reference  # noqa: E402
from text.semantic_contrast import prototype_direction  # noqa: E402

SCHEME = "AuroraAlign-CDG"
SAVED = CDG / "results" / "phase2" / "frozen_differential_all_candidates.csv"
CFG = load_config("differential")
EVAL = load_config("evaluation")
NMS_IOU = float(EVAL["evaluation"]["nms_iou"])   # 0.3
TOPK = int(EVAL["evaluation"]["recall_k"][-1])   # 5


# --------------------------------------------------------------------------- #
# query directions  w_f  (T4, one per outer fold, training folds only)
# --------------------------------------------------------------------------- #
def load_fold_directions() -> dict:
    man = pd.read_csv(CDG / "data" / "manifests" / "region_manifest.csv")
    z = np.load(CDG / "data" / "embedding_cache" / "region_emb.npz", allow_pickle=True)
    lut = {str(i): e for i, e in zip(z["ids"], np.asarray(z["emb"], np.float32))}
    Z = C.l2(np.stack([lut[r] for r in man["region_id"]]).astype(np.float32))
    y = man["label"].to_numpy(np.int64)
    fold = man["outer_fold"].to_numpy(np.int64)
    return {f: prototype_direction(Z, y, mask=(fold != f)) for f in range(5)}


# --------------------------------------------------------------------------- #
# R2 reference + score  (identical code path to experiments/phase2)
# --------------------------------------------------------------------------- #
def score_split(emb: np.ndarray, boxes: np.ndarray, w: np.ndarray):
    """s = (v − r_R2) · w for one pooled split; returns (scores, refs)."""
    refs = local_reference(np.asarray(emb, np.float32), np.asarray(boxes, float),
                           CFG)["refs"].astype(np.float32)
    dv = np.asarray(emb, np.float64) - refs.astype(np.float64)
    return dv @ np.asarray(w, np.float64), refs


def pooled_view(idx: pd.DataFrame, emb: np.ndarray, ids: list):
    """Candidate view of a split in *candidate-table order* (like `CandidateTable.subset`).

    Order matters: `ring_indices` breaks distance ties with `argsort`, and the
    shared multi-scale window grid produces many exactly-tied distances, so the
    pooled order decides which k references are selected.  Phase 2 pooled the
    split in table order (scale-major), which is reproduced here.
    """
    keep = idx["image_id"].astype(str).isin(set(ids)).to_numpy()
    pos = np.flatnonzero(keep)
    img_of = idx["image_id"].astype(str).to_numpy()[pos]
    boxes = idx.loc[keep, ["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
    spans = {iid: np.flatnonzero(img_of == iid) for iid in ids}
    return emb[pos], boxes, spans


def top5(boxes, scores):
    return C.topk_boxes(boxes, scores, k=TOPK, iou=NMS_IOU)


# --------------------------------------------------------------------------- #
# Set A — out-of-fold
# --------------------------------------------------------------------------- #
def run_set_a(idx, emb, W):
    imgs = C.load_images("A")
    gt = C.gt_boxes()

    preds, fold_of, per_fold, cand_rows = {}, {}, [], []
    for f in range(5):
        ids = sorted(imgs.loc[imgs.outer_fold == f, "image_id"].astype(str))
        E, B, spans = pooled_view(idx, emb, ids)
        s, _ = score_split(E, B, W[f])
        for iid in ids:
            p = spans[iid]
            bx, sc = top5(B[p], s[p])
            preds[iid] = (bx, sc)
            fold_of[iid] = f
            cand_rows.append(pd.DataFrame({
                "fold": f, "image_id": iid,
                "xmin": B[p, 0], "ymin": B[p, 1],
                "xmax": B[p, 2], "ymax": B[p, 3], "score": s[p]}))
        fold_preds = {i: preds[i] for i in ids}
        m = C.localisation_metrics(fold_preds, gt)
        per_fold.append({"fold": f, "n_pred_images": len(ids), **m})
    MINE = pd.concat(cand_rows, ignore_index=True)
    met = C.localisation_metrics(preds, gt)
    return preds, fold_of, met, pd.DataFrame(per_fold), MINE


# --------------------------------------------------------------------------- #
# numerical reproduction check against the scheme's own saved predictions
# --------------------------------------------------------------------------- #
def verify_against_saved(MINE: pd.DataFrame) -> dict:
    saved = pd.read_csv(SAVED)
    keys = ["fold", "image_id", "xmin", "ymin", "xmax", "ymax"]
    j = saved.merge(MINE, on=keys, how="inner", suffixes=("_saved", "_mine"))
    d = (j["score_saved"].to_numpy(float) - j["score_mine"].to_numpy(float))
    out = {
        "saved_rows": int(len(saved)),
        "saved_images": int(saved.image_id.nunique()),
        "saved_methods": sorted(saved.method.unique().tolist()),
        "matched_candidates": int(len(j)),
        "max_abs_score_diff": float(np.abs(d).max()) if len(d) else None,
        "mean_abs_score_diff": float(np.abs(d).mean()) if len(d) else None,
        "saved_top5_rows": int((saved.top_k_after_nms == 1).sum()),
    }
    # top-5 after NMS, per image, must be identical (IoU 1.0, |Δscore| < 1e-3)
    mine_top = []
    for (f, iid), g in MINE.groupby(["fold", "image_id"]):
        bx, sc = top5(g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float),
                      g["score"].to_numpy(float))
        for r, (b, s) in enumerate(zip(bx, sc), 1):
            mine_top.append({"fold": f, "image_id": iid, "rank": r,
                             "x0": b[0], "y0": b[1], "x1": b[2], "y1": b[3], "score": s})
    MT = pd.DataFrame(mine_top)
    exact, near, worst, worst_iou = 0, 0, 0.0, 1.0
    for (f, iid), g in saved[saved.top_k_after_nms == 1].groupby(["fold", "image_id"]):
        g = g.sort_values("candidate_rank")
        m = MT[(MT.fold == f) & (MT.image_id == iid)].sort_values("rank")
        if len(g) != len(m):
            continue
        ok = True
        for (_, gr), (_, mr) in zip(g.iterrows(), m.iterrows()):
            sb = np.array([gr.xmin, gr.ymin, gr.xmax, gr.ymax], float)
            mb = np.array([mr.x0, mr.y0, mr.x1, mr.y1], float)
            worst_iou = min(worst_iou, C.iou(sb, mb))
            worst = max(worst, abs(float(gr.score) - float(mr.score)))
            ok &= bool(np.allclose(sb, mb, atol=1e-6))
        exact += int(ok)
        near += 1
    out.update({"images_compared": near, "images_top5_identical": exact,
                "min_rank_iou": float(worst_iou),
                "max_abs_top5_score_diff": float(worst)})
    return out


# --------------------------------------------------------------------------- #
# diagnostic: per-image rings (the ring search restricted to the own image)
# --------------------------------------------------------------------------- #
def ablate_per_image_rings(idx, emb, W) -> dict:
    imgs = C.load_images("A")
    gt = C.gt_boxes()
    win = C.ImageWindows(idx)
    preds = {}
    for f in range(5):
        for iid in sorted(imgs.loc[imgs.outer_fold == f, "image_id"].astype(str)):
            b = win.boxes(iid)
            s, _ = score_split(emb[win.rows(iid)], b, W[f])
            preds[iid] = top5(b, s)
    return C.localisation_metrics(preds, gt)


# --------------------------------------------------------------------------- #
# Set B — the eight new images, five-fold score average
# --------------------------------------------------------------------------- #
def load_set_b():
    d = WORK / "data"
    idx = pd.read_csv(d / "setB_windows_index.csv")
    idx["image_id"] = idx["image_id"].astype(str)
    emb = np.load(d / "setB_emb.npy").astype(np.float32)
    assert len(idx) == len(emb), (len(idx), len(emb))
    idx = idx.reset_index(drop=True)
    idx["row"] = np.arange(len(idx))
    return idx, C.l2(emb)


def run_set_b(W: dict):
    idx, emb = load_set_b()
    imgs = C.load_images("B")
    ids = sorted(idx["image_id"].unique().tolist())
    E, B, spans = pooled_view(idx, emb, ids)
    s_all, _ = score_split(E, B, np.mean([W[f] for f in range(5)], axis=0))
    preds = {iid: top5(B[spans[iid]], s_all[spans[iid]]) for iid in ids}
    return preds, {"n_images": len(ids), "n_candidates": int(len(idx)),
                   "protocol": "mean over the five fold directions (frozen: no trained checkpoint)",
                   "n_images_in_list_without_cache": int(len(set(imgs.image_id) - set(ids)))}


# --------------------------------------------------------------------------- #
def main() -> None:
    np.random.seed(0)
    idx, emb = C.load_candidates()
    W = load_fold_directions()

    preds_a, fold_of, met, per_fold, MINE = run_set_a(idx, emb, W)
    ver = verify_against_saved(MINE)
    ab = ablate_per_image_rings(idx, emb, W)

    pa = C.write_predictions(SCHEME, "A", preds_a, fold_of=fold_of, seed=0,
                             path=WORK / "preds" / f"{SCHEME}_A.csv")
    preds_b, b_info = run_set_b(W)
    pb = C.write_predictions(SCHEME, "B", preds_b, fold_of=None, seed=0,
                             path=WORK / "preds" / f"{SCHEME}_B.csv")

    rows = {"n_images_written_A": len(preds_a), "n_rows_A": int(sum(len(v[0]) for v in preds_a.values())),
            "n_images_written_B": len(preds_b),
            "n_rows_B": int(sum(len(v[0]) for v in preds_b.values()))}
    out = {"scheme": SCHEME, "config": "R2/T4/raw",
           "setA_pooled_oof": {k: met[k] for k in
                               ("n_pos_images", "recall@1_iou0.3", "recall@5_iou0.3",
                                "recall@5_iou0.5", "pointing@5", "mean_best_iou@5")},
           "setA_per_fold": per_fold.to_dict("records"),
           "setA_fold_mean": {k: float(per_fold[k].mean()) for k in
                              ("recall@1_iou0.3", "recall@5_iou0.3", "recall@5_iou0.5",
                               "pointing@5", "mean_best_iou@5")},
           "reproduction_vs_phase2_saved": ver,
           "ablation_per_image_rings": {k: ab[k] for k in
                                        ("n_pos_images", "recall@1_iou0.3", "recall@5_iou0.3",
                                         "recall@5_iou0.5", "mean_best_iou@5")},
           "setB": b_info, "files": rows,
           "pred_A": str(pa), "pred_B": str(pb)}
    print(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    print("CDG_OK")


if __name__ == "__main__":
    main()
