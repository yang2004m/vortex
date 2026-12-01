"""AuroraAlign-HVRG -> uniform top-5 box predictions for Sets A and B.

Scheme identity
---------------
AuroraAlign-HVRG = "hierarchical visual representation + structured caption
re-ranking" on top of the frozen Qwen3-VL-Embedding-2B candidate cache and the
D8 strong baseline.  Its final protocol (``configs/fusion.yaml``,
``experiments/phase6_frozen_reranking.py``) is

    score = (D8 - mu_fold) / sd_fold  +  lambda_fold * z_H(margin(H caption))

where
  * D8(z) = <g_I(z), p+> - <g_I(z), p->  with g_I the image-side residual
    adapter and (p+, p-) the two class prototypes of the CDG ``E3`` fold
    checkpoint (``src/models/d8.py`` lines 26-35);
  * margin(H) = cos(e_H, mean positive science texts) - cos(e_H, mean negative
    science texts)  (``experiments/phase6_frozen_reranking.py`` line 27);
  * mu/sd are the per-fold inner-train calibrations stored in
    ``results/phase6/calibration.json`` and lambda_fold is the inner-validation
    choice in ``results/phase6/selected_parameters.json``.

Reproducibility status (measured, not assumed)
----------------------------------------------
H0 / D8 (lambda = 0)
    FULLY reproducible from artefacts on this machine:
      CDG E3 checkpoints (/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraAlign-CDG/checkpoints/baseline/E3,
      sha256 identical to the ``d8_scores/*.json`` sidecars) + the frozen
      candidate cache.  Recomputing D8 from the checkpoints reproduces the
      cached scores to 3.3e-6, and the resulting top-5 boxes reproduce the
      scheme's own saved ``H0`` predictions for 354/354 images, with
      |d score| <= 7.9e-7 after applying the stored per-fold calibration.

H7 (the caption-fused condition)
    NOT fully reproducible here, and the gap is concrete:
      * the corrected-protocol caption embeddings live only on the cloud host
        (``state/embed.json`` lists ``data/caption_embeddings/patch_H_emb.npz``
        sha256 ``d736b52d...``); the copy inside this checkout
        (``data/caption_embeddings/patch_H_emb.npz``, sha ``4163f671...``) is
        the *legacy* pre-correction cache (``meta.json`` has no ``protocol``
        field; ``data/patch_captions/patch_captions.csv`` has no ``protocol``
        column), so ``phase6.load_inputs`` rejects it by design;
      * the returned cloud bundle
        (``cloud_deploy/observations/seed0_review_results.tar.gz``) contains
        reports/results/state but **no** caption embeddings;
      * ``patch_H9_emb.npz`` and ``science_emb.npz`` are likewise absent.
      Re-running the 4B caption generator is out of scope (no GPU allowed).
    Consequence: lambda = 0 in folds 0, 2, 3, 4 (``selected_parameters.json``),
    so H7 == H0 exactly in those folds (verified below: 281/281 boxes equal).
    Fold 1 alone uses lambda = 0.5 (73 images); for those images the delivered
    boxes are the scheme's own saved cloud predictions
    (``runs/seed0_box_review_20261115/predictions.csv``, method H7), because the
    fused score cannot be recomputed without the missing embeddings.
    The delivered Set A file is therefore the scheme's H7 output: 281 images
    recomputed by this script, 73 images imported from the saved H7 export.

Set B
    Caption generation for new images would need the 4B model, so H7 is not
    computable for Set B.  We deliver the D8/H0 baseline instead (5-fold score
    average, the CONTRACT section 3 protocol).  NOTE: this is a *different
    condition* from Set A and must not be compared to it directly.

Outputs
    preds\\AuroraAlign-HVRG_A.csv   (H7, the scheme's final re-ranked condition)
    preds\\AuroraAlign-HVRG_B.csv   (H0/D8 only, 5-fold average)
    reports\\_hvrg_run.json        (verification numbers used by the notes)

Usage
    python run_hvrg.py --split both
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(4)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_io as C  # noqa: E402

SCHEME = "AuroraAlign-HVRG"
H = C.ROOT / "AuroraAlign-HVRG"
H_SRC = H / "src"
sys.path.insert(0, str(H_SRC))
from models.adapters import ClassPrototypeModel  # noqa: E402  (HVRG src/models/adapters.py)

CDG_E3 = C.ROOT / "AuroraAlign-CDG" / "checkpoints" / "baseline" / "E3"
CLOUD = H / "runs" / "cloud_seed0_review_20261115" / "results"
D8_DIR = CLOUD / "d8_scores"
CAL_JSON = CLOUD / "phase6" / "calibration.json"
SEL_JSON = CLOUD / "phase6" / "selected_parameters.json"
SAVED = H / "runs" / "seed0_box_review_20261115" / "predictions.csv"
FOLDS = (0, 1, 2, 3, 4)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
def d8_recompute(emb: np.ndarray, fold: int, batch: int = 8192) -> Tuple[np.ndarray, dict]:
    """D8(z) = h @ p+ - h @ p-  exactly as src/models/d8.py."""
    ck = CDG_E3 / f"fold{fold}_seed0.pt"
    meta = json.loads(sorted(D8_DIR.glob(f"fold{fold}_seed0_*.json"))[0].read_text())
    state = torch.load(ck, map_location="cpu", weights_only=True)
    hidden, dim = state["image.fc1.weight"].shape
    model = ClassPrototypeModel(dim=dim, hidden=hidden).eval()
    model.load_state_dict(state, strict=True)
    parts = []
    with torch.inference_mode():
        for start in range(0, len(emb), batch):
            h, pos, neg = model(torch.from_numpy(np.asarray(emb[start:start + batch], np.float32)))
            parts.append((h @ pos - h @ neg).numpy())
    return np.concatenate(parts), meta


def cached_scores(fold: int) -> np.ndarray:
    p = sorted(D8_DIR.glob(f"fold{fold}_seed0_*.npz"))[0]
    return np.load(p, allow_pickle=False)["scores"]


def saved_predictions(method: str) -> Dict[str, Tuple[List, List]]:
    df = pd.read_csv(SAVED)
    df["image_id"] = df["image_id"].astype(str)
    out = {}
    for _, r in df[df.method == method].iterrows():
        out[r["image_id"]] = ([tuple(map(float, b)) for b in ast.literal_eval(r["selected_boxes"])],
                              [float(s) for s in ast.literal_eval(r["selected_scores"])])
    return out


# --------------------------------------------------------------------------- #
def run_set_a(win: C.ImageWindows, emb: np.ndarray, do_verify: bool) -> Tuple[Dict, Dict]:
    folds = C.folds()
    images = [str(i) for i in C.load_images("A")["image_id"]]
    cal = json.loads(CAL_JSON.read_text())
    sel = json.loads(SEL_JSON.read_text())
    lam = {(r["setting"], r["method"], int(r["fold"])): float(r["lambda_value"])
           for r in sel}
    print("[A] H7 lambdas (setting B):",
          {f: lam.get(("B", "H7", f)) for f in FOLDS}, flush=True)

    # ---- 1. D8 scores: cache vs checkpoint recomputation --------------------
    d8, verify = {}, {"checkpoints": [], "d8_cache_vs_recompute": {},
                      "h0_vs_saved": {}, "h7_vs_h0_equal_folds": {},
                      "h7_saved_used_images": 0, "n_images": len(images)}
    for f in FOLDS:
        ck = CDG_E3 / f"fold{f}_seed0.pt"
        meta = json.loads(sorted(D8_DIR.glob(f"fold{f}_seed0_*.json"))[0].read_text())
        s = sha256(ck)
        d8[f] = cached_scores(f)
        rec, _ = d8_recompute(emb, f)
        md = float(np.max(np.abs(rec - d8[f])))
        verify["checkpoints"].append({"fold": f, "file": ck.name, "sha256": s,
                                      "json_checkpoint_sha256": meta["checkpoint_sha256"],
                                      "sha_match": s == meta["checkpoint_sha256"]})
        verify["d8_cache_vs_recompute"][str(f)] = {
            "max_abs_delta": md, "corr": float(np.corrcoef(rec, d8[f])[0, 1])}
        print(f"[A] fold {f}: D8 cache vs checkpoint recompute max|d|={md:.3e}", flush=True)

    # ---- 2. H0 / calibrated scores, top-5 ----------------------------------
    h0 = {}
    for iid in images:
        f = int(folds[iid])
        rows = win.rows(iid)
        s = (d8[f][rows] - cal[str(f)]["base"]["mean"]) / cal[str(f)]["base"]["scale"]
        h0[iid] = C.topk_boxes(win.boxes(iid), s, k=5, iou=0.3)

    # ---- 3. regression against the scheme's saved H0 predictions -----------
    ref0 = saved_predictions("H0")
    ok = 0; maxd = 0.0; fails = []
    for iid in images:
        gb, gs = ref0[iid]
        b, s = h0[iid]
        same = np.allclose(np.asarray(gb, float), np.asarray(b, float), atol=1e-6) and len(gb) == len(b)
        d = float(np.max(np.abs(np.asarray(gs, float) - np.asarray(s, float)))) if len(gs) == len(s) else 9.9
        maxd = max(maxd, d)
        if same and d < 1e-6:
            ok += 1
        elif len(fails) < 5:
            fails.append({"image_id": iid, "boxes_equal": bool(same), "max_score_delta": d})
    verify["h0_vs_saved"] = {"images": len(images), "identical": ok,
                             "max_abs_score_delta": maxd, "fail_examples": fails}
    print(f"[A] H0 recomputed == saved H0 for {ok}/{len(images)} images, "
          f"max |d score|={maxd:.3e}", flush=True)

    # ---- 4. H7 = H0 wherever lambda == 0; fold 1 needs the saved export ----
    ref7 = saved_predictions("H7")
    results, fold_of = {}, {}
    lam_by_fold = {f: lam.get(("B", "H7", f)) for f in FOLDS}
    for f in FOLDS:
        imgs_f = [i for i in images if int(folds[i]) == f]
        if lam_by_fold[f] == 0.0:
            eq = 0
            for iid in imgs_f:
                b, s = h0[iid]
                gb, gs = ref7[iid]
                same = np.allclose(np.asarray(gb, float), np.asarray(b, float), atol=1e-6)
                eq += int(same)
                results[iid] = h0[iid]            # H7 == H0 exactly
                fold_of[iid] = f
            verify["h7_vs_h0_equal_folds"][str(f)] = {"images": len(imgs_f), "boxes_equal": eq,
                                                      "lambda": lam_by_fold[f]}
            print(f"[A] fold {f}: lambda=0 -> H7==H0 for {eq}/{len(imgs_f)} images", flush=True)
        else:
            # lambda != 0: the fused score cannot be recomputed (see module docstring).
            for iid in imgs_f:
                results[iid] = ref7[iid]
                fold_of[iid] = f
            verify["h7_saved_used_images"] += len(imgs_f)
            print(f"[A] fold {f}: lambda={lam_by_fold[f]} -> imported saved H7 "
                  f"predictions for {len(imgs_f)} images", flush=True)
    verify["saved_methods_available"] = ["H0", "H7", "gate_learned"]
    return results, {"fold_of": fold_of, "verify": verify}


def run_set_b() -> Dict:
    idxB = C.WORK / "data" / "setB_windows_index.csv"
    embB = C.WORK / "data" / "setB_emb.npy"
    if not idxB.exists() or not embB.exists():
        print("[B] Set B cache not ready", flush=True)
        return {}
    idx = pd.read_csv(idxB)
    idx["image_id"] = idx["image_id"].astype(str)
    if "scale" not in idx:
        idx["scale"] = "small"
    emb = np.load(embB).astype(np.float32)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    assert len(idx) == len(emb), (len(idx), len(emb))
    idx["row"] = np.arange(len(idx))
    win = C.ImageWindows(idx)
    images = [str(i) for i in C.load_images("B")["image_id"]]
    images = [i for i in images if len(win.rows(i))]
    print(f"[B] images={len(images)} windows={len(idx)}", flush=True)
    per_fold = [d8_recompute(emb, f)[0] for f in FOLDS]
    avg = np.mean(np.stack(per_fold, 0), 0)
    out = {}
    for i in images:
        rows = win.rows(i)
        out[i] = C.topk_boxes(win.boxes(i), avg[rows], k=5, iou=0.3)
    return out


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="both", choices=["A", "B", "both"])
    args = ap.parse_args()

    idx, emb = C.load_candidates()
    win = C.ImageWindows(idx)
    print(f"candidates: {len(idx)} rows, {len(win.image_ids())} images", flush=True)
    summary = {"scheme": SCHEME,
               "method": "H7 (setting B, seed0, per-fold inner-selected lambda)",
               "set_a_recipe": "folds lambda=0: this script; fold lambda=0.5: saved H7 export",
               "set_b_recipe": "H0/D8 only (caption fusion impossible on new images)"}

    if args.split in ("A", "both"):
        results, info = run_set_a(win, emb, True)
        gt = C.gt_boxes()
        m = C.localisation_metrics(results, gt)
        h0 = {}
        # recompute H0 metrics for the notes table
        folds = C.folds(); cal = json.loads(CAL_JSON.read_text())
        for iid in results:
            f = int(folds[iid]); rows = win.rows(iid)
            s = (cached_scores(f)[rows] - cal[str(f)]["base"]["mean"]) / cal[str(f)]["base"]["scale"]
            h0[iid] = C.topk_boxes(win.boxes(iid), s, k=5, iou=0.3)
        m_h0 = C.localisation_metrics(h0, gt)

        def macro(preds):
            out = {}
            for key in ("recall@1_iou0.3", "recall@5_iou0.3", "recall@1_iou0.5",
                        "recall@5_iou0.5", "mean_best_iou@5"):
                vals = []
                for f in FOLDS:
                    sub = {i: preds[i] for i in preds if int(folds[i]) == f}
                    vals.append(C.localisation_metrics(sub, gt).get(key, np.nan))
                out[key] = round(float(np.mean(vals)), 4)
            return out
        summary["A"] = {"n_images": len(results), **m, "h0_metrics": m_h0,
                        "macro": macro(results), "h0_macro": macro(h0),
                        "verify": info["verify"]}
        p = C.write_predictions(SCHEME, "A", results, fold_of=info["fold_of"], seed=0,
                                path=C.WORK / "preds" / f"{SCHEME}_A.csv")
        print("[A] wrote", p, f"({len(results)} images)", flush=True)
        print("[A] H7 pooled:", m, "macro:", summary["A"]["macro"], flush=True)
        print("[A] H0 pooled:", m_h0, "macro:", summary["A"]["h0_macro"], flush=True)
        summary["A"]["path"] = str(p)

    if args.split in ("B", "both"):
        preds = run_set_b()
        if preds:
            p = C.write_predictions(SCHEME, "B", preds, seed=-1,
                                    path=C.WORK / "preds" / f"{SCHEME}_B.csv")
            summary["B"] = {"n_images": len(preds), "path": str(p),
                            "protocol": "H0/D8 raw score average over 5 fold checkpoints "
                                        "(no caption fusion)"}
            print("[B] wrote", p, f"({len(preds)} images)", flush=True)

    out = C.WORK / "reports" / "_hvrg_run.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("HVRG_DONE", flush=True)


if __name__ == "__main__":
    main()
