"""AuroraAlign-ECPR -- unified top-5 box inference for the 9-scheme comparison.

What the scheme actually is
---------------------------
AuroraAlign-ECPR ("evidence-constrained pairwise ranking") never trained its own
box regressor.  Its localiser is the **D8** non-language prototype baseline
(`src/models/d8.py`): frozen Qwen3-VL-Embedding-2B patch vector z -> residual
adapter h -> ``score = h . pos - h . neg`` (cosine with two class prototypes).
Everything the project adds on top (4B pairwise teacher, Bradley-Terry graph
ranking, gating) re-ranks *whole images* or candidates only inside an already
selected top-10; the `runs_v2` protocol does not emit new boxes at all.

The D8 checkpoints themselves are not in this archive (only
``checkpoints/D8/fold{0..4}_seed0.provenance.json`` remain).  Each provenance
file records ``checkpoint_sha256``; those five hashes are byte-identical to
``AuroraAlign-CDG/checkpoints/baseline/E3/fold{0..4}_seed0.pt`` (verified below
at runtime with hashlib, and by the parent agent with Get-FileHash).  `d8.py`'s
docstring says the same thing: "loaded from the audited CDG checkpoints".
So the D8 scorer is reconstructed from those audited E3 weights -- no re-training,
no substitution.

Protocol
--------
Set A (354 in-domain images) : out-of-fold, image of ``outer_fold == f`` is
    scored only by fold-f D8.
Set B (8 never-encoded images): mean of the five fold scores, the protocol of
    ``AuroraAlign-ECPR/experiments/infer_all_images.py`` (5-fold ensemble).
Post-processing identical to every project: ``topk_boxes(k=5, iou=0.3)``.

Checks written by this script
-----------------------------
1. checkpoint sha256 == provenance sha256 (5/5).
2. strict numeric reproduction against
   ``AuroraAlign-CDG/results/phase0b/predictions/E3/fold*_seed0.csv``
   (every candidate score + the NMS top-5 boxes).
3. loose reproduction against ``/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/data_inference/predictions.csv``
   (the project's own 65-window whole-archive inference; different protocol).
4. Set-A OOF metrics + per-fold comparison with ECPR's own
   ``results/phase0/d8_baseline.csv`` and ``results/phase11/folds.csv``.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_io as C  # noqa: E402

ECPR = C.ROOT / "AuroraAlign-ECPR"
ECPR_SRC = ECPR / "src"
sys.path.insert(0, str(ECPR_SRC))
from models.adapters import ClassPrototypeModel  # noqa: E402  (ECPR's own code)

CDG_E3 = C.ROOT / "AuroraAlign-CDG" / "checkpoints" / "baseline" / "E3"
CDG_PRED = C.ROOT / "AuroraAlign-CDG" / "results" / "phase0b" / "predictions" / "E3"
DATA_INF = C.ROOT / "data_inference" / "predictions.csv"
SCHEME = "AuroraAlign-ECPR"
REPORT_DIR = C.WORK / "reports"
CHECKS_JSON = REPORT_DIR / "_ecpr_checks.json"

N_FOLDS = 5
SEED = 0


# --------------------------------------------------------------------------- #
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_provenance(fold: int) -> dict:
    return json.loads((ECPR / "checkpoints" / "D8" / f"fold{fold}_seed{SEED}.provenance.json")
                      .read_text(encoding="utf-8"))


def d8_scorer(fold: int):
    """Exact mirror of `AuroraAlign-ECPR/src/models/d8.py::D8Scorer`, path overridden.

    D8Scorer resolves `p['d8_checkpoints']` from the Linux-only configs/paths.yaml,
    and the .pt files were not shipped in this archive; the provenance-audited
    CDG E3 weights are loaded instead (byte-identical, see sha256 table below).
    """
    path = CDG_E3 / f"fold{fold}_seed{SEED}.pt"
    model = ClassPrototypeModel(dim=2048, hidden=256, dropout=0.1, gamma_init=0.1)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
    model.eval()
    return model, path


@torch.no_grad()
def score_model(model, emb: np.ndarray) -> np.ndarray:
    z = torch.tensor(np.asarray(emb, dtype=np.float32))
    h, pos, neg = model(z)          # d8.py: h, pos, neg = self.model(z)
    return (h @ pos - h @ neg).cpu().numpy().astype(np.float64)


def top5(boxes: np.ndarray, scores: np.ndarray):
    return C.topk_boxes(boxes, scores, k=C.TOPK, iou=C.NMS_IOU)


# --------------------------------------------------------------------------- #
def check_cdg_e3(idx: pd.DataFrame, scores_by_fold: dict, folds: dict) -> dict:
    """Strict reproduction of the audited CDG E3 per-fold prediction files."""
    key_of = {}
    for r, (iid, x0, y0, x1, y1) in enumerate(zip(
            idx.image_id, idx.xmin, idx.ymin, idx.xmax, idx.ymax)):
        key_of[(str(iid), round(float(x0), 3), round(float(y0), 3),
                round(float(x1), 3), round(float(y1), 3))] = r

    out = {"files": [], "n_images": 0, "n_rows": 0,
           "max_abs_score_delta": 0.0, "score_match_1e-3": 0,
           "top5_box_match_images": 0, "top5_box_mismatch_images": [],
           "top5_score_max_delta": 0.0}
    win = C.ImageWindows(idx)
    for fold in range(N_FOLDS):
        f = CDG_PRED / f"fold{fold}_seed{SEED}.csv"
        df = pd.read_csv(f)
        s = scores_by_fold[fold]
        diffs, hits = [], 0
        for iid, x0, y0, x1, y1, sc in zip(df.image_id, df.xmin, df.ymin, df.xmax,
                                           df.ymax, df.score):
            r = key_of.get((str(iid), round(float(x0), 3), round(float(y0), 3),
                            round(float(x1), 3), round(float(y1), 3)))
            if r is None:
                raise KeyError(f"candidate not found: {iid} {x0} {y0} {x1} {y1}")
            d = abs(float(s[r]) - float(sc))
            diffs.append(d)
            hits += int(d < 1e-3)
        diffs = np.asarray(diffs)
        # top-5 after NMS, recomputed from the CSV's own scores and from ours
        for iid, g in df.groupby("image_id"):
            g = g[g.top_k_after_nms == 1].sort_values("candidate_rank").head(C.TOPK)
            ref_b = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
            ref_s = g.score.to_numpy(float)
            rows = win.rows(str(iid))
            my_b, my_s = top5(win.boxes(str(iid)), s[rows])
            my_b = np.asarray(my_b, float)
            same = (my_b.shape == ref_b.shape and
                    np.allclose(np.round(my_b, 3), np.round(ref_b, 3), atol=1e-6))
            out["n_images"] += 1
            if same:
                out["top5_box_match_images"] += 1
                out["top5_score_max_delta"] = max(
                    out["top5_score_max_delta"],
                    float(np.max(np.abs(np.asarray(my_s) - ref_s))) if len(ref_s) else 0.0)
            else:
                out["top5_box_mismatch_images"].append(f"fold{fold}:{iid}")
        out["n_rows"] += int(len(df))
        out["max_abs_score_delta"] = max(out["max_abs_score_delta"], float(diffs.max()))
        out["score_match_1e-3"] += int(hits)
        out["files"].append({"file": f.name, "rows": int(len(df)),
                             "images": int(df.image_id.nunique()),
                             "max_abs_score_delta": float(diffs.max()),
                             "score_match_1e-3": int(hits)})
    return out


def check_data_inference(idx: pd.DataFrame, scores_by_fold: dict) -> dict:
    """Loose check against ECPR's own whole-archive inference (65-window protocol).

    For every Set-A image, data_inference scored 65 windows (medium 110/55 +
    large 176/88) with the 5-fold mean and kept the NMS top-5.  Those 65 windows
    are a subset of our 234-window candidate table, so we can compare the scores
    of the *same* windows and re-run the 65-window protocol.

    Two groups matter:
      * the 204 non-GT images were read from the same clean files we use, so a
        score difference can only come from re-encoding the crop;
      * the 150 GT images were read from ``.../boxed/<id>.jpg`` (the annotation
        rectangle burned into the pixels), so their scores are NOT comparable.
    """
    if not DATA_INF.exists():
        return {"available": False}
    df = pd.read_csv(DATA_INF)
    df["_rel"] = [str(r).replace("\\", "/") for r in df.relative]
    df["stem"] = [r.rsplit("/", 1)[-1].rsplit(".", 1)[0] for r in df._rel]
    df = df.drop_duplicates("stem").set_index("stem")

    # candidate rows of the 65-window protocol = medium + large
    ml = idx[idx.scale.isin(("medium", "large"))]
    rows_of = {str(k): g["row"].to_numpy() for k, g in ml.groupby("image_id")}
    boxes_of = {str(k): g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
                for k, g in ml.groupby("image_id")}

    mean_score = np.mean([scores_by_fold[f] for f in range(N_FOLDS)], axis=0)

    recs = []
    for iid, rows in rows_of.items():
        if iid not in df.index:
            continue
        rec = df.loc[iid]
        rows = np.asarray(rows)
        key = {(round(float(b[0]), 3), round(float(b[1]), 3),
                round(float(b[2]), 3), round(float(b[3]), 3)): r
               for b, r in zip(boxes_of[iid], rows)}
        ref_b, ref_s = [], []
        for k in range(1, C.TOPK + 1):
            b = rec.get(f"top{k}_box")
            s = rec.get(f"top{k}_score")
            if not isinstance(b, str):
                continue
            ref_b.append(tuple(round(float(v), 3) for v in b.split()))
            ref_s.append(float(s))
        got = [key.get(b) for b in ref_b]
        if any(g is None for g in got):
            continue                     # window protocol mismatch, skip image
        d = np.abs(np.asarray([mean_score[g] for g in got], float) - np.asarray(ref_s, float))
        my_b, _ = top5(boxes_of[iid], mean_score[rows])
        mine = [tuple(round(float(v), 3) for v in b) for b in my_b]
        recs.append({"image_id": iid, "boxed_copy": "/boxed/" in rec._rel,
                     "their_top1_box": ref_b[0], "my_top1_box": mine[0],
                     "top1_box_same": mine[0] == ref_b[0],
                     "all5_boxes_same": mine == ref_b,
                     "n_boxes": len(ref_b),
                     "top1_delta": float(d[0]), "max_delta": float(d.max()),
                     "delta": d.tolist()})

    R = pd.DataFrame(recs)
    out = {"available": True, "n_images_compared": int(len(R)),
           "n_boxes_compared": int(R.n_boxes.sum()),
           "group_definition": ("clean_copy = non-GT images read from the same file; "
                                "boxed_copy = GT images inferred by data_inference from "
                                "data_inference/.../boxed/*.jpg with the GT rectangle drawn on"),
           "groups": {}}
    for g, name in ((R[~R.boxed_copy], "clean_copy"), (R[R.boxed_copy], "boxed_copy")):
        if not len(g):
            continue
        out["groups"][name] = {
            "n_images": int(len(g)),
            "top1_box_same_images": int(g.top1_box_same.sum()),
            "all5_boxes_same_images": int(g.all5_boxes_same.sum()),
            "max_delta_median": round(float(g.max_delta.median()), 4),
            "max_delta_max": round(float(g.max_delta.max()), 4),
            "n_images_max_delta_lt_1e-3": int((g.max_delta < 1e-3).sum()),
            "n_images_max_delta_lt_0.05": int((g.max_delta < 0.05).sum()),
            "n_images_max_delta_gt_1": int((g.max_delta > 1).sum())}
    out["overall"] = {"top1_box_same_images": int(R.top1_box_same.sum()),
                      "all5_boxes_same_images": int(R.all5_boxes_same.sum()),
                      "max_abs_score_delta": round(float(R.max_delta.max()), 4)}
    return out


def compare_ecpr_reported(met: dict) -> dict:
    """Diff our per-fold numbers against the numbers ECPR itself saved."""
    out = {}
    f = ECPR / "results" / "phase0" / "d8_baseline.csv"
    if f.exists():
        ref = pd.read_csv(f).set_index("fold")
        rows = []
        for fold in range(N_FOLDS):
            m = met["per_fold"][fold]
            r = ref.loc[fold]
            rows.append({
                "fold": fold,
                "mine_recall@5_iou0.5": m["recall@5_iou0.5"],
                "ecpr_recall@5_iou0.5": float(r["recall@5_iou0.5"]),
                "d_recall@5_iou0.5": round(m["recall@5_iou0.5"] - float(r["recall@5_iou0.5"]), 4),
                "mine_mean_best_iou@5": m["mean_best_iou@5"],
                "ecpr_mean_best_iou@5": float(r["mean_best_iou@5"]),
                "d_mean_best_iou@5": round(m["mean_best_iou@5"] - float(r["mean_best_iou@5"]), 4),
                "n_pos": int(m["n_pos_images"])})
        out["phase0_d8_baseline_per_fold"] = rows
    f = ECPR / "results" / "phase11" / "summary.csv"
    if f.exists():
        s = pd.read_csv(f)
        row = s[s.method == "D8"].iloc[0]
        macro = {
            "recall@5_iou0.5": round(float(np.mean([met["per_fold"][k]["recall@5_iou0.5"]
                                                    for k in range(N_FOLDS)])), 4),
            "recall@1_iou0.5": round(float(np.mean([met["per_fold"][k]["recall@1_iou0.5"]
                                                    for k in range(N_FOLDS)])), 4),
            "mean_best_iou@5": round(float(np.mean([met["per_fold"][k]["mean_best_iou@5"]
                                                    for k in range(N_FOLDS)])), 4)}
        out["phase11_summary_D8"] = {
            "ecpr_reported": {k: float(row[k]) for k in macro},
            "my_fold_macro_average": macro,
            "my_pooled_150": {k: met["overall"][k] for k in macro}}
    return out


# --------------------------------------------------------------------------- #
def metric_table(preds: dict, gt: dict, images_by_fold: dict) -> dict:
    allmet = C.localisation_metrics(preds, gt)
    per_fold = {}
    for f, ids in images_by_fold.items():
        sub = {i: preds[i] for i in ids if i in preds}
        per_fold[f] = C.localisation_metrics(sub, gt)
    return {"overall": allmet, "per_fold": per_fold}


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)

    idx, emb = C.load_candidates()
    win = C.ImageWindows(idx)
    imgs = C.load_images("A")
    gt = C.gt_boxes()
    fold_of = C.folds()
    print(f"candidates={len(idx)} images={idx.image_id.nunique()} emb={emb.shape}", flush=True)

    # ---- 1. checkpoint provenance ---------------------------------------- #
    prov_rows, scores_by_fold = [], {}
    for fold in range(N_FOLDS):
        prov = load_provenance(fold)
        model, path = d8_scorer(fold)
        h = sha256_file(path)
        ok = (h == prov["checkpoint_sha256"])
        prov_rows.append({"fold": fold, "checkpoint": str(path), "sha256": h,
                          "ecpr_provenance_sha256": prov["checkpoint_sha256"],
                          "byte_identical": bool(ok),
                          "method": prov["checkpoint_metadata"]["method"],
                          "best_epoch": prov["checkpoint_metadata"]["best_epoch"]})
        if not ok:
            raise SystemExit(f"sha256 mismatch fold{fold}: {h} != {prov['checkpoint_sha256']}")
        scores_by_fold[fold] = score_model(model, emb)
        print(f"fold{fold} scored  ckpt_sha={h[:12]}..  "
              f"provenance={prov['checkpoint_metadata']['method']} "
              f"epoch={prov['checkpoint_metadata']['best_epoch']}", flush=True)

    # ---- 2. Set A OOF predictions ---------------------------------------- #
    results, fold_used = {}, {}
    for _, r in imgs.iterrows():
        iid = str(r["image_id"])
        f = int(fold_of[iid])
        rows = win.rows(iid)
        b, s = top5(win.boxes(iid), scores_by_fold[f][rows])
        results[iid] = (b, s)
        fold_used[iid] = f
    pA = C.write_predictions(scheme=SCHEME, split="A", results=results,
                             fold_of=fold_used, seed=SEED,
                             path=C.WORK / "preds" / f"{SCHEME}_A.csv")
    print(f"wrote {pA} images={len(results)} rows={sum(len(v[0]) for v in results.values())}",
          flush=True)

    images_by_fold = {f: [str(i) for i in imgs[imgs.outer_fold == f].image_id]
                      for f in range(N_FOLDS)}
    met = metric_table(results, gt, images_by_fold)
    print("SetA OOF:", json.dumps(met["overall"], ensure_ascii=False), flush=True)
    for f in range(N_FOLDS):
        print(f"  fold{f}:", json.dumps(met["per_fold"][f], ensure_ascii=False), flush=True)

    # ---- 3. checks -------------------------------------------------------- #
    cdg = check_cdg_e3(idx, scores_by_fold, fold_of)
    print("CDG-E3 strict:", json.dumps({k: v for k, v in cdg.items() if k != "files"},
                                       ensure_ascii=False), flush=True)
    dainf = check_data_inference(idx, scores_by_fold)
    print("data_inference loose:", json.dumps(dainf, ensure_ascii=False), flush=True)
    reported = compare_ecpr_reported(met)
    print("vs ECPR reported:", json.dumps(reported, ensure_ascii=False), flush=True)

    # ---- 4. Set B --------------------------------------------------------- #
    setb_idx = C.WORK / "data" / "setB_windows_index.csv"
    setb_emb = C.WORK / "data" / "setB_emb.npy"
    setb = {"available": setb_idx.exists() and setb_emb.exists()}
    if setb["available"]:
        bidx = pd.read_csv(setb_idx)
        bidx["image_id"] = bidx["image_id"].astype(str)
        bidx["row"] = np.arange(len(bidx))
        bemb = np.load(setb_emb).astype(np.float32)
        assert len(bidx) == len(bemb), (len(bidx), len(bemb))
        bemb = C.l2(bemb)
        # protocol: mean of the five fold scores (infer_all_images.py on new data)
        bfold_scores = [score_model(d8_scorer(f)[0], bemb) for f in range(N_FOLDS)]
        bmean = np.mean(bfold_scores, axis=0)
        bres = {}
        for iid, g in bidx.groupby("image_id"):
            b, s = top5(g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float),
                        bmean[g["row"].to_numpy()])
            bres[iid] = (b, s)
        pB = C.write_predictions(scheme=SCHEME, split="B", results=bres,
                                 fold_of={i: -1 for i in bres}, seed=SEED,
                                 path=C.WORK / "preds" / f"{SCHEME}_B.csv")
        setb.update({"n_images": len(bres),
                     "n_windows": int(len(bidx)),
                     "windows_per_image": {str(k): int(v) for k, v in
                                           bidx.groupby("image_id").size().items()},
                     "per_image_top1": {str(k): {"box": [float(x) for x in v[0][0]],
                                                 "score": float(v[1][0])}
                                        for k, v in bres.items() if v[0]},
                     "protocol": "5-fold mean score over shared 64/110/176 windows",
                     "path": str(pB)})
        print(f"wrote {pB} images={len(bres)}", flush=True)
    else:
        setb["note"] = "setB_windows_index.csv / setB_emb.npy not present yet"
        print("SETB_MISSING", flush=True)

    checks = {"scheme": SCHEME, "runtime_s": round(time.time() - t0, 1),
              "checkpoints": prov_rows,
              "setA": {"n_images": len(results),
                       "rows": sum(len(v[0]) for v in results.values()),
                       "metrics": met},
              "cdg_e3_strict": cdg,
              "data_inference_loose": dainf,
              "vs_ecpr_reported": reported,
              "setB": setb}
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKS_JSON.write_text(json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf-8")
    print("ECPR_DONE", flush=True)


if __name__ == "__main__":
    main()
