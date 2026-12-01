"""AuroraAlign -> uniform top-5 box predictions for Sets A and B.

Scheme       : AuroraAlign (base, data-efficient local vision-language alignment)
Main config  : phase8 / config ``A6`` = dual adapter + T0 codes + hard negatives
               (``hard_neg="hard"``) + representation preservation (0.1) +
               multi-view consistency (0.5).  Reported in
               ``AuroraAlign/reports/Research_Conclusions.md`` §1 as
               "AuroraAlign (A6)" (R@5@0.5 = 0.387, R@5@0.3 = 0.920) and in
               ``reports/Ablation_Study.md`` row A6 (R@5@0.3 0.920 / R@5@0.5 0.387 /
               Mean IoU@5 0.472 / FPR 0.231).

Scoring (one sentence)
    S(z) = logsumexp_j <g_I(z), g_T(t+_j)> / tau - logsumexp_j <g_I(z), g_T(t-_j)> / tau
    with g_I / g_T the residual low-rank adapters stored in the checkpoint and
    tau = exp(logit_scale).  Implemented in
    ``AuroraAlign/Reproducible_Code/src/models/dual_adapter.py`` (``class_scores``,
    lines 53-58) and reproduced here by loading the checkpoint state_dict.

Protocol
    Set A : out-of-fold.  Image with ``outer_fold == f`` is scored only by the
            fold-f checkpoints; the three training seeds (0,1,2) are averaged
            inside the fold, matching the 15-run average of the reports.
    Set B : never-seen images, scored by the average of all 15 checkpoints
            (5 folds x 3 seeds), ``fold`` = -1  (the protocol of
            AuroraAlign-ECPR/experiments/infer_all_images.py for new images).

Outputs
    preds\\AuroraAlign_A.csv, preds\\AuroraAlign_B.csv   (columns of CONTRACT §4)

Usage
    python run_auroralign.py --split A
    python run_auroralign.py --split B
    python run_auroralign.py --split A --verify      # + per-checkpoint regression check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(4)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_io as C  # noqa: E402

SCHEME = "AuroraAlign"
AA = C.ROOT / "AuroraAlign"
AA_SRC = AA / "Reproducible_Code" / "src"
sys.path.insert(0, str(AA_SRC))

from core import all_cfg  # noqa: E402
from align_pipeline import AlignSpec, DataHub, paths  # noqa: E402
from models.dual_adapter import DualAdapter  # noqa: E402

PHASE = "phase8"
CONFIG = "A6"
SEEDS = (0, 1, 2)
FOLDS = (0, 1, 2, 3, 4)


# --------------------------------------------------------------------------- #
# text codes: exactly the codes `DataHub.codes(AlignSpec(codes="T0"))` returns
# --------------------------------------------------------------------------- #
class CodesHub(DataHub):
    """DataHub restricted to the text banks (avoids loading the 0.7 GB tables twice).

    ``codes()`` / ``_load_texts()`` are inherited unchanged from
    ``align_pipeline.DataHub`` (lines 125-131 and 153-160), so the code vectors are
    byte-identical to the ones the training/reporting pipeline used.
    """

    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.p = paths(cfg)
        self._load_texts()


# --------------------------------------------------------------------------- #
class CheckpointScorer:
    """Frozen-encoder + trained-adapter scorer for one saved AuroraAlign checkpoint.

    Mirrors ``experiments/regenerate_predictions.py`` (lines 49-70) so that a
    checkpoint is rebuilt exactly as the scheme rebuilt it when it wrote
    ``results/<phase>/predictions/*.csv``.
    """

    def __init__(self, path: Path, hub: CodesHub):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = ck["state_dict"]
        spec_d = ck["spec"]
        self.path = Path(path)
        self.spec = AlignSpec(**{k: v for k, v in spec_d.items()
                                 if k in AlignSpec.__dataclass_fields__})
        assert self.spec.codes != "learnable", "learnable prototypes not needed for A6"
        self.model = DualAdapter(
            dim=2048, hidden=self.spec.hidden, dropout=self.spec.dropout,
            image_side=self.spec.adapter in ("dual", "image"),
            text_side=self.spec.adapter in ("dual", "text"),
            learnable_temperature=("logit_scale" in sd))
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        assert not missing and not unexpected, (missing, unexpected)
        self.model.eval()
        tp, tn = hub.codes(self.spec)
        self.tp = torch.tensor(np.asarray(tp, dtype=np.float32))
        self.tn = torch.tensor(np.asarray(tn, dtype=np.float32))

    @torch.no_grad()
    def score(self, emb: np.ndarray, batch: int = 8192) -> np.ndarray:
        out = []
        for i in range(0, len(emb), batch):
            z = torch.tensor(np.asarray(emb[i:i + batch], dtype=np.float32))
            r = self.model(z, self.tp, self.tn)
            out.append(r["score"].numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)


def ckpt_path(fold: int, seed: int) -> Path:
    return AA / "checkpoints" / PHASE / f"{CONFIG}_f{fold}_s{seed}.pt"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
def score_images(win: C.ImageWindows, emb: np.ndarray, images: List[str],
                 scorers: List[CheckpointScorer]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Return per-image row slices + per-checkpoint score per row (seed/fold averaged later)."""
    rows = np.concatenate([win.rows(i) for i in images]) if images else np.zeros(0, int)
    z = emb[rows]
    per_ck = [s.score(z) for s in scorers]
    return rows, per_ck


def top5_per_image(win: C.ImageWindows, images: List[str], rows: np.ndarray,
                   scores: np.ndarray, iou: float = C.NMS_IOU, k: int = C.TOPK):
    out = {}
    cursor = 0
    for i in images:
        n = len(win.rows(i))
        s = scores[cursor:cursor + n]
        cursor += n
        out[i] = C.topk_boxes(win.boxes(i), s, k=k, iou=iou)
    assert cursor == len(rows)
    return out


# --------------------------------------------------------------------------- #
def run_set_a(win, emb, hub, do_verify: bool) -> Tuple[Dict, Dict]:
    folds = C.folds()
    images = [str(i) for i in C.load_images("A")["image_id"]]
    missing = [i for i in images if len(win.rows(i)) == 0]
    print(f"[A] images={len(images)} without candidates={len(missing)}", flush=True)

    scorers = {(f, s): CheckpointScorer(ckpt_path(f, s), hub) for f in FOLDS for s in SEEDS}
    spec0 = scorers[(0, 0)].spec
    print("[A] A6 spec:", spec0, flush=True)

    results, fold_of = {}, {}
    verify = {"n_ckpt": 0, "n_images": 0, "box_matches": 0, "max_score_delta": 0.0,
              "fails": [], "report_protocol": {}}
    seed0_preds = {}
    gt_all = C.gt_boxes()
    per_run_metrics = []

    for f in FOLDS:
        t0 = time.time()
        imgs_f = [i for i in images if folds.get(i) == f]
        rows, per_ck = score_images(win, emb, imgs_f, [scorers[(f, s)] for s in SEEDS])
        avg = np.mean(np.stack(per_ck, axis=0), axis=0)
        preds = top5_per_image(win, imgs_f, rows, avg)
        for i in imgs_f:
            results[i] = preds[i]
            fold_of[i] = f

        if do_verify:
            # reproduce every one of the 15 saved per-checkpoint prediction files
            for k, s in enumerate(SEEDS):
                ref_p = AA / "results" / PHASE / "predictions" / f"{CONFIG}_f{f}_s{s}.csv"
                if not ref_p.exists():
                    verify["fails"].append(f"missing reference {ref_p.name}")
                    continue
                ref = pd.read_csv(ref_p)
                verify["n_ckpt"] += 1
                mine = top5_per_image(win, imgs_f, rows, per_ck[k])
                if s == 0:
                    seed0_preds.update(mine)
                # metrics of THIS single checkpoint on THIS fold == one row of the
                # scheme's own results/phase8/runs.csv
                mt = C.localisation_metrics(mine, {i: gt_all[i] for i in imgs_f if i in gt_all})
                per_run_metrics.append(mt)
                for i in imgs_f:
                    g = ref[ref.image_id.astype(str) == i].sort_values("rank")
                    verify["n_images"] += 1
                    b, sc = mine[i]
                    if len(g) != len(b):
                        verify["fails"].append(f"{ref_p.name}:{i} n={len(g)} vs {len(b)}")
                        continue
                    rb = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
                    ok_box = np.allclose(rb, np.asarray(b, float), atol=1e-6)
                    d = float(np.max(np.abs(g["score"].to_numpy(float) - np.asarray(sc, float))))
                    verify["max_score_delta"] = max(verify["max_score_delta"], d)
                    if ok_box and d < 1e-3:
                        verify["box_matches"] += 1
                    else:
                        verify["fails"].append(f"{ref_p.name}:{i} box_ok={ok_box} d={d:.2e}")
        print(f"[A] fold {f}: {len(imgs_f)} images scored in {time.time() - t0:.1f}s", flush=True)

    gt = C.gt_boxes()
    metrics = C.localisation_metrics(results, gt)
    metrics_seed0 = C.localisation_metrics(seed0_preds, gt) if seed0_preds else {}
    # per-fold macro average (the reports' table averages over runs, not images)
    macro = {}
    for k in ("recall@1_iou0.3", "recall@5_iou0.3", "recall@5_iou0.5", "mean_best_iou@5"):
        vals = []
        for f in FOLDS:
            sub = {i: results[i] for i in results if fold_of[i] == f}
            vals.append(C.localisation_metrics(sub, gt).get(k, np.nan))
        macro[k] = round(float(np.mean(vals)), 4)
    print("[A] OOF (seed-averaged, pooled):", metrics, flush=True)
    print("[A] OOF (seed-averaged, per-fold macro):", macro, flush=True)
    if metrics_seed0:
        print("[A] OOF (seed 0 only, pooled):", metrics_seed0, flush=True)
    if do_verify:
        print(f"[A] verify: {verify['box_matches']}/{verify['n_images']} image predictions "
              f"identical to the scheme's own CSVs over {verify['n_ckpt']} checkpoints, "
              f"max |dscore|={verify['max_score_delta']:.3e}", flush=True)
        if verify["fails"]:
            print("[A] verify failures:", verify["fails"][:5], flush=True)
        keys = ("recall@1_iou0.3", "recall@5_iou0.3", "recall@5_iou0.5", "mean_best_iou@5")
        verify["report_protocol"] = {
            k: round(float(np.mean([m[k] for m in per_run_metrics])), 4) for k in keys}
        print("[A] reproduction of the reports' protocol (mean over 15 runs):",
              verify["report_protocol"], flush=True)
    return results, {"fold_of": fold_of, "metrics": metrics, "metrics_seed0": metrics_seed0,
                     "macro": macro, "verify": verify}


def run_set_b(hub, all_scorers) -> Dict:
    idxB = C.WORK / "data" / "setB_windows_index.csv"
    embB = C.WORK / "data" / "setB_emb.npy"
    if not idxB.exists() or not embB.exists():
        print("[B] setB cache not ready:", idxB.exists(), embB.exists(), flush=True)
        return {}
    idx = pd.read_csv(idxB)
    idx["image_id"] = idx["image_id"].astype(str)
    for col in ("scale", "patch_size", "stride"):
        if col not in idx:
            idx[col] = "small"
    emb = np.load(embB).astype(np.float32)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
    assert len(idx) == len(emb), (len(idx), len(emb))
    idx["row"] = np.arange(len(idx))
    win = C.ImageWindows(idx)
    images = [str(i) for i in C.load_images("B")["image_id"]]
    images = [i for i in images if len(win.rows(i))]
    print(f"[B] images={len(images)} windows={len(idx)} "
          f"per_image={ {i: len(win.rows(i)) for i in images} }", flush=True)
    rows, per_ck = score_images(win, emb, images, all_scorers)
    avg = np.mean(np.stack(per_ck, axis=0), axis=0)
    preds = top5_per_image(win, images, rows, avg)
    print("[B] scored with", len(all_scorers), "checkpoints (5 folds x 3 seeds)", flush=True)
    return preds


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="A", choices=["A", "B", "both"])
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = all_cfg()
    hub = CodesHub(cfg)
    summary = {}

    if args.split in ("A", "B", "both"):
        idx, emb = C.load_candidates()
        win = C.ImageWindows(idx)
        print(f"candidates: {len(idx)} rows, {len(win.image_ids())} images", flush=True)
    else:
        idx, emb, win = None, None, None

    if args.split in ("A", "both"):
        results, info = run_set_a(win, emb, hub, args.verify)
        p = C.write_predictions(SCHEME, "A", results, fold_of=info["fold_of"], seed=-1,
                                path=C.WORK / "preds" / f"{SCHEME}_A.csv")
        print("[A] wrote", p, f"({len(results)} images)", flush=True)
        summary["A"] = {k: v for k, v in info.items() if k != "fold_of"}
        summary["A"]["n_images"] = len(results)
        summary["A"]["path"] = str(p)

    if args.split in ("B", "both"):
        all_scorers = [CheckpointScorer(ckpt_path(f, s), hub) for f in FOLDS for s in SEEDS]
        preds = run_set_b(hub, all_scorers)
        if preds:
            p = C.write_predictions(SCHEME, "B", preds, seed=-1,
                                    path=C.WORK / "preds" / f"{SCHEME}_B.csv")
            print("[B] wrote", p, f"({len(preds)} images)", flush=True)
            summary["B"] = {"n_images": len(preds), "path": str(p),
                            "protocol": "15-checkpoint (5 folds x 3 seeds) score average"}

    ck = ckpt_path(0, 0)
    summary["checkpoint_example"] = {"path": str(ck), "sha256": sha256(ck)}
    out = Path(args.out) if args.out else (C.WORK / "reports" / "_auroralign_run.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("AURORALIGN_DONE", flush=True)


if __name__ == "__main__":
    main()
