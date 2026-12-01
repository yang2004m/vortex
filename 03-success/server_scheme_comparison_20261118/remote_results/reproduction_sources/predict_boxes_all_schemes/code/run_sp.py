"""AuroraAlign-SP -> uniform top-5 box predictions for Sets A and B.

Scheme identity and the substitution that this file makes
---------------------------------------------------------
AuroraAlign-SP is a *diagnostic* follow-up of the base AuroraAlign line: it
injects itself into the base data hub, candidate table, folds and metrics
(``src/sp/pipeline.py`` lines 37-40: ``from align_pipeline import DataHub,
evaluate_fold``) and asks whether semantic relations between the scientific
morphology texts survive training and translate into text-conditioned
localisation.

Its own localisation model is ``B3_dual`` (``Spec(adapter="dual",
codes="T0")``, ``experiments/phase1_baselines.py`` line 47), i.e. exactly the
base-project ``P2_dual`` recipe: ``DualAdapter`` on both sides, T0 scientific
bank, the base ``align_loss``, 120 epochs / early stop on the inner-validation
Recall@5(IoU0.3).  The TSRP relation-loss module is switched off in the final
per-fold selection: ``results/phase2/selected.csv`` selects
``variant=combined, lam=0.0`` for all 5 folds, which reduces to ``B3_dual``.

**No SP-trained checkpoint was ever written to disk.**  Evidence:
  * ``AuroraAlign-SP/checkpoints/`` is empty and the whole project tree
    contains no ``*.pt`` / ``*.npz`` / ``*.pth`` file;
  * ``src/sp/pipeline.py::train_fold`` returns the model object and never saves
    it; ``configs/sp.yaml`` declares ``out_checkpoints`` but no script writes
    there;
  * ``results/phase0/checkpoint_inventory.csv`` lists 495 checkpoints, all of
    which are *base-project* paths (``phase1/...``, ``phase2/P2_dual...``,
    ``phase3/P3_hard...``), i.e. the Phase-0 audit read base checkpoints.

Therefore this runner uses the closest persisted model, the base-project
``AuroraAlign/checkpoints/phase2/P2_dual_f{fold}_s{seed}.pt`` (the exact
architecture / text bank / loss of SP's ``B3_dual``), and the substitution is
documented in ``reports/AuroraAlign-SP_notes.md``.  Agreement with SP's own
reported numbers is quantified there: SP ``B3_dual`` test
R@5@IoU0.3=0.9266 / R@5@IoU0.5=0.4113 / MeanBestIoU@5=0.4802
(``results/phase1/summary.csv``, mean over 5 folds x 2 seeds), while this
runner's OOF value on the same 354 images is reported by the script.

Scoring (one sentence)
    S(z) = logsumexp_j <g_I(z), g_T(t+_j)> / tau
         - logsumexp_j <g_I(z), g_T(t-_j)> / tau,   tau = exp(logit_scale)
    (``AuroraAlign/Reproducible_Code/src/models/dual_adapter.py`` lines 53-63;
    reproduced by loading the checkpoint's ``state_dict``).

Protocol
    Set A : out-of-fold, image with outer_fold f scored only by fold-f
            checkpoints; seeds (0,1) averaged - the 2-seed protocol of SP's
            ``experiments/phase1_baselines.py``.
    Set B : new images, score average over all 5 folds x 2 seeds, fold = -1.

Outputs
    preds\\AuroraAlign-SP_A.csv, preds\\AuroraAlign-SP_B.csv
    reports\\_sp_run.json

Usage
    python run_sp.py --split both [--verify]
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

SCHEME = "AuroraAlign-SP"
AA = C.ROOT / "AuroraAlign"
AA_SRC = AA / "Reproducible_Code" / "src"
sys.path.insert(0, str(AA_SRC))

from core import all_cfg  # noqa: E402
from align_pipeline import AlignSpec, DataHub, paths  # noqa: E402
from models.dual_adapter import DualAdapter  # noqa: E402

PHASE = "phase2"
CONFIG = "P2_dual"          # == SP spec B3_dual
SEEDS = (0, 1)              # SP phase1 trained seeds 0 and 1
FOLDS = (0, 1, 2, 3, 4)


class CodesHub(DataHub):
    """DataHub restricted to the text banks (avoids reloading the big tables)."""

    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.p = paths(cfg)
        self._load_texts()


class CheckpointScorer:
    """Same reconstruction as AuroraAlign/experiments/regenerate_predictions.py."""

    def __init__(self, path: Path, hub: CodesHub):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = ck["state_dict"]
        spec_d = ck["spec"]
        self.path = Path(path)
        self.spec = AlignSpec(**{k: v for k, v in spec_d.items()
                                 if k in AlignSpec.__dataclass_fields__})
        assert self.spec.codes != "learnable"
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
            out.append(self.model(z, self.tp, self.tn)["score"].numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)


def ckpt_path(fold: int, seed: int) -> Path:
    return AA / "checkpoints" / PHASE / f"{CONFIG}_f{fold}_s{seed}.pt"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def top5(win: C.ImageWindows, images: List[str], rows: np.ndarray,
         scores: np.ndarray) -> Dict:
    out, cur = {}, 0
    for i in images:
        n = len(win.rows(i))
        out[i] = C.topk_boxes(win.boxes(i), scores[cur:cur + n], k=5, iou=0.3)
        cur += n
    assert cur == len(rows)
    return out


# --------------------------------------------------------------------------- #
def run_set_a(win, emb, hub, do_verify: bool) -> Tuple[Dict, Dict]:
    folds = C.folds()
    images = [str(i) for i in C.load_images("A")["image_id"]]
    scorers = {(f, s): CheckpointScorer(ckpt_path(f, s), hub) for f in FOLDS for s in SEEDS}
    print("[A] P2_dual spec:", scorers[(0, 0)].spec, flush=True)

    results, fold_of = {}, {}
    verify = {"n_files": 0, "n_images": 0, "identical": 0, "max_score_delta": 0.0,
              "fails": [], "per_run_metrics": []}
    seed0 = {}
    gt_all = C.gt_boxes()
    for f in FOLDS:
        t0 = time.time()
        imgs_f = [i for i in images if folds.get(i) == f]
        rows = np.concatenate([win.rows(i) for i in imgs_f])
        z = emb[rows]
        per_ck = [scorers[(f, s)].score(z) for s in SEEDS]
        avg = np.mean(np.stack(per_ck, 0), 0)
        preds = top5(win, imgs_f, rows, avg)
        for i in imgs_f:
            results[i] = preds[i]
            fold_of[i] = f

        if do_verify:
            for k, s in enumerate(SEEDS):
                ref_p = AA / "results" / PHASE / "predictions" / f"{CONFIG}_f{f}_s{s}.csv"
                if not ref_p.exists():
                    verify["fails"].append(f"missing {ref_p.name}")
                    continue
                mine = top5(win, imgs_f, rows, per_ck[k])
                if s == 0:
                    seed0.update(mine)
                mt = C.localisation_metrics(mine, {i: gt_all[i] for i in imgs_f if i in gt_all})
                verify["per_run_metrics"].append(mt)
                ref = pd.read_csv(ref_p)
                ref["image_id"] = ref.image_id.astype(str)
                verify["n_files"] += 1
                for iid in imgs_f:
                    g = ref[ref.image_id == iid].sort_values("rank")
                    b, sc = mine[iid]
                    verify["n_images"] += 1
                    if len(g) != len(b):
                        verify["fails"].append(f"{ref_p.name}:{iid} n={len(g)} vs {len(b)}")
                        continue
                    rb = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
                    same = np.allclose(rb, np.asarray(b, float), atol=1e-6)
                    d = float(np.max(np.abs(g["score"].to_numpy(float) - np.asarray(sc, float))))
                    verify["max_score_delta"] = max(verify["max_score_delta"], d)
                    if same and d < 1e-3:
                        verify["identical"] += 1
                    elif len(verify["fails"]) < 5:
                        verify["fails"].append(f"{ref_p.name}:{iid} box={same} d={d:.2e}")
        print(f"[A] fold {f}: {len(imgs_f)} images, {time.time() - t0:.1f}s", flush=True)

    metrics = C.localisation_metrics(results, C.gt_boxes())
    metrics_seed0 = C.localisation_metrics(seed0, C.gt_boxes()) if seed0 else {}
    macro = {}
    for key in ("recall@1_iou0.3", "recall@5_iou0.3", "recall@1_iou0.5",
                "recall@5_iou0.5", "mean_best_iou@5"):
        vals = []
        for f in FOLDS:
            sub = {i: results[i] for i in results if fold_of[i] == f}
            vals.append(C.localisation_metrics(sub, C.gt_boxes()).get(key, np.nan))
        macro[key] = round(float(np.mean(vals)), 4)
    report = {}
    if verify["per_run_metrics"]:
        keys = ("recall@1_iou0.3", "recall@5_iou0.3", "recall@5_iou0.5", "mean_best_iou@5")
        report = {k: round(float(np.mean([m[k] for m in verify["per_run_metrics"]])), 4)
                  for k in keys}
    print("[A] OOF pooled:", metrics, flush=True)
    print("[A] OOF macro :", macro, flush=True)
    print("[A] OOF seed0 :", metrics_seed0, flush=True)
    if report:
        print("[A] per-checkpoint mean (the reports' protocol):", report, flush=True)
    if do_verify:
        print(f"[A] verify: {verify['identical']}/{verify['n_images']} image predictions "
              f"identical to the base scheme's own CSVs over {verify['n_files']} checkpoints, "
              f"max |d score|={verify['max_score_delta']:.3e}", flush=True)
    return results, {"fold_of": fold_of, "metrics": metrics, "macro": macro,
                     "metrics_seed0": metrics_seed0, "report_protocol": report,
                     "verify": verify}


def run_set_b(hub) -> Dict:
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
    scorers = [CheckpointScorer(ckpt_path(f, s), hub) for f in FOLDS for s in SEEDS]
    rows = np.concatenate([win.rows(i) for i in images])
    z = emb[rows]
    avg = np.mean(np.stack([s.score(z) for s in scorers], 0), 0)
    print(f"[B] scored with {len(scorers)} checkpoints (5 folds x 2 seeds)", flush=True)
    return top5(win, images, rows, avg)


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="both", choices=["A", "B", "both"])
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    hub = CodesHub(all_cfg())
    summary = {"scheme": SCHEME,
               "substitute_model": "AuroraAlign P2_dual (== SP B3_dual recipe)",
               "reason": "SP trained no checkpoint; see module docstring / notes",
               "seeds": list(SEEDS)}

    if args.split in ("A", "both"):
        idx, emb = C.load_candidates()
        win = C.ImageWindows(idx)
        print(f"candidates: {len(idx)} rows, {len(win.image_ids())} images", flush=True)

    if args.split in ("A", "both"):
        results, info = run_set_a(win, emb, hub, args.verify)
        p = C.write_predictions(SCHEME, "A", results, fold_of=info["fold_of"], seed=-1,
                                path=C.WORK / "preds" / f"{SCHEME}_A.csv")
        print("[A] wrote", p, f"({len(results)} images)", flush=True)
        summary["A"] = {k: v for k, v in info.items() if k != "fold_of"}
        summary["A"]["n_images"] = len(results)
        summary["A"]["path"] = str(p)

    if args.split in ("B", "both"):
        preds = run_set_b(hub)
        if preds:
            p = C.write_predictions(SCHEME, "B", preds, seed=-1,
                                    path=C.WORK / "preds" / f"{SCHEME}_B.csv")
            summary["B"] = {"n_images": len(preds), "path": str(p),
                            "protocol": "10-checkpoint (5 folds x 2 seeds) score average"}
            print("[B] wrote", p, f"({len(preds)} images)", flush=True)

    ck = ckpt_path(0, 0)
    summary["checkpoint_example"] = {"path": str(ck), "sha256": sha256(ck)}
    summary["checkpoints"] = {f"f{f}_s{s}": sha256(ckpt_path(f, s))
                              for f in FOLDS for s in SEEDS}
    out = Path(args.out) if args.out else (C.WORK / "reports" / "_sp_run.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("SP_DONE", flush=True)


if __name__ == "__main__":
    main()
