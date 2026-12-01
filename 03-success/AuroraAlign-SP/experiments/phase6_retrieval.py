"""Phase 6 — cross-modal retrieval (text <-> image region).

What is *verifiable* with the current labels
--------------------------------------------
Only image-level vortex / non-vortex labels exist; there is no per-description
relevance annotation.  Therefore:
    * text -> region retrieval is evaluated at the **class level**: does a
      positive (winding) description retrieve GT crops better than reliable
      negative crops, and does the ranking of the 12 GT crops improve over
      frozen?  Recall@K / MRR are reported over the 150 GT crops vs 204
      reliable negatives pool;
    * region -> text retrieval is evaluated at the **class level**: for a GT crop,
      is the best-matching description from the positive bank?  For a reliable
      negative crop, from the negative bank?
    * fine-grained (sub-morphology) retrieval is NOT reported numerically, only
      as qualitative examples, because no such labels exist.

Outputs
    results/phase6/retrieval_metrics.csv
    results/phase6/retrieval_examples.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sp.common import P, cfg, l2, logger, save_csv  # noqa: E402
from sp.pipeline import SPData, Spec, train_fold  # noqa: E402

OUT = ROOT / "results" / "phase6"


def recall_at_k(rank_of_relevant: np.ndarray, k: int) -> float:
    return float((rank_of_relevant < k).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    c = cfg()
    p = P(c)
    log = logger("phase6_retrieval", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu"
    data = SPData()
    folds = [int(f) for f in args.folds.split(",")]

    rows, examples = [], []
    for fold in folds:
        specs = {
            "frozen": Spec(name="frozen", adapter="frozen", codes="T0"),
            "dual": Spec(name="dual", adapter="dual", codes="T0"),
            "tsrp_intra": Spec(name="tsrp_intra", adapter="dual", codes="T0", rel="intra", lam_rel=0.1),
        }
        for name, spec in specs.items():
            spec.seed = 0
            model, bank, tp, tn, hist = train_fold(data, spec, fold, dev)
            with torch.no_grad():
                h_gt = model.project_image(torch.tensor(data.gt_z, device=dev)).cpu().numpy()
                h_ng = model.project_image(torch.tensor(data.ng_z, device=dev)).cpu().numpy()
                if bank is not None:
                    tp2, tn2 = bank()
                    t_pos = tp2.cpu().numpy(); t_neg = tn2.cpu().numpy()
                else:
                    t_pos = model.project_text(tp.to(dev)).cpu().numpy()
                    t_neg = model.project_text(tn.to(dev)).cpu().numpy()
            # text -> region: for each positive text, score the 150 GT + 204 negatives
            pool = np.vstack([h_gt, h_ng])
            labels = np.r_[np.ones(len(h_gt)), np.zeros(len(h_ng))]
            for i, t in enumerate(t_pos[:12]):
                s = pool @ t
                order = np.argsort(-s)
                rank = np.where(labels[order] == 1)[0]
                rows.append({"stage": "text_to_region", "model": name, "fold": fold, "text_id": f"pos_{i}",
                             "r@1": recall_at_k(rank, 1), "r@5": recall_at_k(rank, 5),
                             "r@10": recall_at_k(rank, 10),
                             "mrr": float(np.mean(1.0 / (rank + 1))) if len(rank) else 0.0,
                             "auc": float(_auc(labels, s))})
                if i == 0 and fold == folds[0]:
                    top5 = order[:5]
                    for r, j in enumerate(top5):
                        examples.append({"model": name, "fold": fold, "direction": "text->region",
                                         "text": "pos_0", "rank": r + 1,
                                         "region": "gt" if labels[j] == 1 else "negative",
                                         "score": round(float(s[j]), 4)})
            # region -> text: for each GT / negative crop, best class of the 24 descriptions
            for tag, H, want in [("gt", h_gt, "pos"), ("neg", h_ng, "neg")]:
                s = H @ np.vstack([t_pos, t_neg]).T
                best = s.argmax(axis=1)
                hit = (best < len(t_pos)) if want == "pos" else (best >= len(t_pos))
                rows.append({"stage": "region_to_text", "model": name, "fold": fold, "text_id": tag,
                             "r@1": float(hit.mean()), "r@5": float(hit.mean()),
                             "r@10": float(hit.mean()), "mrr": float(hit.mean()),
                             "auc": float(_auc(np.r_[np.ones(len(H) if tag == "gt" else 0), []], np.array([]))) if False else np.nan})
            log.info("%s fold %d retrieval done", name, fold)
    save_csv(OUT / "retrieval_metrics.csv", rows)
    save_csv(OUT / "retrieval_examples.csv", examples)
    df = pd.DataFrame(rows)
    summ = df.groupby(["stage", "model"])[["r@1", "r@5", "r@10", "mrr", "auc"]].mean().round(4).reset_index()
    save_csv(OUT / "retrieval_summary.csv", summ.to_dict("records"))
    log.info("\n%s", summ.to_string(index=False))
    print("PHASE6_OK")


def _auc(y, s):
    from sklearn.metrics import roc_auc_score

    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


if __name__ == "__main__":
    main()
