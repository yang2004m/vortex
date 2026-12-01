"""Smoke test of the shared plumbing.

Recompute CDG baseline E3 (a ClassPrototypeModel, the same architecture that
AuroraAlign-ECPR ships as its D8 checkpoint) for fold 0 / seed 0 on the frozen
candidate cache and compare with CDG's own recorded run in results/phase0b/runs.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_io as C  # noqa: E402

sys.path.insert(0, r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraAlign-CDG/src")
from models.adapters import ClassPrototypeModel  # noqa: E402


def main() -> None:
    idx, emb = C.load_candidates()
    win = C.ImageWindows(idx)
    imgs = C.load_images("A")
    gt = C.gt_boxes()

    ckpt = torch.load(r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraAlign-CDG/checkpoints/baseline/E3/fold0_seed0.pt",
                      map_location="cpu", weights_only=False)
    print("ckpt keys:", list(ckpt.keys()))
    model = ClassPrototypeModel(dim=2048, hidden=256, dropout=0.1, gamma_init=0.1)
    model.load_state_dict(ckpt)
    model.eval()
    with torch.no_grad():
        h, pos, neg = model(torch.tensor(emb))
        scores = (h @ pos - h @ neg).numpy().astype(float)

    preds = {}
    for iid in imgs[imgs.outer_fold == 0].image_id:
        rows = win.rows(iid)
        if len(rows) == 0:
            continue
        b, s = C.topk_boxes(win.boxes(iid), scores[rows])
        preds[iid] = (b, s)
    met = C.localisation_metrics(preds, gt)
    print("ours fold0:", {k: met[k] for k in ("n_pos_images", "recall@5_iou0.3",
                                              "recall@1_iou0.3", "mean_best_iou@5")})

    runs = pd.read_csv(r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraAlign-CDG/results/phase0b/runs.csv")
    r = runs[(runs.method == "E3") & (runs.fold == 0) & (runs.seed == 0)].iloc[0]
    print("runs.csv E3 fold0:",
          {"n_pos_images": int(r.n_pos_images), "recall@5_iou0.3": r["recall@5_iou0.3"],
           "recall@1_iou0.3": r["recall@1_iou0.3"], "mean_best_iou@5": r["mean_best_iou@5"]})


if __name__ == "__main__":
    main()
