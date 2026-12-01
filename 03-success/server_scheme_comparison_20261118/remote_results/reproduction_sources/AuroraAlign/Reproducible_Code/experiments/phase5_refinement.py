"""Phase 5 — Text-Conditioned Box Refinement (TCBR).

Candidate boxes already overlap the vortex (R@5@IoU0.3 ≈ 0.93) but are rarely
tight (R@5@IoU0.5 ≈ 0.35).  This phase trains a *small* regression head that
predicts (dcx, dcy, dlogw, dlogh) from candidate features, and compares five
input configurations so that the value of the text conditioning can be isolated:

    box_only            geometry only (position prior control)
    visual_only         adapted image embedding + geometry
    visual_sim          + cross-modal similarity
    visual_text         + matched text embedding
    visual_text_film    FiLM(text) modulation of the image embedding + geometry

Training data: candidates with IoU ≥ 0.3 with a human box, **outer-train images
only**.  Candidates with 0.1 ≤ IoU < 0.3 are ignored for regression.  The outer
test fold is never used to build regression targets, and test-time refinement
uses only top-5 candidates produced from the image itself.

Outputs
    results/phase5/refinement_runs.csv, refinement_summary.csv, refinement_examples.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from align_pipeline import AlignSpec, DataHub, _scorer_for, evaluate_fold, train_fold  # noqa: E402
from core import all_cfg, logger, paths, save_csv  # noqa: E402
from evaluation.localization_metrics import best_iou_at_k, ImagePrediction, iou  # noqa: E402
from localization.postprocess import topk_boxes  # noqa: E402
from losses.bbox_loss import box_loss  # noqa: E402

IOU_POS = 0.3
IOU_IGNORE = 0.1


# ---------------------------------------------------------------------------
class Refiner(nn.Module):
    def __init__(self, variant: str, dim: int = 2048, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.variant = variant
        geo_dim = 4
        in_dim = geo_dim
        if variant != "box_only":
            in_dim += dim
        if variant in ("visual_sim", "visual_text", "visual_text_film"):
            in_dim += 1
        if variant in ("visual_text", "visual_text_film"):
            in_dim += dim
        if variant == "visual_text_film":
            self.film = nn.Linear(dim, 2 * dim)
            in_dim = geo_dim + dim + 1
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 4),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, geo, z=None, sim=None, t=None):
        parts = [geo]
        if self.variant != "box_only":
            if self.variant == "visual_text_film":
                gb = self.film(t)
                gamma, beta = gb.chunk(2, dim=-1)
                z = z * (1 + gamma) + beta
            parts.append(z)
        if self.variant in ("visual_sim", "visual_text", "visual_text_film"):
            parts.append(sim.view(-1, 1))
        if self.variant in ("visual_text",):
            parts.append(t)
        return self.net(torch.cat(parts, dim=-1))


def _geo(boxes: np.ndarray) -> np.ndarray:
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    return np.stack([cx / 440.0, cy / 440.0, w / 440.0, h / 440.0], axis=1).astype(np.float32)


def _targets(boxes: np.ndarray, gt: np.ndarray) -> np.ndarray:
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    gw = gt[:, 2] - gt[:, 0]
    gh = gt[:, 3] - gt[:, 1]
    gcx = (gt[:, 0] + gt[:, 2]) / 2
    gcy = (gt[:, 1] + gt[:, 3]) / 2
    return np.stack([(gcx - cx) / np.maximum(w, 1e-6),
                     (gcy - cy) / np.maximum(h, 1e-6),
                     np.log(np.maximum(gw, 1e-6) / np.maximum(w, 1e-6)),
                     np.log(np.maximum(gh, 1e-6) / np.maximum(h, 1e-6))], axis=1).astype(np.float32)


def _apply(boxes: np.ndarray, delta: np.ndarray, max_shift_frac: float = 0.2,
           scale_range=(0.8, 1.25)) -> np.ndarray:
    out = boxes.copy()
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    dcx = np.clip(delta[:, 0], -max_shift_frac, max_shift_frac) * w
    dcy = np.clip(delta[:, 1], -max_shift_frac, max_shift_frac) * h
    sw = np.clip(np.exp(delta[:, 2]), scale_range[0], scale_range[1])
    sh = np.clip(np.exp(delta[:, 3]), scale_range[0], scale_range[1])
    nw = w * sw
    nh = h * sh
    ncx = cx + dcx
    ncy = cy + dcy
    out[:, 0] = np.clip(ncx - nw / 2, 0, 440)
    out[:, 1] = np.clip(ncy - nh / 2, 0, 440)
    out[:, 2] = np.clip(ncx + nw / 2, 0, 440)
    out[:, 3] = np.clip(ncy + nh / 2, 0, 440)
    return out


def build_features(hub: DataHub, bundle, images, pos_codes, neg_codes):
    """Adapted embedding, similarity and matched-text embedding for every candidate."""
    table = hub.table.subset_images(images)
    model = bundle["model"]
    with torch.no_grad():
        z = torch.tensor(table.emb)
        h = model.project_image(z).numpy() if bundle["kind"] == "model" else table.emb
        tp = model.project_text(torch.tensor(pos_codes)) if bundle["kind"] == "model" else torch.tensor(pos_codes)
        sim = (torch.logsumexp(torch.tensor(h) @ tp.t(), dim=1) -
               torch.logsumexp(torch.tensor(h) @ torch.tensor(neg_codes).t(), dim=1)).numpy()
        # matched text = the positive description with the highest similarity
        best = (torch.tensor(h) @ tp.t()).argmax(dim=1).numpy()
    t_match = np.asarray(tp)[best] if not isinstance(tp, np.ndarray) else tp[best]
    return table, np.asarray(h, dtype=np.float32), sim, np.asarray(t_match, dtype=np.float32)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default=None)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--variants", default=None)
    ap.add_argument("--out", default="phase5")
    args = ap.parse_args()
    cfg = all_cfg()
    log = logger("phase5", paths(cfg)["reports"])
    hub = DataHub(cfg)
    folds = [int(f) for f in args.folds.split(",")] if args.folds else sorted(hub.folds["outer_fold"].unique().tolist())
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    base_spec = AlignSpec(name="TCBR_base", adapter="dual", codes="T0", hard_neg="hard")
    pos_codes, neg_codes = hub.codes(base_spec)
    variants = [v.strip() for v in args.variants.split(",")] if args.variants else cfg["training"]["refinement"]["variants"]
    rows, examples = [], []
    for fold in folds:
        for seed in seeds:
            s = AlignSpec(**{**base_spec.__dict__, "seed": seed})
            bundle, info = train_fold(hub, s, fold, log)
            train_imgs = {i for i in hub.folds[hub.folds.outer_fold != fold]["image_id"]}
            val_events = hub.inner_masks(fold)[1]
            val_imgs = {i for i in train_imgs if hub.date_of.get(i) in val_events}
            tr_imgs = train_imgs - val_imgs
            test_imgs = {i for i in hub.folds[hub.folds.outer_fold == fold]["image_id"]}
            feat = {}
            for tag, imgs in (("train", tr_imgs), ("val", val_imgs), ("test", test_imgs)):
                feat[tag] = build_features(hub, bundle, imgs, pos_codes, neg_codes)
            # regression training set: IoU >= 0.3 with the GT, train images only
            tbl, h, sim, tmatch = feat["train"]
            boxes = tbl.idx[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
            gt_idx = np.array([iou(b, hub.gt[i][0]) if i in hub.gt else 0.0
                               for i, b in zip(tbl.idx["image_id"], boxes)])
            keep = gt_idx >= IOU_POS
            if keep.sum() < 8:
                log.warning("fold %d: only %d regression samples", fold, int(keep.sum()))
                continue
            gt_boxes = np.stack([np.asarray(hub.gt[i][0], dtype=float)
                                 for i in tbl.idx["image_id"].to_numpy()[keep]])
            geo = _geo(boxes[keep])
            tg = _targets(boxes[keep], gt_boxes)
            for variant in variants:
                torch.manual_seed(seed)
                head = Refiner(variant)
                opt = torch.optim.AdamW(head.parameters(), lr=cfg["training"]["refinement"]["lr"],
                                        weight_decay=1e-3)
                zk = torch.tensor(h[keep]); simk = torch.tensor(sim[keep]); tk = torch.tensor(tmatch[keep])
                gk = torch.tensor(geo); tgk = torch.tensor(tg)
                best = {"miou": -1, "state": None}
                v_tbl, v_h, v_sim, v_t = feat["val"]
                v_boxes = v_tbl.idx[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
                v_gt = np.array([hub.gt[i][0] if i in hub.gt else np.zeros(4) for i in v_tbl.idx["image_id"]])
                has_gt = np.array([i in hub.gt for i in v_tbl.idx["image_id"]])
                for epoch in range(cfg["training"]["refinement"]["epochs"]):
                    head.train()
                    perm = torch.randperm(len(gk))
                    for i in range(0, len(perm), 512):
                        idx = perm[i:i + 512]
                        pred = head(gk[idx], zk[idx], simk[idx], tk[idx])
                        loss = box_loss(pred, tgk[idx])
                        opt.zero_grad(); loss.backward(); opt.step()
                    if epoch % 10 == 9:
                        head.eval()
                        with torch.no_grad():
                            dv = head(torch.tensor(_geo(v_boxes)), torch.tensor(v_h),
                                      torch.tensor(v_sim), torch.tensor(v_t)).numpy()
                        nb = _apply(v_boxes, dv,
                                    cfg["training"]["refinement"]["max_shift_frac"],
                                    cfg["training"]["refinement"]["scale_range"])
                        ious = np.array([iou(b, g) if hg else np.nan for b, g, hg in zip(nb, v_gt, has_gt)])
                        base_ious = np.array([iou(b, g) if hg else np.nan for b, g, hg in zip(v_boxes, v_gt, has_gt)])
                        plausible = base_ious >= 0.1      # early stop only on candidates that already touch the target
                        miou = float(np.nanmean(ious[plausible])) if plausible.any() else -1.0
                        if miou > best["miou"]:
                            best = {"miou": miou, "state": {k: v.clone() for k, v in head.state_dict().items()}}
                if best["state"]:
                    head.load_state_dict(best["state"])
                head.eval()
                # ---- apply on the outer test fold, top-5 candidates only ----
                t_tbl, t_h, t_sim, t_t = feat["test"]
                t_boxes = t_tbl.idx[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
                score = _scorer_for(hub, bundle)
                cand = score(t_tbl.emb)
                before, after = {}, {}
                for image_id in test_imgs:
                    r = t_tbl.rows(image_id)
                    if len(r) == 0:
                        continue
                    b, s = topk_boxes(t_boxes[r], cand[r], k=5, iou=0.3)
                    b = np.asarray(b)
                    with torch.no_grad():
                        d = head(torch.tensor(_geo(b)), torch.tensor(t_h[r][np.argsort(-cand[r])[:len(b)]]),
                                 torch.tensor(t_sim[r][np.argsort(-cand[r])[:len(b)]]),
                                 torch.tensor(t_t[r][np.argsort(-cand[r])[:len(b)]])).numpy()
                    nb = _apply(b, d, cfg["training"]["refinement"]["max_shift_frac"],
                                cfg["training"]["refinement"]["scale_range"])
                    before[image_id] = ImagePrediction(image_id, [tuple(x) for x in b], list(s))
                    after[image_id] = ImagePrediction(image_id, [tuple(x) for x in nb], list(s))
                    if image_id in hub.gt:
                        g = hub.gt[image_id][0]
                        examples.append({"fold": fold, "seed": seed, "variant": variant, "image_id": image_id,
                                         "best_iou_before": round(max(iou(x, g) for x in b), 4),
                                         "best_iou_after": round(max(iou(x, g) for x in nb), 4)})
                for tag, preds in (("before", before), ("after", after)):
                    gt = {i: hub.gt[i] for i in preds if i in hub.gt}
                    bi = best_iou_at_k(preds, gt, 5)
                    r05 = float(np.mean([v >= 0.5 for v in bi.values()])) if bi else np.nan
                    r075 = float(np.mean([v >= 0.75 for v in bi.values()])) if bi else np.nan
                    rows.append({"fold": fold, "seed": seed, "variant": variant, "stage": tag,
                                 "n_images": len(bi), "mean_best_iou@5": round(float(np.mean(list(bi.values()))), 4) if bi else np.nan,
                                 "recall@5_iou0.5": round(r05, 4), "recall@5_iou0.75": round(r075, 4)})
                log.info("fold %d seed %d %s: done (val miou %.3f)", fold, seed, variant, best["miou"])
    df = pd.DataFrame(rows)
    OUTD = ROOT / "results" / args.out
    save_csv(OUTD / "refinement_runs.csv", df.to_dict("records"))
    save_csv(OUTD / "refinement_examples.csv", examples)
    if len(df):
        piv = df.pivot_table(index=["variant", "fold", "seed"], columns="stage",
                             values=["mean_best_iou@5", "recall@5_iou0.5", "recall@5_iou0.75"])
        piv = piv.reset_index()
        piv.columns = ["_".join([str(c) for c in col if c]) for col in piv.columns.to_flat_index()]
        save_csv(OUTD / "refinement_paired.csv", piv.to_dict("records"))
    log.info("phase5 done")
    print("PHASE5_OK")


if __name__ == "__main__":
    main()




