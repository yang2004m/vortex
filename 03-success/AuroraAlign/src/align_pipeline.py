"""AuroraAlign training / evaluation pipeline.

One function trains one configuration on one outer fold; another evaluates it on
the outer test fold.  Everything that selects anything (epoch, threshold,
hyper-parameter) uses only the inner-validation events of that outer fold.

Configuration knobs (all used by the Phase 1/2/3/4/8 experiments)
    adapter      : frozen | image | text | dual | visual   (visual = linear classifier on frozen embeddings)
    codes        : T0 | T1 | T2 | T3 | T3b | random:<seed> | learnable
    hard_neg     : none | random | hard | mixed
    preserve     : bool
    consistency  : float weight (0 disables)
"""
from __future__ import annotations

import copy
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from core import all_cfg, l2, logger, paths, save_csv  # noqa: E402


def pick_device(spec: AlignSpec):
    """Device priority: explicit spec.device > AURORA_DEVICE env var > auto."""
    import os

    want = spec.device
    if want == "auto":
        want = os.environ.get("AURORA_DEVICE", "auto").lower()
    if want == "cpu":
        return torch.device("cpu")
    if want in ("cuda", "gpu") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
from losses.consistency import consistency_loss  # noqa: E402
from losses.contrastive import align_loss  # noqa: E402
from losses.preservation import preservation_loss  # noqa: E402
from losses.ranking import margin_ranking_loss  # noqa: E402
from localization.candidate_scoring import image_scores, make_scorer  # noqa: E402
from localization.patch_generator import CandidateTable, add_pixel_features, load_candidates  # noqa: E402
from localization.postprocess import choose_threshold, topk_boxes  # noqa: E402
from mining.hard_negatives import mine_hard_negatives  # noqa: E402
from models.dual_adapter import DualAdapter  # noqa: E402
from models.prototype_head import LearnablePrototypes, random_prototypes  # noqa: E402
from evaluation.detection_metrics import detection_metrics  # noqa: E402
from evaluation.localization_metrics import ImagePrediction, localisation_metrics  # noqa: E402
from evaluation.region_metrics import region_metrics  # noqa: E402


# ---------------------------------------------------------------------------
@dataclass
class AlignSpec:
    name: str
    adapter: str = "dual"          # frozen | image | text | dual | visual
    codes: str = "T0"              # text bank | random:<seed> | learnable
    hard_neg: str = "none"         # none | random | hard | mixed
    preserve: float = 0.0
    consistency: float = 0.0
    hidden: int = 256
    dropout: float = 0.1
    epochs: int = 120
    lr: float = 1e-3
    l2_penalty: float = 0.0
    pos_factors: Tuple[float, ...] = (1.0, 1.25, 1.5, 2.0)
    seed: int = 0
    event_subset: Optional[Tuple[str, ...]] = None   # data-efficiency: train events only
    device: str = "auto"                             # auto | cpu | cuda

    def key(self) -> str:
        return f"{self.name}|seed{self.seed}"


# ---------------------------------------------------------------------------
class DataHub:
    """All frozen inputs, loaded once and shared across folds/configurations."""

    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.p = paths(cfg)
        self.regions = pd.read_csv(self.p["out_manifests"] / "regions_from_v2.csv")
        self.folds = pd.read_csv(self.p["out_manifests"] / "outer_folds.csv")
        self.inner = pd.read_csv(self.p["out_manifests"] / "inner_validation_splits.csv")
        self.table = load_candidates(cfg["data"], self.folds)
        self.table = add_pixel_features(self.table, self.p["out_cache"] / "window_pixels.npz")
        self.gt = self._gt()
        self.neg_ids = set(self.folds[self.folds.label == 0]["image_id"])
        self._load_region_emb()
        self._load_texts()
        self._load_aug()
        self.fold_of = dict(zip(self.folds["image_id"], self.folds["outer_fold"]))
        self.date_of = dict(zip(self.folds["image_id"], self.folds["date_group"].astype(str)))

    # ---- frozen inputs ----
    def _gt(self) -> Dict[str, List[List[float]]]:
        ann = pd.read_csv(self.p["base_annotations"] / "annotated_images.csv")
        return {r["image_id"]: [json.loads(r["box_xyxy"])] for _, r in ann.iterrows()}

    def _load_region_emb(self):
        base = self.p["base_emb"] / "target_crops"
        emb = {}
        for f in self.cfg["data"]["regions"]["pos_factors"]:
            idx = pd.read_csv(base / f"pos_crop_f{f}_index.csv")
            arr = np.load(base / f"pos_crop_f{f}.npy")
            for k, (_, r) in enumerate(idx.iterrows()):
                emb[f"pos_{r['image_id']}_f{f}"] = arr[k]
        idx = pd.read_csv(base / "neg_crop_random_index.csv")
        arr = np.load(base / "neg_crop_random.npy")
        for k, (_, r) in enumerate(idx.iterrows()):
            emb[f"neg_{r['image_id']}"] = arr[k]
        self.region_emb = emb
        self.regions["has_emb"] = self.regions["region_id"].isin(emb)

    def _load_texts(self):
        d = self.p["out_cache"] / "texts"
        self.texts = {}
        for f in sorted(d.glob("*_pos.npy")):
            bank = f.stem.replace("_pos", "")
            self.texts[bank] = (np.load(f), np.load(d / f"{bank}_neg.npy"))

    def _load_aug(self):
        idx = pd.read_csv(self.p["out_cache"] / "aug_views_index.csv")
        self.aug_emb = np.load(self.p["out_cache"] / "aug_views.npy").astype(np.float32)
        self.aug_by_region = idx.groupby("region_id").apply(lambda g: g.index.tolist()).to_dict()

    # ---- fold-aware views ----
    def inner_masks(self, fold: int) -> Tuple[set, set]:
        sub = self.inner[self.inner.outer_fold == fold]
        return (set(sub[sub.inner_role == "train"]["date_group"]),
                set(sub[sub.inner_role == "val"]["date_group"]))

    def region_train(self, fold: int, spec: AlignSpec) -> pd.DataFrame:
        tr_events, _ = self.inner_masks(fold)
        r = self.regions.copy()
        r = r[r["role"].isin(["positive", "negative"]) & r["has_emb"]]
        r = r[(r["role"] == "negative") | (r["factor"].isin(spec.pos_factors))]
        r = r[r["date_group"].astype(str).isin(tr_events)]
        if spec.event_subset is not None:
            r = r[r["date_group"].astype(str).isin(set(spec.event_subset))]
        return r

    def codes(self, spec: AlignSpec) -> Tuple[np.ndarray, np.ndarray]:
        if spec.codes.startswith("random:"):
            seed = int(spec.codes.split(":")[1])
            return random_prototypes(2048, 12, seed)
        if spec.codes == "learnable":
            # initialised from the scientific bank, then trained (fair initialisation)
            return self.texts["T0"]
        return self.texts[spec.codes]


# ---------------------------------------------------------------------------
def build_model(spec: AlignSpec) -> DualAdapter:
    return DualAdapter(dim=2048, hidden=spec.hidden, dropout=spec.dropout,
                       image_side=spec.adapter in ("dual", "image"),
                       text_side=spec.adapter in ("dual", "text"),
                       temperature=0.07)


def train_fold(hub: DataHub, spec: AlignSpec, fold: int, log=None) -> Tuple[Dict, Dict]:
    """Train on the outer-train events of `fold`, early-stop on its inner-val events."""
    torch.manual_seed(spec.seed)
    np.random.seed(spec.seed)
    cfg = hub.cfg
    tr = hub.region_train(fold, spec)
    tr_emb = np.stack([hub.region_emb[r] for r in tr["region_id"]]).astype(np.float32)
    tr_z = torch.tensor(tr_emb)
    tr_y = torch.tensor(tr["label"].to_numpy(), dtype=torch.long)
    tr_event = tr["date_group"].astype(str).to_numpy()
    tr_image = tr["image_id"].to_numpy()

    # ---- hard negatives mined inside the training folds only ----
    device = pick_device(spec)
    hard_extra_z = None
    mining_info = {"mode": "none"}
    if spec.hard_neg != "none":
        cand = hub.table.idx.copy()
        base_scores = np.zeros(len(cand), dtype=np.float32)
        cand["label"] = np.where(cand["image_id"].isin(hub.neg_ids), 0, 1)
        cand["outer_fold"] = cand["image_id"].map(hub.fold_of)
        # score the negative windows with the frozen scientific codes
        tp, tn = np.asarray(hub.texts["T0"][0]), np.asarray(hub.texts["T0"][1])
        base_scores = make_scorer(None, tp, tn)(hub.table.emb)
        mined, mining_info = mine_hard_negatives(cand, base_scores, fold,
                                                 cfg["training"]["hard_negatives"]["fraction"],
                                                 spec.hard_neg)
        if len(mined):
            mined = mined.nlargest(min(len(mined), 400), "sem_score") if spec.hard_neg == "hard" \
                else mined.sample(n=min(len(mined), 400), random_state=7)
            hard_extra_z = torch.tensor(hub.table.emb[mined["row"].to_numpy()]).to(device)

    t_pos_np, t_neg_np = hub.codes(spec)
    learn_proto = spec.codes == "learnable"
    model = build_model(spec).to(device)
    proto_head = None
    params = []
    if model.image is not None:
        params.append({"params": model.image.parameters(), "lr": spec.lr})
    if model.text is not None:
        params.append({"params": model.text.parameters(), "lr": spec.lr * cfg["training"]["train"]["text_lr_mult"]})
    if model.logit_scale is not None:
        params.append({"params": [model.logit_scale], "lr": spec.lr})
    if learn_proto:
        proto_head = LearnablePrototypes(2048, k=int(t_pos_np.shape[0]), seed=spec.seed,
                                         init=torch.tensor(np.concatenate([t_pos_np, t_neg_np])).view(2, -1, 2048)).to(device)
        params.append({"params": proto_head.parameters(), "lr": spec.lr})
    # visual baseline: logistic regression on frozen embeddings (no adapter)
    if spec.adapter == "visual":
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced")
        clf.fit(tr_emb, tr["label"].to_numpy())
        info = {"spec": spec.__dict__, "params": {"logreg_coef": int(clf.coef_.size)},
                "train_seconds": 0.0, "n_train_regions": int(len(tr)),
                "n_train_events": int(len(set(tr_event))), "mining": mining_info,
                "model_type": "visual_logreg"}
        return {"kind": "visual", "clf": clf}, info

    if spec.adapter == "frozen":
        tp, tn = torch.tensor(t_pos_np, device=device), torch.tensor(t_neg_np, device=device)
        info = {"spec": spec.__dict__, "params": {"total": 0}, "train_seconds": 0.0,
                "n_train_regions": int(len(tr)), "n_train_events": int(len(set(tr_event))),
                "mining": mining_info, "model_type": "frozen"}
        return {"kind": "frozen", "codes": (t_pos_np, t_neg_np)}, info

    opt = torch.optim.AdamW(params, weight_decay=cfg["training"]["train"]["weight_decay"])
    tp = torch.tensor(t_pos_np, device=device)
    tn = torch.tensor(t_neg_np, device=device)
    events = np.array(sorted(set(tr_event)))
    rng = np.random.default_rng(spec.seed)
    # augmented views aligned to training rows
    aug_rows = {}
    for i, rid in enumerate(tr["region_id"]):
        v = hub.aug_by_region.get(rid)
        if v:
            aug_rows[i] = v
    aug_z = torch.tensor(hub.aug_emb).to(device) if aug_rows else None

    best = {"score": -np.inf, "state": None, "epoch": -1}
    history = []
    patience = cfg["training"]["train"]["early_stop_patience"]
    for epoch in range(spec.epochs):
        model.train()
        if proto_head is not None:
            proto_head.train()
        rng.shuffle(events)
        ep = {"loss": 0.0, "align": 0.0, "pres": 0.0, "cons": 0.0, "hard": 0.0, "n": 0}
        for i in range(0, len(events), cfg["training"]["train"]["batch_images"]):
            ev = set(events[i:i + cfg["training"]["train"]["batch_images"]])
            sel = np.where(np.isin(tr_event, list(ev)))[0]
            if len(sel) < 2:
                continue
            z = tr_z[sel].to(device)
            y = tr_y[sel].to(device)
            if proto_head is not None:
                p, n = proto_head()
            else:
                p, n = tp, tn
            r = model(z, p, n)
            loss = align_loss(r["s_pos"], r["s_neg"], y)
            ep["align"] += float(loss)
            if hard_extra_z is not None and len(sel) > 0:
                hz = hard_extra_z
                if len(hz) > 128:
                    hz = hz[torch.randint(0, len(hz), (128,))]
                rh = model(hz, p, n)
                pos_mask = (y == 1)
                if pos_mask.any():
                    lh = margin_ranking_loss(r["s_pos"][pos_mask], rh["s_pos"], margin=0.1)
                    loss = loss + cfg["model"]["loss"]["lambda_hard"] * lh
                    ep["hard"] += float(lh)
            if spec.preserve > 0:
                lp = preservation_loss(r["h"], z)
                loss = loss + spec.preserve * lp
                ep["pres"] += float(lp)
            if spec.consistency > 0 and aug_rows:
                idxs = [k for k, s in enumerate(sel) if s in aug_rows]
                if len(idxs) >= 2:
                    base_rows = [int(sel[k]) for k in idxs]
                    view_rows = [int(rng.choice(aug_rows[b])) for b in base_rows]
                    h_view = model.project_image(aug_z[view_rows])
                    la = torch.stack([r["s_neg"][idxs], r["s_pos"][idxs]], dim=1)
                    sv = model.class_scores(h_view, model.project_text(p), model.project_text(n))
                    lv = torch.stack([sv[1], sv[0]], dim=1)
                    lc = consistency_loss(la, lv)
                    loss = loss + spec.consistency * lc
                    ep["cons"] += float(lc)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) +
                                           (list(proto_head.parameters()) if proto_head else []), 1.0)
            opt.step()
            if model.logit_scale is not None:
                with torch.no_grad():
                    model.logit_scale.clamp_(-6.0, 4.0)
            ep["loss"] += float(loss); ep["n"] += 1
        n = max(ep["n"], 1)
        history.append({k: v / n for k, v in ep.items() if k != "n"})
        # ---- early stopping on inner-validation R@5@0.3 ----
        if epoch % 10 == 9 or epoch == spec.epochs - 1:
            val = evaluate_fold(hub, {"kind": "model", "model": model, "proto": proto_head,
                                        "codes": (torch.tensor(t_pos_np), torch.tensor(t_neg_np))},
                                fold, split="inner_val", with_detection=False)
            sc = val.get("recall@5_iou0.3", float("nan"))
            if np.isfinite(sc) and sc > best["score"]:
                best = {"score": float(sc), "state": copy.deepcopy(model.state_dict()), "epoch": epoch}
            if epoch - best["epoch"] > patience:
                break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    info = {"spec": {k: v for k, v in spec.__dict__.items()},
            "params": model.n_params() | ({"prototypes": proto_head.n_params()} if proto_head else {}),
            "best_epoch": best["epoch"], "best_inner_r5": best["score"],
            "history": history, "mining": mining_info,
            "n_train_regions": int(len(tr)), "n_train_events": int(len(set(tr_event))),
            "model_type": "adapter"}
    return {"kind": "model", "model": model, "proto": proto_head, "device": device,
            "codes": (torch.tensor(t_pos_np), torch.tensor(t_neg_np))}, info


# ---------------------------------------------------------------------------
def _scorer_for(hub: DataHub, bundle: Dict):
    if bundle["kind"] == "frozen":
        return make_scorer(None, bundle["codes"][0], bundle["codes"][1])
    if bundle["kind"] == "visual":
        clf = bundle["clf"]
        return lambda emb: clf.decision_function(emb)
    model = bundle["model"]
    proto = bundle.get("proto")
    dev = bundle.get("device") or next(model.parameters()).device

    @torch.no_grad()
    def score(emb: np.ndarray) -> np.ndarray:
        out = []
        codes = None if proto is not None else tuple(c.to(dev) for c in bundle["codes"])
        for i in range(0, len(emb), 8192):
            z = torch.tensor(emb[i:i + 8192]).to(dev)
            if proto is not None:
                p, n = proto()
            else:
                p, n = codes
            r = model(z, p, n)
            out.append(r["score"].detach().cpu().numpy())
        return np.concatenate(out)

    return score


def _images_of_fold(hub: DataHub, fold: int, split: str) -> set:
    if split == "test":
        return set(hub.folds[hub.folds.outer_fold == fold]["image_id"])
    tr_events, val_events = hub.inner_masks(fold)
    tr_imgs = set(hub.folds[hub.folds.outer_fold != fold]["image_id"])
    if split == "inner_val":
        return {i for i in tr_imgs if hub.date_of.get(i) in val_events}
    return {i for i in tr_imgs if hub.date_of.get(i) in tr_events}


def evaluate_fold(hub: DataHub, bundle: Dict, fold: int, split: str = "test",
                  threshold: Optional[float] = None, with_detection: bool = True) -> Dict:
    table = hub.table
    images = _images_of_fold(hub, fold, split)
    sub = table.subset_images(images)
    score = _scorer_for(hub, bundle)
    cand_scores = score(sub.emb)
    preds, pos_scores, neg_scores = {}, {}, {}
    for image_id in images:
        rows = sub.rows(image_id)
        if len(rows) == 0:
            continue
        boxes = sub.idx.iloc[rows][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        b, s = topk_boxes(boxes, cand_scores[rows], k=hub.cfg["evaluation"]["evaluation"]["recall_k"][-1],
                          iou=hub.cfg["data"]["candidates"]["nms_iou"])
        preds[image_id] = ImagePrediction(image_id, b, s)
        if s:
            (pos_scores if image_id in hub.gt else neg_scores)[image_id] = s[0]
    gt = {i: hub.gt[i] for i in images if i in hub.gt}
    out = localisation_metrics(preds, gt,
                               hub.cfg["evaluation"]["evaluation"]["iou_thresholds"],
                               hub.cfg["evaluation"]["evaluation"]["recall_k"])
    if with_detection:
        thr = threshold if threshold is not None else choose_threshold(list(pos_scores.values()),
                                                                      list(neg_scores.values()))
        out.update(detection_metrics(list(pos_scores.values()), list(neg_scores.values()), thr))
        out["threshold"] = float(thr)
    # region metrics with the same scorer
    reg = hub.regions
    pos_reg = reg[(reg.role == "positive") & (reg.factor == 1.0) &
                  (reg.image_id.map(hub.fold_of) == fold)]
    neg_reg = reg[(reg.role == "negative") & (reg.image_id.map(hub.fold_of) == fold)]
    if split == "inner_val":
        tr_events, val_events = hub.inner_masks(fold)
        pos_reg = pos_reg[pos_reg.date_group.astype(str).isin(val_events)]
        neg_reg = neg_reg[neg_reg.date_group.astype(str).isin(val_events)]
    if len(pos_reg) and len(neg_reg):
        pz = np.stack([hub.region_emb[r] for r in pos_reg.region_id])
        nz = np.stack([hub.region_emb[r] for r in neg_reg.region_id])
        out.update(region_metrics(score(pz), score(nz)))
    out["fold"] = fold
    out["split"] = split
    out["n_images_scored"] = len(preds)
    return out


def save_predictions(hub: DataHub, bundle: Dict, fold: int, out_csv: Path,
                     threshold: Optional[float] = None) -> None:
    table = hub.table
    images = _images_of_fold(hub, fold, "test")
    sub = table.subset_images(images)
    score = _scorer_for(hub, bundle)
    cand = score(sub.emb)
    rows = []
    for image_id in images:
        idx = sub.rows(image_id)
        if len(idx) == 0:
            continue
        boxes = sub.idx.iloc[idx][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        b, s = topk_boxes(boxes, cand[idx], k=5, iou=hub.cfg["data"]["candidates"]["nms_iou"])
        img_score = float(s[0]) if s else float("nan")
        for r, (bb, ss) in enumerate(zip(b, s), start=1):
            rows.append({"fold": fold, "image_id": image_id, "rank": r,
                         "xmin": bb[0], "ymin": bb[1], "xmax": bb[2], "ymax": bb[3],
                         "score": ss, "image_score": img_score,
                         "is_positive_image": int(image_id in hub.gt),
                         "above_threshold": int(threshold is not None and img_score >= threshold)})
    save_csv(out_csv, rows)









