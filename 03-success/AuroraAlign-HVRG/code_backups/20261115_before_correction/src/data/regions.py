"""Region table: one row per audited Codex region (354).

Labels
    label = 1  -> the 150 regions backed by a manual box (``provided_box``)
    label = 0  -> the 204 generated non-vortex proposals (``generated_proposal``)

The label is the *image/region-level task label* (vortex present in this
region), not the Codex morphology judgement.  Codex morphology and
compatibility stay weak annotations and are stored separately.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from hvrg_utils.common import P, load_config


def _tier(conf: float, labels: str, winding: str, contrast: str, cfg: Dict) -> str:
    """Fixed a-priori reliability tier (a *training-sample strategy*, not truth).

    Unknown   : morphology label contains 'uncertain' or confidence missing
    High      : conf >= 0.80 AND winding in {clear, partial} AND contrast in {high, medium}
    Medium    : conf >= 0.60
    Low       : everything else with a usable morphology label
    """
    if "uncertain" in str(labels):
        return "Unknown"
    try:
        c = float(conf)
    except Exception:
        return "Unknown"
    hi = cfg["reliability"]["high"]
    me = cfg["reliability"]["medium"]
    if (c >= float(hi["min_confidence"])
            and str(winding).lower() in ("clear", "partial")
            and str(contrast).lower() in ("high", "medium")):
        return "Silver-High"
    if c >= float(me["min_confidence"]):
        return "Silver-Medium"
    return "Silver-Low"


def build_region_manifest() -> pd.DataFrame:
    p = P()
    data_cfg = load_config("data")
    pairing_cfg = load_config("pairing")
    ann = pd.read_csv(p["codex_dir"] / "codex_native_vision_annotations.csv")
    comp = pd.read_csv(p["codex_dir"] / "codex_image_text_compatibility.csv",
                       usecols=["region_id", "text_id", "compatibility"])
    comp["status"] = comp["compatibility"].astype(str).str.lower()
    folds = pd.read_csv(p["out_splits"] / "fixed_outer_cv.csv")
    tman = pd.read_csv(p["out_manifests"] / "text_manifest.csv")
    pos_ids = set(tman[tman["polarity"] == "positive"]["text_id"])

    fold_of = dict(zip(folds["image_id"], folds["outer_fold"]))
    date_of = dict(zip(folds["image_id"], folds["date_group"].astype(str)))

    ann = ann.copy()
    ann["outer_fold"] = ann["image_id"].map(fold_of)
    ann["date_group"] = ann["image_id"].map(date_of)
    if ann["outer_fold"].isna().any():
        raise ValueError("regions without a fold assignment")

    ann["label"] = (ann["source_region_origin"] == data_cfg["regions"]["positive_origin"]).astype(int)
    ann["label_origin"] = ann["source_region_origin"]

    # counts of M / P / X / U only over the *positive-class* text pool
    sub = comp[comp["text_id"].isin(pos_ids)]
    for st in ("match", "partial", "mismatch", "unknown"):
        cnt = sub[sub["status"] == st].groupby("region_id").size()
        ann[f"n_{st}_pos_texts"] = ann["region_id"].map(cnt).fillna(0).astype(int)
    cnt_all = comp.groupby("region_id").size()
    ann["n_texts_judged"] = ann["region_id"].map(cnt_all).fillna(0).astype(int)

    ann["silver_tier"] = [_tier(c, l, w, k, pairing_cfg)
                          for c, l, w, k in zip(ann["confidence"], ann["morphology_labels"],
                                                ann["winding_evidence"], ann["contrast"])]
    ann["verification_status"] = data_cfg["weak_label"]["verification_status"]
    ann["label_tier"] = data_cfg["weak_label"]["label_tier"]
    ann["source_type"] = data_cfg["weak_label"]["source_type"]
    ann["confidence_is_calibrated"] = False

    # flatten the box for tabular work
    boxes = np.array([json.loads(b) for b in ann["box_xyxy"]], dtype=float)
    for k, n in enumerate(["x0", "y0", "x1", "y1"]):
        ann[f"box_{n}"] = boxes[:, k]
    ann["box_w"] = boxes[:, 2] - boxes[:, 0]
    ann["box_h"] = boxes[:, 3] - boxes[:, 1]

    cols = [
        "region_id", "native_id", "image_id", "original_filename", "original_image",
        "native_target_path", "native_context_path", "native_full_path", "image_sha256",
        "box_xyxy", "box_x0", "box_y0", "box_x1", "box_y1", "box_w", "box_h",
        "context_xyxy", "morphology_labels", "label_evidence", "winding_evidence",
        "arc_continuity", "contrast", "context_needed", "visual_evidence", "limitations",
        "confidence", "review_status", "qc_status", "qc_flags", "annotation_source",
        "provider", "model_identity", "directly_observed", "views_observed",
        "auxiliary_program_used", "auxiliary_program_role", "qwen_used",
        "other_visual_api_used", "embedding_used", "expert_verified",
        "eligible_for_training", "source_region_origin", "label", "label_origin",
        "outer_fold", "date_group", "n_match_pos_texts", "n_partial_pos_texts",
        "n_mismatch_pos_texts", "n_unknown_pos_texts", "n_texts_judged",
        "silver_tier", "verification_status", "label_tier", "source_type",
        "confidence_is_calibrated",
    ]
    return ann[cols].sort_values("region_id").reset_index(drop=True)


def load_regions() -> pd.DataFrame:
    p = P()
    f = p["out_manifests"] / "region_manifest.csv"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing - run experiments/phase0_audit.py")
    return pd.read_csv(f)


def region_embedding_coverage(man: pd.DataFrame, emb: Dict[str, np.ndarray]) -> Dict:
    ids = set(man["region_id"])
    have = ids & set(emb)
    return {"n_regions": len(ids), "n_with_embedding": len(have),
            "missing": sorted(ids - have)}


def label_summary(man: pd.DataFrame) -> Dict:
    return {"n_regions": int(len(man)),
            "n_positive": int((man["label"] == 1).sum()),
            "n_negative": int((man["label"] == 0).sum()),
            "n_with_match": int((man["n_match_pos_texts"] > 0).sum()),
            "n_positive_with_match": int(((man["n_match_pos_texts"] > 0) & (man["label"] == 1)).sum()),
            "n_negative_with_match": int(((man["n_match_pos_texts"] > 0) & (man["label"] == 0)).sum()),
            "tiers": man["silver_tier"].value_counts().to_dict()}


