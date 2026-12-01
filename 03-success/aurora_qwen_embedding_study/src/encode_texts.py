"""Phase 2 — build the four text strategies (T0–T3) and encode them.

T0  Minimal Prompt Baseline        handwritten, balanced, simple English
T1  v0.1 Morphological Knowledge   screened core morphology texts (Vortex /
                                   Non-Vortex / ambiguous kept separate)
T2  v0.2 Positive Visual Descriptions   grounding_role == positive_region
T3  v0.2 Contrastive Morphological Knowledge  positive_region + hard_negative_region

`grounding_instructions.csv` (imperative locate-style prompts) is deliberately
NOT mixed into the visual-description groups: instructions and descriptions
have different functions.  They are encoded and stored separately
(group ``I0_instructions``) for descriptive analyses only.

Outputs
-------
data/texts/text_metadata.csv        one row per text (id, group, polarity, source...)
data/texts/text_groups.json         group -> {positive_ids, negative_ids, other_ids}
data/texts/{t0,t1,t2,t3}_*.csv      per-strategy curated tables
embeddings/text/text_embeddings.npy (N,D) float32, L2-normalised
embeddings/text/text_index.csv      row order of the npy

Usage: python src/encode_texts.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, save_csv, save_json, setup_logging

# ---------------------------------------------------------------------------
# T0 — minimal prompt baseline (hand written, deliberately simple & balanced)
# ---------------------------------------------------------------------------
T0_TEXTS = [
    ("T0_P1", "positive", "A localized auroral vortex with a clearly visible spiral or curled structure."),
    ("T0_P2", "positive", "A small spiral-shaped aurora curling around its own center."),
    ("T0_P3", "positive", "An auroral arc that winds into a closed or partly closed loop."),
    ("T0_P4", "positive", "A curled auroral filament forming a visible swirl."),
    ("T0_P5", "positive", "A vortex-like auroral structure with a rotating or coiled appearance."),
    ("T0_P6", "positive", "A spiral aurora with a clearly bent, hooked shape."),
    ("T0_N1", "negative", "A non-vortical auroral arc with no localized spiral or winding structure."),
    ("T0_N2", "negative", "A smooth auroral arc crossing the sky in a simple band."),
    ("T0_N3", "negative", "A straight or gently curved auroral arc without any curl."),
    ("T0_N4", "negative", "A diffuse auroral glow with no spiral or coiled structure."),
    ("T0_N5", "negative", "An auroral band that stays open and never winds around a center."),
    ("T0_N6", "negative", "A wavy auroral arc with open bends but no closed loop."),
]


def build_t0() -> list[dict]:
    return [
        {
            "text_id": tid, "group": "T0", "polarity": pol, "text": txt,
            "source_file": "handwritten", "source_row": "", "node_id": "", "subtype": "",
            "role": "minimal_prompt", "note": "",
        }
        for tid, pol, txt in T0_TEXTS
    ]


def build_t1(v1_root: Path) -> tuple[list[dict], list[dict]]:
    f = v1_root / "aurora_embedding_texts.csv"
    df = pd.read_csv(f)
    used, amb = [], []
    for _, r in df.iterrows():
        lab = str(r.get("class_label", "")).strip()
        txt = str(r.get("description", "")).strip()
        if not txt:
            continue
        rec = {
            "text_id": f"T1_{r['text_id']}", "group": "T1", "polarity": "", "text": txt,
            "source_file": str(f.name), "source_row": r["text_id"], "node_id": "",
            "subtype": str(r.get("morphology_subtype", "")), "role": "v0.1_core_morphology",
            "note": "",
        }
        if lab == "Vortex":
            rec["polarity"] = "positive"
            used.append(rec)
        elif lab == "Non-Vortex":
            rec["polarity"] = "negative"
            used.append(rec)
        else:
            rec["polarity"] = "ambiguous"
            rec["note"] = "ambiguous in v0.1 — excluded from binary similarity"
            amb.append(rec)
    return used, amb


def build_t2(v2_root: Path) -> list[dict]:
    df = pd.read_csv(v2_root / "embedding_visual_descriptions.csv")
    out = []
    for _, r in df.iterrows():
        if str(r["grounding_role"]) != "positive_region":
            continue
        out.append({
            "text_id": f"T2_{r['text_id']}", "group": "T2", "polarity": "positive",
            "text": str(r["description"]).strip(), "source_file": "embedding_visual_descriptions.csv",
            "source_row": r["text_id"], "node_id": r["node_id"],
            "subtype": str(r.get("morphology_subtype", "")), "role": "v0.2_positive_visual",
            "note": "",
        })
    return out


def build_t3(v2_root: Path) -> list[dict]:
    df = pd.read_csv(v2_root / "embedding_visual_descriptions.csv")
    out = []
    for _, r in df.iterrows():
        role = str(r["grounding_role"])
        if role not in ("positive_region", "hard_negative_region"):
            continue
        pol = "positive" if role == "positive_region" else "negative"
        out.append({
            "text_id": f"T3_{r['text_id']}", "group": "T3", "polarity": pol,
            "text": str(r["description"]).strip(), "source_file": "embedding_visual_descriptions.csv",
            "source_row": r["text_id"], "node_id": r["node_id"],
            "subtype": str(r.get("morphology_subtype", "")),
            "role": f"v0.2_{'positive_visual' if pol == 'positive' else 'hard_negative_visual'}",
            "note": "",
        })
    return out


def build_instructions(v2_root: Path) -> list[dict]:
    df = pd.read_csv(v2_root / "grounding_instructions.csv")
    out = []
    for _, r in df.iterrows():
        out.append({
            "text_id": f"I0_{r['text_id']}", "group": "I0", "polarity":
                "positive" if str(r["grounding_role"]) == "positive_region" else
                ("negative" if str(r["grounding_role"]) == "hard_negative_region" else "neutral"),
            "text": str(r["description"]).strip(), "source_file": "grounding_instructions.csv",
            "source_row": r["text_id"], "node_id": r["node_id"],
            "subtype": str(r.get("morphology_subtype", "")), "role": "v0.2_grounding_instruction",
            "note": "functional prompt, deliberately not mixed with visual descriptions",
        })
    return out


def balanced_subset(ids_pos: list[str], ids_neg: list[str], seed: int) -> tuple[list[str], list[str]]:
    rng = np.random.default_rng(seed)
    n = min(len(ids_pos), len(ids_neg))
    pos = list(rng.choice(sorted(ids_pos), size=n, replace=False))
    neg = list(rng.choice(sorted(ids_neg), size=n, replace=False))
    return sorted(pos), sorted(neg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg["project"]["root"])
    log = setup_logging("encode_texts", str(root / "reports"))

    v1 = Path(cfg["paths"]["kb_v01_root"])
    v2 = Path(cfg["paths"]["kb_v02_root"])
    out_texts = Path(cfg["paths"]["out_texts"])
    out_texts.mkdir(parents=True, exist_ok=True)

    t0 = build_t0()
    t1_used, t1_amb = build_t1(v1)
    t2 = build_t2(v2)
    t3 = build_t3(v2)
    i0 = build_instructions(v2)

    save_csv(out_texts / "t0_minimal_prompt.csv", t0)
    save_csv(out_texts / "t1_v01_core.csv", t1_used)
    save_csv(out_texts / "t1_v01_ambiguous.csv", t1_amb)
    save_csv(out_texts / "t2_v02_positive.csv", t2)
    save_csv(out_texts / "t3_v02_contrastive.csv", t3)
    save_csv(out_texts / "i0_instructions.csv", i0)

    all_texts = t0 + t1_used + t2 + t3 + i0 + t1_amb
    # de-duplicate by text_id (T2 and T3 reuse the same v0.2 descriptions under
    # different ids on purpose: they belong to different experiment groups)
    meta = pd.DataFrame(all_texts)
    save_csv(out_texts / "text_metadata.csv", meta.to_dict("records"))

    def ids(rows, pol=None):
        return [r["text_id"] for r in rows if pol is None or r["polarity"] == pol]

    groups = {
        "T0": {"positives": ids(t0, "positive"), "negatives": ids(t0, "negative"), "other": []},
        "T1": {"positives": ids(t1_used, "positive"), "negatives": ids(t1_used, "negative"),
               "other": ids(t1_amb)},
        "T2": {"positives": ids(t2, "positive"), "negatives": [], "other": []},
        "T3": {"positives": ids(t3, "positive"), "negatives": ids(t3, "negative"), "other": []},
        "I0": {"positives": ids(i0, "positive"), "negatives": ids(i0, "negative"), "other": []},
    }
    # balanced variants (deterministic, seed from config)
    for g in ["T1", "T3"]:
        p, n = balanced_subset(groups[g]["positives"], groups[g]["negatives"], cfg["project"]["seed"])
        groups[f"{g}_balanced"] = {"positives": p, "negatives": n, "other": []}
    # T2 has no negatives: build a matched balanced variant against T1 negatives
    p2, n2 = balanced_subset(groups["T2"]["positives"], groups["T1"]["negatives"], cfg["project"]["seed"])
    groups["T2_balanced"] = {"positives": p2, "negatives": n2, "other": []}
    groups["T0_aligned"] = groups["T0"]
    save_json(out_texts / "text_groups.json", groups)

    log.info(
        "texts: T0=%d(%d+/%d-) T1=%d(%d+/%d-,%d ambiguous) T2=%d(+ only) T3=%d(%d+/%d-) I0=%d",
        len(groups["T0"]["positives"]) + len(groups["T0"]["negatives"]),
        len(groups["T0"]["positives"]), len(groups["T0"]["negatives"]),
        len(t1_used), len(groups["T1"]["positives"]), len(groups["T1"]["negatives"]), len(t1_amb),
        len(groups["T2"]["positives"]),
        len(t3), len(groups["T3"]["positives"]), len(groups["T3"]["negatives"]), len(i0),
    )

    # ---------------- encode ----------------
    from load_qwen_embedding import Qwen3VLEmbeddingEncoder

    enc = Qwen3VLEmbeddingEncoder(
        model_name_or_path=cfg["model"]["name_or_path"],
        dtype=cfg["model"]["dtype"],
        default_instruction=cfg["model"]["default_instruction"],
        max_length=cfg["model"]["max_length"],
        min_pixels=cfg["model"]["min_pixels"],
        max_pixels=cfg["model"]["max_pixels"],
        attn_implementation=cfg["model"]["attn_implementation"],
        cache_dir=cfg["paths"]["emb_text"],
        short_name=cfg["model"]["short_name"],
    )
    emb = enc.encode_texts(
        [r["text"] for r in all_texts], batch_size=cfg["runtime"]["batch_size_text"], kind="text_library"
    )
    out_dir = Path(cfg["paths"]["emb_text"])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "text_embeddings.npy", emb.astype(np.float32))
    save_csv(out_dir / "text_index.csv", [{"row": i, **r} for i, r in enumerate(all_texts)])
    log.info("text embeddings: %s  (cached %d items)", emb.shape, enc.stats["cache_hits"])
    save_json(out_dir / "encoder_info.json", enc.describe())
    print("ENCODE_TEXTS_OK", emb.shape)


if __name__ == "__main__":
    main()
