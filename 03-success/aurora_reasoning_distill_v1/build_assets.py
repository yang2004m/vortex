"""Build the two model-facing assets from rubric_v1.json (stdlib only).

    python build_assets.py

Outputs (same folder):
  texts_operational_v1.csv   -- 10 operational texts in the EXACT schema of
                               AuroraAlign-ECPR/data/manifests/text_manifest.csv,
                               so they can be appended as a separate arm without
                               touching the 112 baseline texts.
  run_config_checklist.yaml  -- the run knobs for the checklist arm
                               (max_new_tokens must be raised, see README 4).

Design constraints:
  * include_in_embedding_baseline=False on every row: the 112-text baseline must
    stay untouched, otherwise the RQ3 comparison is confounded.
  * polarity=negative rows are the "fold is not a vortex" contrast -- they are
    what stops the embedding model from collapsing fold and curl.
"""
from __future__ import annotations

import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = r"D:\success\AuroraAlign-ECPR\data\manifests\text_manifest.csv"

COLUMNS = [
    "text_id", "text_bank", "description", "n_words", "original_source_id",
    "source_paper_id", "class_label", "grounding_role", "morphology_subtype",
    "polarity", "text_role", "morphology_type", "is_hard_negative",
    "is_ambiguous", "original_verified", "include_in_embedding_baseline",
    "requires_full_spiral", "requires_winding_center", "requires_context",
    "requires_arc_continuity", "requires_crossing", "requires_brightness_contrast",
    "temporal_claim", "physical_interpretation", "visual_requirements",
    "static_observable", "observability_note",
]

# (id, text, polarity, hard_negative, requires dict, subtype, visual_requirements)
TEXTS = [
    ("OP001", "en",
     "The bright band winds more than 180 degrees around a single local center, "
     "forming a closed or nearly closed return rather than a single broad bend.",
     "positive", False,
     dict(full_spiral=False, winding_center=True, arc_continuity=True),
     "wrap", "winding_center;cumulative_turning"),
    ("OP002", "en",
     "A dark lane runs inside the bright band, bright emission on both sides and "
     "closed ends, showing that the auroral curtain is folded into two stacked layers.",
     "positive", False,
     dict(winding_center=False, arc_continuity=True, context=True),
     "seam", "internal_seam;two_stacked_limbs"),
    ("OP003", "en",
     "The curl encloses a dark, emission-depleted core that is half-surrounded by "
     "the bright arm over at least 180 degrees.",
     "positive", False,
     dict(winding_center=True, context=True),
     "core", "enclosed_dark_core;wrap_angle"),
    ("OP004", "en",
     "A fan of fine striations rises above the fold or bright knot, marking "
     "field-aligned acceleration at the fold apex.",
     "positive", False,
     dict(context=True),
     "rays", "ray_fan;fold_apex"),
    ("OP005", "en",
     "The bright band only kinks or steps sideways without winding around a center, "
     "and the dark gap opens to the outside sky: this is a fold, not a vortex.",
     "negative", True,
     dict(winding_center=False),
     "fold", "kink_or_step;open_dark_bay"),
    ("OP011", "zh",
     "亮带绕同一个局部中心卷过一百八十度以上，形成闭合或近闭合的回弯，而不是一段宽缓的弯折。",
     "positive", False,
     dict(full_spiral=False, winding_center=True, arc_continuity=True),
     "wrap", "winding_center;cumulative_turning"),
    ("OP012", "zh",
     "亮带内部夹着一条暗线，两侧均为亮辐射且两端闭合，说明极光幕对折成两层叠置。",
     "positive", False,
     dict(winding_center=False, arc_continuity=True, context=True),
     "seam", "internal_seam;two_stacked_limbs"),
    ("OP013", "zh",
     "卷曲内部是被亮臂半包围（大于一百八十度）的辐射亏缺暗核。",
     "positive", False,
     dict(winding_center=True, context=True),
     "core", "enclosed_dark_core;wrap_angle"),
    ("OP014", "zh",
     "折点或亮结上方出现向高纬散开的扇形细条纹束，对应场向加速区。",
     "positive", False,
     dict(context=True),
     "rays", "ray_fan;fold_apex"),
    ("OP015", "zh",
     "亮带只折了一个角或横向错位成台阶，没有绕中心卷曲，内侧暗湾与外部暗天空连通：这是折叠，不是涡旋。",
     "negative", True,
     dict(winding_center=False),
     "fold", "kink_or_step;open_dark_bay"),
]


def n_words(text: str) -> int:
    # CJK counts per character; latin per whitespace token -- matches the
    # convention visible in the baseline manifest (T001 = 20 words for one sentence).
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    latin = sum(1 for tok in text.replace("\u3002", " ").replace("\uff0c", " ").split() if tok)
    return cjk if cjk else latin


def row(tid, lang, text, polarity, hard_neg, req, subtype, visuals):
    return {
        "text_id": tid,
        "text_bank": "rubric_v1",
        "description": text,
        "n_words": str(n_words(text)),
        "original_source_id": "rubric_v1",
        "source_paper_id": "",
        "class_label": "Vortex" if polarity == "positive" else "NonVortex",
        "grounding_role": "operational_predicate",
        "morphology_subtype": subtype,
        "polarity": polarity,
        "text_role": "positive_region" if polarity == "positive" else "hard_negative",
        "morphology_type": subtype,
        "is_hard_negative": str(hard_neg),
        "is_ambiguous": "False",
        "original_verified": "False",
        "include_in_embedding_baseline": "False",
        "requires_full_spiral": str(req.get("full_spiral", False)),
        "requires_winding_center": str(req.get("winding_center", False)),
        "requires_context": str(req.get("context", False)),
        "requires_arc_continuity": str(req.get("arc_continuity", False)),
        "requires_crossing": "False",
        "requires_brightness_contrast": "False",
        "temporal_claim": "False",
        "physical_interpretation": "",
        "visual_requirements": visuals,
        "static_observable": "True",
        "observability_note": "single-frame observable; no motion claim",
    }


def verify_against_manifest(header):
    if not os.path.exists(MANIFEST):
        print("WARN manifest not found, skip schema check:", MANIFEST)
        return
    with open(MANIFEST, encoding="utf-8-sig", newline="") as f:
        real = next(csv.reader(f))
    if real != header:
        missing = set(real) - set(header)
        extra = set(header) - set(real)
        raise SystemExit("SCHEMA MISMATCH missing=%s extra=%s" % (sorted(missing), sorted(extra)))
    print("schema check OK (%d columns, identical to baseline manifest)" % len(real))


def main():
    rows = [row(*t) for t in TEXTS]
    csv_path = os.path.join(HERE, "texts_operational_v1.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    verify_against_manifest(COLUMNS)

    rubric = json.load(open(os.path.join(HERE, "rubric_v1.json"), encoding="utf-8"))
    yaml_path = os.path.join(HERE, "run_config_checklist.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(
            "# checklist arm -- drop into configs/ next to protocol_v2.yaml\n"
            "checklist_arm:\n"
            "  modes: [evidence, checklist, checklist_knowledge]   # v2 baseline stays in the run\n"
            "  max_new_tokens: 220        # 160 truncates the pred JSON -> parser counts FAILURE\n"
            "  temperature: 0.0\n"
            "  seeds: [0, 1, 2]\n"
            "  teacher_prompts: teacher_prompt_v3.py\n"
            "  rubric: rubric_v1.json\n"
            "  audit: validate_contract.py\n"
            "  text_bank: texts_operational_v1.csv   # separate arm, 10 rows, baseline 112 untouched\n"
            "  gate:\n"
            "    order_consistency_min_delta: 0.05   # else do not train a student\n"
            "    winner_mismatch_max: 0.20           # else the model is not using the checklist\n"
        )

    print("wrote %s (%d rows)" % (os.path.basename(csv_path), len(rows)))
    print("wrote %s" % os.path.basename(yaml_path))
    print("predicates in rubric:", [p["id"] for p in rubric["predicates"]])
    print("embedding_texts zh/en:", len(rubric["embedding_texts"]["zh"]), len(rubric["embedding_texts"]["en"]))


if __name__ == "__main__":
    main()
