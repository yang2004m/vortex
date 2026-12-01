"""Deterministic, documented parsing of the text knowledge base.

The task requires every text to carry a *visual observability* description:

    morphology_type, visual_requirements, requires_full_spiral,
    requires_winding_center, requires_context, temporal_claim,
    physical_interpretation, text_role, original_source_id

None of these fields may be invented.  Everything below is a fixed regex /
lookup rule applied to the original description and the original metadata
columns of the v0.1 / v0.2 banks; when a rule does not match, the field is
``False`` (a boolean requirement that is demonstrably not stated) or
``unknown`` (a categorical field that cannot be resolved).  The rules are fixed
before any image or test result is seen.
"""
from __future__ import annotations

import re
from typing import Dict, List

import pandas as pd

# ---------------------------------------------------------------------------
# fixed mappings (copied from configs/data.yaml semantics, kept here so the
# parser is testable without yaml)
# ---------------------------------------------------------------------------
SUBTYPE_FAMILY = {
    "V1": "spiral",
    "V2": "curl",
    "V3": "hook_fold",
    "N1": "smooth_arc",
    "N2": "crossing",
    "N3": "diffuse",
    "H": "hard_negative",
    "V1/V2": "spiral_curl",
    "unknown": "unknown",
}

V01_POLARITY = {"Vortex": "positive", "Non-Vortex": "negative", "ambiguous": "ambiguous"}
V02_POLARITY = {
    "positive_region": "positive",
    "hard_negative_region": "negative",
    "boundary_guidance": "guidance",
    "context": "context",
}

POLARITY_ROLE = {
    "positive": "positive_region",
    "negative": "negative_region",
    "guidance": "boundary_guidance",
    "context": "context",
    "ambiguous": "ambiguous",
}

# ---------------------------------------------------------------------------
# regex rules (fixed a priori)
# ---------------------------------------------------------------------------
RE_SPIRAL = re.compile(r"\b(spiral|spiralling|spiraling|wound|winding|coiled|coil|wraps?|wrap)\b", re.I)
RE_FULL = re.compile(r"\b(complete|full|closed|recognizable|connected outline|entire)\b", re.I)
RE_CENTER = re.compile(
    r"\b(localized center|local center|localized core|around a (local )?center|"
    r"central (core|region)|inner (core|center)|winding center|spiral center)\b", re.I)
RE_CONTEXT = re.compile(
    r"\b(extended|larger|surrounding|background|context|wider|adjacent|neighbou?r(ing)?|"
    r"within an? (otherwise|larger)|only part of)\b", re.I)
RE_CONTINUITY = re.compile(r"\b(connected|continuity|continuous|joins?|joining|segment)\b", re.I)
RE_CROSSING = re.compile(r"\b(cross(es|ing)?|intersect(s|ing)?|overlap)\b", re.I)
RE_BRIGHTNESS = re.compile(r"\b(bright|faint|dim|diffuse|fuzzy|sharp|distinct)\b", re.I)
RE_TEMPORAL = re.compile(
    r"\b(rotat(e|es|ing|ion)|evolv(e|es|ing)|develop(s|ing)?|drift(s|ing)?|"
    r"motion|moving|over time|temporal|propagat(e|es|ing)|time series|persist(s|ing)?)\b", re.I)
RE_PHYSICAL = re.compile(
    r"\b(current(s)?|field[- ]aligned|precipitat(e|ion|ing)|particle(s)?|energy|"
    r"magnetic( field)?|ionospher(e|ic)|conductivit(y|ies)|Bz|IMF|acceleration|electron(s)?)\b", re.I)


def _flag(pattern: re.Pattern, text: str) -> bool:
    return bool(pattern.search(text or ""))


def parse_description(desc: str) -> Dict:
    """Extract the visual-observability fields from one English description."""
    d = desc or ""
    spiral = _flag(RE_SPIRAL, d)
    full = spiral and _flag(RE_FULL, d)
    center = _flag(RE_CENTER, d)
    context = _flag(RE_CONTEXT, d)
    continuity = _flag(RE_CONTINUITY, d)
    crossing = _flag(RE_CROSSING, d)
    brightness = _flag(RE_BRIGHTNESS, d)
    temporal = _flag(RE_TEMPORAL, d)
    physical = _flag(RE_PHYSICAL, d)
    req = []
    if full:
        req.append("full_spiral")
    if center:
        req.append("winding_center")
    if context:
        req.append("surrounding_context")
    if continuity:
        req.append("arc_continuity")
    if crossing:
        req.append("crossing")
    if brightness:
        req.append("brightness_contrast")
    if temporal:
        req.append("temporal_change")
    if physical:
        req.append("physical_interpretation")
    return {
        "requires_full_spiral": full,
        "requires_winding_center": center,
        "requires_context": context,
        "requires_arc_continuity": continuity,
        "requires_crossing": crossing,
        "requires_brightness_contrast": brightness,
        "temporal_claim": temporal,
        "physical_interpretation": physical,
        "visual_requirements": ";".join(req) if req else "none",
        # a static all-sky frame can support geometry/brightness but not a
        # rotation/evolution claim; such texts are marked unobservable-as-stated
        "static_observable": not temporal,
        "observability_note": ("temporal claim cannot be verified from a single static ASI frame"
                               if temporal else "static-observable"),
    }


def build_text_manifest(codex_dir, data_cfg: Dict | None = None) -> pd.DataFrame:
    """Merge the v0.1 and v0.2 banks into one standardised text manifest."""
    from pathlib import Path

    codex_dir = Path(codex_dir)
    rows: List[Dict] = []
    v01 = pd.read_csv(codex_dir / "source_texts" / "v0.1_english.csv")
    for _, r in v01.iterrows():
        desc = str(r["description"])
        polarity = V01_POLARITY.get(str(r["class_label"]), "unknown")
        subtype = str(r["morphology_subtype"])
        row = {
            "text_id": str(r["text_id"]),
            "text_bank": "v0.1",
            "description": desc,
            "n_words": len(desc.split()),
            "original_source_id": str(r["parent_knowledge_id"]),
            "source_paper_id": str(r["source_paper_id"]),
            "class_label": str(r["class_label"]),
            "grounding_role": "",
            "morphology_subtype": subtype,
            "polarity": polarity,
            "text_role": POLARITY_ROLE.get(polarity, "unknown"),
            "morphology_type": SUBTYPE_FAMILY.get(subtype, "unknown"),
            "is_hard_negative": bool(r.get("is_hard_negative", False)),
            "is_ambiguous": bool(r.get("is_ambiguous", False)),
            "original_verified": bool(r.get("verified", False)),
            "include_in_embedding_baseline": True,
        }
        row.update(parse_description(desc))
        rows.append(row)

    v02 = pd.read_csv(codex_dir / "source_texts" / "v0.2_english.csv")
    for _, r in v02.iterrows():
        desc = str(r["description"])
        role = str(r["grounding_role"])
        polarity = V02_POLARITY.get(role, "unknown")
        subtype = str(r["morphology_subtype"])
        row = {
            "text_id": str(r["text_id"]),
            "text_bank": "v0.2",
            "description": desc,
            "n_words": len(desc.split()),
            "original_source_id": str(r["node_id"]),
            "source_paper_id": str(r["source_paper_ids"]),
            "class_label": "",
            "grounding_role": role,
            "morphology_subtype": subtype,
            "polarity": polarity,
            "text_role": role,
            "morphology_type": SUBTYPE_FAMILY.get(subtype, "unknown"),
            "is_hard_negative": role == "hard_negative_region",
            "is_ambiguous": polarity in ("guidance", "context", "unknown"),
            "original_verified": bool(r.get("image_verified", False)) or bool(r.get("expert_verified", False)),
            "include_in_embedding_baseline": bool(r.get("include_in_embedding_baseline", True)),
        }
        row.update(parse_description(desc))
        rows.append(row)

    df = pd.DataFrame(rows)
    # every text must be traceable to its original knowledge node
    assert df["text_id"].is_unique
    assert df["original_source_id"].astype(str).str.len().gt(0).all()
    return df


def text_rules_documentation() -> str:
    """Human-readable description of the pre-registered parsing rules."""
    return "\n".join([
        "| 字段 | 规则（先固定，与图像无关） |",
        "|---|---|",
        "| `morphology_type` | 由原始 `morphology_subtype` 查表：V1 spiral, V2 curl, V3 hook_fold, "
        "N1 smooth_arc, N2 crossing, N3 diffuse, H hard_negative, V1/V2 spiral_curl |",
        "| `polarity` | v0.1 `class_label`：Vortex→positive, Non-Vortex→negative, ambiguous→ambiguous；"
        "v0.2 `grounding_role`：positive_region→positive, hard_negative_region→negative, "
        "boundary_guidance→guidance, context→context |",
        "| `requires_full_spiral` | 描述含 spiral/wound/winding 且含 complete/full/closed/recognizable |",
        "| `requires_winding_center` | 描述含 localized center / around a center / central core 等 |",
        "| `requires_context` | 描述含 extended / larger / surrounding / only part of 等 |",
        "| `requires_arc_continuity` | 描述含 connected / continuity / joins / segment |",
        "| `requires_crossing` | 描述含 cross / intersect / overlap |",
        "| `temporal_claim` | 描述含 rotate/evolve/develop/drift/motion/over time 等时间演化词 |",
        "| `physical_interpretation` | 描述含 current/precipitation/particle/energy/magnetic field 等物理量 |",
        "| `static_observable` | `temporal_claim=False`（单帧静态图可直接核验）|",
        "| `text_role` | 由 polarity 映射：positive_region / negative_region / boundary_guidance / context / ambiguous |",
    ])


