"""Caption parsing and lightweight validity checks."""
from __future__ import annotations

import json
import re
from typing import Dict, Tuple

FIELDS = {
    "global": ["global_description", "dominant_structures", "arc_continuity",
               "visible_bending", "crossings", "diffuse_emission",
               "visibility_limitations", "uncertain_observations"],
    "L": ["local_description", "primary_geometry", "curvature", "returning_structure",
          "winding_evidence", "arc_continuity", "crossing_evidence", "visibility",
          "uncertain_features"],
    "C": ["local_description", "context_relation", "primary_geometry", "curvature",
          "returning_structure", "winding_evidence", "crossing_evidence", "visibility",
          "uncertain_features"],
    "H": ["local_description", "context_relation", "primary_geometry", "curvature",
          "returning_structure", "winding_evidence", "crossing_evidence", "visibility",
          "global_context_support", "global_context_conflict", "uncertain_features"],
}


def parse_json(text: str) -> Tuple[dict, bool, str]:
    """Return (obj, success, error). Never rewrites observations."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?", "", t).strip()
    t = re.sub(r"```$", "", t).strip()
    try:
        return json.loads(t), True, ""
    except Exception as e:
        m = re.search(r"\{.*\}", t, re.S)
        if m:
            try:
                return json.loads(m.group(0)), True, ""
            except Exception as e2:
                return {}, False, f"{type(e).__name__}: {e2}"
        return {}, False, f"{type(e).__name__}: {e}"


def salvage_field(text: str, name: str) -> str:
    """Extract a JSON string field even when the generation was truncated."""
    marker = f'"{name}"'
    i = text.find(marker)
    if i < 0:
        return ""
    j = text.find(":", i + len(marker))
    if j < 0:
        return ""
    k = text.find('"', j + 1)
    if k < 0:
        return ""
    out, esc = [], False
    for ch in text[k + 1:]:
        if esc:
            out.append(ch); esc = False; continue
        if ch == "\\":
            esc = True; out.append(ch); continue
        if ch == '"':
            break
        out.append(ch)
    return "".join(out).strip()


def validate(obj: dict, kind: str, cfg: dict) -> Dict:
    if not isinstance(obj, dict):
        obj = {}
    fields = FIELDS[kind]
    missing = [f for f in fields if f not in obj]
    desc = str(obj.get("local_description" if kind != "global" else "global_description", ""))
    words = len(desc.split())
    low = desc.lower()
    bad = [p for p in cfg["evaluation"]["caption_quality"]["forbidden_claims"] if p in low]
    motion = any(w in low for w in ["moving", "in motion", "rotating", "rotation", "evolving",
                                    "over time", "temporal"])
    return {"missing_fields": missing, "n_missing": len(missing),
            "description_words": words, "forbidden_claims": bad,
            "motion_claim": int(motion), "empty": int(words == 0)}
