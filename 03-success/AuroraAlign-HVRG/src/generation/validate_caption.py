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
        obj = json.loads(t)
        if not isinstance(obj, dict):return {}, False, "Expected a JSON object"
        return obj, True, ""
    except Exception as e:
        m = re.search(r"\{.*\}", t, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                if not isinstance(obj, dict):return {}, False, "Expected a JSON object"
                return obj, True, ""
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
    fields = FIELDS['H' if kind == 'H9' else kind]
    missing = [f for f in fields if f not in obj]
    desc_field = "global_description" if kind == "global" else "local_description"
    value = obj.get(desc_field, "")
    desc = value if isinstance(value, str) else ""
    words = len(desc.split())
    low = desc.lower()
    bad = [p for p in cfg["evaluation"]["caption_quality"]["forbidden_claims"] if p in low]
    motion = any(w in low for w in ["moving", "in motion", "rotating", "rotation", "evolving",
                                    "over time", "temporal"])
    # Explicit JSON null is a recorded unknown observation, not an omitted field
    # or evidence for absence. Preserve it verbatim; never synthesize a shape label.
    null_fields = [f for f in fields if f != desc_field and f in obj and obj[f] is None]
    invalid_types = [f for f in fields if f in obj and
                     ((obj[f] is not None and not isinstance(obj[f], (str, list, bool)))
                      or (f == desc_field and not isinstance(obj[f], str)))]
    schema_ok = not missing and not invalid_types and isinstance(obj.get(desc_field), str) and words > 0
    return {"missing_fields": missing, "n_missing": len(missing),
            "null_fields": null_fields, "schema_version": "nullable_observations_v1",
            "invalid_types": invalid_types, "schema_success": bool(schema_ok),
            "description_words": words, "forbidden_claims": bad,
            "motion_claim": int(motion), "empty": int(words == 0)}
