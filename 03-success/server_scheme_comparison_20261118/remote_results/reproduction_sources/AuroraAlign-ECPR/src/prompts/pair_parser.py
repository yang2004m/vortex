"""Strict parsing of the teacher's short JSON output.

Truncated or incomplete JSON is a FAILURE; it must not be salvaged or counted
as a valid preference.
"""
from __future__ import annotations

import json
from typing import Dict, Tuple

VALID_WINNERS = {"A", "B", "tie", "uncertain"}
REQUIRED = {"winner", "evidence_type", "evidence", "visibility"}


def parse_response(text: str) -> Tuple[Dict, bool, str]:
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:]
    try:
        obj = json.loads(t)
    except Exception as e:
        return {}, False, f"JSONDecodeError: {e}"
    if not isinstance(obj, dict):
        return {}, False, "not_a_dict"
    missing = [k for k in REQUIRED if k not in obj]
    if missing == ["visibility"]:
        obj["visibility"] = "unknown"
        obj["visibility_default"] = 1
    elif missing:
        return obj, False, f"missing_fields:{','.join(missing)}"
    raw = str(obj.get("winner", "")).strip().lower()
    norm = None
    if raw in ("a", "image a", "candidate a", "region a", "left"):
        norm = "A"
    elif raw in ("b", "image b", "candidate b", "region b", "right"):
        norm = "B"
    elif raw in ("tie", "neither", "equal", "no preference"):
        norm = "tie"
    elif raw in ("uncertain", "unclear", "insufficient", "insufficient evidence", "unclear evidence", "unknown", "cannot determine"):
        norm = "uncertain"
    if norm is None:
        return obj, False, f"invalid_winner:{obj.get('winner')}"
    obj["winner_raw"] = obj.get("winner")
    obj["winner"] = norm
    return obj, True, ""
