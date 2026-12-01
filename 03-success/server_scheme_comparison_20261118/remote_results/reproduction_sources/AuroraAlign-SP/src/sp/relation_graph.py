"""Auditable text-relation graph for the ranking constraint (TSRP method D).

Rules are keyword based and applied to the *actual* description strings; every
assignment is written to results/phase2/relation_graph.csv so that a reader can
check it.  Texts whose wording does not clearly place them are `unknown` and are
excluded from the ranking loss (the task book explicitly allows Unknown for
ambiguous Fold/Curl/Spiral descriptions).
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

# group -> keywords that must appear (case-insensitive) in the description
RULES: List[Tuple[str, List[str]]] = [
    ("spiral_winding", ["spiral", "winds", "wound", "winding", "wraps", "turns around"]),
    ("curl_hook", ["curl", "curled", "hook", "rolled", "returning tip", "returns inward",
                   "bends back", "bending back"]),
    ("smooth_arc", ["smooth", "open", "separated ends", "parallel", "simple arch",
                    "uninterrupted", "gently curved", "no returning"]),
    ("crossing", ["cross", "crossing", "overlap", "intersection", "two auroral arcs"]),
    ("brightness_only", ["bright", "diffuse", "glow", "contrast"]),
]

# texts that mention two groups are ambiguous -> unknown
UNKNOWN_IF_MULTI = True


def assign_group(text: str) -> Tuple[str, str]:
    t = text.lower()
    hits = []
    for name, kws in RULES:
        if any(re.search(r"\b" + re.escape(k) if k.isalpha() else re.escape(k), t) for k in kws):
            hits.append(name)
    if not hits:
        return "unknown", "no keyword matched"
    if len(hits) == 1:
        return hits[0], "single group"
    # explicit priority: morphology-defining groups beat brightness-only
    priority = ["spiral_winding", "curl_hook", "crossing", "smooth_arc", "brightness_only"]
    for p in priority:
        if p in hits:
            if UNKNOWN_IF_MULTI and len(set(hits) - {"brightness_only"}) > 1:
                return "unknown", f"ambiguous: {hits}"
            return p, f"priority over {hits}"
    return "unknown", f"ambiguous: {hits}"


def build_graph(texts: List[str]) -> List[Dict[str, str]]:
    out = []
    for i, t in enumerate(texts):
        g, why = assign_group(t)
        out.append({"idx": i, "text": t, "group": g, "reason": why})
    return out
