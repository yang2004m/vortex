"""AuroraAlign text conditions (T0–T5) for the Scientific Semantic Contribution Benchmark.

Every condition has the SAME number of positives and negatives (12 + 12) so that
a performance difference cannot be explained by more texts in one class.

    T0  scientific morphology descriptions   (v0.1 + v0.2, provenance kept)
    T1  minimal category descriptions        (short, hand written)
    T2  generic visual descriptions          (length-matched, no vortex/arc semantics)
    T3  semantic destruction: word-shuffled T0 (same vocabulary/word count)
    T3b semantic control: grammatical but morphologically wrong relations
    T4  random fixed unit prototypes         (12 per class, 5 fixed seeds)
    T5  learnable class prototypes           (1 per class, trained)

T3 is *not* a clean "no semantics" control (shuffled text has an unnatural
distribution); T3b is the stricter control recommended by the task book and is
therefore reported separately.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

N_PER_CLASS = 12

# ---------------------------------------------------------------------------
# T0 — scientific descriptions, taken verbatim from the knowledge bases
# ---------------------------------------------------------------------------
T0_POS_SOURCES = [
    ("v0.1", "T001"), ("v0.1", "T002"), ("v0.1", "T003"), ("v0.1", "T005"),
    ("v0.1", "T007"), ("v0.1", "T008"),
    ("v0.2", "G_P01_visual"), ("v0.2", "G_P02_visual"), ("v0.2", "G_P03_visual"),
    ("v0.2", "G_P04_visual"), ("v0.2", "G_P07_visual"), ("v0.2", "G_P08_visual"),
]
T0_NEG_SOURCES = [
    ("v0.1", "T031"), ("v0.1", "T032"), ("v0.1", "T033"), ("v0.1", "T035"),
    ("v0.1", "T036"), ("v0.1", "T039"),
    ("v0.2", "G_H01_visual"), ("v0.2", "G_H02_visual"), ("v0.2", "G_H03_visual"),
    ("v0.2", "G_H04_visual"), ("v0.2", "G_H06_visual"), ("v0.2", "G_H07_visual"),
]

# ---------------------------------------------------------------------------
# T1 — minimal category descriptions (short, same information for both classes)
# ---------------------------------------------------------------------------
T1_POS = [
    "A localized auroral vortex with visible winding.",
    "A spiral aurora with a clear curled arm.",
    "An auroral arc that curls around a center.",
    "A small wound vortex in the aurora.",
    "A curled auroral structure with a returning arm.",
    "A compact spiral-shaped auroral form.",
    "An auroral band bending back on itself.",
    "A localized auroral curl.",
    "A vortex-shaped auroral pattern.",
    "A hook-shaped auroral segment with a returning tip.",
    "A wound auroral arc around a local center.",
    "A spiral auroral structure.",
]
T1_NEG = [
    "An auroral arc without a localized vortex.",
    "A smooth auroral arc with no winding.",
    "An open auroral band with no curl.",
    "A simple curved aurora without a vortex.",
    "A straight auroral arc across the sky.",
    "A non-vortical auroral structure.",
    "A smooth band-shaped aurora.",
    "An auroral arc with separated open ends.",
    "A plain auroral arc with no returning arm.",
    "A gently curved auroral ribbon.",
    "A diffuse aurora without any spiral.",
    "An open elongated auroral band.",
]

# ---------------------------------------------------------------------------
# T2 — generic visual descriptions (length-matched, no vortex/arc morphology terms)
# ---------------------------------------------------------------------------
T2_POS = [
    "A bright elongated luminous pattern surrounded by a much darker background region.",
    "A high-contrast light structure visible against an otherwise dark sky background.",
    "A distinctly brighter emission patch standing out from the surrounding dim field.",
    "A luminous structure with a clear boundary and a relatively bright local maximum.",
    "A compact bright region with strong local contrast inside the observed field.",
    "A bright elongated feature whose intensity clearly exceeds the nearby background level.",
    "A prominent light pattern occupying a well-defined part of the observed sky field.",
    "A luminous area with sharp edges and a locally elevated brightness maximum.",
    "A bright feature of moderate size placed away from the darkest part of the field.",
    "A clearly visible light structure with an uneven but coherent brightness profile.",
    "A strongly emitting region whose outline is distinguishable from the background.",
    "A bright local patch of emission surrounded by weaker and smoother luminosity.",
]
T2_NEG = [
    "A faint and diffuse luminous pattern spread over a large part of the dark field.",
    "A low-contrast light structure blending gradually into the surrounding dark sky.",
    "A dim emission region without any clearly brighter local maximum in the field.",
    "A smooth luminous area with very weak boundaries against the background.",
    "A broad faint glow with no compact bright feature inside the observed field.",
    "A uniformly dim feature whose intensity barely exceeds the background level.",
    "A weak light pattern occupying an indistinct part of the observed sky field.",
    "A diffuse luminous area with soft edges and no elevated brightness maximum.",
    "A faint feature of large size placed in the darker part of the observed field.",
    "A barely visible light structure with a smooth and even brightness profile.",
    "A weakly emitting region whose outline cannot be separated from the background.",
    "A faint local patch of emission surrounded by slightly brighter luminosity.",
]


def _load_kb(data_cfg: dict) -> Dict[str, str]:
    v1 = pd.read_csv(data_cfg["paths"]["kb_v01"])
    v2 = pd.read_csv(data_cfg["paths"]["kb_v02"])
    d = {}
    for _, r in v1.iterrows():
        d[("v0.1", r["text_id"])] = str(r["description"]).strip()
    for _, r in v2.iterrows():
        d[("v0.2", r["text_id"])] = str(r["description"]).strip()
    return d


def shuffle_words(text: str, seed: int) -> str:
    """Deterministic word shuffle that preserves the vocabulary and word count."""
    rng = np.random.default_rng(seed)
    words = text.split()
    idx = rng.permutation(len(words))
    out = [words[i] for i in idx]
    # keep capitalisation / final period of the original for a natural look
    out[0] = out[0].capitalize()
    if not out[-1].endswith("."):
        out[-1] = out[-1].rstrip(".,;") + "."
    return " ".join(out)


# grammatical but morphologically WRONG descriptions (stricter control than shuffling)
T3B_POS = [
    "A smooth open auroral arc keeps separated ends and no returning arm.",
    "A straight auroral band passes the field with no locally rolled segment.",
    "Two crossing auroral arcs remain independently traceable without a wound center.",
    "An auroral band alternates open bends and never curls back on itself.",
    "A uniformly bright patch lies on an open curve without any local winding.",
    "A U-shaped auroral band has an open interior and separated ends.",
    "A smooth ribbon changes brightness along its length but never returns.",
    "An angular kink joins elongated segments and the path stays open.",
    "A broad diffuse glow surrounds a faint arc with no spiral center.",
    "A pair of overlapping arcs keeps separate outlines and no connected curl.",
    "A gently curved band approaches the boundary with an open visible outline.",
    "A single elongated arc has smooth edges and a simple arching outline.",
]
T3B_NEG = [
    "A spiral auroral arm wraps around a local center and returns inward.",
    "A wound auroral structure curls back toward its own interior.",
    "A compact rolled bend forms a hook with a visible returning tip.",
    "A connected luminous arm traces a continuous path around a local center.",
    "A localized curl interrupts the arc and turns back toward the ribbon.",
    "A spiral arm joins a longer arc through a visible connecting segment.",
    "A coherent winding outline remains visible around a compact region.",
    "An auroral ribbon bends inward and its outline traces a wound spiral.",
    "A hook-shaped segment has a returning tip connected to the boundary.",
    "A chain of small spirals forms separate wound centers along the ribbon.",
    "A curled auroral boundary encloses a local center inside the emission.",
    "A returning luminous arm completes one turn around a compact core.",
]


def build_banks(data_cfg: dict) -> Dict[str, Dict[str, List[str]]]:
    kb = _load_kb(data_cfg)
    t0_pos = [kb[s] for s in T0_POS_SOURCES]
    t0_neg = [kb[s] for s in T0_NEG_SOURCES]
    assert len(t0_pos) == len(t0_neg) == N_PER_CLASS
    assert len(T1_POS) == len(T1_NEG) == N_PER_CLASS
    assert len(T2_POS) == len(T2_NEG) == N_PER_CLASS
    assert len(T3B_POS) == len(T3B_NEG) == N_PER_CLASS
    t3_pos = [shuffle_words(t, 100 + i) for i, t in enumerate(t0_pos)]
    t3_neg = [shuffle_words(t, 200 + i) for i, t in enumerate(t0_neg)]
    return {
        "T0": {"positives": t0_pos, "negatives": t0_neg,
               "provenance": {"source": "v0.1 + v0.2 verbatim", "sources_pos": T0_POS_SOURCES,
                              "sources_neg": T0_NEG_SOURCES}},
        "T1": {"positives": T1_POS, "negatives": T1_NEG, "provenance": {"source": "handwritten minimal"}},
        "T2": {"positives": T2_POS, "negatives": T2_NEG,
               "provenance": {"source": "handwritten generic visual, length matched"}},
        "T3": {"positives": t3_pos, "negatives": t3_neg,
               "provenance": {"source": "word-shuffled T0 (vocabulary and word count preserved)"}},
        "T3b": {"positives": T3B_POS, "negatives": T3B_NEG,
                "provenance": {"source": "grammatical but morphologically inverted relations"}},
    }


# ---------------------------------------------------------------------------
# counterfactual pairs (Phase 1.3)
# ---------------------------------------------------------------------------
COUNTERFACTUAL_PAIRS = [
    ("CF1_winding_vs_smooth",
     "A luminous auroral arm winds around a local center and forms a recognized spiral.",
     "A luminous auroral arm curves smoothly across the sky without returning to a center."),
    ("CF2_curl_vs_crossing",
     "One auroral arm curls back toward the ribbon and closes a compact wound structure.",
     "Two auroral arcs cross each other while both open paths continue beyond the crossing."),
    ("CF3_spiral_vs_ubend",
     "A spiral auroral structure turns around its own core with a returning arm.",
     "A U-shaped auroral bend opens outward with separated ends and no returning arm."),
    ("CF4_winding_vs_irregular",
     "A coherent winding outline stays traceable around a compact vortex core.",
     "An irregular brightness variation runs along an otherwise smooth and open arc."),
]

# rephrasings of the same winding description (wording sensitivity, Phase 1.4)
REPHRASINGS = [
    "A spiral-shaped auroral arm winds around a local center.",
    "An auroral arm curls around a compact local center into a spiral.",
    "A wound auroral structure spirals inward toward a localized core.",
    "The auroral arc turns back around a local center forming a spiral arm.",
]


def main() -> None:
    import yaml

    with open(ROOT / "configs/data.yaml", "r", encoding="utf-8") as fh:
        data_cfg = yaml.safe_load(fh)
    banks = build_banks(data_cfg)
    out = ROOT / "data" / "texts"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    meta = {}
    for name, b in banks.items():
        for pol in ("positives", "negatives"):
            for i, t in enumerate(b[pol]):
                rows.append({"bank": name, "polarity": pol[:-1], "idx": i, "text": t})
        meta[name] = b["provenance"]
    pd.DataFrame(rows).to_csv(out / "text_banks.csv", index=False, encoding="utf-8-sig")
    with open(out / "text_banks.json", "w", encoding="utf-8") as fh:
        json.dump(banks, fh, ensure_ascii=False, indent=2)
    cf = [{"pair_id": p, "winding_text": a, "control_text": b} for p, a, b in COUNTERFACTUAL_PAIRS]
    pd.DataFrame(cf).to_csv(out / "counterfactual_pairs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"rephrasing_id": [f"R{i}" for i in range(len(REPHRASINGS))],
                  "text": REPHRASINGS}).to_csv(out / "rephrasings.csv", index=False, encoding="utf-8-sig")
    print("TEXT_BANKS_OK", {k: (len(v["positives"]), len(v["negatives"])) for k, v in banks.items()})


if __name__ == "__main__":
    main()

