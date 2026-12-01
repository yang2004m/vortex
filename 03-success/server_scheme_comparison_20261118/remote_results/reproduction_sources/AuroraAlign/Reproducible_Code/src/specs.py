"""AuroraAlign experiment specification catalogue.

Every entry maps a short config id to an `AlignSpec`, and every id used in the
reports is defined here (single source of truth for the ablation table).
"""
from __future__ import annotations

from typing import Dict, List

from align_pipeline import AlignSpec

TEXT_BANKS = ["T0", "T1", "T2", "T3", "T3b"]
RANDOM_BANKS = [f"random:{s}" for s in (0, 1, 2)]


def _s(name: str, **kw) -> AlignSpec:
    return AlignSpec(name=name, **kw)


# ---- Phase 1: text conditions (frozen and matched training) ----
def phase1_specs() -> List[AlignSpec]:
    out = []
    for b in TEXT_BANKS:
        out.append(_s(f"P1_frozen_{b}", adapter="frozen", codes=b))
        out.append(_s(f"P1_train_{b}", adapter="dual", codes=b))
    for b in RANDOM_BANKS:
        out.append(_s(f"P1_frozen_{b}", adapter="frozen", codes=b))
        out.append(_s(f"P1_train_{b}", adapter="dual", codes=b))
    out.append(_s("P1_frozen_learnable", adapter="frozen", codes="learnable"))
    out.append(_s("P1_train_learnable", adapter="dual", codes="learnable"))
    return out


# ---- Phase 2: adapter modes ----
def phase2_specs() -> List[AlignSpec]:
    return [
        _s("P2_frozen", adapter="frozen", codes="T0"),
        _s("P2_visual", adapter="visual", codes="T0"),
        _s("P2_image", adapter="image", codes="T0"),
        _s("P2_text", adapter="text", codes="T0"),
        _s("P2_dual", adapter="dual", codes="T0"),
        _s("P2_dual_preserve", adapter="dual", codes="T0", preserve=0.1),
    ]


# ---- Phase 3: hard negatives ----
def phase3_specs() -> List[AlignSpec]:
    return [
        _s("P3_none", adapter="dual", codes="T0", hard_neg="none"),
        _s("P3_random", adapter="dual", codes="T0", hard_neg="random"),
        _s("P3_hard", adapter="dual", codes="T0", hard_neg="hard"),
        _s("P3_mixed", adapter="dual", codes="T0", hard_neg="mixed"),
    ]


# ---- Phase 4: consistency ----
def phase4_specs() -> List[AlignSpec]:
    return [
        _s(f"P4_cons_{w}", adapter="dual", codes="T0", hard_neg="hard", consistency=w)
        for w in (0.0, 0.25, 0.5, 1.0)
    ]


# ---- Phase 8: ablation table A0–B5 ----
def ablation_specs() -> List[AlignSpec]:
    return [
        _s("A0", adapter="frozen", codes="T1"),
        _s("A1", adapter="frozen", codes="T0"),
        _s("A2", adapter="image", codes="T0"),
        _s("A3", adapter="dual", codes="T0"),
        _s("A4", adapter="dual", codes="T0", hard_neg="hard"),
        _s("A5", adapter="dual", codes="T0", hard_neg="hard", preserve=0.1),
        _s("A6", adapter="dual", codes="T0", hard_neg="hard", preserve=0.1, consistency=0.5),
        _s("B0", adapter="image", codes="random:0"),
        _s("B1", adapter="image", codes="learnable"),
        _s("B2", adapter="dual", codes="T1"),
        _s("B3", adapter="dual", codes="T3"),
    ]


# ---- Phase 6: data efficiency ----
def data_efficiency_specs() -> List[AlignSpec]:
    return [
        _s("DE_frozen", adapter="frozen", codes="T0"),
        _s("DE_visual", adapter="visual", codes="T0"),
        _s("DE_image", adapter="image", codes="T0"),
        _s("DE_dual", adapter="dual", codes="T0"),
        _s("DE_dual_hard", adapter="dual", codes="T0", hard_neg="hard"),
        _s("DE_aurora", adapter="dual", codes="T0", hard_neg="hard", preserve=0.1, consistency=0.5),
        _s("DE_learnable", adapter="dual", codes="learnable", hard_neg="hard"),
    ]


ALL = {
    "phase1": phase1_specs,
    "phase2": phase2_specs,
    "phase3": phase3_specs,
    "phase4": phase4_specs,
    "ablation": ablation_specs,
    "data_efficiency": data_efficiency_specs,
}
