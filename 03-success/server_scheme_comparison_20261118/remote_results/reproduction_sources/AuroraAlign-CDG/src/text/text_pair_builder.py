"""Build and audit the target/distractor text pairs used by CDG.

Rules (fixed before any test result is seen):

* target texts are positive-polarity descriptions of a winding morphology
  (``spiral`` or ``curl``);
* distractors are negative-polarity descriptions of *visible* non-winding
  morphologies (``smooth_arc``, ``crossing``, ``diffuse``);
* ``hook_fold`` texts are **never** used as negatives: they may legitimately
  overlap with a curl query (the audit marks them as ambiguous);
* T3 random pairs use the same number of pairs and the same role pools, so the
  only difference is semantic pairing.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from cdg_utils.common import P, load_config, save_csv


def load_texts() -> pd.DataFrame:
    p = P()
    f = p["out_manifests"] / "text_manifest.csv"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing — run experiments/phase0_audit.py")
    return pd.read_csv(f)


def _check_pair(tman: pd.DataFrame, target: str, distractor: str,
                cfg: Dict) -> Dict:
    tgt = tman[tman["text_id"] == target]
    dis = tman[tman["text_id"] == distractor]
    if target == distractor:
        raise ValueError(f"identical pair {target}")
    if len(tgt) != 1 or len(dis) != 1:
        raise ValueError(f"unknown text id in pair {(target, distractor)}")
    tr, dr = tgt.iloc[0], dis.iloc[0]
    if tr["polarity"] != "positive":
        raise ValueError(f"target {target} is not positive")
    if dr["polarity"] != "negative":
        raise ValueError(f"distractor {distractor} is not negative")
    if str(dr["morphology_type"]) not in set(cfg["text"]["distractors"]):
        raise ValueError(f"distractor {distractor} morphology "
                         f"{dr['morphology_type']} not allowed")
    if str(tr["morphology_type"]) not in set(cfg["text"]["targets"]):
        raise ValueError(f"target {target} morphology {tr['morphology_type']} not a target")
    return {"target_morph": str(tr["morphology_type"]),
            "distractor_morph": str(dr["morphology_type"]),
            "target_text": str(tr["description"])[:120],
            "distractor_text": str(dr["description"])[:120]}


def build_pairs(cfg: Dict, tman: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    rows_t1, rows_t2 = [], []
    for grp, (tgt, dis) in cfg["text"]["T1"].items():
        info = _check_pair(tman, tgt, dis, cfg)
        rows_t1.append({"pair_id": f"T1_{grp}", "group": grp, "target_id": tgt,
                        "distractor_id": dis, "rationale": f"{grp} vs {info['distractor_morph']}",
                        **info})
    for k, (tgt, dis) in enumerate(cfg["text"]["T2"]):
        info = _check_pair(tman, tgt, dis, cfg)
        rows_t2.append({"pair_id": f"T2_{k:02d}", "group": info["target_morph"],
                        "target_id": tgt, "distractor_id": dis,
                        "rationale": f"{info['target_morph']} vs {info['distractor_morph']}",
                        **info})
    T1 = pd.DataFrame(rows_t1)
    T2 = pd.DataFrame(rows_t2)
    if T2["pair_id"].duplicated().any():
        raise ValueError("duplicate T2 pair")
    T3 = {}
    pos = tman[tman["polarity"] == "positive"]["text_id"].astype(str).tolist()
    neg = tman[(tman["polarity"] == "negative")
               & (tman["morphology_type"].isin(cfg["text"]["distractors"]))]["text_id"].astype(str).tolist()
    n = int(cfg["text"]["T3"]["n_pairs"])
    for seed in cfg["text"]["T3"]["seeds"]:
        rng = np.random.default_rng(int(seed))
        idx_t = rng.choice(len(pos), size=n, replace=False)
        idx_d = rng.choice(len(neg), size=n, replace=False)
        rows = []
        for j, (a, b) in enumerate(zip(idx_t, idx_d)):
            info = _check_pair(tman, pos[a], neg[b], cfg)
            rows.append({"pair_id": f"T3_s{seed}_{j:02d}", "group": "random",
                         "target_id": pos[a], "distractor_id": neg[b],
                         "rationale": "count/role-matched random pair", **info})
        T3[int(seed)] = pd.DataFrame(rows)
    return {"T1": T1, "T2": T2, **{f"T3_seed{s}": d for s, d in T3.items()}}


def save_pairs(pairs: Dict[str, pd.DataFrame]) -> None:
    p = P()
    p["out_text_pairs"].mkdir(parents=True, exist_ok=True)
    for name, d in pairs.items():
        save_csv(p["out_text_pairs"] / f"{name}.csv", d)


def audit_pairs(pairs: Dict[str, pd.DataFrame], tman: pd.DataFrame,
                text_t: Dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for name, d in pairs.items():
        for _, r in d.iterrows():
            a = np.asarray(text_t[r["target_id"]], float)
            b = np.asarray(text_t[r["distractor_id"]], float)
            dvec = a - b
            rows.append({
                "pair_set": name, "pair_id": r["pair_id"], "group": r["group"],
                "target_id": r["target_id"], "distractor_id": r["distractor_id"],
                "target_morph": r["target_morph"], "distractor_morph": r["distractor_morph"],
                "cos_target_distractor": round(float(a @ b), 4),
                "delta_norm": round(float(np.linalg.norm(dvec)), 4),
                "delta_unit_cos_target": round(float(dvec @ a / max(np.linalg.norm(dvec), 1e-9)), 4),
                "high_similarity_flag": int(float(a @ b) > 0.90),
                "target_polarity": "positive", "distractor_polarity": "negative",
            })
    return pd.DataFrame(rows)
