"""Morphology-Aware Pair Construction (MAPC).

Four pairing mechanisms, all restricted to the **positive-class text pool**
(fixed from the text-bank metadata, independent of any image):

    P0  all-class          every positive region <-> every positive text
    P1  selective          region <-> texts with compatibility == Match
    P2  count-matched random  same number of texts per region, drawn from the
                              same positive pool, region's own Match/Partial
                              texts excluded, marginal text frequency steered
                              towards the P1 marginal (3 seeds)
    P3  soft selective     Match w=1.0, Partial w=0.25 (starting weights)

Rules that the implementation enforces
    * Partial / Mismatch / Unknown are kept distinct and are never merged;
    * Unknown / Mismatch never enter fine-grained positive supervision;
    * a region with no Match keeps region-level supervision and gets NO
      fine-grained alignment pair (no forced fallback to another text);
    * pairs are only written into a fold if the region's image belongs to that
      fold's *training* set;
    * negative-class texts are never positives.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from cdg_utils.common import load_config


# ---------------------------------------------------------------------------
def positive_regions(man: pd.DataFrame) -> pd.DataFrame:
    return man[man["label"] == 1].copy()


def _status_map(comp: pd.DataFrame) -> Dict[Tuple[str, str], str]:
    return dict(zip(zip(comp["region_id"], comp["text_id"]), comp["status"]))


def status_sets(comp: pd.DataFrame) -> Dict[str, Dict[str, List[str]]]:
    """region_id -> {'M': [...], 'P': [...], 'X': [...], 'U': [...]}"""
    out: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: {"M": [], "P": [], "X": [], "U": []})
    for rid, tid, st in zip(comp["region_id"], comp["text_id"], comp["status"]):
        out[str(rid)][str(st)].append(str(tid))
    return out


# ---------------------------------------------------------------------------
def build_p0(man: pd.DataFrame, pos_texts: Sequence[str]) -> pd.DataFrame:
    rows = []
    for _, r in positive_regions(man).iterrows():
        for t in pos_texts:
            rows.append({"region_id": r["region_id"], "text_id": t,
                         "fold": int(r["outer_fold"]), "weight": 1.0,
                         "status": "all_class"})
    return pd.DataFrame(rows)


def build_p1(man: pd.DataFrame, comp: pd.DataFrame, pos_texts: Sequence[str]) -> pd.DataFrame:
    pos = set(pos_texts)
    rows = []
    labels = dict(zip(man["region_id"], man["label"]))
    fold = dict(zip(man["region_id"], man["outer_fold"]))
    for rid, tid, st in zip(comp["region_id"], comp["text_id"], comp["status"]):
        if st != "M" or str(tid) not in pos:
            continue
        # only true positive regions enter fine-grained positive supervision
        if int(labels[str(rid)]) != 1:
            continue
        rows.append({"region_id": str(rid), "text_id": str(tid), "fold": int(fold[str(rid)]),
                     "weight": 1.0, "status": "match"})
    return pd.DataFrame(rows)


def build_p3(man: pd.DataFrame, comp: pd.DataFrame, pos_texts: Sequence[str],
             w_match: float = 1.0, w_partial: float = 0.25) -> pd.DataFrame:
    pos = set(pos_texts)
    labels = dict(zip(man["region_id"], man["label"]))
    fold = dict(zip(man["region_id"], man["outer_fold"]))
    rows = []
    for rid, tid, st in zip(comp["region_id"], comp["text_id"], comp["status"]):
        if str(tid) not in pos or int(labels[str(rid)]) != 1:
            continue
        if st == "M":
            w = w_match
        elif st == "P":
            w = w_partial
        else:
            continue
        rows.append({"region_id": str(rid), "text_id": str(tid), "fold": int(fold[str(rid)]),
                     "weight": float(w), "status": "match" if st == "M" else "partial"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
class _Dinic:
    """Small deterministic max-flow (unit edges) used for the count-matched control."""

    def __init__(self, n: int):
        self.n = n
        self.g = [[] for _ in range(n)]

    def add(self, u: int, v: int, cap: int) -> int:
        self.g[u].append([v, cap, len(self.g[v])])
        self.g[v].append([u, 0, len(self.g[u]) - 1])
        return len(self.g[u]) - 1

    def bfs(self, s: int, t: int) -> bool:
        self.level = [-1] * self.n
        self.level[s] = 0
        q = [s]
        for u in q:
            for v, cap, _ in self.g[u]:
                if cap > 0 and self.level[v] < 0:
                    self.level[v] = self.level[u] + 1
                    q.append(v)
        return self.level[t] >= 0

    def dfs(self, u: int, t: int, f: int) -> int:
        if u == t:
            return f
        while self.it[u] < len(self.g[u]):
            e = self.g[u][self.it[u]]
            v, cap, rev = e
            if cap > 0 and self.level[v] == self.level[u] + 1:
                d = self.dfs(v, t, min(f, cap))
                if d > 0:
                    e[1] -= d
                    self.g[v][rev][1] += d
                    return d
            self.it[u] += 1
        return 0

    def max_flow(self, s: int, t: int) -> int:
        flow = 0
        while self.bfs(s, t):
            self.it = [0] * self.n
            while True:
                f = self.dfs(s, t, 10 ** 9)
                if f == 0:
                    break
                flow += f
        return flow


def build_p2(man: pd.DataFrame, comp: pd.DataFrame, pos_texts: Sequence[str],
             seed: int, repair_passes: int = 40):
    """Count-matched random pairing = constrained text-label shuffle of P1.

    The P1 pair list is re-dealt with a max-flow assignment that keeps, exactly
    and simultaneously:

        * the number of texts per region,
        * the total number of positive pairs,
        * the marginal text usage frequency,
        * the marginal region usage frequency,

    while no region receives the same text twice.  A local-swap repair pass then
    minimises *coincidental true pairs* (a random text that happens to be one of
    the region's Match texts) without touching any marginal.  A residual rate is
    structurally unavoidable, because the Codex audit assigns a few generic
    texts to almost every region; the rate is measured and reported instead of
    hidden, which makes this control *conservative* (A4 looks stronger than a
    hypothetical coincidence-free random baseline).

    Returns (pairs, info).
    """
    p1 = build_p1(man, comp, pos_texts).reset_index(drop=True)
    sets = status_sets(comp)
    rng = np.random.default_rng(20261113 + int(seed))
    reg_keys = sorted(p1["region_id"].unique().tolist())
    ridx = {r: i for i, r in enumerate(reg_keys)}
    text_keys = sorted(p1["text_id"].unique().tolist())
    tidx = {t: i for i, t in enumerate(text_keys)}
    k_r = p1.groupby("region_id").size().to_dict()
    c_t = p1["text_id"].value_counts().to_dict()

    R, T = len(reg_keys), len(text_keys)
    S, SINK = 0, 1 + T + R
    din = _Dinic(2 + T + R)
    for t in text_keys:
        din.add(S, 1 + tidx[t], int(c_t[t]))
    for r in reg_keys:
        din.add(1 + T + ridx[r], SINK, int(k_r[r]))
    edge_ref = {}
    for t in text_keys:
        for r in reg_keys:
            e = din.add(1 + tidx[t], 1 + T + ridx[r], 1)
            edge_ref[(t, r)] = e
    total = int(sum(c_t.values()))
    flow = din.max_flow(S, SINK)
    if flow != total:
        raise RuntimeError(f"P2 max-flow infeasible: {flow}/{total}")

    assign: Dict[str, List[str]] = {r: [] for r in reg_keys}
    for t in text_keys:
        for r in reg_keys:
            e = din.g[1 + tidx[t]][edge_ref[(t, r)]]
            if e[1] == 0:  # capacity consumed -> assigned
                assign[r].append(t)

    # ---- local swap repair of coincidental true pairs ----
    def is_true(r: str, t: str) -> bool:
        return t in sets[r]["M"]

    def count_true() -> int:
        return sum(1 for r in reg_keys for t in assign[r] if is_true(r, t))

    initial_true = count_true()
    for _ in range(repair_passes):
        improved = 0
        for r in reg_keys:
            for i, t in enumerate(list(assign[r])):
                if not is_true(r, t):
                    continue
                other = rng.permutation(len(reg_keys))
                for j in other:
                    r2 = reg_keys[int(j)]
                    if r2 == r:
                        continue
                    for k, t2 in enumerate(assign[r2]):
                        if is_true(r, t2) or is_true(r2, t):
                            continue
                        assign[r][i], assign[r2][k] = t2, t
                        improved += 1
                        break
                    else:
                        continue
                    break
        if improved == 0:
            break
    final_true = count_true()

    rows = []
    for r in reg_keys:
        fold = int(p1.loc[p1["region_id"] == r, "fold"].iloc[0])
        for t in assign[r]:
            rows.append({"region_id": r, "text_id": t, "fold": fold,
                         "weight": 1.0, "status": "random_matched", "seed": int(seed)})
    out = pd.DataFrame(rows)
    p1_counts = p1.groupby("region_id").size()
    out_counts = out.groupby("region_id").size().reindex(p1_counts.index).fillna(0)
    info = {
        "n_pairs_requested": int(total),
        "n_pairs_written": int(len(out)),
        "per_region_count_preserved": bool((out_counts == p1_counts).all()),
        "text_frequency_preserved": bool(
            out["text_id"].value_counts().reindex(p1["text_id"].value_counts().index).fillna(0)
            .eq(p1["text_id"].value_counts()).all()),
        "region_frequency_preserved": bool(out["region_id"].nunique() == p1["region_id"].nunique()),
        "coincidental_true_pairs_before_repair": int(initial_true),
        "coincidental_true_pairs_after_repair": int(final_true),
        "coincidental_true_pair_rate": round(float(final_true / max(len(out), 1)), 4),
        "n_regions_matched": int(out["region_id"].nunique()),
        "n_regions_requested": int(p1["region_id"].nunique()),
    }
    return out, info


# ---------------------------------------------------------------------------
def frequency_report(p1: pd.DataFrame, p2: pd.DataFrame, pool: Sequence[str]) -> Dict:
    a = Counter(p1["text_id"])
    b = Counter(p2["text_id"])
    va = np.array([a[t] for t in pool], float)
    vb = np.array([b[t] for t in pool], float)
    diff = vb - va
    l1 = float(np.abs(diff).sum())
    total = max(va.sum(), 1.0)
    # Jensen-Shannon distance between text-usage distributions
    pa = (va + 1e-9) / (va.sum() + 1e-9 * len(pool))
    pb = (vb + 1e-9) / (vb.sum() + 1e-9 * len(pool))
    m = 0.5 * (pa + pb)
    js = float(0.5 * np.sum(pa * np.log(pa / m)) + 0.5 * np.sum(pb * np.log(pb / m)))
    return {"total_pairs_p1": int(va.sum()), "total_pairs_p2": int(vb.sum()),
            "max_abs_text_count_diff": float(np.abs(diff).max()),
            "mean_abs_text_count_diff": float(np.abs(diff).mean()),
            "l1_total_diff": l1, "l1_over_total": float(l1 / total),
            "js_divergence": js,
            "n_texts_used_p1": int((va > 0).sum()), "n_texts_used_p2": int((vb > 0).sum())}


def pair_summary(pairs: pd.DataFrame, pos_texts: Sequence[str]) -> Dict:
    per_region = pairs.groupby("region_id").size()
    return {
        "n_pairs": int(len(pairs)),
        "n_regions_with_pair": int(per_region.size),
        "n_texts_used": int(pairs["text_id"].nunique()),
        "pairs_per_region_mean": round(float(per_region.mean()), 3) if len(per_region) else 0.0,
        "pairs_per_region_max": int(per_region.max()) if len(per_region) else 0,
        "n_unknown_pairs": int((pairs["status"] == "unknown").sum()) if "status" in pairs else 0,
        "n_mismatch_pairs": int((pairs["status"] == "mismatch").sum()) if "status" in pairs else 0,
        "pool_size": len(pos_texts),
    }


def build_p2u(man: pd.DataFrame, comp: pd.DataFrame, pos_texts: Sequence[str],
              seed: int):
    """Stronger random control: count-matched **uniform** draw excluding true pairs.

    The marginal-preserving shuffle (``build_p2``) is the protocol-compliant
    control, but the Codex audit is so concentrated that almost every re-deal
    coincides with a true Match (>98%).  This variant therefore keeps the
    per-region count but draws uniformly from the positive pool while excluding
    the region's own Match/Partial texts, so the pairs are genuinely *wrong*.
    Its text-usage frequency no longer matches P1; the deviation is measured.
    Returns (pairs, info).
    """
    p1 = build_p1(man, comp, pos_texts).reset_index(drop=True)
    sets = status_sets(comp)
    rng = np.random.default_rng(20261113 + int(seed))
    k_of = p1.groupby("region_id").size().to_dict()
    fold = dict(zip(man["region_id"], man["outer_fold"]))
    pool = list(pos_texts)
    rows, capped = [], []
    for rid in sorted(k_of, key=lambda r: (-k_of[r], r)):
        k = int(k_of[rid])
        cand = [t for t in pool if t not in sets[rid]["M"] and t not in sets[rid]["P"]]
        if len(cand) < k:
            cand = [t for t in pool if t not in sets[rid]["M"]]
        if len(cand) < k:
            capped.append({"region_id": rid, "k": k, "n_allowed": len(cand)})
            k = len(cand)
        pick = rng.choice(np.array(cand), size=k, replace=False).tolist()
        for t in pick:
            rows.append({"region_id": rid, "text_id": str(t), "fold": int(fold[rid]),
                         "weight": 1.0, "status": "random_uniform", "seed": int(seed)})
    out = pd.DataFrame(rows)
    info = {"n_regions_matched": int(out["region_id"].nunique()),
            "n_regions_requested": int(p1["region_id"].nunique()),
            "n_regions_capped": len(capped), "capped_regions": capped,
            "n_pairs": int(len(out))}
    return out, info


def fold_filter(pairs: pd.DataFrame, fold: int) -> pd.DataFrame:
    """Training pairs for outer fold ``fold`` = every pair whose region is not in fold."""
    return pairs[pairs["fold"] != int(fold)].copy()


