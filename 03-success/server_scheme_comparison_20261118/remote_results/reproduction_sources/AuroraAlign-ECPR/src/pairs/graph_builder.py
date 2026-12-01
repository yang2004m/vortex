"""Sparse candidate comparison graphs with equal edge budgets."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from evaluation.metrics import iou


def _connected(n: int, edges: Sequence[Tuple[int, int]]) -> bool:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return len({find(i) for i in range(n)}) == 1


def _iou_matrix(boxes: np.ndarray) -> np.ndarray:
    b = np.asarray(boxes, float)
    M = np.zeros((len(b), len(b)))
    for i in range(len(b)):
        for j in range(i + 1, len(b)):
            M[i, j] = M[j, i] = iou(b[i], b[j])
    return M


def _skeleton(n: int) -> List[Tuple[int, int]]:
    return [(0, i) for i in range(1, n)]


def _add_until(edges: List[Tuple[int, int]], candidates: List[Tuple[int, int]],
               n_edges: int, n: int):
    seen = {tuple(sorted(e)) for e in edges}
    for e in candidates:
        if len(edges) >= n_edges:
            break
        e = tuple(sorted(e))
        if e[0] == e[1] or e in seen:
            continue
        edges.append(e)
        seen.add(e)
    if not _connected(n, edges):
        for e in _skeleton(n):
            e = tuple(sorted(e))
            if len(edges) >= n_edges:
                break
            if e not in seen:
                edges.append(e)
                seen.add(e)
    return edges[:n_edges]


def build_edges(boxes: np.ndarray, scores: np.ndarray, strategy: str = "P4",
                n_edges: int = 18, seed: int = 0) -> List[Tuple[int, int]]:
    n = len(boxes)
    if n < 2:
        return []
    rng = np.random.default_rng(seed)
    M = _iou_matrix(boxes)
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    size = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    dist = np.hypot(cx[:, None] - cx[None, :], cy[:, None] - cy[None, :]) / np.maximum(
        np.maximum(size[:, None], size[None, :]), 1e-6)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if strategy == "P0":
        order = pairs.copy()
        rng.shuffle(order)
        return _add_until(list(_skeleton(n)), order, n_edges, n)
    if strategy == "P1":
        order = sorted(pairs, key=lambda e: abs(scores[e[0]] - scores[e[1]]))
        return _add_until(list(_skeleton(n)), order, n_edges, n)
    if strategy == "P2":
        order = sorted(pairs, key=lambda e: (-(scores[e[0]] + scores[e[1]]),
                                             -dist[e[0], e[1]], M[e[0], e[1]]))
        return _add_until(list(_skeleton(n)), order, n_edges, n)
    if strategy == "P3":
        order = sorted(pairs, key=lambda e: (-float(0.15 <= M[e[0], e[1]] <= 0.9),
                                             -abs(np.log(size[e[0]] / size[e[1]])),
                                             -(scores[e[0]] + scores[e[1]])))
        return _add_until(list(_skeleton(n)), order, n_edges, n)
    if strategy == "P4":
        hard = sorted(pairs, key=lambda e: abs(scores[e[0]] - scores[e[1]]))[:6]
        sep = sorted(pairs, key=lambda e: (-dist[e[0], e[1]],
                                           -(scores[e[0]] + scores[e[1]])))[:6]
        ov = sorted(pairs, key=lambda e: (-float(0.15 <= M[e[0], e[1]] <= 0.9),
                                          -abs(np.log(size[e[0]] / size[e[1]]))))[:6]
        edges = list(_skeleton(n))
        for pool in (hard, sep, ov):
            edges = _add_until(edges, pool, n_edges, n)
        if len(edges) < n_edges:
            edges = _add_until(edges, pairs, n_edges, n)
        return edges[:n_edges]
    raise ValueError(strategy)


def edge_features(boxes, scores, edges, labels) -> List[Dict]:
    out = []
    for k, (i, j) in enumerate(edges):
        b = boxes
        out.append({"edge_id": k, "i": int(i), "j": int(j),
                    "iou": float(iou(b[i], b[j])),
                    "score_i": float(scores[i]), "score_j": float(scores[j]),
                    "score_diff": float(abs(scores[i] - scores[j])),
                    "label_i": labels[i], "label_j": labels[j]})
    return out
