from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def model_identity(path):
    files = sorted(p for p in Path(path).rglob("*") if p.is_file()
                   and (p.suffix in {".json", ".safetensors", ".model", ".txt", ".jinja"}))
    if not files:
        raise ValueError(f"No model files: {path}")
    return digest({str(p.relative_to(path)): file_hash(p) for p in files})


def split_images(folds, inner, fold):
    if folds.image_id.duplicated().any():
        raise ValueError("Duplicate image IDs in split manifest")
    if (folds.groupby("date_group").outer_fold.nunique() > 1).any():
        raise ValueError("Date/event crosses outer folds")
    train_events, val_events = inner[fold]
    test = folds[folds.outer_fold == fold]
    outside = folds[folds.outer_fold != fold]
    val = outside[outside.date_group.astype(str).isin(val_events)]
    train = outside[outside.date_group.astype(str).isin(train_events)]
    sets = [set(x.date_group.astype(str)) for x in (train, val, test)]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError("Event leakage across train/validation/test")
    if not all(sets):
        raise ValueError("Empty split")
    if set().union(*sets) != set(folds.date_group.astype(str)):
        raise ValueError("Unassigned events in split manifest")
    return {k: sorted(x.image_id.astype(str)) for k, x in
            zip(("train", "val", "test"), (train, val, test))}


def build_graph(boxes, scores, strategy="P4", budget=18, seed=0):
    from evaluation.metrics import iou
    n = len(scores)
    if not n - 1 <= budget <= n * (n - 1) // 2:
        raise ValueError("Budget cannot form a connected simple graph")
    rng = np.random.default_rng(seed)
    # A shuffled path controls skeleton degree, independent of D8 rank.
    order = rng.permutation(n)
    edges = [tuple(sorted((int(a), int(b)))) for a, b in zip(order[:-1], order[1:])]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    sizes = np.maximum(boxes[:, 2:] - boxes[:, :2], 1).max(axis=1)
    pools = {
        "P0": [pairs[i] for i in rng.permutation(len(pairs))],
        "P1": sorted(pairs, key=lambda e: abs(scores[e[0]] - scores[e[1]])),
        "P2": sorted(pairs, key=lambda e: -np.linalg.norm(centres[e[0]] - centres[e[1]])),
        "P3": sorted(pairs, key=lambda e: (-int(.15 <= iou(boxes[e[0]], boxes[e[1]]) <= .9),
                                             -abs(np.log(sizes[e[0]] / sizes[e[1]])))),
    }
    selected = [pools[k] for k in ("P1", "P2", "P3")] if strategy == "P4" else [pools[strategy]]
    # Round robin gives all criteria access to the remaining edge budget.
    for candidates in zip(*selected):
        for edge in candidates:
            if len(edges) == budget:
                return edges
            if edge not in edges:
                edges.append(edge)
    return edges


def preference(row):
    """Return a physical winner only for valid, complete generations."""
    if not row.get("parse_success") or row.get("truncated"):
        return None
    w = row.get("parsed", {}).get("winner")
    if w not in {"A", "B", "tie", "uncertain"}:
        return None
    if row["order"] == "BA" and w in {"A", "B"}:
        w = "B" if w == "A" else "A"
    return w


def aggregate(ab, ba):
    a, b = preference(ab), preference(ba)
    if a is None or b is None or a != b or a == "uncertain":
        return .5, 0.
    return {"A": (1., 1.), "B": (0., 1.), "tie": (.5, .3)}[a]


def parse_generation(result):
    """v2 requires the actual schema, rather than legacy normalization/defaults."""
    fields = {"winner", "evidence_type", "evidence", "visibility"}
    try:
        obj = json.loads(result["text"])
    except (json.JSONDecodeError, KeyError):
        return {}, False, "invalid_json"
    if not isinstance(obj, dict) or set(obj) != fields:
        return {}, False, "schema_fields"
    if not all(isinstance(obj[k], str) for k in fields):
        return {}, False, "schema_types"
    if obj["winner"] not in {"A", "B", "tie", "uncertain"}:
        return {}, False, "invalid_winner"
    if result.get("truncated", True):
        return obj, False, "generation_truncated"
    return obj, True, ""


def rank_scores(n, edges, outcomes, weights, anchor, mu=0.):
    """Convex BT; pure BT is optimized in an explicit zero-mean subspace."""
    if mu < 0:
        raise ValueError("mu must be nonnegative")
    edges = np.asarray(edges, int).reshape(-1, 2)
    y, w = np.asarray(outcomes), np.asarray(weights)
    if len(y) != len(edges) or len(w) != len(y) or np.any(w < 0):
        raise ValueError("Invalid edges/outcomes/weights")
    anchor = np.asarray(anchor, float)
    ridge = 1e-4  # declared finite-solution regularizer for separable pure BT
    def objective(s):
        d = s[edges[:, 0]] - s[edges[:, 1]]
        loss = np.sum(w * (np.logaddexp(0, d) - y * d))
        loss += mu / 2 * np.sum((s - anchor) ** 2) + ridge / 2 * np.sum(s ** 2)
        residual = w * (1 / (1 + np.exp(-np.clip(d, -50, 50))) - y)
        grad = mu * (s - anchor) + ridge * s
        np.add.at(grad, edges[:, 0], residual)
        np.add.at(grad, edges[:, 1], -residual)
        return loss, grad
    def reduced(x):
        s = np.r_[x, -x.sum()]
        loss, grad = objective(s)
        return loss, grad[:-1] - grad[-1]
    fit = minimize(reduced, np.zeros(n - 1), jac=True, method="L-BFGS-B",
                   options={"maxiter": 2000, "gtol": 1e-7})
    if not fit.success:
        raise RuntimeError(f"BT did not converge: {fit.message}")
    return np.r_[fit.x, -fit.x.sum()]


def normalized_wins(n, edges, outcomes, weights):
    wins, degree = np.zeros(n), np.zeros(n)
    for (i, j), y, w in zip(edges, outcomes, weights):
        wins[i] += w * y
        wins[j] += w * (1 - y)
        degree[[i, j]] += w
    return np.divide(wins, degree, out=np.full(n, .5), where=degree > 0)


class Cache:
    def __init__(self, path):
        self.path = Path(path)
        self.rows = {}
        if self.path.exists():
            lines = self.path.read_text(encoding="utf-8").splitlines()
            for i, line in enumerate(lines):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    # Do not append behind an interrupted partial tail.
                    if i != len(lines) - 1:
                        raise
                    self.path.with_suffix(".damaged").write_text(line, encoding="utf-8")
                    self.path.write_text("\n".join(lines[:i]) + "\n", encoding="utf-8")
                    break
                self.rows[row["key"]] = row

    def get(self, job):
        row = self.rows.get(digest(job))
        return row if row and preference(row) is not None else None

    def add(self, job, result):
        row = {**job, **result, "key": digest(job)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            __import__("os").fsync(f.fileno())
        self.rows[row["key"]] = row
