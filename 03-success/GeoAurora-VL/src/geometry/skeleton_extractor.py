"""Auroral arc structure extraction: line enhancement -> mask -> skeleton -> paths.

Two independent routes are implemented because the task requires it:

    route "frangi"  : Hessian-based multi-scale vesselness (Frangi) + percentile threshold
    route "tophat"  : morphological multi-scale top-hat + Otsu/percentile threshold

A third route ("sato") is available as an alternative Hessian response.  If the
two routes agree on the skeleton geometry the measurement is considered stable;
the agreement enters the reliability score.

The AuroSS / deep auroral-skeleton model mentioned in the task book could not be
obtained in this environment (no repository access, no weights, licence
unclear), therefore the *traditional* pipeline is the complete, runnable
baseline and no learned skeleton model is used anywhere in this project.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from skimage.filters import frangi, sato, threshold_otsu
from skimage.morphology import binary_closing, disk, remove_small_objects, skeletonize


@dataclass
class SkeletonResult:
    response: np.ndarray
    mask: np.ndarray
    skeleton: np.ndarray
    paths: List[np.ndarray] = field(default_factory=list)   # each (n,2) ordered (y,x)
    endpoints: List[Tuple[int, int]] = field(default_factory=list)
    branch_points: List[Tuple[int, int]] = field(default_factory=list)
    n_components: int = 0
    total_length: float = 0.0
    main_length: float = 0.0
    snr: float = 0.0
    continuity: float = 0.0
    coverage: float = 0.0
    route_agreement: float = float("nan")


def line_response(img: np.ndarray, method: str = "frangi", sigmas: Sequence[float] = (1, 2, 3),
                  mask: Optional[np.ndarray] = None) -> np.ndarray:
    if method == "frangi":
        r = frangi(img, sigmas=tuple(sigmas), black_ridges=False, mode="reflect")
    elif method == "sato":
        r = sato(img, sigmas=tuple(sigmas), black_ridges=False, mode="reflect")
    elif method == "tophat":
        import cv2

        r = np.zeros_like(img, dtype=np.float32)
        for s in sigmas:
            k = int(max(3, round(4 * s))) | 1
            se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            th = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, se)
            r = np.maximum(r, th)
    else:
        raise ValueError(method)
    r = np.asarray(r, dtype=np.float32)
    if mask is not None:
        r = r * (mask > 0.5)
    return r


def segment_response(response: np.ndarray, mask: Optional[np.ndarray], cfg: Dict) -> np.ndarray:
    valid = response[(mask > 0.5)] if (mask is not None and (mask > 0.5).any()) else response.ravel()
    if valid.size == 0:
        return np.zeros_like(response, dtype=bool)
    mode = str(cfg.get("threshold_mode", "percentile"))
    if mode == "percentile":
        thr = float(np.percentile(valid, float(cfg.get("threshold_percentile", 92))))
    elif mode == "otsu":
        thr = float(threshold_otsu(valid)) if valid.max() > valid.min() else float(valid.max())
    elif mode == "fixed":
        thr = float(cfg.get("threshold_fixed", 0.05))
    else:
        raise ValueError(mode)
    m = response > max(thr, 1e-9)
    if mask is not None:
        m &= mask > 0.5
    m = binary_closing(m, disk(2))
    m = remove_small_objects(m, min_size=int(cfg.get("min_component_area", 25)), connectivity=2)
    return m


def _adjacency(skel: np.ndarray):
    ys, xs = np.nonzero(skel)
    idx = {(int(y), int(x)): i for i, (y, x) in enumerate(zip(ys, xs))}
    adj: Dict[int, set] = {i: set() for i in range(len(ys))}
    for (y, x), i in idx.items():
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                j = idx.get((y + dy, x + dx))
                if j is not None:
                    adj[i].add(j)
    coords = np.stack([ys, xs], axis=1).astype(np.int32)
    return adj, coords


def _trace_paths(adj: Dict[int, set], coords: np.ndarray) -> Tuple[List[np.ndarray], List[Tuple[int, int]], List[Tuple[int, int]]]:
    deg = {k: len(v) for k, v in adj.items()}
    endpoints = [k for k, d in deg.items() if d == 1]
    junctions = [k for k, d in deg.items() if d >= 3]
    visited: set = set()
    paths: List[np.ndarray] = []
    starts = endpoints + junctions
    for s in starts:
        for nb in list(adj[s]):
            if (s, nb) in visited:
                continue
            path = [s]
            prev, cur = s, nb
            visited.add((prev, cur)); visited.add((cur, prev))
            path.append(cur)
            while cur not in endpoints and cur not in junctions:
                nxts = [n for n in adj[cur] if n != prev]
                if not nxts:
                    break
                nxt = nxts[0]
                visited.add((cur, nxt)); visited.add((nxt, cur))
                prev, cur = cur, nxt
                path.append(cur)
            if len(path) >= 2:
                paths.append(coords[path])
    # isolated loops (all degree 2) are not reached from endpoints/junctions
    unvisited = [k for k in adj if all((k, n) not in visited for n in adj[k]) and deg[k] == 2]
    for s in unvisited:
        if all((s, n) in visited for n in adj[s]):
            continue
        path = [s]
        prev = s
        cur = list(adj[s])[0]
        visited.add((prev, cur)); visited.add((cur, prev))
        path.append(cur)
        while cur != s:
            nxts = [n for n in adj[cur] if n != prev]
            if not nxts:
                break
            nxt = nxts[0]
            if (cur, nxt) in visited and nxt == s:
                break
            visited.add((cur, nxt)); visited.add((nxt, cur))
            prev, cur = cur, nxt
            path.append(cur)
        if len(path) >= 6:
            paths.append(coords[path])
    return paths, [tuple(coords[i]) for i in endpoints], [tuple(coords[i]) for i in junctions]


def prune_spurs(paths: List[np.ndarray], min_len: int) -> List[np.ndarray]:
    return [p for p in paths if len(p) >= max(2, min_len)]


def extract_skeleton(img: np.ndarray, mask: Optional[np.ndarray], cfg: Dict,
                     method: Optional[str] = None) -> SkeletonResult:
    method = method or str(cfg.get("method", "frangi"))
    sigmas = cfg.get("sigmas", [1.0, 2.0, 3.0])
    resp = line_response(img, method, sigmas, mask)
    struct = segment_response(resp, mask, cfg)
    skel = skeletonize(struct) if struct.any() else np.zeros_like(struct, dtype=bool)
    adj, coords = _adjacency(skel) if skel.any() else ({}, np.zeros((0, 2)))
    paths, eps, brs = _trace_paths(adj, coords) if skel.any() else ([], [], [])
    paths = prune_spurs(paths, int(cfg.get("prune_length", 6)))

    total = float(sum(len(p) for p in paths))
    main = float(max((len(p) for p in paths), default=0))
    valid = mask > 0.5 if mask is not None else np.ones_like(img, dtype=bool)
    cov = float(struct.sum() / max(valid.sum(), 1))
    if struct.any() and valid.any():
        snr = float(resp[struct].mean() / max(resp[valid & ~struct].mean(), 1e-6))
    else:
        snr = 0.0
    continuity = float(main / total) if total > 0 else 0.0
    return SkeletonResult(
        response=resp, mask=struct, skeleton=skel, paths=paths,
        endpoints=eps, branch_points=brs,
        n_components=int(ndimage.label(struct)[1]) if struct.any() else 0,
        total_length=total, main_length=main, snr=snr, continuity=continuity, coverage=cov,
    )


def route_agreement(a: SkeletonResult, b: SkeletonResult, tol: int = 2) -> float:
    """Fraction of skeleton A pixels that lie within `tol` px of skeleton B."""
    if not a.skeleton.any() or not b.skeleton.any():
        return float("nan")
    d = ndimage.distance_transform_edt(~b.skeleton)
    return float((d[a.skeleton] <= tol).mean())

