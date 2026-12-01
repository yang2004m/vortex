"""Whole-image fixed classical skeleton extraction; no box input or learned model."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import apply_hysteresis_threshold, sato
from skimage.morphology import remove_small_objects, skeletonize

METHODS = ('E0_local_contrast', 'E1_sato_ridge')
VIEWS = ('nominal', 'gamma07', 'gamma13', 'noise001')


def dump(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def field(shape):
    h, w = shape
    y, x = np.mgrid[:h, :w]
    return (x - (w - 1) / 2) ** 2 + (y - (h - 1) / 2) ** 2 <= (.47 * min(h, w)) ** 2


def transform(gray, view, image_sha):
    if view == 'nominal':
        return gray.copy()
    if view == 'gamma07':
        return gray ** .7
    if view == 'gamma13':
        return gray ** 1.3
    if view == 'noise001':
        seed = int(image_sha[:8], 16) ^ 2026
        return np.clip(gray + np.random.default_rng(seed).normal(0., .01, gray.shape), 0., 1.)
    raise ValueError(view)


def normalize(gray):
    mask = field(gray.shape)
    low, high = np.quantile(gray[mask], [.01, .99])
    scaled = np.clip((gray - low) / max(float(high - low), 1e-6), 0., 1.)
    weight = ndi.gaussian_filter(mask.astype(float), 12., mode='reflect')
    background = ndi.gaussian_filter(scaled * mask, 12., mode='reflect') / np.maximum(weight, 1e-8)
    # Extend the image-only local background outside the fixed field to limit an artificial ring edge.
    filled = np.where(mask, scaled, background)
    smooth = ndi.gaussian_filter(filled, .8, mode='reflect')
    return smooth, mask, dict(intensity_p01=float(low), intensity_p99=float(high),
                              intensity_std=float(gray[mask].std()),
                              normalized_clipped_fraction=float(np.mean((scaled[mask] == 0) | (scaled[mask] == 1))))


def extract(gray, method):
    im, mask, stats = normalize(gray)
    if method == 'E0_local_contrast':
        weight = ndi.gaussian_filter(mask.astype(float), 12., mode='reflect')
        mean = ndi.gaussian_filter(im * mask, 12., mode='reflect') / np.maximum(weight, 1e-8)
        var = ndi.gaussian_filter((im - mean) ** 2 * mask, 12., mode='reflect') / np.maximum(weight, 1e-8)
        score = np.clip((im - mean) / np.sqrt(var + .03 ** 2) / 3, 0., 1.)
        low, high = .25, .5
        response_scale = 1.
    elif method == 'E1_sato_ridge':
        response = sato(im, sigmas=(1., 2., 3.), black_ridges=False, mode='reflect')
        response_scale = max(float(np.quantile(response[mask], .995)), 1e-8)
        score = np.clip(response / response_scale, 0., 1.)
        low, high = .15, .35
    else:
        raise ValueError(method)
    score[~mask] = 0.
    foreground = apply_hysteresis_threshold(score, low, high) & mask
    foreground = remove_small_objects(foreground, min_size=24, connectivity=2)
    bone = skeletonize(foreground, method='zhang') & mask
    stats.update(response_scale=response_scale, field_pixels=int(mask.sum()),
                 foreground_pixels=int(foreground.sum()), skeleton_pixels=int(bone.sum()))
    if not np.isfinite(score).all():
        raise AssertionError('Nonfinite response')
    return bone, foreground, score, stats


def graph(bone):
    """8-connectivity without diagonal shortcut triangles; each edge traced once."""
    h, w = bone.shape
    ys, xs = np.nonzero(bone)
    vertices = [int(y * w + x) for y, x in zip(ys, xs)]
    present = set(vertices)
    adjacency = {v: [] for v in vertices}
    edges = set()
    for v in vertices:
        y, x = divmod(v, w)
        for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
            ny, nx = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx < w):
                continue
            u = ny * w + nx
            if u not in present:
                continue
            if dx and dy and (y * w + nx in present or ny * w + x in present):
                continue
            edge = (min(u, v), max(u, v))
            edges.add(edge)
            adjacency[v].append(u)
            adjacency[u].append(v)
    for neighbours in adjacency.values():
        neighbours.sort()
    visited, trails = set(), []
    def walk(start, following):
        path, a, b = [start], start, following
        while True:
            edge = (min(a, b), max(a, b))
            if edge in visited:
                raise AssertionError('Graph edge visited twice')
            visited.add(edge)
            path.append(b)
            if b == start or len(adjacency[b]) != 2:
                break
            c = adjacency[b][0] if adjacency[b][1] == a else adjacency[b][1]
            a, b = b, c
        return path
    for v in vertices:
        if len(adjacency[v]) == 0:
            trails.append([v])
        elif len(adjacency[v]) != 2:
            for u in adjacency[v]:
                if (min(u, v), max(u, v)) not in visited:
                    trails.append(walk(v, u))
    for v in vertices:
        for u in adjacency[v]:
            if (min(u, v), max(u, v)) not in visited:
                trails.append(walk(v, u))
    if visited != edges:
        raise AssertionError('Graph edge coverage failed')
    degree = np.zeros(bone.shape, dtype=np.uint8)
    for v in vertices:
        degree[divmod(v, w)] = len(adjacency[v])
    paths = [np.array([[v % w, v // w] for v in trail], dtype=np.int16) for trail in trails]
    lengths = [float(np.linalg.norm(np.diff(p.astype(float), axis=0), axis=1).sum()) for p in paths]
    branch_clusters = int(ndi.label(degree >= 3, np.ones((3, 3)))[1])
    stats = dict(vertices=len(vertices), edges=len(edges), components=int(ndi.label(bone, np.ones((3, 3)))[1]),
                 endpoints=int(np.sum(degree == 1)), branch_pixels=int(np.sum(degree >= 3)),
                 branch_clusters=branch_clusters, isolated_pixels=int(np.sum(bone & (degree == 0))),
                 paths=len(paths), closed_paths=sum(len(p) > 2 and np.array_equal(p[0], p[-1]) for p in paths),
                 paths_length_ge8=sum(v >= 8 for v in lengths),
                 eligible_length_fraction=sum(v for v in lengths if v >= 8) / max(sum(lengths), 1e-8),
                 total_graph_length=float(sum(lengths)), longest_path=float(max(lengths, default=0.)),
                 edge_coverage=1., paths_length_lt8=sum(v < 8 for v in lengths))
    return paths, degree, stats


def agreement(reference, changed, tolerance=3.):
    """Tolerant repeatability only; neither observation is semantic ground truth."""
    na, nb = int(reference.sum()), int(changed.sum())
    if na == 0 and nb == 0:
        return dict(precision=None, recall=None, f1=None, reason='both_empty', a_pixels=na, b_pixels=nb)
    da = ndi.distance_transform_edt(~reference) if na else np.full(reference.shape, np.inf)
    db = ndi.distance_transform_edt(~changed) if nb else np.full(changed.shape, np.inf)
    p = float(np.mean(da[changed] <= tolerance)) if nb else None
    r = float(np.mean(db[reference] <= tolerance)) if na else None
    f = 2 * (p or 0.) * (r or 0.) / ((p or 0.) + (r or 0.)) if (p or 0.) + (r or 0.) else 0.
    return dict(precision=p, recall=r, f1=f, reason='ok' if na and nb else 'one_empty', a_pixels=na, b_pixels=nb)


def flatten_paths(paths):
    offsets = np.r_[0, np.cumsum([len(p) for p in paths])].astype(np.int32)
    points = np.concatenate(paths) if paths else np.empty((0, 2), dtype=np.int16)
    return points, offsets


def unflatten_paths(points, offsets):
    return [points[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
