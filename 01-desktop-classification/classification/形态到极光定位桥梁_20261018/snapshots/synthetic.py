"""Reproducible, explicitly labelled 2-D curve curriculum.

This defines a *synthetic curl concept*, not an auroral vortex ontology.  Labels
come from rendered, visible geometry.  No real auroral localisation image is
read, and no generative-image service is used.
"""
from __future__ import annotations

import hashlib
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


TARGET_FAMILIES = ("log_spiral", "arch_spiral")
ORDINARY_FAMILIES = ("straight", "arc", "s_curve", "hook", "long_arc", "wavy")
TARGET_MIN_VISIBLE_TURN = 1.50 * np.pi
TARGET_MIN_CONTIGUOUS_TURN = 1.30 * np.pi
TARGET_MIN_RADIUS_CHANGE = 0.25
_MAX_ATTEMPTS = 160


def sample_seed(index: int, split: str = "train", base_seed: int = 2026) -> int:
    """Stable across processes/Python versions; split names are separate domains."""
    if not isinstance(index, (int, np.integer)) or index < 0:
        raise ValueError("index must be a non-negative integer")
    if not isinstance(split, str) or not split:
        raise ValueError("split must be a non-empty string")
    token = f"morphology-synthetic-v1|{base_seed}|{split}|{int(index)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "little")


def double_angle(tangent: np.ndarray) -> np.ndarray:
    """Encode undirected tangent vectors in image x-right/y-down coordinates."""
    tangent = np.asarray(tangent, dtype=np.float64)
    angle = np.arctan2(tangent[..., 1], tangent[..., 0])
    return np.stack((np.cos(2 * angle), np.sin(2 * angle)), axis=-1)


def _runs(mask: np.ndarray) -> list[np.ndarray]:
    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
    stops = np.flatnonzero(mask & ~np.r_[mask[1:], False]) + 1
    return [np.arange(a, b) for a, b in zip(starts, stops) if b - a >= 2]


def _turn(points: np.ndarray) -> tuple[float, float]:
    if len(points) < 5:
        return 0.0, 0.0
    direction = np.unwrap(np.arctan2(np.diff(points[:, 1]), np.diff(points[:, 0])))
    changes = np.diff(direction)
    total = float(np.abs(changes).sum())
    consistency = float(abs(changes.sum()) / max(total, 1e-12))
    return total, consistency


def _path(rng: np.random.Generator, family: str, size: int) -> tuple[np.ndarray, dict]:
    n = 420
    u = np.linspace(0, 1, n)
    scale = size / 224.0
    radius = rng.uniform(24, 47) * scale
    phase = rng.uniform(-np.pi, np.pi)
    if family in TARGET_FAMILIES:
        extent = rng.uniform(1.75, 3.15) * np.pi
        ratio = rng.uniform(0.25, 0.55)
        theta = extent * u
        r = radius * (ratio + (1 - ratio) * u)
        if family == "log_spiral":
            r = radius * np.exp(np.log(ratio) * (1 - u))
        p = np.c_[r * np.cos(theta), r * np.sin(theta)]
        radius_change = float(1 - r.min() / r.max())
    elif family in ("arc", "long_arc", "hook"):
        extent = rng.uniform(0.35, 0.85) * np.pi
        if family == "long_arc":
            extent = rng.uniform(0.65, 0.90) * np.pi
            radius *= 1.15
        if family == "hook":
            # A bent end plus a straight continuation; below target curl turn.
            extent = rng.uniform(0.70, 0.95) * np.pi
            theta = extent * np.minimum(u / 0.7, 1)
            p = np.c_[radius * np.cos(theta), radius * np.sin(theta)]
            extension = np.maximum((u - 0.7) / 0.3, 0) * radius * rng.uniform(0.6, 1.2)
            p += extension[:, None] * np.array([-np.sin(extent), np.cos(extent)])
        else:
            theta = extent * u
            p = np.c_[radius * np.cos(theta), radius * np.sin(theta)]
        radius_change = 0.0
    elif family == "straight":
        p = np.c_[(u - 0.5) * radius * 2.6, np.zeros(n)]
        radius_change = 0.0
    else:
        frequency = 1 if family == "s_curve" else rng.uniform(1.3, 2.1)
        p = np.c_[(u - 0.5) * radius * 2.8,
                  radius * rng.uniform(0.28, 0.65) * np.sin(2 * np.pi * frequency * (u - 0.5))]
        radius_change = 0.0
    # Reflection and rotation do not change identity. Position is then sampled
    # from exactly the same fitting policy for target and ordinary curves.
    p[:, 1] *= rng.choice((-1, 1))
    rotation = np.array([[np.cos(phase), -np.sin(phase)], [np.sin(phase), np.cos(phase)]])
    p = p @ rotation.T
    original_midpoint = (p.max(axis=0) + p.min(axis=0)) / 2
    p -= original_midpoint
    half = np.ptp(p, axis=0) / 2
    margin = 8 * scale
    available = (size - 2 * margin) / np.maximum(2 * half, 1e-6)
    fit_scale = min(1.0, float(available.min()))
    if fit_scale < 1:
        p *= fit_scale
        half = np.ptp(p, axis=0) / 2
    center = rng.uniform(margin + half, size - margin - half)
    p += center
    return p, {"radius_change_fraction": radius_change,
               "construction_center": (center - original_midpoint * fit_scale).tolist(),
               "rotation_radians": float(phase), "nominal_radius": float(radius)}


def _occluders(rng: np.random.Generator, size: int) -> np.ndarray:
    mask = np.zeros((size, size), np.uint8)
    if rng.random() < 0.45:
        for _ in range(int(rng.integers(1, 3))):
            w, h = rng.integers(max(4, size // 24), max(7, size // 7), 2)
            x, y = rng.integers(0, size - np.array([w, h]) + 1)
            mask[y:y+h, x:x+w] = 1
    return mask


def _visibility(rng: np.random.Generator, points: np.ndarray, occlusion: np.ndarray,
                target: bool) -> np.ndarray:
    visible = np.ones(len(points), bool)
    # Gaps are identity-independent in probability and length. Their survival
    # is subject to the declared visible-target criterion below.
    if rng.random() < 0.50:
        for _ in range(int(rng.integers(1, 3))):
            length = int(rng.uniform(0.018, 0.055) * len(points))
            start = int(rng.integers(5, len(points) - length - 5))
            visible[start:start+length] = False
    # Entire rendered segments crossing the opaque area must be removed.
    ix = np.clip(np.rint(points[:, 0]).astype(int), 0, occlusion.shape[1] - 1)
    iy = np.clip(np.rint(points[:, 1]).astype(int), 0, occlusion.shape[0] - 1)
    visible &= ~occlusion[iy, ix].astype(bool)
    return visible


def _render_path(points: np.ndarray, visible: np.ndarray, width: float,
                 softness: float, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Signal mask, geometry mask, weighted direction and exclusion mask."""
    oversample = 2
    canvas = np.zeros((size * oversample, size * oversample), np.float32)
    centerline = np.zeros((size, size), np.float32)
    direction = np.zeros((2, size, size), np.float32)
    endpoint_exclusion = np.zeros((size, size), np.uint8)
    tangent = np.gradient(points, axis=0)
    encoded = double_angle(tangent)
    for run in _runs(visible):
        coords = np.rint(points[run] * oversample).astype(np.int32)
        cv2.polylines(canvas, [coords], False, 1.0,
                      thickness=max(1, int(round(width * oversample))), lineType=cv2.LINE_AA)
        for a, b in zip(run[:-1], run[1:]):
            pt0 = tuple(np.rint(points[a]).astype(int))
            pt1 = tuple(np.rint(points[b]).astype(int))
            cv2.line(centerline, pt0, pt1, 1.0, 3, cv2.LINE_8)
            v = (encoded[a] + encoded[b]) / 2
            cv2.line(direction[0], pt0, pt1, float(v[0]), 3, cv2.LINE_8)
            cv2.line(direction[1], pt0, pt1, float(v[1]), 3, cv2.LINE_8)
        for endpoint in (run[0], run[-1]):
            cv2.circle(endpoint_exclusion, tuple(np.rint(points[endpoint]).astype(int)),
                       max(4, int(round(width + 3))), 1, -1)
    signal = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    signal = gaussian_filter(signal, sigma=softness).astype(np.float32)
    # Probability is a visible soft curve footprint, independent of intensity.
    geometry = signal.copy()
    return signal, geometry, direction, endpoint_exclusion


def _background(rng: np.random.Generator, size: int) -> np.ndarray:
    coarse = rng.normal(0, 1, (8, 8)).astype(np.float32)
    field = cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC)
    field = (field - field.min()) / max(float(np.ptp(field)), 1e-6)
    x, y = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size))
    field = rng.uniform(0.015, 0.09) + field * rng.uniform(0.015, 0.13)
    field += rng.uniform(-0.025, 0.025) * x + rng.uniform(-0.025, 0.025) * y
    return np.clip(field, 0, 0.30).astype(np.float32)


def generate_sample(index: int, split: str = "train", size: int = 224,
                    base_seed: int = 2026, *, background: np.ndarray | None = None) -> dict[str, Any]:
    """Return numpy tensors and visible target boxes (continuous xyxy, no +1).

    Output size is ``size // 4`` (56 for the intended 224-pixel inputs).
    ``background`` may be an RGB CHW/HWC or grey array in [0,1]; caller owns
    provenance and train/evaluation separation. Default generation reads no file.
    Ambiguous or insufficiently visible target proposals are rejected, never
    silently converted into negative examples. Same-cell target centres are
    also rejected to remain compatible with a stride-4 centre detector.
    """
    if not isinstance(size, int) or size < 64 or size % 4:
        raise ValueError("size must be an integer >=64 divisible by 4")
    seed = sample_seed(index, split, base_seed)
    rng = np.random.default_rng(seed)
    out = size // 4
    target_count = int(rng.choice(4, p=[0.28, 0.40, 0.24, 0.08]))
    # Total path count is sampled independently of target count: adding a
    # target replaces an ordinary shape instead of making positives busier.
    ordinary_count = int(rng.integers(5, 9)) - target_count
    # Same sampled frame style, per-curve appearance and noise for both labels.
    tint = rng.uniform(0.78, 1.0, 3).astype(np.float32)
    if background is None:
        bg = np.repeat(_background(rng, size)[..., None], 3, axis=2) * tint
    else:
        bg = np.asarray(background, dtype=np.float32)
        if bg.ndim == 3 and bg.shape[0] == 3:
            bg = np.moveaxis(bg, 0, -1)
        if bg.ndim == 2:
            bg = np.repeat(bg[..., None], 3, axis=2)
        if bg.shape != (size, size, 3) or not np.isfinite(bg).all() or bg.min() < 0 or bg.max() > 1:
            raise ValueError("background must be finite grey/RGB [0,1] matching size")
        # Preserve headroom; background is independent of target identities.
        bg = bg.copy() * 0.40
    occlusion = _occluders(rng, size)
    signal_sum = np.zeros((size, size), np.float32)
    curve = np.zeros((size, size), np.float32)
    direction_sum = np.zeros((2, size, size), np.float32)
    direction_weight = np.zeros((size, size), np.float32)
    path_coverage = np.zeros((size, size), np.uint8)
    exclusion = np.zeros((size, size), np.uint8)
    boxes: list[list[float]] = []
    occupied_cells: set[tuple[int, int]] = set()
    instances = []
    attempts = 0
    # Cross is two ordinary lines with shared centre; intentionally no target.
    families = [(True, rng.choice(TARGET_FAMILIES)) for _ in range(target_count)]
    families += [(False, rng.choice(ORDINARY_FAMILIES)) for _ in range(ordinary_count)]
    if rng.random() < 0.30:
        families += [(False, "cross_a"), (False, "cross_b")]
    rng.shuffle(families)
    cross_pair = None
    for identity, (is_target, family) in enumerate(families):
        accepted = False
        for attempt in range(_MAX_ATTEMPTS):
            attempts += 1
            if family.startswith("cross_"):
                if cross_pair is None:
                    center = rng.uniform(size * 0.20, size * 0.80, 2)
                    length = rng.uniform(size * 0.12, size * 0.23)
                    angle = rng.uniform(0, np.pi)
                    cross_pair = (center, length, angle)
                center, length, angle = cross_pair
                angle += (0 if family == "cross_a" else rng.uniform(0.30, 0.70) * np.pi)
                u = np.linspace(-length, length, 420)
                points = center + u[:, None] * np.array([np.cos(angle), np.sin(angle)])
                info = {"radius_change_fraction": 0.0, "rotation_radians": float(angle),
                        "nominal_radius": float(length)}
            else:
                points, info = _path(rng, str(family), size)
            visible = _visibility(rng, points, occlusion, is_target)
            runs = _runs(visible)
            turns = [_turn(points[run]) for run in runs]
            total_turn = sum(t[0] for t in turns)
            longest_turn = max((t[0] for t in turns), default=0.0)
            visible_radius_change = 0.0
            if is_target and visible.any():
                radii = np.linalg.norm(points[visible] - np.asarray(info["construction_center"]), axis=1)
                visible_radius_change = float(1 - radii.min() / max(radii.max(), 1e-8))
            if is_target and (total_turn < TARGET_MIN_VISIBLE_TURN or
                              longest_turn < TARGET_MIN_CONTIGUOUS_TURN or
                              visible_radius_change < TARGET_MIN_RADIUS_CHANGE):
                continue
            # Appearance parameters have exactly the same distribution for
            # ordinary/target families; label-defining geometry may differ.
            width = float(rng.uniform(1.0, 3.7) * size / 224)
            softness = float(rng.uniform(0.30, 1.30) * size / 224)
            contrast = float(rng.uniform(0.22, 0.80))
            signal, geometry, direction, endpoints = _render_path(points, visible, width, softness, size)
            signal *= 1 - occlusion
            geometry *= 1 - occlusion
            support = geometry >= 0.10
            yy, xx = np.where(support)
            if len(xx) < 8:
                continue
            box = [float(xx.min()), float(yy.min()), float(xx.max() + 1), float(yy.max() + 1)]
            cell = (int((box[0] + box[2]) / 8), int((box[1] + box[3]) / 8))
            if is_target and (cell in occupied_cells or box[2] - box[0] < 8 or box[3] - box[1] < 8):
                continue
            accepted = True
            if is_target:
                boxes.append(box)
                occupied_cells.add(cell)
            center_support = np.hypot(direction[0], direction[1]) > 0
            center_support &= ~occlusion.astype(bool)
            direction *= center_support
            signal_sum += contrast * signal
            curve = np.maximum(curve, geometry)
            direction_sum += direction
            direction_weight += center_support
            path_coverage += center_support.astype(np.uint8)
            exclusion |= endpoints
            instances.append({"id": identity, "family": str(family), "is_target": bool(is_target),
                              "visible_box": box, "visible_fraction": float(visible.mean()),
                              "visible_turn_radians": float(total_turn),
                              "visible_radius_change_fraction": visible_radius_change,
                              "longest_contiguous_turn_radians": float(longest_turn),
                              "visible_turn_consistency": float(np.mean([t[1] for t in turns])) if turns else 0.0,
                              "visible_components": len(runs), "width": width, "softness": softness,
                              "contrast": contrast, **info})
            break
        if not accepted:
            raise RuntimeError(f"could not generate visible {family}, index={index}, split={split}; no label discarded")
    # Saturating addition is shared by every shape. Global opaque patches
    # replace curves with their original background, without false labels.
    radiance = 1 - np.exp(-signal_sum * rng.uniform(1.0, 1.5))
    image = bg + radiance[..., None] * tint * (1 - bg)
    noise = rng.normal(0, rng.uniform(0.003, 0.025), (size, size, 1))
    image = np.clip(image + noise, 0, 1).astype(np.float32)
    # Crossing/near-overlap, endpoints and occluder boundaries are unreliable.
    crossing = cv2.dilate((path_coverage > 1).astype(np.uint8), np.ones((5, 5), np.uint8))
    exclusion |= crossing
    exclusion |= cv2.dilate(occlusion, np.ones((7, 7), np.uint8))
    norm = np.hypot(direction_sum[0], direction_sum[1])
    coherence = norm / np.maximum(direction_weight, 1)
    valid = ((direction_weight > 0) & (coherence > 0.97) &
             (curve >= 0.10) & ~exclusion.astype(bool))
    # A low-resolution cell touching an excluded region is also excluded;
    # averaging must never bring invalid crossing orientations back to life.
    resize = lambda a: cv2.resize(a.astype(np.float32), (out, out), interpolation=cv2.INTER_AREA)
    invalid_low = resize(exclusion) > 0
    valid_weight = resize(valid)
    low_direction = np.stack([resize(direction_sum[k] * valid / np.maximum(direction_weight, 1)) for k in range(2)])
    low_norm = np.hypot(low_direction[0], low_direction[1])
    low_coherence = low_norm / np.maximum(valid_weight, 1e-8)
    low_valid = (valid_weight >= 0.08) & (low_coherence >= 0.94) & ~invalid_low
    low_direction /= np.maximum(low_norm[None], 1e-8)
    low_direction *= low_valid[None]
    return {"image": np.ascontiguousarray(np.moveaxis(image, -1, 0)),
            "curve": resize(curve)[None].astype(np.float32),
            "tangent": low_direction.astype(np.float32),
            "tangent_valid": low_valid[None].astype(np.float32),
            "boxes": np.asarray(boxes, np.float32).reshape(-1, 4),
            "meta": {"version": "synthetic-v1", "seed": seed, "base_seed": base_seed,
                     "index": int(index), "split": split, "size": size,
                     "family": sorted({item["family"] for item in instances}),
                     "num_targets": len(boxes), "num_curves": len(instances),
                     "proposal_attempts": attempts, "occluded_pixels": int(occlusion.sum()),
                     "instances": instances,
                     "target_definition": "visible coherent curl: cumulative turn>=270deg, longest piece>=234deg, visible radial change>=25%; synthetic concept only",
                     "box_convention": "continuous xyxy; support>=0.10 of visible soft curve footprint; x2/y2 exclusive",
                     "tangent_convention": "cos(2theta),sin(2theta); image x right, y down; crossings/ends/occlusion invalid"}}
