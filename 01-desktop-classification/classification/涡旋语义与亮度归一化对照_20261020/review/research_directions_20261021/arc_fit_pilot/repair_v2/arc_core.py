"""Finite straight/circular-arc candidate graph; no image or neural model input."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

CLASSES = ('straight', 'ordinary_arc', 'ring', 'spiral', 'opposed_curls', 'wave')


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def resample(p, n, source_s=None):
    p = np.asarray(p, dtype=np.float64)
    d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    keep = np.r_[True, np.diff(d) > 1e-10]
    p, d = p[keep], d[keep]
    if len(p) < 2 or d[-1] < 1e-9:
        raise ValueError('Degenerate curve')
    t = np.linspace(0., d[-1], int(n))
    out = np.column_stack([np.interp(t, d, p[:, k]) for k in (0, 1)])
    if source_s is None:
        source_s = d / d[-1]
    else:
        source_s = np.asarray(source_s)[keep]
    return out, np.interp(t, d, source_s)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def line_candidate(p):
    a, b = p[0], p[-1]
    v = b - a
    n2 = float(v @ v)
    if n2 < 1e-16:
        return None
    q = np.clip((p - a) @ v / n2, 0., 1.)
    err = np.linalg.norm(p - (a + q[:, None] * v), axis=1)
    tangent = v / math.sqrt(n2)
    return dict(kind='line', start=a.tolist(), end=b.tolist(),
                tangent_start=tangent.tolist(), tangent_end=tangent.tolist(),
                curvature=0., sweep=0., length=math.sqrt(n2),
                max_error=float(err.max()), squared_error=float(err @ err),
                support=len(p), center=None, radius=None, start_angle=None,
                projection_backtrack=0.)


def circle_candidate(p, min_radius=2.):
    if len(p) < 5:
        return None
    mean = p.mean(axis=0)
    x = p - mean
    a = np.column_stack((2 * x, np.ones(len(x))))
    sol, _, rank, _ = np.linalg.lstsq(a, (x * x).sum(axis=1), rcond=None)
    if rank < 3:
        return None
    radius2 = float(sol[2] + sol[:2] @ sol[:2])
    if radius2 < min_radius ** 2 or not np.isfinite(radius2):
        return None
    r = math.sqrt(radius2)
    c = mean + sol[:2]
    v = p - c
    ang = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    sweep = float(ang[-1] - ang[0])
    if abs(sweep) < 1e-6 or abs(sweep) > 2 * np.pi + 1e-8:
        return None
    direction = 1. if sweep > 0 else -1.
    proj = np.mod(direction * (np.arctan2(v[:, 1], v[:, 0]) - ang[0]), 2 * np.pi)
    proj[np.abs(proj - 2 * np.pi) < 1e-8] = 0.
    start = c + r * np.array([np.cos(ang[0]), np.sin(ang[0])])
    end = c + r * np.array([np.cos(ang[-1]), np.sin(ang[-1])])
    radial_error = np.abs(np.linalg.norm(v, axis=1) - r)
    endpoint_error = np.minimum(np.linalg.norm(p - start, axis=1), np.linalg.norm(p - end, axis=1))
    err = np.where(proj <= abs(sweep) + 1e-8, radial_error, endpoint_error)
    ts = direction * np.array([-np.sin(ang[0]), np.cos(ang[0])])
    te = direction * np.array([-np.sin(ang[-1]), np.cos(ang[-1])])
    return dict(kind='arc', start=start.tolist(), end=end.tolist(),
                tangent_start=ts.tolist(), tangent_end=te.tolist(),
                curvature=direction / r, sweep=sweep, length=abs(sweep) * r,
                max_error=float(err.max()), squared_error=float(err @ err),
                support=len(p), center=c.tolist(), radius=r, start_angle=float(ang[0]),
                projection_backtrack=float(np.maximum(-direction * np.diff(ang), 0.).sum() * r))


def fit_path(p, tolerances=(1., 2.), source_s=None):
    """Minimum piece count in THIS finite interval/candidate graph only.

    Max error is Euclidean distance from sampled source points to the finite
    fitted segment/arc. It is not a continuous Hausdorff guarantee. Curves may
    project backwards slightly under noise; this is recorded, not hidden.
    """
    n = len(p)
    if source_s is None:
        source_s = np.linspace(0., 1., n)
    costs = {e: np.full(n, n + 1, dtype=int) for e in tolerances}
    residuals = {e: np.full(n, np.inf) for e in tolerances}
    previous = {e: [None] * n for e in tolerances}
    for e in tolerances:
        costs[e][0], residuals[e][0] = 0, 0.
    min_eps = min(tolerances)
    for j in range(1, n):
        for i in range(j):
            q = p[i:j + 1]
            line = line_candidate(q)
            arc = None
            if line is None or line['max_error'] > min_eps + 1e-9:
                arc = circle_candidate(q)
            for e in tolerances:
                candidate = line if line is not None and line['max_error'] <= e + 1e-9 else arc
                if candidate is None or candidate['max_error'] > e + 1e-9:
                    continue
                count = costs[e][i] + 1
                residual = residuals[e][i] + candidate['squared_error']
                if count < costs[e][j] or (count == costs[e][j] and residual < residuals[e][j]):
                    costs[e][j], residuals[e][j] = count, residual
                    previous[e][j] = (i, candidate)
    result = {}
    for e in tolerances:
        pieces, j = [], n - 1
        while j:
            if previous[e][j] is None:
                raise RuntimeError('Candidate graph cannot cover input')
            i, candidate = previous[e][j]
            piece = dict(candidate, index_start=i, index_end=j,
                         source_s_start=float(source_s[i]), source_s_end=float(source_s[j]))
            pieces.append(piece)
            j = i
        pieces.reverse()
        covered = np.zeros(n, dtype=bool)
        for piece in pieces:
            covered[piece['index_start']:piece['index_end'] + 1] = True
        if not covered.all() or any(x['max_error'] > e + 1e-8 for x in pieces):
            raise AssertionError('Coverage or sampled error failure')
        result[e] = dict(pieces=pieces, count=len(pieces), coverage=float(covered.mean()),
                         max_error=max(x['max_error'] for x in pieces), fit_points=n)
    return result


def split_grid(p, size, shift=0.):
    """Exact linear-edge/grid intersections; never join disconnected visits."""
    d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    runs = []
    for i, (a, b) in enumerate(zip(p[:-1], p[1:])):
        v = b - a
        edge_length = float(np.linalg.norm(v))
        if edge_length < 1e-10:
            continue
        cuts = [0., 1.]
        for k in (0, 1):
            if abs(v[k]) < 1e-12:
                continue
            lo, hi = sorted((a[k], b[k]))
            for grid_i in range(math.floor((lo - shift) / size) + 1,
                                math.ceil((hi - shift) / size)):
                t = (shift + size * grid_i - a[k]) / v[k]
                if 1e-10 < t < 1 - 1e-10:
                    cuts.append(float(t))
        cuts = sorted(set(cuts))
        for t0, t1 in zip(cuts[:-1], cuts[1:]):
            if t1 - t0 < 1e-10:
                continue
            x0, x1 = a + t0 * v, a + t1 * v
            cell = tuple(np.floor(((x0 + x1) / 2 - shift) / size).astype(int))
            s0, s1 = (d[i] + t0 * edge_length) / d[-1], (d[i] + t1 * edge_length) / d[-1]
            if runs and runs[-1]['cell'] == cell and np.linalg.norm(runs[-1]['points'][-1] - x0) < 1e-8:
                runs[-1]['points'].append(x1)
                runs[-1]['s'].append(s1)
            else:
                runs.append(dict(cell=cell, points=[x0, x1], s=[s0, s1]))
    total = sum(length(np.asarray(x['points'])) for x in runs)
    if abs(total - d[-1]) > 1e-7 * max(1., d[-1]):
        raise AssertionError('Grid clipping lost polyline length')
    return runs


def fit_grid(p, size, shift=0., tolerances=(1., 2.)):
    out = {e: dict(pieces=[], count=0, coverage=1., max_error=0., fit_points=0,
                   run_count=0, occupied_cells=0) for e in tolerances}
    runs = split_grid(p, size, shift)
    for run_i, run in enumerate(runs):
        q = np.asarray(run['points'])
        run_len = length(q)
        if run_len <= 1e-8:
            continue
        n = min(65, max(2, int(math.ceil(run_len / 2.)) + 1))
        q, source_s = resample(q, n, run['s'])
        fits = fit_path(q, tolerances, source_s)
        for e, fit in fits.items():
            for piece in fit['pieces']:
                out[e]['pieces'].append(dict(piece, run_index=run_i, cell=[int(v) for v in run['cell']]))
            out[e]['count'] += fit['count']
            out[e]['max_error'] = max(out[e]['max_error'], fit['max_error'])
            out[e]['fit_points'] += fit['fit_points']
            out[e]['run_count'] += 1
    for e in tolerances:
        out[e]['occupied_cells'] = len({tuple(x['cell']) for x in out[e]['pieces']})
    return out


def piece_points(piece, n=9):
    if piece['kind'] == 'line':
        return np.linspace(piece['start'], piece['end'], n)
    theta = piece['start_angle'] + np.linspace(0., piece['sweep'], n)
    return np.asarray(piece['center']) + piece['radius'] * np.column_stack((np.cos(theta), np.sin(theta)))


def nearest_connections(pieces, eps):
    if len(pieces) < 2:
        return 0., 0., 0.
    starts = np.asarray([x['start'] for x in pieces])
    ends = np.asarray([x['end'] for x in pieces])
    ts = np.asarray([x['tangent_start'] for x in pieces])
    te = np.asarray([x['tangent_end'] for x in pieces])
    dist = np.linalg.norm(ends[:, None, :] - starts[None, :, :], axis=-1)
    np.fill_diagonal(dist, np.inf)
    k = dist.argmin(axis=1)
    gap = dist[np.arange(len(pieces)), k]
    dots = (te * ts[k]).sum(axis=1)
    connected = (gap <= 2 * eps + 1e-8) & (dots >= np.cos(np.pi / 6))
    return float(connected.mean()), float(gap.mean() / 128), float(dots.mean())


def representation(fit, source_length, eps):
    pieces = sorted(fit['pieces'], key=lambda x: x['source_s_start'])
    n = len(pieces)
    lens = np.asarray([x['length'] for x in pieces])
    curv = np.asarray([abs(x['curvature']) for x in pieces])
    errs = np.asarray([x['max_error'] for x in pieces])
    a = [float(n), n * 100 / source_length]
    b = [float(lens.sum() / source_length), float(lens.mean() / 128), float(lens.std() / 128),
         *[float(v / 128) for v in np.quantile(lens, [.25, .5, .75])],
         float(np.mean(curv == 0)), float(curv.mean() * 128), float(curv.std() * 128),
         float(np.median(curv) * 128), float(np.quantile(curv, .9) * 128),
         float(errs.mean() / eps), float(errs.max() / eps)]
    pts = np.concatenate([piece_points(x) for x in pieces])
    center = pts.mean(axis=0)
    v = pts - center
    radial = np.linalg.norm(v, axis=1)
    theta = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    radial_progress = 0.
    if radial.std() > 1e-8 and theta.std() > 1e-8:
        radial_progress = abs(float(np.corrcoef(radial, theta)[0, 1]))
    sweeps = np.asarray([x['sweep'] for x in pieces])
    joints, gaps, dots = [], [], []
    for left, right in zip(pieces[:-1], pieces[1:]):
        tl, tr = np.asarray(left['tangent_end']), np.asarray(right['tangent_start'])
        joints.append(float(np.arctan2(tl[0] * tr[1] - tl[1] * tr[0], tl @ tr)))
        gaps.append(float(np.linalg.norm(np.asarray(left['end']) - right['start'])))
        dots.append(float(tl @ tr))
    turn = list(sweeps)
    turn.extend(joints)
    abs_turn = float(np.abs(turn).sum())
    signed_turn = abs(float(np.sum(turn)))
    nonzero = sweeps[np.abs(sweeps) > 1e-8]
    changes = float(np.mean(nonzero[1:] * nonzero[:-1] < 0)) if len(nonzero) > 1 else 0.
    cov = v.T @ v / len(v)
    eig = np.linalg.eigvalsh(cov)
    closure = float(np.linalg.norm(pts[0] - pts[-1]) / max(lens.sum(), 1e-8))
    conn, near_gap, near_dot = nearest_connections(pieces, eps)
    c = [closure, float(eig[0] / max(eig[1], 1e-8)), abs_turn / (2 * np.pi),
         signed_turn / (2 * np.pi), signed_turn / max(abs_turn, 1e-8), changes,
         float(np.mean(dots)) if dots else 1., float(np.mean(gaps) / 128) if gaps else 0.,
         float(np.max(gaps) / 128) if gaps else 0., abs(float(theta[-1] - theta[0])) / (2 * np.pi),
         float(radial.std() / max(radial.mean(), 1e-8)), radial_progress,
         conn, near_gap, near_dot]
    return a, b, c


def make_base(class_name, rng):
    t = np.linspace(0., 1., 1025)
    params = {}
    if class_name == 'straight':
        p = np.column_stack((t, np.zeros_like(t)))
    elif class_name == 'ordinary_arc':
        sweep = rng.uniform(.55, 1.35) * np.pi
        params['sweep'] = float(sweep)
        theta = t * sweep
        p = np.column_stack((np.cos(theta), np.sin(theta)))
    elif class_name == 'ring':
        theta = t * 2 * np.pi
        p = np.column_stack((np.cos(theta), np.sin(theta)))
    elif class_name == 'spiral':
        turns, inner = rng.uniform(1.05, 1.7), rng.uniform(.12, .3)
        params.update(turns=float(turns), inner_ratio=float(inner))
        theta = t * turns * 2 * np.pi
        r = inner + (1 - inner) * t
        p = np.column_stack((r * np.cos(theta), r * np.sin(theta)))
    elif class_name == 'opposed_curls':
        amp = rng.uniform(3.8, 5.5)
        params['heading_amplitude'] = float(amp)
        theta = amp * np.sin(np.pi * t)
        vel = np.column_stack((np.cos(theta), np.sin(theta)))
        p = np.vstack((np.zeros((1, 2)), np.cumsum((vel[:-1] + vel[1:]) / 2, axis=0)))
    elif class_name == 'wave':
        amp, phase = rng.uniform(.5, 1.8), rng.uniform(-.3, .3)
        params.update(heading_amplitude=float(amp), phase=float(phase))
        theta = amp * np.sin(4 * np.pi * t + phase)
        vel = np.column_stack((np.cos(theta), np.sin(theta)))
        p = np.vstack((np.zeros((1, 2)), np.cumsum((vel[:-1] + vel[1:]) / 2, axis=0)))
    else:
        raise ValueError(class_name)
    p -= (p.max(axis=0) + p.min(axis=0)) / 2
    diameter = rng.uniform(76., 104.)
    p *= diameter / np.linalg.norm(np.ptp(p, axis=0))
    rotation = rng.uniform(-np.pi, np.pi)
    rot = np.array([[np.cos(rotation), -np.sin(rotation)], [np.sin(rotation), np.cos(rotation)]])
    p = p @ rot.T + np.array([64., 64.]) + rng.uniform(-4., 4., 2)
    if rng.integers(2):
        p = p[::-1].copy()
        params['reversed'] = True
    else:
        params['reversed'] = False
    params.update(bbox_diagonal=float(diameter), rotation=float(rotation))
    return p, params


def curve_stats(p):
    v = np.diff(p, axis=0)
    heading = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    turns = np.diff(heading)
    return dict(source_length=length(p), bbox_diagonal=float(np.linalg.norm(np.ptp(p, axis=0))),
                total_absolute_turn=float(np.abs(turns).sum()),
                absolute_signed_turn=abs(float(turns.sum())),
                endpoint_separation=float(np.linalg.norm(p[0] - p[-1])))
