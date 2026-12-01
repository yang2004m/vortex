"""Analytical verification, fixed data construction, then immutable run receipt."""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import sklearn

from arc_core import (CLASSES, circle_candidate, curve_stats, dump_json, fit_grid,
                      fit_path, length, make_base, resample, sha_file, split_grid)

ROOT = Path(__file__).resolve().parent


def verify_analytical():
    rows = []
    t = np.linspace(0., 1., 65)
    fixtures = {
        'line': np.column_stack((12 + 100 * t, np.full_like(t, 47.))),
        'semicircle': 64 + 32 * np.column_stack((np.cos(np.pi * t), np.sin(np.pi * t))),
        'full_circle': 64 + 32 * np.column_stack((np.cos(2 * np.pi * t), np.sin(2 * np.pi * t))),
    }
    rotation = .731
    rot = np.array([[np.cos(rotation), -np.sin(rotation)], [np.sin(rotation), np.cos(rotation)]])
    for name, p in fixtures.items():
        baseline = fit_path(p)
        for variant, q in [('normal', p), ('reversed', p[::-1]),
                           ('rigid', p @ rot.T + [31.2, -17.9]), ('scaled', p * 1.25)]:
            eps = (1.25, 2.5) if variant == 'scaled' else (1., 2.)
            result = fit_path(q, eps)
            for e, value in result.items():
                if value['count'] != 1 or value['coverage'] != 1. or value['max_error'] > 1e-8:
                    raise AssertionError((name, variant, e, value))
                target = baseline[1.]['pieces'][0]
                actual = value['pieces'][0]
                if variant == 'reversed' and name != 'line':
                    if abs(actual['curvature'] + target['curvature']) > 1e-9:
                        raise AssertionError('Curvature did not reverse sign')
                rows.append(dict(fixture=name, variant=variant, tolerance=e, count=value['count'],
                                 max_sample_error=value['max_error'], coverage=value['coverage'],
                                 curvature=actual['curvature'], passed=True))
    short_circle = np.column_stack((np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)))
    if circle_candidate(short_circle) is not None:
        raise AssertionError('Minimum radius was not enforced')
    rng = np.random.default_rng(981)
    q = fixtures['semicircle'] + rng.normal(0., .6, (65, 2))
    f = fit_path(q)
    reverse = fit_path(q[::-1])
    rigid = fit_path(q @ rot.T + [31., -18.])
    for e in f:
        if f[e]['count'] != reverse[e]['count'] or f[e]['count'] != rigid[e]['count']:
            raise AssertionError('Noisy reversal/rigid count changed')
        rows.append(dict(fixture='perturbed_arc', variant='invariance', tolerance=e,
                         count=f[e]['count'], max_sample_error=f[e]['max_error'],
                         coverage=f[e]['coverage'], curvature=None, passed=True))
    for p in fixtures.values():
        for size in (32., 64., 128.):
            for shift in (0., size / 2):
                runs = split_grid(p, size, shift)
                if abs(sum(length(np.asarray(x['points'])) for x in runs) - length(p)) > 1e-7:
                    raise AssertionError('Grid source coverage failed')
    p = fixtures['semicircle']
    first = fit_grid(p, 32., 0.)
    second = fit_grid(p * 1.25, 40., 0., (1.25, 2.5))
    for a, b in zip(first.values(), second.values()):
        if a['count'] != b['count']:
            raise AssertionError('Co-scaled grid/tolerance count changed')
    # Every proper arc in the infinite circle is not necessarily on this finite arc.
    from arc_core import line_candidate
    if line_candidate(np.array([[0., 0.], [3., 0.], [1., 0.]]))['max_error'] != 2.:
        raise AssertionError('Finite-segment endpoint distance was not used')
    return rows


def main():
    if (ROOT / 'protocol.json').exists():
        raise RuntimeError('Already frozen; refusing to prepare a second experiment')
    start = 0.
    rows = verify_analytical()
    json.dumps(fit_grid(np.array([[1., 2.], [30., 40.], [64., 60.]]), 32., 0.), allow_nan=False)
    data = ROOT / 'inputs'
    data.mkdir(exist_ok=True)
    with (ROOT / 'analytical_checks.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    arrays = {name: [] for name in ('clean', 'coordinate_jitter', 'resampled')}
    metadata, stats = [], []
    for class_i, class_name in enumerate(CLASSES):
        order = np.random.default_rng(np.random.SeedSequence([2026, class_i, 911])).permutation(20)
        split_for = {int(g): 'train' if k < 12 else 'dev' if k < 16 else 'test'
                     for k, g in enumerate(order)}
        for group in range(20):
            rng = np.random.default_rng(np.random.SeedSequence([2026, class_i, group, 100]))
            dense, params = make_base(class_name, rng)
            clean, _ = resample(dense, 65)
            jitter = clean + rng.normal(0., .6, clean.shape)
            if np.linalg.norm(clean[-1] - clean[0]) < 1e-8:
                jitter[-1] = jitter[0]
            sampled, _ = resample(dense, 97)
            item = dict(index=len(metadata), group_id=f'c{class_i}_g{group:02d}', class_index=class_i,
                        class_name=class_name, split=split_for[group], parameters=params)
            metadata.append(item)
            for name, p in [('clean', clean), ('coordinate_jitter', jitter), ('resampled', sampled)]:
                arrays[name].append(p)
                stats.append(dict(group_id=item['group_id'], class_name=class_name,
                                  split=item['split'], view=name, **curve_stats(p)))
    np.savez_compressed(data / 'curves.npz', **{k: np.stack(v) for k, v in arrays.items()})
    dump_json(data / 'groups.json', metadata)
    with (data / 'measured_curve_stats.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    original = ROOT.parents[2] / 'results' / 'binding.json'
    # Resolve through the named experiment ancestor rather than assuming a nesting depth.
    original = next(p for p in ROOT.parents if (p / 'results' / 'binding.json').exists()) / 'results' / 'binding.json'
    expected = 'e33a8cd959b3d824cabfe8891b3d96f6aaa23d47093a15535069499f0f733e4c'
    if sha_file(original) != expected:
        raise AssertionError('Original experiment binding differs from supplied receipt')
    protocol = dict(
        name='CPU ordered-oracle-skeleton circular-arc pilot', version=2, seed=2026,
        frozen_utc=datetime.now(timezone.utc).isoformat(),
        scope='Procedural geometry only; no real aurora images, extraction, neural training or new gallery',
        classes=list(CLASSES), groups_per_class=20, views=['clean', 'coordinate_jitter', 'resampled'],
        splits_per_class=dict(train=12, dev=4, test=4),
        leakage_rule='All views of a parameter group stay in the same split; group split before feature extraction',
        canvas=128, normalization='Bounding-box diagonal sampled uniformly 76..104; center64 plus jitter4; random rotation and traversal',
        sampling=dict(dense=1025, clean=65, resampled=97, jitter_sigma=.6,
                      patch_fit_spacing=2., patch_min_points=2, patch_max_points=65,
                      smoothing='none; only polyline arclength resampling'),
        patches=[32, 64, 128], shift_fractions=[0., .5], tolerances=[1., 2.],
        primary_tolerance=1., secondary_tolerance=2., classifier_shift_fraction=0.,
        scale_stability=dict(views=['clean'], factors=[.75, 1.25], patch_size=64, shift=0.,
                             tolerances=[1., 2.], mode='Fixed physical patch/epsilon; not coordinate-invariant'),
        fitting=dict(min_radius=2., max_abs_curvature=.5, max_sweep=2 * np.pi,
                     circle_min_support=5, line_min_support=2,
                     candidate='Endpoint straight line or centered algebraic least-squares circle per contiguous sample interval',
                     selection='DP minimum count within this finite candidate graph; line preferred if feasible; residual tie-break',
                     error='Maximum sampled-point Euclidean distance to finite segment/arc, not continuous Hausdorff',
                     coverage='Every resampled fit point covered; clipping preserves original polyline edge length',
                     branch_rule='Only ordered unbranched paths; patch exits/reentries separate; no branch extraction tested',
                     orientation='Traversal determines curvature sign; angles in radians; only rotation-invariant features',
                     projection_backtracking='Recorded; finite arc endpoints follow unwrapped start/end angle; no monotone correspondence theorem'),
        feature_sets=dict(
            L='Source polyline length only (confounding control)',
            A0='Total fitted piece count at each of the three patch sizes',
            A='A0 plus count*100/source length at each size; this can implicitly encode length',
            B='A plus unordered absolute curvature, segment length, line fraction and error summaries; no coordinates/order',
            C='B plus fitted endpoint closure, eigenvalue shape ratio, ordered turning, adjacency gaps/tangents and polar relations'),
        feature_limit='Only fitter outputs plus source length; no class id, group id, parameters or true curve-center input',
        classifier=dict(name='StandardScaler(train only) + LogisticRegression', C=1., max_iter=2000,
                        class_weight='balanced', random_state=2026, tuning=False,
                        fitting_per_tolerance='One model per fixed feature set; train all216 views, dev72 descriptive, test72 once'),
        diagnostic='Four separate quarter-circle components; rigid translations preserve their local arc bag while breaking endpoint connections',
        limitations=['Six hand-coded generator families only; held-out parameters, not held-out generator families',
                     'Ideal ordered skeleton supplied; no grayscale brightness/raster/noise robustness or auroral semantic ground truth',
                     'Class length, width, turn and closure distributions not matched; measure/report length confound',
                     'C uses fixed classical features, not a learned communication architecture or novelty proof'],
        resource_limits=dict(cpu_seconds=1800, artifact_bytes=50 * 1024 ** 2, threads=1,
                             preparations_cpu_seconds=time.process_time() - start),
        original_binding=dict(path=str(original), sha256=expected),
        environment=dict(python=sys.version, platform=platform.platform(), numpy=np.__version__,
                         scipy=scipy.__version__, sklearn=sklearn.__version__),
        preregistered_decision='Count-only failure rejects count as sufficient. C gain is only synthetic evidence; no automatic real/GPU phase. Report every tolerance and view, no selection.')
    dump_json(ROOT / 'preflight.json', dict(status='PASS_local_analytical_only', checks=len(rows),
                                          cpu_seconds=time.process_time() - start,
                                          classification_executed=False, real_training_updates=0))
    files = ['arc_core.py', 'prepare_pilot.py', 'run_pilot.py', 'summarize_pilot.py',
             'analytical_checks.csv', 'preflight.json', 'inputs/curves.npz',
             'inputs/groups.json', 'inputs/measured_curve_stats.csv', '任务清单.md']
    protocol['repair'] = dict(original_protocol_sha256='a46b5aa60796c6cb64875226c33d301e57ce6d63097673f7567d0a4520d6a967', reason='JSON int32 grid index converted to Python int; no numerical fitting change; no classification before repair', conservative_prior_cpu_charge_seconds=60)
    protocol['resource_limits']['preparations_cpu_seconds'] += 60
    protocol['frozen_files'] = {name: sha_file(ROOT / name) for name in files}
    dump_json(ROOT / 'protocol.json', protocol)
    dump_json(ROOT / 'freeze_receipt.json', dict(protocol_sha256=sha_file(ROOT / 'protocol.json'),
                                               files=protocol['frozen_files'],
                                               no_classification_measured_before_freeze=True))
    print(json.dumps(dict(status='FROZEN', groups=120, paths=360, analytical_checks=len(rows),
                          cpu_seconds=time.process_time() - start,
                          protocol_sha256=sha_file(ROOT / 'protocol.json')), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
