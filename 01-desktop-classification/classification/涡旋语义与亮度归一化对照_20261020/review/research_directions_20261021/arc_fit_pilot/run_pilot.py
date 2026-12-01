import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import csv
import gzip
import hashlib
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from arc_core import (CLASSES, dump_json, fit_grid, fit_path, length,
                      nearest_connections, representation, sha_file)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
B_NAMES = ['fitted_length_ratio', 'segment_length_mean', 'segment_length_std',
           'segment_length_q25', 'segment_length_q50', 'segment_length_q75',
           'line_fraction', 'abs_curvature_mean', 'abs_curvature_std',
           'abs_curvature_q50', 'abs_curvature_q90', 'mean_error_ratio', 'max_error_ratio']
C_NAMES = ['closure_ratio', 'shape_eigenvalue_ratio', 'abs_turn', 'abs_net_turn',
           'turn_consistency', 'turn_sign_changes', 'ordered_tangent_dot',
           'ordered_gap_mean', 'ordered_gap_max', 'polar_net_turn', 'radial_cv',
           'radial_progress_correlation', 'connected_endpoint_fraction',
           'nearest_endpoint_gap', 'nearest_endpoint_tangent_dot']


def write_csv(path, rows, fields=None):
    if not rows and not fields:
        return
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_frozen():
    p = json.loads((ROOT / 'protocol.json').read_text(encoding='utf-8'))
    receipt = json.loads((ROOT / 'freeze_receipt.json').read_text(encoding='utf-8'))
    if sha_file(ROOT / 'protocol.json') != receipt['protocol_sha256']:
        raise AssertionError('Protocol SHA differs')
    for name, expected in p['frozen_files'].items():
        if sha_file(ROOT / name) != expected:
            raise AssertionError(f'Frozen file differs: {name}')
    if sha_file(p['original_binding']['path']) != p['original_binding']['sha256']:
        raise AssertionError('Old experiment binding differs')
    return p


def main():
    protocol = verify_frozen()
    if OUT.exists():
        raise RuntimeError('Existing results retained. This fixed experiment cannot be silently rerun.')
    OUT.mkdir()
    start_cpu, start_wall = 0., time.monotonic()
    prior_cpu = protocol['resource_limits']['preparations_cpu_seconds']
    def guard(stage):
        cpu = time.process_time() - start_cpu + prior_cpu
        artifact_size = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
        if cpu > protocol['resource_limits']['cpu_seconds']:
            raise RuntimeError('Preregistered CPU budget reached')
        if artifact_size > protocol['resource_limits']['artifact_bytes']:
            raise RuntimeError('Preregistered artifact budget reached')
        dump_json(OUT / 'status.json', dict(status='running', stage=stage, cpu_seconds=cpu,
                                          wall_seconds=time.monotonic() - start_wall,
                                          artifact_bytes=artifact_size,
                                          updated_utc=datetime.now(timezone.utc).isoformat()))
    groups = json.loads((ROOT / 'inputs' / 'groups.json').read_text(encoding='utf-8'))
    data = np.load(ROOT / 'inputs' / 'curves.npz', allow_pickle=False)
    records, features = [], []
    with gzip.open(OUT / 'fitted_segments.jsonl.gz', 'wt', encoding='utf-8') as segments:
        for group_i, group in enumerate(groups):
            for view in protocol['views']:
                p = data[view][group_i]
                source_len = length(p)
                collected = {e: dict(A0=[], A=[], Bextra=[], Cextra=[]) for e in protocol['tolerances']}
                for patch_size in protocol['patches']:
                    for shift_fraction in protocol['shift_fractions']:
                        fits = fit_grid(p, patch_size, patch_size * shift_fraction,
                                        tuple(protocol['tolerances']))
                        for e, fit in fits.items():
                            run_piece_counts = {}
                            for piece in fit['pieces']:
                                k = piece['run_index']
                                run_piece_counts[k] = run_piece_counts.get(k, 0) + 1
                            key = f"{group['group_id']}/{view}/p{patch_size}/shift{shift_fraction}/e{e}/scale1"
                            row = dict(key=key, group_id=group['group_id'], class_name=group['class_name'],
                                       split=group['split'], view=view, scope='main', scale=1.,
                                       patch_size=patch_size, shift_fraction=shift_fraction, tolerance=e,
                                       count=fit['count'], normalized_count=fit['count'] * 100 / source_len,
                                       source_length=source_len, run_count=fit['run_count'],
                                       occupied_cells=fit['occupied_cells'],
                                       one_piece_run_fraction=float(np.mean(np.array(list(run_piece_counts.values())) == 1)),
                                       max_sample_error=fit['max_error'], coverage=fit['coverage'],
                                       fit_points=fit['fit_points'],
                                       projection_backtrack=sum(x['projection_backtrack'] for x in fit['pieces']))
                            records.append(row)
                            segments.write(json.dumps(dict(key=key, **fit), allow_nan=False) + '\n')
                            if shift_fraction == 0:
                                a, b, c = representation(fit, source_len, e)
                                collected[e]['A0'].append(a[0])
                                collected[e]['A'].extend(a)
                                collected[e]['Bextra'].extend(b)
                                collected[e]['Cextra'].extend(c)
                for e, d in collected.items():
                    a = d['A']
                    b = a + d['Bextra']
                    c = b + d['Cextra']
                    features.append(dict(group_id=group['group_id'], class_name=group['class_name'],
                                         class_index=group['class_index'], split=group['split'], view=view,
                                         tolerance=e, L=[source_len / 128], A0=d['A0'], A=a, B=b, C=c))
            # Fixed-unit scale stress test, separate from classifier data.
            for scale in protocol['scale_stability']['factors']:
                p = (data['clean'][group_i] - 64) * scale + 64
                source_len = length(p)
                fits = fit_grid(p, 64, 0., tuple(protocol['tolerances']))
                for e, fit in fits.items():
                    counts = {}
                    for piece in fit['pieces']:
                        k = piece['run_index']
                        counts[k] = counts.get(k, 0) + 1
                    key = f"{group['group_id']}/clean/p64/shift0.0/e{e}/scale{scale}"
                    records.append(dict(key=key, group_id=group['group_id'], class_name=group['class_name'],
                                        split=group['split'], view='clean', scope='scale', scale=scale,
                                        patch_size=64, shift_fraction=0., tolerance=e, count=fit['count'],
                                        normalized_count=fit['count'] * 100 / source_len, source_length=source_len,
                                        run_count=fit['run_count'], occupied_cells=fit['occupied_cells'],
                                        one_piece_run_fraction=float(np.mean(np.array(list(counts.values())) == 1)),
                                        max_sample_error=fit['max_error'], coverage=fit['coverage'],
                                        fit_points=fit['fit_points'],
                                        projection_backtrack=sum(x['projection_backtrack'] for x in fit['pieces'])))
                    segments.write(json.dumps(dict(key=key, **fit), allow_nan=False) + '\n')
            guard(f'fit_group_{group_i + 1}_of_120')
            if (group_i + 1) % 10 == 0:
                print(f'FIT {group_i + 1}/120 CPU {time.process_time() - start_cpu:.1f}s', flush=True)
    write_csv(OUT / 'fit_summary.csv', records)
    feature_names = dict(
        L=['source_length_over128'], A0=[f'p{p}_count' for p in protocol['patches']],
        A=[f'p{p}_{s}' for p in protocol['patches'] for s in ('count', 'count_per100length')])
    feature_names['B'] = feature_names['A'] + [f'p{p}_{s}' for p in protocol['patches'] for s in B_NAMES]
    feature_names['C'] = feature_names['B'] + [f'p{p}_{s}' for p in protocol['patches'] for s in C_NAMES]
    dump_json(OUT / 'feature_definitions.json', feature_names)
    feature_rows = []
    for r in features:
        row = {k: r[k] for k in ('group_id', 'class_name', 'class_index', 'split', 'view', 'tolerance')}
        row.update(zip(feature_names['C'], r['C']))
        row['source_length_over128'] = r['L'][0]
        feature_rows.append(row)
    write_csv(OUT / 'features.csv', feature_rows)
    guard('features_complete_before_fixed_classifiers')
    results, predictions, confusions, models = [], [], {}, {}
    for eps in protocol['tolerances']:
        selected = [r for r in features if r['tolerance'] == eps]
        y = np.array([r['class_index'] for r in selected])
        train = np.array([r['split'] == 'train' for r in selected])
        for name in ('L', 'A0', 'A', 'B', 'C'):
            x = np.array([r[name] for r in selected])
            if not np.isfinite(x).all():
                raise AssertionError('Nonfinite feature')
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=2000,
                                class_weight='balanced', random_state=2026))
            clf.fit(x[train], y[train])
            prob = clf.predict_proba(x)
            predicted = prob.argmax(axis=1)
            scaler, lr = clf.steps[0][1], clf.steps[1][1]
            tag = f'{name}_e{eps}'
            for attr, value in [('mean', scaler.mean_), ('scale', scaler.scale_),
                                ('coef', lr.coef_), ('intercept', lr.intercept_), ('classes', lr.classes_)]:
                models[f'{tag}_{attr}'] = value
            for row_i, r in enumerate(selected):
                predictions.append(dict(model=name, tolerance=eps, group_id=r['group_id'], split=r['split'],
                                        view=r['view'], true_class=CLASSES[y[row_i]],
                                        predicted_class=CLASSES[predicted[row_i]],
                                        correct=int(predicted[row_i] == y[row_i]),
                                        probabilities=json.dumps(prob[row_i].tolist(), allow_nan=False)))
            for split in ('train', 'dev', 'test'):
                for view in ('all', *protocol['views']):
                    mask = np.array([r['split'] == split and (view == 'all' or r['view'] == view) for r in selected])
                    yt, yp = y[mask], predicted[mask]
                    cm = confusion_matrix(yt, yp, labels=np.arange(6))
                    confusions[f'{tag}_{split}_{view}'] = cm.tolist()
                    results.append(dict(model=name, tolerance=eps, split=split, view=view,
                                        feature_count=x.shape[1], groups=len({r['group_id'] for i, r in enumerate(selected) if mask[i]}),
                                        observations=int(mask.sum()), accuracy=float(accuracy_score(yt, yp)),
                                        macro_f1=float(f1_score(yt, yp, labels=np.arange(6), average='macro', zero_division=0))))
            guard(f'fixed_classifier_{tag}')
    np.savez_compressed(OUT / 'classifier_parameters.npz', **models)
    write_csv(OUT / 'feature_comparison.csv', results)
    write_csv(OUT / 'predictions.csv', predictions)
    dump_json(OUT / 'confusion_matrices.json', dict(labels=list(CLASSES), matrices=confusions))
    # Stability uses paired parameter groups, never treating the three views as independent instances.
    lookup = {(r['group_id'], r['view'], r['patch_size'], r['shift_fraction'], r['tolerance'], r['scale']): r for r in records}
    stability = []
    for row in records:
        if row['scope'] == 'main' and row['view'] == 'clean' and row['shift_fraction'] == 0:
            continue
        if row['scope'] == 'scale':
            basekey = (row['group_id'], 'clean', 64, 0., row['tolerance'], 1.)
            kind = f"scale_{row['scale']}_fixed_units"
        elif row['shift_fraction'] == .5:
            basekey = (row['group_id'], row['view'], row['patch_size'], 0., row['tolerance'], 1.)
            kind = 'patch_grid_shift_half'
        else:
            basekey = (row['group_id'], 'clean', row['patch_size'], 0., row['tolerance'], 1.)
            kind = row['view']
        base = lookup[basekey]
        stability.append(dict(group_id=row['group_id'], class_name=row['class_name'], change=kind,
                              patch_size=row['patch_size'], tolerance=row['tolerance'],
                              baseline_count=base['count'], changed_count=row['count'],
                              count_delta=row['count'] - base['count'],
                              absolute_relative_count_change=abs(row['count'] - base['count']) / base['count'],
                              normalized_count_delta=row['normalized_count'] - base['normalized_count'],
                              run_count_delta=row['run_count'] - base['run_count']))
    write_csv(OUT / 'stability.csv', stability)
    stability_summary = []
    for change in sorted({r['change'] for r in stability}):
        for psize in protocol['patches']:
            for eps in protocol['tolerances']:
                subset = [r for r in stability if r['change'] == change and r['patch_size'] == psize and r['tolerance'] == eps]
                if subset:
                    delta = np.array([r['absolute_relative_count_change'] for r in subset])
                    stability_summary.append(dict(change=change, patch_size=psize, tolerance=eps,
                                                  comparisons=len(subset), unchanged_fraction=float(np.mean(delta == 0)),
                                                  median_absolute_relative_change=float(np.median(delta)),
                                                  mean_absolute_relative_change=float(delta.mean()),
                                                  max_absolute_relative_change=float(delta.max())))
    write_csv(OUT / 'stability_summary.csv', stability_summary)
    correlations = []
    for size in protocol['patches']:
        for eps in protocol['tolerances']:
            r = [x for x in records if x['scope'] == 'main' and x['view'] == 'clean'
                 and x['shift_fraction'] == 0 and x['patch_size'] == size and x['tolerance'] == eps]
            for subset_name in ('pooled', *CLASSES):
                q = r if subset_name == 'pooled' else [x for x in r if x['class_name'] == subset_name]
                counts = np.array([x['count'] for x in q])
                lengths = np.array([x['source_length'] for x in q])
                rho = float(spearmanr(counts, lengths).statistic) if counts.std() > 0 and lengths.std() > 0 else None
                correlations.append(dict(subset=subset_name, patch_size=size, tolerance=eps,
                                         count=len(q), spearman_count_length=rho,
                                         one_piece_run_fraction=float(np.mean([x['one_piece_run_fraction'] for x in q])),
                                         mean_count=float(counts.mean()), mean_run_count=float(np.mean([x['run_count'] for x in q]))))
    write_csv(OUT / 'count_confounds.csv', correlations)
    clean_test = [r for r in features if r['split'] == 'test' and r['view'] == 'clean' and r['tolerance'] == 1.]
    collisions = []
    for i, left in enumerate(clean_test):
        for right in clean_test[i + 1:]:
            if left['class_name'] != right['class_name'] and left['A0'] == right['A0']:
                collisions.append(dict(group_left=left['group_id'], class_left=left['class_name'],
                                       group_right=right['group_id'], class_right=right['class_name'],
                                       counts_32_64_128=json.dumps(left['A0']),
                                       length_left=left['L'][0] * 128, length_right=right['L'][0] * 128))
    write_csv(OUT / 'test_count_collisions.csv', collisions,
              fields=['group_left', 'class_left', 'group_right', 'class_right', 'counts_32_64_128', 'length_left', 'length_right'])
    # Controlled noninjectivity example: identical arc bag, only spatial translations change.
    base_pieces, translated_pieces = [], []
    offsets = [[0, 0], [128, 0], [0, 128], [128, 128]]
    for i in range(4):
        angle = np.linspace(i * np.pi / 2, (i + 1) * np.pi / 2, 65)
        q = 64 + 16 * np.column_stack((np.cos(angle), np.sin(angle)))
        base = fit_path(q, (1.,))[1.]['pieces']
        translated = fit_path(q + offsets[i], (1.,))[1.]['pieces']
        if len(base) != 1 or len(translated) != 1:
            raise AssertionError('Controlled arc bag failed single-segment fit')
        base_pieces.extend(base)
        translated_pieces.extend(translated)
    attributes = lambda ps: np.array([[x['length'], abs(x['curvature']), x['max_error']] for x in ps])
    attribute_delta = float(np.max(np.abs(attributes(base_pieces) - attributes(translated_pieces))))
    if attribute_delta > 1e-8:
        raise AssertionError('Diagnostic did not preserve local fitted attributes')
    dump_json(OUT / 'arc_bag_diagnostic.json', dict(
        description='Four quarter arcs, identical local attributes; translations break closed contour adjacency. No semantic labels or classifier tuning.',
        count_original=4, count_translated=4, max_local_attribute_difference=attribute_delta,
        original_connections=nearest_connections(base_pieces, 1.),
        translated_connections=nearest_connections(translated_pieces, 1.),
        original_pieces=base_pieces, translated_pieces=translated_pieces,
        limitation='Known separated path components are supplied; this is not automatic image skeleton recovery or an auroral negative example'))
    guard('metrics_complete_before_local_audit')
    from summarize_pilot import finalize
    finalize(ROOT, protocol, start_cpu, start_wall, prior_cpu)
    guard('local_audit_and_report_complete')
    dump_json(OUT / 'status.json', dict(status='complete_local_cpu_pilot_only',
                                      cpu_seconds=time.process_time() - start_cpu + prior_cpu,
                                      wall_seconds=time.monotonic() - start_wall,
                                      deep_training_updates=0, image_files_generated=0,
                                      real_aurora_evaluation=False, independent_review=False,
                                      updated_utc=datetime.now(timezone.utc).isoformat()))
    from summarize_pilot import write_manifest
    write_manifest(ROOT)
    print(json.dumps(json.loads((OUT / 'status.json').read_text(encoding='utf-8')), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        OUT.mkdir(exist_ok=True)
        error = traceback.format_exc()
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        (OUT / f'failure_{stamp}.log').write_text(error, encoding='utf-8')
        dump_json(OUT / 'status.json', dict(status='failed_retained', error=error,
                                          updated_utc=datetime.now(timezone.utc).isoformat()))
        raise
