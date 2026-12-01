"""Read-only training audit and separately implemented cached metric checks.

Same-author local audit, not an independent P1/P2 acceptance. Never trains,
selects a threshold/checkpoint, or calls CUDA. Formal pipeline must exit first.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.special import expit

sys.dont_write_bytecode = True
ROOT = Path(__file__).absolute().parent.parent
REVIEW = ROOT / 'review'
EXPECTED_BINDING = 'ac0a8c51314bda4cad62fa3c6678ab54fba3ad603e370cc8b8fdfdbc7cd4ae7e'
SOURCE_SHA = '79e8d0e3460b8ca77fce9103a743bceb391b6456a19c8e4dde4eaae3f8115b6a'
ARMS = ('geometry_replay224_reused', 'geometry_replay448')
SEEDS = (26, 42, 2026)
IOUS = (.1, .2, .3, .4, .5, .6, .7, .75, .8, .9)
SEEN = {}


def read(p):
    return json.loads(Path(p).read_text('utf-8'))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def digest(v):
    return hashlib.sha256(json.dumps(v, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def entry(p):
    p = Path(p).absolute()
    return dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p))


def verify(x):
    p = Path(x['path'])
    assert p.is_file(), str(p)
    assert p.stat().st_size == x.get('bytes', p.stat().st_size), str(p)
    # A file is hashed once in this read-only, post-exit audit.
    key = str(p)
    actual = SEEN.setdefault(key, None)
    if actual is None:
        actual = SEEN[key] = sha(p)
    assert actual == x['sha256'], str(p)


def transaction(p):
    v = read(p)
    assert digest(v['payload']) == v['payload_sha256'], str(p)
    return v['payload']


def boxes(pred):
    a = np.asarray([[p[k] for k in ('x1', 'y1', 'x2', 'y2')] for p in pred], float).reshape(-1, 4)
    assert np.isfinite(a).all()
    assert all(math.isfinite(p['score']) and 0 <= p['score'] <= 1 for p in pred)
    if len(a):
        assert (a[:, 2:] > a[:, :2]).all()
    return a


def overlaps(p, g):
    p, g = np.asarray(p, float).reshape(-1, 4), np.asarray(g, float).reshape(-1, 4)
    wh = np.maximum(0., np.minimum(p[:, None, 2:], g[None, :, 2:]) -
                    np.maximum(p[:, None, :2], g[None, :, :2]))
    inter = wh.prod(-1)
    area_p = (p[:, 2:] - p[:, :2]).prod(-1)
    area_g = (g[:, 2:] - g[:, :2]).prod(-1)
    return inter / np.maximum(1e-30, area_p[:, None] + area_g[None, :] - inter)


def assignment(valid, quality=None):
    """Bitmask DP: maximum cardinality, then quality. No SciPy assignment."""
    valid = np.asarray(valid, bool)
    q = valid.astype(float) if quality is None else np.asarray(quality, float)
    assert valid.ndim == 2 and valid.shape == q.shape and valid.shape[1] <= 16
    states = {0: (0., ())}
    for pi in range(valid.shape[0]):
        nxt = dict(states)
        for mask, (score, pairs) in states.items():
            for gi in np.flatnonzero(valid[pi]):
                bit = 1 << int(gi)
                if mask & bit:
                    continue
                target = mask | bit
                value = (score + float(q[pi, gi]), pairs + ((pi, int(gi)),))
                if target not in nxt or value[0] > nxt[target][0]:
                    nxt[target] = value
        states = nxt
    best = max(states, key=lambda k: (k.bit_count(), states[k][0]))
    return list(states[best][1])


def match(pred, truth, threshold=.5, center=False):
    p, g = boxes(pred), np.asarray(truth, float).reshape(-1, 4)
    o = overlaps(p, g)
    if center:
        c = (p[:, :2] + p[:, 2:]) / 2
        valid = (c[:, None, :] >= g[None, :, :2]).all(-1) & (c[:, None, :] <= g[None, :, 2:]).all(-1)
    else:
        valid = o > threshold
    pairs = assignment(valid, o)
    tp = len(pairs)
    return dict(tp=tp, fp=len(p)-tp, fn=len(g)-tp, gt_count=len(g), pairs=pairs, iou=o)


def pooled(items):
    tp, fp, fn, gt = (sum(int(x[k]) for x in items) for k in ('tp', 'fp', 'fn', 'gt_count'))
    assert tp + fn == gt
    return dict(tp=tp, fp=fp, fn=fn, gt_count=gt,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/gt if gt else None,
                f1=2*tp/(2*tp+fp+fn) if gt else None)


def close(a, b, atol=1e-10, rtol=1e-9):
    if a is None or b is None:
        assert a is None and b is None
    else:
        assert math.isclose(float(a), float(b), abs_tol=atol, rel_tol=rtol), (a, b, atol, rtol)


def check_metrics(actual, expected):
    for k in ('tp', 'fp', 'fn', 'gt_count', 'precision', 'recall', 'f1'):
        close(actual[k], expected[k])


def fixture():
    # Greedy pairing fails here: DP must find two valid pairs.
    assert len(assignment([[1, 1], [1, 0]], [[.9, .8], [.7, 0.]])) == 2
    assert len(assignment(np.zeros((0, 2), bool))) == 0
    pred = [dict(x1=0., y1=0., x2=2., y2=1., score=.3)]
    assert match(pred, [[0., 0., 1., 1.]], .5)['tp'] == 0  # strict >
    assert match(pred, [[0., 0., 1., 1.]], .49)['tp'] == 1
    assert match(pred, [[0., 0., 1., 1.]], center=True)['tp'] == 1
    empty = pooled([match([], [])])
    assert empty['f1'] is None and empty['recall'] is None and empty['precision'] is None
    duplicate = pred + pred
    assert match(duplicate, [[0., 0., 2., 1.]])['tp'] == 1
    assert pooled([match(duplicate, [[0., 0., 2., 1.]])])['f1'] == 2/3
    # Enumerate all small binary adjacency matrices against exhaustive search.
    from itertools import product, permutations
    checked = 0
    for n, m in [(2, 2), (3, 2), (2, 3)]:
        for bits in product((False, True), repeat=n*m):
            a = np.asarray(bits).reshape(n, m)
            expected = 0
            for k in range(1, min(n, m)+1):
                found = any(all(a[i, j] for i, j in zip(pp, gg))
                            for pp in permutations(range(n), k) for gg in permutations(range(m), k))
                if found:
                    expected = k
            assert len(assignment(a)) == expected
            checked += 1
    return dict(status='PASS', exhaustive_adjacencies=checked, strict_iou_and_null_rules=True,
                independent_matching_algorithm='GT-bitmask dynamic programming', optimizer_calls=0, cuda_calls=0)


def decode448(z, threshold=.3, nms=.3):
    """Independent NumPy/SciPy local-maximum/decode implementation."""
    p = z['center_probability']
    assert p.shape == (112, 112)
    peak = p == maximum_filter(p, size=5, mode='constant', cval=0.)
    indices = np.flatnonzero(peak.ravel() & (p.ravel() >= threshold))
    ordered = indices[np.argsort(-p.ravel()[indices], kind='stable')[:10]]
    result = []
    for j in ordered:
        y, x = divmod(int(j), 112)
        # Explicit float32 arithmetic mirrors serialized CUDA coordinate units.
        c = (np.asarray([x, y], np.float32) + z['offset'][:, y, x]) * np.float32(4.)
        wh = z['wh'][:, y, x] * np.float32(2.)
        b = np.clip(np.concatenate((c-wh/2, c+wh/2)), 0, 448)
        if not (b[2:] > b[:2]).all():
            continue
        if result and (overlaps([b], boxes(result))[0] > nms).any():
            continue
        result.append(dict(zip(('x1', 'y1', 'x2', 'y2'), map(float, b)), score=float(p[y, x])))
    return result


def check_prediction_arrays(actual, expected, atol=8e-5):
    assert len(actual) == len(expected), (len(actual), len(expected))
    np.testing.assert_allclose(boxes(actual), boxes(expected), atol=atol, rtol=1e-7)
    np.testing.assert_allclose([p['score'] for p in actual], [p['score'] for p in expected], atol=1e-7, rtol=1e-7)


def cpu_state_hash(state):
    h = hashlib.sha256()
    for name, t in sorted(state.items()):
        a = t.detach().cpu().contiguous().numpy()
        for value in (name.encode(), str(a.dtype).encode(), str(a.shape).encode(), a.tobytes()):
            h.update(value)
    return h.hexdigest()


def training_audit(records, controls, binding):
    import torch
    sys.path.insert(0, str(ROOT/'code'))
    import common
    torch.set_num_threads(4)
    model = common.new_model(torch.device('cpu'))
    initial = cpu_state_hash(model.state_dict())
    encoder = cpu_state_hash(model.encoder.state_dict())
    cfg = read(ROOT/'protocol.json')
    all_lock = transaction(ROOT/'results/all_finals_lock.json')
    assert all_lock['binding_sha256'] == binding
    assert len(all_lock['finals']) == 9
    cache = {(x['seed'], x['step']): x for x in read(ROOT/'data/cache_manifest.json')['records']}
    reports = []
    executions = 0
    for c in controls['runs']:
        fold, seed = c['fold'], c['seed']
        directory = ROOT/f'results/runs/fold_{fold}/seed_{seed}'
        lock = transaction(directory/'final_lock.json')
        assert lock['binding_sha256'] == binding and lock['selection'] == cfg['selection']
        f = lock['final']
        assert f in all_lock['finals'] and f['control_final_sha256'] == c['final']['sha256']
        verify(f)
        index = read(directory/'checkpoints/resume.json')
        assert [x['step'] for x in index['checkpoints']] == [100, 200, 300, 400, 500, 600]
        expected_files = {x['file'] for x in index['checkpoints']} | {'final.pt'}
        assert {p.name for p in (directory/'checkpoints').glob('*.pt')} == expected_files
        for x in index['checkpoints']:
            verify(dict(path=str(directory/'checkpoints'/x['file']), sha256=x['sha256']))
        assert f['sha256'] == index['final']['sha256'] == index['checkpoints'][-1]['sha256']
        saved = torch.load(f['path'], map_location='cpu', weights_only=False)
        assert saved['completed_optimizer_steps'] == 600 and saved['formal_training'] is True
        assert saved['arm'] == 'geometry_replay448' and saved['training'] == cfg and saved['device'] == 'cuda'
        assert saved['source_sha256'] == SOURCE_SHA and saved['binding_sha256'] == binding
        assert saved['fold'] == fold and saved['seed'] == seed
        assert initial == saved['initial_model_state_sha256'] == c['initial_model_state_sha256']
        model.load_state_dict(saved['model'], strict=True)
        assert cpu_state_hash(saved['model']) == cpu_state_hash(model.state_dict()) == saved['model_state_sha256'] == f['model_state_sha256']
        assert cpu_state_hash(model.encoder.state_dict()) == encoder == saved['encoder_sha256'] == c['encoder_sha256']
        assert len(saved['history']) == 600
        test_groups = {r['group_id'] for r in records if r['fold'] == fold}
        train = [r for r in records if r['fold'] != fold]
        by_id = {r['id']: r for r in records}
        for i, h in enumerate(saved['history'], 1):
            paired = c['paired_history'][i-1]
            assert h['step'] == paired['step'] == i
            assert len(h['sample_ids']) == 4 and h['sample_ids'] == paired['sample_ids']
            assert h['sample_ids'] == [r['id'] for r in common.engine.batch_records(train, seed, i, 4)]
            assert not test_groups & {by_id[x]['group_id'] for x in h['sample_ids']}
            assert h['aux_cache_sha256'] == paired['aux_cache_sha256'] == cache[(seed, i)]['sha256']
            assert all(math.isfinite(v) for k, v in h.items() if isinstance(v, (float, int)))
        assert saved['optimizer']['param_groups'][0]['lr'] == .0001
        assert all(int(v['step']) == 600 for v in saved['optimizer']['state'].values())
        for v in saved['optimizer']['state'].values():
            assert all(not torch.is_tensor(x) or torch.isfinite(x).all() for x in v.values())
        journal = [json.loads(line) for line in (directory/'optimizer_executions.jsonl').read_text('utf-8').splitlines() if line.strip()]
        assert len(journal) >= 600 and all(x['binding_sha256'] == binding for x in journal)
        assert set(x['step'] for x in journal) == set(range(1, 601))
        executions += len(journal)
        reports.append(dict(fold=fold, seed=seed, source_sha256=SOURCE_SHA, final_sha256=f['sha256'],
                            state_sha256=saved['model_state_sha256'], encoder_sha256=encoder,
                            logical_updates=600, recorded_executions=len(journal), strict_cpu_reload=True,
                            paired_all600_orders_and_cache_sha=True, entire_test_date_group_excluded=True))
        del saved
    del model
    return reports, executions


def cached_rows_audit(rows, records, binding, controls):
    by_id = {r['id']: r for r in records}
    old = [r for r in read(controls['oof_records']['path'])['records'] if r['arm'] == 'geometry_replay']
    assert len(old) == 117 and len(rows) == 234
    old = {(r['seed'], r['id']): r for r in old}
    seen = set()
    checked_new = 0
    for r in rows:
        ident = (r['arm'], r['seed'], r['id'])
        assert ident not in seen
        seen.add(ident)
        image = by_id[r['id']]
        assert r['fold'] == image['fold'] and r['group_id'] == image['group_id']
        assert r['image_sha256'] == image['sha256'] and r['ground_truth_boxes_native'] == image['boxes']
        assert r['source_sha256'] == SOURCE_SHA
        assert r['width'] == image['width'] and r['height'] == image['height']
        for key in ('predictions_native', 'top10_candidates_before_threshold_and_nms_native'):
            b = boxes(r[key])
            assert len(b) <= 10 and (b >= 0).all() and (b <= [image['width'], image['height']]*2).all()
        assert all(p['score'] >= .3 for p in r['predictions_native'])
        m = match(r['predictions_native'], image['boxes'])
        for k in ('tp', 'fp', 'fn', 'gt_count'):
            assert m[k] == r[k]
        np.testing.assert_allclose(m['iou'], np.asarray(r['iou_matrix']).reshape(m['iou'].shape), atol=1e-12, rtol=1e-12)
        if r['arm'] == ARMS[0]:
            expected = dict(old[(r['seed'], r['id'])])
            expected.update(arm=ARMS[0], original_arm='geometry_replay', input_size=224)
            assert expected == r
            continue
        assert r['arm'] == ARMS[1] and r['binding_sha256'] == binding
        directory = Path(r['center_heatmap']).parent
        receipt = read(directory/'complete.json')
        assert receipt['binding_sha256'] == binding and receipt['final_sha256'] == r['final_sha256']
        for x in receipt['files']:
            verify(x)
        item = transaction(directory/(r['id']+'.json'))
        assert item['record'] == r and item['binding_sha256'] == binding and item['final_sha256'] == r['final_sha256']
        for x in item['files']:
            verify(x)
        final = transaction(directory.parent/'final_lock.json')['final']
        assert final['sha256'] == r['final_sha256'] and final['fold'] == r['fold'] and final['seed'] == r['seed']
        with np.load(r['center_heatmap'], allow_pickle=False) as z:
            assert int(z['input_size']) == 448 and int(z['wh_reference_size']) == 224
            for k in ('binding_sha256', 'final_sha256', 'image_sha256'):
                assert str(z[k].item()) == r[k]
            for k, c in [('center_logits', 1), ('curve_logits', 1), ('tangent', 2), ('wh', 2), ('offset', 2)]:
                assert z[k].shape == (c, 112, 112) and np.isfinite(z[k]).all()
            np.testing.assert_allclose(expit(z['center_logits'][0].astype(float)), z['center_probability'], atol=1.2e-7, rtol=1e-7)
            for threshold, nms, key in [(.3, .3, 'predictions_native'), (0., 1., 'top10_candidates_before_threshold_and_nms_native')]:
                decoded = decode448(z, threshold, nms)
                if threshold == .3:
                    check_prediction_arrays(decoded, r['predictions_input448'])
                scaled = []
                for p in decoded:
                    factors = [image['width']/448., image['height']/448.]*2
                    scaled.append(dict(zip(('x1', 'y1', 'x2', 'y2'), boxes([p])[0]*factors), score=p['score']))
                check_prediction_arrays(scaled, r[key])
        checked_new += 1
    assert checked_new == 117
    return dict(all_rows=234, regenerated448_decode_rows=117, reused224_rows_exact_equal=117,
                matching='Independent GT-bitmask DP', finite_and_native_coordinates=True)


def metric_tables(rows, summary):
    tables = {}
    for center in (False, True):
        thresholds = (None,) if center else IOUS
        result = []
        for arm in ARMS:
            for seed in SEEDS:
                subset = [r for r in rows if r['arm'] == arm and r['seed'] == seed]
                assert len(subset) == len({r['id'] for r in subset}) == 39
                for t in thresholds:
                    result.append(dict(arm=arm, seed=seed, criterion='center' if center else 'strict_iou', strict_iou=t,
                                       **pooled([match(r['predictions_native'], r['ground_truth_boxes_native'], t, center) for r in subset])))
        tables['center' if center else 'iou'] = result
    for row in summary['seed_metrics']:
        item = next(x for x in tables['iou'] if x['arm'] == row['arm'] and x['seed'] == row['seed'] and x['strict_iou'] == .5)
        check_metrics(item, row)
    for field, table_name in [('supplementary_iou_metrics', 'iou'), ('supplementary_center_metrics', 'center')]:
        for row in summary[field]:
            item = next(x for x in tables[table_name] if x['arm'] == row['arm'] and x['seed'] == row['seed'] and
                        (table_name == 'center' or x['strict_iou'] == row['strict_iou']))
            check_metrics(item, row)
    for row in summary['fold_metrics']:
        subset = [r for r in rows if r['arm'] == row['arm'] and r['seed'] == row['seed'] and r['fold'] == row['fold']]
        check_metrics(pooled([match(r['predictions_native'], r['ground_truth_boxes_native']) for r in subset]), row)
    for arm in ARMS:
        selected = [x for x in tables['iou'] if x['arm'] == arm and x['strict_iou'] == .5]
        for key in ('precision', 'recall', 'f1'):
            v = [x[key] for x in selected if x[key] is not None]
            close(np.mean(v) if v else None, summary['mean_and_sample_sd'][arm][key]['mean'])
            close(np.std(v, ddof=1) if len(v)>1 else None, summary['mean_and_sample_sd'][arm][key]['sample_sd'])
    return tables


def retention_audit(summary, binding):
    sys.path.insert(0, str(ROOT/'code'))
    import common
    regenerated, validation = common.ref.retention_dataset()
    target = ROOT/'results/retention/targets.npz'
    with np.load(target, allow_pickle=False) as z:
        for k in ('curve', 'tangent', 'tangent_valid'):
            assert np.array_equal(z[k], regenerated[k].numpy())
        truth, direction, valid = (z[k].astype(float) for k in ('curve', 'tangent', 'tangent_valid'))
    fg = truth >= .5
    reports = []
    for reported in summary['retention_evaluated_at224']:
        fold, seed = reported['fold'], reported['seed']
        path = ROOT/f'results/retention/fold_{fold}_seed_{seed}.json'
        receipt = read(path.with_suffix('.complete.json'))
        assert receipt['binding_sha256'] == binding and receipt['final_sha256'] == reported['final_sha256']
        for x in receipt['files']:
            verify(x)
        record = read(path)
        assert record['metrics'] == reported and len(record['predictions']) == 256
        det = []
        for i, r in enumerate(record['predictions']):
            assert r['id'] == validation['records'][i]['id'] and r['ground_truth'] == validation['records'][i]['boxes']
            m = match(r['predictions'], r['ground_truth'])
            for k in ('tp', 'fp', 'fn', 'gt_count'):
                assert r[k] == m[k]
            det.append(m)
        with np.load(path.with_suffix('.npz'), allow_pickle=False) as z:
            assert str(z['binding_sha256'].item()) == binding and str(z['final_sha256'].item()) == reported['final_sha256']
            logits, tangent = z['curve_logits'].astype(float), z['tangent'].astype(float)
            assert logits.shape == truth.shape == (256, 1, 56, 56)
            assert tangent.shape == direction.shape == (256, 2, 56, 56)
            assert np.isfinite(logits).all() and np.isfinite(tangent).all()
            p = expit(logits)
            predicted = p >= .5
            tp, fp, fn = int((predicted & fg).sum()), int((predicted & ~fg).sum()), int((~predicted & fg).sum())
            bce = np.logaddexp(0., logits) - logits*truth
            cosine = np.clip((tangent*direction).sum(1, keepdims=True), -1, 1)
            metrics = dict(curve_pixel_f1=2*tp/max(1, 2*tp+fp+fn),
                           curve_soft_dice=2*(p*truth).sum()/max(1e-12, p.sum()+truth.sum()),
                           curve_balanced_bce=bce[fg].mean()+bce[~fg].mean(),
                           axial_mean_error_degrees=(.5*np.arccos(cosine)*180/np.pi*valid).sum()/max(1., valid.sum()),
                           detection_f1=pooled(det)['f1'])
        errors = {}
        for k, v in metrics.items():
            errors[k] = abs(v-reported[k])
            close(v, reported[k], atol=.001 if k == 'axial_mean_error_degrees' else 2e-6, rtol=1e-6)
        reports.append(dict(fold=fold, seed=seed, final_sha256=reported['final_sha256'], metrics=metrics,
                            absolute_errors=errors, evaluated_input_size=224))
    assert len(reports) == 9
    return reports


def write_json(path, value):
    assert not path.exists(), 'Audit output exists; retain it and explicitly review rather than overwrite'
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode())


def run():
    audit_binding = read(REVIEW/'audit_binding_v1.json')
    assert audit_binding['script_sha256'] == sha(__file__)
    assert audit_binding['training_binding_sha256'] == EXPECTED_BINDING
    exit_receipt = read(ROOT/'results/launcher_exit.json')
    assert exit_receipt['exit_code'] == 0, exit_receipt
    binding = ROOT/'results/binding.json'
    assert sha(binding) == EXPECTED_BINDING
    bound = transaction(binding)
    for x in bound['files'] + bound['dependencies']:
        verify(x)
    frozen = []
    for sub in ('code', 'snapshots', 'data'):
        frozen += [p for p in (ROOT/sub).rglob('*') if p.is_file()]
    frozen += [ROOT/p for p in ('protocol.json', '\u5b9e\u9a8c\u8bf4\u660e.md', 'review/\u540e\u7eed\u68c0\u67e5\u8bf4\u660e.md', 'review/preflight.json', 'review/source_gate.json')]
    assert sorted(str(p.relative_to(ROOT)) for p in frozen) == sorted(bound['frozen_file_set'])
    records = read(ROOT/'data/legacy39.json')['records']
    assert len(records) == 39 and sum(len(r['boxes']) for r in records) == 45 and len({r['group_id'] for r in records}) == 28
    for r in records:
        verify(dict(path=r['path'], sha256=r['sha256']))
    for group in {r['group_id'] for r in records}:
        assert len({r['fold'] for r in records if r['group_id'] == group}) == 1
    controls = read(ROOT/'data/control_references.json')
    training, executions = training_audit(records, controls, EXPECTED_BINDING)
    summary = read(ROOT/'results/summary.json')
    assert summary['binding_sha256'] == EXPECTED_BINDING and summary['formal_logical_updates'] == 5400
    assert executions == summary['actual_recorded_optimizer_executions']
    rows = read(ROOT/'results/oof_records.json')['records']
    row_check = cached_rows_audit(rows, records, EXPECTED_BINDING, controls)
    tables = metric_tables(rows, summary)
    retention = retention_audit(summary, EXPECTED_BINDING)
    # Chronology proves all nine new weights locked before committed inference.
    lock_time = read(ROOT/'results/all_finals_lock.json')['created_utc']
    transactions = list((ROOT/'results/runs').glob('fold_*/seed_*/evaluation/*.json'))
    case_times = [read(p)['created_utc'] for p in transactions if p.name not in ('records.json', 'complete.json')]
    assert len(case_times) == 117 and min(case_times) >= lock_time
    for name, table in tables.items():
        path = REVIEW/f'audited_{name}_metrics_v1.csv'
        assert not path.exists()
        with path.open('x', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    output = dict(status='PASS_LOCAL_NUMERIC_AUDIT', completed_utc=datetime.now(timezone.utc).isoformat(),
                  same_author=True, independent_P1_or_P2=False, script=entry(__file__),
                  training_binding_sha256=EXPECTED_BINDING, summary=entry(ROOT/'results/summary.json'),
                  checked_bound_files=len(SEEN), fixture=fixture(), training=training,
                  logical_updates=5400, actual_recorded_optimizer_executions=executions,
                  real_rows=row_check, metrics=tables, retention=retention,
                  all9_final_locks_before117_new_real_inferences=True,
                  scope=read(ROOT/'protocol.json')['scope'], optimizer_calls=0, cuda_calls=0,
                  tolerances=dict(native_decode_coordinate_atol=8e-5, retention_general_atol=2e-6,
                                  axial_degree_atol=.001, rationale='CPU NumPy float64 reduction versus original CUDA float32'))
    write_json(REVIEW/'numeric_audit_v1.json', output)
    print(json.dumps(dict(status=output['status'], new_models=9, real_rows=234, retention_models=9, updates=executions)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser();parser.add_argument('mode', choices=('fixture', 'run'));args = parser.parse_args()
    if args.mode == 'fixture':
        print(json.dumps(fixture()), flush=True)
    else:
        run()
