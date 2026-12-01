"""Post hoc, cached-only diagnostics. No training or official metric changes."""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import sys

sys.dont_write_bytecode = True
import numpy as np

ROOT = Path(__file__).absolute().parent.parent
REPLAY = ROOT.parent / "几何回放迁移对照_20261019"
BRIDGE = ROOT.parent / "形态到极光定位桥梁_20261018"
SEEDS = (26, 42, 2026)
INPUTS = {}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bind(path, expected=None):
    p = Path(path).absolute()
    h = sha(p)
    if expected is not None:
        assert h == expected, (str(p), h, expected)
    INPUTS[str(p)] = dict(path=str(p), sha256=h, bytes=p.stat().st_size)
    return p


def read(path, expected=None):
    return json.loads(bind(path, expected).read_text('utf-8'))


def save(path, value):
    p = ROOT / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8'))


def table(path, rows):
    assert rows
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (ROOT / path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                        for k, v in row.items()})


def boxes(pred):
    return np.asarray([[p[k] for k in ('x1', 'y1', 'x2', 'y2')] for p in pred], dtype=float).reshape(-1, 4)


def iou(a, b):
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    wh = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]))
    inter = wh.prod(-1)
    aa = np.maximum(0, a[:, 2:] - a[:, :2]).prod(-1)
    bb = np.maximum(0, b[:, 2:] - b[:, :2]).prod(-1)
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-15)


def cardinality(matrix, threshold=.5):
    """Independent maximum-cardinality bipartite matching by GT bitmask."""
    states = {0}
    for row in matrix:
        nxt = set(states)
        for mask in states:
            for g, value in enumerate(row):
                if value > threshold and not mask & (1 << g):
                    nxt.add(mask | (1 << g))
        states = nxt
    return max((m.bit_count() for m in states), default=0)


def metric(tp, npred, ngt=45):
    fp, fn = npred-tp, ngt-tp
    return dict(tp=int(tp), fp=int(fp), fn=int(fn),
                precision=tp/npred if npred else 0., recall=tp/ngt,
                f1=2*tp/(npred+ngt))


def nms(pred, threshold=.3):
    ordered = sorted(enumerate(pred), key=lambda t: (-t[1]['score'], t[0]))
    out = []
    for _, p in ordered:
        if p['x2'] <= p['x1'] or p['y2'] <= p['y1']:
            continue
        if not out or (iou(boxes([p]), boxes(out)) <= threshold).all():
            out.append(p)
    return out


def describe(vals):
    a = np.asarray(vals, dtype=float)
    assert a.size and np.isfinite(a).all()
    return dict(n=int(a.size), minimum=float(a.min()), q25=float(np.quantile(a, .25)),
                median=float(np.median(a)), q75=float(np.quantile(a, .75)), maximum=float(a.max()), mean=float(a.mean()))


def correction_matrix(pred, gt, which, width, height):
    a = boxes(pred)
    out = np.zeros((len(a), len(gt)))
    for g, target in enumerate(gt):
        pc, pw = (a[:, :2]+a[:, 2:])/2, a[:, 2:]-a[:, :2]
        gc, gw = (target[:2]+target[2:])/2, target[2:]-target[:2]
        c = np.tile(gc, (len(a), 1)) if which == 'center' else pc
        w = np.tile(gw, (len(a), 1)) if which == 'size' else pw
        corrected = np.concatenate((c-w/2, c+w/2), axis=1)
        corrected[:, [0, 2]] = corrected[:, [0, 2]].clip(0, width)
        corrected[:, [1, 3]] = corrected[:, [1, 3]].clip(0, height)
        out[:, g] = iou(corrected, [target])[:, 0]
    return out


def main():
    summary = read(REPLAY/'results/summary.json', '349d0b56a3ee939bdf9839e6c99d0125e12d7e1d4bafb5007e3397ec2090a484')
    read(REPLAY/'results/binding.json', '11d234a07cd50ec238531ea3616605b11868fc1489cbbba8e6db9f83ff5b06cf')
    manifest = read(REPLAY/'results/reproduction_manifest.json')
    old_signatures = {str(Path(x['path']).absolute()): x['sha256'] for x in manifest['files']}
    records = read(REPLAY/'results/oof_records.json')['records']
    legacy = read(REPLAY/'data/legacy39.json')['records']
    cache = read(REPLAY/'data/cache_manifest.json')['records']
    for p in [BRIDGE/'code/transfer_engine.py', BRIDGE/'snapshots/model.py', BRIDGE/'snapshots/losses.py',
              BRIDGE/'snapshots/synthetic.py', REPLAY/'protocol.json']:
        bind(p)
    assert len(records) == 234 and len(legacy) == 39 and sum(len(r['boxes']) for r in legacy) == 45
    replay = [r for r in records if r['arm'] == 'geometry_replay']
    assert len(replay) == 117
    for r in records:
        raw = r['top10_candidates_before_threshold_and_nms_native']
        kept = nms(raw)
        actual = [p for p in kept if p['score'] >= .3]
        assert len(actual) == len(r['predictions_native'])
        assert np.allclose(boxes(actual), boxes(r['predictions_native']), atol=1e-6, rtol=0)
        assert np.allclose([p['score'] for p in actual], [p['score'] for p in r['predictions_native']], atol=1e-8, rtol=0)
        gt = np.asarray(r['ground_truth_boxes_native'])
        matrix = iou(boxes(actual), gt)
        assert cardinality(matrix) == r['tp']
        r['_kept'] = kept
        r['_kept_iou'] = iou(boxes(kept), gt)
    print('PASS: independently reconstructed all 234 official prediction lists and TP/FP/FN', flush=True)

    output = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                  scope=summary['scope'], optimizer_updates=0, new_inference=0,
                  official_threshold=.3, official_strict_iou=.5, primary_metrics_unchanged=True,
                  threshold_scans='Retrospective diagnostics on cached top-10 proposals only; not new validated performance or a selected threshold.',
                  oracle_warning='GT-dependent center/size interventions are unattainable diagnostic upper bounds, not deployable predictions. Native clipped-box centers are used.',
                  audit='Same author local recomputation, not independent reviewer acceptance.')
    official = [m for m in summary['seed_metrics'] if m['arm']=='geometry_replay']
    target = []
    for m in official:
        needed = next(t for t in range(46) if 2*t/(t+m['fp']+45) >= .7)
        target.append(dict(seed=m['seed'], **{k:m[k] for k in ('tp','fp','fn','precision','recall','f1')},
                           minimum_tp_for_70_at_current_fp=needed, additional_tp=needed-m['tp'],
                           f1_if_all_current_fp_removed=2*m['tp']/(m['tp']+45)))
    output['target_70_arithmetic'] = target
    output['mean_official'] = {k:float(np.mean([m[k] for m in official])) for k in ('precision','recall','f1')}
    table('results/target_70.csv', target)

    thresholds = sorted(set([0., .3, 1.] + [p['score'] for r in replay for p in r['_kept']]))
    scans = []
    for t in thresholds:
        for seed in SEEDS:
            rows = [r for r in replay if r['seed']==seed]
            total_tp = total_pred = 0
            for r in rows:
                keep = np.asarray([p['score'] >= t for p in r['_kept']], dtype=bool)
                total_tp += cardinality(r['_kept_iou'][keep])
                total_pred += int(keep.sum())
            scans.append(dict(threshold=t, seed=seed, **metric(total_tp, total_pred)))
    best_mean_t = max(thresholds, key=lambda t: np.mean([m['f1'] for m in scans if m['threshold']==t]))
    output['posthoc_best_shared_threshold'] = dict(threshold=best_mean_t,
        seed_metrics=[m for m in scans if m['threshold']==best_mean_t],
        mean_f1=float(np.mean([m['f1'] for m in scans if m['threshold']==best_mean_t])),
        evaluated_thresholds=len(thresholds), adopted=False)
    output['posthoc_best_individual_thresholds'] = [max([m for m in scans if m['seed']==seed], key=lambda m:m['f1']) for seed in SEEDS]
    table('results/posthoc_threshold_scan.csv', scans)
    print('PASS: exhaustive cached scalar-threshold diagnostics', output['posthoc_best_shared_threshold'], flush=True)

    iou_scan, oracle, fold_table, gt_rows, fp_rows = [], [], [], [], []
    for seed in SEEDS:
        rows = [r for r in replay if r['seed']==seed]
        for t in (.1,.2,.3,.4,.5,.6,.7,.8,.9):
            iou_scan.append(dict(seed=seed, strict_iou=t, **metric(sum(cardinality(iou(boxes(r['predictions_native']),r['ground_truth_boxes_native']),t) for r in rows), sum(len(r['predictions_native']) for r in rows))))
        for mode in ('official_predictions','raw_top10'):
            for correction in ('none','size','center'):
                tp = npred = 0
                for r in rows:
                    pred = r['predictions_native'] if mode=='official_predictions' else r['top10_candidates_before_threshold_and_nms_native']
                    gt = np.asarray(r['ground_truth_boxes_native'])
                    mat = iou(boxes(pred),gt) if correction=='none' else correction_matrix(pred,gt,correction,r['width'],r['height'])
                    tp += cardinality(mat)
                    npred += len(pred)
                oracle.append(dict(seed=seed, proposal_scope=mode, gt_dependent_correction=correction, **metric(tp,npred)))
        for fold in range(3):
            rr = [r for r in rows if r['fold']==fold]
            fold_table.append(dict(seed=seed,fold=fold,images=len(rr),**metric(sum(r['tp'] for r in rr),sum(len(r['predictions_native']) for r in rr),15)))
        for r in rows:
            gt = np.asarray(r['ground_truth_boxes_native'])
            raw = r['top10_candidates_before_threshold_and_nms_native']
            aa = boxes(raw)
            mat = iou(aa,gt)
            old = next(o for o in records if o['arm']=='ordinary_control_reused' and o['id']==r['id'] and o['seed']==seed)
            matched = {x['gt_index'] for x in r['matches']}
            old_matched = {x['gt_index'] for x in old['matches']}
            npz_path = Path(r['center_heatmap'])
            bind(npz_path, old_signatures[str(npz_path.absolute())])
            with np.load(npz_path,allow_pickle=False) as z:
                curve = 1/(1+np.exp(-np.clip(z['curve_logits'][0],-80,80)))
                center = z['center_probability']
            for g, box in enumerate(gt):
                best = int(np.argmax(mat[:,g]))
                p = aa[best]
                wh = box[2:]-box[:2]
                pc,gc = (p[:2]+p[2:])/2,(box[:2]+box[2:])/2
                good_indices = np.flatnonzero(mat[:,g]>.5)
                is_tp = g in matched
                cause = 'TP' if is_tp else ('good_box_below_threshold' if len(good_indices) and max(raw[i]['score'] for i in good_indices)<.3 else 'NMS_or_matching' if len(good_indices) else 'no_good_box_in_top10')
                scaled = wh * np.asarray([224/r['width'],224/r['height']])
                x1,y1,x2,y2 = box*np.asarray([56/r['width'],56/r['height']]*2)
                yy,xx = np.mgrid[:56,:56]
                region = (xx+.5>=x1)&(xx+.5<x2)&(yy+.5>=y1)&(yy+.5<y2)
                assert region.any()
                gt_rows.append(dict(id=r['id'],date=r['group_id'],fold=r['fold'],seed=seed,gt_index=g,
                    image_path=r['image_path'],gt_box=box.tolist(),is_tp=int(is_tp),old_is_tp=int(g in old_matched),
                    transition=('retained' if g in old_matched else 'gained') if is_tp else ('lost' if g in old_matched else 'still_missed'),
                    cause=cause, width224=scaled[0],height224=scaled[1],sqrt_area224=float(np.sqrt(scaled.prod())),
                    best_raw_iou=float(mat[best,g]),best_raw_score=raw[best]['score'],best_raw_box=p.tolist(),
                    best_raw_center_dx_relative=float((pc[0]-gc[0])/wh[0]),best_raw_center_dy_relative=float((pc[1]-gc[1])/wh[1]),
                    best_raw_width_ratio=float((p[2]-p[0])/wh[0]),best_raw_height_ratio=float((p[3]-p[1])/wh[1]),
                    any_raw_center_inside_gt=bool(np.logical_and(((aa[:,:2]+aa[:,2:])/2>=box[:2]).all(1), ((aa[:,:2]+aa[:,2:])/2<=box[2:]).all(1)).any()),
                    curve_mean_inside_gt=float(curve[region].mean()),curve_max_inside_gt=float(curve[region].max()),
                    center_max_inside_gt=float(center[region].max())))
            for i in r['fp_prediction_indices']:
                pred = r['predictions_native'][i]
                v = iou(boxes([pred]),gt)[0]
                fp_rows.append(dict(id=r['id'],fold=r['fold'],seed=seed,prediction_index=i,score=pred['score'],max_iou=float(v.max()),nearest_gt_index=int(v.argmax())))
    table('results/iou_diagnostic_scan.csv',iou_scan)
    table('results/gt_oracle_diagnostics.csv',oracle)
    table('results/fold_metrics.csv',fold_table)
    table('results/per_gt_diagnostics.csv',gt_rows)
    table('results/fp_diagnostics.csv',fp_rows)
    output['iou_diagnostic_scan'] = iou_scan
    output['gt_oracles'] = oracle
    output['fold_metrics'] = fold_table
    output['fn_categories'] = [dict(seed=s,counts=dict(Counter(r['cause'] for r in gt_rows if r['seed']==s))) for s in SEEDS]
    output['paired_gt_transitions'] = [dict(seed=s,counts=dict(Counter(r['transition'] for r in gt_rows if r['seed']==s))) for s in SEEDS]
    hard = []
    for r in legacy:
        for g, box in enumerate(r['boxes']):
            rr=[x for x in gt_rows if x['id']==r['id'] and x['gt_index']==g]
            assert len(rr)==3
            hard.append(dict(id=r['id'],date=r['date'],fold=r['fold'],gt_index=g,detected_seeds=sum(x['is_tp'] for x in rr),
                width224=rr[0]['width224'],height224=rr[0]['height224'],sqrt_area224=rr[0]['sqrt_area224'],
                median_best_raw_iou=float(np.median([x['best_raw_iou'] for x in rr])),
                median_center_score=float(np.median([x['center_max_inside_gt'] for x in rr])),
                median_curve_score=float(np.median([x['curve_mean_inside_gt'] for x in rr]))))
    table('results/unique_gt_stability.csv',hard)
    output['gt_stability'] = dict(Counter(str(r['detected_seeds']) for r in hard))
    output['fold_size_eda'] = [dict(fold=f,images=sum(r['fold']==f for r in legacy),date_groups=len({r['date'] for r in legacy if r['fold']==f}),
        sqrt_area224=describe([x['sqrt_area224'] for x in hard if x['fold']==f]),
        width224=describe([x['width224'] for x in hard if x['fold']==f]),
        height224=describe([x['height224'] for x in hard if x['fold']==f])) for f in range(3)]
    output['fp_iou_eda'] = dict(n=len(fp_rows),iou_gt_01=sum(x['max_iou']>.1 for x in fp_rows),iou_gt_03=sum(x['max_iou']>.3 for x in fp_rows),
                               max_iou=describe([x['max_iou'] for x in fp_rows]))
    output['curve_activation_NOT_curve_accuracy'] = [dict(cause=c,curve_mean_inside_gt=describe([x['curve_mean_inside_gt'] for x in gt_rows if x['cause']==c]),
        center_max_inside_gt=describe([x['center_max_inside_gt'] for x in gt_rows if x['cause']==c])) for c in sorted({x['cause'] for x in gt_rows})]
    print('PASS: fold, GT pairing, localization/center oracles, real auxiliary-head activation',flush=True)

    synth=[]
    synthetic_images=0
    for index,item in enumerate(cache):
        p=bind(item['path'],item['sha256'])
        with np.load(p,allow_pickle=False) as z:
            meta=json.loads(str(z['metadata'].item()))
        assert meta['step']==item['step'] and meta['seed']==item['seed']
        synthetic_images+=len(meta['sample_metadata'])
        for si,sample in enumerate(meta['sample_metadata']):
            for obj in sample['instances']:
                if obj['is_target']:
                    x1,y1,x2,y2=obj['visible_box']
                    synth.append(dict(seed=item['seed'],step=item['step'],sample=si,instance=obj['id'],family=obj['family'],width224=x2-x1,height224=y2-y1,
                        sqrt_area224=math.sqrt((x2-x1)*(y2-y1)),visible_turn_radians=obj['visible_turn_radians']))
    assert synthetic_images==3600
    table('results/synthetic_target_sizes.csv',synth)
    output['scale_comparison'] = dict(real_unique_boxes=45,synthetic_images=synthetic_images,synthetic_target_boxes=len(synth),
        real={k:describe([x[k] for x in hard]) for k in ('width224','height224','sqrt_area224')},
        synthetic={k:describe([x[k] for x in synth]) for k in ('width224','height224','sqrt_area224')},
        caveat='Replay used all-curve/direction auxiliary supervision only, not these target detection boxes. This compares geometric footprint/data support; source-pretraining scale requires its separate manifest.')
    print('PASS: synthetic training metadata inspected, images',synthetic_images,'target boxes',len(synth),flush=True)

    import torch
    histories=[]
    for final in summary['finals']:
        p=bind(final['path'],final['sha256'])
        ck=torch.load(p,map_location='cpu',weights_only=False)
        assert ck['completed_optimizer_steps']==600 and len(ck['history'])==600
        assert [x['step'] for x in ck['history']]==list(range(1,601))
        for label,hh in [('first100',ck['history'][:100]),('last100',ck['history'][-100:])]:
            histories.append(dict(fold=final['fold'],seed=final['seed'],window=label,
                real_detection_loss=float(np.mean([h['real_detection_loss'] for h in hh])),
                center_loss=float(np.mean([h['center'] for h in hh])),
                width_height_mae_input_pixels=float(np.mean([h['wh'] for h in hh])*224),
                aux_curve_loss=float(np.mean([h['aux_curve'] for h in hh])),
                aux_axial_loss=float(np.mean([h['aux_axial'] for h in hh])),
                repeated_real_images=len(set(i for h in ck['history'] for i in h['sample_ids']))))
        del ck
    table('results/training_windows.csv',histories)
    output['training_windows'] = histories
    output['historical_G0_context'] = read(BRIDGE/'results/legacy39_cv/summary.json').get('seed_metrics',None)
    # Self-contained finite-value and denominator checks; no independent-review claim.
    assert len(gt_rows)==135 and len(hard)==45 and len(oracle)==18 and len(histories)==18
    assert sum(x['is_tp'] for x in gt_rows)==64
    output['local_checks'] = dict(reconstructed_official_rows=234,unique_gt_boxes=45,gt_seed_rows=135,
        formal_checkpoint_histories=9,cache_batches=1800,optimizer_updates=0,finite_json=True,
        official_tp_sum=64,limitations='Threshold and GT-oracle analyses are hindsight diagnostics. All official decisions/metrics remain frozen.')
    save('results/analysis.json',output)
    bind(Path(__file__))
    save('review/input_manifest.json',dict(created_utc=output['created_utc'],files=list(INPUTS.values()),count=len(INPUTS),new_optimizer_updates=0))
    print(json.dumps({k:output[k] for k in ('mean_official','gt_stability','fn_categories','paired_gt_transitions','scale_comparison')},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
