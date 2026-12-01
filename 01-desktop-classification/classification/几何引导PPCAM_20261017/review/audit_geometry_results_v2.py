"""Independent CPU-only, read-only P2 audit. Writes only its own review JSON.

No inference, training, source repair or result mutation. Uses scipy connected
components and a separate exact rational assignment enumerator for localization.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
from fractions import Fraction
import gc
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import sys
import traceback

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
MAPS = ('M0_SAF_only', 'M1_SA_x_SAF', 'M2_PSA_only', 'M3_PSA_x_SAF')
NAMES = ('source', 'baseline_final', 'geometry_final')
GATES = ('ungated', 'classifier_gated')
COUNTS = {'checks': 0, 'finite_array_values': 0, 'strict_cpu_loads': 0,
          'images_rehashed': 0, 'map_reconstructions': 0, 'assignments_recomputed': 0}
ERRORS = []
ARTIFACTS = {}
DETAIL = {}


def sha(p):
    d = hashlib.sha256()
    with Path(p).open('rb') as f:
        while b := f.read(1024 * 1024):
            d.update(b)
    return d.hexdigest()


def read(p):
    p = Path(p)
    value = json.loads(p.read_text(encoding='utf-8-sig'))
    ARTIFACTS[str(p)] = sha(p)
    finite(value, str(p))
    return value


def rows(p):
    p = Path(p)
    ARTIFACTS[str(p)] = sha(p)
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check(ok, label):
    COUNTS['checks'] += 1
    if not bool(ok):
        ERRORS.append(label)


def close(a, b, label, atol=1e-10, rtol=1e-8):
    check(np.allclose(a, b, atol=atol, rtol=rtol), label)


def finite(value, label):
    if isinstance(value, dict):
        for k, v in value.items(): finite(v, label + '.' + str(k))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value): finite(v, label + '[' + str(i) + ']')
    elif isinstance(value, (float, np.floating)):
        check(math.isfinite(float(value)), 'finite ' + label)
    elif isinstance(value, np.ndarray):
        check(np.isfinite(value).all(), 'finite array ' + label)
        COUNTS['finite_array_values'] += value.size


def cid(path):
    return hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()[:16]


def state_sha(state):
    d = hashlib.sha256()
    for key in sorted(state):
        t = state[key].detach().cpu().contiguous()
        d.update(key.encode()); d.update(str(t.dtype).encode('ascii'))
        d.update(str(tuple(t.shape)).encode('ascii')); d.update(t.numpy().tobytes())
    return d.hexdigest()


def derived(seed, epoch, path):
    return int.from_bytes(hashlib.sha256(f'{seed}|{epoch}|{path}'.encode()).digest()[:8], 'big') % (2 ** 63)


def classification(records):
    matrix = np.zeros((2, 2), dtype=np.int64)
    for r in records: matrix[int(r['label']), int(r['pred_cls'])] += 1
    tp, fp, fn = int(matrix[1, 1]), int(matrix[0, 1]), int(matrix[1, 0])
    p = tp / (tp + fp) if tp + fp else 0.
    r = tp / (tp + fn) if tp + fn else 0.
    return {'image_count': len(records), 'correct_count': int(matrix.trace()),
        'accuracy': int(matrix.trace()) / len(records), 'vortex_precision': p,
        'vortex_recall': r, 'vortex_f1': 2*p*r/(p+r) if p+r else 0.,
        'confusion_matrix': matrix.tolist(), 'negative_image_count': int(matrix[0].sum()),
        'negative_false_positive_count': fp, 'negative_classifier_fpr': fp / int(matrix[0].sum())}


def metrics(tp, npred, ngt):
    p, r = tp/npred if npred else 0., tp/ngt if ngt else 0.
    return dict(tp=tp, fp=npred-tp, fn=ngt-tp, prediction_count=npred, gt_count=ngt,
                precision=p, recall=r, f1=2*p*r/(p+r) if p+r else 0.)


def iou(a, b):
    a, b = [Fraction(str(float(x))) for x in a], [Fraction(str(float(x))) for x in b]
    intersection = max(Fraction(0), min(a[2], b[2])-max(a[0], b[0])) * max(Fraction(0), min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union else Fraction(0)


def components(array):
    labels, count = ndimage.label(array >= .2, structure=np.ones((3, 3), dtype=np.uint8))
    result = []
    for k, slices in enumerate(ndimage.find_objects(labels), 1):
        yy, xx = slices
        box = [float(xx.start), float(yy.start), float(xx.stop), float(yy.stop)]
        area = int(np.count_nonzero(labels[slices] == k))
        result.append((box, area))
    return sorted(result, key=lambda x: tuple(x[0]))


def assignment(predictions, gt):
    edges = [[(i, iou(p['box'], b)) for i, p in enumerate(predictions)
              if iou(p['box'], b) > Fraction(1, 2)] for b in gt]
    best, best_key = (), None
    # At most a few GT boxes per image; exact independent enumeration is cheap.
    for options in itertools.product(*[[None] + e for e in edges]):
        indices = [x[0] for x in options if x is not None]
        if len(set(indices)) != len(indices): continue
        chosen = [(j, x[0], x[1]) for j, x in enumerate(options) if x is not None]
        tie = tuple(sorted(tuple(Fraction(str(float(v))) for v in predictions[i]['box']) +
                           (j, int(predictions[i]['component_id'])) for j, i, _ in chosen))
        key = (-len(chosen), -sum((v for _, _, v in chosen), Fraction(0)), tie)
        if best_key is None or key < best_key: best, best_key = chosen, key
    return best


def audit_training():
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, str(ROOT / 'code'))
    import geometry_model
    config, binding = read(ROOT / 'config.json'), read(ROOT / 'results' / 'binding.json')
    check(len(binding['source_sha256']) == 62, '62 frozen source/input hashes')
    for p, expected in binding['source_sha256'].items(): check(sha(p) == expected, 'bound source ' + p)
    check(sha(ROOT / 'review' / 'p1_acceptance.json') == binding['p1_sha256'], 'P1 signature')
    check(sha(config['source_checkpoint']) == binding['source_checkpoint_sha256'] == config['source_checkpoint_sha256'], 'source checkpoint SHA')
    data = rows(ROOT / 'results' / 'input_manifest.csv')
    for row in data:
        row['class_id'], row['size_bytes'] = int(row['class_id']), int(row['size_bytes'])
        path = Path(row['absolute_path'])
        check(path.stat().st_size == row['size_bytes'], 'data bytes ' + row['relative_path'])
        check(sha(path) == row['sha256'], 'data SHA ' + row['relative_path'])
        COUNTS['images_rehashed'] += 1
    serialized = [{k: row[k] for k in ('split','class_id','relative_path','size_bytes','sha256')} for row in data]
    digest = hashlib.sha256(json.dumps(serialized, sort_keys=True).encode()).hexdigest()
    check(digest == binding['data_sha256'] == config['expected_data_sha256'], '5475 data digest')
    check(len(data) == 5475 and len({r['absolute_path'] for r in data}) == 5475, 'data count uniqueness')
    train = sorted([r for r in data if r['split'] == 'train'], key=lambda r:r['relative_path'])
    val = {r['absolute_path']:r for r in data if r['split'] == 'val'}
    check(len(train) == 4380 and len(val) == 1095, 'existing split coverage')
    old = read(PROJECT / '补充实验_任务1_2_4_5' / 'protocol.json')
    data_root = Path(old['classification_data_root']).resolve()
    exts = {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}
    actual = {str(p.resolve()) for split in ('train','val') for p in (data_root/split).rglob('*') if p.is_file() and p.suffix.lower() in exts}
    check(actual == {r['absolute_path'] for r in data}, 'no added or removed input images')
    for row in data:
        check(str((data_root / row['relative_path']).resolve()) == row['absolute_path'], 'data relative binding ' + row['relative_path'])
    model = geometry_model.build_model(config['source_checkpoint'], 'baseline', config['seed'], 'cpu')
    initial_sha = state_sha(model.state_dict()); del model; gc.collect()
    histories = {}; checkpoint_details = []
    for arm in ('baseline', 'geometry'):
        directory = ROOT / 'results' / 'training' / arm
        status, init = read(directory/'run_status.json'), read(directory/'initialization.json')
        check(status['status'] == 'completed' and status['completed_epoch'] == 12, arm+' completed12')
        check(init['initial_state_sha256'] == initial_sha, arm+' exact paired initialization')
        check(init['source_checkpoint_sha256'] == config['source_checkpoint_sha256'] and init['initial_classification']['correct'] == 885, arm+' initial oracle')
        hist = rows(directory/'epoch_metrics.csv'); histories[arm] = hist
        check([int(h['epoch']) for h in hist] == list(range(1,13)), arm+' history all12')
        best_correct, best_epoch = 885, 0
        for h in hist:
            ep = int(h['epoch'])
            for key, value in h.items():
                if key not in ('arm','sample_order_sha256','augmentation_schedule_sha256'): check(math.isfinite(float(value)), arm+' finite history '+key)
            check(int(h['train_samples']) == 4380 and int(h['val_samples']) == 1095, arm+' samples '+str(ep))
            order = list(range(4380)); random.Random(derived(config['seed'],ep,'__order__')).shuffle(order)
            order_sha = hashlib.sha256('\n'.join(train[i]['relative_path'] for i in order).encode()).hexdigest()
            aug_sha = hashlib.sha256('\n'.join(str(derived(config['seed'],ep,r['relative_path'])) for r in train).encode()).hexdigest()
            check(h['sample_order_sha256'] == order_sha and h['augmentation_schedule_sha256'] == aug_sha, arm+' exact order/augmentation '+str(ep))
            lr = config['minimum_lr'] + (config['lr']-config['minimum_lr'])*(1+math.cos(math.pi*(ep-1)/12))/2
            close(float(h['used_lr']),lr,arm+' cosine lr '+str(ep),atol=1e-16,rtol=1e-12)
            strength = min(.5, max(0., .25*(ep-1))) if arm == 'geometry' else 0.
            close(float(h['geometry_strength']),strength,arm+' strength '+str(ep))
            if int(h['val_correct']) > best_correct: best_correct, best_epoch = int(h['val_correct']), ep
            check(int(h['best_epoch']) == best_epoch, arm+' class-only best '+str(ep))
        check(int(status['best_epoch']) == best_epoch, arm+' selected best epoch')
        for kind in ('best','final'):
            path = directory/(kind+'.pt'); expected = status[kind+'_checkpoint_sha256']
            check(sha(path) == expected, arm+' '+kind+' saved SHA')
            loaded, payload = geometry_model.load_checkpoint(path,'cpu'); COUNTS['strict_cpu_loads'] += 1
            check(payload['config'] == config and payload['identity']['binding'] == binding,arm+' '+kind+' identity')
            check(payload['arm'] == arm and payload['epoch'] == (12 if kind == 'final' else best_epoch), arm+' '+kind+' epoch')
            check(payload['metadata']['initial_state_sha256'] == initial_sha,arm+' '+kind+' init metadata')
            check(payload['metadata']['source_sha256'] == binding['source_sha256'] and payload['metadata']['data_sha256'] == digest,arm+' '+kind+' provenance')
            check(status[kind]['strict_reload'] is True and status[kind]['samples'] == 1095, arm+' '+kind+' strict recorded')
            close(float(loaded.geometry_strength), payload['metadata']['geometry_strength'], arm+' '+kind+' strength restore')
            for key,t in payload['model'].items(): check(bool(torch.isfinite(t).all()),arm+' '+kind+' finite tensor '+key)
            preds = rows(directory/(kind+'_predictions.csv'))
            check(len(preds) == 1095 and len({r['relative_path'] for r in preds}) == 1095, arm+' '+kind+' prediction coverage')
            rec = []
            for r in preds:
                path_name = str((data_root / r['relative_path']).resolve())
                check(path_name in val and r['sha256'] == val[path_name]['sha256'] and int(r['true_id']) == val[path_name]['class_id'],arm+' '+kind+' prediction input')
                logits=np.array([float(r['logit_0']),float(r['logit_1'])]); probs=np.exp(logits-logits.max());probs/=probs.sum()
                close([float(r['probability_0']),float(r['probability_1'])],probs,arm+' '+kind+' softmax',atol=2e-7,rtol=2e-6)
                check(int(r['predicted_id']) == int(logits.argmax()),arm+' '+kind+' argmax')
                rec.append(dict(label=int(r['true_id']),pred_cls=int(r['predicted_id'])))
            recalculated = classification(rec)
            for a,b in [('correct_count','correct'),('accuracy','accuracy'),('vortex_f1','f1'),('confusion_matrix','confusion_matrix')]: close(recalculated[a],status[kind][b],arm+' '+kind+' metric '+a)
            checkpoint_details.append(dict(arm=arm,kind=kind,epoch=payload['epoch'],sha256=expected,state_sha256=state_sha(payload['model']),strength=loaded.geometry_strength,classification=recalculated))
            if arm == 'geometry' and kind == 'best': check(payload['epoch'] == 0 and loaded.geometry_strength == 0 and state_sha(payload['model']) == initial_sha,'geometry best exactly initial state/strength0')
            del loaded,payload;gc.collect()
    for left,right in zip(histories['baseline'],histories['geometry']):
        for k in ('epoch','train_samples','val_samples','sample_order_sha256','augmentation_schedule_sha256','used_lr'):
            check(left[k] == right[k], 'paired epoch '+left['epoch']+' '+k)
    DETAIL['training'] = dict(data_sha256=digest, source_count=62, paired_initial_state_sha256=initial_sha, checkpoints=checkpoint_details, primary='final epoch12; best is secondary classification-only')
    return config,binding,data,val


def compare_fields(actual, expected, label):
    for key,value in expected.items():
        if isinstance(value,(int,float,list)): close(actual[key],value,label+' '+key)
        else: check(actual[key] == value,label+' '+key)


def csv_numbers(row):
    out = {}
    for k,v in row.items():
        if v == '': out[k] = None
        elif v.startswith('['): out[k] = json.loads(v)
        else:
            try: out[k] = float(v)
            except ValueError: out[k] = v
    return out


def audit_evaluation(config,binding,data,val):
    import torch
    output = ROOT/'results'/'evaluation'
    manifest = read(output/'input_manifest.json')
    groups = {g:{r['id']:r for r in manifest if r['group']==g} for g in ('classification','localization','strong_arc_negatives')}
    check([len(groups[g]) for g in groups] == [1095,39,40], 'evaluation input coverage')
    check(len(manifest) == 1174 and sum(len(r['boxes']) for r in groups['localization'].values()) == 45,'evaluation manifest totals')
    for r in manifest:
        check(r['id'] == cid(r['path']) and sha(r['path']) == r['sha256'] and Path(r['path']).stat().st_size == r['bytes'],'evaluation input signature '+r['id'])
        if r['group'] == 'classification': check(r['path'] in val and r['label'] == val[r['path']]['class_id'] and r['sha256'] == val[r['path']]['sha256'], 'evaluation vs trained validation '+r['id'])
    negatives = rows(PROJECT/'补充实验_任务1_2_4_5'/'labels'/'strong_arc_negatives.csv')
    check({r['path'] for r in negatives} == {r['path'] for r in groups['strong_arc_negatives'].values()}, 'exact frozen40 negatives')
    gt_file = PROJECT/'data'/'Aurora'/'box.txt'
    gt_raw = {}
    for line in gt_file.read_text(encoding='utf-8-sig').splitlines():
        parts=line.split()
        if parts: gt_raw[parts[0]] = [list(map(float,parts[i:i+4])) for i in range(1,len(parts),4)]
    check(set(gt_raw) == {Path(r['path']).name for r in groups['localization'].values()}, 'GT source exact39')
    for r in groups['localization'].values(): check(r['boxes'] == gt_raw[Path(r['path']).name], 'GT raw coordinates '+r['id'])
    protocol=read(output/'protocol.json')
    check(protocol['primary'] == list(NAMES) and protocol['classification_count']==1095 and protocol['localization_box_count']==45,'protocol counts/primary')
    p=protocol['protocol']
    check(p['class_index']==1 and p['heatmap_threshold']==.2 and p['iou_threshold']==.5 and p['iou_comparison']=='>' and p['connectivity']==8 and p['minimum_component_area']==1,'fixed protocol')
    check(protocol['config_sha256'] == sha(ROOT/'config.json'),'protocol config binding')
    definitions=read(output/'checkpoint_definitions.json'); expected_paths={'source':config['source_checkpoint'],**{a+'_final':str(ROOT/'results'/'training'/a/'final.pt') for a in ('baseline','geometry')}}
    check([r['name'] for r in definitions]==list(NAMES),'three primary weights')
    for r in definitions: check(r['path']==expected_paths[r['name']] and r['epoch']==(96 if r['name']=='source' else 12),'fixed checkpoint definition '+r['name'])
    classes=[]; pooled=[]; negsumm=[]; reference_priors={}
    for name in NAMES:
        directory=output/name/'classification'; identity=read(directory/'identity.json')
        check(identity['name']==name and identity['checkpoint']==expected_paths[name] and identity['checkpoint_sha256']==sha(expected_paths[name]),name+' classification checkpoint')
        check(identity['protocol']==p and identity['source_signatures']==binding['source_sha256'] and identity['input_manifest_sha256']==sha(output/'input_manifest.json'),name+' classification identity')
        records=read(directory/'predictions.json'); check(len(records)==1095 and {r['id'] for r in records}==set(groups['classification']),name+' classification coverage')
        for r in records:
            source=groups['classification'][r['id']]
            check(r['path']==source['path'] and int(r['label'])==source['label'],name+' classification original '+r['id'])
            logits=np.asarray(r['logits']); probs=np.exp(logits-logits.max());probs/=probs.sum()
            close(r['probabilities'],probs,name+' probability '+r['id'],atol=2e-7,rtol=2e-6)
            check(r['pred_cls']==int(logits.argmax()) and r['correct']==int(r['pred_cls']==r['label']),name+' decision '+r['id'])
            close(r['vortex_probability'],r['probabilities'][1],name+' vortex prob '+r['id'])
        result=classification(records); compare_fields(read(directory/'summary.json'),result,name+' classification summary')
        saved=rows(directory/'per_image.csv');check(len(saved)==1095 and {r['id'] for r in saved}=={r['id'] for r in records},name+' classification CSV coverage')
        byid={r['id']:r for r in records}
        for r in saved:
            for key in ('pred_cls','label','correct','vortex_probability'): close(float(r[key]),byid[r['id']][key],name+' class CSV '+key)
        check(result['correct_count']==next(r['expected_correct'] for r in definitions if r['name']==name),name+' strict classification oracle')
        classes.append(dict(name=name,**result))
    for name,group in [(n,g) for n in NAMES for g in ('localization','strong_arc_negatives')]+[('geometry_prior_off','localization')]:
        directory=output/name/group; identity=read(directory/'identity.json'); records=groups[group]
        check(identity['protocol']==p and identity['source_signatures']==binding['source_sha256'],name+' '+group+' identity')
        actual_name='geometry_final' if name=='geometry_prior_off' else name
        check(identity['checkpoint_sha256']==sha(expected_paths[actual_name]),name+' '+group+' weight SHA')
        check(identity['runtime_geometry_strength']==(.5 if name=='geometry_final' else 0.),name+' runtime geometry strength')
        meta_files=list((directory/'cache').glob('*.json'));npz_files=list((directory/'cache').glob('*.npz'))
        check({x.stem for x in meta_files}==set(records) and {x.stem for x in npz_files}==set(records),name+' '+group+' cache coverage')
        per=rows(directory/'per_image.csv'); byrow={(r['id'],r['map'],r['gate']):r for r in per}
        check(len(byrow)==len(per)==len(records)*8,name+' '+group+' per-image keys')
        detail=read(directory/'boxes_and_matches.json'); detailed={(r['id'],r['map']):r for r in detail}
        check(len(detailed)==len(detail)==len(records)*4,name+' '+group+' box detail keys')
        recomputed=[]
        for identifier,source in records.items():
            meta=read(directory/'cache'/(identifier+'.json')); npz=directory/'cache'/(identifier+'.npz')
            check(sha(npz)==meta['npz_sha256'],name+' NPZ SHA '+identifier);ARTIFACTS[str(npz)]=meta['npz_sha256']
            check(meta['id']==identifier and meta['input_sha256']==source['sha256'] and meta['path']==source['path'],name+' cache source '+identifier)
            with Image.open(source['path']) as im: original=list(im.size)
            check(meta['original_size']==original and meta['evaluation_size']==[440,440] and meta['selected_class']==1,name+' source dimensions/class '+identifier)
            gt=[[b[0]*440/original[0],b[1]*440/original[1],b[2]*440/original[0],b[3]*440/original[1]] for b in (source['boxes'] or [])]
            close(np.asarray(meta['gt_boxes']).reshape(-1,4),np.asarray(gt).reshape(-1,4),name+' scaled GT '+identifier,atol=1e-10)
            logit=np.asarray(meta['logits']);prob=np.exp(logit-logit.max());prob/=prob.sum()
            check(meta['pred_cls']==int(logit.argmax()),name+' loc argmax '+identifier);close(meta['vortex_probability'],prob[1],name+' loc probability '+identifier,atol=2e-7,rtol=2e-6)
            with np.load(npz,allow_pickle=False) as z: arrays={k:z[k] for k in z.files}
            check(set(arrays)=={x+m for x in ('native__','resized__','normalized__') for m in MAPS}|{'geometry_full','geometry_targets','geometry_pred'},name+' cache array keys '+identifier)
            for k,a in arrays.items():
                finite(a,name+' '+identifier+' '+k)
                side=440 if k.startswith(('resized__','normalized__')) or k=='geometry_full' else 20
                check(a.shape==((5,side,side) if k.startswith('geometry_') else (side,side)),name+' shape '+k)
            for k in ('geometry_targets','geometry_full'):
                if name=='source':reference_priors[(group,identifier,k)]=arrays[k].copy()
                else:check(np.array_equal(arrays[k],reference_priors[(group,identifier,k)]),name+' same deterministic prior '+identifier+' '+k)
            close(arrays['native__M3_PSA_x_SAF'],arrays['native__M2_PSA_only']*arrays['native__M0_SAF_only'],name+' native fusion algebra '+identifier,atol=3e-8,rtol=2e-6)
            for mapname in MAPS:
                native=arrays['native__'+mapname];resized=arrays['resized__'+mapname];normalized=arrays['normalized__'+mapname]
                expected=torch.nn.functional.interpolate(torch.from_numpy(native)[None,None],size=(440,440),mode='bilinear',align_corners=False)[0,0].numpy()
                if not np.allclose(resized,expected,atol=3e-7,rtol=2e-6):
                    # Runtime uses deterministic CUDA's linear decomposition.
                    # CPU C++ interpolation is a distinct FP32 arithmetic path.
                    # Preserve the strict CPU threshold; require an exact same-
                    # runtime CUDA reproduction for any exceptional array.
                    torch.use_deterministic_algorithms(bool(config['deterministic']))
                    with torch.inference_mode():
                        device_expected=torch.nn.functional.interpolate(torch.from_numpy(native)[None,None].to(config['device']),size=(440,440),mode='bilinear',align_corners=False)[0,0].cpu().numpy()
                    check(np.array_equal(resized,device_expected),name+' exact deterministic CUDA bilinear '+identifier+' '+mapname)
                    norm_cpu=np.zeros_like(expected) if expected.max()<=expected.min() else (expected-float(expected.min()))/(float(expected.max())-float(expected.min()))
                    check(np.array_equal(norm_cpu>=.2,normalized>=.2),name+' CPU/GPU threshold parity '+identifier+' '+mapname)
                    DETAIL.setdefault('cpu_cuda_interpolation_rechecks',[]).append(dict(name=name,case=identifier,map=mapname,npz_sha256=sha(npz),cpu_atol=3e-7,cpu_rtol=2e-6,cuda_exact_saved_equal=bool(np.array_equal(resized,device_expected)),threshold_masks_exact=bool(np.array_equal(norm_cpu>=.2,normalized>=.2)),model_inference=False,deterministic=bool(config['deterministic'])))
                else:
                    check(True,name+' CPU bilinear '+identifier+' '+mapname)
                COUNTS['map_reconstructions']+=1
                expected=np.zeros_like(resized) if resized.max()<=resized.min() else (resized-float(resized.min()))/(float(resized.max())-float(resized.min()))
                check(np.array_equal(normalized,expected) and normalized.min()>=0 and normalized.max()<=1,name+' minmax '+identifier+' '+mapname)
                box= detailed[(identifier,mapname)]; predictions=box['predictions']; independent=components(normalized)
                check(len(independent)==len(predictions),name+' component count '+identifier+' '+mapname)
                check([(p['box'],p['component_area_pixels']) for p in predictions]==independent,name+' independent8connected boxes/area '+identifier+' '+mapname)
                close(np.asarray(box['gt_boxes']).reshape(-1,4),np.asarray(gt).reshape(-1,4),name+' box detail GT '+identifier)
                chosen=assignment(predictions,gt); COUNTS['assignments_recomputed']+=1
                expected_matches={(j,i) for j,i,v in chosen}
                actual_matches={(int(m['gt_index']),int(m['pred_original_index'])) for m in box['matches']}
                check(expected_matches==actual_matches,name+' independent exact matching '+identifier+' '+mapname)
                for m in box['matches']:
                    pr=predictions[int(m['pred_original_index'])]
                    check(m['component_id']==pr['component_id'] and m['pred_box']==pr['box'] and m['gt_box']==box['gt_boxes'][int(m['gt_index'])],name+' match references '+identifier)
                    close(m['iou'],float(iou(pr['box'],m['gt_box'])),name+' match IoU '+identifier)
                for gate in GATES:
                    keep=gate=='ungated' or meta['pred_cls']==1
                    row=byrow[(identifier,mapname,gate)]
                    check(int(row['pred_cls'])==meta['pred_cls'],name+' perimage pred '+identifier)
                    close(float(row['vortex_probability']),meta['vortex_probability'],name+' perimage probability '+identifier)
                    prediction_count=len(predictions) if keep else 0
                    common=dict(id=identifier,map=mapname,gate=gate,pred_cls=meta['pred_cls'],vortex_probability=meta['vortex_probability'])
                    if group=='strong_arc_negatives':
                        check(row['localization_f1']=='' and row['localization_recall']=='',name+' negative CSV null '+identifier)
                        check(int(row['prediction_count'])==prediction_count,name+' negative count '+identifier)
                        recomputed.append(dict(**common,prediction_count=prediction_count))
                    else:
                        mm=metrics(len(chosen) if keep else 0,prediction_count,len(gt))
                        for k,v in mm.items(): close(float(row[k]),v,name+' perimage '+identifier+' '+mapname+' '+gate+' '+k)
                        recomputed.append(dict(**common,**mm))
        summaries=read(directory/'summary.json');csvsumm=[csv_numbers(r) for r in rows(directory/'summary.csv')]
        check(len(summaries)==8 and len(csvsumm)==8,name+' '+group+' summary coverage')
        for mapname,gate in itertools.product(MAPS,GATES):
            rr=[r for r in recomputed if r['map']==mapname and r['gate']==gate]
            if group=='strong_arc_negatives':
                count=sum(r['prediction_count'] for r in rr)
                result=dict(image_count=40,gt_count=0,localization_f1=None,localization_recall=None,candidate_count=count,fp_per_image=count/40,
                    empty_prediction_rate=sum(r['prediction_count']==0 for r in rr)/40,classifier_false_positive_count=sum(r['pred_cls']==1 for r in rr),
                    classifier_fpr=sum(r['pred_cls']==1 for r in rr)/40,mean_vortex_probability=float(np.mean([r['vortex_probability'] for r in rr])))
            else: result=dict(image_count=39,**metrics(sum(r['tp'] for r in rr),sum(r['prediction_count'] for r in rr),sum(r['gt_count'] for r in rr)))
            result=dict(name=name,map=mapname,gate=gate,**result)
            actual=next(r for r in summaries if r['map']==mapname and r['gate']==gate)
            compare_fields(actual,result,name+' '+group+' summary')
            compare_fields(next(r for r in csvsumm if r['map']==mapname and r['gate']==gate),result,name+' '+group+' summaryCSV')
            (negsumm if group=='strong_arc_negatives' else pooled).append(result)
        completion=read(directory/'completion.json');check(completion['status']=='complete' and completion['image_count']==len(records) and completion['gt_count']==(0 if group=='strong_arc_negatives' else 45),name+' '+group+' complete')
    for filename,expected in [('classification_summary.csv',classes),('localization_summary.csv',pooled),('strong_arc_negative_summary.csv',negsumm)]:
        actual=[csv_numbers(r) for r in rows(output/filename)];check(len(actual)==len(expected),'overall coverage '+filename)
        for r in expected:
            key=('name',) if 'classification' in filename else ('name','map','gate')
            match=[a for a in actual if all(a[k]==r[k] for k in key)];check(len(match)==1,'overall unique '+filename)
            if match:compare_fields(match[0],r,'overall '+filename)
    best=read(output/'best_secondary.json')
    check(len(best)==2 and all(r['localization_evaluated'] is False for r in best),'no best localization selection')
    check(next(r for r in best if r['arm']=='geometry')['epoch']==0,'best secondary epoch0 retained')
    preregistered=read(output/'preregistered_cases.json');ordered=sorted(groups['localization'].values(),key=lambda r:str(Path(r['path']).resolve()).casefold())
    selected=[ordered[round(i*38/5)]['id'] for i in range(6)]
    check([cid(r['path']) for r in preregistered['records']]==selected,'six uniform cases fixed before inference')
    completion=read(output/'completion.json')
    check(completion['threshold_selection_count']==0 and completion['strict_reload'] and completion['source_and_input_signatures_rechecked'] and completion['nonfinite_results']==0,'evaluation completion gate')
    manifest_out=read(output/'output_manifest.json');check(sha(output/'output_manifest.json')==completion['output_manifest_sha256'],'output manifest SHA')
    for r in manifest_out:check(sha(r['path'])==r['sha256'] and Path(r['path']).stat().st_size==r['bytes'],'output closure '+r['path'])
    strict=read(output/'strict_reload_reports.json');check(len(strict)==3 and all(r['strict'] for r in strict),'evaluation strict reports3')
    DETAIL['evaluation']=dict(classification=classes,localization=pooled,negatives=negsumm,primary='final12; fixed vortex class1, ungated; maps analyzed separately',limitations=['39 images / 45 boxes are local diagnosis, not original150 or task3 generalization','single seed paired fine-tuning','no shortcut elimination proof','no temporal modeling','40 negatives nonexpert exploratory selection; localization F1/recall null'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-only',action='store_true')
    parser.add_argument('--output',type=Path,default=ROOT/'review'/'p2_numeric_acceptance.json')
    args=parser.parse_args();args.output=args.output.resolve()
    if not args.output.is_relative_to(ROOT/'review'):raise ValueError('Only review report output allowed')
    status='FAIL'
    try:
        config,binding,data,val=audit_training()
        if not args.training_only:audit_evaluation(config,binding,data,val)
        # Recheck every mutable-result input actually consumed, except raw image
        # data which were already independently rehashed against frozen manifest.
        for p,expected in ARTIFACTS.items():check(sha(p)==expected,'end rehash '+p)
        for p,expected in binding['source_sha256'].items():check(sha(p)==expected,'end bound source '+p)
        status=('PASS_TRAINING_ONLY' if args.training_only else 'PASS') if not ERRORS else 'FAIL'
    except FileNotFoundError as error:
        status='PENDING_INCOMPLETE_RESULTS';ERRORS.append(str(error))
    except BaseException:
        ERRORS.append(traceback.format_exc())
    report=dict(status=status,at=datetime.now(timezone.utc).isoformat(),audit_script=str(Path(__file__).resolve()),audit_script_sha256=sha(__file__),
        cpu_only=not bool(DETAIL.get('cpu_cuda_interpolation_rechecks')),single_array_cuda_interpolation_only=bool(DETAIL.get('cpu_cuda_interpolation_rechecks')),training=False,inference=False,source_or_result_mutations=False,scope='training only' if args.training_only else 'full numerical P2; excludes actual visual QA',
        counts=COUNTS,error_count=len(ERRORS),errors=ERRORS,details=DETAIL,input_artifact_sha256=ARTIFACTS)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(status=status,counts=COUNTS,error_count=len(ERRORS),errors=ERRORS[:12],report=str(args.output)),ensure_ascii=False),flush=True)
    return 0 if status.startswith('PASS') else 1


if __name__=='__main__':raise SystemExit(main())
