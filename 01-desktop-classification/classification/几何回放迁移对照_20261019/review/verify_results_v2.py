"""Separate result arithmetic and optional fresh GPU inference verification.

Same author as training: this provides implementation independence, not an
independent reviewer. It never updates parameters or selects a variant.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).absolute().parent.parent
sys.path.insert(0, str(ROOT/'code'))
import replay_experiment as x
import numpy as np
from PIL import Image
import torch


def overlaps(a, b):
    area = max(0., min(a[2],b[2])-max(a[0],b[0]))*max(0., min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area
    return area/union if union else 0.


def box(p):
    return [p[k] for k in ('x1','y1','x2','y2')]


def counts(predictions, truth):
    # Explicit bipartite DP, independent of SciPy Hungarian implementation.
    states = {0:0.}
    for p in predictions:
        new = states.copy()
        for mask, total in states.items():
            for j, gt in enumerate(truth):
                iou = overlaps(box(p),gt)
                if not mask & (1<<j) and iou > .5:
                    key = mask | (1<<j)
                    new[key] = max(new.get(key,-1.),total+iou)
        states = new
    winner = max(states,key=lambda m:(m.bit_count(),states[m]))
    tp = winner.bit_count()
    return dict(tp=tp,fp=len(predictions)-tp,fn=len(truth)-tp,gt_count=len(truth))


def pool(rows):
    out = {k:sum(r[k] for r in rows) for k in ('tp','fp','fn','gt_count')}
    t,f,n,g = (out[k] for k in ('tp','fp','fn','gt_count'))
    out.update(precision=t/(t+f) if t+f else None,recall=t/g if g else None,f1=2*t/(2*t+f+n) if g else None)
    return out


def close(a,b,tol=1e-9):
    if a is None or b is None:
        assert a is b
    else:
        assert math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a)-float(b)) <= tol,(a,b,tol)


def control_record(fold,seed,id):
    directory = x.old_dir(fold,seed)/'evaluation/test/geometry_pretrained'
    key = hashlib.sha256(id.encode()).hexdigest()[:20]
    return x.read(directory/(key+'.json'))


def arithmetic():
    assert counts([dict(x1=0,y1=0,x2=20,y2=10)],[[0,0,10,10]])['tp'] == 0
    assert counts([dict(x1=0,y1=0,x2=10,y2=10)]*2,[[0,0,10,10]]) == dict(tp=1,fp=1,fn=0,gt_count=1)
    assert pool([dict(tp=0,fp=2,fn=0,gt_count=0)])['f1'] is None
    binding_sha = x.verify_binding()
    summary = x.read(ROOT/'results/summary.json')
    rows = x.read(ROOT/'results/oof_records.json')['records']
    manifest = {r['id']:r for r in x.records()}
    assert len(rows) == 234
    for r in rows:
        truth = manifest[r['id']]
        assert r['fold'] == truth['fold'] and r['group_id'] == truth['group_id']
        assert r['image_sha256'] == truth['sha256'] and r['ground_truth_boxes_native'] == truth['boxes']
        computed = counts(r['predictions_native'],truth['boxes'])
        assert all(r[k] == v for k,v in computed.items())
        for p in r['predictions_native']:
            a = box(p)
            assert all(math.isfinite(v) for v in a+[p['score']]) and .3 <= p['score'] <= 1
            assert 0 <= a[0] < a[2] <= r['width'] and 0 <= a[1] < a[3] <= r['height']
        for i,p in enumerate(r['predictions_native']):
            for q in r['predictions_native'][i+1:]:
                assert overlaps(box(p),box(q)) <= .3+1e-6
        for native, small in zip(r['predictions_native'],r['predictions_input224']):
            for k,scale in zip(('x1','y1','x2','y2'),(r['width']/224,r['height']/224,r['width']/224,r['height']/224)):
                close(native[k],small[k]*scale,1e-6)
        if r['arm'] == 'ordinary_control_reused':
            old = control_record(r['fold'],r['seed'],r['id'])
            assert r['predictions_native'] == old['predictions_native'] and r['final_sha256'] == old['final_sha256']
        else:
            assert r['binding_sha256'] == binding_sha
        with np.load(r['center_heatmap'],allow_pickle=False) as data:
            probability = data['center_probability']
            assert probability.shape == (56,56) and np.isfinite(probability).all() and probability.min() >= 0 and probability.max() <= 1
            assert len(r['gt_region_scores']) == len(truth['boxes'])
            cx=(np.arange(56)+.5)*r['width']/56.;cy=(np.arange(56)+.5)*r['height']/56.
            for gt,declared in zip(truth['boxes'],r['gt_region_scores']):
                mask=((cx>=gt[0])&(cx<gt[2]))[None,:]&((cy>=gt[1])&(cy<gt[3]))[:,None]
                values=probability[mask].astype(np.float64)
                fallback=not bool(len(values))
                if fallback:
                    ix=min(55,int((gt[0]+gt[2])/2*56/r['width']));iy=min(55,int((gt[1]+gt[3])/2*56/r['height']))
                    values=probability[iy:iy+1,ix:ix+1].ravel().astype(np.float64)
                close(declared['max_score'],float(values.max()),1e-7);close(declared['mean_score'],float(values.mean()),1e-7)
                assert declared['sampled_cells']==len(values) and declared['subcell_center_fallback']==fallback
    recalculated = []
    for declared in summary['seed_metrics']:
        subset = [r for r in rows if r['arm'] == declared['arm'] and r['seed'] == declared['seed']]
        assert len(subset) == len({r['id'] for r in subset}) == 39 and sum(r['gt_count'] for r in subset) == 45
        pooled = pool(subset)
        for k,v in pooled.items(): close(declared[k],v)
        recalculated.append(dict(seed=declared['seed'],arm=declared['arm'],**pooled))
    for declared in summary['fold_metrics']:
        subset = [r for r in rows if r['arm'] == declared['arm'] and r['seed'] == declared['seed'] and r['fold'] == declared['fold']]
        for k,v in pool(subset).items():close(declared[k],v)
    for declared in summary['paired_differences']:
        a = next(r for r in recalculated if r['seed']==declared['seed'] and r['arm']=='geometry_replay')['f1']
        b = next(r for r in recalculated if r['seed']==declared['seed'] and r['arm']=='ordinary_control_reused')['f1']
        close(declared['replay_minus_control_f1'],a-b)
    with (ROOT/'results/seed_metrics.csv').open(encoding='utf-8-sig',newline='') as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows)==6
    for r in csv_rows:
        rec = next(v for v in recalculated if v['seed']==int(r['seed']) and v['arm']==r['arm'])
        for k in ('tp','fp','fn','gt_count','precision','recall','f1'):close(float(r[k]),rec[k])
    checked_updates = 0
    # All nine final state signatures, exact paired real histories, and dates.
    for final in summary['finals']:
        x.verify_entry(final)
        saved = torch.load(final['path'],map_location='cpu',weights_only=False)
        assert saved['completed_optimizer_steps']==600 and len(saved['history'])==600
        assert saved['formal_training'] and saved['source_sha256']==x.SOURCE_SHA and saved['binding_sha256']==binding_sha
        train = [r for r in manifest.values() if r['fold'] != final['fold']]
        test_dates = {r['group_id'] for r in manifest.values() if r['fold']==final['fold']}
        assert not test_dates & {r['group_id'] for r in train}
        prior = torch.load(x.old_dir(final['fold'],final['seed'])/'checkpoints/geometry_pretrained/final.pt',map_location='cpu',weights_only=False)
        for step,h in enumerate(saved['history'],1):
            ids = [train[i]['id'] for i in np.random.default_rng(np.random.SeedSequence([final['seed'],step,9173])).choice(len(train),size=4,replace=False)]
            assert ids==h['sample_ids']==prior['history'][step-1]['sample_ids']
            assert all(math.isfinite(float(h[k])) for k in ('loss','real_detection_loss','aux_curve','aux_axial'))
            close(h['loss'],h['real_detection_loss']+h['aux_curve']+h['aux_axial'],2e-6)
            checked_updates += 1
        del saved,prior
    assert checked_updates==5400
    old = Path(x.base_protocol()['source_assets']).parent
    validation = x.read(old/'results/synthetic_evaluation/validation/manifest.json')
    retention = []
    for final in summary['finals']:
        path = ROOT/f"results/retention/fold_{final['fold']}_seed_{final['seed']}.json"
        result = x.read(path); raw = result['metrics']['raw_sums']; m=result['metrics']
        assert len(result['predictions'])==256
        rec = [counts(p['predictions'],r['boxes']) for p,r in zip(result['predictions'],validation['records'])]
        for p,r,c in zip(result['predictions'],validation['records'],rec):
            assert p['id']==r['id'] and all(p[k]==v for k,v in c.items())
        for k in ('tp','fp','fn','gt_count'):assert raw[k]==sum(r[k] for r in rec)
        close(m['detection_f1'],pool(rec)['f1'])
        close(m['curve_pixel_f1'],2*raw['curve_tp']/(2*raw['curve_tp']+raw['curve_fp']+raw['curve_fn']))
        close(m['curve_soft_dice'],2*raw['soft_intersection']/(raw['soft_prediction_sum']+raw['soft_target_sum']))
        close(m['curve_balanced_bce'],raw['foreground_bce_sum']/raw['foreground_pixels']+raw['background_bce_sum']/raw['background_pixels'])
        close(m['axial_mean_error_degrees'],raw['axial_error_degree_sum']/raw['valid_direction_pixels'])
        assert raw['foreground_pixels']==33441 and raw['background_pixels']==769375 and raw['valid_direction_pixels']==54327
        assert raw['gt_count']==182
        retention.append(dict(fold=final['fold'],seed=final['seed'],numeric_recalculation=True))
    return dict(status='PASS',binding_sha256=binding_sha,oof_rows=234,new_oof_rows=117,paired_real_update_sequences=checked_updates,
                pooled_seed_metrics=recalculated,fold_metric_rows=18,retention_models=9,retention_predictions_recounted=2304,
                matching='Independent maximum-cardinality bipartite bitmask DP; strict continuous IoU>0.5',
                independent_reviewer=False,independent_implementation_of_arithmetic=True,formal_updates_performed=0,
                disclosure='Same author; this is a separate executable check and is not independent reviewer acceptance.')


def fresh_gpu_check():
    device=torch.device('cuda'); assert torch.cuda.is_available()
    torch.set_num_threads(4); x.seed_all(2026)
    summary=x.read(ROOT/'results/summary.json')
    original={ (r['fold'],r['seed'],r['id']):r for r in x.read(ROOT/'results/oof_records.json')['records'] if r['arm']=='geometry_replay'}
    max_diff=0.; checked=0; models=0
    old=Path(x.base_protocol()['source_assets']).parent
    validation=x.read(old/'results/synthetic_evaluation/validation/manifest.json')
    sampler=x.family_sampler();data={k:[] for k in ('image','curve','tangent','tangent_valid')}
    for i,r in enumerate(validation['records']):
        s=sampler(i,'validation',2026,'arch_spiral')
        with Image.open(r['path']) as im:actual=np.asarray(im.convert('RGB'))
        expected=np.round(np.moveaxis(s['image'],0,-1)*255).astype(np.uint8)
        assert np.array_equal(actual,expected) and s['boxes'].tolist()==r['boxes']
        data['image'].append(np.moveaxis(actual.astype(np.float32)/255,-1,0))
        for k in ('curve','tangent','tangent_valid'):data[k].append(s[k])
    data={k:np.stack(v) for k,v in data.items()};geometry=[]
    for final in summary['finals']:
        # Fresh construction/reload; no author evaluator is invoked.
        model=x.engine.new_model(x.source_arm(),x.base_protocol(),device)
        saved=torch.load(final['path'],map_location='cpu',weights_only=False)
        model.load_state_dict(saved['model'],strict=True)
        assert x.model_state_hash(model)==saved['model_state_sha256']==final['model_state_sha256']
        enc=x.model_state_hash(model.encoder); before=x.model_state_hash(model)
        del saved; model.eval()
        for r in [r for r in x.records() if r['fold']==final['fold']]:
            raw=Path(r['path']).read_bytes();assert hashlib.sha256(raw).hexdigest()==r['sha256']
            with Image.open(r['path']) as im:
                im=im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR)
                tensor=torch.from_numpy(np.asarray(im,np.float32).copy()/255).permute(2,0,1).unsqueeze(0).to(device)
            with torch.inference_mode():
                out=model(tensor)
                pred=x.engine.decode_detections(out,score_threshold=.3,nms_iou=.3,topk=10)[0]
            prior=original[(final['fold'],final['seed'],r['id'])]
            assert len(pred)==len(prior['predictions_input224'])
            for p,q in zip(pred,prior['predictions_input224']):
                for k in ('x1','y1','x2','y2','score'):close(p[k],q[k],1e-5)
            with np.load(prior['center_heatmap'],allow_pickle=False) as archive:
                for key in ('center_logits','curve_logits','tangent'):
                    delta=float(np.max(np.abs(archive[key]-out[key][0].cpu().numpy())))
                    max_diff=max(max_diff,delta);assert delta<=2e-5,(key,delta)
            checked+=1
        # Fresh, independently accumulated geometry numerators from the same
        # 256 signed validation images. No trained evaluator is called.
        totals=dict(tp=0,fp=0,fn=0,gt_count=0,curve_tp=0,curve_fp=0,curve_fn=0,
                    intersection=0.,prediction_sum=0.,target_sum=0.,fg_bce=0.,bg_bce=0.,fg_pixels=0,bg_pixels=0,angle_sum=0.,valid_pixels=0.)
        with torch.inference_mode():
            for start in range(0,256,4):
                out=model(torch.from_numpy(data['image'][start:start+4]).to(device))
                z=out['curve_logits'].cpu().numpy().astype(np.float64)
                probability=out['curve_logits'].sigmoid().cpu().numpy().astype(np.float64)
                y=data['curve'][start:start+4].astype(np.float64);fg=y>=.5;pr=probability>=.5
                totals['curve_tp']+=int((pr&fg).sum());totals['curve_fp']+=int((pr&~fg).sum());totals['curve_fn']+=int((~pr&fg).sum())
                totals['intersection']+=float((probability*y).sum());totals['prediction_sum']+=float(probability.sum());totals['target_sum']+=float(y.sum())
                bce=np.logaddexp(0.,z)-z*y
                totals['fg_bce']+=float((bce*fg).sum());totals['bg_bce']+=float((bce*~fg).sum());totals['fg_pixels']+=int(fg.sum());totals['bg_pixels']+=int((~fg).sum())
                direction=out['tangent'].cpu().numpy().astype(np.float64)
                truth=data['tangent'][start:start+4].astype(np.float64);valid=data['tangent_valid'][start:start+4].astype(np.float64)
                cosine=(direction*truth).sum(1,keepdims=True).clip(-1,1)
                totals['angle_sum']+=float((.5*np.arccos(cosine)*180/np.pi*valid).sum());totals['valid_pixels']+=float(valid.sum())
                predictions=x.engine.decode_detections(out,score_threshold=.3,nms_iou=.3,topk=10)
                for j,pred in enumerate(predictions):
                    for k,v in counts(pred,validation['records'][start+j]['boxes']).items():totals[k]+=v
        reference=x.read(ROOT/f"results/retention/fold_{final['fold']}_seed_{final['seed']}.json")['metrics']
        metrics=dict(curve_pixel_f1=2*totals['curve_tp']/(2*totals['curve_tp']+totals['curve_fp']+totals['curve_fn']),
                     curve_soft_dice=2*totals['intersection']/(totals['prediction_sum']+totals['target_sum']),
                     curve_balanced_bce=totals['fg_bce']/totals['fg_pixels']+totals['bg_bce']/totals['bg_pixels'],
                     axial_mean_error_degrees=totals['angle_sum']/totals['valid_pixels'],
                     detection_f1=2*totals['tp']/(2*totals['tp']+totals['fp']+totals['fn']))
        for k,value in metrics.items():close(reference[k],value,1e-3 if k=='axial_mean_error_degrees' else 2e-6)
        for k in ('curve_tp','curve_fp','curve_fn','tp','fp','fn','gt_count'):assert totals[k]==reference['raw_sums'][k]
        assert totals['fg_pixels']==33441 and totals['bg_pixels']==769375 and totals['valid_pixels']==54327
        geometry.append(dict(fold=final['fold'],seed=final['seed'],images=256,recomputed=metrics,axial_mean_difference_degrees=metrics['axial_mean_error_degrees']-reference['axial_mean_error_degrees']))
        assert before==x.model_state_hash(model) and enc==x.model_state_hash(model.encoder)
        models+=1;del model;torch.cuda.empty_cache()
        print(json.dumps(dict(fresh_model_reloaded=models,real_images_reinferred=checked,max_output_absolute_difference=max_diff)),flush=True)
    return dict(status='PASS',models_fresh_strict_reloaded=models,real_oof_images_reinferred=checked,maximum_output_absolute_difference=max_diff,
                synthetic_geometry_images_reinferred=2304,geometry_checks=geometry,model_weights_unchanged=True,optimizer_updates=0)


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',action='store_true');args=p.parse_args()
    torch.set_num_threads(4)
    result=arithmetic()
    if args.gpu:result['fresh_gpu_reinference']=fresh_gpu_check()
    result.update(completed_utc=x.utc_now(),audit_source_sha256=x.sha256(__file__),summary_sha256=x.sha256(ROOT/'results/summary.json'))
    x.atomic_json(ROOT/'review/result_verification.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
