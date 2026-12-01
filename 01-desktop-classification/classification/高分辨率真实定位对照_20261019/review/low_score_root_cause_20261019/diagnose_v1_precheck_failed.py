"""Post-hoc read-only score diagnosis. Never constructs an optimizer or trains.

All new outputs are confined here. Existing source/finals/OOF stay immutable.
Train-set inference is explanatory resubstitution, never test performance.
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT/'review'))
sys.path.insert(0, str(ROOT/'code'))
import audit_results_v1 as a
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.special import expit
import torch
import common as c
import resolution as r


def write(path, value):
    path = Path(path)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n'
    if path.exists():
        assert path.read_text('utf-8') == text, str(path)
    else:
        path.write_text(text, encoding='utf-8')


def csv_write(path, rows):
    assert rows and not Path(path).exists()
    with Path(path).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def inputs():
    assert a.sha(ROOT/'results/binding.json') == a.EXPECTED_BINDING
    binding = a.read(ROOT/'results/binding.json')
    assert a.digest(binding['payload']) == binding['payload_sha256']
    for e in binding['payload']['files']:
        a.verify(e)
    source = ROOT/'results/oof_records.json'
    assert a.sha(source) == '0659f8d6061248b87eaabb89bc25727061ea830a59f83fcef7bb645b8eff2c06'
    rows = [x for x in a.read(source)['records'] if x['arm']=='geometry_replay448']
    assert len(rows) == 117
    return rows


def arrays_output(z):
    return {k:torch.from_numpy(np.asarray(z[k]).copy()).unsqueeze(0)
            for k in ('center_logits','wh','offset','curve_logits','tangent')}


def peak_cells(z):
    p = z['center_probability']
    active = np.flatnonzero((p == maximum_filter(p, size=5, mode='constant', cval=0.)).ravel())
    order = active[np.argsort(-p.ravel()[active], kind='stable')[:10]]
    cells=[]
    for flat in order:
        y,x=divmod(int(flat),112)
        cc=(np.asarray([x,y], np.float32)+z['offset'][:,y,x])*np.float32(4.)
        wh=z['wh'][:,y,x]*np.float32(2.)
        bb=np.clip(np.r_[cc-wh/2,cc+wh/2],0,448)
        if (bb[2:]>bb[:2]).all():cells.append((y,x))
    return cells


def analyse(record, z, split, fold, seed, final_sha):
    gt = record['boxes']
    width,height=record['width'],record['height']
    scaled=c.scale_boxes(gt,width,height,448)
    target=r.detection_targets([scaled],448)
    heat=target['center'][0,0].numpy()
    pp=z['center_probability']
    assert pp.shape == (112,112) and np.isfinite(pp).all()
    raw=a.decode448(z,threshold=0.,nms=1.)
    official=a.decode448(z,threshold=.3,nms=.3)
    # Decoder produces native coordinates using the cached original dimensions.
    raw_cells=peak_cells(z)
    assert len(raw)==len(raw_cells)
    for p,(y,x) in zip(raw,raw_cells):
        assert abs(float(pp[y,x])-p['score'])<1e-7
    m=a.match(official,gt)
    matched={gi for pi,gi in m['pairs']}
    ov=a.overlaps(a.boxes(raw),gt)
    losses,_=r.detection_loss(arrays_output(z),dict(boxes=[scaled]),448)
    del losses
    _,components=r.detection_loss(arrays_output(z),dict(boxes=[scaled]),448)
    out=[]
    for gi,box in enumerate(scaled):
        gc=(np.asarray(box[:2])+np.asarray(box[2:]))/8.
        gx,gy=np.floor(gc).astype(int)
        compatible=np.flatnonzero(ov[:,gi]>.5)
        best_iou_index=int(np.argmax(ov[:,gi])) if len(raw) else None
        chosen=int(max(compatible,key=lambda j:raw[j]['score'])) if len(compatible) else best_iou_index
        if chosen is not None:
            py,px=raw_cells[chosen]
            selected=raw[chosen]
            target_at_peak=float(heat[py,px])
            distance=float(np.hypot(px-gx,py-gy))
        else:
            py=px=None;selected=None;target_at_peak=distance=None
        if gi in matched: category='official_detected'
        elif len(compatible) and max(raw[j]['score'] for j in compatible)<.3:category='low_score_iou_compatible'
        elif len(compatible):category='competition_or_nms'
        else:category='no_iou_compatible_top10'
        native_gt=np.asarray(gt[gi])
        lo=np.maximum(0,np.floor(native_gt[:2]*112/np.array([width,height])).astype(int))
        hi=np.minimum(112,np.ceil(native_gt[2:]*112/np.array([width,height])).astype(int))
        out.append(dict(split=split,fold=fold,seed=seed,id=record['id'],group_id=record['group_id'],
            gt_index=gi,category=category,official_detected=int(gi in matched),
            positive_cell_probability=float(pp[gy,gx]),gt_region_max=float(pp[lo[1]:hi[1],lo[0]:hi[0]].max()),
            positive_x=int(gx),positive_y=int(gy),candidate_x=px,candidate_y=py,
            candidate_score=selected['score'] if selected else None,
            candidate_iou=float(ov[chosen,gi]) if chosen is not None else None,
            compatible_top10_count=int(len(compatible)),target_heat_at_candidate=target_at_peak,
            candidate_is_positive_cell=bool(target_at_peak==1.) if selected else None,
            distance_to_positive_cell=distance,
            width_at448=box[2]-box[0],height_at448=box[3]-box[1],
            final_sha256=final_sha))
    image=dict(split=split,fold=fold,seed=seed,id=record['id'],
               **{k:int(m[k]) for k in ('tp','fp','fn','gt_count')},
               **{k:float(components[k]) for k in ('center_positive','center_negative','wh','offset')})
    return out,image


def summarize(rows,images):
    by={}
    for split in sorted({x['split'] for x in rows}):
        rr=[x for x in rows if x['split']==split]
        ii=[x for x in images if x['split']==split]
        by[split]=dict(images=len(ii),gt_presentations=len(rr),counts=dict(Counter(x['category'] for x in rr)),
            pooled_repeated_presentations=a.pooled(ii),
            positive_cell_median=float(np.median([x['positive_cell_probability'] for x in rr])),
            positive_cell_mean=float(np.mean([x['positive_cell_probability'] for x in rr])),
            positive_cell_below_03=sum(x['positive_cell_probability']<.3 for x in rr),
            center_positive_mean=float(np.mean([x['center_positive'] for x in ii])),
            center_negative_mean=float(np.mean([x['center_negative'] for x in ii])))
    low=[x for x in rows if x['split']=='heldout_date_OOF' and x['category']=='low_score_iou_compatible']
    by['low_score_iou_compatible_detail']=dict(n=len(low),unique_gt=len({(x['id'],x['gt_index']) for x in low}),
        positive_peak=sum(x['candidate_is_positive_cell'] for x in low),
        neighbor_peak=sum(not x['candidate_is_positive_cell'] for x in low),
        target_heat_zero=sum(x['target_heat_at_candidate']==0 for x in low),
        positive_cell_below_03=sum(x['positive_cell_probability']<.3 for x in low),
        median_candidate_score=float(np.median([x['candidate_score'] for x in low])),
        median_candidate_cell_distance=float(np.median([x['distance_to_positive_cell'] for x in low])))
    return by


def cached():
    rows=inputs();legacy={x['id']:x for x in c.records()};details=[];images=[]
    for rr in rows:
        transaction=a.transaction(Path(rr['center_heatmap']).with_suffix('.json'))
        for e in transaction['files']:a.verify(e)
        with np.load(rr['center_heatmap'],allow_pickle=False) as z:
            d,im=analyse(legacy[rr['id']],z,'heldout_date_OOF',rr['fold'],rr['seed'],rr['final_sha256'])
            # Independent cache decoder agrees with published fixed criterion counts.
            for k in ('tp','fp','fn','gt_count'):assert im[k]==rr[k]
            details+=d;images.append(im)
    assert len(details)==135
    csv_write(HERE/'heldout_gt_diagnosis.csv',details)
    write(HERE/'heldout_diagnosis.json',dict(summary=summarize(details,images),gt_rows=details,image_rows=images,
        same_author=True,post_hoc=True,optimizer_calls=0,model_inferences=0,
        warning='GT hindsight explains candidates; it is not an inference rule or confidence calibration. Three seeds repeat the same45GT.'))
    print(json.dumps(summarize(details,images),ensure_ascii=False),flush=True)


def train_inference():
    torch.set_num_threads(4)
    rows=inputs();legacy=c.records();details=[];images=[];state_checks=[]
    start=time.perf_counter()
    for fold in range(3):
        for seed in c.SEEDS:
            saved=HERE/f'train_fold_{fold}_seed_{seed}.json'
            if saved.exists():
                old=a.read(saved);details+=old['gt_rows'];images+=old['image_rows'];state_checks.append(old['state_check']);continue
            lock=a.transaction(ROOT/f'results/runs/fold_{fold}/seed_{seed}/final_lock.json')['final']
            a.verify(lock)
            model=c.new_model(torch.device('cpu'))
            checkpoint=torch.load(lock['path'],map_location='cpu',weights_only=False)
            assert checkpoint['completed_optimizer_steps']==600
            model.load_state_dict(checkpoint['model'],strict=True);model.eval()
            before=c.model_state_hash(model)
            assert before==lock['model_state_sha256']
            dd=[];ii=[]
            with torch.inference_mode():
                for rec in [x for x in legacy if x['fold']!=fold]:
                    output=model(c.record_image(rec,448).unsqueeze(0))
                    z={k:v[0].float().numpy() for k,v in output.items() if k!='reconstruction'}
                    z.update(center_probability=output['center_logits'][0,0].sigmoid().numpy(),
                             original_width=np.array(rec['width']),original_height=np.array(rec['height']))
                    d,im=analyse(rec,z,'training_resubstitution',fold,seed,lock['sha256'])
                    dd+=d;ii.append(im)
            after=c.model_state_hash(model)
            assert before==after and a.sha(lock['path'])==lock['sha256']
            state=dict(fold=fold,seed=seed,model_before=before,model_after=after,final=a.entry(lock['path']),
                       optimizer_calls=0,device='cpu',images=len(ii),gt_presentations=len(dd))
            write(saved,dict(gt_rows=dd,image_rows=ii,state_check=state))
            details+=dd;images+=ii;state_checks.append(state)
            print(json.dumps(dict(completed=f'fold{fold}/seed{seed}',seconds=time.perf_counter()-start,
                                  images=len(ii),summary=summarize(dd,ii)),ensure_ascii=False),flush=True)
            del model,checkpoint
    held=a.read(HERE/'heldout_diagnosis.json')
    assert len(details)==270 and len(images)==234
    csv_write(HERE/'training_gt_diagnosis.csv',details)
    write(HERE/'train_vs_heldout.json',dict(status='READ_ONLY_POST_HOC_DIAGNOSTIC',
        summary=summarize(details+held['gt_rows'],images+held['image_rows']),
        training_image_metrics=images,training_gt_rows=details,model_state_checks=state_checks,
        optimizer_calls=0,new_training_runs=0,device='cpu',elapsed_seconds=time.perf_counter()-start,
        warning='Training scores are resubstitution, not independent validation. Same39images/45boxes repeated3seeds and two train folds. OOF historical dates repeatedly explored; causal attribution is not established.'))


def history():
    history=[]
    for fold in range(3):
        for seed in c.SEEDS:
            lock=a.transaction(ROOT/f'results/runs/fold_{fold}/seed_{seed}/final_lock.json')['final'];a.verify(lock)
            checkpoint=torch.load(lock['path'],map_location='cpu',weights_only=False)
            hh=checkpoint['history']
            for phase,subset in [('first50',hh[:50]),('last50',hh[-50:])]:
                history.append(dict(fold=fold,seed=seed,phase=phase,**{
                    k:float(np.mean([x[k] for x in subset])) for k in
                    ('center_positive','center_negative','wh','offset','aux_curve','aux_axial','real_detection_loss')}))
            del checkpoint
    csv_write(HERE/'training_loss_windows.csv',history)
    write(HERE/'training_loss_windows.json',history)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['cached','train','history']);args=p.parse_args()
    globals()[dict(cached='cached',train='train_inference',history='history')[args.mode]]()
