"""Bounded read-only synthetic retention diagnostic; never optimizes a model."""
from pathlib import Path
import argparse
import csv
import datetime
import hashlib
import json
import os
import sys
import traceback

sys.dont_write_bytecode=True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).absolute().parent
BRIDGE=ROOT.parent/'形态到极光定位桥梁_20261018'
sys.path.insert(0,str(BRIDGE/'code'))
import transfer_engine as engine
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from snapshots.runtime import model_state_hash


def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p): return engine.sha256(p)
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    engine.atomic_json(p,d)


def fixture():
    p=torch.tensor([[1.,0.],[0.,1.]])
    assert torch.allclose(.5*torch.acos((p*p).sum(1).clamp(-1,1)),torch.zeros(2))
    assert abs(float(.5*torch.acos(torch.tensor(-1.)))*180/np.pi-90)<1e-4
    assert 2*3/(2*3+2+1)==2/3
    return {'status':'PASS','real_images_used':0,'optimizer_updates':0}


def prepare():
    assert read(BRIDGE/'review/final_acceptance.json')['status']=='complete'
    cfg=read(ROOT/'protocol.json');base=read(BRIDGE/'protocol.json')
    old=Path(base['source_assets']).parent
    original=read(old/'protocol.json')
    assert original['data']['synthetic_validation_samples']==cfg['synthetic_images']==256
    assert original['seed']==cfg['base_seed'] and original['data']['synthetic_validation_split']==cfg['synthetic_split']
    manifest=old/'results/synthetic_evaluation/validation/manifest.json'
    validation=read(manifest)
    assert validation['split']=='validation' and validation['target_family']=='arch_spiral' and len(validation['records'])==256
    inputs=[ROOT/'protocol.json',ROOT/'run_retention.py',BRIDGE/'protocol.json',BRIDGE/'protocol_cv.json',
            BRIDGE/'review/final_acceptance.json',BRIDGE/'review/cv_result_audit.json',BRIDGE/'results/legacy39_cv/binding.json',manifest]
    inputs+=list((BRIDGE/'code').glob('*.py'))+list((BRIDGE/'snapshots').glob('*.py'))+list((old/'code').glob('*.py'))
    jobs=[]
    for arm in base['arms']:
        assert sha(arm['checkpoint'])==arm['sha256']
        jobs.append(dict(name=arm['name']+'_source',arm=arm['name'],stage='source',fold=None,seed=None,
                         checkpoint=arm['checkpoint'],sha256=arm['sha256']))
        inputs.append(Path(arm['checkpoint']))
    for fold in range(3):
        for seed in (26,42,2026):
            lockpath=BRIDGE/f'results/legacy39_cv/fold_{fold}/seed_{seed}/final_lock.json'
            lock=read(lockpath)['payload'];inputs.append(lockpath)
            for row in lock['finals']:
                assert sha(row['path'])==row['sha256'] and row['completed_optimizer_steps']==600
                jobs.append(dict(name=f"{row['arm']}_fold{fold}_seed{seed}",arm=row['arm'],stage='adapted',fold=fold,seed=seed,
                                 checkpoint=row['path'],sha256=row['sha256']))
                inputs.append(Path(row['path']))
    assert len(jobs)==20
    for r in validation['records']:
        assert sha(r['path'])==r['sha256'];inputs.append(Path(r['path']))
    bound=[dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(set(inputs),key=str)]
    return cfg,base,old,validation,jobs,bound


def dataset(cfg,old,validation):
    sys.path.append(str(old/'code'))
    from data_io import family_sample
    arrays={k:[] for k in ('image','curve','tangent','tangent_valid')}
    for i,r in enumerate(validation['records']):
        sample=family_sample(i,'validation',cfg['base_seed'],'arch_spiral')
        expected=np.round(np.moveaxis(sample['image'],0,-1)*255).astype(np.uint8)
        with Image.open(r['path']) as im: actual=np.asarray(im.convert('RGB'))
        assert np.array_equal(expected,actual) and sample['boxes'].tolist()==r['boxes']
        arrays['image'].append(np.moveaxis(actual.astype(np.float32)/255, -1,0))
        for k in ('curve','tangent','tangent_valid'): arrays[k].append(sample[k])
    return {k:torch.from_numpy(np.stack(v)) for k,v in arrays.items()}


def evaluate(job,base,data,validation,device):
    arm=next(a for a in base['arms'] if a['name']==job['arm'])
    model=engine.new_model(arm,base,device)
    saved=torch.load(job['checkpoint'],map_location='cpu',weights_only=False)
    model.load_state_dict(saved['model'],strict=True);del saved
    model.eval();before=model_state_hash(model)
    sums=dict(curve_tp=0,curve_fp=0,curve_fn=0,soft_intersection=0.,soft_prediction_sum=0.,soft_target_sum=0.,
              foreground_bce_sum=0.,foreground_pixels=0,background_bce_sum=0.,background_pixels=0,
              axial_error_degree_sum=0.,valid_direction_pixels=0.,tp=0,fp=0,fn=0,gt_count=0)
    predictions=[]
    with torch.inference_mode():
        for start in range(0,256,4):
            b={k:v[start:start+4].to(device) for k,v in data.items()}
            out=model(b['image']);prob=out['curve_logits'].sigmoid();truth=b['curve'];fg=truth.ge(.5)
            predicted=prob.ge(.5);bce=F.binary_cross_entropy_with_logits(out['curve_logits'],truth,reduction='none')
            sums['curve_tp']+=int((predicted&fg).sum());sums['curve_fp']+=int((predicted&~fg).sum());sums['curve_fn']+=int((~predicted&fg).sum())
            sums['soft_intersection']+=float((prob*truth).double().sum());sums['soft_prediction_sum']+=float(prob.double().sum());sums['soft_target_sum']+=float(truth.double().sum())
            sums['foreground_bce_sum']+=float((bce*fg).double().sum());sums['foreground_pixels']+=int(fg.sum())
            sums['background_bce_sum']+=float((bce*~fg).double().sum());sums['background_pixels']+=int((~fg).sum())
            cosine=(out['tangent']*b['tangent']).sum(1,keepdim=True).clamp(-1,1)
            degrees=.5*torch.acos(cosine)*180/np.pi
            sums['axial_error_degree_sum']+=float((degrees*b['tangent_valid']).double().sum());sums['valid_direction_pixels']+=float(b['tangent_valid'].double().sum())
            detected=engine.decode_detections(out,score_threshold=.3,nms_iou=.3,topk=10)
            for offset,pred in enumerate(detected):
                item=validation['records'][start+offset];match=engine.match_one_to_one(pred,item['boxes'],threshold=.5)
                for k in ('tp','fp','fn','gt_count'): sums[k]+=match[k]
                predictions.append(dict(id=item['id'],predictions=pred,**{k:match[k] for k in ('tp','fp','fn','gt_count')}))
    assert before==model_state_hash(model),'Read-only model state changed'
    result=dict(**job,image_count=256,curve_pixel_f1=2*sums['curve_tp']/max(1,2*sums['curve_tp']+sums['curve_fp']+sums['curve_fn']),
                curve_soft_dice=2*sums['soft_intersection']/max(1e-12,sums['soft_prediction_sum']+sums['soft_target_sum']),
                curve_balanced_bce=sums['foreground_bce_sum']/max(1,sums['foreground_pixels'])+sums['background_bce_sum']/max(1,sums['background_pixels']),
                axial_mean_error_degrees=sums['axial_error_degree_sum']/max(1,sums['valid_direction_pixels']),
                detection_f1=2*sums['tp']/max(1,2*sums['tp']+sums['fp']+sums['fn']),raw_sums=sums,
                model_state_sha256=before,model_unchanged=True,completed_utc=now())
    assert all(np.isfinite(result[k]) for k in ('curve_pixel_f1','curve_soft_dice','curve_balanced_bce','axial_mean_error_degrees','detection_f1'))
    path=ROOT/f"results/models/{job['name']}.json"
    write(path,dict(metrics=result,predictions=predictions))
    write(path.with_suffix('.complete.json'),dict(path=str(path),sha256=sha(path),checkpoint_sha256=job['sha256']))
    del model
    if device.type=='cuda':torch.cuda.empty_cache()
    return result


def run(device):
    write(ROOT/'results/status.json',dict(state='verifying_inputs',completed_models=0,total_models=20,optimizer_updates=0,updated_utc=now()))
    cfg,base,old,validation,jobs,inputs=prepare()
    payload=dict(protocol=cfg,inputs=inputs,jobs=jobs,device=str(device),torch=torch.__version__)
    bpath=ROOT/'results/binding.json'
    if bpath.exists():assert read(bpath)['payload']==payload,'Existing diagnostic binding changed'
    else:write(bpath,dict(created_utc=now(),payload=payload))
    engine.seed_all(2026);data=dataset(cfg,old,validation);results=[]
    for job in jobs:
        path=ROOT/f"results/models/{job['name']}.json"
        if path.exists():
            receipt=read(path.with_suffix('.complete.json'))
            assert receipt['sha256']==sha(path) and receipt['checkpoint_sha256']==job['sha256']
            r=read(path)['metrics'];assert r['sha256']==job['sha256'] and r['image_count']==256 and r['model_unchanged']
        else:r=evaluate(job,base,data,validation,device)
        results.append(r)
        write(ROOT/'results/status.json',dict(state='running',completed_models=len(results),total_models=20,optimizer_updates=0,updated_utc=now()))
        print(json.dumps({'completed_models':len(results),'name':job['name'],'curve_f1':r['curve_pixel_f1'],'direction_error':r['axial_mean_error_degrees'],'detection_f1':r['detection_f1']}),flush=True)
    fields=['name','arm','stage','fold','seed','curve_pixel_f1','curve_soft_dice','curve_balanced_bce','axial_mean_error_degrees','detection_f1','sha256']
    with (ROOT/'results/metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in results)
    write(ROOT/'results/summary.json',dict(status='complete',models=20,synthetic_images=256,optimizer_updates=0,real_images_evaluated=0,
        results=results,binding_sha256=sha(bpath),scope=cfg['limits'],completed_utc=now()))
    write(ROOT/'results/status.json',dict(state='complete',completed_models=20,total_models=20,optimizer_updates=0,updated_utc=now()))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');parser.add_argument('--run',action='store_true');parser.add_argument('--device',choices=['cpu','cuda'],default='cuda');args=parser.parse_args()
    torch.set_num_threads(4)
    try:
        if args.check:print(json.dumps(fixture()))
        elif args.run:
            with engine.ProcessLock(ROOT) as lock:
                write(ROOT/'process.json',lock.identity)
                run(torch.device(args.device))
        else:parser.error('Choose --check or --run')
    except Exception as exc:
        write(ROOT/f"results/errors/{datetime.datetime.now().strftime('%Y%m%dT%H%M%S')}.json",dict(error=str(exc),traceback=traceback.format_exc(),training=False))
        raise
