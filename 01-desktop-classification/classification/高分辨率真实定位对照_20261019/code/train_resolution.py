"""Bounded nine-run448 adaptation. Frozen224 controls are reused, never retrained."""
import argparse
import csv
import math
import os
import sys
import time
import traceback
import uuid
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from common import *
from resolution import update,decode,gt_region_scores


def frozen_paths():
    pp=[]
    for sub in ('code','snapshots','data'):
        pp += [p for p in (ROOT/sub).rglob('*') if p.is_file()]
    pp += [ROOT/p for p in ('protocol.json','实验说明.md','review/后续检查说明.md','review/preflight.json','review/source_gate.json')]
    return sorted(set(pp),key=str)


def dependencies():
    parent=read(REPLAY/'results/binding.json')
    assert sha(REPLAY/'results/binding.json')==PARENT_BINDING_SHA
    paths={REPLAY/'results/binding.json'}
    for x in parent['payload']['files']+parent['payload']['dependencies']:
        verify_entry(x);paths.add(Path(x['path']))
    controls=read(ROOT/'data/control_references.json')
    for run in controls['runs']:
        for key in ('final','final_lock','resume_index'):
            verify_entry(run[key]);paths.add(Path(run[key]['path']))
        d=Path(run['final']['path']).parent.parent/'evaluation'
        receipt=read(d/'complete.json');paths.add(d/'complete.json')
        for x in receipt['files']:verify_entry(x);paths.add(Path(x['path']))
    for key in ('oof_records','summary'):
        verify_entry(controls[key]);paths.add(Path(controls[key]['path']))
    paths.add(Path(read(ROOT/'data/authorization_reference.json')['authorization_file']['path']))
    paths.add(Path(read(ROOT/'review/preflight.json')['448_resume']['actual_checkpoint']['path']))
    for x in read(ROOT/'data/cache_manifest.json')['records']:verify_entry(x);paths.add(Path(x['path']))
    return sorted(paths,key=str)


def bind():
    protocol=read(ROOT/'protocol.json');preflight=read(ROOT/'review/preflight.json')
    assert preflight['status']=='PASS' and preflight['formal_protocol']['sha256']==sha(ROOT/'protocol.json')
    for x in preflight['code_and_protocol']:verify_entry(x)
    assert read(ROOT/'review/source_gate.json')['status']=='PASS_LOCAL_SOURCE_AND_STATE_CHECK'
    assert protocol['budget']['formal_new_updates']==5400 and protocol['real_microbatch']==2
    payload=dict(root=str(ROOT),protocol_sha256=sha(ROOT/'protocol.json'),
        frozen_file_set=[str(p.relative_to(ROOT)) for p in frozen_paths()],
        files=[entry(p) for p in frozen_paths()],dependencies=[entry(p) for p in dependencies()],
        environment=dict(python=sys.executable,torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name()),
        local_preflight_not_independent=True,scope=SCOPE)
    return commit(ROOT/'results/binding.json',payload)


def verify_binding(include_dependencies=True):
    target=ROOT/'results/binding.json';bound=read(target);p=bound['payload']
    assert p['root']==str(ROOT) and bound['payload_sha256']==engine.digest_object(p)
    assert p['frozen_file_set']==[str(x.relative_to(ROOT)) for x in frozen_paths()]
    for x in p['files']:verify_entry(x)
    if include_dependencies:
        for x in p['dependencies']:verify_entry(x)
    assert p['environment']['torch']==torch.__version__ and p['environment']['cuda']==torch.version.cuda
    assert p['environment']['python']==sys.executable and p['environment']['gpu']==torch.cuda.get_device_name()
    return sha(target)


def status(state,**values):
    out=dict(state=state,updated_utc=utc_now(),formal_new_runs=9,formal_new_updates_budget=5400,**values)
    atomic_json(ROOT/'results/pipeline_status.json',out)
    print(json.dumps(out,ensure_ascii=False),flush=True)


def csvfile(path,rows):
    assert rows
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def immutable_json(path,value):
    p=Path(path)
    if p.exists():assert read(p)==value,'Unknown/uncommitted JSON retained for audit: '+str(p)
    else:atomic_json(p,value)


def save_npz(path,**arrays):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        # Exact regenerated-array and identity comparison for an interrupted,
        # uncommitted cache. Unknown/different bytes are retained and refused.
        with np.load(p,allow_pickle=False) as z:
            assert set(z.files)==set(arrays),'Unknown NPZ fields retained: '+str(p)
            for k,v in arrays.items():assert np.array_equal(z[k],np.asarray(v)),f'Uncommitted cache differs:{p}:{k}'
        return entry(p)
    temp=p.with_name(p.name+'.tmp-'+uuid.uuid4().hex)
    with temp.open('xb') as f:
        np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    os.replace(temp,p)
    return entry(p)


def train_run(fold,seed,index,binding_sha,device,completed):
    cfg=read(ROOT/'protocol.json');directory=ROOT/f'results/runs/fold_{fold}/seed_{seed}'
    cp=directory/'checkpoints';cp.mkdir(parents=True,exist_ok=True)
    cp_index=engine.verify_checkpoint_index(cp)
    control=next(r for r in read(ROOT/'data/control_references.json')['runs'] if r['fold']==fold and r['seed']==seed)
    verify_entry(control['final'])
    train=[r for r in records() if r['fold']!=fold]
    seed_all(seed);model=new_model(device)
    initial=model_state_hash(model);encoder=model_state_hash(model.encoder)
    assert initial==control['initial_model_state_sha256'] and encoder==control['encoder_sha256']
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0001,weight_decay=.01)
    seed_all(seed);history=[];start=0

    def validate(saved):
        assert saved['arm']=='geometry_replay448' and saved['fold']==fold and saved['seed']==seed
        assert saved['source_sha256']==SOURCE_SHA and saved['binding_sha256']==binding_sha
        assert saved['initial_model_state_sha256']==initial and saved['encoder_sha256']==encoder
        assert saved['training']==cfg and saved['formal_training'] is True and saved['device']==str(device)
        assert len(saved['history'])==saved['completed_optimizer_steps']<=600
        for step,h in enumerate(saved['history'],1):
            expected=[r['id'] for r in engine.batch_records(train,seed,step,4)]
            paired=control['paired_history'][step-1]
            assert h['step']==step and h['sample_ids']==paired['sample_ids']==expected
            assert h['aux_cache_sha256']==paired['aux_cache_sha256']==index[(seed,step)]['sha256']
            assert all(math.isfinite(float(h[k])) for k in ('loss','real_detection_loss','aux_curve','aux_axial'))

    if cp_index['checkpoints']:
        saved=torch.load(cp/cp_index['checkpoints'][-1]['file'],map_location='cpu',weights_only=False)
        validate(saved);model.load_state_dict(saved['model'],strict=True)
        assert model_state_hash(model)==saved['model_state_sha256']
        optimizer.load_state_dict(saved['optimizer']);restore_rng(saved['rng'])
        history,start=saved['history'],saved['completed_optimizer_steps'];del saved
    started=time.perf_counter()
    journal=directory/'optimizer_executions.jsonl'
    with journal.open('a',encoding='utf-8',newline='\n') as log:
        for step in range(start+1,601):
            rr=engine.batch_records(train,seed,step,4)
            assert [r['id'] for r in rr]==control['paired_history'][step-1]['sample_ids']
            measured=update(model,optimizer,make_batch(rr,448),cache_batch(seed,step,index),device,size=448)
            h=dict(step=step,sample_ids=[r['id'] for r in rr],aux_cache_sha256=index[(seed,step)]['sha256'],**measured)
            history.append(h)
            log.write(json.dumps(dict(pid=os.getpid(),utc=utc_now(),step=step,binding_sha256=binding_sha,loss=measured['loss']),allow_nan=False)+'\n')
            log.flush();os.fsync(log.fileno())
            if step%25==0:
                stamp=dict(state='training',updated_utc=utc_now(),fold=fold,seed=seed,step=step,total=600,
                    elapsed_run_seconds=time.perf_counter()-started,metrics=measured,binding_sha256=binding_sha)
                atomic_json(directory/'run_status.json',stamp)
                status('training',fold=fold,seed=seed,run_step=step,completed_runs=completed,
                    completed_logical_updates=completed*600+step,metrics=measured,
                    elapsed_run_seconds=stamp['elapsed_run_seconds'],binding_sha256=binding_sha)
            if step%100==0:
                verify_binding(False);assert model_state_hash(model.encoder)==encoder
                saved=dict(schema_version=1,formal_training=True,arm='geometry_replay448',fold=fold,seed=seed,
                    source_sha256=SOURCE_SHA,binding_sha256=binding_sha,training=cfg,device=str(device),
                    completed_optimizer_steps=step,history=history,model=model.state_dict(),optimizer=optimizer.state_dict(),
                    rng=rng_state(),initial_model_state_sha256=initial,model_state_sha256=model_state_hash(model),
                    encoder_sha256=encoder,created_utc=utc_now(),scheduler=None,amp_scaler=None)
                engine.save_checkpoint_once(cp,saved,cp_index)
    assert cp_index['checkpoints'][-1]['step']==600
    last=cp/cp_index['checkpoints'][-1]['file'];final_path=cp/'final.pt'
    if not final_path.exists():
        temp=final_path.with_name(final_path.name+'.tmp-'+uuid.uuid4().hex)
        temp.write_bytes(last.read_bytes());os.replace(temp,final_path)
    assert sha(final_path)==cp_index['checkpoints'][-1]['sha256']
    if 'final' in cp_index:assert cp_index['final']['sha256']==sha(final_path)
    else:
        cp_index['final']=dict(sha256=sha(final_path),step=600);atomic_json(cp/'resume.json',cp_index)
    saved=torch.load(final_path,map_location='cpu',weights_only=False);validate(saved)
    assert saved['completed_optimizer_steps']==600
    model.load_state_dict(saved['model'],strict=True)
    assert model_state_hash(model)==saved['model_state_sha256'] and model_state_hash(model.encoder)==encoder
    result=dict(fold=fold,seed=seed,arm='geometry_replay448',**entry(final_path),
        completed_optimizer_steps=600,initial_model_state_sha256=initial,model_state_sha256=saved['model_state_sha256'],
        encoder_sha256=encoder,encoder_unchanged=True,paired_all600_sample_and_cache_orders_equal=True,
        control_final_sha256=control['final']['sha256'])
    commit(directory/'final_lock.json',dict(binding_sha256=binding_sha,final=result,selection=cfg['selection']))
    atomic_json(directory/'run_status.json',dict(state='trained_final_locked',step=600,updated_utc=utc_now(),final=result))
    del model,optimizer,saved;torch.cuda.empty_cache()
    return result


def load_final(final,device):
    verify_entry(final);m=new_model(device)
    saved=torch.load(final['path'],map_location='cpu',weights_only=False)
    assert saved['formal_training'] and saved['completed_optimizer_steps']==600 and saved['arm']=='geometry_replay448'
    m.load_state_dict(saved['model'],strict=True)
    assert model_state_hash(m)==final['model_state_sha256']==saved['model_state_sha256']
    assert model_state_hash(m.encoder)==final['encoder_sha256']
    m.eval();return m


def evaluate_real(final,binding_sha,device):
    target=ROOT/f"results/runs/fold_{final['fold']}/seed_{final['seed']}/evaluation";target.mkdir(parents=True,exist_ok=True)
    receipt=target/'complete.json'
    if receipt.exists():
        v=read(receipt);assert v['final_sha256']==final['sha256'] and v['binding_sha256']==binding_sha
        for x in v['files']:verify_entry(x)
        return read(target/'records.json')['records']
    model=load_final(final,device);before=model_state_hash(model);rows=[];files=[]
    for r in [x for x in records() if x['fold']==final['fold']]:
        row_path=target/(r['id']+'.json');heat=target/(r['id']+'.npz')
        if row_path.exists():
            transaction=read(row_path)
            assert transaction['payload_sha256']==engine.digest_object(transaction['payload'])
            prior=transaction['payload']
            assert prior['binding_sha256']==binding_sha and prior['final_sha256']==final['sha256']
            assert prior['record']['image_sha256']==r['sha256'] and prior['record']['id']==r['id']
            assert prior['record']['fold']==final['fold'] and prior['record']['seed']==final['seed']
            assert prior['record']['ground_truth_boxes_native']==r['boxes']
            assert prior['record']['final_sha256']==final['sha256'] and prior['record']['binding_sha256']==binding_sha
            check=engine.match_one_to_one(prior['record']['predictions_native'],r['boxes'],.5)
            assert all(prior['record'][k]==v for k,v in check.items())
            for x in prior['files']:verify_entry(x)
            rows.append(prior['record']);files += prior['files']+[entry(row_path)];continue
        with torch.inference_mode():
            out=model(record_image(r,448).unsqueeze(0).to(device))
            pred448=decode(out,448,score_threshold=.3,nms_iou=.3,topk=10)[0]
            raw448=decode(out,448,score_threshold=0.,nms_iou=1.,topk=10)[0]
            arrays={k:out[k][0].float().cpu().numpy() for k in ('center_logits','curve_logits','tangent','wh','offset')}
            arrays['center_probability']=out['center_logits'][0,0].sigmoid().cpu().numpy()
        pred=original_predictions(pred448,r['width'],r['height'],448)
        raw=original_predictions(raw448,r['width'],r['height'],448)
        item=save_npz(heat,**arrays,input_size=448,wh_reference_size=224,
            original_width=r['width'],original_height=r['height'],binding_sha256=binding_sha,final_sha256=final['sha256'],image_sha256=r['sha256'])
        row=dict(id=r['id'],fold=r['fold'],seed=final['seed'],arm='geometry_replay448',
            image_path=r['path'],image_sha256=r['sha256'],group_id=r['group_id'],width=r['width'],height=r['height'],
            ground_truth_boxes_native=r['boxes'],predictions_native=pred,predictions_input448=pred448,
            top10_candidates_before_threshold_and_nms_native=raw,center_heatmap=str(heat),
            gt_region_scores=gt_region_scores(arrays['center_probability'],r['boxes'],r['width'],r['height']),
            final_sha256=final['sha256'],source_sha256=SOURCE_SHA,binding_sha256=binding_sha,input_size=448,
            peak_window=5,scope=SCOPE,**engine.match_one_to_one(pred,r['boxes'],.5))
        commit(row_path,dict(record=row,files=[item],binding_sha256=binding_sha,final_sha256=final['sha256']))
        rows.append(row);files += [item,entry(row_path)]
    assert before==model_state_hash(model)
    immutable_json(target/'records.json',dict(records=rows,metrics=engine.pooled_metrics(rows),read_only_state_verified=True))
    files.append(entry(target/'records.json'))
    atomic_json(receipt,dict(completed_utc=utc_now(),binding_sha256=binding_sha,final_sha256=final['sha256'],files=files))
    del model;torch.cuda.empty_cache();return rows


def retention(final,data,validation,binding_sha,device):
    directory=ROOT/'results/retention';directory.mkdir(parents=True,exist_ok=True)
    path=directory/f"fold_{final['fold']}_seed_{final['seed']}.json";receipt=path.with_suffix('.complete.json')
    if receipt.exists():
        value=read(receipt);assert value['binding_sha256']==binding_sha and value['final_sha256']==final['sha256']
        for x in value['files']:verify_entry(x)
        return read(path)['metrics']
    model=load_final(final,device);before=model_state_hash(model)
    sums=dict(curve_tp=0,curve_fp=0,curve_fn=0,soft_intersection=0.,soft_prediction_sum=0.,soft_target_sum=0.,
        foreground_bce_sum=0.,foreground_pixels=0,background_bce_sum=0.,background_pixels=0,
        axial_error_degree_sum=0.,valid_direction_pixels=0.,tp=0,fp=0,fn=0,gt_count=0)
    predictions=[];logits=[];tangents=[]
    with torch.inference_mode():
        for start in range(0,256,4):
            b={k:v[start:start+4].to(device) for k,v in data.items()};out=model(b['image'])
            p=out['curve_logits'].sigmoid();truth=b['curve'];fg=truth.ge(.5);det=p.ge(.5)
            bce=F.binary_cross_entropy_with_logits(out['curve_logits'],truth,reduction='none')
            for key,val in [('curve_tp',(det&fg).sum()),('curve_fp',(det&~fg).sum()),('curve_fn',(~det&fg).sum()),
                            ('foreground_pixels',fg.sum()),('background_pixels',(~fg).sum())]:sums[key]+=int(val)
            sums['soft_intersection']+=float((p*truth).double().sum());sums['soft_prediction_sum']+=float(p.double().sum());sums['soft_target_sum']+=float(truth.double().sum())
            sums['foreground_bce_sum']+=float((bce*fg).double().sum());sums['background_bce_sum']+=float((bce*~fg).double().sum())
            cosine=(out['tangent']*b['tangent']).sum(1,keepdim=True).clamp(-1,1)
            sums['axial_error_degree_sum']+=float((.5*torch.acos(cosine)*180/np.pi*b['tangent_valid']).double().sum())
            sums['valid_direction_pixels']+=float(b['tangent_valid'].double().sum())
            pp=decode(out,224,score_threshold=.3,nms_iou=.3,topk=10)
            for offset,pred in enumerate(pp):
                r=validation['records'][start+offset];match=engine.match_one_to_one(pred,r['boxes'],.5)
                for k in ('tp','fp','fn','gt_count'):sums[k]+=match[k]
                predictions.append(dict(id=r['id'],predictions=pred,ground_truth=r['boxes'],**match))
            logits.append(out['curve_logits'].cpu().numpy());tangents.append(out['tangent'].cpu().numpy())
    assert before==model_state_hash(model)
    npz=save_npz(path.with_suffix('.npz'),curve_logits=np.concatenate(logits),tangent=np.concatenate(tangents),
        input_size=224,final_sha256=final['sha256'],binding_sha256=binding_sha)
    metrics=dict(fold=final['fold'],seed=final['seed'],arm='geometry_replay448',evaluated_input_size=224,image_count=256,
        final_sha256=final['sha256'],curve_pixel_f1=2*sums['curve_tp']/max(1,2*sums['curve_tp']+sums['curve_fp']+sums['curve_fn']),
        curve_soft_dice=2*sums['soft_intersection']/max(1e-12,sums['soft_prediction_sum']+sums['soft_target_sum']),
        curve_balanced_bce=sums['foreground_bce_sum']/max(1,sums['foreground_pixels'])+sums['background_bce_sum']/max(1,sums['background_pixels']),
        axial_mean_error_degrees=sums['axial_error_degree_sum']/max(1,sums['valid_direction_pixels']),
        detection_f1=2*sums['tp']/max(1,2*sums['tp']+sums['fp']+sums['fn']),raw_sums=sums,model_unchanged=True)
    immutable_json(path,dict(metrics=metrics,predictions=predictions,reporting_convention='curve BCE=sum foreground/background means; same as prior retention. Training uses mean over present classes.'))
    atomic_json(receipt,dict(final_sha256=final['sha256'],binding_sha256=binding_sha,files=[entry(path),npz]))
    del model;torch.cuda.empty_cache();return metrics


def center_metrics(rows):
    from scipy.optimize import linear_sum_assignment
    vals=[]
    for row in rows:
        p=np.asarray([[x[k] for k in ('x1','y1','x2','y2')] for x in row['predictions_native']]).reshape(-1,4)
        g=np.asarray(row['ground_truth_boxes_native']);c=(p[:,:2]+p[:,2:])/2
        m=(c[:,None,:]>=g[None,:,:2]).all(-1)&(c[:,None,:]<=g[None,:,2:]).all(-1)
        if len(p):
            reward=np.where(m,min(len(p),len(g))+1.,-1.)
            rr,cc=linear_sum_assignment(reward,maximize=True);tp=int(m[rr,cc].sum())
        else:tp=0
        vals.append(dict(tp=tp,fp=len(p)-tp,fn=len(g)-tp,gt_count=len(g)))
    return engine.pooled_metrics(vals)


def aggregate(new_rows,retained,finals,binding_sha):
    controls=[]
    for r in read(REPLAY/'results/oof_records.json')['records']:
        if r['arm']=='geometry_replay':
            row=dict(r);row.update(arm='geometry_replay224_reused',original_arm='geometry_replay',input_size=224);controls.append(row)
    rows=controls+new_rows;assert len(rows)==234
    metrics=[];folds=[];iou_rows=[];center_rows=[];stats={}
    for arm in ('geometry_replay224_reused','geometry_replay448'):
        for seed in SEEDS:
            rr=[r for r in rows if r['arm']==arm and r['seed']==seed]
            assert len(rr)==39 and len({r['id'] for r in rr})==39 and sum(r['gt_count'] for r in rr)==45
            metrics.append(dict(arm=arm,seed=seed,images=39,**engine.pooled_metrics(rr)))
            center_rows.append(dict(arm=arm,seed=seed,criterion='predicted clipped-box center inside GT; one-to-one; supplementary',**center_metrics(rr)))
            for fold in range(3):
                ff=[r for r in rr if r['fold']==fold];folds.append(dict(arm=arm,seed=seed,fold=fold,images=len(ff),**engine.pooled_metrics(ff)))
            for threshold in (.1,.2,.3,.4,.5,.6,.7,.75,.8,.9):
                mm=[engine.match_one_to_one(r['predictions_native'],r['ground_truth_boxes_native'],threshold) for r in rr]
                iou_rows.append(dict(arm=arm,seed=seed,strict_iou=threshold,**engine.pooled_metrics(mm)))
        stats[arm]={}
        for key in ('precision','recall','f1'):
            vv=[m[key] for m in metrics if m['arm']==arm and m[key] is not None]
            stats[arm][key]=dict(mean=float(np.mean(vv)) if vv else None,sample_sd=float(np.std(vv,ddof=1)) if len(vv)>1 else None,n_defined=len(vv))
    paired=[]
    for seed in SEEDS:
        hi=next(x for x in metrics if x['arm']=='geometry_replay448' and x['seed']==seed)
        lo=next(x for x in metrics if x['arm']=='geometry_replay224_reused' and x['seed']==seed)
        paired.append(dict(seed=seed,f1_448_minus224=hi['f1']-lo['f1'],recall_448_minus224=hi['recall']-lo['recall'],
            tp_gain=hi['tp']-lo['tp'],fp_change=hi['fp']-lo['fp']))
    actual_calls=0
    for p in (ROOT/'results/runs').glob('fold_*/seed_*/optimizer_executions.jsonl'):
        actual_calls+=sum(1 for line in p.read_text('utf-8').splitlines() if line.strip())
    output=dict(state='computations_complete_pending_local_numeric_visual_audit',completed_utc=utc_now(),binding_sha256=binding_sha,
        scope=SCOPE,formal_logical_updates=5400,actual_recorded_optimizer_executions=actual_calls,new_models=9,controls_reused=9,
        source_sha256=SOURCE_SHA,seed_metrics=metrics,fold_metrics=folds,paired_differences=paired,mean_and_sample_sd=stats,
        supplementary_iou_metrics=iou_rows,supplementary_center_metrics=center_rows,retention_evaluated_at224=retained,
        finals=finals,no_threshold_or_checkpoint_selection=True,equal_FLOPs=False,
        highres_conventions=read(ROOT/'protocol.json')['interpretation'],independent_reviewer_acceptance=False)
    atomic_json(ROOT/'results/oof_records.json',dict(records=rows,scope=SCOPE))
    for name,data in [('seed_metrics',metrics),('fold_metrics',folds),('iou_metrics',iou_rows),('center_metrics',center_rows),('paired_differences',paired)]:csvfile(ROOT/f'results/{name}.csv',data)
    csvfile(ROOT/'results/oof_source.csv',[dict(id=r['id'],fold=r['fold'],seed=r['seed'],arm=r['arm'],tp=r['tp'],fp=r['fp'],fn=r['fn'],
        truth=r['ground_truth_boxes_native'],predictions=r['predictions_native'],raw_top10=r['top10_candidates_before_threshold_and_nms_native'],
        final_sha256=r['final_sha256'],image_sha256=r['image_sha256'],center_heatmap=r['center_heatmap']) for r in rows])
    atomic_json(ROOT/'results/summary.json',output);return output


def run(device):
    b=verify_binding();cfg=read(ROOT/'protocol.json');assert cfg['steps']==600 and cfg['seeds']==list(SEEDS)
    index=cache_index();finals=[]
    for fold in range(3):
        for seed in SEEDS:
            status('starting_or_resuming_run',fold=fold,seed=seed,completed_runs=len(finals),binding_sha256=b)
            finals.append(train_run(fold,seed,index,b,device,len(finals)))
    commit(ROOT/'results/all_finals_lock.json',dict(binding_sha256=b,finals=finals,
        control_final_sha256=[r['final']['sha256'] for r in read(ROOT/'data/control_references.json')['runs']],
        selection=cfg['selection'],all_locked_before_new_real_inference=True))
    rows=[]
    for f in finals:
        rows += evaluate_real(f,b,device)
        status('evaluating_locked_real',completed_runs=9,completed_images=len(rows),total_images=117,binding_sha256=b)
    data,validation=ref.retention_dataset()
    target=ROOT/'results/retention/targets.npz'
    save_npz(target,curve=data['curve'].numpy(),tangent=data['tangent'].numpy(),tangent_valid=data['tangent_valid'].numpy(),
             validation_manifest_sha256=sha(Path(base_protocol()['source_assets']).parent/'results/synthetic_evaluation/validation/manifest.json'))
    retained=[]
    for f in finals:
        retained.append(retention(f,data,validation,b,device))
        status('evaluating_geometry_retention',completed_runs=9,completed_models=len(retained),total_models=9,binding_sha256=b)
    verify_binding();summary=aggregate(rows,retained,finals,b)
    status(summary['state'],completed_runs=9,completed_logical_updates=5400,
        actual_recorded_optimizer_executions=summary['actual_recorded_optimizer_executions'],metrics=summary['mean_and_sample_sd'],binding_sha256=b)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['bind','verify','run']);a=parser.parse_args()
    torch.set_num_threads(4);owns=False
    try:
        if a.mode=='bind':print(json.dumps(dict(binding_sha256=bind())),flush=True)
        elif a.mode=='verify':print(json.dumps(dict(status='PASS',binding_sha256=verify_binding())),flush=True)
        else:
            with ref.ProcessLock(ROOT) as lock:
                owns=True;atomic_json(ROOT/'process.json',lock.identity);run(torch.device('cuda'))
    except BaseException as exc:
        value=dict(utc=utc_now(),mode=a.mode,error_type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),owns_process_lock=owns)
        p=ROOT/'results/errors'/f'{a.mode}_{uuid.uuid4().hex}.json';atomic_json(p,value)
        if owns:status('failed',error=entry(p))
        print(json.dumps(value,ensure_ascii=False),file=sys.stderr,flush=True);return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
