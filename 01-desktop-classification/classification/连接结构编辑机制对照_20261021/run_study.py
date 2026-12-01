import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import copy
import csv
import json
import time
import traceback
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from geometry import ARMS,SPLITS,dump,sha
from models import make_model,objective
from prepare_study import state_sha

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'
INPUTS=('nodes','neighbors','edge_mask','edges','path_flat')


def verify():
    p=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    r=json.loads((ROOT/'freeze_receipt.json').read_text(encoding='utf-8'))
    if sha(ROOT/'protocol.json')!=r['protocol_sha256']:raise AssertionError('Protocol changed')
    for name,value in p['frozen_files'].items():
        if sha(ROOT/name)!=value:raise AssertionError('Frozen source changed: '+name)
    if sha(p['original_binding']['path'])!=p['original_binding']['sha256']:raise AssertionError('Old binding changed')
    return p


def flatten(batch):return {k:v.reshape(-1,*v.shape[2:]) for k,v in batch.items()}


def cpu_tree(value):
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_tree(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_tree(v) for v in value)
    return value


def atomic_save(value,path):
    temporary=path.with_suffix(path.suffix+'.tmp');torch.save(value,temporary);temporary.replace(path)


def binary_stats(truth,pred):
    truth=np.asarray(truth,bool);pred=np.asarray(pred,bool)
    tp=int((truth&pred).sum());tn=int((~truth&~pred).sum());fp=int((~truth&pred).sum());fn=int((truth&~pred).sum())
    positive=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
    negative=2*tn/(2*tn+fp+fn) if 2*tn+fp+fn else 0.
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,f1=positive,macro_f1=(positive+negative)/2,accuracy=(tp+tn)/truth.size)


def boxes_from_support(support,data,group,version):
    neighbors=data['neighbors'][group,version];mask=data['edge_mask'][group,version]
    adj={i:set() for i in np.flatnonzero(support)}
    for i in range(48):
        if i//2 not in adj:continue
        for k in range(2):
            j=int(neighbors[i,k])//2
            if mask[i,k] and j in adj:
                adj[i//2].add(j);adj[j].add(i//2)
    seen=set();output=[]
    observed=data['observed_boxes'][group,version]
    for i in adj:
        if i in seen:continue
        component=[];todo=[i];seen.add(i)
        while todo:
            node=todo.pop();component.append(node)
            for j in adj[node]:
                if j not in seen:seen.add(j);todo.append(j)
        b=observed[component]
        output.append(np.r_[b[:,:2].min(0),b[:,2:].max(0)])
    return np.array(output).reshape(-1,4)


def box_counts(pred,true):
    if not len(pred) or not len(true):return 0,len(pred),len(true)
    lo=np.maximum(pred[:,None,:2],true[None,:,:2]);hi=np.minimum(pred[:,None,2:],true[None,:,2:])
    inter=np.prod(np.maximum(hi-lo,0),axis=-1)
    area_p=np.prod(np.maximum(pred[:,2:]-pred[:,:2],0),axis=-1)
    area_t=np.prod(np.maximum(true[:,2:]-true[:,:2],0),axis=-1)
    iou=inter/np.maximum(area_p[:,None]+area_t[None,:]-inter,1e-9)
    valid=iou>.5
    rows,cols=linear_sum_assignment(-(valid.astype(float)*1000+np.where(valid,iou,0)))
    tp=int(valid[rows,cols].sum());return tp,len(pred)-tp,len(true)-tp


def metrics(prob,data):
    labels=data['labels']
    support=prob>=.5
    image=binary_stats(labels.max(-1)>0,support.any(-1));atom=binary_stats(labels>0,support)
    affected=data['affected']
    contrast=((prob[:,0]-prob[:,1])*affected).sum()/affected.sum()
    unaffected=1-affected
    drift=(np.abs(prob[:,0]-prob[:,1])*unaffected).sum()/unaffected.sum()
    correct_edit=(((prob[:,0]>=.5)&(prob[:,1]<.5))*affected).sum()/affected.sum()
    tp=fp=fn=0
    for i in range(len(prob)):
        for v in range(2):
            pred=boxes_from_support(support[i,v],data,i,v)
            true=data['true_boxes'][i,v][data['true_box_mask'][i,v]]
            a,b,c=box_counts(pred,true);tp+=a;fp+=b;fn+=c
    return dict(image_macro_f1=image['macro_f1'],image_positive_f1=image['f1'],image_accuracy=image['accuracy'],
                image_tp=image['tp'],image_fp=image['fp'],image_fn=image['fn'],image_tn=image['tn'],
                atom_f1=atom['f1'],atom_tp=atom['tp'],atom_fp=atom['fp'],atom_fn=atom['fn'],
                J=(image['macro_f1']+atom['f1'])/2,affected_probability_contrast=float(contrast),
                unaffected_probability_drift=float(drift),correct_edited_atom_fraction=float(correct_edit),
                program_box_tp=tp,program_box_fp=fp,program_box_fn=fn,
                program_box_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)


def main():
    config=verify()
    if RESULTS.exists():raise RuntimeError('Existing run retained; no automatic rerun')
    RESULTS.mkdir();(RESULTS/'runs').mkdir();(RESULTS/'predictions').mkdir()
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; fixed GPU experiment not silently moved')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device=torch.device('cuda')
    started=time.monotonic()
    dump(ROOT/'process.json',dict(pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),device=str(device),
                                  gpu=torch.cuda.get_device_name(0),launch='tool-managed foreground session; no GUI window'))
    def guard(stage):
        elapsed=time.monotonic()-started
        if elapsed>config['limits']['formal_gpu_wall_seconds']:raise RuntimeError('Formal GPU wall budget reached; retain partial run')
        if sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())>config['limits']['artifact_bytes']:
            raise RuntimeError('Artifact budget reached')
        dump(RESULTS/'status.json',dict(status='running',stage=stage,wall_seconds=elapsed,completed_runs=len(receipts)))
    train_np=np.load(ROOT/'data'/'train.npz',allow_pickle=False)
    train={k:torch.from_numpy(train_np[k].copy()).to(device) for k in INPUTS+('labels','affected','wrong')}
    plans=np.load(ROOT/'data'/'batch_plans.npz',allow_pickle=False)
    receipts=[]
    for seed in config['seeds']:
        for arm in config['arms']:
            guard(f'initializing_{arm}_{seed}')
            run=RESULTS/'runs'/f'{arm}_seed{seed}';run.mkdir()
            model=make_model(arm,seed).to(device)
            initial_sha=state_sha(model)
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
            order=plans[str(seed)]
            run_start=time.monotonic();history=[]
            with (run/'batches.jsonl').open('w',encoding='utf-8') as log:
                for step in range(360):
                    indices=torch.from_numpy(order[step].copy()).to(device)
                    batch={k:v[indices] for k,v in train.items()}
                    optimizer.zero_grad(set_to_none=True)
                    z=model(flatten({k:batch[k] for k in INPUTS})).reshape(24,2,24)
                    loss,parts=objective(z,batch['labels'],batch['affected'],arm,batch['wrong'])
                    if not torch.isfinite(loss):raise AssertionError('Nonfinite training loss')
                    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                    if not torch.isfinite(norm):raise AssertionError('Nonfinite gradient')
                    optimizer.step()
                    log.write(json.dumps(dict(step=step+1,group_indices=order[step].tolist()))+'\n')
                    if (step+1)%60==0:
                        row=dict(step=step+1,loss=float(loss),**{k:float(v) for k,v in parts.items()})
                        history.append(row)
                        dump(run/'run_status.json',dict(status='training',arm=arm,seed=seed,step=step+1,last_loss=row,
                                                        parameters=sum(p.numel() for p in model.parameters())))
                        guard(f'{arm}_seed{seed}_step{step+1}')
                    if step+1 in (180,360):
                        atomic_save(dict(model=cpu_tree(model.state_dict()),optimizer=cpu_tree(optimizer.state_dict()),
                                         torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                                         step=step+1,initial_sha256=initial_sha,history=history),run/f'checkpoint_{step+1}.pt')
            final=dict(model=cpu_tree(model.state_dict()),step=360,arm=arm,seed=seed,initial_sha256=initial_sha,
                       state_sha256=state_sha(model),protocol_sha256=sha(ROOT/'protocol.json'))
            atomic_save(final,run/'final.pt')
            receipt=dict(arm=arm,seed=seed,step=360,final=str((run/'final.pt').relative_to(ROOT)).replace('\\','/'),
                         file_sha256=sha(run/'final.pt'),state_sha256=final['state_sha256'],initial_sha256=initial_sha,
                         batch_log_sha256=sha(run/'batches.jsonl'),parameters=sum(p.numel() for p in model.parameters()),
                         training_wall_seconds=time.monotonic()-run_start)
            receipts.append(receipt)
            dump(run/'run_status.json',dict(status='trained_final360_locked_pending_all_runs',**receipt))
            dump(RESULTS/'training_progress.json',dict(runs=receipts,actual_optimizer_steps=360*len(receipts)))
            print(f"TRAINED {len(receipts)}/18 {arm} seed{seed} loss={float(loss):.4f} wall={receipt['training_wall_seconds']:.1f}s",flush=True)
            del model,optimizer
    verify()
    dump(RESULTS/'finals_lock.json',dict(runs=receipts,actual_optimizer_steps=6480,protocol_sha256=sha(ROOT/'protocol.json'),
                                       test_inference_before_lock=False))
    guard('all18_finals_locked_before_test_inference')
    rows=[]
    for receipt in receipts:
        path=ROOT/receipt['final']
        if sha(path)!=receipt['file_sha256']:raise AssertionError('Final SHA differs')
        saved=torch.load(path,map_location='cpu',weights_only=False)
        model=make_model(receipt['arm'],receipt['seed'])
        model.load_state_dict(saved['model'],strict=True)
        if state_sha(model)!=receipt['state_sha256']:raise AssertionError('Strict reload state differs')
        model=model.to(device).eval()
        predictions={}
        for split in SPLITS:
            data=np.load(ROOT/'data'/(split+'.npz'),allow_pickle=False)
            chunks=[]
            with torch.no_grad():
                for first in range(0,SPLITS[split],32):
                    batch={k:torch.from_numpy(data[k][first:first+32].copy()).to(device) for k in INPUTS}
                    logits=model(flatten(batch)).reshape(-1,2,24)
                    chunks.append(logits.sigmoid().cpu().numpy())
            prob=np.concatenate(chunks)
            if not np.isfinite(prob).all():raise AssertionError('Nonfinite inference')
            predictions[split]=prob
            rows.append(dict(arm=receipt['arm'],seed=receipt['seed'],split=split,groups=SPLITS[split],
                             **metrics(prob,data)))
        np.savez_compressed(RESULTS/'predictions'/f"{receipt['arm']}_seed{receipt['seed']}.npz",**predictions)
        guard(f'evaluated_{receipt["arm"]}_seed{receipt["seed"]}')
        print(f"EVALUATED {receipt['arm']} seed{receipt['seed']}",flush=True)
        del model
    with (RESULTS/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    verify()
    dump(RESULTS/'status.json',dict(status='computations_complete_pending_local_audit',actual_optimizer_steps=6480,
                                  completed_runs=18,wall_seconds=time.monotonic()-started,real_aurora_f1=None,
                                  independent=False,images_generated=0))
    print(json.dumps(json.loads((RESULTS/'status.json').read_text(encoding='utf-8'))),flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        RESULTS.mkdir(exist_ok=True)
        stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        err=traceback.format_exc();(RESULTS/f'failure_{stamp}.log').write_text(err,encoding='utf-8')
        dump(RESULTS/'status.json',dict(status='failed_retained',error=err));raise
