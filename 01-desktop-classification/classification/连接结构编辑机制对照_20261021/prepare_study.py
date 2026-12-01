import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import copy
import hashlib
import json
import platform
import time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from geometry import ARMS,SPLITS,dump,group,sha
from models import make_model,objective

ROOT=Path(__file__).resolve().parent


def state_sha(model):
    h=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def nested_equal(a,b):
    if torch.is_tensor(a):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(nested_equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(nested_equal(x,y) for x,y in zip(a,b))
    return a==b


def main():
    if (ROOT/'protocol.json').exists():raise RuntimeError('Already frozen')
    if (ROOT/'data').exists():raise RuntimeError('Data already exists; retain prior attempt')
    torch.set_num_threads(1)
    data=ROOT/'data';data.mkdir()
    metadata=[];description={}
    for split,count in SPLITS.items():
        rows=[]
        for i in range(count):
            row,info=group(split,i);rows.append(row);metadata.append(info)
            if i%64==0:print(f'DATA {split} {i}/{count}',flush=True)
        arrays={name:np.stack([r[name] for r in rows]) for name in rows[0]}
        for name,value in arrays.items():
            if value.dtype.kind=='f' and not np.isfinite(value).all():raise AssertionError('Nonfinite data')
        np.savez_compressed(data/(split+'.npz'),**arrays)
        description[split]=dict(groups=count,graphs=count*2,positive_graph_fraction=float(arrays['labels'].max(-1).mean()),
                                positive_node_fraction=float(arrays['labels'].mean()),
                                fields={name:dict(shape=list(v.shape),dtype=str(v.dtype)) for name,v in arrays.items()},
                                sha256=sha(data/(split+'.npz')))
    dump(data/'groups.json',metadata)
    plans={str(seed):np.random.default_rng(seed+799).integers(0,SPLITS['train'],(360,24),dtype=np.int64)
           for seed in (26,42,2026)}
    np.savez_compressed(data/'batch_plans.npz',**plans)
    sample=np.load(data/'train.npz',allow_pickle=False)
    batch={k:torch.from_numpy(sample[k][:2].copy()) for k in ('nodes','neighbors','edge_mask','edges','path_flat')}
    flat={k:v.reshape(-1,*v.shape[2:]) for k,v in batch.items()}
    labels=torch.from_numpy(sample['labels'][:2].copy())
    affected=torch.from_numpy(sample['affected'][:2].copy());wrong=torch.from_numpy(sample['wrong'][:2].copy())
    forwards=[]
    for arm in ('A_bag','B_gnn','C_path','D_local_edit','E_global_edit','F_wrong_edit'):
        model=make_model(arm,911)
        pred=model(flat).reshape(2,2,24)
        loss,parts=objective(pred,labels,affected,arm,wrong)
        loss.backward()
        if not torch.isfinite(loss) or any(t.grad is not None and not torch.isfinite(t.grad).all() for t in model.parameters()):
            raise AssertionError('Forward/gradient nonfinite')
        forwards.append(dict(arm=arm,parameters=sum(p.numel() for p in model.parameters()),loss=float(loss)))
    model=make_model('C_path',912)
    out=model(flat).reshape(2,2,24)
    base=objective(out,labels,affected,'C_path',wrong)[0]
    candidate=objective(out,labels,affected,'D_local_edit',wrong)[0]
    g0=torch.autograd.grad(base,list(model.parameters()),retain_graph=True)
    g1=torch.autograd.grad(candidate,list(model.parameters()))
    gradient_increment=sum(float((a-b).abs().sum()) for a,b in zip(g0,g1))
    if gradient_increment<=1e-8:raise AssertionError('Candidate constraint has zero gradient')
    first=make_model('D_local_edit',913);optimizer=torch.optim.AdamW(first.parameters(),lr=1e-3,weight_decay=1e-4)
    def step(model,opt):
        opt.zero_grad(set_to_none=True)
        p=model(flat).reshape(2,2,24)
        loss=objective(p,labels,affected,'D_local_edit',wrong)[0]
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
    step(first,optimizer)
    checkpoint=copy.deepcopy(dict(model=first.state_dict(),optimizer=optimizer.state_dict(),rng=torch.get_rng_state()))
    step(first,optimizer)
    second=make_model('D_local_edit',913);other=torch.optim.AdamW(second.parameters(),lr=1e-3,weight_decay=1e-4)
    second.load_state_dict(checkpoint['model'],strict=True);other.load_state_dict(checkpoint['optimizer']);torch.set_rng_state(checkpoint['rng'])
    step(second,other)
    if state_sha(first)!=state_sha(second) or not nested_equal(optimizer.state_dict(),other.state_dict()):
        raise AssertionError('CPU complete restore next-step mismatch')
    initial=[state_sha(make_model(a,26)) for a in ('C_path','D_local_edit','E_global_edit','F_wrong_edit')]
    if len(set(initial))!=1:raise AssertionError('Shared architecture initialization differs')
    old=ROOT.parent/'涡旋语义与亮度归一化对照_20261020'/'results'/'binding.json'
    old_sha='e33a8cd959b3d824cabfe8891b3d96f6aaa23d47093a15535069499f0f733e4c'
    if sha(old)!=old_sha:raise AssertionError('Original experiment binding changed')
    dump(ROOT/'preflight.json',dict(status='PASS_same_author_CPU_sanity',forwards=forwards,
                                   candidate_gradient_L1_increment=gradient_increment,
                                   shared_CDEF_initial_sha256=initial[0],
                                   CPU_optimizer_updates_executed=3,CUDA_optimizer_updates_executed=0,
                                   preflight_used_as_initialization=False,restore_next_model_optimizer_bitwise_equal=True,
                                   real_images_or_labels_used=0,classification_metrics_measured=False))
    protocol=dict(
        version=1,created_utc=datetime.now(timezone.utc).isoformat(),name='Local structural-edit response versus same-data relation baselines',
        arms=list(ARMS),seeds=[26,42,2026],steps=360,pair_batch=24,graphs_per_pair=2,
        optimizer=dict(name='AdamW',lr=.001,weight_decay=.0001,clip_norm=5.,dtype='float32',AMP=False),
        objective=dict(node_pos_weight=2.,image_pos_weight=1/3,image_weight=.25,edit_weight=.1,margin=1.,
                       D='Affected-atom logit contrast + unaffected-atom probability consistency',
                       E='Global contrast only if image label changes; image consistency otherwise',
                       F='Wrong disjoint affected set; diagnostic only'),
        input=dict(physical_arcs=24,orientations=2,node_dimensions=12,neighbors=2,max_gap=.22,min_tangent_dot=-.25,
                   path_beam_per_root=4,path_length_max=4,path_features=70,
                   primitive_and_intrinsic_noisy_geometry_supplied=True,actual_image_frontend=False,
                   invariant_pairs='Intrinsic curvature/length/confidence unchanged per physical atom; unedited observations identical',
                   nonmatched='Global spatial extent, orientation distribution and relative arrangement not matched'),
        semantics='Program max same-sign turn run>=3 on eight-arc structures, not natural auroral semantics or physical vorticity',
        classifier='Same per-atom logits define max-pooled image class and thresholded spatial support; no separate image head',
        CDEF_shared_initialization=True,all_arms_paired_batch_order=True,
        split_description=description,primary_test='test_order',threshold=.5,selection='final360 only, no dev/model/threshold selection',
        primary_metric='J=(image binary macroF1 + atom positiveF1)/2',
        gate=dict(mean_J_D_minus_C_min=.03,mean_J_D_minus_E_min=.02,seeds_D_better_C_min=2,
                  IID_image_macroF1_D_minus_C_min=-.02,other_tests_cannot_replace_primary=True),
        limits=dict(formal_gpu_wall_seconds=1200,artifact_bytes=256*1024**2,formal_optimizer_steps=6480,
                    preparation_cpu_seconds=time.process_time(),microbatch=False),
        original_binding=dict(path=str(old),sha256=old_sha),
        environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                         GPU='NVIDIA GeForce RTX2060',CUBLAS_WORKSPACE_CONFIG=':4096:8'),
        limitations=['Not original PathNN reproduction; lightweight path-aggregation baseline only',
                     'Margin/MSE/common MIL readout not new by themselves; originality not proven',
                     'D/F use known program edit correspondence as extra structured supervision',
                     'No real data, RGB, photometric noise, extracted skeleton or unseen renderer',
                     'All seeds are training repeats on one frozen program distribution'],
        stop_rule='One bounded round. Failed gate stops candidate; passed gate only supports further study, never automatic real training or novelty claim')
    files=['geometry.py','models.py','prepare_study.py','run_study.py','audit_report.py','方法草案.md','preflight.json']
    files += [str(p.relative_to(ROOT)).replace('\\','/') for p in sorted(data.glob('*'))]
    protocol['frozen_files']={name:sha(ROOT/name) for name in files}
    dump(ROOT/'protocol.json',protocol)
    dump(ROOT/'freeze_receipt.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),files=protocol['frozen_files']))
    print(json.dumps(dict(status='FROZEN',groups=sum(SPLITS.values()),formal_runs=18,formal_steps=6480,
                          protocol_sha256=sha(ROOT/'protocol.json'),cpu_seconds=time.process_time())),flush=True)


if __name__=='__main__':main()
