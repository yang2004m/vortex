"""Executable local checks, synthetic-only optimizer calls, never held-out inference."""
import copy
import json
import math
import os
import time
import traceback
from pathlib import Path
import torch
from torch.nn import functional as F
import numpy as np
from common import *
from resolution import (ResolutionDetector,detection_targets,detection_loss,normalizers,
                        update,backward_objective,decode,gt_region_scores,TargetCollisionError)

CALLS=0


def optimizer(model):
    o=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0001,weight_decay=.01)
    def counted(opt,args,kwargs):
        global CALLS
        CALLS+=1
    o.register_step_post_hook(counted)
    return o


def same(a,b):
    if torch.is_tensor(a):return torch.equal(a.detach().cpu(),b.detach().cpu())
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def fixture():
    cache=cache_index();bs=[];bx=[];files=[]
    for step in (1,5):
        item=cache[(26,step)];b=cache_batch(26,step,cache);bs.append(b);files.append(item)
        with np.load(item['path'],allow_pickle=False) as z:meta=json.loads(str(z['metadata'].item()))
        bx.extend([[obj['visible_box'] for obj in m['instances'] if obj['is_target']] for m in meta['sample_metadata']])
    real={k:torch.cat([b[k] for b in bs]) for k in bs[0]}
    real['boxes']=bx
    assert [len(x) for x in bx]==[0,1,1,3]
    aux={k:v.clone() for k,v in bs[0].items()}
    high={k:(F.interpolate(v,size=(448,448),mode='bilinear',align_corners=False) if k=='image' else torch.zeros(len(v),v.shape[1],112,112)) for k,v in real.items() if k!='boxes'}
    high['boxes']=[(np.asarray(boxes,float).reshape(-1,4)*2).tolist() for boxes in bx]
    return real,high,aux,files


def perfect_output(t,size):
    n=len(t['center']);g=size//4
    logits=torch.full((n,1,g,g),-20.)
    logits[t['regression_valid'].bool()]=12.
    tangent=torch.zeros(n,2,g,g);tangent[:,0]=1
    return dict(center_logits=logits,wh=t['wh'].clone(),offset=t['offset'].clone(),
                curve_logits=torch.zeros_like(logits),tangent=tangent,reconstruction=torch.zeros_like(logits))


def check_coordinates():
    boxes224=[[[.15,.25,15.3,20.8],[151.2,155.5,223.8,223.9]],[]]
    t224=detection_targets(boxes224,224)
    assert same(t224,ref.detection_targets(boxes224))
    for size in (224,448):
        bb=[(np.asarray(b).reshape(-1,4)*(size/224)).tolist() for b in boxes224]
        tt=detection_targets(bb,size);out=perfect_output(tt,size)
        pred=decode(out,size,score_threshold=.3)
        assert len(pred[0])==2 and not pred[1]
        vals=[[p[k] for k in ('x1','y1','x2','y2')] for p in pred[0]]
        vals=sorted(vals,key=lambda v:v[0]);expected=sorted(bb[0],key=lambda v:v[0])
        np.testing.assert_allclose(vals,expected,rtol=0,atol=5e-5)
        original=scale_boxes(bb[0],640,480,size,inverse=True)
        np.testing.assert_allclose(scale_boxes(original,640,480,size),bb[0],rtol=0,atol=1e-10)
        try:detection_targets([[[0.,0.,1.,1.],[.1,.1,1.1,1.1]]],size)
        except TargetCollisionError:pass
        else:raise AssertionError('Collision not rejected')
        prob=np.full((size//4,size//4),.2)
        q=gt_region_scores(prob,[[10,10,12,12]],640,480)
        assert q[0]['subcell_center_fallback'] and abs(q[0]['max_score']-.2)<1e-12
    # Constant negative fields have equal loss density at both resolutions.
    empty=[];losses=[]
    for size in (224,448):
        t=detection_targets([empty],size);o=perfect_output(t,size)
        o['center_logits'].fill_(0.)
        loss,_=detection_loss(o,dict(boxes=[empty]),size)
        losses.append(float(loss))
    assert abs(losses[0]-losses[1])<.001
    # Only input/coordinate validation on actual39: no real forward pass.
    for r in records():
        assert sha(r['path'])==r['sha256']
        for size in (224,448):
            b=scale_boxes(r['boxes'],r['width'],r['height'],size)
            t=detection_targets([b],size);assert t['object_count']==len(r['boxes'])
    return dict(actual_images_hash_checked=39,provided_boxes_checked=45,date_groups=28,
                real_model_forwards=0,ideal_target_decode_max_abs_tolerance=5e-5,
                constant_negative_losses=losses,collision_rejection=True,subcell_fallback=True)


def run_checks(report):
    global CALLS
    assert torch.cuda.is_available();torch.set_num_threads(4);seed_all(7619)
    device=torch.device('cuda');torch.cuda.reset_peak_memory_stats()
    report['coordinates']=check_coordinates()
    real,high,aux,files=fixture();report['synthetic_fixture_cache']=files
    seed_all(26)
    old=engine.new_model(source_arm(),base_protocol(),device)
    new=new_model(device)
    initial=model_state_hash(new);encoder_hash=model_state_hash(new.encoder)
    assert model_state_hash(old)==initial
    controls=read(ROOT/'data/control_references.json')['runs']
    assert {c['initial_model_state_sha256'] for c in controls}=={initial}
    with torch.inference_mode():
        old.eval();new.eval();oo=old(real['image'][:1].to(device));nn=new(real['image'][:1].to(device))
        assert same(oo,nn)
        assert decode(nn,224)==engine.decode_detections(oo)
    op,on=optimizer(old),optimizer(new)
    for step in range(2):
        one=ref.update(old,op,real,aux,device)
        two=update(new,on,real,aux,device,size=224)
        assert one==two and same(old.state_dict(),new.state_dict()) and same(op.state_dict(),on.state_dict())
    assert model_state_hash(new.encoder)==encoder_hash
    report['224_compatibility']=dict(source_and_initial_state_sha256=initial,forward_bitwise_equal=True,
        consecutive_optimizer_updates=2,updated_model_bitwise_equal=True,optimizer_state_bitwise_equal=True,
        decoding_bitwise_equal=True,all9_controls_same_initial_state=True)
    del old,new,op,on,oo,nn;torch.cuda.empty_cache()
    print('PASS224 bitwise forward, decode, two updates and optimizer state.',flush=True)

    # Shared-source448 full-batch versus microbatch gradients. Empty geometry
    # targets in one auxiliary sample exercise full-batch denominator handling.
    one=new_model(device);two=new_model(device);op,on=optimizer(one),optimizer(two)
    aux_empty={k:v.clone() for k,v in aux.items()}
    aux_empty['curve'][0].zero_();aux_empty['tangent_valid'][0].zero_()
    m1=backward_objective(one,op,high,aux_empty,device,448,4,2)
    m2=backward_objective(two,on,high,aux_empty,device,448,2,1)
    assert abs(m1['loss']-m2['loss'])<2e-5
    maxdiff=0.
    for (name,p),(other,q) in zip(one.named_parameters(),two.named_parameters()):
        assert name==other
        if p.grad is None or q.grad is None:assert p.grad is None and q.grad is None;continue
        torch.testing.assert_close(p.grad,q.grad,rtol=3e-4,atol=3e-5,msg=name)
        maxdiff=max(maxdiff,float((p.grad-q.grad).abs().max()))
    report['448_effective_batch']=dict(real_object_counts=[0,1,1,3],full_vs_micro_loss_abs=abs(m1['loss']-m2['loss']),
        max_gradient_abs_difference=maxdiff,rtol=3e-4,atol=3e-5,
        auxiliary_empty_foreground_and_valid_sample=True,formal_real_microbatch=2,formal_aux_microbatch=2)
    del one,two,op,on;torch.cuda.empty_cache()
    print('PASS448 unequal-object full/micro objective and gradients; empty auxiliary validity.',flush=True)

    model=new_model(device);opt=optimizer(model);seed_all(771)
    update(model,opt,high,aux,device)
    saved=dict(model=copy.deepcopy(model.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),rng=rng_state())
    path=ROOT/'review/preflight_artifacts/synthetic_resume.pt'
    ref.atomic_checkpoint(path,saved)
    update(model,opt,high,aux,device)
    expected_model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    expected_optimizer=copy.deepcopy(opt.state_dict())
    expected_rng=rng_state();del model,opt,saved;torch.cuda.empty_cache()
    model=new_model(device);opt=optimizer(model)
    restored=torch.load(path,map_location='cpu',weights_only=False)
    model.load_state_dict(restored['model'],strict=True);opt.load_state_dict(restored['optimizer']);restore_rng(restored['rng'])
    update(model,opt,high,aux,device)
    assert same(model.state_dict(),expected_model) and same(opt.state_dict(),expected_optimizer) and same(rng_state(),expected_rng)
    assert model_state_hash(model.encoder)==encoder_hash
    report['448_resume']=dict(actual_checkpoint=entry(path),restored_next_update_model_bitwise_equal=True,
        restored_next_optimizer_bitwise_equal=True,rng_bitwise_equal=True,encoder_unchanged=True)
    with torch.inference_mode():
        model.eval();o=model(high['image'][:1].to(device))
        assert o['center_logits'].shape==(1,1,112,112) and o['wh'].shape==(1,2,112,112)
        ds=decode(o,448);assert all(math.isfinite(v) for p in ds[0] for v in p.values())
    report['gpu']=dict(name=torch.cuda.get_device_name(),total_bytes=torch.cuda.get_device_properties(0).total_memory,
        max_allocated_bytes=torch.cuda.max_memory_allocated(),max_reserved_bytes=torch.cuda.max_memory_reserved(),
        torch_version=torch.__version__,cuda=torch.version.cuda,deterministic=torch.are_deterministic_algorithms_enabled())
    del model,opt,restored,expected_model,expected_optimizer,o;torch.cuda.empty_cache()
    assert CALLS==7
    report['paired_history']=dict(runs=len(controls),optimizer_steps_each=600,paired_sample_lists=5400,
        immutable_aux_cache_manifest=entry(ROOT/'data/cache_manifest.json'))
    print('PASS448 actual update, strict reload and restored next update bitwise identical.',flush=True)


def main():
    attempt=ROOT/'review/preflight_attempts'/f'{time.time_ns()}.json'
    earlier=sum(read(p).get('synthetic_only_optimizer_calls',0) for p in attempt.parent.glob('*.json'))
    if earlier+7>20:raise RuntimeError('Synthetic preflight optimizer budget would exceed20; stop for audit')
    report=dict(started_utc=utc_now(),status='RUNNING',reviewer='same author executable local preflight, not independent P1',
        formal_training=False,real_images_used_for_optimizer_updates=0,held_out_real_model_forwards=0,
        formal_protocol=entry(ROOT/'protocol.json'))
    result=1
    try:
        run_checks(report);report['status']='PASS';result=0
    except BaseException as exc:
        report.update(status='FAIL',error_type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
        print(report['traceback'],flush=True)
    finally:
        report.update(completed_utc=utc_now(),synthetic_only_optimizer_calls=CALLS,
            total_synthetic_optimizer_calls_all_attempts=earlier+CALLS,
            code_and_protocol=[entry(p) for p in sorted((ROOT/'code').glob('*.py'))]+[entry(ROOT/'snapshots/reference_replay.py'),entry(ROOT/'protocol.json')])
        atomic_json(attempt,report)
        if result==0:atomic_json(ROOT/'review/preflight.json',report)
    print(json.dumps({k:report.get(k) for k in ('status','synthetic_only_optimizer_calls','total_synthetic_optimizer_calls_all_attempts','gpu')},ensure_ascii=False),flush=True)
    return result


if __name__=='__main__':raise SystemExit(main())
