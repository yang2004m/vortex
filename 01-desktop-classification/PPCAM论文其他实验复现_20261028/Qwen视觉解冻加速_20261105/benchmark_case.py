"""Discarded parity/throughput fixture. Does not load any trained task checkpoint."""
import argparse,collections,gc,time,traceback,copy
from pathlib import Path
import numpy as np,torch
from fast_common import original,read,write,seed,utc
from fast_online import FastOnline
from online import Online,source_micro_loss
from model import Model,real_loss
from train_worker import update
STATE={}

def gather(net,bank,ids,kind,features=False):
    net.zero_grad(set_to_none=True);bank.vision.zero_grad(set_to_none=True);micro=bank.c['micro_batch'];loss_value=0.;ff=[]
    npos=int(bank.target(ids,'source')['positive'].sum()) if kind=='source' else 0
    for s in range(0,len(ids),micro):
        sub=ids[s:s+micro];f=bank.encode(sub,True)
        if features:ff.append(f.detach().cpu())
        bank.counts['head_images_started']+=len(sub);o=net(f);bank.counts['head_images_completed']+=len(sub);t=bank.target(sub,kind)
        if kind=='source':loss,_=source_micro_loss(o,t,bank.c['task'],npos,len(ids))
        else:loss,_=real_loss(o,t,bank.c['task']);loss=loss*len(sub)/len(ids)
        loss.backward();loss_value+=float(loss.detach())
    gradients={n:p.grad.detach().cpu().clone() for prefix,mod in [('task.',net),('visual.',bank.vision)] for name,p in mod.named_parameters() if p.grad is not None for n in [prefix+name]}
    return loss_value,gradients,torch.cat(ff) if ff else None

def compare(reference,net,bank):
    a=b=d=dot=0.;seen=set()
    for prefix,mod in [('task.',net),('visual.',bank.vision)]:
        for name,p in mod.named_parameters():
            n=prefix+name
            if p.grad is None:assert n not in reference;continue
            assert n in reference;seen.add(n);x=reference[n].to(p.device);y=p.grad.float()
            a+=float(x.square().sum());b+=float(y.square().sum());d+=float((x-y).square().sum());dot+=float((x*y).sum())
    assert seen==set(reference)
    return dict(relative_l2=(d/max(a,1e-30))**.5,cosine=dot/max((a*b)**.5,1e-30))

def timed(net,bank,ids,replay=None):
    bank.phase('adapt' if replay is not None else 'source',1 if replay is not None else 3)
    groups=[dict(params=[p for p in net.parameters() if p.requires_grad],lr=1e-4,name='task')]+bank.groups()
    opt=torch.optim.AdamW(groups,weight_decay=1e-4);times=[]
    for j in range(5):
        torch.cuda.synchronize();start=time.perf_counter();loss,ng=update(net,bank,opt,ids,'real' if replay is not None else 'source',replay)
        torch.cuda.synchronize();dt=time.perf_counter()-start
        bank.counts['discarded_optimizer_updates']+=1
        if j:times.append(dt)
    peak=torch.cuda.max_memory_allocated();del opt
    return dict(effective_update_seconds=float(np.median(times)),all_seconds=times,peak_allocated_bytes=peak)

def main(a):
    out=Path(a.out);out.mkdir(exist_ok=False);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    c=next(x for x in original.rows() if x['id']==a.mode and x['seed']==26);seed(26);net=Model(c['task'],26).cuda();net_initial=copy.deepcopy(net.state_dict())
    counts=collections.Counter();STATE['original_counts']=counts;bank=Online(c,counts);bank.phase('source',3)
    st=bank.ids('synthetic','train');rt=bank.ids('real','train')
    syn=np.array([int(i) for y in (0,1) for i in [i for i in st if int(bank.targets['labels'][i])==y][:8]])
    real=np.array([int(i) for y in (0,1) for i in [i for i in rt if int(bank.targets['labels'][i])==y][:4]])
    reference_loss,grads,features=gather(net,bank,syn,'source',True)
    # Benchmark original effective batch before discarding the fixture model.
    net.zero_grad(set_to_none=True);bank.vision.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();baseline=timed(net,bank,syn)
    counts_reference=dict(counts);del bank;gc.collect();torch.cuda.empty_cache();net.load_state_dict(net_initial);net.zero_grad(set_to_none=True)
    fastc={**c,'micro_batch':a.micro,'gradient_checkpointing':a.checkpoint,'vision_micro_batch':2,'cache_device':'cuda'}
    counts=collections.Counter();STATE['fast_counts']=counts;bank=FastOnline(fastc,counts);bank.phase('source',3);frozen_sha=bank.fingerprint(True)
    fast_loss,unused,ff=gather(net,bank,syn,'source',True);del unused
    gradient=compare(grads,net,bank);diff=(features-ff).float();feature_error=float(diff.norm()/features.float().norm().clamp_min(1e-12));loss_error=abs(fast_loss-reference_loss)/max(abs(reference_loss),1e-12)
    tolerance=dict(feature_relative_l2=.005,gradient_relative_l2=.03,gradient_cosine_min=.999,loss_relative=.005)
    parity=dict(feature_relative_l2=feature_error,loss_reference=reference_loss,loss_fast=fast_loss,loss_relative=loss_error,gradient=gradient,tolerance=tolerance)
    write(out/'parity.json',parity)
    assert feature_error<=.005 and loss_error<=.005 and gradient['relative_l2']<=.03 and gradient['cosine']>=.999,'BF16 parity tolerance failed'
    del grads,features,ff,diff;net.zero_grad(set_to_none=True);bank.vision.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats()
    accelerated=timed(net,bank,syn)
    # Real8+replay8 has the same effective objective and batch normalization as the original.
    torch.cuda.reset_peak_memory_stats();adapt=timed(net,bank,real,syn[:8])
    assert bank.fingerprint(True)==frozen_sha,'Frozen parameters changed in accelerated fixture'
    n=len(bank.rows);stored_bytes=0
    if a.mode=='U0':stored_bytes=(n+2)*196*2560*2
    if a.mode=='U3':stored_bytes=(n+2)*784*1024*4
    current_cache_bytes=sum(v.numel()*v.element_size() for v in bank.cache.values())
    projected=max(accelerated['peak_allocated_bytes'],adapt['peak_allocated_bytes'])+max(0,stored_bytes-current_cache_bytes)
    total=torch.cuda.get_device_properties(0).total_memory;assert projected<=total*.88,'Projected complete cache exceeds88% VRAM'
    write(out/'receipt.json',dict(status='PASS',utc=utc(),mode=a.mode,micro=a.micro,checkpoint=a.checkpoint,
        parity=parity,original_source=baseline,fast_source=accelerated,fast_adapt=adapt,source_speedup=baseline['effective_update_seconds']/accelerated['effective_update_seconds'],
        projected_full_cache_vram_bytes=projected,total_vram_bytes=total,cache_complete_rows=n,original_fixture_counts=counts_reference,fast_fixture_counts=dict(counts),
        all_fixture_updates_discarded=True,formal_optimizer_updates=0))
    print('PASS',a.mode,a.micro,a.checkpoint,'source speedup',baseline['effective_update_seconds']/accelerated['effective_update_seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['U0','U3','U6'],required=True);p.add_argument('--micro',type=int,required=True);p.add_argument('--checkpoint',action='store_true');p.add_argument('--out',required=True);a=p.parse_args()
    try:main(a)
    except BaseException:
        write(Path(a.out)/'failure.json',dict(utc=utc(),error=traceback.format_exc(),fixture_state=STATE,formal_optimizer_updates=0,automatic_training_retry=False));traceback.print_exc();raise SystemExit(1)
