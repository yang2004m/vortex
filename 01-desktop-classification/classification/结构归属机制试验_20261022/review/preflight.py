"""Meaningful implementation checks without performing optimizer updates."""
from pathlib import Path
import copy
import io
import json
import hashlib
import sys
import os
import argparse
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'code'))
from data import build_dataset
from model import GroupingTransformer, compute_losses

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
parser=argparse.ArgumentParser();parser.add_argument('--device',default='cpu');args=parser.parse_args()
device=torch.device(args.device)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
protocol=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
dataset=build_dataset(protocol)
batch={k:v[:4].to(device) for k,v in dataset['train'].items()}
torch.manual_seed(26)
model=GroupingTransformer(protocol['model']).to(device)
model.eval()
initial=copy.deepcopy(model.state_dict())
out=model(batch['x'],batch['valid'])
assert out['member_logits'].shape==batch['target'].shape
assert out['class_logits'].shape==batch['cls'].shape
assert all(torch.isfinite(v).all() for v in out.values())
marker=batch['valid']&(batch['x'][...,24]>.5)
assert torch.all(marker.sum(-1)==1)
terminal=(out['member_logits']*marker).sum(-1)
assert torch.equal(terminal,out['class_logits'])

checks={}
for arm in ('A','B','C'):
    model.zero_grad(set_to_none=True)
    outputs=model(batch['x'],batch['valid'])
    losses=compute_losses(outputs,batch,arm,pair_weight=.25,pair_margin=2.)
    losses['total'].backward()
    grads=[p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads)>0
    checks[arm]={k:float(v.detach()) for k,v in losses.items()}

# Independent scalar reference of the pair objective, including group denominators.
logits=out['member_logits'].detach().cpu().numpy();tar=batch['target'].cpu().numpy()
ids=batch['main_id'].cpu().numpy();valid=batch['valid'].cpu().numpy();values=[]
for f in range(len(logits)):
    left={int(ids[f,0,n]):n for n in np.flatnonzero(valid[f,0]&(ids[f,0]>=0))}
    right={int(ids[f,1,n]):n for n in np.flatnonzero(valid[f,1]&(ids[f,1]>=0))}
    changed=[];stable=[]
    for key,i in left.items():
        j=right[key];d=float(logits[f,1,j]-logits[f,0,i]);dy=float(tar[f,1,j]-tar[f,0,i])
        if dy:
            changed.append(float(np.logaddexp(0.,2.-np.sign(dy)*d)))
        else:
            a=abs(d);stable.append(.5*a*a if a<1 else a-.5)
    assert len(changed)==2 and len(stable)==16
    values.append(.5*(np.mean(changed)+np.mean(stable)))
manual=float(np.mean(values))
computed=float(compute_losses(out,batch,'C')['pair'].detach())
assert abs(manual-computed)<2e-6,(manual,computed)

# Arbitrary input-node order must not create a class/membership shortcut.
torch.manual_seed(91)
order=torch.randperm(batch['x'].shape[2]);inverse=torch.argsort(order)
permuted=model(batch['x'][:,:,order],batch['valid'][:,:,order])
permutation_error=float((permuted['member_logits'][:,:,inverse]-out['member_logits']).abs()[batch['valid']].max())
class_error=float((permuted['class_logits']-out['class_logits']).abs().max())
assert max(permutation_error,class_error)<2e-5

# Strict state round-trip; no claim of post-update optimizer recovery is made.
buffer=io.BytesIO();torch.save({'model':initial,'rng':torch.get_rng_state()},buffer)
buffer.seek(0);saved=torch.load(buffer,weights_only=False)
clone=GroupingTransformer(protocol['model']).to(device);clone.load_state_dict(saved['model'],strict=True);clone.eval()
restored=clone(batch['x'],batch['valid'])
assert torch.equal(restored['member_logits'],out['member_logits'])
assert all(torch.equal(initial[k],model.state_dict()[k]) for k in initial)
result={'status':'PASS','optimizer_updates':0,'scope':f'{device} forward/backward and initial-state strict round-trip only',
        'shape_and_terminal_binding':True,'finite_gradients':True,'node_permutation_max_error':permutation_error,
        'class_permutation_max_error':class_error,'pair_manual':manual,'pair_torch':computed,
        'strict_initial_round_trip_bitwise':True,'losses':checks,
        'source_sha':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'code').glob('*.py')}}
(ROOT/'review'/('preflight.json' if device.type=='cpu' else 'preflight_cuda.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
