"""Finite, discarded GPU head checks; never counted as formal training."""
import copy,time
from pathlib import Path
import numpy as np
import torch
from common import ROOT,read,write,sha,utc
from network import Model
from losses import source_loss
from runtime import cuda,seed,memory
from train import Loader,digest
from inputs import PRIOR
def run(out):
    out=Path(out);out.mkdir(exist_ok=False);c=read(ROOT/'config.json');dev=cuda();seed(26)
    rows=read(ROOT/'data/reuse_01/synthetic.json')['rows'];byid={r['id']:r for r in rows}
    batch=rows[:8];batch=batch+[byid[r['pair_id']] for r in batch];loader=Loader();f=loader(batch,dev)
    result=[];forward_images=updates=0
    for arm in c['arms']:
        m=Model(arm,c['epsilon']).to(dev);cp=torch.load(PRIOR/'best.pt',map_location='cpu',weights_only=False);m.geom.load_state_dict(cp['head'])
        opt=torch.optim.AdamW(m.parameters(),lr=1e-4)
        t=time.monotonic()
        for i in range(2):
            opt.zero_grad(set_to_none=True);o=m(f);forward_images+=len(batch);loss,_=source_loss(o,batch,c,pair=arm=='SP')
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step();updates+=1
        saved=copy.deepcopy(m.state_dict());saved_opt=copy.deepcopy(opt.state_dict())
        def next_update():
            opt.zero_grad(set_to_none=True);o=m(f);value,_=source_loss(o,batch,c,pair=arm=='SP');value.backward();opt.step();return float(value.detach()),digest(m)
        l1,d1=next_update();forward_images+=len(batch);updates+=1
        m.load_state_dict(saved);opt.load_state_dict(saved_opt)
        l2,d2=next_update();forward_images+=len(batch);updates+=1
        assert l1==l2 and d1==d2
        result.append({'arm':arm,'loss_after2':float(loss.detach()),'replay_next_step_exact':True,'seconds':time.monotonic()-t})
        memory();del m,opt
    write(out/'receipt.json',{'status':'GPU_HEAD_PREFLIGHT_PASS','utc':utc(),'head_forward_images':forward_images,
        'discarded_optimization_updates':updates,'explicit_restore_replay_updates':len(c['arms']),
        'new_encoder_forward_images':0,'formal_updates':0,'checks':result,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
        'checkpoint_initialized_from_sha256':sha(PRIOR/'best.pt')})
    print('GPU PREFLIGHT PASS '+str(result),flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();run(a.out)
