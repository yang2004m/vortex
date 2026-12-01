"""Run only after preceding TSCAM technical delivery; three discarded synthetic updates."""
from pathlib import Path
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[1]
PREVIOUS=ROOT.parent/'TSCAM'


def gate():
    if not (PREVIOUS/'review/completion_receipt.json').exists():
        raise RuntimeError('TSCAM technical delivery is not complete; no CATR GPU work is authorized yet')
    for name in ['worker_exit','worker_process_exit','audit_exit','supervisor_exit','train_wrapper_exit']:
        p=PREVIOUS/'review'/f'{name}.json'
        assert p.exists() and json.loads(p.read_text(encoding='utf-8-sig'))['exit_code']==0,name
    assert json.loads((PREVIOUS/'review/integrity_audit.json').read_text(encoding='utf-8'))['status']=='PASS'
    assert not (ROOT/'review/gpu_preflight.json').exists(),'Do not repeat successful preflight'
    assert not (ROOT/'review/run_start.json').exists(),'Formal run already started'


def main():
    gate()  # before importing torch or touching CUDA
    import time
    from datetime import datetime
    start_file=ROOT/'review/gpu_preflight_start.json'
    with start_file.open('x',encoding='utf-8') as f:
        json.dump({'time':datetime.now().astimezone().isoformat(),'monotonic':time.monotonic(),'pid':os.getpid()},f)
        f.flush();os.fsync(f.fileno())
    import copy
    import random
    import time
    import numpy as np
    import torch
    from common import now,read_csv,seed_all,write_json,sha
    from model_adapter import build_model,ManifestDataset,loss_from_outputs,four_maps
    assert json.loads((ROOT/'review/cpu_check.json').read_text(encoding='utf-8'))['status']=='PASS'
    torch.set_num_threads(4);seed_all(26)
    model=build_model().cuda().train();opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.05)
    scaler=torch.amp.GradScaler('cuda');torch.cuda.reset_peak_memory_stats()
    weights=torch.tensor([5475/(2*2382),5475/(2*3093)],dtype=torch.float32,device='cuda')
    attempts=[];updates=0

    def snap():
        return copy.deepcopy({'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),
             'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all()})

    def restore(state):
        model.load_state_dict(state['model'],strict=True);opt.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
        random.setstate(state['rng_python']);np.random.set_state(state['rng_numpy']);torch.set_rng_state(state['rng_torch']);torch.cuda.set_rng_state_all(state['rng_cuda'])

    def step(label):
        nonlocal updates
        opt.zero_grad(set_to_none=True)
        x=torch.randn(8,3,224,224,device='cuda')*.5;y=torch.arange(8,device='cuda')%2
        begin=time.monotonic()
        with torch.autocast('cuda',dtype=torch.float16):
            out=model(x);loss,parts=loss_from_outputs(out,y,weights)
        assert torch.isfinite(loss) and all(torch.isfinite(v) for v in parts.values())
        scaler.scale(loss).backward();old=scaler.get_scale();scaler.step(opt);scaler.update();torch.cuda.synchronize()
        ok=scaler.get_scale()>=old;updates+=int(ok)
        attempts.append({'time':now(),'label':label,'synthetic':True,'updated':ok,'loss':loss.item(),
           'loss_components':{k:v.item() for k,v in parts.items()},'scale_before':old,'scale_after':scaler.get_scale(),'seconds':time.monotonic()-begin})
        write_json(ROOT/'review/preflight_attempts.json',{'attempts':attempts,'actual_synthetic_updates':updates})
        return ok

    while not step('first_success'):
        assert len(attempts)<=12,'AMP fixture skip budget'
    first=snap();fixture=ROOT/'review/discarded_preflight_full_state.pt';torch.save(first,fixture)
    while True:
        before=snap()
        if step('next_step_reference'):break
        assert len(attempts)<=16,'AMP fixture skip budget'
    reference=copy.deepcopy(model.state_dict());restore(before)
    assert step('explicit_synthetic_restore_replay')
    for k,v in model.state_dict().items():assert torch.equal(v,reference[k]),'Restored update differs: '+k
    assert updates==3
    opt.zero_grad(set_to_none=True);model.eval()
    with torch.no_grad():
        rows=read_csv(ROOT/'data/train_5475.csv')[:8]
        x=torch.stack([ManifestDataset([r])[0][0] for r in rows]).cuda()
        out,maps,_=four_maps(model,x,1)
        assert out.shape==(8,2) and all(v.shape==(8,1,14,14) and torch.isfinite(v).all() for v in maps.values())
    result={'status':'PASS','time':now(),'synthetic_actual_updates_discarded':3,
       'synthetic_AMP_skips':sum(not a['updated'] for a in attempts),'synthetic_attempts':len(attempts),
       'explicit_synthetic_replay_updates':1,'real_preflight_optimizer_updates':0,'real_image_forward_images':8,
       'full_model_optimizer_scaler_RNG_restore_next_step':'bitwise tensor match PASS',
       'fixture_sha256':sha(fixture),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
       'successful_step_seconds':[a['seconds'] for a in attempts if a['updated']],
       'formal_initialization':'fresh seed26; every preflight weight discarded'}
    write_json(ROOT/'review/gpu_preflight.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
