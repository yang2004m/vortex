"""Discarded CPU integration tests; no formal experiment is launched."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
from datetime import datetime
import ast
import numpy as np,torch
from common import ROOT,read,write,binding,sha,utc,state_digest
from worker import train
from network import Model
from infer import decode

def main():
    torch.set_num_threads(2)
    for p in ROOT.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    c=read(ROOT/'config.json');small={**c,'source_epochs':1,'real_epochs':1,'batch_size':2,'micro_batch':1,'amp':False}
    data={}
    for phase,name in [('source','synthetic'),('real','real')]:
        rows=read(ROOT/'data'/(name+'.json'))
        data[phase]=[next(r for r in rows if r['split']==s and r['label']==y) for s in ['train','validation'] for y in [0,1]]
    run=ROOT/'checks'/('flow_fixture_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));run.mkdir()
    write(run/'source_binding.json',binding())
    for arm in c['arms']:train(run,arm,torch.device('cpu'),small,data)
    receipts=[read(run/arm/'training_receipt.json') for arm in c['arms']]
    assert receipts[0]['initial_state_sha256']==receipts[1]['initial_state_sha256']
    assert receipts[0]['real_order_sha256']==receipts[1]['real_order_sha256']
    for arm,tr in zip(c['arms'],receipts):
        cp=torch.load(run/arm/'real_final.pt',map_location='cpu',weights_only=False)
        m=Model(small);m.load_state_dict(cp['model'],strict=True);assert state_digest(m)==tr['final_state_sha256']
    a=np.zeros((20,20),dtype=np.float32);a[9:11,8:12]=1
    b,_,_=decode(a,440,440,.2);assert len(b)==1 and b[0]['xyxy'][0]<b[0]['xyxy'][2]
    assert decode(np.zeros_like(a),440,440,.2)[0]==[]
    saved={str(p.relative_to(run)):sha(p) for p in run.rglob('*.pt')}
    # Remove only this test's discarded checkpoints after reload verification.
    for p in run.rglob('*.pt'):p.unlink()
    write(run/'fixture_receipt.json',{'status':'PASS','utc':utc(),'fixture_only':True,
        'discarded_cpu_updates':sum(r['counts']['optimization_updates'] for r in receipts),
        'formal_updates':0,'gpu_forwards':0,'temporary_checkpoint_sha256':saved,
        'all_temporary_weights_deleted':True,'two_fresh_initial_states_equal':True,'real_order_equal':True})
    write(ROOT/'checks/flow_test_latest.json',{'path':str(run),'status':'PASS','utc':utc()})
    print('TWO-ARM CPU FLOW PASS '+str(run),flush=True)

if __name__=='__main__':main()
