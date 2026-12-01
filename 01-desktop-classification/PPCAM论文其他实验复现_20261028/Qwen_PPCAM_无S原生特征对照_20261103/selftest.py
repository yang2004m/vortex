"""Discarded CPU end-to-end fixture; no CUDA preflight or formal training."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
from datetime import datetime
import copy,ast
import numpy as np
import torch
from common import ROOT,read,write,sha,utc,binding
from network import Model
from runtime import classify
from detection import decode
import worker,audit,report
def main():
    torch.set_num_threads(2);c=read(ROOT/'config.json');prep=read(ROOT/'checks/preparation.json')
    for p in list(ROOT.glob('*.py'))+list((ROOT/'vendor').glob('*.py')):ast.parse(p.read_text(encoding='utf-8-sig'))
    processes=[]
    def check(name,kind,path,pe,expected,**extra):
        r={'name':name,'type':kind,'path':path,'pe_subsystem':pe,'alive':True,**extra};a,reason=classify(r);assert a==expected,(r,a);processes.append({'fixture':r,'decision':a,'reason':reason})
    for name in ['promecefpluginhost.exe','AweSun.exe','PowerToys.CommandPalette.exe','msedgewebview2.exe']:
        check(name,'C+G','C:/Program Files/desktop/'+name,2,'desktop')
    check('new_signed_browser_helper.exe','C+G','C:/Program Files/App/new_signed_browser_helper.exe',2,'desktop')
    check('python.exe','C+G','D:/python.exe',3,'blocked');check('pythonw.exe','C+G','D:/pythonw.exe',2,'blocked')
    check('awesun.exe','C','C:/Program Files/App/awesun.exe',2,'blocked')
    check('unknown.exe','C+G',None,None,'blocked',query_error=5)
    check('dwm.exe','C+G',None,None,'desktop',alive=None,query_error=5,native_snapshot_verified=True)
    check('exited.exe','C+G',None,None,'exited',alive=False)
    # Inference can decode two separate targets; NMS removes overlapping duplicate proposals.
    scores=np.zeros((1,14,14),np.float32);scores[0,3,3]=.9;scores[0,10,10]=.8;boxes=np.zeros((1,14,14,4),np.float32);boxes[0,3,3]=[.1,.1,.3,.3];boxes[0,10,10]=[.6,.6,.8,.8]
    assert len(decode(scores,boxes,.5,c)[0])==2
    a=Model('direct',c);b=Model('residual_psam',c);feature=torch.randn(2,2560,14,14)
    oa=a(feature);ob=b(feature)
    for k in ['objectness','boxes','class_score','presence_score']:assert torch.equal(oa[k],ob[k]),'Zero output projection must preserve direct prediction initial state'
    assert ob['delta_ratio'].eq(0).all() and not any('semantic' in n for n,_ in b.named_parameters())
    # Independent class loss alone does not pretend to directly train the box/objectness heads.
    ob['class_score'].sum().backward();assert b.objectness.weight.grad is None and b.box.weight.grad is None
    assert b.up.weight.grad is not None and b.up.weight.grad.abs().sum()>0
    source=read(ROOT/'data/source.json')['rows'];real=read(ROOT/'data/real.json')
    src=[copy.deepcopy(next(r for r in source if r['split']==s and r['label']==lab)) for s in ['train','validation','test'] for lab in [0,1]]
    rr=[copy.deepcopy(next(r for r in real['rows'] if r['split']==s and r['label']==lab)) for s in ['train','validation','test_unboxed'] for lab in [0,1]]
    known=[copy.deepcopy(next(r for r in real['known_box_development'] if r['label']==lab)) for lab in [0,1]]
    work=ROOT/'checks'/f'cpu_fixture_{datetime.now():%Y%m%d_%H%M%S_%f}';fixture=work/'fixture_root';run=work/'fixture_run';run.mkdir(parents=True)
    cfg=copy.deepcopy(c);cfg.update(source_epochs=1,real_epochs=1,source_batch=2,real_batch=2,replay_batch=2,source_updates=1,real_updates=1)
    write(fixture/'config.json',cfg);write(fixture/'data/source.json',{'rows':src});write(fixture/'data/real.json',{'rows':rr,'known_box_development':known})
    write(fixture/'data/training.json',{'source':[r for r in src if r['split']=='train'],'real':[{k:v for k,v in r.items() if k in ['id','image','image_sha256','date','split','label']} for r in rr if r['split']=='train']})
    write(fixture/'data/schedule.json',[{'phase':'source','epoch':1,'source_indices':[0,1]},{'phase':'real','epoch':1,'source_indices':[0,1],'real_indices':[0,1]}])
    for f in ['input_binding.json','real_feature_binding.json']:write(fixture/'data'/f,read(ROOT/'data'/f))
    write(run/'config.json',cfg);write(run/'source_binding.json',binding());write(run/'input_integrity.json',{'status':'PASS','fixture_only':True})
    write(run/'FIXTURE_ONLY.json',{'device':'cpu','formal_training':False,'GPU_work':False})
    worker.ROOT=fixture;worker.preflight(run,torch.device('cpu'))
    for arm in cfg['arms']:
        worker.train(run,arm,torch.device('cpu'),fixture=True)
        cp=torch.load(run/arm/'real_final.pt',map_location='cpu',weights_only=False);assert cp['state']['updates']==2 and cp['optimizer']['state']
    audit.outputs(run,fixture=True);report.report(run)
    assert sha(ROOT.parent/'001.md')==prep['doc001_sha256_before'],'001.md must remain unchanged during code preparation'
    write(ROOT/'checks/selftest.json',{'status':'PASS','utc':utc(),'source_binding':binding(),'fixture':str(work),'process_cases':processes,'independent_head_gradient_verified':True,
        'zero_init_residual_preserves_direct_predictions':True,'two_target_decoding_pass':True,'optimizer_rng_selection_audit_report_pass':True,
        'discarded_cpu_updates':6,'GPU_preflight_executed':False,'formal_training_started':False,'encoder_forwards':0,'001_md_unchanged':True})
    print('CPU SELFTEST PASS: 6 discarded CPU updates; 0 CUDA work; 001.md unchanged',flush=True)
if __name__=='__main__':main()
