"""CPU-only small real-feature workflow fixture; never launches a formal GPU run."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import copy,shutil
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from common import ROOT,OLD,PRIOR,read,write,sha,utc,binding
from spatial import Targets,balanced_spatial_loss
import worker,audit,report

def main():
    torch.set_num_threads(2);prep=read(ROOT/'checks/preparation.json');assert prep['status']=='CPU_PASS_VISUAL_REVIEWED'
    source=read(ROOT/'data/source.json')['rows'];tc=Targets();b=[next(r for r in source if r['split']=='train' and r['label']==lab) for lab in [0,1]]
    t=tc(b,'cpu');z=torch.zeros_like(t,requires_grad=True);value,_=balanced_spatial_loss(z,t);value.backward()
    assert (z.grad[t<0]==0).all() and (z.grad[t==1]<0).all() and (z.grad[t==0]>0).all()
    altered=z.detach().clone();altered[t<0]=100.;v2,_=balanced_spatial_loss(altered,t);assert torch.equal(value.detach(),v2)
    work=ROOT/'checks'/('cpu_smoke_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));work.mkdir(exist_ok=False)
    fixture=work/'fixture_root';fixtureold=work/'fixture_old';run=work/'fixture_run';run.mkdir()
    config=read(ROOT/'config.json');config.update(epochs=2,batch_size=2,max_updates=2)
    rows=[]
    for split in ['train','validation','test']:
        for lab in [0,1]:rows.append(copy.deepcopy(next(r for r in source if r['split']==split and r['label']==lab)))
    write(fixture/'config.json',config);write(fixture/'data/source.json',{'rows':rows})
    allbound=read(ROOT/'data/input_binding.json');paths={v for r in rows for v in [r['image'],r['feature'],r.get('mask')] if v}
    write(fixture/'data/input_binding.json',{p:allbound[p] for p in paths})
    real=read(OLD/'data/reuse_01/real.json')
    known=[copy.deepcopy(next(r for r in real['known_box_development'] if r['label']==lab)) for lab in [0,1]]
    unboxed=[copy.deepcopy(next(r for r in real['rows'] if r['split']=='test_unboxed' and r['label']==lab)) for lab in [0,1]]
    rb={}
    for r in known+unboxed:
        oldpath=OLD/'cache/real'/f"{r['id']}_v0.npy";p=fixtureold/'cache/real'/oldpath.name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(oldpath,p);rb[str(p)]=sha(p)
    write(fixture/'data/real_feature_binding.json',rb);write(fixtureold/'data/reuse_01/real.json',{'rows':unboxed,'known_box_development':known})
    receipt={'source_manifest_sha256':sha(fixture/'data/source.json'),'input_binding_sha256':sha(fixture/'data/input_binding.json'),
        'real_feature_binding_sha256':sha(fixture/'data/real_feature_binding.json'),'original_checkpoint_sha256':sha(PRIOR/'H/real_best.pt'),
        'real_manifest_sha256':sha(fixtureold/'data/reuse_01/real.json')}
    write(run/'config.json',config);write(run/'input_receipt.json',receipt);write(run/'source_binding.json',binding())
    write(run/'FIXTURE_ONLY.json',{'purpose':'CPU workflow test on six existing full-image features; not formal training/performance evidence','gpu_used':False})
    worker.ROOT=fixture;worker.OLD=fixtureold;worker.cuda=lambda:torch.device('cpu');worker.memory=lambda:None
    audit.ROOT=fixture;audit.OLD=fixtureold
    audit.inputs(run);worker.preflight(run)
    for arm in ['baseline','C_mask']:worker.train(run,arm)
    old=torch.load(PRIOR/'H/real_best.pt',map_location='cpu',weights_only=False)['model'];cp=torch.load(run/'C_mask/final.pt',map_location='cpu',weights_only=False)
    assert cp['state']['updates']==2 and len(cp['optimizer']['state'])==2
    for k,v in old.items():
        if not k.startswith('semantic.'):assert torch.equal(v,cp['model'][k]),k
    assert any(not torch.equal(v,cp['model'][k]) for k,v in old.items() if k.startswith('semantic.'))
    for label in ['verify_inputs','gpu_preflight','baseline','C_mask']:
        write(run/f'{label}_process_exit.json',{'exit_code':0,'durable_wait':True,'fixture_schema_not_a_launched_process':True})
    audit.outputs(run);report.report(run,include_previous=False);assert (run/'review/index.html').is_file()
    write(ROOT/'checks/selftest.json',{'status':'PASS','utc':utc(),'source_binding':binding(),'cpu_fixture_directory':str(work),
        'mask_ignore_zero_gradient':True,'positive_negative_gradient_signs_correct':True,'only1154_semantic_parameters_trainable':True,
        'nonsemantic_weights_bitwise_unchanged':True,'optimizer_checkpoint_evaluation_audit_report_pass':True,
        'formal_gpu_training_started':False,'actual_encoder_forwards':0,'discarded_cpu_preflight_updates':1,'discarded_cpu_training_updates':2,
        'scope':'CPU control-flow test with tiny fixed subset; no claim about GPU memory or full-run accuracy',
        'source_manifest_sha256':sha(ROOT/'data/source.json')})
    print('C CPU SELFTEST PASS; 3 discarded CPU updates; GPU formal run not started',flush=True)

if __name__=='__main__':main()
