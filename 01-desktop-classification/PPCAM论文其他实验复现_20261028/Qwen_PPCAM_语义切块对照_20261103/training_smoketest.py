"""Isolated CPU control-flow fixture. NOT crop-encoder or performance evidence.

Reuses a few full-image feature arrays as explicit stand-ins for crop features.
Only verifies optimizer isolation, saving, evaluation, audit, and report wiring.
All fixture outputs live under checks; no formal GPU run or image encoding.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import copy,shutil
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import experiment,audit,report
from common import ROOT,OLD,PRIOR,read,write,sha,binding,utc

def main():
    torch.set_num_threads(2)
    work=ROOT/'checks'/('cpu_smoke_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));work.mkdir(exist_ok=False)
    fixture=work/'fixture_old';run=work/'fixture_run';run.mkdir();(run/'crop_cache').mkdir()
    config=read(ROOT/'config.json');config.update(epochs=2,batch_size=2)
    manifest=read(read(ROOT/'data/current.json')['path']+'/manifest.json');croprows=[]
    original_src=read(OLD/'data/reuse_01/synthetic.json')['rows'];src_lookup={r['id']:r for r in original_src}
    for split in ['train','validation','test']:
        for lab in [0,1]:
            r=copy.deepcopy(next(r for r in manifest['rows'] if r['split']==split and r['label']==lab));croprows.append(r)
            # Deliberately a test stand-in: actual crop extraction remains untested here.
            shutil.copy2(r['source_feature'],run/'crop_cache'/f"{r['id']}.npy")
    src=list({r['source_id']:src_lookup[r['source_id']] for r in croprows}.values())
    actual_real=read(OLD/'data/reuse_01/real.json')
    known=[copy.deepcopy(next(r for r in actual_real['known_box_development'] if r['label']==lab)) for lab in [0,1]]
    unboxed=[copy.deepcopy(next(r for r in actual_real['rows'] if r['split']=='test_unboxed' and r['label']==lab)) for lab in [0,1]]
    for r in known+unboxed:
        dest=fixture/'cache/real'/f"{r['id']}_v0.npy";dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(OLD/'cache/real'/dest.name,dest)
    write(fixture/'data/reuse_01/synthetic.json',{'rows':src});write(fixture/'data/reuse_01/real.json',{'rows':unboxed,'known_box_development':known})
    cm=work/'fixture_crops.json';write(cm,{'rows':croprows})
    write(run/'inputs.json',{'crop_manifest':str(cm),'crop_manifest_sha256':sha(cm),
        'synthetic_manifest_sha256':sha(fixture/'data/reuse_01/synthetic.json'),'real_manifest_sha256':sha(fixture/'data/reuse_01/real.json'),
        'initial_checkpoint_sha256':sha(PRIOR/'H/real_best.pt')})
    write(run/'config.json',config);write(run/'source_binding.json',binding())
    write(run/'FIXTURE_ONLY.json',{'scope':__doc__,'actual_crop_encoder_forwards':0,'GPU_used':False,'formal_optimization_updates':0})
    write(run/'cache_receipt.json',{'status':'PASS','updates':0,'image_forwards':len(croprows),
        'FIXTURE_SCHEMA_COUNT_NOT_MEASURED_ENCODER_FORWARDS':True,'actual_encoder_forwards':0,
        'bindings':{str(p):sha(p) for p in (run/'crop_cache').glob('*.npy')}})
    actual_read=experiment.read
    def fixture_read(p):return config if Path(p)==ROOT/'config.json' else actual_read(p)
    experiment.read=fixture_read;experiment.OLD=fixture;experiment.cuda=lambda:torch.device('cpu');experiment.memory=lambda:None
    experiment.preflight(run)
    for arm in ['baseline',*config['arms']]:experiment.train(run,arm)
    # Assert the optimizer performed exactly the intended updates and only changed semantic parameters.
    initial=torch.load(PRIOR/'H/real_best.pt',map_location='cpu',weights_only=False)['model']
    for arm in config['arms']:
        final=torch.load(run/arm/'final.pt',map_location='cpu',weights_only=False)
        assert final['state']['updates']==2 and len(final['optimizer']['state'])==2
        for k,v in initial.items():
            if not k.startswith('semantic.'):assert torch.equal(v,final['model'][k]),k
        assert any(not torch.equal(v,final['model'][k]) for k,v in initial.items() if k.startswith('semantic.'))
    # Durable-process fields below are explicit schema fixtures, not launched children.
    for label in ['extract','gpu_preflight','baseline',*config['arms']]:
        write(run/f'{label}_process_exit.json',{'exit_code':0,'durable_wait':True,'fixture_schema_only_not_a_real_process':True})
    audit.OLD=fixture;audit.audit(run);report.report(run)
    assert (run/'review/index.html').is_file()
    write(ROOT/'checks/training_smoketest.json',{'status':'PASS','utc':utc(),'fixture_directory':str(work),
        'scope':'CPU control-flow only; full-image feature stand-ins; no crop encoding or performance validation',
        'actual_encoder_forwards':0,'GPU_used':False,'formal_training_started':False,'formal_updates':0,
        'discarded_cpu_preflight_updates':2,'discarded_cpu_training_updates':4,
        'optimizer_step_and_restore':True,'nonsemantic_weights_bitwise_unchanged':True,
        'paired_sample_order_equal':True,'evaluation_audit_report_wiring_passed':True,
        'source_binding':binding()})
    print('CPU TRAINING CONTROL-FLOW SMOKE PASS; fixture only; 6 discarded CPU updates',flush=True)

if __name__=='__main__':main()
