"""CPU fixtures only: real sampling plan, plateau state machine and loss normalization."""
from pathlib import Path
import argparse,copy,json,os,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
from experiment import ROOT,CONFIG,SOURCE_RUN,read,write,make_plans,validate_config

def main(out):
    import numpy as np,torch
    from adaptive_lr import LRControl,aggregate_validation_loss,json_lr_state
    from model_v1 import loss_function
    validate_config()
    for p in ROOT.glob('*.py'):compile(p.read_text(encoding='utf-8'),str(p),'exec')
    plans,report=make_plans(read(SOURCE_RUN/'dataset/manifest.json')['rows'])
    repeat,_=make_plans(read(SOURCE_RUN/'dataset/manifest.json')['rows']);assert plans==repeat
    assert report['common_suffix_batches']==228 and report['per_image_total_exposure_exactly_equal']
    # A constant monitored loss must reduce only after three bad checks, then respect cooldown/floor.
    opt=torch.optim.SGD([torch.nn.Parameter(torch.zeros(()))],lr=.001);control=LRControl(opt,'plateau',CONFIG)
    rates=[];checkpoint=None
    for i in range(40):
        rates.append(control.step(1.)['learning_rate_next'])
        if i==8:checkpoint=(copy.deepcopy(opt.state_dict()),copy.deepcopy(control.state_dict()))
    assert rates[:4]==[.001,.001,.001,.0005] and rates[4]==.0005
    assert min(rates)==.00001 and all(a>=b for a,b in zip(rates,rates[1:]))
    opt2=torch.optim.SGD([torch.nn.Parameter(torch.zeros(()))],lr=.001);ctrl2=LRControl(opt2,'plateau',CONFIG)
    opt2.load_state_dict(checkpoint[0]);ctrl2.load_state_dict(checkpoint[1])
    replay=[ctrl2.step(1.)['learning_rate_next'] for _ in range(31)]
    assert replay==rates[9:],'Scheduler/EMA state roundtrip must preserve future decisions'
    of=torch.optim.SGD([torch.nn.Parameter(torch.zeros(()))],lr=.001);cf=LRControl(of,'fixed',CONFIG)
    assert all(cf.step(v)['learning_rate_next']==.001 for v in [1.,2.,1.,2.,3.]*8)
    oi=torch.optim.SGD([torch.nn.Parameter(torch.zeros(()))],lr=.001);ci=LRControl(oi,'plateau',CONFIG)
    assert all(ci.step(.9**i)['learning_rate_next']==.001 for i in range(18))
    # Reproduce the exact post-training serialization failure and validate the scoped repair.
    original_rejected=False
    try:json.dumps(control.state_dict(),allow_nan=False)
    except ValueError:original_rejected=True
    assert original_rejected and control.state_dict()['scheduler']['mode_worse']==float('inf')
    encoded=json.loads(json.dumps(control.json_state_dict(),allow_nan=False))
    assert encoded['scheduler']['mode_worse']=={'scheduler_sentinel':'+inf'}
    assert control.state_dict()['scheduler']['mode_worse']==float('inf'),'Checkpoint state must remain native'
    assert json_lr_state(control.state_dict())==encoded
    unexpected_rejected=False
    try:json.dumps(json_lr_state({'ema':float('nan'),'scheduler':None}),allow_nan=False)
    except ValueError:unexpected_rejected=True
    assert unexpected_rejected,'Do not hide nonfinite actual metrics'
    # Include an entirely negative batch: averaging batch means would be wrong here.
    rows=[{'boxes':[[100.,110.,220.,250.]]},{'boxes':[[180.,80.,300.,210.]]},{'boxes':[]},{'boxes':[]}]
    obj=torch.linspace(-3,1,4*14*14).reshape(4,1,14,14);raw=torch.zeros((4,4,14,14))
    whole,_=loss_function(obj,raw,rows,'v1',CONFIG)
    parts=[]
    for a,b in [(0,2),(2,4)]:
        value,_=loss_function(obj[a:b],raw[a:b],rows[a:b],'v1',CONFIG)
        parts.append((float(value),sum(bool(r['boxes']) for r in rows[a:b])))
    combined=aggregate_validation_loss(parts)
    assert abs(combined-float(whole))<1e-5*max(1.,abs(float(whole)))
    assert not torch.cuda.is_initialized()
    write(out,{'status':'PASS','all_source_compiles':True,'sampling':report,
        'scheduler_constant_loss_patience_cooldown_floor':'PASS','scheduler_state_and_EMA_roundtrip':'PASS',
        'fixed_lr_remains_fixed':'PASS','improving_loss_does_not_force_decay':'PASS',
        'positive_normalized_validation_loss_including_negative_only_batch':'PASS',
        'cuda_initialized':False,'new_model_forwards':0,'model_optimization':0,
        'scheduler_fixture':'CPU toy parameter; no optimizer.step/backward or head forward executed',
        'original_summary_inf_failure_reproduced':True,'native_scheduler_sentinel_JSON_encoding':'PASS',
        'nonfinite_actual_metric_still_rejected':True,
        'scheduler_example_rates':rates[:10]})
    print('CPU SELFTEST PASS '+str(out),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
