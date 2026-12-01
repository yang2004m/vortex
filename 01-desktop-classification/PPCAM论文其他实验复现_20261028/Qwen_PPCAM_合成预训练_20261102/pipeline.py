"""One entry: sealed CPU inputs -> finite preflight -> serial cache/train/audit/delivery."""
from pathlib import Path
from datetime import datetime
import argparse,os,time,traceback,sys
from common import ROOT,read,write,sha,append,utc,binding,verify_binding
from runtime import run_child,guard

def verify_inputs():
    inp=ROOT/'data/reuse_01';assert read(inp/'receipt.json')['status']=='CPU_INPUT_PASS'
    for p,s in read(inp/'input_binding.json').items():
        if sha(p)!=s:raise RuntimeError('Input changed: '+p)
    assert read(inp/'synthetic.json')['new_images']==0
    assert read(ROOT/'checks/selftest.json')['status']=='CPU_PASS'
    verify_binding(read(ROOT/'checks/selftest.json')['source_binding'])
    return {'synthetic_manifest':sha(inp/'synthetic.json'),'real_manifest':sha(inp/'real.json'),
        'input_binding':sha(inp/'input_binding.json'),'selftest':sha(ROOT/'checks/selftest.json')}

def preflight():
    meta=verify_inputs();out=ROOT/'checks'/datetime.now().strftime('gpu_%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    write(out/'run_receipt.json',{'started_unix':time.time(),'source_binding':binding(),'input_binding':meta})
    write(out/'gpu_guard.json',guard());(out/'logs').mkdir()
    try:
        run_child(out,'gpu_head',[str(ROOT/'preflight.py'),'--out',str(out/'head')])
        receipt=read(out/'head/receipt.json');assert receipt['status']=='GPU_HEAD_PREFLIGHT_PASS'
        b=binding();write(out/'sealed_receipt.json',{'status':'PASS','source_binding':b,'input_binding':meta,
            'gpu_preflight_receipt':str(out/'head/receipt.json'),'utc':utc()})
        write(ROOT/'checks/latest_gpu_preflight.json',{'path':str(out),'receipt_sha256':sha(out/'sealed_receipt.json')})
        print('SEALED PREFLIGHT '+str(out),flush=True)
    except BaseException as e:
        write(out/'failure.json',{'error':repr(e),'traceback':traceback.format_exc(),'utc':utc(),'automatic_retry':False});raise

def execute():
    meta=verify_inputs();ptr=read(ROOT/'checks/latest_gpu_preflight.json');pf=Path(ptr['path']);assert sha(pf/'sealed_receipt.json')==ptr['receipt_sha256']
    seal=read(pf/'sealed_receipt.json');verify_binding(seal['source_binding']);assert seal['input_binding']==meta
    lock=ROOT/'active_run.lock';fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL)
    with os.fdopen(fd,'w') as f:f.write(str(os.getpid()))
    run=ROOT/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');run.mkdir(parents=True);(run/'logs').mkdir()
    write(run/'run_receipt.json',{'utc':utc(),'started_unix':time.time(),'pid':os.getpid(),'source_binding':seal['source_binding'],
        'input_binding':meta,'preflight':str(pf),'formal_training_started':False,'no_new_synthesis':True})
    write(run/'source_binding.json',seal['source_binding']);write(ROOT/'latest_run.json',{'run':str(run),'pid':os.getpid()})
    j=run/'journal.jsonl';append(j,{'event':'supervisor_start','pid':os.getpid()})
    code=1
    try:
        run_child(run,'real_cache',[str(ROOT/'runtime.py'),'--extract',str(run)])
        cache=read(run/'cache_receipt.json');assert cache['status']=='PASS'
        for p,s in cache['bindings'].items():assert sha(p)==s
        for arm in read(ROOT/'config.json')['arms']:
            run_child(run,arm,[str(ROOT/'train.py'),'--run',str(run),'--arm',arm])
            run_child(run,arm+'_audit',[str(ROOT/'audit.py'),'--run',str(run),'--arm',arm],cpu=True)
            assert read(run/arm/'integrity_audit.json')['status']=='PASS'
            append(j,{'event':'arm_completed','arm':arm,'updates':read(run/arm/'summary.json')['state']['updates']})
        run_child(run,'delivery',[str(ROOT/'report.py'),'--run',str(run)],cpu=True)
        verify_binding(seal['source_binding'])
        # Input corpus is read-only throughout; detect any unexpected mutation at final closure.
        for p,s in read(ROOT/'data/reuse_01/input_binding.json').items():assert sha(p)==s
        write(run/'completion_receipt.json',{'status':'COMPUTE_AND_CPU_AUDIT_PASS_VISUAL_PENDING','utc':utc(),
            'arms':read(ROOT/'config.json')['arms'],'new_synthetic_images_used':0,
            'real_encoder_forward_images':cache['forward_images'],'formal_updates':sum(read(run/a/'summary.json')['state']['updates'] for a in read(ROOT/'config.json')['arms']),
            'preflight_counts_separate':True,'real_localization_f1':None,'visual_acceptance':'pending assistant/user actual viewing'})
        append(j,{'event':'supervisor_exit','exit_code':0});code=0
    except BaseException as e:
        write(run/'failure.json',{'error':repr(e),'traceback':traceback.format_exc(),'utc':utc(),'automatic_retry':False})
        append(j,{'event':'supervisor_exit','exit_code':1});raise
    finally:
        # Release only our own lock after child durable wait; never remove another run's lock.
        if lock.exists() and lock.read_text()==str(os.getpid()):lock.unlink()
        write(run/'supervisor_exit.json',{'exit_code':code,'utc':utc(),'children_durably_waited':True})
    print('ALL COMPUTE COMPLETED '+str(run),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--execute',action='store_true');a=p.parse_args()
    if a.preflight:preflight()
    elif a.execute:execute()
    else:p.error('choose --preflight or --execute')
