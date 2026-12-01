"""CPU-only orchestration fixture: verify child exits/logging without any training."""
from pathlib import Path
from datetime import datetime
import json,os,sys,time
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import ROOT,read,write,utc
from pipeline import child

def main():
    out=ROOT/'checks'/('driver_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True);(out/'logs').mkdir()
    write(out/'run_receipt.json',{'started_unix':time.time(),'scope':'CPU child orchestration fixture, no training'})
    c=read(ROOT/'config.json')
    # The actual worker launcher is tested, not a substitute Popen implementation.
    child(out,'fixture_success',['-c','print(12345)'],c,cpu=True)
    assert read(out/'fixture_success_process_exit.json')['exit_code']==0
    assert '12345' in (out/'logs/fixture_success.log').read_text(encoding='utf-8')
    failed=False
    try:child(out,'fixture_failure',['-c','raise SystemExit(7)'],c,cpu=True)
    except RuntimeError:failed=True
    assert failed and read(out/'fixture_failure_process_exit.json')['exit_code']==7
    assert read(out/'fixture_failure_process_exit.json')['durable_process_wait']
    for p in ROOT.rglob('*.py'):
        if 'runs' not in p.relative_to(ROOT).parts and 'checks' not in p.relative_to(ROOT).parts:compile(p.read_text(encoding='utf-8'),str(p),'exec')
    write(out/'driver_check.json',{'utc':utc(),'status':'PASS','success_and_failure_exit_recorded':True,'all_python_source_compiles':True,'new_gpu_forward':0,'formal_updates':0,'fixture_child_exit_7_is_intentional':True})
    print('DRIVER CHECK PASS: '+str(out))

if __name__=='__main__':main()
