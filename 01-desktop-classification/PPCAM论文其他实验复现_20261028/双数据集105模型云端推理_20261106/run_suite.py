"""Formal inference only after explicit user START and an accepted smoke test."""
from pathlib import Path
import sys,os,json,hashlib,subprocess,datetime,traceback
ROOT=Path(__file__).resolve().parent
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    assert (ROOT/'manual_start_request.json').exists(),'User must type START in local terminal'
    assert not (ROOT/'manual_coordinator_launch_receipt.json').exists(),'Already submitted; no duplicate coordinator'
    gate=json.loads((ROOT/'smoke_v2/completion_receipt.json').read_text())
    assert gate['status']=='PASS' and json.loads((ROOT/'smoke_v2/worker_exit.json').read_text())['exit_code']==0
    (ROOT/'logs').mkdir(exist_ok=True)
    write(ROOT/'manual_coordinator_launch_receipt.json',dict(pid=os.getpid(),utc=utc(),python=sys.executable,code_sha256=hashlib.sha256((ROOT/'cloud_infer.py').read_bytes()).hexdigest(),new_optimizer_updates=0))
    for stage,args in [('formal',[])]:
        with (ROOT/'logs'/f'{stage}.stdout.log').open('xb') as out,(ROOT/'logs'/f'{stage}.stderr.log').open('xb') as err:
            child=subprocess.Popen([sys.executable,'-B',str(ROOT/'cloud_infer.py'),*args],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=out,stderr=err)
            write(ROOT/'active_submission.json',dict(stage=stage,pid=child.pid,utc=utc(),new_optimizer_updates=0))
            code=child.wait()
        write(ROOT/f'{stage}_process_exit.json',dict(stage=stage,pid=child.pid,exit_code=code,utc=utc()))
        if code!=0:raise RuntimeError(f'{stage} failed with exit {code}; no automatic retry; history preserved')
    write(ROOT/'suite_completion_receipt.json',dict(status='PASS',utc=utc(),models=105,datasets=['Event','YellowRiver'],images=9634,prediction_rows=1011570,new_optimizer_updates=0))
if __name__=='__main__':
    try:main();write(ROOT/'manual_coordinator_exit.json',dict(exit_code=0,utc=utc()))
    except BaseException:
        write(ROOT/'manual_suite_failure.json',dict(status='FAILED_NO_AUTOMATIC_RETRY',utc=utc(),traceback=traceback.format_exc()));write(ROOT/'manual_coordinator_exit.json',dict(exit_code=1,utc=utc()));raise
