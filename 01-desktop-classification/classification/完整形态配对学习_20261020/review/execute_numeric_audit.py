"""Durably execute the signed CPU audit only after the original child has exited."""
import sys,os,subprocess
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).absolute().parent.parent;sys.path.insert(0,str(ROOT/'code'))
from study import *

if __name__=='__main__':
    assert read(ROOT/'results/launcher_exit.json')['exit_code']==0
    assert not (ROOT/'review/numeric_audit.json').exists(),'Already audited; do not repeat.'
    assert not (ROOT/'review/numeric_audit_launch.json').exists(),'Prior audit requires explicit review of its exit/logs.'
    signed=read(ROOT/'review/postrun_audit_binding.json')
    for key in ('script','separate_matching','formal_binding'):verify(signed[key])
    env=dict(os.environ);env['PYTHONIOENCODING']='utf-8';env['CUDA_VISIBLE_DEVICES']=''
    out=ROOT/'review/numeric_audit.stdout.log';err=ROOT/'review/numeric_audit.stderr.log'
    command=[sys.executable,'-B','-u',signed['script']['path']]
    with out.open('xb') as stdout,err.open('xb') as stderr:
        p=subprocess.Popen(command,cwd=ROOT,stdout=stdout,stderr=stderr,env=env,
                           creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        launch=dict(started_utc=utc_now(),pid=p.pid,command=command,stdout=str(out),stderr=str(err),
                    signature=entry(ROOT/'review/postrun_audit_binding.json'),original_exit=entry(ROOT/'results/launcher_exit.json'),cuda_visible_devices='')
        atomic_json(ROOT/'review/numeric_audit_launch.json',launch);print(json.dumps(launch,ensure_ascii=False),flush=True)
        code=p.wait()
    atomic_json(ROOT/'review/numeric_audit_exit.json',dict(**launch,exit_code=code,exited_utc=utc_now(),stdout_file=entry(out),stderr_file=entry(err)))
    print(json.dumps(dict(exit_code=code,exited_utc=utc_now())),flush=True);raise SystemExit(code)
