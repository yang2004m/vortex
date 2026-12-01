"""One supervised invocation, with durable exit receipt and no automatic replay."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess
import sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent.parent


def write(path,payload):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(payload,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def now():return datetime.now(timezone.utc).isoformat()


if __name__=='__main__':
    assert not (ROOT/'launch.json').exists(),'Launch already recorded; no duplicate start'
    binding=ROOT/'results/binding.json'
    digest=hashlib.sha256(binding.read_bytes()).hexdigest()
    env=os.environ.copy();env['PYTHONIOENCODING']='utf-8';env['PYTHONDONTWRITEBYTECODE']='1'
    env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    stdout=ROOT/'pipeline_stdout.log';stderr=ROOT/'pipeline_stderr.log'
    cmd=[sys.executable,'-B',str(ROOT/'code/run_study.py'),'--run','--device','cuda']
    with stdout.open('xb') as out,stderr.open('xb') as err:
        child=subprocess.Popen(cmd,cwd=str(ROOT),env=env,stdout=out,stderr=err,
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        payload={'started_utc':now(),'supervisor_pid':os.getpid(),'child_pid':child.pid,
                 'command':cmd,'binding_sha256':digest,'stdout':str(stdout),'stderr':str(stderr),
                 'status':'running','automatic_restart':False}
        write(ROOT/'launch.json',payload);write(ROOT/'process.json',payload)
        print(json.dumps(payload,ensure_ascii=False),flush=True)
        code=child.wait()
    receipt={'ended_utc':now(),'supervisor_pid':os.getpid(),'child_pid':child.pid,
             'exit_code':code,'binding_sha256':digest}
    write(ROOT/'results'/f'launcher_exit_{os.getpid()}.json',receipt)
    write(ROOT/'process.json',dict(payload,status='exited',**receipt))
    print(json.dumps(receipt),flush=True)
    sys.exit(code)
