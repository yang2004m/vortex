"""Durable process receipts; never resume an extraction automatically."""
from pathlib import Path
import subprocess,sys,json,datetime,os
R=Path(__file__).resolve().parent
mode=sys.argv[1]
assert mode in ['extract','analyze']
receipt=R/f'{mode}_process_exit.json'
assert not receipt.exists()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
write(R/f'{mode}_launch.json',dict(wrapper_pid=os.getpid(),time=datetime.datetime.now(datetime.timezone.utc).isoformat(),mode=mode))
with (R/f'{mode}_stdout.log').open('xb') as out,(R/f'{mode}_stderr.log').open('xb') as err:
    proc=subprocess.Popen([sys.executable,'-u','-B',str(R/'diagnose.py'),mode],stdout=out,stderr=err,cwd=str(R))
    write(R/f'{mode}_worker.json',dict(pid=proc.pid,wrapper_pid=os.getpid(),mode=mode))
    code=proc.wait()
write(receipt,dict(exit_code=code,time=datetime.datetime.now(datetime.timezone.utc).isoformat(),worker_pid=proc.pid,mode=mode))
print(json.dumps(dict(mode=mode,exit_code=code)),flush=True)
sys.exit(code)
