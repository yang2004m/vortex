from pathlib import Path
import datetime,hashlib,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parent
def save(p,v):p.write_text(json.dumps(v,indent=2),encoding='utf-8')
assert not (ROOT/'launch_receipt.json').exists(),'Already submitted; no duplicate worker'
assert not (ROOT/'results').exists(),'Output exists; no replay'
with (ROOT/'stdout.log').open('xb') as out,(ROOT/'stderr.log').open('xb') as err:
    worker=subprocess.Popen([sys.executable,'-B',str(ROOT/'positive_infer.py')],cwd=ROOT,stdout=out,stderr=err)
    save(ROOT/'launch_receipt.json',dict(wrapper_pid=os.getpid(),worker_pid=worker.pid,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        code_sha256=hashlib.sha256((ROOT/'positive_infer.py').read_bytes()).hexdigest(),new_optimizer_updates=0))
    code=worker.wait()
save(ROOT/'process_exit.json',dict(exit_code=code,worker_pid=worker.pid,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
sys.exit(code)
