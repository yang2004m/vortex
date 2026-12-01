import json,os,pathlib,subprocess,sys,time,traceback
ROOT=pathlib.Path(__file__).resolve().parents[1]
os.chdir(ROOT)
def save(name,obj):
    with (ROOT/name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
lock=ROOT/'review/supervisor.lock'
fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
if json.loads((ROOT/'review/preflight.json').read_text(encoding='utf-8'))['state']!='PASS':raise RuntimeError('Preflight missing')
save('review/run_start.json',dict(unix=time.time(),pid=os.getpid(),python=sys.executable,binding_sha256=__import__('hashlib').sha256((ROOT/'binding.json').read_bytes()).hexdigest()))
rc=1;child=None
try:
    with (ROOT/'logs/worker_stdout.log').open('x',encoding='utf-8') as out,(ROOT/'logs/worker_stderr.log').open('x',encoding='utf-8') as err:
        child=subprocess.Popen([sys.executable,'-B',str(ROOT/'code/study.py')],cwd=ROOT,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
        save('review/launch.json',dict(supervisor_pid=os.getpid(),worker_pid=child.pid,python=sys.executable,unix=time.time(),root=str(ROOT)))
        rc=child.wait(timeout=8*3600+120)
    save('review/worker_exit.json',dict(pid=child.pid,exit_code=rc,unix=time.time()))
    if rc==0:
        with (ROOT/'logs/audit_stdout.log').open('x',encoding='utf-8') as out,(ROOT/'logs/audit_stderr.log').open('x',encoding='utf-8') as err:
            rc=subprocess.call([sys.executable,'-B',str(ROOT/'code/audit.py')],cwd=ROOT,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
        save('review/audit_exit.json',dict(exit_code=rc,unix=time.time()))
except Exception:
    save('review/supervisor_failure.json',dict(unix=time.time(),traceback=traceback.format_exc(),child_pid=child.pid if child else None))
    if child is not None and child.poll() is None:
        child.terminate();child.wait(timeout=30)
    rc=1
finally:
    save('review/supervisor_exit.json',dict(pid=os.getpid(),exit_code=rc,unix=time.time()))
raise SystemExit(rc)
