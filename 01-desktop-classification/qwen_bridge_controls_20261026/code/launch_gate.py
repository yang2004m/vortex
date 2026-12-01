"""Inspect or start a single background study after parent delivery. CPU-only.

Named launch_gate, never queue, to avoid shadowing Python's standard library.
"""
from shared import *
from gates import all_gates
import subprocess,sys
if __name__=='__main__':
    if '--status' in sys.argv:print(json.dumps(status(),ensure_ascii=False));sys.exit(0)
    if (ROOT/'review/queue_launch.json').exists():
        print(json.dumps({'state':'ALREADY_CLAIMED_NO_AUTOMATIC_RESTART','progress':status()},ensure_ascii=False));sys.exit(0)
    result=all_gates(check_gpu=True)
    if '--start-if-ready' not in sys.argv or not result['ready']:
        print(json.dumps(result,ensure_ascii=False));sys.exit(0)
    marker=ROOT/'review/queue_launch.json'
    # O_EXCL claim is permanent, including failures; no silent repeat.
    dump(marker,{'time':utc(),'pid':os.getpid(),'binding_sha256':verify_binding(True)},new=True)
    with (ROOT/'logs/queue_stdout.log').open('xb') as out,(ROOT/'logs/queue_stderr.log').open('xb') as err:
        child=subprocess.Popen([sys.executable,'-B',str(ROOT/'code/orchestrate.py')],cwd=ROOT,stdout=out,stderr=err,
             stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    dump(ROOT/'review/queue_process.json',{'launcher_pid':child.pid,'time':utc(),'automatic_resume':False},new=True)
    print(json.dumps({'state':'NEW_STUDY_ORCHESTRATOR_STARTED','launcher_pid':child.pid}),flush=True)
