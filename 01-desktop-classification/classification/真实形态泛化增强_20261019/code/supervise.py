"""Durable tool-managed hidden child; never duplicate a running pipeline."""
from datetime import datetime,timezone,timedelta
import subprocess
from study import *

if __name__=='__main__':
    resume='--resume' in sys.argv
    if (ROOT/'launch.json').exists():
        old=read(ROOT/'launch.json')
        from snapshots.runtime import process_identity
        if process_identity(old['child_pid']) is not None:raise RuntimeError('Prior child still active; duplicate refused')
        if not resume:raise RuntimeError('Prior launch requires explicit identical-config resume after exit/checkpoint audit')
        if (ROOT/'results/summary.json').exists():raise RuntimeError('Already computed; no relaunch')
        immutable(ROOT/'results/launch_history'/f"{old['child_pid']}.json",old)
    assert (ROOT/'results/binding.json').exists()
    stamp=datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    stdout=ROOT/'results'/f'pipeline_{stamp}_stdout.log';stderr=ROOT/'results'/f'pipeline_{stamp}_stderr.log'
    command=[sys.executable,'-B','-u',str(ROOT/'code/run_study.py')]
    with stdout.open('xb') as out,stderr.open('xb') as err:
        p=subprocess.Popen(command,cwd=ROOT,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        launch=dict(launch_utc=utc_now(),child_pid=p.pid,supervisor_pid=os.getpid(),command=command,stdout=str(stdout),stderr=str(stderr),
            binding_sha256=sha(ROOT/'results/binding.json'),resume=resume,tool_supervised=True,visible_interactive_window=False)
        atomic_json(ROOT/'launch.json',launch);print(json.dumps(launch,ensure_ascii=False),flush=True)
        result=p.wait()
    atomic_json(ROOT/'results/launcher_exit.json',dict(**launch,exit_code=result,exited_utc=utc_now()))
    print(json.dumps(dict(child_pid=p.pid,exit_code=result,exited_utc=utc_now())),flush=True)
    raise SystemExit(result)
