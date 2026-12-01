"""Tool-managed, no-visible-window supervisor with durable logs/exit receipt."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import os
import subprocess
import sys
import json
sys.dont_write_bytecode=True
from common import ROOT,read,atomic_json,utc_now,ref,sha


def main():
    launch=ROOT/'launch.json';resume='--resume' in sys.argv
    if launch.exists():
        old=read(launch)
        from snapshots.runtime import process_identity
        if process_identity(int(old['child_pid'])) is not None:raise RuntimeError('Recorded child still alive; duplicate launch refused')
        if not resume:raise RuntimeError('Prior launch exists; inspect exit/checkpoints before explicit same-config --resume')
        if (ROOT/'results/summary.json').exists():raise RuntimeError('Computations already complete; no relaunch')
        h=ROOT/'results/launch_history';h.mkdir(parents=True,exist_ok=True)
        (h/(str(old['child_pid'])+'_'+old['launch_utc'].replace(':','-')+'.json')).write_bytes(launch.read_bytes())
    assert (ROOT/'results/binding.json').is_file()
    stamp=datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    stdout=ROOT/'results'/f'pipeline_{stamp}_stdout.log';stderr=ROOT/'results'/f'pipeline_{stamp}_stderr.log'
    command=[sys.executable,'-B','-u',str(ROOT/'code/train_resolution.py'),'run']
    with stdout.open('xb') as out,stderr.open('xb') as err:
        p=subprocess.Popen(command,cwd=ROOT,stdout=out,stderr=err,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        info=dict(launch_utc=utc_now(),supervisor_pid=os.getpid(),child_pid=p.pid,command=command,
            stdout=str(stdout),stderr=str(stderr),tool_supervised=True,visible_interactive_window=False,
            binding_sha256=sha(ROOT/'results/binding.json'),resume=resume)
        atomic_json(launch,info)
        print(json.dumps(info,ensure_ascii=False),flush=True)
        code=p.wait()
    atomic_json(ROOT/'results/launcher_exit.json',dict(**info,exit_code=code,exited_utc=utc_now()))
    print(json.dumps(dict(child_pid=p.pid,exit_code=code,exited_utc=utc_now())),flush=True)
    return code


if __name__=='__main__':raise SystemExit(main())
