"""Tool-supervised launch; no interactive windows and no shell command strings."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).absolute().parent.parent
stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
out = ROOT/'results'/('pipeline_'+stamp+'_stdout.log')
err = ROOT/'results'/('pipeline_'+stamp+'_stderr.log')
command = [sys.executable, '-B', '-u', str(ROOT/'code/replay_experiment.py'), 'run']
environment = os.environ.copy(); environment['PYTHONIOENCODING'] = 'utf-8'; environment['PYTHONDONTWRITEBYTECODE'] = '1'
with out.open('xb') as stdout, err.open('xb') as stderr:
    process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stdout, stderr=stderr)
    value = dict(launch_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), supervisor_pid=os.getpid(), child_pid=process.pid,
                 command=command, stdout=str(out), stderr=str(err), tool_supervised=True, visible_interactive_window=False)
    target = ROOT/'launch.json'
    if target.exists():
        historical = ROOT/'review/launch_history'; historical.mkdir(exist_ok=True)
        (historical/(stamp+'.json')).write_bytes(target.read_bytes())
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(value, ensure_ascii=False), flush=True)
    result = process.wait()
    final = dict(**value, exit_code=result, exited_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (ROOT/'results/launcher_exit.json').write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(child_exit_code=result), ensure_ascii=False), flush=True)
    raise SystemExit(result)
