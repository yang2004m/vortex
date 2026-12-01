"""Supervise the accepted CV command with durable stdout/stderr and PID evidence."""
from pathlib import Path
from datetime import datetime, timezone
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from snapshots.runtime import atomic_json, process_identity, sha256

def main():
    receipt = ROOT / 'results/cv_launch.json'
    if receipt.exists():
        previous = json.loads(receipt.read_text(encoding='utf-8-sig'))
        if previous.get('child_pid') and process_identity(previous['child_pid']) is not None:
            raise RuntimeError('Previous CV process is still alive; no duplicate launch')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    stdout = ROOT / ('results/cv_' + stamp + '_stdout.log')
    stderr = ROOT / ('results/cv_' + stamp + '_stderr.log')
    command = [sys.executable, '-B', str(ROOT / 'code/legacy39_cv.py'), '--run', '--device', 'cuda']
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')
    with stdout.open('xb') as out, stderr.open('xb') as err:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=out, stderr=err,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        record = {'state': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
                  'supervisor_pid': os.getpid(), 'child_pid': child.pid, 'command': command,
                  'stdout': str(stdout), 'stderr': str(stderr), 'supervisor_sha256': sha256(__file__)}
        atomic_json(receipt, record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        code = child.wait()
    record.update(state='exited', exit_code=code, exited_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(receipt, record)
    atomic_json(ROOT / ('review/cv_launch_' + stamp + '.json'), record)
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return code

if __name__ == '__main__':
    raise SystemExit(main())
