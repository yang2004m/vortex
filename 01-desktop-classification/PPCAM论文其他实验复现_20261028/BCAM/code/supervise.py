"""One worker, then one CPU audit. Failures never trigger automatic recovery."""
import os
import subprocess
import sys
import time
from common import ROOT, now, write_json


def main():
    start_file = ROOT / "review/supervisor_start.json"
    if start_file.exists():
        raise RuntimeError("Supervisor has already been launched; do not duplicate it")
    with start_file.open("x", encoding="utf-8") as f:
        import json
        json.dump({"time": now(), "pid": os.getpid()}, f)
    logs = ROOT / "logs"
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    with (logs / "train_stdout.log").open("x", encoding="utf-8") as out, (logs / "train_stderr.log").open("x", encoding="utf-8") as err:
        worker = subprocess.Popen([sys.executable, "-B", str(ROOT / "code/train_ppcam.py")],
                                  cwd=str(ROOT), stdout=out, stderr=err, env=env)
        write_json(ROOT / "review/worker_process.json", {"time": now(), "pid": worker.pid, "parent_pid": os.getpid()})
        print("WORKER_LAUNCHED pid=%d" % worker.pid, flush=True)
        code = worker.wait()
    write_json(ROOT / "review/worker_process_exit.json", {"time": now(), "pid": worker.pid, "exit_code": code})
    if code == 0:
        with (logs / "audit_stdout.log").open("x", encoding="utf-8") as out, (logs / "audit_stderr.log").open("x", encoding="utf-8") as err:
            audit = subprocess.run([sys.executable, "-B", str(ROOT / "code/audit_results.py")], cwd=str(ROOT), stdout=out, stderr=err, env=env)
        write_json(ROOT / "review/audit_exit.json", {"time": now(), "exit_code": audit.returncode})
        code = audit.returncode
    write_json(ROOT / "review/supervisor_exit.json", {"time": now(), "pid": os.getpid(), "exit_code": code})
    print("SUPERVISOR_EXIT code=%d" % code, flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
