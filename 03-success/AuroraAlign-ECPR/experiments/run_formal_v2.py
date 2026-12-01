"""Persistent, fail-fast supervisor for the preregistered v2 run."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not args.run_id.replace("-", "").replace("_", "").isalnum():
        parser.error("Invalid run-id")
    run = ROOT / "runs_v2" / args.run_id
    run.mkdir(parents=True, exist_ok=True)
    state = {"run_id": args.run_id, "supervisor_pid": os.getpid(),
             "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
             "status": "running", "completed_stages": []}

    def save():
        tmp = run / "status.tmp"
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(run / "status.json")

    def step(stage, fold=0, split="val"):
        state.update(status="running", stage=stage, fold=fold, split=split)
        save()
        cmd = [sys.executable, "-u", str(ROOT / "run_v2.py"), stage,
               "--run-id", args.run_id, "--fold", str(fold), "--split", split]
        path = run / f"fold{fold}_{split}_{stage}.log"
        print(f"START {fold} {split} {stage} log={path}", flush=True)
        with path.open("a", encoding="utf-8") as log:
            child = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            state["child_pid"] = child.pid
            save()
            code = child.wait()
        if code:
            raise RuntimeError(f"{stage} fold{fold}/{split} failed with exit {code}; see {path}")
        state["completed_stages"].append({"stage": stage, "fold": fold, "split": split})
        save()

    def check_gate(fold):
        result = json.loads((run / f"fold{fold}/val/analysis.json").read_text())
        gates = result["gates"]
        if not all(gates.values()):
            state.update(status="stopped_gate", fold=fold, gates=gates,
                         reason="Development validation did not pass; no test expansion or distillation.")
            save()
            print(f"STOPPED_GATE fold{fold}: {gates}", flush=True)
            return False
        return True

    try:
        # Archive exact code/config before any inference, and refuse changed resumes.
        sources = [ROOT / "run_v2.py", ROOT / "configs/protocol_v2.yaml",
                   ROOT / "src/models/qwen4b_teacher.py", Path(__file__)]
        sources += sorted((ROOT / "src/ecpr_v2").glob("*.py"))
        hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        lock = run / "protocol_lock.json"
        if lock.exists() and json.loads(lock.read_text()) != hashes:
            raise RuntimeError("Protocol changed; cannot resume this formal run")
        if not lock.exists():
            lock.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
            with zipfile.ZipFile(run / "source_snapshot.zip", "w") as archive:
                for p in sources:
                    archive.write(p, str(p.relative_to(ROOT)))
        save()
        for fold in range(5):
            for stage in ("prepare", "probe", "analyze"):
                step(stage, fold, "val")
            if not check_gate(fold):
                return
            for stage in ("prepare", "probe", "analyze"):
                step(stage, fold, "test")
        step("summarize")
        state.update(status="complete", reason="All five held-out folds and paired summary completed.")
        save()
        print("FORMAL_COMPLETE", flush=True)
    except Exception as error:
        state.update(status="failed", error=str(error))
        save()
        raise


if __name__ == "__main__":
    main()
