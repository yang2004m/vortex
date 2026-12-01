"""Versioned WDDM training-competition guard around the frozen v1 computation.

The v1 interventions, 18 final models, 702 records and exact numerical tolerances
remain unchanged. This guard establishes no other identified experiment trainer;
it does NOT establish exclusive CUDA use. Verified desktop C+G applications may
use the GPU. Two externally identified GUI processes have unavailable path/type.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import importlib.util
import io
import json
import ntpath
import os
import re
import subprocess
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1_PATH = ROOT / "review/mechanism_diagnostic.py"
PROTOCOL_PATH = ROOT / "review/mechanism_protocol_v2.json"
spec = importlib.util.spec_from_file_location("frozen_mechanism_v1", V1_PATH)
v1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v1)
torch, common, engine = v1.torch, v1.common, v1.engine

DESKTOP_NAMES = {
    "chatgpt.exe", "applicationframehost.exe", "explorer.exe", "crossdeviceresume.exe",
    "notepad.exe", "startmenuexperiencehost.exe", "searchhost.exe", "textinputhost.exe",
    "msedgewebview2.exe", "wwahost.exe", "chxsmartscreen.exe", "codex-computer-use-swift.exe",
    "shellexperiencehost.exe", "snippingtool.exe", "shellhost.exe", "lockapp.exe", "awesun.exe",
    "marktext.exe", "promecefpluginhost.exe", "chrome.exe", "systemsettings.exe", "dwm.exe", "v2rayn.exe",
}
CAVEAT = (
    "WDDM C+G desktop and network GUI applications can use the GPU. This evidence-backed "
    "guard checks absence of another identified experimental trainer, not strict CUDA "
    "exclusivity or absence of all GPU computation. PIDs 608/dwm.exe and 22740/v2rayN.exe "
    "are separately authorized exact external CIM identities with unavailable path and "
    "missing full-table GPU Type. Fresh name and creation-time identity must still match."
)


def utc(value):
    # Windows round-trip dates have seven decimal places; Python 3.10 accepts
    # at most six. This truncation is only for age arithmetic, not identity.
    value = value.replace("Z", "+00:00")
    value = re.sub(r"(\.\d{6})\d+(?=[+-]\d{2}:\d{2}$)", r"\1", value)
    return datetime.fromisoformat(value).astimezone(timezone.utc)


def normalized_path(value):
    return ntpath.normcase(ntpath.normpath(value)) if value else None


def compute_pids(raw):
    pids = set()
    for row in csv.reader(io.StringIO(raw)):
        if not row or not row[0].strip():
            continue
        if len(row) != 3 or not row[0].strip().isdigit():
            raise RuntimeError("Unknown NVIDIA compute-apps inventory format")
        pids.add(int(row[0].strip()))
    return pids


def table_processes(raw):
    if "WDDM" not in raw or "Processes:" not in raw:
        raise RuntimeError("A successful WDDM full process table is required")
    result = {}
    pattern = re.compile(r"^\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+(C\+G|C|G)\s+(.+?)\s+(?:N/A|\d+MiB)\s*\|$")
    for line in raw.splitlines():
        match = pattern.match(line.strip())
        if match:
            pid = int(match.group(1))
            if pid in result and result[pid]["type"] != match.group(2):
                raise RuntimeError("Contradictory NVIDIA process types")
            result[pid] = {"type": match.group(2), "reported_name": match.group(3).strip()}
    if not result:
        raise RuntimeError("No identifiable WDDM GPU process rows")
    return result


def inventory_maps(value):
    if (value.get("schema_version") != 1 or value.get("cim_query_succeeded") is not True
            or value.get("cv_pid") != 42032 or value.get("cv_pid_exists") is not False):
        raise RuntimeError("External inventory does not prove original CV PID absence")
    processes = {}
    for row in value["cim_processes"]:
        pid = int(row["pid"])
        if pid in processes:
            raise RuntimeError("Duplicate CIM process identity")
        processes[pid] = row
    if 42032 in processes:
        raise RuntimeError("Original CV PID remains present")
    for key in ("full", "compute_apps"):
        if value["nvidia_smi"][key]["exit_code"] != 0:
            raise RuntimeError("External NVIDIA inventory failed")
    table = table_processes(value["nvidia_smi"]["full"]["stdout"])
    query = compute_pids(value["nvidia_smi"]["compute_apps"]["stdout"])
    return processes, table, query


def identity_equal(expected, actual, allow_null_path=False):
    if (str(expected.get("name", "")).casefold() != str(actual.get("name", "")).casefold()
            or not expected.get("creation_utc") or not actual.get("creation_utc")
            or expected["creation_utc"].replace("+00:00", "Z") != actual["creation_utc"].replace("+00:00", "Z")):
        raise RuntimeError("GPU/CIM process name or creation identity changed")
    before, after = normalized_path(expected.get("executable_path")), normalized_path(actual.get("executable_path"))
    if not allow_null_path and (not before or not after):
        raise RuntimeError("Unknown GPU executable path")
    if before != after:
        raise RuntimeError("GPU executable path changed")


def python_process(row):
    return bool(re.fullmatch(r"python(?:w|[0-9.]*)?\.exe", str(row.get("name", "")).casefold()))


def validate_cpu_service(row):
    command = str(row.get("command_line") or "").casefold()
    return (("-m http.server 8797" in command and "127.0.0.1" in command)
            or "serve_gallery.py" in command
            or ("review_server.py" in command and "--port 7931" in command))


def compare_inventories(evidence, fresh, protocol, self_pid):
    known, known_table, known_query = inventory_maps(evidence)
    actual, actual_table, actual_query = inventory_maps(fresh)
    exceptions = {int(row["pid"]): row for row in protocol["exact_gui_identity_exceptions"]}
    if set(exceptions) != {608, 22740}:
        raise RuntimeError("Only the two explicitly authorized GUI exceptions are permitted")
    known_gpu = set(known_table) | known_query
    actual_gpu = set(actual_table) | actual_query
    if not actual_gpu.issubset(known_gpu):
        raise RuntimeError("New or unknown GPU PID: " + str(sorted(actual_gpu - known_gpu)))
    checked = []
    # Verify every external GPU identity too, not merely whichever are still live.
    for pid in known_gpu:
        if pid not in known or str(known[pid].get("name", "")).casefold() not in DESKTOP_NAMES:
            raise RuntimeError("External GPU PID is not an explicitly identified desktop application")
        if python_process(known[pid]) or not known[pid].get("creation_utc"):
            raise RuntimeError("External GPU Python/unknown identity is forbidden")
        if pid in exceptions:
            identity_equal(exceptions[pid], known[pid], allow_null_path=True)
        elif pid not in known_table or known_table[pid]["type"] not in ("G", "C+G") or not known[pid].get("executable_path"):
            raise RuntimeError("Unknown external desktop GPU type/path")
    for pid in sorted(actual_gpu):
        if pid not in actual:
            raise RuntimeError("GPU PID is absent from fresh CIM evidence")
        identity_equal(known[pid], actual[pid], allow_null_path=pid in exceptions)
        if python_process(actual[pid]):
            raise RuntimeError("GPU Python workload is forbidden")
        if pid not in exceptions and (pid not in actual_table or actual_table[pid]["type"] not in ("G", "C+G")):
            raise RuntimeError("Unknown or pure-compute fresh GPU type")
        if pid in actual_table and actual_table[pid]["type"] == "C":
            raise RuntimeError("Pure-compute GPU process is forbidden")
        checked.append({"pid": pid, "name": actual[pid]["name"],
                        "executable_path": actual[pid].get("executable_path"),
                        "creation_utc": actual[pid]["creation_utc"],
                        "gpu_type": actual_table.get(pid, {}).get("type"),
                        "exact_gui_exception": pid in exceptions})
    services = []
    for pid, process in actual.items():
        if not python_process(process) or pid == self_pid:
            continue
        if pid not in known or not validate_cpu_service(known[pid]) or not validate_cpu_service(process):
            raise RuntimeError("Other Python workload is not a pinned CPU-only service: " + str(pid))
        identity_equal(known[pid], process)
        if (process.get("command_line") or "").strip() != (known[pid].get("command_line") or "").strip():
            raise RuntimeError("Pinned CPU service command changed")
        if pid in actual_gpu:
            raise RuntimeError("Pinned Python service unexpectedly uses GPU")
        services.append({"pid": pid, "name": process["name"], "creation_utc": process["creation_utc"]})
    return {"verified_desktop_gpu_processes": checked, "verified_cpu_services": services,
            "cv_pid_42032_absent": True, "other_identified_experiment_trainers": 0,
            "strict_cuda_exclusivity_claim": False, "caveat": CAVEAT}


def fresh_inventory():
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    def run(arguments, timeout):
        result = subprocess.run(arguments, capture_output=True, text=True, encoding="utf-8",
                                timeout=timeout, creationflags=flags)
        if result.returncode:
            raise RuntimeError("Fresh read-only GPU/CIM inventory failed: " + result.stderr.strip())
        return {"stdout": result.stdout, "stderr": result.stderr, "exit_code": result.returncode}
    full = run(["nvidia-smi"], 15)
    query = run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader,nounits"], 15)
    command = (
        "$ErrorActionPreference='Stop';[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false);"
        "$rows=@(Get-CimInstance Win32_Process|ForEach-Object{"
        "[ordered]@{pid=[int]$_.ProcessId;name=$_.Name;executable_path=$_.ExecutablePath;"
        "command_line=$_.CommandLine;creation_utc=if($_.CreationDate){$_.CreationDate.ToUniversalTime().ToString('o')}else{$null};"
        "parent_pid=[int]$_.ParentProcessId}});$rows|ConvertTo-Json -Depth 4 -Compress"
    )
    cim = run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command], 30)
    rows = json.loads(cim["stdout"].lstrip("\ufeff"))
    if isinstance(rows, dict):
        rows = [rows]
    return {"schema_version": 1, "captured_utc": datetime.now(timezone.utc).isoformat(),
            "cv_pid": 42032, "cv_pid_exists": any(int(r["pid"]) == 42032 for r in rows),
            "cim_query_succeeded": True, "cim_processes": rows,
            "nvidia_smi": {"full": full, "compute_apps": query}}


def check_protocol():
    protocol = common.read_json(PROTOCOL_PATH)
    if (protocol.get("wrapper_script_sha256") != v1.sha256(__file__)
            or protocol.get("diagnostic_script_sha256") != v1.sha256(V1_PATH)
            or protocol.get("frozen_v1_protocol_sha256") != v1.sha256(ROOT / "review/mechanism_protocol.json")):
        raise RuntimeError("Versioned wrapper or frozen v1 signature changed")
    if (protocol.get("cuda_guard_version") != 2
            or protocol.get("external_inventory_max_age_seconds") != 1800
            or protocol.get("normal_reproduction_tolerance") != v1.TOLERANCE):
        raise RuntimeError("Only the versioned guard may change; tolerances remain fixed")
    evidence_path = Path(protocol["external_inventory"]["path"])
    v1.verify_file(protocol["external_inventory"])
    evidence = common.read_json(evidence_path)
    # No live subprocess, CUDA query or model load in --check.
    compare_inventories(evidence, evidence, protocol, self_pid=-1)
    v1.PROTOCOL_PATH = PROTOCOL_PATH
    v1.protocol_check()
    return protocol, evidence


def guard_fixture(protocol):
    def fail(evidence, fresh):
        try:
            compare_inventories(evidence, fresh, protocol, self_pid=-1)
        except RuntimeError:
            return True
        raise RuntimeError("Guard fixture did not reject unknown workload")
    import copy
    evidence = common.read_json(protocol["external_inventory"]["path"])
    fresh = copy.deepcopy(evidence)
    compare_inventories(evidence, fresh, protocol, self_pid=-1)
    fresh["nvidia_smi"]["compute_apps"]["stdout"] += "999999, [Insufficient Permissions], [N/A]\n"
    assert fail(evidence, fresh)
    fresh = copy.deepcopy(evidence)
    target = next(r for r in fresh["cim_processes"] if r["pid"] == 608)
    target["creation_utc"] = "2026-10-19T00:00:00Z"
    assert fail(evidence, fresh)
    fresh = copy.deepcopy(evidence)
    fresh["cim_processes"].append({"pid": 999998, "name": "python.exe", "command_line": "python train.py"})
    assert fail(evidence, fresh)
    return {"known_desktops_accepted": True, "unknown_gpu_pid_rejected": True,
            "reused_pid_creation_change_rejected": True, "unknown_python_rejected": True,
            "cuda_context_requested": False, "real_images_used": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--attempt-id", default="v2")
    args = parser.parse_args()
    if not re.fullmatch(r"v2(?:_[A-Za-z0-9_-]+)?", args.attempt_id):
        raise ValueError("v2 uses a new, explicitly versioned attempt namespace")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    try:
        protocol, evidence = check_protocol()
        if args.check:
            report = {"status": "PASS", "run_launched": False, "optimizer_updates": 0,
                      "wrapper_script_sha256": v1.sha256(__file__), "protocol_sha256": v1.sha256(PROTOCOL_PATH),
                      "frozen_v1_script_sha256": v1.sha256(V1_PATH), "external_inventory": protocol["external_inventory"],
                      "guard_fixture": guard_fixture(protocol), "intervention_fixture": v1.fixture_check(), "caveat": CAVEAT}
        else:
            def guarded_inventory():
                age = (datetime.now(timezone.utc) - utc(evidence["captured_utc"])).total_seconds()
                if not 0 <= age <= protocol["external_inventory_max_age_seconds"]:
                    raise RuntimeError("External read-only evidence is stale or future-dated")
                fresh = fresh_inventory()
                report = compare_inventories(evidence, fresh, protocol, self_pid=os.getpid())
                report.update(external_inventory=protocol["external_inventory"], captured_utc=fresh["captured_utc"],
                              wrapper_script_sha256=v1.sha256(__file__), mechanism_protocol_sha256=v1.sha256(PROTOCOL_PATH))
                evidence_dir = ROOT / "results/mechanism_diagnostic_guard_v2"
                evidence_dir.mkdir(parents=True, exist_ok=True)
                proof_path = evidence_dir / (uuid.uuid4().hex + ".json")
                v1.atomic_json(proof_path, {"assessment": report, "fresh_inventory": fresh})
                report["fresh_inventory_file"] = engine.bound_file(proof_path)
                return report
            v1.assert_cuda_idle = guarded_inventory
            v1.LIMITS = v1.LIMITS + " " + CAVEAT
            with v1.ProcessLock(ROOT):
                report = v1.run_diagnostic(protocol, torch.device("cuda"), args.attempt_id)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return 0
    except BaseException as exc:
        record = {"utc": v1.utc_now(), "version": 2, "training_requested": False,
                  "run_requested": args.run, "error_type": type(exc).__name__, "message": str(exc),
                  "traceback": traceback.format_exc()}
        if args.run:
            v1.atomic_json(ROOT / "results/errors" / ("mechanism_v2_" + uuid.uuid4().hex + ".json"), record)
        print(json.dumps(record, ensure_ascii=False, indent=2), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
