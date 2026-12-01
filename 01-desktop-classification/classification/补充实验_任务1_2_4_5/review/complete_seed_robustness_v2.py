"""Signed v2 recovery: read-only reuse seed42; complete seed2026 robustness.

Preserves both v1 scripts, the v1 extension manifest/bindings, and its failure
record. Preflight checks both old PIDs before any GPU import or result writes.
The v2 namespace records its parent hashes and the CSV alias repair explicitly.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

REVIEW = Path(__file__).resolve().parent
SUPPLEMENT = REVIEW.parent
RESULTS = Path(r"D:\CodexExperiments\classification\20261014_tasks1245")
V1_SCRIPT_SHA = "3e914d22408d0a715dfd3810cb9249cf049a01a6889b5184033bb838d77f022d"
V1_AUDITOR_SHA = "c9ec3e5f9aab64a6311fdd6861fdec05fcefa18b1cf3acf55a7596082ed23022"
V1_MANIFEST_SHA = "f364c13c6b64027a81c6c40c553c32b87444f98bb09d7093237f4d61b8a79aa4"
V1_BINDING_SHA = {42: "297bafbe295a4f5b242400deac0d3d0da917f9208be30f2855ab96864858788d",
                  2026: "28a37901f0a72da07c067f733cc21e3de738362893941f020343322c30e17401"}
V1_FAILURE_NAME = "seed_robustness_extension_failure_20261016_084150_518354.json"
V1_FAILURE_SHA = "50fc2f67f2295f42dc99e31b537bb2db96359239f5e551a90d35d3e0cc53ff50"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def checked_v1():
    for path, expected in ((REVIEW / "complete_seed_robustness.py", V1_SCRIPT_SHA),
                           (REVIEW / "validate_three_seed_results.py", V1_AUDITOR_SHA)):
        if sha(path) != expected:
            raise ValueError("Immutable v1 script hash mismatch: " + str(path))
    spec = importlib.util.spec_from_file_location("recovery_immutable_v1", REVIEW / "complete_seed_robustness.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def data_snapshot(destination, names=("robustness", "strong_arc_negative_diagnostic")):
    return {p.relative_to(destination).as_posix(): sha(p) for name in names
            for p in sorted((destination/name).rglob("*")) if p.is_file()}


def require_old_processes_finished(v1, root):
    for pid in (41512, 67940):
        if v1.process_is_running(pid):
            raise RuntimeError(f"Previous PID {pid} is still running; refusing GPU use")
    v1.require_pipeline_finished(root)
    active = root / "extensions/three_seed_robustness_v2/status.json"
    if active.exists():
        status = read_json(active)
        pid = status.get("pid")
        if pid and int(pid) != os.getpid() and v1.process_is_running(pid):
            raise RuntimeError("Another v2 extension is running: " + str(pid))


def parent_checks(v1, root):
    require_old_processes_finished(v1, root)
    old = root / "extensions/three_seed_robustness"
    manifest_path = old / "extension_manifest.json"
    if sha(manifest_path) != V1_MANIFEST_SHA:
        raise ValueError("Original v1 manifest SHA mismatch")
    parent = read_json(manifest_path)
    expected, inputs = v1.preflight(root)
    if expected != parent:
        raise ValueError("Current source/model/data/protocol semantics differ from the immutable v1 manifest")
    for seed in (42,2026):
        path = old / f"seed_{seed}_binding.json"
        binding = {"manifest_sha256": V1_MANIFEST_SHA, "seed": seed, "checkpoint": parent["training"][str(seed)]}
        if sha(path) != V1_BINDING_SHA[seed] or read_json(path) != binding:
            raise ValueError("Original v1 seed binding mismatch: " + str(seed))
    failure_path = REVIEW / V1_FAILURE_NAME
    if sha(failure_path) != V1_FAILURE_SHA:
        raise ValueError("Original v1 failure record changed")
    failure = read_json(failure_path)
    if "KeyError" not in failure.get("traceback", "") or "condition" not in failure["traceback"]:
        raise ValueError("Unexpected parent failure; migration requires renewed review")
    return parent, inputs, failure


def audit_existing_seed42(v1, root):
    from validate_three_seed_results_v2 import Audit, audit_localization, audit_robustness, audit_thresholds, audit_complexity
    destination = root / "new_models/trained_spatial_channel_seed_42"
    v1.check_existing_config_templates(root, destination)
    before = data_snapshot(destination)
    audit = Audit()
    audit.attempt("seed42 fixed localization", destination,
                  lambda: audit_localization(audit, destination / "localization_fixed_vortex", deep_cache=True))
    audit.attempt("seed42 thresholds", destination, lambda: audit_thresholds(audit,destination))
    audit.attempt("seed42 full robustness", destination,
                  lambda: audit_robustness(audit,destination,expected_complete=True,deep_cache=True))
    audit.attempt("seed42 negative diagnostic", destination,
                  lambda: audit_localization(audit,destination/"strong_arc_negative_diagnostic",40,0,deep_cache=True))
    audit.attempt("seed42 complexity", destination, lambda:audit_complexity(audit,destination/"complexity"))
    if data_snapshot(destination) != before:
        raise ValueError("Seed42 results changed during the read-only migration audit")
    report = audit.save(REVIEW,"v2_migration_seed42")
    if audit.errors:
        raise ValueError("Seed42 independent audit failed; see " + str(report))
    return before, {"passed": True, "check_count": audit.check_count,
                    "auditor_sha256": sha(REVIEW/"validate_three_seed_results_v2.py")}, str(report)


def preflight(v1, root):
    parent, inputs, failure = parent_checks(v1,root)
    v1.log("v2_readonly_seed42_acceptance_started")
    snapshot, proof, report_path = audit_existing_seed42(v1,root)
    manifest = {"extension": "three-seed frozen robustness recovery v2", "version": 2,
                "parent_v1_manifest_sha256": V1_MANIFEST_SHA,
                "parent_v1_script_sha256": V1_SCRIPT_SHA, "parent_v1_auditor_sha256": V1_AUDITOR_SHA,
                "parent_v1_binding_sha256": {str(k):v for k,v in V1_BINDING_SHA.items()},
                "parent_v1_failure_path": str(REVIEW/V1_FAILURE_NAME), "parent_v1_failure_sha256": V1_FAILURE_SHA,
                "parent_v1_failure_record": failure,
                "repair_reason": "CSV schema alias only: combined localization_summary.csv stores condition as name; v1 auditor incorrectly required condition",
                "numeric_code_unchanged": True, "no_training": True, "no_legacy_pooling": True,
                "results_root": str(root.resolve()), "existing_anchor_seed": 26,
                "read_only_reused_seed": 42, "new_evaluation_seed": 2026,
                "perturbation_seed": 26, "conditions_including_clean": 19, "target_class": 1,
                "original_protocol_preserved_sha256": parent["original_protocol_preserved_sha256"],
                "source_hashes": parent["source_hashes"], "project_hashes": parent["project_hashes"],
                "training": parent["training"], "localization_input_manifest": parent["localization_input_manifest"],
                "negative_ids": parent["negative_ids"], "seed42_output_sha256": snapshot,
                "seed42_acceptance": proof, "script_sha256": sha(__file__),
                "auditor_sha256": sha(REVIEW/"validate_three_seed_results_v2.py"),
                "scene_label_scope": "AI visual screening, exploratory, not expert annotation"}
    extension = root / "extensions/three_seed_robustness_v2"
    path = extension / "extension_manifest.json"
    if path.exists() and read_json(path) != manifest:
        raise ValueError("Existing v2 manifest mismatch; refusing overwrite")
    destination = root / "new_models/trained_spatial_channel_seed_2026"
    binding = extension / "seed_2026_binding.json"
    if not binding.exists() and any(p.exists() and any(p.iterdir()) for p in
        (destination/"robustness", destination/"strong_arc_negative_diagnostic")):
        raise ValueError("Seed2026 already has unsigned result directories; refusing overwrite")
    v1.check_existing_config_templates(root,destination)
    v1.log("v2_preflight_passed", seed42_report=report_path, reused_seed42=True)
    return manifest, inputs, report_path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root",type=Path,default=RESULTS)
    parser.add_argument("--preflight-only",action="store_true")
    args=parser.parse_args()
    root=args.output_root.resolve()
    v1=checked_v1()
    manifest, inputs, migration_report=preflight(v1,root)
    if args.preflight_only:
        return 0
    extension=root/"extensions/three_seed_robustness_v2"
    extension.mkdir(parents=True,exist_ok=True)
    import msvcrt
    with (extension/"run.lock").open("a+b") as lock:
        if lock.tell()==0:
            lock.write(b"0");lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        require_old_processes_finished(v1,root)
        v1.freeze(extension/"extension_manifest.json",manifest)
        v1.freeze(extension/"seed_42_readonly_binding.json",{
            "parent_binding_sha256":V1_BINDING_SHA[42],"v2_manifest_sha256":sha(extension/"extension_manifest.json"),
            "reuse_mode":"read-only, independently audited; never rerun or rewrite seed42 numeric outputs"})
        v1.freeze(extension/"seed_2026_binding.json",{
            "v2_manifest_sha256":sha(extension/"extension_manifest.json"),"checkpoint":manifest["training"]["2026"],"seed":2026})
        reused=root/"new_models/trained_spatial_channel_seed_42"
        destination=root/"new_models/trained_spatial_channel_seed_2026"
        protected=v1.protected_snapshot(destination)
        state={"status":"running","pid":os.getpid(),"started_at":v1.timestamp(),
               "seed42_reused_readonly":True,"migration_acceptance":migration_report}
        v1.write_json(extension/"status.json",state)
        from validate_three_seed_results_v2 import Audit,audit_robustness,audit_localization,run_audit
        existing=Audit()
        existing.attempt("existing seed2026 robustness",destination,
                         lambda:audit_robustness(existing,destination,expected_complete=False,deep_cache=True))
        existing.attempt("existing seed2026 negatives",destination,
                         lambda:audit_localization(existing,destination/"strong_arc_negative_diagnostic",40,0,False,True))
        if existing.errors:
            report=existing.save(REVIEW,"v2_existing_seed2026_failure")
            raise ValueError("Existing seed2026 data are incompatible: "+str(report))
        completed=(destination/"robustness/completion.json").exists() and (destination/"strong_arc_negative_diagnostic/completion.json").exists()
        if not completed:
            # GPU import and work occur only after all migration/hash/process gates.
            os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
            sys.dont_write_bytecode=True
            sys.path.insert(0,str(SUPPLEMENT/"code"))
            import torch
            from map_evaluation import imagefolder_records,load_checkpoint_model,parse_box_file,run_localization
            from robustness import run_robustness
            checkpoint=Path(manifest["training"]["2026"]["checkpoint"])
            if sha(checkpoint)!=manifest["training"]["2026"]["checkpoint_sha256"]:
                raise ValueError("Seed2026 checkpoint changed after preflight")
            payload=torch.load(checkpoint,map_location="cpu",weights_only=False)
            if (payload.get("seed")!=2026 or payload.get("variant")!="spatial_channel"
                    or payload.get("classes")!=["0","1"] or payload.get("class_to_idx")!={"0":0,"1":1}):
                raise ValueError("Seed2026 checkpoint metadata mismatch")
            del payload
            model,classes,load_report=load_checkpoint_model(v1.PROJECT,checkpoint,"cuda",classes=["0","1"],for_localization=True)
            if load_report!=read_json(destination/"localization_fixed_vortex/config.json")["checkpoint"]:
                raise ValueError("Strict model signature differs from completed seed2026 localization")
            validation=imagefolder_records(Path(manifest["training"]["2026"]["data_root"])/"val",["0","1"])
            localization=parse_box_file(v1.PROJECT/"data/Aurora/box.txt",v1.PROJECT/"data/Aurora/loc_test")
            negatives=[{"filename":Path(r["path"]).name,"path":str(Path(r["path"]).resolve()),"boxes":[],"negative_class_label":0}
                       for r in v1.csv_rows(SUPPLEMENT/"labels/strong_arc_negatives.csv")]
            v1.log("v2_seed2026_started",checkpoint_sha256=load_report["checkpoint_sha256"])
            run_robustness(model,validation,localization,destination/"robustness","cuda",classes=classes,
                           batch_size=4,loc_batch_size=1,checkpoint_report=load_report,
                           difficulty_manifest=SUPPLEMENT/"labels/difficulty_manifest_ai.csv",seed=26)
            run_localization(model,negatives,destination/"strong_arc_negative_diagnostic","cuda",class_strategy="fixed",
                             target_class=1,checkpoint_report=load_report,batch_size=1)
            del model
            gc.collect();torch.cuda.empty_cache()
        if data_snapshot(reused)!=manifest["seed42_output_sha256"] or v1.protected_snapshot(destination)!=protected:
            raise ValueError("Read-only seed42 or original seed2026 artifacts changed")
        if sha(root/"protocol.json")!=manifest["original_protocol_preserved_sha256"]:
            raise ValueError("Original protocol changed")
        # Reverify all parent source/data/model/failure bindings, never rewriting v1.
        parent_checks(v1,root)
        final=run_audit(root,REVIEW,deep_cache=True)
        if final["errors"]:
            raise ValueError("Final v2 acceptance failed: "+final["report_path"])
        v1.write_json(extension/"seed_2026_output_hashes.json",data_snapshot(destination))
        state.update(status="complete",completed_at=v1.timestamp(),final_acceptance=final["report_path"])
        v1.write_json(extension/"status.json",state)
        v1.log("v2_extension_complete",final_acceptance=final["report_path"])
    return 0


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        # Failure diagnostics are new C: files; v1/v2 signed manifests stay intact.
        path=REVIEW/("seed_robustness_extension_v2_failure_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".json")
        payload={"status":"failed","error":str(error),"traceback":traceback.format_exc()}
        with path.open("x",encoding="utf-8") as handle:
            json.dump(payload,handle,ensure_ascii=False,indent=2)
        print(json.dumps({"event":"v2_extension_failed","error":str(error),"failure_report":str(path)},ensure_ascii=True),flush=True)
        raise
