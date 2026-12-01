"""Independent CPU audit; writes only review/p2_evaluation_*; imports no project code."""
from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import io
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).absolute().parents[1]
ARMS = ("G0A0", "G1A0", "G0A1", "G1A1")
GROUPS = ("validation", "test_locked", "positive", "negative")
THRESHOLDS = (.1, .3, .5)
COUNTS = {"validation": 256, "test_locked": 256, "positive": 39, "negative": 40}
INPUTS = {}
CHECKS = {}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    path = Path(path)
    INPUTS[str(path.relative_to(ROOT))] = sha(path)
    return json.loads(path.read_text(encoding="utf-8-sig"),
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Nonfinite JSON: " + x)))


def need(condition, label):
    CHECKS[label] = CHECKS.get(label, 0) + 1
    if not condition:
        raise AssertionError(label)


def close(actual, expected, label):
    need(actual is None if expected is None else
         isinstance(actual, (int, float)) and not isinstance(actual, bool) and
         math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12), label)


def finite(value):
    if isinstance(value, float):
        need(math.isfinite(value), "finite_json_numbers")
    elif isinstance(value, dict):
        for item in value.values():
            finite(item)
    elif isinstance(value, list):
        for item in value:
            finite(item)


def xyxy(value):
    return [value[k] for k in ("x1", "y1", "x2", "y2")] if isinstance(value, dict) else value


def iou(a, b):
    a, b = xyxy(a), xyxy(b)
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union


def optimal(predictions, boxes, threshold=.5):
    # Enumerate subsets of <=10 predictions. For each GT, either skip it or
    # allocate an unused eligible prediction. No scipy/Hungarian/shared code.
    states = {0: (0., ())}
    for gt_index, target in enumerate(boxes):
        updated = dict(states)
        for mask, (total, matches) in states.items():
            for pred_index, prediction in enumerate(predictions):
                overlap = iou(prediction, target)
                if not (mask & (1 << pred_index)) and overlap > threshold:
                    new_mask = mask | (1 << pred_index)
                    candidate = (total + overlap, matches + ((pred_index, gt_index, overlap),))
                    if new_mask not in updated or candidate[0] > updated[new_mask][0]:
                        updated[new_mask] = candidate
        states = updated
    mask, (total, matches) = max(states.items(), key=lambda item: (bin(item[0]).count("1"), item[1][0]))
    return len(matches), total, matches


def metrics(tp, fp, fn):
    return {"TP": tp, "FP": fp, "FN": fn, "n_gt": tp+fn, "n_predictions": tp+fp,
            "precision": tp/(tp+fp) if tp+fp else 0., "recall": tp/(tp+fn) if tp+fn else None,
            "f1": 2*tp/(2*tp+fp+fn) if tp+fn else None}


def truth(record):
    boxes = record.get("boxes")
    if boxes:
        need(not record.get("negative_group"), "no_positive_boxes_in_negative_record")
        return boxes, "positive_boxes"
    if record.get("negative_group"):
        return [], "explicit_negative_group"
    return None, "unannotated_no_spatial_ground_truth"


def self_test():
    cases = []
    def test(name, actual):
        need(actual, "self_test_" + name)
        cases.append(name)
    test("continuous_strict_boundary", optimal([[0,0,2,1]], [[0,0,1,1]])[0] == 0)
    test("one_to_one", optimal([[0,0,1,1], [0,0,1,1]], [[0,0,1,1]])[0] == 1)
    # Box-realizable example where greedy highest-IoU loses cardinality.
    p, g = [[0,0,10,1], [0,0,6,1]], [[0,0,10,1], [4,0,10,1]]
    test("cardinality_before_iou", optimal(p, g)[0] == 2)
    p, g = [[0,0,10,1], [1,0,11,1]], [[0,0,10,1], [1,0,11,1]]
    test("max_iou_secondary", optimal(p, g)[:2] == (2, 2.))
    test("pooled_f1", metrics(1,0,1)["f1"] == 2/3)
    test("negative_and_empty_null", metrics(0,1,0)["f1"] is None and metrics(0,0,0)["recall"] is None)
    test("unannotated_not_negative", truth({"boxes": []})[0] is None)
    test("explicit_negative", truth({"boxes": [], "negative_group": "known"})[0] == [])
    return cases


def process_active(pid):
    if os.name != "nt":
        raise RuntimeError("Windows PID guard required")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if not handle:
        error = ctypes.get_last_error()
        if error == 87:  # ERROR_INVALID_PARAMETER: this PID does not exist.
            return False
        raise OSError(error, "Cannot independently confirm pipeline PID exit")
    try:
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        wait = kernel.WaitForSingleObject(handle, 0)
        if wait not in (0, 258):
            raise OSError(ctypes.get_last_error(), "Cannot query pipeline process state")
        return wait == 258
    finally:
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel.CloseHandle(handle)


def check_box(box, width, height):
    values = xyxy(box)
    need(len(values) == 4 and all(isinstance(v, (int,float)) and math.isfinite(v) for v in values), "finite_xyxy")
    need(0 <= values[0] < values[2] <= width and 0 <= values[1] < values[3] <= height, "native_xyxy_bounds_positive_area")


def audit_evaluation(path, records, image_cache, final_shas, binding_sha):
    data = read(path)
    finite(data)
    arm, group, threshold = data["arm"], data["group"], data["settings"]["score_threshold"]
    need(path.name == f"{arm}_{group}_t{threshold:.1f}.json", "filename_metadata_match")
    need(data["seed"] == 2026 and data["stage"] == "screen", "frozen_seed_stage")
    need(data["domain"] == ("synthetic" if group in GROUPS[:2] else "aurora_diagnostic" if group == "positive" else "aurora_negative"), "domain_metadata")
    need(data["checkpoint_sha256"] == final_shas[arm] and data["binding_sha256"] == binding_sha, "evaluation_model_binding")
    settings = data["settings"]
    expected_settings = {"input_size": 224, "input": "RGB_float32_0_to_1", "resize": "PIL_BILINEAR_stretch",
                         "score_kind": "absolute_sigmoid_no_minmax", "topk": 10, "nms_iou": .3,
                         "iou_threshold": .5, "iou_comparison": ">", "negative_requires_explicit_group": True}
    for key, expected in expected_settings.items():
        need(settings.get(key) == expected, "registered_setting_" + key)
    need(threshold in THRESHOLDS, "registered_descriptive_threshold")
    rows = data["per_image"]
    need(len(rows) == len(records) == COUNTS[group], "manifest_image_count")
    tp = fp = fn = positive = negative = unannotated = negative_predictions = 0
    for index, (row, record) in enumerate(zip(rows, records)):
        need(row["image_index"] == index, "image_index_order")
        path_native = Path(record["path"])
        if not path_native.is_absolute():
            path_native = ROOT / path_native
        key = os.path.normcase(os.path.abspath(path_native))
        need(os.path.normcase(os.path.abspath(row["path"])) == key, "manifest_native_path")
        if key not in image_cache:
            raw = path_native.read_bytes()
            with Image.open(io.BytesIO(raw)) as image:
                width, height = image.size
            image_cache[key] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "width": width, "height": height}
        actual = image_cache[key]
        for field, expected in actual.items():
            need(row.get(field) == expected and record.get(field, expected) == expected, "source_actual_manifest_" + field)
        expected_boxes, expected_kind = truth(record)
        need(row["id"] == record.get("id", path_native.stem), "manifest_id")
        need(row["boxes"] == expected_boxes and row["annotation_kind"] == expected_kind, "manifest_ground_truth")
        need(row.get("group") == record.get("group") and row.get("negative_group") == record.get("negative_group"), "manifest_group_markers")
        predictions = row["predictions"]
        need(len(predictions) <= 10, "top10_bound")
        need(all(predictions[i]["score"] >= predictions[i+1]["score"] for i in range(len(predictions)-1)), "descending_absolute_score")
        for prediction in predictions:
            check_box(prediction, actual["width"], actual["height"])
            score = prediction["score"]
            need(isinstance(score, (int,float)) and math.isfinite(score) and threshold <= score <= 1., "finite_score_threshold_probability")
        for i in range(len(predictions)):
            for j in range(i):
                need(iou(predictions[i], predictions[j]) <= .3 + 1e-12, "nms_pairwise_constraint")
        need(row["evaluated"] is (expected_boxes is not None), "unannotated_excluded")
        if expected_boxes is None:
            need(row["metrics"] is None, "unannotated_null_metrics")
            unannotated += 1
            continue
        for box in expected_boxes:
            check_box(box, actual["width"], actual["height"])
        nmatch, total_iou, _ = optimal(predictions, expected_boxes)
        expected_metrics = metrics(nmatch, len(predictions)-nmatch, len(expected_boxes)-nmatch)
        need(all(isinstance(row["metrics"].get(k), int) and not isinstance(row["metrics"].get(k), bool)
                 for k in ("TP", "FP", "FN", "n_gt", "n_predictions")), "integer_image_counts")
        for name, expected in expected_metrics.items():
            close(row["metrics"].get(name), expected, "independent_image_" + name)
        matches = row["metrics"]["matches"]
        need(len(matches) == nmatch, "reported_maximum_cardinality")
        need(len({m["prediction_index"] for m in matches}) == nmatch and len({m["gt_index"] for m in matches}) == nmatch, "reported_one_to_one_matches")
        reported_iou = 0.
        for match in matches:
            pi, gi = match["prediction_index"], match["gt_index"]
            need(isinstance(pi,int) and isinstance(gi,int) and 0 <= pi < len(predictions) and 0 <= gi < len(expected_boxes), "valid_match_indices")
            overlap = iou(predictions[pi], expected_boxes[gi])
            need(overlap > .5, "strict_iou_greater_than_half")
            close(match["iou"], overlap, "continuous_no_plus_one_iou")
            reported_iou += overlap
        close(reported_iou, total_iou, "reported_maximum_total_iou_secondary")
        tp += expected_metrics["TP"]; fp += expected_metrics["FP"]; fn += expected_metrics["FN"]
        if expected_kind == "explicit_negative_group":
            negative += 1
            negative_predictions += len(predictions)
        else:
            positive += 1
    expected_aggregate = metrics(tp,fp,fn)
    expected_aggregate.update(image_count=positive+negative, input_image_count=len(rows), evaluated_image_count=positive+negative,
                              unannotated_image_count=unannotated, positive_image_count=positive, negative_image_count=negative,
                              false_positives_per_negative_image=negative_predictions/negative if negative else None)
    need(all(isinstance(data["aggregate"].get(k), int) and not isinstance(data["aggregate"].get(k), bool)
             for k in ("TP", "FP", "FN", "n_gt", "n_predictions", "image_count", "input_image_count", "evaluated_image_count",
                       "unannotated_image_count", "positive_image_count", "negative_image_count")), "integer_aggregate_counts")
    for name, expected in expected_aggregate.items():
        close(data["aggregate"].get(name), expected, "independent_pooled_" + name)
    for name, expected in {"iou_threshold": .5, "iou_comparison": ">", "coordinate_convention": "continuous_xyxy_no_plus_one",
                           "matching": "maximum_cardinality_then_maximum_total_iou", "aggregation": "pooled_box_counts"}.items():
        need(data["aggregate"].get(name) == expected, "aggregate_contract_" + name)
    if group == "positive":
        need(tp+fn == 45, "historical_45_boxes")
    if group == "negative":
        need(positive == 0 and data["aggregate"]["recall"] is None and data["aggregate"]["f1"] is None, "negative_null_recall_f1")
    return data, expected_aggregate


def cell(value):
    return "" if value is None else str(value)


def audit_csv(evaluations):
    expected = {"evaluation_summary": [], "per_image_metrics": [], "prediction_boxes": []}
    meta_keys = ("arm", "seed", "stage", "domain", "group", "checkpoint_sha256")
    summary_keys = ("input_image_count", "evaluated_image_count", "unannotated_image_count", "positive_image_count", "negative_image_count",
                    "n_gt", "n_predictions", "TP", "FP", "FN", "precision", "recall", "f1", "false_positives_per_negative_image")
    image_keys = ("image_index", "id", "path", "sha256", "bytes", "width", "height", "annotation_kind", "negative_group", "evaluated")
    for path, data in sorted(evaluations.items(), key=lambda item: str(item[0])):
        meta = {key: data.get(key) for key in meta_keys}
        meta.update(evaluation_file=str(path.relative_to(ROOT)), evaluation_sha256=INPUTS[str(path.relative_to(ROOT))], score_threshold=data["settings"]["score_threshold"])
        expected["evaluation_summary"].append({**meta, **{key: data["aggregate"].get(key) for key in summary_keys}})
        for row in data["per_image"]:
            image_meta = {**meta, **{key: row.get(key) for key in image_keys}}
            one = row["metrics"] or {}
            expected["per_image_metrics"].append({**image_meta, **{key: one.get(key) for key in ("TP", "FP", "FN", "precision", "recall", "f1")},
                                                  "gt_boxes": json.dumps(row["boxes"], ensure_ascii=False), "prediction_count": len(row["predictions"])})
            for index, pred in enumerate(row["predictions"]):
                expected["prediction_boxes"].append({**image_meta, "prediction_index": index, **pred})
    counts = {}
    for name, expected_rows in expected.items():
        path = ROOT / "reports/source" / (name + ".csv")
        INPUTS[str(path.relative_to(ROOT))] = sha(path)
        with path.open(encoding="utf-8-sig", newline="") as handle:
            actual_rows = list(csv.DictReader(handle))
        normalized = [{key: cell(value) for key, value in row.items()} for row in expected_rows]
        need(actual_rows == normalized, "csv_exact_source_rows_" + name)
        counts[name] = len(actual_rows)
    status = read(ROOT / "reports/report_status.json")
    need(not status["read_or_render_errors"] and status["evaluation_file_count"] == 48, "report_no_errors_48")
    need(status["is_final_acceptance"] is False, "report_not_final_acceptance")
    need(status["report_code_sha256"] == sha(ROOT / "code/report.py"), "report_code_sha")
    for item in status["inputs"] + status["exports"]:
        path = ROOT / item["path"]
        need(sha(path) == item["sha256"] and path.stat().st_size == item["bytes"], "report_input_export_hashes")
    return counts


def audit(pid):
    if process_active(pid):
        return {"status": "NOT_READY", "reason": "Pipeline PID is still active; no evaluation scores read"}
    need(True, "pipeline_pid_exited")
    expected_names = {f"{arm}_{group}_t{threshold:.1f}.json" for arm in ARMS for group in GROUPS for threshold in THRESHOLDS}
    found_names = {p.name for p in (ROOT / "results/evaluation").glob("*.json")}
    if found_names != expected_names:
        return {"status": "NOT_READY", "expected": 48, "found": len(found_names), "missing": sorted(expected_names-found_names), "unexpected": sorted(found_names-expected_names)}
    protocol = read(ROOT / "protocol.json")
    need(protocol["inference"]["score_threshold"] == .3 and protocol["selection"]["primary_candidate"] == "G1A1" and protocol["selection"]["reference"] == "G0A0", "preregistered_primary_selection")
    need(protocol["selection"]["minimum_absolute_f1_gain"] == .03 and protocol["selection"]["maximum_negative_fp_per_image_increase"] == .2, "preregistered_qualification_bounds")
    binding = read(ROOT / "results/binding.json")
    binding_sha = INPUTS[str(Path("results/binding.json"))]
    lock = read(ROOT / "results/screen_model_lock.json")
    need(lock["binding_sha256"] == binding_sha and set(lock["final_checkpoints"]) == set(ARMS), "screen_model_lock_binding_all_arms")
    final_shas = {}
    for arm in ARMS:
        directory = ROOT / f"results/training/screen/{arm}/seed_2026"
        final_shas[arm] = sha(directory / "final.pt")
        INPUTS[str((directory / "final.pt").relative_to(ROOT))] = final_shas[arm]
        run = read(directory / "run_status.json")
        need(final_shas[arm] == lock["final_checkpoints"][arm] == run["final_sha256"], "actual_final_sha_lock_status")
        need(run["status"] == "complete" and run["completed_steps"] == run["planned_steps"] == 1500 and run["primary_checkpoint"] == "final_step1500", "final_fixed_step1500")
        need(run["binding_sha256"] == binding_sha and run["strict_reload"] is True, "final_binding_strict_reload")
        need((directory / "final.pt").stat().st_mtime <= (ROOT / "results/screen_model_lock.json").stat().st_mtime + .001, "all_finals_exist_before_model_lock")
    records = {}
    for group in GROUPS[:2]:
        manifest = read(ROOT / f"results/synthetic_evaluation/{group}/manifest.json")
        need(manifest["split"] == group and manifest["target_family"] == "arch_spiral", "heldout_manifest_split_family")
        need(len(manifest["generator_metadata"]) == COUNTS[group], "heldout_generator_metadata_count")
        for index, meta in enumerate(manifest["generator_metadata"]):
            need(meta["split"] == group and meta["logical_index"] == index and meta["allowed_target_family"] == "arch_spiral", "heldout_generator_namespace")
            need(all(curve["family"] == "arch_spiral" for curve in meta["instances"] if curve["is_target"]), "all_target_curves_heldout_family")
        records[group] = manifest["records"]
    image_cache, evaluations, recomputed = {}, {}, {}
    # Commit the numerical decision using ONLY fixed-threshold synthetic
    # validation, BEFORE opening test or either historical diagnosis JSON.
    for arm in ("G0A0", "G1A1"):
        path = ROOT / f"results/evaluation/{arm}_validation_t0.3.json"
        data, aggregate = audit_evaluation(path, records["validation"], image_cache, final_shas, binding_sha)
        evaluations[path] = data
        recomputed[(arm, "validation", .3)] = aggregate
    reference, candidate = (recomputed[(arm,"validation",.3)] for arm in ("G0A0", "G1A1"))
    gain = candidate["f1"] - reference["f1"]
    increase = candidate["false_positives_per_negative_image"] - reference["false_positives_per_negative_image"]
    numerical_decision = {"candidate_arm": "G1A1", "reference_arm": "G0A0", "threshold": .3,
                          "decision_data": "held-out synthetic validation only", "reference": {"arm": "G0A0", **reference},
                          "candidate": {"arm": "G1A1", **candidate}, "absolute_f1_gain": gain,
                          "negative_fp_per_image_increase": increase, "minimum_absolute_f1_gain": .03,
                          "maximum_negative_fp_per_image_increase": .2, "numerical_thresholds_pass": gain >= .03 and increase <= .2,
                          "historical_scores_opened_before_decision": False, "confirmation_launched_by_auditor": False}
    selection_path = ROOT / "results/selection.json"
    selection = read(selection_path)
    close(selection["absolute_f1_gain"], gain, "selection_absolute_f1_gain")
    close(selection["negative_fp_per_image_increase"], increase, "selection_negative_fp_increase")
    need(selection["candidate"] == "G1A1" and selection["reference"] == "G0A0" and selection["decision_data"] == "held-out synthetic validation only", "selection_data_scope")
    need(selection["numerical_thresholds_pass"] is numerical_decision["numerical_thresholds_pass"], "selection_numerical_boolean")
    need(selection["status"] == "pending_independent_must_pass_checks" and selection["qualified"] is False and selection["confirmation_launched"] is False, "selection_pending_mechanism_design_preserved")
    diagnostics = read(ROOT / "data/diagnostic_manifest.json")["groups"]
    for group in GROUPS[2:]:
        records[group] = diagnostics[group] if isinstance(diagnostics[group], list) else diagnostics[group]["records"]
    for name in sorted(expected_names):
        path = ROOT / "results/evaluation" / name
        if path in evaluations:
            continue
        # Names are fixed by the preregistered Cartesian product, not scores.
        group = next(g for g in GROUPS if f"_{g}_t" in name)
        data, aggregate = audit_evaluation(path, records[group], image_cache, final_shas, binding_sha)
        evaluations[path] = data
        recomputed[(data["arm"],group,data["settings"]["score_threshold"])] = aggregate
    for arm in ARMS:
        for group in GROUPS:
            base = evaluations[ROOT / f"results/evaluation/{arm}_{group}_t0.1.json"]
            for threshold in (.3,.5):
                higher = evaluations[ROOT / f"results/evaluation/{arm}_{group}_t{threshold:.1f}.json"]
                for low, high in zip(base["per_image"], higher["per_image"]):
                    need(high["predictions"] == [p for p in low["predictions"] if p["score"] >= threshold], "three_threshold_exact_prediction_nesting")
                    need({k:v for k,v in high.items() if k not in ("predictions","metrics")} == {k:v for k,v in low.items() if k not in ("predictions","metrics")}, "three_threshold_identical_provenance_truth")
    csv_counts = audit_csv(evaluations)
    p1 = read(ROOT / "review/p1_acceptance.json")
    need(p1["status"] == "PASS", "independent_p1_pass_evidence")
    need(binding["p1_sha256"] == sha(ROOT / "review/p1_acceptance.json"), "binding_p1_sha")
    for relative, digest in p1["input_sha256"].items():
        if relative == "protocol.json" or relative.startswith(("code/", "data/")):
            need(sha(ROOT / relative) == digest, "p1_frozen_code_protocol_manifests")
    historical_created = [datetime.fromisoformat(data["created_utc"]).timestamp()
                          for data in evaluations.values() if data["group"] in GROUPS[2:]]
    need((ROOT / "results/screen_model_lock.json").stat().st_mtime <= min(historical_created) + .001, "model_lock_precedes_historical_inference_results")
    for relative in ("code/evaluate.py", "code/run_experiment.py", "code/model.py", "code/report.py", "review/report_contract.md"):
        INPUTS[relative] = sha(ROOT / relative)
    for relative, digest in list(INPUTS.items()):
        need(sha(ROOT / relative) == digest, "audited_input_unchanged")
    need(sha(selection_path) == INPUTS[str(selection_path.relative_to(ROOT))], "selection_original_unchanged")
    return {"status": "PASS", "scope": "Independent P2 evaluation/selection arithmetic and source audit; not final P2 or visual acceptance",
            "pipeline_pid_checked_exited": pid, "evaluation_json_count": len(evaluations), "unique_source_images": len(image_cache),
            "image_records": sum(len(v["per_image"]) for v in evaluations.values()), "csv_rows": csv_counts,
            "numerical_decision": numerical_decision, "final_checkpoints": final_shas,
            "p1_status": p1["status"], "selection_original_preserved": True,
            "matching_method": "Independent prediction-subset dynamic programming; maximum cardinality then maximum total continuous IoU > 0.5",
            "primary_synthetic_validation": [{"arm": arm, **recomputed[(arm,"validation",.3)]} for arm in ARMS],
            "diagnostic_scores_used_for_selection": False, "formal_unannotated_images": sum(v["aggregate"]["unannotated_image_count"] for v in evaluations.values()),
            "checks": CHECKS, "input_sha256": INPUTS}


def write_result(result, suffix):
    result.update(created_utc=datetime.now(timezone.utc).isoformat(), python=sys.executable,
                  script_sha256=sha(Path(__file__)), self_tests=self_test())
    target = ROOT / "review" / f"p2_evaluation_{suffix}.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "output": str(target), "sha256": sha(target), "evaluation_json_count": result.get("evaluation_json_count")}, ensure_ascii=False))
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--audit-after-pid-exit", type=int)
    args = parser.parse_args()
    if args.self_test:
        write_result({"status": "PREPARED", "scope": "CPU auditor self-tests only; no official evaluation scores read", "checks": CHECKS,
                      "command": f'"{sys.executable}" -B review/p2_evaluation_audit.py --self-test', "exitcode": 0}, "prepared")
        sys.exit(0)
    if not args.audit_after_pid_exit:
        parser.error("Require --self-test or root-confirmed --audit-after-pid-exit PID")
    try:
        result = audit(args.audit_after_pid_exit)
        exitcode = 0 if result["status"] == "PASS" else 2
    except Exception as exc:
        result = {"status": "FAIL", "error_type": type(exc).__name__, "error": str(exc), "checks": CHECKS, "input_sha256": INPUTS}
        exitcode = 1
    result["command"] = f'"{sys.executable}" -B review/p2_evaluation_audit.py --audit-after-pid-exit {args.audit_after_pid_exit}'
    result["exitcode"] = exitcode
    target = write_result(result, "audit")
    decision = result.get("numerical_decision", {})
    md = (f"# Independent P2 evaluation audit\n\nStatus: **{result['status']}**. Exit code: {exitcode}.\n\n"
          f"Scope: {result.get('scope', result.get('error', 'Evaluation files are incomplete.'))}\n\n"
          f"Evaluation JSON: {result.get('evaluation_json_count', result.get('found', 0))}/48; image records: {result.get('image_records')}; unique source images: {result.get('unique_source_images')}.\n\n"
          f"Fixed t=0.3 synthetic validation F1 gain: {decision.get('absolute_f1_gain')}; negative FP/image increase: {decision.get('negative_fp_per_image_increase')}; numerical qualification: {decision.get('numerical_thresholds_pass')}.\n\n"
          "Historical 39/45 and 40-image scores were not used for selection. Original selection.json preserved; pending mechanism status is intentional. This audit does not replace final P2 and visual acceptance.\n\n"
          f"Command: `{result['command']}`\n\nJSON SHA256: `{sha(target)}`\n")
    (ROOT / "review/p2_evaluation_audit.md").write_text(md, encoding="utf-8")
    sys.exit(exitcode)
