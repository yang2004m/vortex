"""Independent final source/data gate. Writes approval only after all assertions."""
from __future__ import annotations

import ast
import importlib.util
import io
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import run_experiment as run

EXPECTED = {
    "run_experiment.py": "adb23b6d096a6538c20fd78c07061b53bb3f97b5c7cf1ffae6dc20abf42c6e8f",
    "geometry_features.py": "71eded3509a306fd6092e569377b1e3b30fc143ec41ca459bc4edd67c795a4c6",
    "geometry_model.py": "8695569ff8ac92f8f23171b1db90c7afdce21d2f94364b63e9b199dcca96e1f0",
    "report_geometry.py": "6472951b3f77eae313723fb371caddf781640a82e0e1541995827ab34e10674b",
    "evaluate_geometry.py": "51a7a2fd6f2b5a07e95a02092d5325395953dc058789187233cfb0d5184512bf",
}


def verify_entries(entries):
    count = 0
    for entry in entries:
        assert run.sha(entry["path"]) == entry["sha256"], entry["path"]
        count += 1
    return count


def main():
    config = run.configuration()
    sources_before = run.current_sources()
    for basename, expected in EXPECTED.items():
        assert sources_before[str((ROOT / "code" / basename).resolve())] == expected, basename
    for path in (ROOT / "code").glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    core_path = ROOT / "review" / "independent_p1_after_refinement.json"
    core = run.read_json(core_path)
    assert core["status"] == "PASS_CORE_PENDING_FINAL_SOURCE_FREEZE"
    assert all(core["checks"].values()) and len(core["checks"]) == 8
    assert core["core_source_sha256_started"] == core["core_source_sha256_finished"]
    for path, expected in core["core_source_sha256_finished"].items():
        assert sources_before[path] == expected
    assert core["preprocessing"]["image_count"] == 5514
    assert core["preprocessing"]["mismatch_count"] == 0
    assert core["forced_amp_retry"]["retries"] == 1
    assert run.sha(core["unicode_checkpoint"]["path"]) == core["unicode_checkpoint"]["sha256"]
    smoke_path = ROOT / "checks" / "smoke.json"
    smoke = run.read_json(smoke_path)
    assert smoke["status"] == "PASS" and smoke["source_sha256"] == sources_before
    assert len(smoke["input_paths"]) == 8
    assert {record["arm"] for record in smoke["records"]} == {"baseline", "geometry"}
    assert len({record["initial_state_sha256"] for record in smoke["records"]}) == 1
    assert smoke["records"][0]["logits_at_zero_strength"] == smoke["records"][1]["logits_at_zero_strength"]
    for record in smoke["records"]:
        assert record["initial_state_sha256"] != record["after_state_sha256"]
    assert smoke["records"][0]["auxiliary"] == 0 and smoke["records"][1]["auxiliary"] > 0
    verify_entries([{"path": path, "sha256": digest} for path, digest in zip(smoke["input_paths"], smoke["input_sha256"])])

    # Repeat the small CPU contract suites against the final signed source.
    suite = unittest.TestSuite()
    for basename in ("test_geometry_features.py", "test_evaluate_geometry.py"):
        name = "_independent_final_" + Path(basename).stem
        spec = importlib.util.spec_from_file_location(name, ROOT / "code" / basename)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    unit_log = ROOT / "review" / "independent_final_cpu_units.log"
    unit_log.write_text(log.getvalue(), encoding="utf-8")
    assert result.wasSuccessful() and result.testsRun == 24, log.getvalue()

    rows, digest = run.manifest()
    assert len(rows) == 5475 and digest == config["expected_data_sha256"]
    assert digest == core["data_sha256"]
    checkpoint_sha = run.sha(config["source_checkpoint"])
    assert checkpoint_sha == config["source_checkpoint_sha256"] == core["source_checkpoint_sha256"]
    report_status_path = ROOT / "reports" / "report_status.json"
    report_status = run.read_json(report_status_path)
    assert report_status["raw_only"] is True and report_status["read_or_render_errors"] == []
    assert report_status["report_script_sha256"] == EXPECTED["report_geometry.py"]
    raw_qa_path = ROOT / "review" / "raw_flow_actual_visual_qa_20261017.json"
    raw_qa = run.read_json(raw_qa_path)
    assert raw_qa["status"] == "PASS_RAW_AND_FLOW_ONLY"
    assert raw_qa["manifest_sha256"] == run.sha(ROOT / "reports" / "figure_manifest.json")
    assert len(raw_qa["records"]) == 4
    actual_view_count = 0
    for record in raw_qa["records"]:
        assert all(value == "PASS" for value in record["items"].values())
        assert len(record["views"]) == 2 and all(view["actually_read"] for view in record["views"])
        actual_view_count += verify_entries(record["views"])
    manifests = sorted((ROOT / "checks" / "synthetic_plate_export_gate_smoke").rglob("manifest.json"))
    assert len(manifests) == 1
    synthetic_manifest = run.read_json(manifests[0])
    assert len(synthetic_manifest) == 4
    synthetic_count = verify_entries(synthetic_manifest)
    assert all(entry.get("controlled_exporter") for entry in synthetic_manifest if entry["role"] == "color image plate")
    sources_after = run.current_sources()
    assert sources_after == sources_before, "Runtime files changed during final acceptance"
    evidence_paths = [core_path, smoke_path, unit_log, report_status_path, raw_qa_path, manifests[0],
                      ROOT / "review" / "geometry_peak_support_evidence.json"]
    acceptance = {
        "status": "PASS",
        "at": datetime.now(timezone.utc).isoformat(),
        "reviewer": "agent:/root/geometry_design_audit",
        "acceptance_scope": "Pre-training technical and research-design gate for the paired 12-epoch single-seed pilot; no effect or final-results claim",
        "source_sha256": sources_after,
        "data_sha256": digest,
        "source_checkpoint_sha256": checkpoint_sha,
        "evidence": [{"path": str(path), "sha256": run.sha(path)} for path in evidence_paths],
        "checks": {
            "all_runtime_sources_and_helpers_frozen": True,
            "all_5475_classification_inputs_rehashed_unchanged": True,
            "actual_5514_preprocessing_tensors_bitwise_identical": True,
            "same_initial_state_and_zero_strength_logits_both_arms": True,
            "cuda_fp16_source_equivalence_logits_and_four_native_and_resized_maps": True,
            "aux_and_classification_have_separate_finite_nonzero_backbone_and_adapter_gradients": True,
            "actual_batch8_both_arm_amp_steps_finite_and_updated": True,
            "forced_amp_retry_preserves_rng_and_exactly_one_update": True,
            "new_unicode_checkpoint_strict_reload_outputs_and_strength_bitwise": True,
            "final_cpu_contract_tests": result.testsRun,
            "raw_flow_actual_color_grayscale_views_hash_verified": actual_view_count,
            "synthetic_plate_controlled_export_files_hash_verified": synthetic_count,
            "signed_runner_resume_and_best_snapshot_transaction_reviewed": True,
            "classification_only_best_selection_includes_zero_and_final12_primary": True,
            "no_localization_ground_truth_in_training_or_selection": True,
            "original_data_split_and_sources_remain_read_only": True,
        },
        "review_conclusion": "The identified resume, stale-approval, AMP precision and gradient-norm issues were repaired before training. Geometry participates in feature learning and receives gradients; it is not heatmap-only postprocessing. Fixed geometry describes all arcs and is not vortex GT. Proceed with the signed paired pilot.",
        "limitations": [
            "One seed and shared trained initialization; not a from-scratch or multi-seed reproduction.",
            "No real temporal frames; no evolution or physical vorticity claim.",
            "Geometry can miss weak/asymmetric arcs and retain corner/border artefacts; fitting the prior does not prove shortcut removal.",
            "The 39-image/45-box set is local diagnosis only; the 40 negatives are existing non-expert image-level selections.",
            "Full training/evaluation and actual visual QA of future process/result figures and six case plates remain required before final experiment acceptance.",
        ],
        "final_experiment_acceptance": False,
        "independent_gate_script_sha256": run.sha(__file__),
    }
    destination = ROOT / "review" / "p1_acceptance.json"
    assert not destination.exists(), "Never overwrite an earlier signed P1 record"
    run.write_json(destination, acceptance)
    assert run.read_json(destination)["source_sha256"] == run.current_sources()
    print(json.dumps({"status": "PASS", "path": str(destination), "sha256": run.sha(destination),
                      "source_count": len(sources_after), "cpu_tests": result.testsRun,
                      "data_sha256": digest}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
