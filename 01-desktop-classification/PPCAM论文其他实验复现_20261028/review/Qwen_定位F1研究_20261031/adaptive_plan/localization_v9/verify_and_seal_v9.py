"""Research-only arithmetic and SHA verification. Does not import ML or read checkpoints."""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = "F1提升优先方案_v9.md"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(name, data):
    with (HERE/name).open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def score(t, p, g):
    return Fraction(2*t, p+g)


def main():
    for relative in ["agents/geometry/geometry_v9_marginal_review.md",
                     "agents/engineering/inference_priority.md",
                     "agents/supervision/监督优先级_定位F1优先_v9.md"]:
        assert (HERE/relative).exists(), relative
    geometry = read(HERE/"agents/geometry/observed_geometry_and_math.json")
    engineering = read(HERE/"agents/engineering/intervention_contract.json")
    sources = {r["Path"]: r["Hash"].lower() for r in geometry["source_bindings"]}
    sources.update(engineering["source_sha256"])
    v8 = HERE.parent/"feasibility_v8"
    receipt = read(v8/"completion_receipt.json")
    for name, record in receipt["files"].items():
        sources[str(v8/name)] = record["sha256"]
    for name, expected in sources.items():
        assert sha(Path(name)) == expected.lower(), name
    audit = read(HERE.parent/"localization_v6/existing_output_audit.json")
    assert audit["stages"]["1200"]["strict_parser_prediction_count_histogram"] == {"1": 44, "2": 2}
    assert audit["stages"]["1200"]["cap_hit"] == 0
    assert audit["capacity_diagnostics_not_recall_or_F1"]["empty_only_local_scan_trigger_would_activate_images"] == 0
    assert engineering["old_prompt_already_requests_every_instance_and_empty_list"]
    assert not engineering["repeating_old_instruction_is_new_intervention"]

    # Exact rational checks of the marginal formulas across valid synthetic counts.
    addition_checks = deletion_checks = 0
    for g in range(1, 13):
        for p in range(13):
            for t in range(min(p, g)+1):
                before = score(t, p, g)
                d = p+g
                for k in range(1, 6):
                    for gain in range(min(k, g-t)+1):
                        after = score(t+gain, p+k, g)
                        assert (after > before) == (Fraction(gain, k) > Fraction(t, d))
                        assert after-before == Fraction(2*(gain*d-t*k), d*(d+k))
                        addition_checks += 1
                    if k <= p:
                        for lost in range(max(0, t-(p-k)), min(k, t)+1):
                            after = score(t-lost, p-k, g)
                            assert (after > before) == (Fraction(lost, k) < Fraction(t, d))
                            assert after-before == Fraction(2*(t*k-lost*d), d*(d-k))
                            deletion_checks += 1
    baseline = float(score(50, 100, 100))
    math_examples = {
        "baseline": baseline,
        "add_20_gain_4": float(score(54, 120, 100)),
        "add_20_gain_6": float(score(56, 120, 100)),
        "delete_20_lose_3": float(score(47, 80, 100)),
        "delete_20_lose_6": float(score(44, 80, 100)),
        "refine_net_gain_5_fixed_P": float(score(55, 100, 100)),
        "40_square_shift_7_both_axes_IoU": 33**2/(2*40**2-33**2),
        "40_square_shift_8_both_axes_IoU": 32**2/(2*40**2-32**2),
        "same_center_expanded_side_1_5_IoU": 1/1.5**2,
        "planned_spatial_position_exposure_global_plus_four448": 5*196,
        "planned_spatial_position_exposure_then_one224_448_refine": 5*196+49+196,
    }
    assert math_examples["add_20_gain_4"] < baseline < math_examples["add_20_gain_6"]
    assert math_examples["delete_20_lose_6"] < baseline < math_examples["delete_20_lose_3"]
    assert math_examples["refine_net_gain_5_fixed_P"] == .55
    assert math_examples["40_square_shift_7_both_axes_IoU"] > .5 > math_examples["40_square_shift_8_both_axes_IoU"]
    assert math_examples["same_center_expanded_side_1_5_IoU"] < .5
    write_new("mathematical_checks.json", {"scope": "hypothetical complete-reference counts and synthetic geometry, not real model metrics",
        "addition_formula_checks": addition_checks, "deletion_formula_checks": deletion_checks,
        "examples": math_examples, "all_exact_formula_checks": "PASS",
        "source_reference_matching_or_semantic_correctness_computed": False})
    write_new("source_ledger.json", {"targeted_primary_sources": [
        {"url": "https://arxiv.org/abs/2202.06934", "title": "Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection",
         "reading_depth": "original abstract and metadata; no full experimental reproduction",
         "used_for": "sliced inference is an existing mechanism; published detector AP is not a Qwen aurora F1 promise"},
        {"url": "https://research.google/blog/pix2seq-a-new-language-interface-for-object-detection/",
         "title": "Pix2Seq: A New Language Interface for Object Detection",
         "reading_depth": "author technical article sections on sequence construction, random ordering, EOS and autoregressive objective",
         "used_for": "sequence-based detection is viable in principle; ordering is a conditional ablation, not established project cause"},
        {"url": "https://github.com/facebookresearch/detr/blob/main/models/detr.py",
         "title": "DETR official SetCriterion",
         "reading_depth": "official loss_labels, loss_cardinality, loss_boxes and forward code excerpts",
         "used_for": "continuous box loss versus non-gradient cardinality logging; no deployment or 6GiB feasibility claim"}
        ], "exhaustive_novelty_search": False, "agent_reading_depth_not_inflated": True})
    activity = {"model_forwards": 0, "processor_calls": 0, "optimizer_updates": 0,
                "GPU_preflights": 0, "checkpoint_loads": 0, "real_annotation_changes": 0,
                "real_images_cropped": 0, "datasets_created": 0, "automations_resumed": 0}
    write_new("verification.json", {"status": "PASS_FOR_RESEARCH_ARITHMETIC_AND_INTEGRITY_ONLY",
        "child_reviewers": 3, "observed_vs_hypothetical_separated": True,
        "v8_bound_files_verified": len(receipt["files"]), "source_bindings_verified": len(sources),
        "source_mismatches": 0, "new_real_localization_F1_computed": False,
        "true_error_category_ranking_known": False, "benefit_ranking": "validation priority hypothesis only",
        "actual_activity": activity})
    report = (HERE/REPORT).read_text(encoding="utf-8")
    for phrase in ["验证优先级", "完整", "困难负", "继续暂停", "已经要求", "F/2"]:
        assert phrase in report, phrase
    for path in HERE.rglob("*.json"):
        read(path)
    files = {path.relative_to(HERE).as_posix(): {"sha256": sha(path), "bytes": path.stat().st_size}
             for path in sorted(HERE.rglob("*")) if path.is_file() and path != HERE/"completion_receipt.json"}
    write_new("completion_receipt.json", {"status": "V9_LOCALIZATION_F1_PRIORITY_RESEARCH_DELIVERED_NOT_EXECUTED",
        "date": "2026-11-01", "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "primary_report": REPORT, "child_reviewers": 3, "actual_activity": activity,
        "files": files})
    print(json.dumps({"status": "SEALED", "bound_files": len(files),
                      "addition_formula_checks": addition_checks, "deletion_formula_checks": deletion_checks,
                      "source_bindings_verified": len(sources), "model_activity": 0}))


if __name__ == "__main__":
    main()
