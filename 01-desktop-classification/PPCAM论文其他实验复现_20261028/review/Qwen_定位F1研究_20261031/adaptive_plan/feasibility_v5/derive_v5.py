"""Research-only scalar constructions. No ML imports, real images or labels.

All numerical cases below are synthetic counterexamples, not experimental results.
Outputs are exclusive-created under this script's directory. Prior packets are read-only.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(name: str, value: object) -> None:
    with (HERE / name).open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def check_prior_packet(directory: Path) -> dict:
    receipt_path = directory / "completion_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    rows = []
    for name, record in receipt["files"].items():
        expected = record["sha256"] if isinstance(record, dict) else record
        path = directory / name
        actual = sha(path) if path.is_file() else None
        rows.append({"file": name, "expected": expected, "actual": actual,
                     "unchanged": actual == expected})
    assert rows and all(row["unchanged"] for row in rows), directory
    return {"directory": str(directory), "receipt_sha256": sha(receipt_path),
            "verified_files": len(rows), "mismatches": 0, "files": rows}


def main() -> None:
    cases = {}

    # 1: Initial random subset coverage, sampled without replacement.
    n, m, rare = 100, 5, 10
    cases["rare_type_omission"] = {
        "assumptions": "synthetic 100 training images, 10 rare, uniform 5 without replacement",
        "probability_no_rare": math.comb(n - rare, m) / math.comb(n, m),
        "probability_one_class_only_if_50_50": 2 * math.comb(50, m) / math.comb(n, m),
        "is_local_dataset_estimate": False,
    }

    # 2: Identical presentations, different order, scalar quadratic loss.
    eta = 0.2
    theta_pm = (1 - eta) * eta - eta
    theta_mp = (1 - eta) * (-eta) + eta
    assert math.isclose(theta_pm, -eta**2)
    assert math.isclose(theta_mp, eta**2)
    cases["order_changes_state_even_with_equal_counts"] = {
        "loss": "0.5 * (theta-y)^2", "initial_theta": 0, "learning_rate": eta,
        "plus_then_minus": theta_pm, "minus_then_plus": theta_mp,
        "difference": theta_mp - theta_pm,
        "is_real_optimizer_execution": False,
    }

    # 3: Balance every image's total exposure, not only aggregate compute.
    early_sizes = [5, 10, 20, 40, 70]
    early = Counter(i for size in early_sizes for i in range(size))
    target = 10
    debts = {i: target - early[i] for i in range(100)}
    assert min(debts.values()) >= 0
    total = Counter(early)
    total.update({i: debts[i] for i in range(100)})
    assert set(total.values()) == {10} and sum(total.values()) == 1000
    cohorts = []
    previous = 0
    for boundary in [5, 10, 20, 40, 70, 100]:
        cohorts.append({"ids_1_based": [previous + 1, boundary],
                        "count": boundary - previous,
                        "early_per_image": early[previous],
                        "final_per_image": debts[previous],
                        "total_per_image": total[previous]})
        previous = boundary
    cases["exposure_balanced_progression"] = {
        "toy_ids_only_no_real_manifest_generated": True,
        "early_stage_presentations": sum(early.values()),
        "final_stage_presentations": sum(debts.values()),
        "total": sum(total.values()), "per_image": 10,
        "cohorts": cohorts,
        "v4_equal_aggregate_schedule_initial_five_early_exposure": 12,
        "v4_schedule_cannot_reach_ten_each_by_nonnegative_final_sampling": True,
        "effectiveness_or_optimality_claim": False,
    }

    # 4: Positive labels observed with probability s, no spurious positives.
    p_true, selected = 1.0, 0.3
    observed = p_true * selected
    def expected_bce(q: float) -> float:
        return -observed * math.log(q) - (1 - observed) * math.log(1 - q)
    assert expected_bce(observed) < expected_bce(0.8)
    cases["missing_positive_as_negative"] = {
        "model": "Z=Y*S, P(S=1|Y=1,x)=s(x); expected BCE optimum q=p*s",
        "true_positive_probability": p_true, "annotation_probability": selected,
        "naive_bce_optimum": observed,
        "loss_at_observed_optimum": expected_bce(observed),
        "loss_at_q_0_8": expected_bce(0.8),
        "at_q_0_8_logit_gradient_if_y0": 0.8,
        "at_q_0_8_logit_gradient_if_y1": -0.2,
        "mask_unknown_gradient": 0,
        "masking_unknown_supplies_recall_supervision": False,
        "annotation_probabilities_known_locally": False,
    }

    # 5: Exact-list SFT vs likelihood of a partial observation.
    p_only_a, p_a_b = 0.4, 0.6
    cases["partial_set_is_not_exact_list"] = {
        "synthetic_complete_hypotheses": {"A_only": p_only_a, "A_and_B": p_a_b},
        "observation": "A was found; whether B exists was not checked",
        "exact_A_then_EOS_loss": -math.log(p_only_a),
        "partial_event_A_in_set_loss": -math.log(p_only_a + p_a_b),
        "marginalized_partial_sequence_loss_implemented": False,
        "dropping_EOS_alone_proves_unbiased_global_detection": False,
    }

    # 6: Independent hypothetical re-evaluations; not a model of repeated fixed dev.
    success, trials, pass_at, looks = 0.6, 20, 16, 20
    p_pass = sum(math.comb(trials, k) * success**k * (1-success)**(trials-k)
                 for k in range(pass_at, trials + 1))
    cases["repeated_lucky_gate"] = {
        "assumptions": "20 independent Bernoulli checks per look, true rate .6, fresh independent looks",
        "one_look_at_least_16_of_20": p_pass,
        "at_least_one_pass_in_20_independent_looks": 1 - (1-p_pass)**looks,
        "not_F1_interval_or_local_false_positive_probability": True,
        "same_fixed_predictions_rechecked_do_not_create_independent_looks": True,
    }

    # 7: Hard-support curricula are not importance-correctable for omitted images.
    rho, n_mix = 0.5, 100
    guidance = [1/5 if i < 5 else 0.0 for i in range(n_mix)]
    q = [(1-rho)*g + rho/n_mix for g in guidance]
    values = list(range(n_mix))
    estimated_expectation = sum(qi * val/(n_mix*qi) for qi, val in zip(q, values))
    uniform_mean = sum(values) / n_mix
    assert math.isclose(estimated_expectation, uniform_mean)
    cases["sampling_support"] = {
        "mixture": "q_i=(1-rho)*g_i+rho/N", "rho": rho,
        "minimum_probability": min(q), "maximum_importance_weight": max(1/(n_mix*qi) for qi in q),
        "corrected_fixed_value_expectation": estimated_expectation,
        "uniform_mean": uniform_mean,
        "scope": "known training losses at a fixed state with detached sampler probabilities",
        "does_not_correct_unknown_annotation_selection_or_certify_generalization": True,
        "hard_exclusion_q0_can_be_fixed_with_finite_importance_weight": False,
    }

    # 8: Token-normalization changes relative task weighting.
    cases["token_budget_imbalance"] = {
        "synthetic_box_tokens": 16, "synthetic_reason_tokens": 96,
        "box_share_if_pooled_token_mean": 16/112,
        "reason_share_if_pooled_token_mean": 96/112,
        "token_count_ratio": 6,
        "is_claim_about_measured_gradient_norms": False,
        "task_mean_normalization_still_needs_explicit_task_sampling_and_weights": True,
    }

    # 9: CE on a coordinate category is not a distance-aware loss.
    cases["coordinate_NLL_vs_geometry"] = {
        "abstract_single_categorical_coordinate_not_real_BPE": True,
        "target": 100, "target_probability": 0.3,
        "near_wrong_mode": 101, "far_wrong_mode": 900,
        "both_NLL": -math.log(0.3), "decoded_near_error": 1, "decoded_far_error": 800,
        "claim_that_token_CE_cannot_learn_localization": False,
        "argmax_decoded_box_GIoU_backpropagates_automatically": False,
    }

    # 10: A small geometric displacement is not uniformly small under IoU.
    def square_iou(width: float, dx: float, dy: float) -> float:
        intersection = max(0, width-dx) * max(0, width-dy)
        return intersection / (2*width*width - intersection)
    small, large = square_iou(12, 3, 3), square_iou(100, 3, 3)
    assert small < 0.5 < large
    cases["scale_sensitivity"] = {
        "synthetic_translation_pixels_each_axis": 3,
        "width_12_IoU": small, "width_100_IoU": large,
        "one_axis_max_shift_for_tau": "w*(1-tau)/(1+tau)",
        "two_axes_equal_max_shift_for_tau": "w*(1-sqrt(2*tau/(1+tau)))",
        "fixed_threshold_should_be_changed_after_results": False,
    }

    # 11: Positive-only semantic agreement admits a constant solution.
    cases["cross_modal_constant_solution"] = {
        "positive_cosine_loss_when_all_embeddings_same_unit_vector": 0,
        "InfoNCE_loss_with_8_equal_pair_logits": math.log(8),
        "InfoNCE_globally_optimized_by_constant_embeddings": False,
        "semantically_equivalent_descriptions_are_always_valid_negatives": False,
        "new_model_embeddings_computed": 0,
    }

    # 12: End-to-end fact coverage, conditional identity without independence.
    gt, matched, explained_correctly = 100, 60, 54
    assert math.isclose((matched/gt)*(explained_correctly/matched), explained_correctly/gt)
    cases["conditional_explanation_vs_end_to_end"] = {
        "synthetic_G": gt, "synthetic_T": matched, "synthetic_E": explained_correctly,
        "correct_fact_rate_among_matched": explained_correctly/matched,
        "end_to_end_true_instance_explanation_coverage": explained_correctly/gt,
        "identity": "E/G=(T/G)*(E/T)",
        "independence_assumption_needed": False,
        "requires_exhaustive_GT_and_prespecified_matching_and_fact_adjudication": True,
    }

    # 13: Human accepted coordinate intervals; not confidence intervals.
    lo, hi, exact, predicted = 8, 14, 10, 13
    def interval_squared_distance(x: float) -> float:
        return max(lo-x, 0, x-hi)**2
    assert interval_squared_distance(predicted) == 0 and interval_squared_distance(80) > 0
    cases["annotation_tolerance_set"] = {
        "human_accepted_interval_example": [lo, hi], "single_target": exact,
        "prediction": predicted, "single_target_squared_loss": (predicted-exact)**2,
        "accepted_set_squared_distance": interval_squared_distance(predicted),
        "unacceptable_prediction_80_squared_distance": interval_squared_distance(80),
        "interval_is_statistical_confidence_interval": False,
        "loss_or_label_implemented_in_Qwen": False,
        "setting_intervals_broadly_without_human_acceptance_is_valid": False,
    }

    discoveries = []
    for name in ["discovery_curriculum.txt", "discovery_sparse_detection.txt"]:
        raw = json.loads((HERE / name).read_text(encoding="utf-8-sig"))
        counts = {key: len(raw.get(key, [])) for key in
                  ["cross_validated", "openalex_only", "anysearch_only"]}
        discoveries.append({"file": name, "sha256": sha(HERE/name),
                            "query": raw["query"], "stats": raw.get("stats"),
                            "errors": raw.get("errors"), "counts": counts})

    prior = [check_prior_packet(HERE.parent / "feasibility_v4"),
             check_prior_packet(HERE.parent)]
    write_new("analytical_checks.json", {
        "status": "SYNTHETIC_COUNTEREXAMPLES_AND_EXACT_IDENTITIES_ONLY",
        "case_count": len(cases), "cases": cases,
        "new_model_forwards": 0, "new_real_optimizer_updates": 0,
        "actual_annotation_edits": 0, "real_dataset_versions_generated": 0,
    })
    write_new("discovery_stats.json", {
        "skill": "双引擎论文搜索", "both_engines_requested_each_time": True,
        "results": discoveries, "discovery_is_not_primary_source_verification": True,
    })
    write_new("prior_packet_integrity.json", {"packets": prior, "all_unchanged": True})
    print(json.dumps({"synthetic_cases": len(cases),
                      "rare_type_omission": cases["rare_type_omission"],
                      "repeated_gate": cases["repeated_lucky_gate"],
                      "scale_sensitivity": cases["scale_sensitivity"],
                      "discovery": discoveries,
                      "prior_packet_files_verified": [p["verified_files"] for p in prior]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
