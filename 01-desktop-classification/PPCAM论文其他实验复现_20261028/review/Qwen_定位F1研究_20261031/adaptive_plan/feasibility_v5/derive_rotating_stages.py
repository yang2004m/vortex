"""Supplement after the user's clarification: re-sample train/check sets each round.

Scalar probability calculations only. No training, real dataset or model imports.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    n, m = 100, 5
    rounds = [1, 20, 40, 100]
    records = [{"rounds": r, "per_image_unseen_probability": (1-m/n)**r,
                "expected_training_images_never_selected": n*(1-m/n)**r}
               for r in rounds]
    alpha = .05
    union_bound_rounds = math.ceil(math.log(alpha/n)/math.log(1-m/n))
    assert n*(1-m/n)**union_bound_rounds <= alpha
    prior_seen, stage_train, stage_check = 80, 10, 10
    seen_in_stage_train = 8
    expected_seen_checks = stage_check*(prior_seen-seen_in_stage_train)/(n-stage_train)
    old_weight = .1
    new_optimum = old_weight*1 + (1-old_weight)*(-1)
    old_loss = .5*(new_optimum-1)**2
    # Two explicitly synthetic sampling ledgers; no real identities or annotations.
    covered = set()
    stage_coverage = []
    for r in range(1, 34):
        unseen = [i for i in range(n) if i not in covered]
        k = m if not covered else min(3, len(unseen))
        # Deterministic representative choices suffice for a coverage quota identity.
        chosen_new = unseen[:k]
        chosen_old = sorted(covered)[:m-len(chosen_new)]
        if len(chosen_new)+len(chosen_old) < m:
            remaining = [i for i in range(n) if i not in chosen_new+chosen_old]
            chosen_old += remaining[:m-len(chosen_new)-len(chosen_old)]
        selected = chosen_new + chosen_old
        assert len(selected) == len(set(selected)) == m
        covered.update(selected)
        stage_coverage.append({"round": r, "new_training_images": len(chosen_new),
                               "training_images_covered": len(covered)})
    assert len(covered) == n
    result = {
        "scope": "synthetic mathematical checks of the user-clarified rotating-stage design",
        "user_design": "random train subset and disjoint in-round internal check subset; carry weights; repeat random selection",
        "cases": {
            "uniform_random_replay_does_not_guarantee_coverage": {
                "assumptions": "100 images, 5 uniformly sampled without replacement per training round; rounds independent",
                "records": records,
                "union_bound_rounds_for_probability_any_unseen_at_most_0_05": union_bound_rounds,
                "union_bound_is_sufficient_not_necessary": True,
            },
            "in_round_disjoint_is_not_history_disjoint": {
                "prior_training_images": prior_seen,
                "current_training_size": stage_train,
                "previously_seen_in_current_training": seen_in_stage_train,
                "current_check_size": stage_check,
                "expected_previously_trained_current_check_images": expected_seen_checks,
                "valid_cross_validation_generalization_estimate": False,
            },
            "replay_does_not_mathematically_prevent_forgetting": {
                "synthetic_old_target": 1, "synthetic_new_target": -1,
                "old_task_sampling_weight": old_weight,
                "shared_scalar_optimum": new_optimum,
                "old_task_loss_at_new_optimum": old_loss,
                "scope": "incompatible targets sharing one scalar; illustrates lack of universal guarantee, not measured Qwen forgetting",
            },
            "small_detection_set_gate_granularity": {
                "fixed_GT_and_prediction_count": 5,
                "F1_when_matched_3": 2*3/(5+5),
                "F1_when_matched_4": 2*4/(5+5),
                "one_match_changes_F1": .2,
                "not_a_model_of_real_local_validation_distribution": True,
            },
            "explicit_coverage_quota": {
                "first_round_new": 5, "later_new_quota_up_to": 3,
                "later_replay_quota_at_least_until_unseen_exhausted": 2,
                "covered_by_round": next(row["round"] for row in stage_coverage if row["training_images_covered"] == n),
                "is_optimal_quota": False,
                "ledger": stage_coverage,
            },
        },
        "new_model_forwards": 0, "new_real_optimizer_updates": 0,
        "actual_annotation_edits": 0, "real_dataset_versions_generated": 0,
    }
    with (HERE/"rotating_stage_checks.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"cases": len(result["cases"]), "coverage": records,
                      "coverage_quota_full_by_round": result["cases"]["explicit_coverage_quota"]["covered_by_round"],
                      "union_bound_rounds": union_bound_rounds,
                      "expected_past_train_in_check10": expected_seen_checks}, ensure_ascii=False))


if __name__ == "__main__":
    main()
