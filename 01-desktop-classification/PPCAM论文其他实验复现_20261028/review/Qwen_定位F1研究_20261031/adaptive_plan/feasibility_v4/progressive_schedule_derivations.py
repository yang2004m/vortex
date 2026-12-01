"""Analytical schedule and overfitting examples. No real images or models."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent
schedule = [5, 10, 20, 40, 70, 100]
presentations = [20, 20, 40, 80, 140, 700]
per_stage_passes = [n / m for n, m in zip(presentations, schedule)]
cohorts = []
previous = 0
for i, size in enumerate(schedule):
    cohort_size = size - previous
    cohorts.append({"first_available_stage_size": size, "new_unique_parents": cohort_size, "per_parent_cumulative_presentations": sum(per_stage_passes[i:])})
    previous = size
assert sum(presentations) == 1000
assert sum(row["new_unique_parents"] * row["per_parent_cumulative_presentations"] for row in cohorts) == 1000
assert cohorts[0]["per_parent_cumulative_presentations"] == 19
assert cohorts[-1]["per_parent_cumulative_presentations"] == 7

def risk(theta, labels):
    return sum(0.5 * (theta - y)**2 for y in labels) / len(labels)

small, full = [1.] * 5, [1.] * 50 + [-1.] * 50
counterexample = {"small_training_loss_at_theta1": risk(1., small), "full_risk_at_theta1": risk(1., full), "full_risk_at_theta0": risk(0., full), "scope": "convex toy construction; does not assert this class mix or behavior in aurora data"}
assert counterexample["small_training_loss_at_theta1"] == 0
assert counterexample["full_risk_at_theta1"] > counterexample["full_risk_at_theta0"]
result = {"status": "PASS_ANALYTICAL_ONLY", "training_pool_example": 100, "validation_test_must_be_separate": True, "schedule": schedule, "all_stages_10_passes_presentations": 10 * sum(schedule), "full_pool_10_passes_presentations": 1000, "naive_progressive_over_baseline_ratio": 10 * sum(schedule) / 1000, "equal_total_presentation_example": [{"training_pool_size": n, "presentations": k, "passes": p} for n, k, p in zip(schedule, presentations, per_stage_passes)], "cohort_exposure": cohorts, "training_mastery_counterexample": counterexample, "fixed_theta_sampling_variance_multiplier": {str(m): (1 - m / 100) / m for m in [5, 10, 50, 100]}, "variance_limitations": "pointwise finite-population example for simple random sampling without replacement; not a guarantee for adaptively trained parameters", "new_model_forwards": 0, "new_optimization": 0, "real_dataset_versions": 0}
(OUT / "progressive_schedule_analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
