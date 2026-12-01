"""CPU analytical fixtures, not model experiments or actual dataset generation."""
import ast
import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def f1(tp, predictions, targets):
    return 2 * tp / (predictions + targets)


def turn(points):
    a, b, c = points
    v = (b[0] - a[0], b[1] - a[1])
    w = (c[0] - b[0], c[1] - b[1])
    return math.atan2(v[0] * w[1] - v[1] * w[0], v[0] * w[0] + v[1] * w[1])


def angle_error_bound(points, epsilon):
    lengths = [math.dist(points[0], points[1]), math.dist(points[1], points[2])]
    if min(lengths) <= 2 * epsilon:
        return None
    return sum(math.asin(2 * epsilon / length) for length in lengths)


def stable_status(points, epsilon):
    angle = turn(points)
    bound = angle_error_bound(points, epsilon)
    # Fixed principal branch; exclude intervals reaching zero or the +/-pi cut.
    stable = bound is not None and abs(angle) > bound and abs(angle) + bound < math.pi
    return {"angle_rad": angle, "angle_degrees": math.degrees(angle), "position_error_radius_pixels": epsilon, "conservative_angle_error_rad": bound, "stable_on_fixed_branch": stable}


right = [(0., 0.), (20., 0.), (20., 20.)]
weak = [(0., 0.), (20., 0.), (20. + 20 * math.cos(math.radians(10)), 20 * math.sin(math.radians(10)))]
short = [(0., 0.), (3., 0.), (3., 3.)]
branch = [(0., 0.), (20., 0.), (0.01, 0.01)]
geometry = {"right_angle": stable_status(right, 2.), "ten_degree_angle": stable_status(weak, 2.), "too_short": stable_status(short, 2.), "branch_cut_ambiguous": stable_status(branch, 2.)}
assert geometry["right_angle"]["stable_on_fixed_branch"]
assert not geometry["ten_degree_angle"]["stable_on_fixed_branch"]
assert geometry["too_short"]["conservative_angle_error_rad"] is None
assert not geometry["branch_cut_ambiguous"]["stable_on_fixed_branch"]
assert abs(turn(list(reversed(right))) + turn(right)) < 1e-12

# A bounded numerical spot-check supplements the analytic bound; it is not its proof.
rng = random.Random(26)
max_error = 0.
for _ in range(10000):
    perturbed = []
    for x, y in right:
        phi, radius = rng.random() * 2 * math.pi, 2 * math.sqrt(rng.random())
        perturbed.append((x + radius * math.cos(phi), y + radius * math.sin(phi)))
    error = abs(turn(perturbed) - turn(right))
    max_error = max(max_error, error)
    assert error <= geometry["right_angle"]["conservative_angle_error_rad"] + 1e-12

population = []
for prevalence in [0.2, 0.8]:
    recall, fp_per_negative, fp_per_positive = 0.8, 0.2, 0.
    expected_f1 = 2 * prevalence * recall / (prevalence * (1 + recall + fp_per_positive) + (1 - prevalence) * fp_per_negative)
    population.append({"positive_image_fraction": prevalence, "assumed_one_gt_per_positive_image": True, "recall_on_positive": recall, "false_boxes_per_negative_image": fp_per_negative, "false_boxes_per_positive_image": fp_per_positive, "large_population_expected_count_F1": expected_f1})

tp, pred, gt, removed = 20, 100, 40, 20
filtering = {"initial_TP": tp, "initial_prediction_count": pred, "GT_count": gt, "initial_F1": f1(tp, pred, gt), "removed_predictions": removed, "improvement_requires_removed_true_fraction_below": tp / (pred + gt), "remove_2_true": f1(tp - 2, pred - removed, gt), "remove_4_true": f1(tp - 4, pred - removed, gt)}
assert filtering["remove_2_true"] > filtering["initial_F1"] > filtering["remove_4_true"]

conflict = []
for beta in [0., 1., 3.]:
    optimum = (1 - beta) / (1 + beta)
    conflict.append({"auxiliary_loss_weight": beta, "shared_parameter_optimum": optimum, "localization_quadratic_loss": 0.5 * (optimum - 1)**2, "auxiliary_quadratic_loss": 0.5 * (optimum + 1)**2})

sample_information = {"nominal_control_images": 12, "binomial_p_example": 0.5, "iid_SE_example": math.sqrt(0.5 * 0.5 / 12), "normal_95_halfwidth_example_not_exact_CI": 1.96 * math.sqrt(0.5 * 0.5 / 12), "parents": 24, "views_per_parent": 4, "assumed_exchangeable_within_parent_correlation": 0.9, "nominal_views": 96, "effective_sample_size_under_assumption": 96 / (1 + 3 * 0.9)}
result = {"scope": "analytic constructions and CPU numerical spot-checks only; no aurora GT or model inference", "geometry": geometry, "geometry_spotcheck": {"samples": 10000, "seed": 26, "largest_observed_angle_error_rad": max_error, "bound_rad": geometry["right_angle"]["conservative_angle_error_rad"], "not_formal_proof": True}, "population_F1_construction": population, "prediction_filtering_construction": filtering, "auxiliary_gradient_conflict_construction": conflict, "sample_size_examples": sample_information, "old_pilot_budget_seconds_excluding_all_overheads": {"800_updates": 800 * 10.826, "600_common_warmup_plus800": 1400 * 10.826, "old_total_cap": 4 * 3600}, "new_model_forwards": 0, "new_optimizer_updates": 0, "real_annotation_changes": 0}
assert result["old_pilot_budget_seconds_excluding_all_overheads"]["600_common_warmup_plus800"] > 4 * 3600
dump("analytical_counterexamples.json", result)

runtime = Path("D:/classification/MD知识单组B1200步实验_20261026/code/runtime.py")
source = runtime.read_text(encoding="utf-8-sig")
tree = ast.parse(source)
checks = []
for function in tree.body:
    if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
        continue
    for node in ast.walk(function):
        if isinstance(node, ast.Assert):
            expression = ast.get_source_segment(source, node)
            if function.name == "prepare_images" or "len(params)" in expression:
                checks.append({"function": function.name, "line": node.lineno, "assertion": expression})
assert any("kind=='global'" in item["assertion"] and "len(images)==1" in item["assertion"] for item in checks)
audit = {"scope": "static source inspection only; no imports of runtime, torch or model loading", "source": str(runtime), "sha256": hashlib.sha256(runtime.read_bytes()).hexdigest(), "assertions": checks, "additional_findings": ["model preparation asserts 144 trainable tensors, all language-model LoRA", "prepare_images only allows global, one image, no auxiliary content", "supervised target span length is capped at 160", "image grid asserted as exactly [[1,28,28]]", "SDPA flash and memory-efficient backends disabled; math backend enabled", "training_mode explicitly sets visual.eval(); eval alone does not prove no gradient", "input_images has a region branch, but this B1200 prepare_images rejects region input; do not claim the whole local project lacks separate prepared region code"], "new_source_edits": 0, "implementation_ready_for_full_v3": False}
dump("implementation_readiness.json", audit)
print(json.dumps({"fixture_status": "PASS_ANALYTICAL_ONLY", "stable_turn_examples": geometry, "population_F1": population, "filtering": filtering, "effective_sample_example": sample_information["effective_sample_size_under_assumption"], "runtime_constraints": len(checks), "model_forwards": 0}, ensure_ascii=False, indent=2))
